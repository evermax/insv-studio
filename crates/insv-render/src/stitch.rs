//! Stitching and the per-frame seam analysis behind it (see `seam.wgsl`):
//! the lenses use the footage-calibrated geometry (see [`crate::calibrate`])
//! at a distance of infinity, their exposure and colour are matched across
//! the seam, and where they still disagree one lens is shown rather than a
//! ghost of both (see `view.wgsl`).

use std::sync::atomic::{AtomicUsize, Ordering};

/// Seam analysis grid (must match `common.wgsl`).
pub const COLS: u32 = 512;
/// Seam colour correction per azimuth sector, plus one whole-seam column (must match `common.wgsl`).
pub const SECTORS: u32 = 32;
/// Seam alignment search: candidate offsets per axis (must match `common.wgsl`).
pub const ALIGN_N: u32 = 17;
/// Seam low-pass grid (must match `common.wgsl`).
pub const LOW_COLS: u32 = 1024;
pub const LOW_ROWS: u32 = 48;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    reset: f32,
    pad: [f32; 3],
}

/// Resources for the seam analysis of one frame source.
pub(crate) struct Analysis {
    pub gains_view: wgpu::TextureView,
    gains: wgpu::Texture,
    gains_next: wgpu::Texture,
    pub offsets_view: wgpu::TextureView,
    offsets: wgpu::Texture,
    offsets_next: wgpu::Texture,
    pub lowpass_view: wgpu::TextureView,
    lowpass: wgpu::Texture,
    lowpass_next: wgpu::Texture,
    targets: [wgpu::TextureView; PASSES],
    pipelines: [wgpu::RenderPipeline; PASSES],
    inputs: [wgpu::BindGroup; PASSES],
    params: wgpu::Buffer,
    /// Frame index analysed last (`usize::MAX`: none).
    last: AtomicUsize,
}

const COLOUR: usize = 0;
const REDUCE: usize = 1;
const ALIGN: usize = 2;
const ALIGN_REDUCE: usize = 3;
const ALIGN_FIT: usize = 4;
const LOWPASS: usize = 5;
const PASSES: usize = 6;

impl Analysis {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, view_layout: &wgpu::BindGroupLayout) -> Self {
        let texture = |label, format, width, height, extra: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | extra,
                view_formats: &[],
            })
        };
        use wgpu::{TextureFormat as F, TextureUsages as U};
        let stats = texture("seam colour", F::Rgba32Float, COLS, 2, U::empty());
        let gains = texture("seam gains", F::Rgba32Float, SECTORS + 1, 2, U::COPY_DST);
        let gains_next = texture("seam gains next", F::Rgba32Float, SECTORS + 1, 2, U::COPY_SRC);
        // Identity colour correction until measured.
        let identity: Vec<f32> = (0..(SECTORS + 1) * 2).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        queue.write_texture(
            gains.as_image_copy(),
            bytemuck::cast_slice(&identity),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some((SECTORS + 1) * 16), rows_per_image: Some(2) },
            gains.size(),
        );
        // Seam alignment: matching cost per (sector, candidate offset), and the
        // chosen offset per sector (dβ, dφ radians, confidence, valid).
        let cost = texture("seam alignment cost", F::Rgba32Float, SECTORS, ALIGN_N * ALIGN_N, U::empty());
        // This frame's measurement per sector, then the offsets in use: per
        // sector, plus the global seam model (two columns, see `seam.wgsl`).
        let measured = texture("seam alignment measured", F::Rgba32Float, SECTORS, 1, U::empty());
        let offsets = texture("seam offsets", F::Rgba32Float, SECTORS + 2, 1, U::COPY_DST);
        let offsets_next = texture("seam offsets next", F::Rgba32Float, SECTORS + 2, 1, U::COPY_SRC);
        let zero = vec![0f32; (SECTORS + 2) as usize * 4];
        queue.write_texture(
            offsets.as_image_copy(),
            bytemuck::cast_slice(&zero),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some((SECTORS + 2) * 16), rows_per_image: Some(1) },
            offsets.size(),
        );
        let lowpass = texture("seam low-pass", F::Rgba16Float, LOW_COLS, 2 * LOW_ROWS, U::COPY_DST);
        let lowpass_next = texture("seam low-pass next", F::Rgba16Float, LOW_COLS, 2 * LOW_ROWS, U::COPY_SRC);
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seam params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("seam"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let input = |t: &wgpu::Texture| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("seam input"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view(t)) },
                ],
            })
        };
        // The colour pass reads no input (but its bind group needs a texture
        // other than its target); the reduction reads its statistics.
        let unused = texture("unused input", F::Rgba32Float, 1, 1, U::empty());
        let inputs = [input(&unused), input(&stats), input(&unused), input(&cost), input(&measured), input(&unused)];

        let source = format!("{}{}\n{}", crate::vignette_consts(), include_str!("common.wgsl"), include_str!("seam.wgsl"));
        let shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("seam"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("seam"),
            bind_group_layouts: &[Some(view_layout), Some(&layout)],
            ..Default::default()
        });
        let pipeline = |entry, format: F| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipelines = [
            pipeline("fs_colour", F::Rgba32Float),
            pipeline("fs_reduce", F::Rgba32Float),
            pipeline("fs_align", F::Rgba32Float),
            pipeline("fs_align_reduce", F::Rgba32Float),
            pipeline("fs_align_fit", F::Rgba32Float),
            pipeline("fs_lowpass", F::Rgba16Float),
        ];
        let targets = [view(&stats), view(&gains_next), view(&cost), view(&measured), view(&offsets_next), view(&lowpass_next)];
        Self {
            gains_view: view(&gains),
            gains,
            gains_next,
            offsets_view: view(&offsets),
            offsets,
            offsets_next,
            lowpass_view: view(&lowpass),
            lowpass,
            lowpass_next,
            targets,
            pipelines,
            inputs,
            params,
            last: AtomicUsize::new(usize::MAX),
        }
    }

    /// Records the analysis of the current frame (`index`), whose lens
    /// textures are bound in `view_group`.
    pub fn record(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, view_group: &wgpu::BindGroup, index: usize) {
        let last = self.last.swap(index, Ordering::Relaxed);
        // Temporal smoothing only across consecutive frames (re-analysing the
        // same frame, e.g. while paused, refines it).
        let reset = last == usize::MAX || index < last || index > last + 2;
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&Params { reset: if reset { 1.0 } else { 0.0 }, pad: [0.0; 3] }));
        let run = |encoder: &mut wgpu::CommandEncoder, pass: usize, width: u32, height: u32| {
            let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets[pass],
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            p.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
            p.set_pipeline(&self.pipelines[pass]);
            p.set_bind_group(0, view_group, &[]);
            p.set_bind_group(1, &self.inputs[pass], &[]);
            p.draw(0..3, 0..1);
        };
        if align_enabled() {
            run(encoder, ALIGN, SECTORS, ALIGN_N * ALIGN_N);
            run(encoder, ALIGN_REDUCE, SECTORS, 1);
            run(encoder, ALIGN_FIT, SECTORS + 2, 1);
            encoder.copy_texture_to_texture(self.offsets_next.as_image_copy(), self.offsets.as_image_copy(), self.offsets.size());
        }
        run(encoder, COLOUR, COLS, 2);
        run(encoder, REDUCE, SECTORS + 1, 2);
        encoder.copy_texture_to_texture(self.gains_next.as_image_copy(), self.gains.as_image_copy(), self.gains.size());
        run(encoder, LOWPASS, LOW_COLS, 2 * LOW_ROWS);
        encoder.copy_texture_to_texture(self.lowpass_next.as_image_copy(), self.lowpass.as_image_copy(), self.lowpass.size());
    }
}

/// Per-frame seam alignment (experimental): on unless `INSV_ALIGN=0`.
fn align_enabled() -> bool {
    std::env::var("INSV_ALIGN").map_or(true, |v| v != "0")
}
