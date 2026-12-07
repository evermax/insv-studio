//! GPU stitching/reprojection shared by the viewer and the exporter: textures
//! for both lenses' NV12 planes, the view shader, view/stabilisation state,
//! and an offscreen renderer with CPU readback.

pub mod calibrate;
pub mod filter;
mod offscreen;
pub mod stitch;
#[cfg(target_os = "macos")]
mod zero_copy;
/// Elsewhere decoded frames are in system memory and get uploaded.
#[cfg(not(target_os = "macos"))]
mod zero_copy {
    pub fn import(_device: &wgpu::Device, _frame: &insv_decode::Frame) -> Option<[wgpu::Texture; 2]> {
        None
    }
}

use std::{collections::VecDeque, sync::Arc};

use bytemuck::{Pod, Zeroable};
use insv::{
    Insv,
    calib::{self, Calibration, Mat3},
    motion::{Horizon, Motion, Quat, Smoothing},
};
use insv_decode::DecodedFrame;

pub use filter::Filter;
pub use offscreen::{Nv12Planes, Offscreen};
pub use wgpu;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LensUniform {
    rot: [[f32; 4]; 3],
    proj: [f32; 4],
    center: [f32; 4],
    radial: [f32; 4],
    tangential: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Uniforms {
    view: [[f32; 4]; 3],
    params: [f32; 4],
    blend: [f32; 4],
    /// Colour grade (see `filter.rs` and `grade` in the shader).
    grade: [[f32; 4]; 4],
    /// Seam geometry and colour matching (see `common.wgsl`).
    seam: [[f32; 4]; 4],
    lenses: [LensUniform; 2],
}

fn rows(m: Mat3) -> [[f32; 4]; 3] {
    m.map(|r| [r[0] as f32, r[1] as f32, r[2] as f32, 0.0])
}

pub fn lens_uniforms(calib: &Calibration, fit: &calibrate::SeamFit) -> [LensUniform; 2] {
    std::array::from_fn(|i| {
        let (l, rot) = fit.apply(calib, i);
        let l = &l;
        LensUniform {
            rot: rows(rot),
            proj: [l.xi as f32, l.fx as f32, l.fy as f32, (1.0 / l.sensor_size) as f32],
            center: [l.cx as f32, l.cy as f32, l.s[2] as f32, l.s[3] as f32],
            radial: [l.k[0] as f32, l.k[1] as f32, l.k[2] as f32, l.k4 as f32],
            tangential: [l.p[0] as f32, l.p[1] as f32, l.s[0] as f32, l.s[1] as f32],
        }
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Projection {
    /// A virtual camera inside the sphere, [`View::depth`] behind its centre:
    /// from a normal flat view (depth 0) to the tiny-planet look (depth 1).
    Perspective,
    /// The whole sphere unwrapped into one 2:1 image.
    Equirect,
}

/// Lenses cross-fade over `[MAX_THETA - margin - width, MAX_THETA - margin]`.
const BLEND_MARGIN_DEG: f64 = 5.0;
const BLEND_WIDTH_DEG: f64 = 10.0;

impl Uniforms {
    /// For `view` (its projection, zoom and depth) seen through `view_to_body`.
    pub fn new(lenses: [LensUniform; 2], view_to_body: Mat3, aspect: f32, view: &View, srgb: bool) -> Self {
        let (mode, scale, depth) = match view.projection {
            Projection::Perspective => (0.0, view.scale(), view.depth.clamp(0.0, 1.0)),
            Projection::Equirect => (1.0, 1.0, 0.0),
        };
        let (end, width) = (calib::MAX_THETA_DEG - BLEND_MARGIN_DEG, BLEND_WIDTH_DEG);
        Self {
            view: rows(view_to_body),
            params: [aspect, scale, mode, if srgb { 1.0 } else { 0.0 }],
            blend: [(end as f32).to_radians(), (width as f32).to_radians(), 0.0, depth],
            grade: [[0.0; 4]; 4],
            seam: [[0.0; 4]; 4],
            lenses,
        }
    }
}

impl Uniforms {
    /// Enables 4× supersampling (≈4× the shading cost; best quality).
    pub fn with_supersampling(mut self, on: bool) -> Self {
        self.blend[2] = if on { 1.0 } else { 0.0 };
        self
    }

    /// Applies `filter` at `strength` (0..1). `frame` is the size of the
    /// exported frame relative to the drawn area (1, 1 when they're the
    /// same), so the vignette sits in the export frame's corners.
    pub fn with_filter(mut self, filter: Filter, strength: f32, frame: [f32; 2]) -> Self {
        let g = filter.grade();
        let strength = if filter == Filter::None { 0.0 } else { strength.clamp(0.0, 1.0) };
        self.grade = [
            [g.exposure, g.contrast, g.saturation, g.fade],
            [g.temperature, g.tint, g.vignette, strength],
            [g.shadows[0], g.shadows[1], g.shadows[2], 1.0 / frame[0].max(1e-3)],
            [g.highlights[0], g.highlights[1], g.highlights[2], 1.0 / frame[1].max(1e-3)],
        ];
        self
    }
}

/// Settings for the final post-processing pass (see `post.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Post {
    params: [f32; 4],
    params2: [f32; 4],
}

impl Default for Post {
    fn default() -> Self {
        Self { params: [0.0, 1.0, 0.0, 0.0], params2: [0.0; 4] }
    }
}

impl Post {
    /// The "Enhance" look: CAS sharpening plus a light vibrance and contrast lift.
    pub fn enhanced() -> Self {
        Self::default().sharpen(0.6).vibrance(0.2).contrast(0.08)
    }
    /// Weight of the second view (cross-fade), 0..1.
    pub fn mix(mut self, t: f32) -> Self {
        self.params[0] = t;
        self
    }
    /// Brightness multiplier (fade to black), 0..1.
    pub fn gain(mut self, g: f32) -> Self {
        self.params[1] = g;
        self
    }
    pub fn sharpen(mut self, amount: f32) -> Self {
        self.params[2] = amount;
        self
    }
    pub fn vibrance(mut self, amount: f32) -> Self {
        self.params[3] = amount;
        self
    }
    pub fn contrast(mut self, amount: f32) -> Self {
        self.params2[0] = amount;
        self
    }
    pub fn is_crossfade(&self) -> bool {
        self.params[0] > 0.0
    }
}

/// The user's view: projection and look direction relative to the
/// (optionally levelled) camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub projection: Projection,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    /// Vertical field of view in degrees (unused for equirect).
    pub fov: f32,
    /// How far behind the sphere's centre the virtual camera sits, in sphere
    /// radii (0..=1, perspective only). 0 is a normal lens, which keeps
    /// straight lines straight; 1 is the stereographic projection, which
    /// wraps the ground into a tiny planet when looking down. In between the
    /// picture bends progressively, like an ever wider fisheye.
    pub depth: f32,
}

impl View {
    /// A regular flat camera view, looking ahead.
    pub const NORMAL: View = View { projection: Projection::Perspective, yaw: 0.0, pitch: 0.0, roll: 0.0, fov: 100.0, depth: 0.0 };
    /// Tiny planet: looking straight down from the stereographic depth.
    pub const PLANET: View = View { projection: Projection::Perspective, yaw: 0.0, pitch: -90.0, roll: 0.0, fov: 250.0, depth: 1.0 };
    /// The whole sphere unwrapped.
    pub const EQUIRECT: View = View { projection: Projection::Equirect, yaw: 0.0, pitch: 0.0, roll: 0.0, fov: 360.0, depth: 0.0 };

    /// Whether this is the planet end of the depth range rather than the normal one.
    pub fn is_planet(&self) -> bool {
        self.projection == Projection::Perspective && self.depth >= 0.5
    }

    /// The preset this view is a variation of: [`View::NORMAL`],
    /// [`View::PLANET`] or [`View::EQUIRECT`].
    pub fn preset(&self) -> View {
        match self.projection {
            Projection::Equirect => View::EQUIRECT,
            Projection::Perspective if self.is_planet() => View::PLANET,
            Projection::Perspective => View::NORMAL,
        }
    }

    /// Half the height of the image plane, where a ray at angle θ from the
    /// view axis lands at `sin θ / (depth + cos θ)`: the shader's zoom scale.
    pub fn scale(&self) -> f32 {
        let half = (self.fov / 2.0).to_radians();
        half.sin() / (self.depth + half.cos())
    }

    /// The same view with its field of view set so that [`View::scale`] is `s`.
    pub fn with_scale(self, s: f32) -> Self {
        // sin a − s·cos a = s·depth  ⇒  a = atan s + asin(s·depth / √(1 + s²)).
        let half = s.atan() + (s * self.depth / (1.0 + s * s).sqrt()).clamp(-1.0, 1.0).asin();
        Self { fov: 2.0 * half.to_degrees(), ..self }
    }

    /// The same view with its vertical extent scaled by `k` (< 1 shows a
    /// centred part of it), e.g. to render just the part of the screen
    /// inside an export frame that doesn't span its full height.
    pub fn scaled_vertically(self, k: f32) -> Self {
        match self.projection {
            Projection::Perspective => self.with_scale(self.scale() * k),
            Projection::Equirect => self,
        }
    }

    /// The same view at another depth, zoomed so the centre of the picture
    /// keeps its size (the field of view changes instead), within range.
    pub fn with_depth(self, depth: f32) -> Self {
        let v = Self { depth: depth.clamp(0.0, 1.0), ..self }.with_scale(self.scale());
        let range = v.fov_range();
        Self { fov: v.fov.clamp(*range.start(), *range.end()), ..v }
    }

    /// Useful fields of view: up to 30° short of the widest the projection
    /// can show (180° at depth 0, 360° at depth 1).
    pub fn fov_range(&self) -> std::ops::RangeInclusive<f32> {
        match self.projection {
            Projection::Perspective => {
                let d = self.depth.clamp(0.0, 1.0);
                let widest = 2.0 * (-d).acos().to_degrees();
                (20.0 + 40.0 * d)..=(widest - 30.0)
            }
            Projection::Equirect => 360.0..=360.0,
        }
    }

    pub fn to_body(&self) -> Mat3 {
        let r = |d: f32| (d as f64).to_radians();
        calib::mul(calib::rot_y(r(self.yaw)), calib::mul(calib::rot_x(r(self.pitch)), calib::rot_z(r(self.roll))))
    }
}

/// Per-frame camera orientation plus, for every [`Smoothing`] level, the
/// heading the levelled view follows and the smoothed orientation.
pub struct Stabilizer {
    motion: Motion,
    levels: Vec<(Vec<f64>, Vec<Quat>)>,
}

impl Stabilizer {
    pub fn new(file: &Insv, fps: f64) -> insv::Result<Option<Self>> {
        use rayon::prelude::*;
        Ok(Motion::from_insv(file)?.map(|motion| {
            let levels = Smoothing::ALL
                .par_iter()
                .map(|s| {
                    let sigma = s.sigma_s() * fps;
                    (motion.smoothed_heading(sigma), motion.smoothed_orientation(sigma))
                })
                .collect();
            Self { motion, levels }
        }))
    }

    pub fn view_base(&self, frame: usize, horizon: Horizon, smoothing: Smoothing) -> Mat3 {
        let (heading, smooth) = &self.levels[smoothing as usize];
        self.motion.view_base(frame, horizon, heading, smooth)
    }
}

/// Everything per-file needed to build uniforms for any frame and view.
pub struct Scene {
    pub lenses: [LensUniform; 2],
    calibration: Calibration,
    seam: [[f32; 4]; 4],
    pub stabilizer: Option<Stabilizer>,
    /// Square lens image size in pixels.
    pub lens_size: u32,
    pub fps: f64,
}

impl Scene {
    pub fn new(file: &Insv) -> anyhow::Result<Self> {
        use anyhow::Context;
        let calib = file.meta.calibration.as_ref().context("file has no lens calibration")?;
        let track = file.video_tracks().next().context("no video track")?;
        let fps = track.samples.len() as f64 / track.duration_s();
        let frame = calibrate::SeamFrame::new(calib);
        let v = |a: [f64; 3], w: f32| [a[0] as f32, a[1] as f32, a[2] as f32, w];
        let seam = [
            v(frame.axis, SEAM_BAND_DEG.to_radians()),
            v(frame.e1, 0.0),
            v(frame.e2, 0.0),
            // Colour matching on.
            [0.0, 0.0, 0.0, 1.0],
        ];
        Ok(Self {
            lenses: lens_uniforms(calib, &Default::default()),
            calibration: calib.clone(),
            seam,
            stabilizer: Stabilizer::new(file, fps)?,
            lens_size: track.width,
            fps,
        })
    }

    /// Uses a seam calibration fitted to this file (see [`calibrate::fit`]).
    pub fn set_seam_fit(&mut self, fit: &calibrate::SeamFit) {
        self.lenses = lens_uniforms(&self.calibration, fit);
    }

    /// Scene with the seam calibrated from the footage (a few tenths of a
    /// second, alongside reading the motion data).
    pub fn calibrated(file: &Arc<Insv>) -> anyhow::Result<Self> {
        let (scene, fit) = rayon::join(|| Self::new(file), || calibrate::fit(file));
        let mut scene = scene?;
        if let Some(fit) = fit?.filter(|_| std::env::var("INSV_NOFIT").is_err()) {
            scene.set_seam_fit(&fit);
        }
        Ok(scene)
    }

    pub fn uniforms(&self, frame: usize, view: &View, horizon: Horizon, smoothing: Smoothing, aspect: f32, srgb: bool) -> Uniforms {
        let base = self.stabilizer.as_ref().map_or_else(|| calib::rot_x(0.0), |s| s.view_base(frame, horizon, smoothing));
        let mut u = Uniforms::new(self.lenses, calib::mul(base, view.to_body()), aspect, view, srgb);
        u.seam = self.seam;
        u
    }
}

/// Half-width of the band around the seam analysed for colour (the lenses
/// overlap over ±10°).
const SEAM_BAND_DEG: f32 = 9.0;

/// Recently bound frames kept alive so the decoder can't recycle a pixel
/// buffer the GPU may still be reading.
const KEEP_ALIVE: usize = 4;

pub struct Gpu {
    pipeline: wgpu::RenderPipeline,
    /// Same, blended over what's drawn by the blend constant (cross-fades).
    mix_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// Copy-path textures: [luma, chroma] per lens.
    textures: [[wgpu::Texture; 2]; 2],
    copy_bind_group: wgpu::BindGroup,
    /// Bind group for the current frame (zero-copy) or the copy path.
    active: Option<wgpu::BindGroup>,
    keep_alive: VecDeque<Arc<DecodedFrame>>,
    /// Whether the last frame was imported without copying.
    pub zero_copy: bool,
    analysis: stitch::Analysis,
    /// Index of the current frame.
    frame: usize,
}

impl Gpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat, size: u32) -> Self {
        let source = format!("{}{}\n{}", vignette_consts(), include_str!("common.wgsl"), include_str!("view.wgsl"));
        let shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("view"), source: wgpu::ShaderSource::Wgsl(source.into()) });

        let textures = std::array::from_fn(|_| Self::lens_textures(device, (size, size)));
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view uniforms"),
            size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_entry(2),
                texture_entry(3),
                texture_entry(4),
                texture_entry(5),
                texture_entry(8),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("view"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline_with = |label, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: target_format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = pipeline_with("view", None);
        let constant = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Constant,
            dst_factor: wgpu::BlendFactor::OneMinusConstant,
            operation: wgpu::BlendOperation::Add,
        };
        let mix_pipeline = pipeline_with("view mix", Some(wgpu::BlendState { color: constant, alpha: constant }));
        let analysis = stitch::Analysis::new(device, queue, &layout);
        let copy_bind_group = Self::bind_group(device, &layout, &uniforms, &sampler, &textures, &analysis);
        Gpu {
            pipeline,
            mix_pipeline,
            layout,
            uniforms,
            sampler,
            textures,
            copy_bind_group,
            active: None,
            keep_alive: VecDeque::new(),
            zero_copy: false,
            analysis,
            frame: 0,
        }
    }

    /// Copy-path textures for a lens image of `(width, height)`: luma and chroma.
    fn lens_textures(device: &wgpu::Device, (width, height): (u32, u32)) -> [wgpu::Texture; 2] {
        let texture = |label, format, width, height| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        [
            texture("luma", wgpu::TextureFormat::R8Unorm, width, height),
            texture("chroma", wgpu::TextureFormat::Rg8Unorm, width.div_ceil(2), height.div_ceil(2)),
        ]
    }

    fn bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
        textures: &[[wgpu::Texture; 2]; 2],
        analysis: &stitch::Analysis,
    ) -> wgpu::BindGroup {
        let views: Vec<wgpu::TextureView> = textures.iter().flatten().map(|t| t.create_view(&Default::default())).collect();
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ];
        entries.extend(
            views.iter().enumerate().map(|(i, v)| wgpu::BindGroupEntry { binding: 2 + i as u32, resource: wgpu::BindingResource::TextureView(v) }),
        );
        entries.push(wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&analysis.gains_view) });
        entries.push(wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&analysis.offsets_view) });
        entries.push(wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&analysis.lowpass_view) });
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("view"), layout, entries: &entries })
    }

    pub fn write_uniforms(&self, queue: &wgpu::Queue, uniforms: &Uniforms) {
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(uniforms));
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.active.as_ref().unwrap_or(&self.copy_bind_group), &[]);
        pass.draw(0..3, 0..1);
    }

    /// Records the seam analysis (colour matching) for the current frame;
    /// call after [`Gpu::write_uniforms`] and before drawing.
    pub fn analyze(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
        let group = self.active.as_ref().unwrap_or(&self.copy_bind_group);
        self.analysis.record(queue, encoder, group, self.frame);
    }

    /// Draws over what's already there with weight `t` (a cross-fade).
    pub fn draw_mixed(&self, pass: &mut wgpu::RenderPass<'_>, t: f32) {
        pass.set_pipeline(&self.mix_pipeline);
        let t = t as f64;
        pass.set_blend_constant(wgpu::Color { r: t, g: t, b: t, a: t });
        pass.set_bind_group(0, self.active.as_ref().unwrap_or(&self.copy_bind_group), &[]);
        pass.draw(0..3, 0..1);
    }

    /// Makes `frame` the source for subsequent draws: imported without
    /// copying when possible, otherwise uploaded into the copy textures
    /// (resized to it: frames can be full or preview size).
    pub fn set_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: Arc<DecodedFrame>) {
        self.frame = frame.index;
        let [lens0, lens1] = &frame.lenses;
        let imported = zero_copy::import(device, lens0).and_then(|a| Some([a, zero_copy::import(device, lens1)?]));
        self.zero_copy = imported.is_some();
        match imported {
            Some(textures) => {
                self.active = Some(Self::bind_group(device, &self.layout, &self.uniforms, &self.sampler, &textures, &self.analysis));
                self.keep_alive.push_back(frame);
                while self.keep_alive.len() > KEEP_ALIVE {
                    self.keep_alive.pop_front();
                }
            }
            None => {
                self.upload(device, queue, &frame);
                self.active = None;
            }
        }
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &DecodedFrame) {
        let mut resized = false;
        for (lens, textures) in frame.lenses.iter().zip(&mut self.textures) {
            let (width, height) = lens.plane_size(0);
            let size = (width as u32, height as u32);
            if (textures[0].width(), textures[0].height()) != size {
                *textures = Self::lens_textures(device, size);
                resized = true;
            }
            let locked = lens.lock();
            for (texture, plane) in textures.iter().zip(&locked.planes) {
                queue.write_texture(
                    texture.as_image_copy(),
                    plane.data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(plane.bytes_per_row as u32),
                        rows_per_image: Some(plane.height as u32),
                    },
                    texture.size(),
                );
            }
        }
        if resized {
            self.copy_bind_group = Self::bind_group(device, &self.layout, &self.uniforms, &self.sampler, &self.textures, &self.analysis);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    #[test]
    fn depth_spans_the_normal_and_planet_projections() {
        // Depth 0 is the rectilinear tan(fov / 2) and depth 1 the stereographic tan(fov / 4).
        for fov in [20.0f32, 90.0, 150.0] {
            let v = View { fov, ..View::NORMAL };
            assert!(close(v.scale(), (fov.to_radians() / 2.0).tan()));
        }
        for fov in [60.0f32, 250.0, 330.0] {
            let v = View { fov, ..View::PLANET };
            assert!(close(v.scale(), (fov.to_radians() / 4.0).tan()));
        }
    }

    #[test]
    fn scale_and_field_of_view_convert_both_ways() {
        for depth in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let range = View { depth, ..View::NORMAL }.fov_range();
            for i in 0..=10 {
                let fov = range.start() + (range.end() - range.start()) * i as f32 / 10.0;
                let v = View { fov, depth, ..View::NORMAL };
                assert!(close(v.with_scale(v.scale()).fov, fov), "depth {depth}, fov {fov}");
                assert!(v.scale() > 0.0 && v.scale().is_finite());
            }
        }
    }

    #[test]
    fn scaling_vertically_matches_the_frame() {
        // Half the height shows the middle half of the image plane.
        let v = View { fov: 120.0, depth: 0.6, ..View::NORMAL };
        assert!(close(v.scaled_vertically(0.5).scale(), v.scale() * 0.5));
        assert!(close(v.scaled_vertically(1.0).fov, v.fov));
        assert_eq!(View::EQUIRECT.scaled_vertically(0.5), View::EQUIRECT);
    }

    #[test]
    fn changing_depth_keeps_the_centre_and_a_useful_field_of_view() {
        let planet = View::PLANET;
        let normal = planet.with_depth(0.0);
        assert!(close(normal.scale(), planet.scale()));
        assert!(normal.fov_range().contains(&normal.fov));
        assert!(close(normal.with_depth(1.0).fov, planet.fov), "and back");
        // At the edges the field of view is limited to the range instead.
        let wide = View { fov: 330.0, ..View::PLANET }.with_depth(0.0);
        assert_eq!(wide.fov, *wide.fov_range().end());
    }

    #[test]
    fn presets() {
        assert_eq!(View { yaw: 40.0, depth: 0.3, ..View::NORMAL }.preset(), View::NORMAL);
        assert_eq!(View { depth: 0.7, ..View::NORMAL }.preset(), View::PLANET);
        assert_eq!(View::EQUIRECT.preset(), View::EQUIRECT);
        assert_eq!(View::NORMAL.fov_range(), 20.0..=150.0);
        assert_eq!(View::PLANET.fov_range(), 60.0..=330.0);
    }
}

/// Lens vignetting model constants for the shaders (experimental, from env):
/// relative illumination V(θ) = 1 − a·(θ/90°)^p, θ = angle from the lens axis.
pub(crate) fn vignette_consts() -> String {
    let f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    format!(
        "const VIG_A: f32 = {:?};\nconst VIG_P: f32 = {:?};\nconst ALIGN_DEBUG: f32 = {:?};\nconst ALIGN_STEP: f32 = {:?};\nconst DEGHOST: f32 = {:?};\nconst TWO_BAND: f32 = {:?};\nconst ALIGN_CALM: f32 = {:?};\nconst ALIGN_FIT_RATE: f32 = {:?};\n",
        f("INSV_VIG_A", 0.0),
        f("INSV_VIG_P", 4.0),
        f("INSV_ALIGN_DEBUG", 0.0),
        f("INSV_ALIGN_STEP_DEG", 0.5).to_radians(),
        f("INSV_DEGHOST", 12.0),
        f("INSV_TWO_BAND", 1.0),
        f("INSV_ALIGN_CALM", 1.0),
        f("INSV_ALIGN_FIT_RATE", 0.01)
    ) + &align_model_consts()
}

/// A fixed global seam model (`INSV_ALIGN_MODEL`: dβ c0,c1,c2 then dφ c0,c1,c2
/// in degrees, as `c0 + c1·cos(az) + c2·sin(az)`), instead of fitting it per frame.
fn align_model_consts() -> String {
    let v: Option<Vec<f32>> = std::env::var("INSV_ALIGN_MODEL")
        .ok()
        .and_then(|s| s.split(',').map(|x| x.trim().parse::<f32>().ok().map(f32::to_radians)).collect::<Option<Vec<_>>>())
        .filter(|v| v.len() == 6);
    let (fixed, v) = match v {
        Some(v) => (1.0, v),
        None => (0.0, vec![0.0; 6]),
    };
    format!(
        "const ALIGN_FIXED: f32 = {fixed:?};\nconst ALIGN_MODEL_A: vec3f = vec3f({:?}, {:?}, {:?});\nconst ALIGN_MODEL_B: vec3f = vec3f({:?}, {:?}, {:?});\n",
        v[0], v[1], v[2], v[3], v[4], v[5]
    )
}
