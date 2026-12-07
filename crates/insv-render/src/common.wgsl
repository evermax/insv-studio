// Shared by the view shader and the seam analysis: uniforms, lens textures,
// the Mei lens projection and the seam geometry.

struct Lens {
    // Rows of the body → lens rotation.
    rot0: vec4f,
    rot1: vec4f,
    rot2: vec4f,
    // xi, fx, fy, 1 / sensor_size
    proj: vec4f,
    // cx, cy
    center: vec4f,
    // k1, k2, k3
    radial: vec4f,
    // p1, p2
    tangential: vec4f,
}

struct Uniforms {
    // Rows of the view → body rotation.
    view0: vec4f,
    view1: vec4f,
    view2: vec4f,
    // aspect, zoom scale, mode (0 perspective, 1 equirect), output is sRGB
    params: vec4f,
    // blend end angle (rad), blend width (rad), supersample (0/1), perspective
    // depth (0 normal … 1 stereographic)
    blend: vec4f,
    // Colour grade: exposure, contrast, saturation, fade | temperature, tint,
    // vignette, strength | shadow tint, 1 / frame width | highlight tint, 1 / frame height
    grade0: vec4f,
    grade1: vec4f,
    grade2: vec4f,
    grade3: vec4f,
    // Seam: lens 0's axis + analysed half-band (rad) | seam-plane basis e1 |
    // e2 | colour matching (0/1) in w
    seam_axis: vec4f,
    seam_e1: vec4f,
    seam_e2: vec4f,
    seam_t: vec4f,
    lens: array<Lens, 2>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var luma0: texture_2d<f32>;
@group(0) @binding(3) var chroma0: texture_2d<f32>;
@group(0) @binding(4) var luma1: texture_2d<f32>;
@group(0) @binding(5) var chroma1: texture_2d<f32>;
// Per-lens colour correction: (luma gain, Cb offset, Cr offset, valid) at x = lens.
@group(0) @binding(6) var gains: texture_2d<f32>;
// Per-sector seam alignment: (dβ, dφ in radians, confidence, valid) at x = sector.
@group(0) @binding(7) var offsets: texture_2d<f32>;
// Low-passed colour of each lens around the seam (see `low_pass`).
@group(0) @binding(8) var lowpass: texture_2d<f32>;

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;
const COLS: u32 = 512u;
const SECTORS: u32 = 32u;
const ALIGN_N: u32 = 17u;
// Candidate offset step ALIGN_STEP (radians) is injected: ±8 steps of 0.5° by default.
// The alignment warp fades out between these elevations from the seam (rad):
// the global model (smooth, so spread wide) and the local residual.
const ALIGN_FADE0: f32 = 0.07;
const ALIGN_GLOBAL_FADE1: f32 = 0.7;
const ALIGN_LOCAL_FADE1: f32 = 0.21;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) ndc: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    // One triangle covering the viewport.
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return VsOut(vec4f(p, 0.0, 1.0), p);
}

// Lens-frame direction, texture coordinates and validity of a body ray.
struct LensHit {
    d: vec3f,
    uv: vec2f,
    ok: bool,
}

fn project(l: Lens, body: vec3f) -> LensHit {
    let d = normalize(vec3f(dot(l.rot0.xyz, body), dot(l.rot1.xyz, body), dot(l.rot2.xyz, body)));
    let m = d.xy / (d.z + l.proj.x);
    let r2 = dot(m, m);
    let radial = 1.0 + r2 * (l.radial.x + r2 * (l.radial.y + r2 * (l.radial.z + r2 * l.radial.w)));
    let p1 = l.tangential.x;
    let p2 = l.tangential.y;
    let r4 = r2 * r2;
    // Thin prism (extended calibration only; zero otherwise): s1, s2 in tangential.zw, s3, s4 in center.zw.
    let xd = m.x * radial + 2.0 * p1 * m.x * m.y + p2 * (r2 + 2.0 * m.x * m.x) + l.tangential.z * r2 + l.tangential.w * r4;
    let yd = m.y * radial + p1 * (r2 + 2.0 * m.y * m.y) + 2.0 * p2 * m.x * m.y + l.center.z * r2 + l.center.w * r4;
    // Calibration pixel centres are at integer coordinates.
    let uv = (vec2f(l.proj.y * xd, l.proj.z * yd) + l.center.xy + 0.5) * l.proj.w;
    let ok = all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0)) && d.z > -0.5;
    return LensHit(d, uv, ok);
}

fn seam_dir(phi01: f32, beta: f32) -> vec3f {
    let a = phi01 * TAU;
    return cos(beta) * (cos(a) * u.seam_e1.xyz + sin(a) * u.seam_e2.xyz) + sin(beta) * u.seam_axis.xyz;
}

fn band() -> f32 {
    return u.seam_axis.w;
}

// Lens `k`'s colour correction applied to full-range Y and centred CbCr.
fn match_colour(k: u32, ray: vec3f, yc: vec3f) -> vec3f {
    if u.seam_t.w < 0.5 {
        return yc;
    }
    let whole = textureLoad(gains, vec2i(i32(SECTORS), i32(k)), 0);
    if whole.w < 0.5 {
        return yc;
    }
    // Near the seam, the correction measured at this azimuth (two nearest
    // sectors, interpolated); towards the lens centre, the whole-seam one.
    let r = normalize(ray);
    let phi = fract(atan2(dot(r, u.seam_e2.xyz), dot(r, u.seam_e1.xyz)) / TAU + 1.0);
    let x = phi * f32(SECTORS) - 0.5;
    let s0 = i32(floor(x));
    let f = x - floor(x);
    let a0 = textureLoad(gains, vec2i((s0 + i32(SECTORS)) % i32(SECTORS), i32(k)), 0);
    let a1 = textureLoad(gains, vec2i((s0 + 1 + i32(SECTORS)) % i32(SECTORS), i32(k)), 0);
    let local = mix(a0, a1, f);
    let elevation = abs(asin(clamp(dot(r, u.seam_axis.xyz), -1.0, 1.0)));
    let g = mix(local, whole, smoothstep(0.15, 1.0, elevation));
    return vec3f(yc.x * g.x, yc.yz + g.yz);
}

// Gain undoing lens vignetting at `theta` radians from the lens axis, for a
// gamma-encoded (≈2.2) value: the falloff is multiplicative in linear light.
fn devignette(theta: f32) -> f32 {
    if VIG_A <= 0.0 {
        return 1.0;
    }
    let v = max(1.0 - VIG_A * pow(theta / (PI * 0.5), VIG_P), 0.2);
    return pow(1.0 / v, 1.0 / 2.2);
}

// (azimuth in [0, 1), elevation towards lens 0 in radians) of a body ray.
fn seam_coords(body: vec3f) -> vec2f {
    let r = normalize(body);
    let phi = fract(atan2(dot(r, u.seam_e2.xyz), dot(r, u.seam_e1.xyz)) / TAU + 1.0);
    return vec2f(phi, asin(clamp(dot(r, u.seam_axis.xyz), -1.0, 1.0)));
}

// Seam offset (dβ, dφ radians) at azimuth `phi`: the global model, and the
// local residual on top of it (interpolated between sectors).
fn seam_model(phi: f32) -> vec2f {
    let ga = textureLoad(offsets, vec2i(i32(SECTORS), 0), 0);
    let gb = textureLoad(offsets, vec2i(i32(SECTORS) + 1, 0), 0);
    let az = TAU * phi;
    let f = vec3f(1.0, cos(az), sin(az));
    return vec2f(dot(ga.xyz, f), dot(gb.xyz, f)) * ga.w;
}

fn seam_offset(phi: f32) -> vec2f {
    let x = phi * f32(SECTORS) - 0.5;
    let s0 = i32(floor(x));
    let f = x - floor(x);
    let a = textureLoad(offsets, vec2i((s0 + i32(SECTORS)) % i32(SECTORS), 0), 0);
    let b = textureLoad(offsets, vec2i((s0 + 1 + i32(SECTORS)) % i32(SECTORS), 0), 0);
    return mix(a.xy * a.w, b.xy * b.w, f);
}

// The direction lens `k` samples for body ray `body`: near the seam, each lens
// moves half the measured offset towards the other, so they meet in between.
fn aligned(k: u32, body: vec3f) -> vec3f {
    let c = seam_coords(body);
    let fade_global = 1.0 - smoothstep(ALIGN_FADE0, ALIGN_GLOBAL_FADE1, abs(c.y));
    if fade_global <= 0.0 {
        return body;
    }
    let fade_local = 1.0 - smoothstep(ALIGN_FADE0, ALIGN_LOCAL_FADE1, abs(c.y));
    let model = seam_model(c.x);
    let o = (model * fade_global + (seam_offset(c.x) - model) * fade_local) * select(0.5, -0.5, k == 0u);
    return seam_dir(c.x + o.y / TAU, c.y + o.x);
}

// Colour-matched rgb of lens `k` seeing `ray` (aligned), w = 1 if it sees it.
fn lens_rgb(k: u32, luma: texture_2d<f32>, chroma: texture_2d<f32>, ray: vec3f) -> vec4f {
    let hit = project(u.lens[k], aligned(k, ray));
    if !hit.ok {
        return vec4f(0.0);
    }
    let theta = acos(clamp(hit.d.z, -1.0, 1.0));
    let yc = match_colour(k, ray, vec3f(textureSampleLevel(luma, samp, hit.uv, 0.0).r, textureSampleLevel(chroma, samp, hit.uv, 0.0).rg - 0.5));
    let y = min(yc.x * devignette(theta), 1.0);
    let c = yc.yz;
    // Full-range BT.709.
    return vec4f(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x, 1.0);
}

// Seam band low-pass grid: LOW_COLS azimuths × LOW_ROWS elevations in
// ±LOW_BAND per lens (lens 1's rows below lens 0's), each a ~LOW_R blur.
const LOW_BAND: f32 = 0.14;
const LOW_R: f32 = 0.0175;
const LOW_COLS: u32 = 1024u;
const LOW_ROWS: u32 = 48u;

fn low_pass(k: u32, c: vec2f) -> vec3f {
    let row = (c.y / LOW_BAND * 0.5 + 0.5) * f32(LOW_ROWS - 1u) + 0.5;
    let v = (f32(k * LOW_ROWS) + clamp(row, 0.5, f32(LOW_ROWS) - 0.5)) / f32(2u * LOW_ROWS);
    return textureSampleLevel(lowpass, samp, vec2f(c.x, v), 0.0).rgb;
}
