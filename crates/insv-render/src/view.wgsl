// Renders a view of the sphere straight from the two fisheye NV12 frames:
// screen pixel → view ray → camera-body ray → per-lens ray → Mei projection →
// sample + colour matching + YUV→RGB → feathered blend across the seam.
// Prefixed with common.wgsl.

// View-space ray (x right, y down, z forward); w = 0 outside the projection.
fn view_ray(ndc: vec2f) -> vec4f {
    let aspect = u.params.x;
    let s = u.params.y;
    let mode = u32(u.params.z);
    let p = vec2f(ndc.x * aspect, -ndc.y);
    if mode == 0u {
        // A camera `d` sphere radii behind the centre sees the direction
        // (q·(d + z), z) at image point q: the unit vector with q = xy / (d + z).
        // d = 0 is a normal (rectilinear) lens, d = 1 the stereographic
        // projection ("tiny planet" when looking down); any image point maps
        // to the part of the sphere with z > -d, so nothing is ever undefined.
        let d = u.blend.w;
        let q = p * s;
        let r2 = dot(q, q);
        let z = (sqrt(1.0 + r2 * (1.0 - d * d)) - r2 * d) / (1.0 + r2);
        return vec4f(q * (d + z), z, 1.0);
    }
    if mode == 1u {
        let k = min(PI * 0.5, PI / aspect);
        let lon = p.x * k;
        let lat = -p.y * k;
        if abs(lon) > PI || abs(lat) > PI * 0.5 {
            return vec4f(0.0);
        }
        return vec4f(cos(lat) * sin(lon), -sin(lat), cos(lat) * cos(lon), 1.0);
    }
    return vec4f(0.0);
}

// Returns (rgb * weight, weight) for lens `k` seeing `ray`.
fn sample_lens(k: u32, luma: texture_2d<f32>, chroma: texture_2d<f32>, ray: vec3f) -> vec4f {
    let hit = project(u.lens[k], aligned(k, ray));
    let theta = acos(clamp(hit.d.z, -1.0, 1.0));
    let w = clamp((u.blend.x - theta) / u.blend.y, 0.0, 1.0);
    if w <= 0.0 || !hit.ok {
        return vec4f(0.0);
    }
    return vec4f(lens_rgb(k, luma, chroma, ray).rgb * w, w);
}

// Two-band blend across the seam (|β| < LOW_BAND, both lenses seeing it): the
// coarse colour (a ~1° low-pass) of both lenses always crossfades smoothly over
// the whole band, so a remaining colour difference becomes a gradient; only the
// detail on top crossfades narrowly and, where the lenses disagree on it
// (something only one sees, or too close to line up), comes from one lens.
const NEAR_R: f32 = 0.006;
fn two_band(body: vec3f, c: vec2f, a0: vec3f, a1: vec3f) -> vec3f {
    let l0 = low_pass(0u, c);
    let l1 = low_pass(1u, c);
    let d0 = a0 - l0;
    let d1 = a1 - l1;
    // Disagreement on detail only, over a small neighbourhood (coherent choice).
    var diff = length(d0 - d1);
    for (var i = 0; i < 4; i++) {
        let o = select(vec2f(0.0, select(-NEAR_R, NEAR_R, i == 3)), vec2f(select(-NEAR_R, NEAR_R, i == 1), 0.0), i < 2);
        let d = seam_dir(c.x + o.x / TAU, c.y + o.y);
        let t0 = lens_rgb(0u, luma0, chroma0, d);
        let t1 = lens_rgb(1u, luma1, chroma1, d);
        diff += select(length(d0 - d1), length((t0.rgb - l0) - (t1.rgb - l1)), t0.w > 0.0 && t1.w > 0.0);
    }
    diff *= 0.2;
    let half = 0.5 * u.blend.y;
    var wa = clamp((c.y + half) / (2.0 * half), 0.0, 1.0);
    var wb = 1.0 - wa;
    let p = 1.0 + DEGHOST * smoothstep(0.06, 0.2, diff);
    if ALIGN_DEBUG > 0.5 && ALIGN_DEBUG < 1.5 && abs(c.y) >= 0.06 {
        return mix(vec3f(0.0, 0.0, 0.6), vec3f(1.0, 0.2, 0.0), (p - 1.0) / max(DEGHOST, 1e-3));
    }
    wa = pow(wa, p);
    wb = pow(wb, p);
    let detail = (d0 * wa + d1 * wb) / max(wa + wb, 1e-6);
    let low = mix(l1, l0, smoothstep(-LOW_BAND, LOW_BAND, c.y));
    return clamp(low + detail, vec3f(0.0), vec3f(1.0));
}

fn srgb_to_linear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

fn shade(ndc: vec2f) -> vec3f {
    if ALIGN_DEBUG > 1.5 {
        // Data image: column = sector; rows: dβ, dφ, both ×8 finer (wrapping),
        // confidence, and a reference ramp for undoing the output transfer.
        let s = clamp(i32((ndc.x * 0.5 + 0.5) * f32(SECTORS)), 0, i32(SECTORS) - 1);
        let row = clamp(i32((0.5 - ndc.y * 0.5) * 6.0), 0, 5);
        let o = textureLoad(offsets, vec2i(s, 0), 0);
        let range = 8.0 * ALIGN_STEP;
        let vb = 0.5 + 0.5 * o.x / range;
        let vp = 0.5 + 0.5 * o.y / range;
        var v = 0.0;
        switch row {
            case 0: { v = vb; }
            case 1: { v = vp; }
            // ×8 finer, wrapping (resolved with the coarse rows).
            case 2: { v = fract(vb * 8.0); }
            case 3: { v = fract(vp * 8.0); }
            case 4: { v = o.w; }
            default: { v = (f32(s) + 0.5) / f32(SECTORS); }
        }
        return vec3f(clamp(v, 0.0, 1.0));
    }
    let r = view_ray(ndc);
    if r.w == 0.0 {
        return vec3f(0.0);
    }
    let body = vec3f(dot(u.view0.xyz, r.xyz), dot(u.view1.xyz, r.xyz), dot(u.view2.xyz, r.xyz));
    if ALIGN_DEBUG > 0.0 {
        let c = seam_coords(body);
        if abs(c.y) < 0.06 {
            let x = c.x * f32(SECTORS) - 0.5;
            let o = textureLoad(offsets, vec2i((i32(floor(x)) + i32(SECTORS)) % i32(SECTORS), 0), 0);
            return vec3f(0.5 + 0.5 * o.x / (8.0 * ALIGN_STEP), 0.5 + 0.5 * o.y / (8.0 * ALIGN_STEP), o.w);
        }
    }
    if TWO_BAND > 0.5 {
        let c = seam_coords(body);
        if abs(c.y) < LOW_BAND {
            let a0 = lens_rgb(0u, luma0, chroma0, body);
            let a1 = lens_rgb(1u, luma1, chroma1, body);
            if a0.w > 0.0 && a1.w > 0.0 {
                return two_band(body, c, a0.rgb, a1.rgb);
            }
        }
    }
    let a = sample_lens(0u, luma0, chroma0, body);
    let b = sample_lens(1u, luma1, chroma1, body);
    var wa = a.w;
    var wb = b.w;
    if wa > 0.0 && wb > 0.0 {
        // Where the lenses disagree (something only one of them sees, or too
        // close to line up), favour one lens instead of mixing a ghost.
        // Judged over a small neighbourhood (±0.35°) so the choice is made in
        // coherent patches rather than flickering pixel by pixel.
        var diff = length(a.rgb / wa - b.rgb / wb);
        let c = seam_coords(body);
        let dt = 0.006;
        for (var i = 0; i < 4; i++) {
            let o = select(vec2f(0.0, select(-dt, dt, i == 3)), vec2f(select(-dt, dt, i == 1), 0.0), i < 2);
            let d = seam_dir(c.x + o.x / TAU, c.y + o.y);
            let ta = sample_lens(0u, luma0, chroma0, d);
            let tb = sample_lens(1u, luma1, chroma1, d);
            if ta.w > 0.0 && tb.w > 0.0 {
                diff += length(ta.rgb / ta.w - tb.rgb / tb.w);
            } else {
                diff += length(a.rgb / wa - b.rgb / wb);
            }
        }
        diff *= 0.2;
        let p = 1.0 + DEGHOST * smoothstep(0.06, 0.2, diff);
        if ALIGN_DEBUG > 0.5 && ALIGN_DEBUG < 1.5 && abs(seam_coords(body).y) >= 0.06 {
            return mix(vec3f(0.0, 0.0, 0.6), vec3f(1.0, 0.2, 0.0), (p - 1.0) / max(DEGHOST, 1e-3));
        }
        wa = pow(wa, p);
        wb = pow(wb, p);
    }
    let total = wa + wb;
    if total <= 0.0 {
        return vec3f(0.0);
    }
    let rgb = (select(vec3f(0.0), a.rgb / a.w, a.w > 0.0) * wa + select(vec3f(0.0), b.rgb / b.w, b.w > 0.0) * wb) / total;
    return clamp(rgb, vec3f(0.0), vec3f(1.0));
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// The filter's look, on gamma-encoded RGB; `ndc` places the vignette.
fn grade(c0: vec3f, ndc: vec2f) -> vec3f {
    let strength = u.grade1.w;
    if strength <= 0.0 {
        return c0;
    }
    var c = c0 * exp2(u.grade0.x);
    let t = u.grade1.x;
    let tint = u.grade1.y;
    c *= vec3f(1.0 + 0.12 * t + 0.04 * tint, 1.0 - 0.06 * tint, 1.0 - 0.12 * t + 0.04 * tint);
    c = clamp(c, vec3f(0.0), vec3f(1.0));
    let k = u.grade0.y;
    if k >= 0.0 {
        c = mix(c, c * c * (3.0 - 2.0 * c), k);
    } else {
        c = mix(c, vec3f(0.5), -k * 0.5);
    }
    let l = luma(c);
    c += u.grade2.rgb * (1.0 - smoothstep(0.0, 0.6, l)) + u.grade3.rgb * smoothstep(0.4, 1.0, l);
    c = mix(vec3f(luma(c)), c, u.grade0.z);
    c = u.grade0.w + c * (1.0 - u.grade0.w);
    let v = length(ndc * vec2f(u.grade2.w, u.grade3.w));
    c *= 1.0 - u.grade1.z * smoothstep(0.55, 1.45, v);
    return mix(c0, clamp(c, vec3f(0.0), vec3f(1.0)), strength);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
    // One output pixel in NDC, for supersampling.
    let dx = dpdx(in.ndc);
    let dy = dpdy(in.ndc);
    var rgb: vec3f;
    if u.blend.z > 0.5 {
        // 4× rotated-grid supersampling: anti-aliases fine detail and the
        // seam where the fisheye is minified.
        var o = array(vec2f(0.125, 0.375), vec2f(-0.375, 0.125), vec2f(0.375, -0.125), vec2f(-0.125, -0.375));
        rgb = vec3f(0.0);
        for (var i = 0; i < 4; i++) {
            rgb += shade(in.ndc + dx * o[i].x + dy * o[i].y);
        }
        rgb *= 0.25;
    } else {
        rgb = shade(in.ndc);
    }
    rgb = grade(rgb, in.ndc);
    if u.params.w > 0.5 {
        rgb = srgb_to_linear(rgb);
    }
    return vec4f(rgb, 1.0);
}
