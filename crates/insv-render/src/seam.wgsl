// Seam analysis (prefixed with common.wgsl), per frame:
//
//   colour: per-azimuth mean Y/Cb/Cr of each lens where both see the seam
//   reduce: per-lens correction towards the mean of both, smoothed in time

struct Analysis {
    // Restart temporal smoothing (1) or continue (0).
    reset: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

@group(1) @binding(0) var<uniform> a: Analysis;
@group(1) @binding(1) var input: texture_2d<f32>;

// Mean (Y, Cb, Cr, count) of lens `y` (0/1) where both lenses see the seam.
@fragment
fn fs_colour(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let col = u32(pos.x);
    let k = u32(pos.y);
    var acc = vec4f(0.0);
    for (var i = 0u; i < 2u; i++) {
        let phi = (f32(col) + 0.25 + 0.5 * f32(i)) / f32(COLS);
        for (var j = 0u; j < 12u; j++) {
            let beta = (-0.6 + 1.2 * (f32(j) + 0.5) / 12.0) * band();
            let d = seam_dir(phi, beta);
            let h0 = project(u.lens[0], d);
            let h1 = project(u.lens[1], d);
            if !(h0.ok && h1.ok) {
                continue;
            }
            let y0 = textureSampleLevel(luma0, samp, h0.uv, 0.0).r * devignette(acos(clamp(h0.d.z, -1.0, 1.0)));
            let y1 = textureSampleLevel(luma1, samp, h1.uv, 0.0).r * devignette(acos(clamp(h1.d.z, -1.0, 1.0)));
            // Clipped highlights say nothing about exposure.
            if max(y0, y1) > 0.97 || min(y0, y1) < 0.03 {
                continue;
            }
            if k == 0u {
                acc += vec4f(y0, textureSampleLevel(chroma0, samp, h0.uv, 0.0).rg - 0.5, 1.0);
            } else {
                acc += vec4f(y1, textureSampleLevel(chroma1, samp, h1.uv, 0.0).rg - 0.5, 1.0);
            }
        }
    }
    return acc;
}

// Per-lens correction towards the average of both lenses, smoothed in time.
@fragment
fn fs_reduce(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let s = i32(pos.x);
    let k = i32(pos.y);
    let whole = s >= i32(SECTORS);
    // A sector averages the columns within ±HALF of its centre (wrapping), so
    // neighbouring sectors overlap and the correction varies smoothly.
    let per = i32(COLS / SECTORS);
    let centre = s * per + per / 2;
    let half = select(per * 2, i32(COLS) / 2, whole);
    var m0 = vec4f(0.0);
    var m1 = vec4f(0.0);
    for (var o = -half; o < half; o++) {
        let c = (centre + o + i32(COLS)) % i32(COLS);
        m0 += textureLoad(input, vec2i(c, 0), 0);
        m1 += textureLoad(input, vec2i(c, 1), 0);
    }
    let previous = textureLoad(gains, vec2i(s, k), 0);
    let need = select(12.0, 50.0, whole);
    if m0.w < need || m1.w < need {
        // Too little to compare here: fall back to the whole-seam correction.
        return select(textureLoad(gains, vec2i(i32(SECTORS), k), 0), previous, whole);
    }
    let mean0 = m0.xyz / m0.w;
    let mean1 = m1.xyz / m1.w;
    let goal = 0.5 * (mean0 + mean1);
    let own = select(mean1, mean0, k == 0);
    let correction = vec4f(clamp(goal.x / max(own.x, 1e-3), 0.75, 1.33), goal.yz - own.yz, 1.0);
    let rate = select(0.08, 1.0, a.reset > 0.5 || previous.w < 0.5);
    return mix(previous, correction, rate);
}

// Matching cost of sector `x` for candidate offset `y` (17×17 grid of
// (dβ, dφ) in ±2°): 1 − ZNCC of the two lenses' luma over the sector's patch
// of the overlap, each lens moved half the offset. Returns (cost, var0, var1, n).
const PATCH_AZ: u32 = 24u;
const PATCH_EL: u32 = 12u;
@fragment
fn fs_align(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let s = u32(pos.x);
    let c = u32(pos.y);
    let half = f32(ALIGN_N - 1u) * 0.5;
    let o = vec2f(f32(c % ALIGN_N) - half, f32(c / ALIGN_N) - half) * ALIGN_STEP;
    var s0 = 0.0;
    var s1 = 0.0;
    var s00 = 0.0;
    var s11 = 0.0;
    var s01 = 0.0;
    var n = 0.0;
    for (var i = 0u; i < PATCH_AZ; i++) {
        let phi = (f32(s) + (f32(i) + 0.5) / f32(PATCH_AZ)) / f32(SECTORS);
        for (var j = 0u; j < PATCH_EL; j++) {
            let beta = (-0.5 + (f32(j) + 0.5) / f32(PATCH_EL)) * band();
            let h0 = project(u.lens[0], seam_dir(phi - 0.5 * o.y / TAU, beta - 0.5 * o.x));
            let h1 = project(u.lens[1], seam_dir(phi + 0.5 * o.y / TAU, beta + 0.5 * o.x));
            if !(h0.ok && h1.ok) {
                continue;
            }
            let y0 = textureSampleLevel(luma0, samp, h0.uv, 0.0).r;
            let y1 = textureSampleLevel(luma1, samp, h1.uv, 0.0).r;
            s0 += y0;
            s1 += y1;
            s00 += y0 * y0;
            s11 += y1 * y1;
            s01 += y0 * y1;
            n += 1.0;
        }
    }
    if n < 50.0 {
        return vec4f(2.0, 0.0, 0.0, n);
    }
    let v0 = max(s00 / n - (s0 / n) * (s0 / n), 0.0);
    let v1 = max(s11 / n - (s1 / n) * (s1 / n), 0.0);
    let cov = s01 / n - (s0 / n) * (s1 / n);
    let zncc = cov / sqrt(max(v0 * v1, 1e-12));
    return vec4f(1.0 - zncc, v0, v1, n);
}

fn cost_at(s: i32, i: i32, j: i32) -> f32 {
    return textureLoad(input, vec2i(s, j * i32(ALIGN_N) + i), 0).x;
}

// Best offset per sector (sub-step parabola fit), kept only where the patch
// has texture and the match is distinct; smoothed in time.
@fragment
fn fs_align_reduce(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let s = i32(pos.x);
    let n = i32(ALIGN_N);
    var best = 1e9;
    var bi = 0;
    var bj = 0;
    var worst = 0.0;
    var texture_ok = false;
    for (var j = 0; j < n; j++) {
        for (var i = 0; i < n; i++) {
            let v = textureLoad(input, vec2i(s, j * n + i), 0);
            if v.x < best {
                best = v.x;
                bi = i;
                bj = j;
                // Texture: both lenses' luma standard deviation above ~1.5%.
                texture_ok = v.y > 2.5e-4 && v.z > 2.5e-4;
            }
            worst = max(worst, select(v.x, 0.0, v.x > 1.9));
        }
    }
    let previous = textureLoad(offsets, vec2i(s, 0), 0);
    // A trustworthy match: well correlated, and clearly better than elsewhere.
    let ok = texture_ok && best < 0.35 && worst - best > 0.15 && bi > 0 && bi < n - 1 && bj > 0 && bj < n - 1;
    if !ok {
        // Keep the last offset, slowly letting go of it.
        return vec4f(previous.xy, previous.z, previous.w * 0.97);
    }
    let ci = cost_at(s, bi, bj);
    let l = cost_at(s, bi - 1, bj);
    let r = cost_at(s, bi + 1, bj);
    let d = cost_at(s, bi, bj - 1);
    let t = cost_at(s, bi, bj + 1);
    let fi = 0.5 * (l - r) / max(l - 2.0 * ci + r, 1e-6);
    let fj = 0.5 * (d - t) / max(d - 2.0 * ci + t, 1e-6);
    let half = f32(ALIGN_N - 1u) * 0.5;
    let o = vec2f(f32(bi) + clamp(fi, -0.5, 0.5) - half, f32(bj) + clamp(fj, -0.5, 0.5) - half) * ALIGN_STEP;
    let fresh = a.reset > 0.5 || previous.w < 0.05;
    let rate = select(0.25, 1.0, fresh);
    // Confidence-weighted running average: a faded previous offset weighs less.
    let w = mix(previous.w, 1.0, rate);
    return vec4f((previous.xy * previous.w * (1.0 - rate) + o * rate) / max(w, 1e-3), 1.0 - best, w);
}
