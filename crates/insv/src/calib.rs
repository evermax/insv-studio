//! Lens calibration (metadata field 54).
//!
//! The string is `2_` followed by 19 values per lens and a trailing code:
//!
//! ```text
//! xi fx fy cx cy  rx ry rz (deg)  tx ty tz (m)  k1 k2 k3 p1 p2  W H ?
//! ```
//!
//! This is the unified omnidirectional ("Mei", OpenCV `omnidir`) model with
//! radial `k1..k3` and tangential `p1, p2` distortion. Pixel coordinates are on
//! a `W × H` canvas holding both lenses side by side at sensor resolution;
//! lens 1's `cx` is offset by `W / 2`. Verified on the X5: projecting a ray at
//! 100° off-axis lands on the image-circle radius stored in the legacy
//! `offset` string to within 0.2 px.

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

/// Half field of view of the bare lens, from metadata field 145 ("bare": 200°).
pub const MAX_THETA_DEG: f64 = 100.0;

const VALUES_PER_LENS: usize = 19;
const EXT_VALUES_PER_LENS: usize = 27;

#[derive(Debug, Clone)]
pub struct Lens {
    pub xi: f64,
    pub fx: f64,
    pub fy: f64,
    /// Principal point in this lens's own image, at sensor resolution.
    pub cx: f64,
    pub cy: f64,
    pub rotation_deg: Vec3,
    pub translation_m: Vec3,
    pub k: Vec3,
    /// Extended model only (field 111): 4th radial term (r^8).
    pub k4: f64,
    pub p: [f64; 2],
    /// Extended model only: thin-prism terms (x: s1 r² + s2 r⁴, y: s3 r² + s4 r⁴).
    pub s: [f64; 4],
    /// Width/height of one lens image at sensor resolution.
    pub sensor_size: f64,
}

#[derive(Debug, Clone)]
pub struct Calibration {
    pub lenses: [Lens; 2],
}

impl Calibration {
    pub fn parse(s: &str) -> Option<Self> {
        let v: Vec<f64> = s.split('_').map(str::parse).collect::<Result<_, _>>().ok()?;
        if v.len() >= 1 + 2 * EXT_VALUES_PER_LENS {
            return Some(Self::parse_extended(&v));
        }
        if v.len() < 1 + 2 * VALUES_PER_LENS {
            return None;
        }
        let lens = |i: usize| {
            let l = &v[1 + i * VALUES_PER_LENS..1 + (i + 1) * VALUES_PER_LENS];
            let half_w = l[16] / 2.0;
            Lens {
                xi: l[0],
                fx: l[1],
                fy: l[2],
                cx: l[3] - i as f64 * half_w,
                cy: l[4],
                rotation_deg: [l[5], l[6], l[7]],
                translation_m: [l[8], l[9], l[10]],
                k: [l[11], l[12], l[13]],
                k4: 0.0,
                p: [l[14], l[15]],
                s: [0.0; 4],
                sensor_size: half_w,
            }
        };
        Some(Self { lenses: [lens(0), lens(1)] })
    }

    /// The extended calibration (field 111): 27 values per lens,
    /// `xi fx fy cx cy rx ry rz tx ty tz  k1 k2 k3 k4 _ p1 p2 s1 s2 s3 s4 _ _  W H ?`
    /// (layout as decoded by insv-stitch; the two trailing coefficients are unknown).
    fn parse_extended(v: &[f64]) -> Self {
        let lens = |i: usize| {
            let l = &v[1 + i * EXT_VALUES_PER_LENS..1 + (i + 1) * EXT_VALUES_PER_LENS];
            let half_w = l[24] / 2.0;
            Lens {
                xi: l[0],
                fx: l[1],
                fy: l[2],
                cx: l[3] - i as f64 * half_w,
                cy: l[4],
                rotation_deg: [l[5], l[6], l[7]],
                translation_m: [l[8], l[9], l[10]],
                k: [l[11], l[12], l[13]],
                k4: l[14],
                p: [l[16], l[17]],
                s: [l[18], l[19], l[20], l[21]],
                sensor_size: half_w,
            }
        };
        Self { lenses: [lens(0), lens(1)] }
    }
}

impl Lens {
    /// Projects a ray in lens coordinates (+z along the optical axis, x right,
    /// y down in the image) to sensor-resolution pixel coordinates.
    pub fn project(&self, d: Vec3) -> (f64, f64) {
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let w = d[2] / n + self.xi;
        let (x, y) = (d[0] / n / w, d[1] / n / w);
        let r2 = x * x + y * y;
        let radial = 1.0 + r2 * (self.k[0] + r2 * (self.k[1] + r2 * (self.k[2] + r2 * self.k4)));
        let [p1, p2] = self.p;
        let [s1, s2, s3, s4] = self.s;
        let r4 = r2 * r2;
        let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) + s1 * r2 + s2 * r4;
        let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y + s3 * r2 + s4 * r4;
        (self.fx * xd + self.cx, self.fy * yd + self.cy)
    }

    /// Rotation taking camera-body rays into this lens's frame.
    ///
    /// Camera body frame: +z out of lens 0, x right, y down. Lens 1 faces -z,
    /// mounted flipped about x. The calibration Euler angles (degrees) are
    /// applied as Rz · Ry · Rx after that flip. The convention was found by
    /// scoring all 48 axis permutations/sign flips on overlap-band agreement.
    pub fn body_to_lens(&self, index: usize) -> Mat3 {
        let [rx, ry, rz] = self.rotation_deg.map(f64::to_radians);
        let r = mul(rot_z(rz), mul(rot_y(ry), rot_x(rx)));
        if index == 0 { r } else { mul(r, rot_x(std::f64::consts::PI)) }
    }
}

pub fn rot_x(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}

pub fn rot_y(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

pub fn rot_z(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

pub fn mul(a: Mat3, b: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub fn apply(m: &Mat3, v: Vec3) -> Vec3 {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    const X5: &str = "2_2.000000_4256.000_4257.660_2692.150_2679.870_-0.199_0.002_89.913_0.000000_0.000000_0.000000_0.17929809_2.05673313_-3.13695168_-0.00070897_0.00096839_10752_5376_113_2.000000_4273.170_4273.900_8058.660_2697.020_0.314_-0.073_90.330_0.000753_0.000254_-0.032057_0.18047783_2.12638450_-3.31613350_-0.00250378_0.00182179_10752_5376_113_197632";

    #[test]
    fn image_circle_matches_legacy_offset_radius() {
        let c = Calibration::parse(X5).unwrap();
        let t = MAX_THETA_DEG.to_radians();
        for (lens, expected) in c.lenses.iter().zip([2636.426, 2650.064]) {
            // Tangential distortion decentres the circle slightly, so average around it.
            const N: usize = 64;
            let r = (0..N)
                .map(|i| {
                    let phi = i as f64 / N as f64 * 2.0 * std::f64::consts::PI;
                    let (u, v) = lens.project([t.sin() * phi.cos(), t.sin() * phi.sin(), t.cos()]);
                    ((u - lens.cx).powi(2) + (v - lens.cy).powi(2)).sqrt()
                })
                .sum::<f64>()
                / N as f64;
            assert!((r - expected).abs() < 2.0, "radius {r} vs {expected}");
        }
        assert_eq!(c.lenses[1].cx, 8058.660 - 5376.0);
    }
}
