//! Camera orientation from the IMU, for horizon levelling and stabilisation.
//!
//! The orientation is estimated offline, so it can be smoothed without lag:
//! gyro samples are integrated, the accelerometer's "up" direction is
//! expressed in that integrated frame and low-passed forward and backward,
//! and the slowly varying tilt drift between the two is removed.
//!
//! World frame: y down (gravity), heading arbitrary but continuous. Body
//! frame: as in [`crate::calib`] (+z out of lens 0, x right, y down).

use crate::{
    Insv, Result,
    calib::{Mat3, Vec3},
    imu::ImuSample,
};

/// IMU axes → camera body axes on the X5, found by matching gyro-predicted
/// rotation against frame-to-frame image motion (no time offset, unit scale).
const IMU_TO_BODY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];

/// Time constant of the zero-phase low-pass on the accelerometer's up vector.
/// Long enough to average out centripetal acceleration over a sustained turn
/// (a paraglider thermalling circle takes ~20 s): with 1 s the horizon leaned
/// 20–45° into turns; the gyro holds the tilt in between.
const TILT_TIME_CONSTANT_S: f64 = 10.0;
/// Accelerometer samples further than this from 1 g are trusted less.
const ACCEL_TOLERANCE_G: f64 = 0.15;

const UP: Vec3 = [0.0, -1.0, 0.0];

/// Exposures the X5 logs before the first video frame (5 in every clip that
/// records the first frame's time).
const X5_PREROLL_EXPOSURES: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub w: f64,
    pub v: Vec3,
}

impl Quat {
    pub const IDENTITY: Quat = Quat { w: 1.0, v: [0.0; 3] };

    /// Rotation by `|r|` radians about `r`.
    pub fn from_rotation_vector(r: Vec3) -> Self {
        let angle = norm(r);
        if angle < 1e-12 {
            return Quat { w: 1.0, v: r.map(|x| x / 2.0) }.normalized();
        }
        let (s, c) = (angle / 2.0).sin_cos();
        Quat { w: c, v: r.map(|x| x / angle * s) }
    }

    /// Shortest rotation taking unit vector `a` to unit vector `b`.
    pub fn between(a: Vec3, b: Vec3) -> Self {
        let d = dot(a, b);
        if d < -1.0 + 1e-9 {
            // Opposite: rotate π about any perpendicular axis.
            let axis = if a[0].abs() < 0.9 { cross(a, [1.0, 0.0, 0.0]) } else { cross(a, [0.0, 1.0, 0.0]) };
            return Quat::from_rotation_vector(scale(normalize(axis), std::f64::consts::PI));
        }
        Quat { w: 1.0 + d, v: cross(a, b) }.normalized()
    }

    /// Rotation by `angle` about the world vertical (+y).
    pub fn yaw(angle: f64) -> Self {
        let (s, c) = (angle / 2.0).sin_cos();
        Quat { w: c, v: [0.0, s, 0.0] }
    }

    pub fn conj(self) -> Quat {
        Quat { w: self.w, v: self.v.map(|x| -x) }
    }

    pub fn normalized(self) -> Quat {
        let n = (self.w * self.w + dot(self.v, self.v)).sqrt();
        Quat { w: self.w / n, v: self.v.map(|x| x / n) }
    }

    pub fn rotate(self, p: Vec3) -> Vec3 {
        // p + 2w(v × p) + 2 v × (v × p)
        let t = scale(cross(self.v, p), 2.0);
        let u = cross(self.v, t);
        std::array::from_fn(|i| p[i] + self.w * t[i] + u[i])
    }

    pub fn slerp(self, mut o: Quat, t: f64) -> Quat {
        let mut d = self.w * o.w + dot(self.v, o.v);
        if d < 0.0 {
            o = Quat { w: -o.w, v: o.v.map(|x| -x) };
            d = -d;
        }
        if d > 0.9995 {
            return Quat { w: self.w + (o.w - self.w) * t, v: std::array::from_fn(|i| self.v[i] + (o.v[i] - self.v[i]) * t) }.normalized();
        }
        let theta = d.acos();
        let (a, b) = (((1.0 - t) * theta).sin() / theta.sin(), (t * theta).sin() / theta.sin());
        Quat { w: a * self.w + b * o.w, v: std::array::from_fn(|i| a * self.v[i] + b * o.v[i]) }
    }

    /// Heading: the angle of this rotation's twist about the world vertical.
    pub fn heading(self) -> f64 {
        2.0 * self.v[1].atan2(self.w)
    }

    pub fn to_mat3(self) -> Mat3 {
        let Quat { w, v: [x, y, z] } = self;
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    }
}

impl std::ops::Mul for Quat {
    type Output = Quat;

    fn mul(self, o: Quat) -> Quat {
        let (a, b) = (self.v, o.v);
        let c = cross(a, b);
        Quat { w: self.w * o.w - dot(a, b), v: std::array::from_fn(|i| self.w * b[i] + o.w * a[i] + c[i]) }
    }
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    a.map(|x| x * s)
}

fn normalize(a: Vec3) -> Vec3 {
    scale(a, 1.0 / norm(a))
}

fn to_body(v: [f32; 3]) -> Vec3 {
    crate::calib::apply(&IMU_TO_BODY, v.map(f64::from))
}

/// How strongly camera shake is smoothed out of the view.
///
/// With [`Horizon::Level`] the horizon is always exact and this only sets how
/// calmly the view follows the heading; with [`Horizon::Off`] it smooths the
/// camera's whole rotation. [`Horizon::Lock`] is already fully stable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Smoothing {
    Off,
    #[default]
    Low,
    Medium,
    High,
    Max,
}

impl Smoothing {
    pub const ALL: [Smoothing; 5] = [Smoothing::Off, Smoothing::Low, Smoothing::Medium, Smoothing::High, Smoothing::Max];

    pub fn name(self) -> &'static str {
        match self {
            Smoothing::Off => "off",
            Smoothing::Low => "low",
            Smoothing::Medium => "medium",
            Smoothing::High => "high",
            Smoothing::Max => "max",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// Width of the smoothing window (Gaussian σ) in seconds.
    pub fn sigma_s(self) -> f64 {
        match self {
            Smoothing::Off => 0.0,
            Smoothing::Low => 0.2,
            Smoothing::Medium => 0.5,
            Smoothing::High => 1.0,
            Smoothing::Max => 2.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Horizon {
    /// Raw camera orientation.
    Off,
    /// Level horizon; heading follows the camera, smoothed.
    Level,
    /// Level horizon and fixed heading (full stabilisation).
    Lock,
}

/// Camera orientation for every video frame.
#[derive(Debug, Clone)]
pub struct Motion {
    /// Body → world rotation per frame.
    pub orientation: Vec<Quat>,
    /// Unwrapped heading per frame (radians).
    pub heading: Vec<f64>,
    /// How the camera is mounted: the view → body rotation that lines the
    /// view's up with the clip's average gravity. Used for [`Horizon::Off`],
    /// so dragging turns around "up" even when the camera sits tilted.
    pub mount: Quat,
}

impl Motion {
    pub fn from_insv(file: &Insv) -> Result<Option<Self>> {
        let imu = file.imu()?;
        let exposures = file.exposures(0)?;
        // Older firmware (e.g. X5 v1.8.x) doesn't record the first frame's
        // time in the metadata; the exposure list still has every frame,
        // after the pre-roll the X5 always records.
        let Some(first) = file.meta.first_frame_us.or_else(|| exposures.get(X5_PREROLL_EXPOSURES).map(|e| e.t_us)) else {
            return Ok(None);
        };
        let preroll = exposures.iter().take_while(|e| e.t_us < first).count();
        let frame_count = file.video_tracks().map(|t| t.samples.len()).min().unwrap_or(0);
        let frame_us = file.video_tracks().next().map_or(0.0, |t| t.duration_s() * 1e6 / t.samples.len().max(1) as f64);
        let times: Vec<f64> =
            (0..frame_count).map(|i| exposures.get(preroll + i).map_or(first as f64 + i as f64 * frame_us, |e| e.t_us as f64)).collect();
        Ok(Self::estimate(&imu, &times))
    }

    /// Estimates orientations at `frame_times` (camera clock, µs).
    pub fn estimate(imu: &[ImuSample], frame_times: &[f64]) -> Option<Self> {
        if imu.len() < 2 {
            return None;
        }
        // 1. Integrate the gyro, starting level according to the accelerometer.
        let mut q = Quat::between(normalize(to_body(imu[0].accel)), UP).normalized();
        let mut gyro_q = Vec::with_capacity(imu.len());
        gyro_q.push(q);
        for w in imu.windows(2) {
            let dt = (w[1].t_us - w[0].t_us) as f64 / 1e6;
            let omega = to_body(w[0].gyro).map(f64::to_radians);
            q = (q * Quat::from_rotation_vector(scale(omega, dt))).normalized();
            gyro_q.push(q);
        }

        // Experimental tuning (env): tilt time constant and turn-rate gate.
        let env_f = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let tilt_tau = env_f("INSV_TILT_TAU", TILT_TIME_CONSTANT_S);
        let turn_dps = env_f("INSV_TURN_DPS", 0.0);

        // 2. Accelerometer "up" in the integrated frame, weighted by how close
        //    the reading is to pure gravity, low-passed without phase lag.
        let mut up: Vec<(Vec3, f64)> = imu
            .iter()
            .zip(&gyro_q)
            .map(|(s, q)| {
                let a = to_body(s.accel);
                let g = norm(a);
                let mut weight = (-((g - 1.0) / ACCEL_TOLERANCE_G).powi(2)).exp();
                // While turning, the accelerometer's "down" leans into the
                // turn (centripetal acceleration): trust the gyro instead.
                if turn_dps > 0.0 {
                    let rate = norm(to_body(s.gyro));
                    weight *= (-(rate / turn_dps).powi(2)).exp();
                }
                (scale(q.rotate(scale(a, 1.0 / g.max(1e-6))), weight), weight)
            })
            .collect();
        let alpha = |i: usize| {
            let dt = (imu[i].t_us.abs_diff(imu[i - 1].t_us)) as f64 / 1e6;
            dt / (tilt_tau + dt)
        };
        for pass in 0..2 {
            let order: Box<dyn Iterator<Item = usize>> = if pass == 0 { Box::new(1..up.len()) } else { Box::new((0..up.len() - 1).rev()) };
            for i in order {
                let (prev, cur) = if pass == 0 { (i - 1, i) } else { (i + 1, i) };
                let a = alpha(if pass == 0 { cur } else { prev });
                let (pv, pw) = up[prev];
                let (cv, cw) = up[cur];
                up[cur] = (std::array::from_fn(|k| pv[k] + (cv[k] - pv[k]) * a), pw + (cw - pw) * a);
            }
        }

        // 3. Remove the tilt drift: rotate the estimated up onto the true up.
        let corrected: Vec<Quat> = gyro_q.iter().zip(&up).map(|(q, (u, _))| (Quat::between(normalize(*u), UP) * *q).normalized()).collect();

        // 4. Sample at frame times.
        let orientation: Vec<Quat> = frame_times
            .iter()
            .map(|&t| {
                let i = imu.partition_point(|s| (s.t_us as f64) < t).clamp(1, imu.len() - 1);
                let (t0, t1) = (imu[i - 1].t_us as f64, imu[i].t_us as f64);
                let f = ((t - t0) / (t1 - t0).max(1.0)).clamp(0.0, 1.0);
                corrected[i - 1].slerp(corrected[i], f)
            })
            .collect();

        let mut heading: Vec<f64> = orientation.iter().map(|q| q.heading()).collect();
        for i in 1..heading.len() {
            let d = heading[i] - heading[i - 1];
            heading[i] -= (d / std::f64::consts::TAU).round() * std::f64::consts::TAU;
        }
        let mount = Self::mount(&orientation);
        Some(Self { orientation, heading, mount })
    }

    /// Smallest rotation taking the view's up onto the average world-up
    /// direction seen from the body.
    fn mount(orientation: &[Quat]) -> Quat {
        let sum = orientation.iter().fold([0.0; 3], |acc, q| {
            let u = q.conj().rotate(UP);
            std::array::from_fn(|k| acc[k] + u[k])
        });
        if norm(sum) < 1e-6 { Quat::IDENTITY } else { Quat::between(UP, normalize(sum)) }
    }

    /// Heading per frame smoothed with a Gaussian of `sigma_frames` (the
    /// first and last headings held beyond the ends).
    pub fn smoothed_heading(&self, sigma_frames: f64) -> Vec<f64> {
        let (n, radius) = (self.heading.len(), (sigma_frames * 3.0).ceil() as usize);
        if radius == 0 || n == 0 {
            return self.heading.clone();
        }
        let kernel: Vec<f64> = (0..=2 * radius).map(|k| (-0.5 * ((k as f64 - radius as f64) / sigma_frames).powi(2)).exp()).collect();
        let total: f64 = kernel.iter().sum();
        let padded: Vec<f64> = (0..n + 2 * radius).map(|j| self.heading[j.saturating_sub(radius).min(n - 1)]).collect();
        padded.windows(kernel.len()).map(|w| w.iter().zip(&kernel).map(|(h, k)| h * k).sum::<f64>() / total).collect()
    }

    /// Orientation per frame with shake removed: a zero-phase (forward then
    /// backward) slerp low-pass, roughly a Gaussian of `sigma_frames`. Working
    /// frame to frame, it follows fast spins without averaging them away.
    pub fn smoothed_orientation(&self, sigma_frames: f64) -> Vec<Quat> {
        let mut s = self.orientation.clone();
        if sigma_frames <= 0.0 || s.is_empty() {
            return s;
        }
        // Two passes of a one-pole filter with time constant τ ≈ a Gaussian of σ = τ√2.
        let a = 1.0 / (sigma_frames / std::f64::consts::SQRT_2 + 1.0);
        for i in 1..s.len() {
            s[i] = s[i - 1].slerp(self.orientation[i], a);
        }
        for i in (0..s.len() - 1).rev() {
            s[i] = s[i + 1].slerp(s[i], a);
        }
        s
    }

    /// Base rotation for the viewer: view → body is `base · user_view`.
    /// `heading` is the per-frame heading to follow (see [`Motion::smoothed_heading`])
    /// and `smooth` the smoothed orientation for [`Horizon::Off`] (see
    /// [`Motion::smoothed_orientation`]).
    pub fn view_base(&self, frame: usize, horizon: Horizon, heading: &[f64], smooth: &[Quat]) -> Mat3 {
        let Some(&q) = self.orientation.get(frame) else { return Quat::IDENTITY.to_mat3() };
        let yaw = match horizon {
            Horizon::Off => return (q.conj() * smooth.get(frame).copied().unwrap_or(q) * self.mount).to_mat3(),
            Horizon::Level => heading.get(frame).copied().unwrap_or(0.0),
            Horizon::Lock => heading.first().copied().unwrap_or(0.0),
        };
        (q.conj() * Quat::yaw(yaw)).to_mat3()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-9)
    }

    #[test]
    fn quaternion_matches_matrix_conventions() {
        let q = Quat::yaw(0.7);
        let m = crate::calib::rot_y(0.7);
        assert!(close(q.rotate([0.3, -0.2, 0.9]), crate::calib::apply(&m, [0.3, -0.2, 0.9])));
        assert!(close(q.to_mat3()[0], m[0]) && close(q.to_mat3()[2], m[2]));
        assert!((q.heading() - 0.7).abs() < 1e-12);
    }

    #[test]
    fn level_view_keeps_world_up() {
        // Arbitrary tilted orientation: the levelled view's up must be world up.
        let q = Quat::from_rotation_vector([0.9, 0.4, -1.3]);
        let m = Motion { orientation: vec![q], heading: vec![q.heading()], mount: Quat::IDENTITY };
        let base = m.view_base(0, Horizon::Level, &m.heading, &m.orientation);
        let view_up_in_body = crate::calib::apply(&base, UP);
        assert!(close(q.rotate(view_up_in_body), UP));
    }

    #[test]
    fn off_view_follows_mount_tilt() {
        // Camera mounted rolled 30° and never moving: in Off mode the view's
        // up must still be world up, and stay fixed to the body.
        let q = Quat::from_rotation_vector([0.0, 0.0, 30f64.to_radians()]);
        let mount = Motion::mount(&[q, q]);
        let m = Motion { orientation: vec![q], heading: vec![q.heading()], mount };
        let base = m.view_base(0, Horizon::Off, &m.heading, &m.orientation);
        assert!(close(q.rotate(crate::calib::apply(&base, UP)), UP));
    }

    #[test]
    fn heading_smoothing_is_a_gaussian_average() {
        let heading: Vec<f64> = (0..200).map(|i| (i as f64 * 0.37).sin() + i as f64 * 0.01).collect();
        let m = Motion { orientation: vec![Quat::IDENTITY; heading.len()], heading: heading.clone(), mount: Quat::IDENTITY };
        let sigma = 4.0;
        let smooth = m.smoothed_heading(sigma);
        for (i, &s) in smooth.iter().enumerate() {
            // Taps beyond the ends repeat the first or last heading.
            let taps = (-12..=12)
                .map(|k: isize| ((i as isize + k).clamp(0, heading.len() as isize - 1) as usize, (-0.5 * (k as f64 / sigma).powi(2)).exp()));
            let (sum, weight) = taps.fold((0.0, 0.0), |(s, w), (j, k)| (s + heading[j] * k, w + k));
            assert!((s - sum / weight).abs() < 1e-12, "frame {i}");
        }
        assert_eq!(m.smoothed_heading(0.0), heading);
    }

    #[test]
    fn smoothing_removes_shake_but_keeps_turns() {
        // A steady 90°/s turn with ±3° of 6 Hz roll shake on top, at 30 fps.
        let n = 300;
        let orientation: Vec<Quat> = (0..n)
            .map(|i| {
                let t = i as f64 / 30.0;
                let shake = 3f64.to_radians() * (t * 6.0 * std::f64::consts::TAU).sin();
                Quat::yaw(t * std::f64::consts::FRAC_PI_2) * Quat::from_rotation_vector([0.0, 0.0, shake])
            })
            .collect();
        let m = Motion { heading: orientation.iter().map(|q| q.heading()).collect(), orientation, mount: Quat::IDENTITY };
        let smooth = m.smoothed_orientation(Smoothing::Medium.sigma_s() * 30.0);
        let angle = |a: Quat, b: Quat| 2.0 * (a.conj() * b).w.abs().min(1.0).acos().to_degrees();
        for (i, &q) in smooth.iter().enumerate().take(240).skip(60) {
            let t = i as f64 / 30.0;
            // Close to the shake-free turn: the turn is kept, the shake is gone.
            assert!(angle(q, Quat::yaw(t * std::f64::consts::FRAC_PI_2)) < 0.5, "frame {i}");
        }
    }
}
