//! The metadata record (trailer id 0x01). Field numbers were identified by
//! inspection of X5 footage; unknown fields are ignored.

use crate::{
    Result,
    calib::Calibration,
    pb::{self, Value},
};

#[derive(Debug, Clone)]
pub struct Metadata {
    pub serial: String,
    pub camera: String,
    pub firmware: String,
    /// Local time as `YYYYMMDDhhmmss`.
    pub created: u64,
    pub fps: Option<u64>,
    pub resolution: Option<(u64, u64)>,
    pub original_path: Option<String>,
    /// Camera clock (µs) of the first and last recorded frame.
    pub first_frame_us: Option<u64>,
    pub last_frame_us: Option<u64>,
    pub frame_count: Option<u64>,
    /// Full-scale range as (accelerometer g, gyroscope °/s).
    pub imu_range: (f64, f64),
    /// Legacy `offset` string (field 5): image circle radius, centre, rotation per lens.
    pub offset: Option<String>,
    /// Omnidirectional calibration string (field 54).
    pub calibration_raw: Option<String>,
    pub calibration: Option<Calibration>,
}

const DEFAULT_IMU_RANGE: (f64, f64) = (32.0, 2000.0);

impl Metadata {
    pub fn parse(b: &[u8]) -> Result<Self> {
        let f = pb::fields(b)?;
        let s = |n| pb::get(&f, n).and_then(|v| v.as_str()).map(str::to_owned);
        let u = |n| pb::get(&f, n).and_then(|v| v.as_u64());
        let sub = |n| pb::get(&f, n).and_then(|v| v.as_bytes()).and_then(|b| pb::fields(b).ok());

        let resolution = sub(19).and_then(|r| Some((pb::get(&r, 1)?.as_u64()?, pb::get(&r, 2)?.as_u64()?)));
        let frames = sub(98);
        let frame_field = |n| frames.as_ref().and_then(|r| pb::get(r, n)).and_then(|v| v.as_u64());
        let original_path = sub(26).and_then(|r| pb::get(&r, 3)).and_then(|v| v.as_str()).map(str::to_owned);
        let imu_range = sub(65).and_then(|r| Some((pb::get(&r, 1)?.as_u64()? as f64, pb::get(&r, 2)?.as_u64()? as f64))).unwrap_or(DEFAULT_IMU_RANGE);

        // INSV_CALIB=ext (experimental): the extended calibration in field 111/112.
        let extended = std::env::var("INSV_CALIB").is_ok_and(|v| v == "ext");
        let calibration_raw = if extended { s(111).or_else(|| s(112)).or_else(|| s(54)) } else { s(54) }.or_else(|| s(56));
        let calibration = calibration_raw.as_deref().and_then(Calibration::parse);

        Ok(Self {
            serial: s(1).unwrap_or_default(),
            camera: s(2).unwrap_or_default(),
            firmware: s(3).unwrap_or_default(),
            created: u(7).unwrap_or_default(),
            fps: u(20).or_else(|| u(10)),
            resolution,
            original_path,
            first_frame_us: frame_field(1),
            last_frame_us: frame_field(2),
            frame_count: frame_field(5),
            imu_range,
            offset: s(5),
            calibration_raw,
            calibration,
        })
    }
}

/// Recursively pretty-prints a protobuf message; used by `insv inspect --raw-meta`.
pub fn dump(b: &[u8], indent: usize, out: &mut String) {
    use std::fmt::Write;
    let Ok(fields) = pb::fields(b) else {
        let _ = writeln!(out, "{:indent$}<{} undecodable bytes>", "", b.len());
        return;
    };
    for (n, v) in fields {
        let _ = match v {
            Value::Varint(x) => writeln!(out, "{:indent$}{n}: {x}", ""),
            Value::Fixed64(x) => writeln!(out, "{:indent$}{n}: {} (f64)", "", f64::from_bits(x)),
            Value::Fixed32(x) => writeln!(out, "{:indent$}{n}: {} (f32)", "", f32::from_bits(x)),
            Value::Bytes(d) => match std::str::from_utf8(d) {
                Ok(s) if s.chars().all(|c| !c.is_control()) => writeln!(out, "{:indent$}{n}: {s:?}", ""),
                _ => {
                    let _ = writeln!(out, "{:indent$}{n}: <{} bytes>", "", d.len());
                    dump(d, indent + 2, out);
                    Ok(())
                }
            },
        };
    }
}
