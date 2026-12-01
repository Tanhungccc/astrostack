//! Pure-Rust CPU core for AP-34 (`fits_meta` submodule):
//! gap-aware session splitting (> k * median cadence), exposure-weighted
//! midpoint/total EXPTIME, and uninterpolated Bayer photometry channel split.

#![forbid(unsafe_code)]

#[cfg(feature = "python-module")]
use pyo3::{prelude::*, types::PyBytes};

pub type GapSplitResult = (Vec<Vec<usize>>, Vec<usize>, Vec<f64>, f64, f64);

pub fn split_sessions_gap_aware_core(
    midpoints_s: &[f64],
    gap_multiplier: f64,
) -> Result<GapSplitResult, String> {
    if !(gap_multiplier.is_finite() && gap_multiplier > 0.0) {
        return Err(format!("gap_multiplier must be > 0, got {gap_multiplier}"));
    }
    let n = midpoints_s.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), 0.0, 0.0));
    }
    if n == 1 {
        return Ok((vec![vec![0]], Vec::new(), Vec::new(), 0.0, 0.0));
    }

    let mut cadences = Vec::with_capacity(n - 1);
    for w in midpoints_s.windows(2) {
        cadences.push(w[1] - w[0]);
    }
    let mut pos: Vec<f64> = cadences.iter().copied().filter(|&c| c > 0.0).collect();
    if pos.is_empty() {
        pos = cadences.clone();
    }
    pos.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_cad = if pos.len() % 2 == 1 {
        pos[pos.len() / 2]
    } else {
        0.5 * (pos[pos.len() / 2 - 1] + pos[pos.len() / 2])
    };
    let threshold = (gap_multiplier * med_cad).max(0.0);

    let mut starts = vec![0usize];
    let mut gap_indices = Vec::new();
    let mut gap_seconds = Vec::new();
    for (idx, &dt) in cadences.iter().enumerate() {
        if threshold > 0.0 && dt > threshold {
            let split_at = idx + 1;
            starts.push(split_at);
            gap_indices.push(split_at);
            gap_seconds.push(dt);
        }
    }
    starts.push(n);

    let mut segments = Vec::with_capacity(starts.len() - 1);
    for w in starts.windows(2) {
        segments.push((w[0]..w[1]).collect());
    }
    Ok((segments, gap_indices, gap_seconds, med_cad, threshold))
}

pub fn weighted_exposure_summary_core(
    starts_s: &[f64],
    exptimes_s: &[f64],
) -> Result<(f64, f64, f64, f64), String> {
    if starts_s.len() != exptimes_s.len() || starts_s.is_empty() {
        return Err("Non-empty equal-length starts and exptimes required".to_string());
    }
    let mut total_exp = 0.0;
    let mut weighted_sum = 0.0;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for (&s, &e) in starts_s.iter().zip(exptimes_s.iter()) {
        total_exp += e;
        weighted_sum += (s + 0.5 * e) * e;
        t_min = t_min.min(s);
        t_max = t_max.max(s + e);
    }
    if total_exp <= 0.0 {
        return Err("Non-positive total exposure time".to_string());
    }
    Ok((t_min, t_max, weighted_sum / total_exp, total_exp))
}

fn bayer_offsets(pattern: &str) -> Result<[(usize, usize); 4], String> {
    match pattern {
        "RGGB" => Ok([(0, 0), (0, 1), (1, 0), (1, 1)]), // R, G1, G2, B
        "GRBG" => Ok([(0, 1), (0, 0), (1, 1), (1, 0)]),
        "BGGR" => Ok([(1, 1), (0, 1), (1, 0), (0, 0)]),
        "GBRG" => Ok([(1, 0), (0, 0), (1, 1), (0, 1)]),
        _ => Err(format!("Unknown Bayer pattern {pattern:?}")),
    }
}

pub fn extract_cfa_channel_core(
    raw_bytes: &[u8],
    h: usize,
    w: usize,
    pattern: &str,
    channel: &str,
) -> Result<Vec<u8>, String> {
    let expected = h
        .checked_mul(w)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "Image dimensions overflow".to_string())?;
    if raw_bytes.len() != expected {
        return Err(format!(
            "Buffer length mismatch: expected {expected} bytes, got {}",
            raw_bytes.len()
        ));
    }
    let [(rr, rc), (g1r, g1c), (g2r, g2c), (br, bc)] = bayer_offsets(pattern)?;
    let ch_mode = match channel {
        "CFA_L" => 0u8,
        "CFA_G" => 1u8,
        "CFA_R" => 2u8,
        "CFA_B" => 3u8,
        _ => return Err(format!("Unsupported CFA channel {channel:?}")),
    };

    let mut img = Vec::with_capacity(h * w);
    for &b in raw_bytes.as_chunks::<4>().0 {
        img.push(f32::from_le_bytes(b));
    }

    let h2 = (h / 2) * 2;
    let w2 = (w / 2) * 2;
    let mut out = img.clone();
    for y in (0..h2).step_by(2) {
        let r_row = (y + rr) * w;
        let g1_row = (y + g1r) * w;
        let g2_row = (y + g2r) * w;
        let b_row = (y + br) * w;
        let row0 = y * w;
        let row1 = (y + 1) * w;
        for x in (0..w2).step_by(2) {
            let val = match ch_mode {
                0 => {
                    0.25 * (img[r_row + x + rc]
                        + img[g1_row + x + g1c]
                        + img[g2_row + x + g2c]
                        + img[b_row + x + bc])
                }
                1 => 0.5 * (img[g1_row + x + g1c] + img[g2_row + x + g2c]),
                2 => img[r_row + x + rc],
                _ => img[b_row + x + bc],
            };
            out[row0 + x] = val;
            out[row0 + x + 1] = val;
            out[row1 + x] = val;
            out[row1 + x + 1] = val;
        }
    }

    let mut out_bytes = Vec::with_capacity(expected);
    for v in out {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out_bytes)
}

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn split_sessions_gap_aware_rs(
    midpoints_s: Vec<f64>,
    gap_multiplier: f64,
) -> PyResult<GapSplitResult> {
    split_sessions_gap_aware_core(&midpoints_s, gap_multiplier)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn weighted_exposure_summary_rs(
    starts_s: Vec<f64>,
    exptimes_s: Vec<f64>,
) -> PyResult<(f64, f64, f64, f64)> {
    weighted_exposure_summary_core(&starts_s, &exptimes_s)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn extract_cfa_channel_rs<'py>(
    py: Python<'py>,
    raw_bytes: &[u8],
    h: usize,
    w: usize,
    pattern: &str,
    channel: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = extract_cfa_channel_core(raw_bytes, h, w, pattern, channel)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[cfg(feature = "python-module")]
pub fn register_fits_meta_submodule(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "fits_meta")?;
    sub.add_function(wrap_pyfunction!(split_sessions_gap_aware_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(weighted_exposure_summary_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(extract_cfa_channel_rs, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gap_split_and_weighted_exposure() {
        let mids = [0.0, 10.0, 20.0, 30.0, 75.0, 85.0];
        let (segs, gaps, secs, med, thr) = split_sessions_gap_aware_core(&mids, 3.0).unwrap();
        assert_eq!(segs, vec![vec![0, 1, 2, 3], vec![4, 5]]);
        assert_eq!(gaps, vec![4]);
        assert!((secs[0] - 45.0).abs() < 1e-12);
        assert!((med - 10.0).abs() < 1e-12);
        assert!((thr - 30.0).abs() < 1e-12);

        let (s, e, avg, tot) = weighted_exposure_summary_core(&[0.0, 20.0], &[10.0, 30.0]).unwrap();
        assert!((s - 0.0).abs() < 1e-12);
        assert!((e - 50.0).abs() < 1e-12);
        assert!((tot - 40.0).abs() < 1e-12);
        // (5*10 + 35*30) / 40 = 1100 / 40 = 27.5
        assert!((avg - 27.5).abs() < 1e-12);
    }

    #[test]
    fn test_extract_cfa_l_and_g_bytes() {
        let vals = [100.0_f32, 200.0, 300.0, 400.0];
        let mut raw = Vec::new();
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let out_l = extract_cfa_channel_core(&raw, 2, 2, "RGGB", "CFA_L").unwrap();
        for &b in out_l.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(b);
            assert!((v - 250.0).abs() < 1e-5);
        }
    }
}
