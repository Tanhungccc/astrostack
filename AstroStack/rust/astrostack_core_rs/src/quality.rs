//! AP-35a: Fast binned Radon/Hough satellite trail detection (Chronos D4 zero-extra-read).
//!
//! Operates directly on the in-memory downsampled `float32` frame already loaded by
//! `pre_quality_gate` via zero-copy `rust-numpy` (`PyReadonlyArray2<f32>`) and `rayon`.
//! Compact stars and smooth nebulae are suppressed via 7x7 separable local background
//! subtraction and per-pixel soft saturation clipping so only thin, multi-segment linear
//! streaks trigger `has_satellite_trail = true`.

#![deny(unsafe_code)]

use std::f64::consts::PI;

#[cfg(feature = "python-module")]
use numpy::PyReadonlyArray2;
#[cfg(feature = "python-module")]
use pyo3::prelude::*;
#[cfg(feature = "python-module")]
use pyo3::types::PyDict;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct SatelliteTrailReport {
    pub has_satellite_trail: bool,
    pub trail_score: f64,
    pub angle_deg: f64,
    pub rho_px: f64,
    pub active_frac: f64,
    pub seg_hits: u32,
    pub line_snr: f64,
    pub binned_shape: (usize, usize),
}

fn robust_median_mad(values: &[f32]) -> (f64, f64) {
    let mut fin: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if fin.is_empty() {
        return (0.0, 1e-6);
    }
    let mid = fin.len() / 2;
    fin.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = fin[mid] as f64;
    let mut devs: Vec<f32> = fin
        .iter()
        .map(|&v| ((v as f64 - med).abs()) as f32)
        .collect();
    devs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let sigma = (1.4826 * devs[mid] as f64).max(1e-6);
    (med, sigma)
}

fn box_mean_7x7(src: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut horiz = vec![0.0_f32; h * w];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out_row = &mut horiz[y * w..(y + 1) * w];
        for (x, slot) in out_row.iter_mut().enumerate() {
            let x0 = x.saturating_sub(3);
            let x1 = (x + 4).min(w);
            let mut sum = 0.0_f32;
            let mut cnt = 0_usize;
            for &v in &row[x0..x1] {
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
            *slot = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
        }
    }
    let mut out = vec![0.0_f32; h * w];
    for y in 0..h {
        let y0 = y.saturating_sub(3);
        let y1 = (y + 4).min(h);
        for x in 0..w {
            let mut sum = 0.0_f32;
            for yy in y0..y1 {
                sum += horiz[yy * w + x];
            }
            out[y * w + x] = sum / (y1 - y0) as f32;
        }
    }
    out
}

/// Segment intersection length of line `x*cos(t) + y*sin(t) = rho` with centered box `[-hx, hx] x [-hy, hy]`.
fn chord_interval(cos_t: f64, sin_t: f64, rho: f64, hx: f64, hy: f64) -> Option<(f64, f64)> {
    // Line points: (rho*cos - s*sin, rho*sin + s*cos)
    let mut s_lo = -1e12_f64;
    let mut s_hi = 1e12_f64;

    // -hx <= rho*cos - s*sin <= hx  =>  rho*cos - hx <= s*sin <= rho*cos + hx
    if sin_t.abs() > 1e-9 {
        let a = (rho * cos_t - hx) / sin_t;
        let b = (rho * cos_t + hx) / sin_t;
        s_lo = s_lo.max(a.min(b));
        s_hi = s_hi.min(a.max(b));
    } else if (rho * cos_t).abs() > hx {
        return None;
    }

    // -hy <= rho*sin + s*cos <= hy  =>  -hy - rho*sin <= s*cos <= hy - rho*sin
    if cos_t.abs() > 1e-9 {
        let a = (-hy - rho * sin_t) / cos_t;
        let b = (hy - rho * sin_t) / cos_t;
        s_lo = s_lo.max(a.min(b));
        s_hi = s_hi.min(a.max(b));
    } else if (rho * sin_t).abs() > hy {
        return None;
    }

    if s_hi > s_lo {
        Some((s_lo, s_hi))
    } else {
        None
    }
}

pub fn bin_image_blockmean(
    data: &[f32],
    height: usize,
    width: usize,
    bin_target: usize,
) -> (Vec<f32>, usize, usize) {
    if height == 0 || width == 0 || data.len() < height * width {
        return (Vec::new(), 0, 0);
    }
    let max_side = height.max(width);
    let target = bin_target.max(32);
    let step = (max_side / target).max(1);
    if step == 1 {
        return (data[..height * width].to_vec(), height, width);
    }
    let bh = (height / step).max(1);
    let bw = (width / step).max(1);
    let mut binned = Vec::with_capacity(bh * bw);
    for by in 0..bh {
        let y0 = by * step;
        let y1 = (y0 + step).min(height);
        for bx in 0..bw {
            let x0 = bx * step;
            let x1 = (x0 + step).min(width);
            let mut sum = 0.0_f64;
            let mut cnt = 0_usize;
            for y in y0..y1 {
                let row = &data[y * width..y * width + x1];
                for &v in &row[x0..x1] {
                    if v.is_finite() {
                        sum += v as f64;
                        cnt += 1;
                    }
                }
            }
            binned.push(if cnt > 0 {
                (sum / cnt as f64) as f32
            } else {
                0.0
            });
        }
    }
    (binned, bh, bw)
}

#[derive(Clone, Copy)]
struct ActivePx {
    xc: f64,
    yc: f64,
    w: f64,
    z: f64,
}

pub fn detect_satellite_trail_core(
    data: &[f32],
    height: usize,
    width: usize,
    bin_target: usize,
    n_theta: usize,
) -> SatelliteTrailReport {
    let (binned, bh, bw) = bin_image_blockmean(data, height, width, bin_target);
    if bh < 16 || bw < 16 {
        return SatelliteTrailReport {
            has_satellite_trail: false,
            trail_score: 0.0,
            angle_deg: 0.0,
            rho_px: 0.0,
            active_frac: 0.0,
            seg_hits: 0,
            line_snr: 0.0,
            binned_shape: (bh, bw),
        };
    }

    let local_bg = box_mean_7x7(&binned, bh, bw);
    let mut hp = vec![0.0_f32; bh * bw];
    for i in 0..hp.len() {
        let v = binned[i];
        hp[i] = if v.is_finite() { v - local_bg[i] } else { 0.0 };
    }

    let (_, sigma_hp) = robust_median_mad(&hp);
    let cx = (bw as f64 - 1.0) * 0.5;
    let cy = (bh as f64 - 1.0) * 0.5;
    let mut active = Vec::with_capacity(bh * bw / 16);
    for y in 2..(bh.saturating_sub(2)) {
        for x in 2..(bw.saturating_sub(2)) {
            let z = hp[y * bw + x] as f64 / sigma_hp;
            if z > 2.4 {
                let w = ((z - 2.4) / 2.0).clamp(0.0, 1.0);
                let z_clip = (z - 1.5).clamp(0.0, 6.0);
                active.push(ActivePx {
                    xc: x as f64 - cx,
                    yc: y as f64 - cy,
                    w,
                    z: z_clip,
                });
            }
        }
    }

    let min_chord = (0.30 * (bh.min(bw) as f64)).max(24.0);
    if active.len() < 12 {
        return SatelliteTrailReport {
            has_satellite_trail: false,
            trail_score: 0.0,
            angle_deg: 0.0,
            rho_px: 0.0,
            active_frac: 0.0,
            seg_hits: 0,
            line_snr: 0.0,
            binned_shape: (bh, bw),
        };
    }

    let hx = bw as f64 * 0.5 - 2.0;
    let hy = bh as f64 * 0.5 - 2.0;
    let max_rho = (hx * hx + hy * hy).sqrt();
    let rho_bin_px = 1.5_f64;
    let n_rho = ((2.0 * max_rho / rho_bin_px).ceil() as usize).max(16) + 2;
    let theta_steps = n_theta.max(36);

    #[derive(Clone, Copy)]
    struct BestCand {
        score: f64,
        angle_deg: f64,
        rho_px: f64,
        active_frac: f64,
        seg_hits: u32,
        line_snr: f64,
    }

    let best = (0..theta_steps)
        .into_par_iter()
        .map(|t_idx| {
            let theta = (t_idx as f64) * PI / (theta_steps as f64);
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            let mut sum_w = vec![0.0_f64; n_rho];
            let mut sum_z = vec![0.0_f64; n_rho];
            let mut seg_bits = vec![0_u8; n_rho];
            let mut intervals: Vec<Option<(f64, f64)>> = Vec::with_capacity(n_rho);
            for r_idx in 0..n_rho {
                let rho_center = -max_rho + (r_idx as f64 + 0.5) * rho_bin_px;
                intervals.push(chord_interval(cos_t, sin_t, rho_center, hx, hy));
            }

            for px in &active {
                let rho = px.xc * cos_t + px.yc * sin_t;
                let s = -px.xc * sin_t + px.yc * cos_t;
                let r_pos = (rho + max_rho) / rho_bin_px;
                if r_pos < 0.0 {
                    continue;
                }
                let r_idx = r_pos.floor() as usize;
                // Spread slightly across +/-1 bin (sigma/bin-edge invariance)
                for dr in 0..=1_usize {
                    let ri = r_idx + dr;
                    if ri >= n_rho {
                        break;
                    }
                    let dist = ((rho + max_rho) - (ri as f64 + 0.5) * rho_bin_px).abs();
                    if dist > 1.05 * rho_bin_px {
                        continue;
                    }
                    if let Some((s_lo, s_hi)) = intervals[ri] {
                        let span = (s_hi - s_lo).max(1e-6);
                        let frac = ((s - s_lo) / span).clamp(0.0, 0.999);
                        let seg = (frac * 8.0) as u8;
                        let wt = if dist <= 0.6 * rho_bin_px { 1.0 } else { 0.5 };
                        sum_w[ri] += px.w * wt;
                        sum_z[ri] += px.z * wt;
                        seg_bits[ri] |= 1_u8 << seg;
                    }
                }
            }

            let mut local_best = BestCand {
                score: 0.0,
                angle_deg: 0.0,
                rho_px: 0.0,
                active_frac: 0.0,
                seg_hits: 0,
                line_snr: 0.0,
            };
            for r_idx in 0..n_rho {
                if let Some((s_lo, s_hi)) = intervals[r_idx] {
                    let chord = s_hi - s_lo;
                    if chord < min_chord {
                        continue;
                    }
                    let hits = seg_bits[r_idx].count_ones();
                    if hits < 3 {
                        continue;
                    }
                    let act = (sum_w[r_idx] / chord).min(1.5);
                    let lsnr = sum_z[r_idx] / chord.sqrt();
                    let score = lsnr * (act / 0.5) * (hits as f64 / 8.0);
                    if score > local_best.score {
                        local_best = BestCand {
                            score,
                            angle_deg: theta.to_degrees(),
                            rho_px: -max_rho + (r_idx as f64 + 0.5) * rho_bin_px,
                            active_frac: act,
                            seg_hits: hits,
                            line_snr: lsnr,
                        };
                    }
                }
            }
            local_best
        })
        .reduce(
            || BestCand {
                score: 0.0,
                angle_deg: 0.0,
                rho_px: 0.0,
                active_frac: 0.0,
                seg_hits: 0,
                line_snr: 0.0,
            },
            |a, b| if b.score > a.score { b } else { a },
        );

    let has_trail = best.active_frac >= 0.42 && best.seg_hits >= 5 && best.line_snr >= 6.5;
    SatelliteTrailReport {
        has_satellite_trail: has_trail,
        trail_score: best.score,
        angle_deg: best.angle_deg,
        rho_px: best.rho_px,
        active_frac: best.active_frac,
        seg_hits: best.seg_hits,
        line_snr: best.line_snr,
        binned_shape: (bh, bw),
    }
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (image, bin_target=256, n_theta=180))]
pub fn detect_satellite_trail_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f32>,
    bin_target: usize,
    n_theta: usize,
) -> PyResult<Py<PyAny>> {
    let view = image.as_array();
    let (h, w) = view.dim();
    let report = if let Some(slice) = view.as_slice() {
        py.detach(|| detect_satellite_trail_core(slice, h, w, bin_target, n_theta))
    } else {
        let owned: Vec<f32> = view.iter().copied().collect();
        py.detach(|| detect_satellite_trail_core(&owned, h, w, bin_target, n_theta))
    };

    let d = PyDict::new(py);
    d.set_item("has_satellite_trail", report.has_satellite_trail)?;
    d.set_item("trail_score", report.trail_score)?;
    d.set_item("angle_deg", report.angle_deg)?;
    d.set_item("rho_px", report.rho_px)?;
    d.set_item("active_frac", report.active_frac)?;
    d.set_item("seg_hits", report.seg_hits)?;
    d.set_item("line_snr", report.line_snr)?;
    d.set_item("binned_shape", report.binned_shape)?;
    Ok(d.into_any().unbind())
}

#[cfg(feature = "python-module")]
pub fn register_quality_submodule(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "quality")?;
    sub.add_function(wrap_pyfunction!(detect_satellite_trail_rs, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_starfield(h: usize, w: usize) -> Vec<f32> {
        let mut img = vec![100.0_f32; h * w];
        // Deterministic pseudo-noise + 30 stars + smooth nebula gradient
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for y in 0..h {
            for x in 0..w {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
                let neb = 80.0
                    * (-(((x as f32 - w as f32 * 0.5).powi(2)
                        + (y as f32 - h as f32 * 0.5).powi(2))
                        / 6000.0))
                        .exp();
                img[y * w + x] = 100.0 + neb + u * 8.0;
            }
        }
        for s in 0..35_usize {
            let sx = 15 + (s * 67) % (w - 30);
            let sy = 15 + (s * 43) % (h - 30);
            let peak = 250.0 + (s % 5) as f32 * 400.0;
            for dy in -4_isize..=4 {
                for dx in -4_isize..=4 {
                    let yy = (sy as isize + dy) as usize;
                    let xx = (sx as isize + dx) as usize;
                    let r2 = (dx * dx + dy * dy) as f32;
                    img[yy * w + xx] += peak * (-r2 / 2.2).exp();
                }
            }
        }
        img
    }

    #[test]
    fn test_clean_starfield_and_nebula_no_false_trail() {
        let img = make_starfield(256, 320);
        let rep = detect_satellite_trail_core(&img, 256, 320, 256, 180);
        assert!(
            !rep.has_satellite_trail,
            "False positive satellite trail on clean nebula+starfield: {:?}",
            rep
        );
    }

    #[test]
    fn test_detects_thin_satellite_streak() {
        let (h, w) = (256, 320);
        let mut img = make_starfield(h, w);
        // Inject thin diagonal satellite trail (~35 ADU peak, FWHM ~1.5 px)
        for x in 10..(w - 10) {
            let y_exact = 20.0 + 0.65 * (x as f64);
            let y0 = y_exact.round() as isize;
            for dy in -2_isize..=2 {
                let yy = y0 + dy;
                if yy >= 0 && (yy as usize) < h {
                    let dist = yy as f64 - y_exact;
                    img[(yy as usize) * w + x] += (45.0 * (-dist * dist / 0.8).exp()) as f32;
                }
            }
        }
        let rep = detect_satellite_trail_core(&img, h, w, 256, 180);
        assert!(
            rep.has_satellite_trail,
            "Missed diagonal satellite trail: {:?}",
            rep
        );
        assert!(rep.seg_hits >= 5);
        assert!(rep.active_frac >= 0.42);
    }
}
