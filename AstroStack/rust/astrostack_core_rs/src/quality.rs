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
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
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

// =========================================================================
// AP-37 / Rank 1: Zero-copy star shapes (22x22 inline Bayer) + radial FWHM
// =========================================================================

const WIND_COH_FLOOR: f64 = 0.55;
const WIND_COH_SAT: f64 = 0.85;
const WIND_AB_BASELINE: f64 = 1.28;
const WIND_CENTER_AB_BASELINE: f64 = 1.26;
const WIND_AB_SCALE: f64 = 0.14;
const CORE_MASK_RADIUS_PX: f64 = 4.8;
const ANNULUS_R_MIN_PX: f64 = 6.0;
const ANNULUS_R_MAX_PX: f64 = 7.5;
const STAMP_HALF_PX: usize = 7;
const STAMP_SPAN: usize = 2 * STAMP_HALF_PX + 1; // 15
const PATCH_HALF_CROP: usize = 10;
const PATCH_SPAN: usize = 2 * PATCH_HALF_CROP + 2; // 22

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayerPattern {
    Mono,
    Grbg,
    Rggb,
    Bggr,
    Gbrg,
}

impl BayerPattern {
    pub fn parse(pattern: Option<&str>) -> Result<Self, String> {
        match pattern {
            None => Ok(Self::Mono),
            Some(s) => match s.trim().to_ascii_uppercase().as_str() {
                "" | "MONO" | "NONE" => Ok(Self::Mono),
                "GRBG" => Ok(Self::Grbg),
                "RGGB" => Ok(Self::Rggb),
                "BGGR" => Ok(Self::Bggr),
                "GBRG" => Ok(Self::Gbrg),
                other => Err(format!("Unsupported Bayer pattern: {other}")),
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct StarShapeFwhmReport {
    pub n_measured: usize,
    pub median_ab: f64,
    pub median_ellipticity: f64,
    pub theta_coh: f64,
    pub central_ab: f64,
    pub roundness_score: f64,
    pub median_fwhm: f64,
}

impl Default for StarShapeFwhmReport {
    fn default() -> Self {
        Self {
            n_measured: 0,
            median_ab: 1.0,
            median_ellipticity: 0.0,
            theta_coh: 0.0,
            central_ab: 1.0,
            roundness_score: 1.0,
            median_fwhm: 0.0,
        }
    }
}

/// Exact NumPy-compatible median (`(lo + hi) * 0.5` on even length) via quickselect.
pub fn exact_median_f64(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = vals[mid];
    if n % 2 == 1 {
        hi
    } else {
        let mut lo = f64::NEG_INFINITY;
        for &v in &vals[..mid] {
            if v > lo {
                lo = v;
            }
        }
        0.5 * (lo + hi)
    }
}

pub fn compute_roundness_score_core(
    median_ab: f64,
    theta_coh: f64,
    central_ab: Option<f64>,
    n_measured: usize,
) -> f64 {
    if n_measured < 5 || !median_ab.is_finite() || !theta_coh.is_finite() {
        return 1.0;
    }
    let coh_w = ((theta_coh - WIND_COH_FLOOR) / (WIND_COH_SAT - WIND_COH_FLOOR)).clamp(0.0, 1.0);
    if coh_w <= 0.0 {
        return 1.0;
    }
    let cab = match central_ab {
        Some(v) if v.is_finite() => v,
        _ => median_ab,
    };
    let ex1 = (median_ab - WIND_AB_BASELINE).max(0.0);
    let ex2 = (cab - WIND_CENTER_AB_BASELINE).max(0.0) * 0.9;
    let excess = ex1.max(ex2);
    if excess <= 0.0 {
        return 1.0;
    }
    let ratio = excess / WIND_AB_SCALE;
    let penalty = (-(ratio * ratio) * (0.5 + 1.5 * coh_w)).exp();
    penalty.clamp(0.10, 1.0)
}

#[inline]
fn reflect_idx_22(i: isize) -> usize {
    if i < 0 {
        (-i) as usize
    } else if i >= PATCH_SPAN as isize {
        2 * (PATCH_SPAN - 1) - (i as usize)
    } else {
        i as usize
    }
}

/// Convert a 22x22 CFA patch into a bilinear-interpolated GRBG Green plane on the stack.
/// Matches `convert_pattern_to_grbg` + `debayer_grbg_bilinear[..., 1]` bit-for-bit.
fn extract_patch_green_22x22(raw: &[f32; PATCH_SPAN * PATCH_SPAN], pattern: BayerPattern) -> [f32; PATCH_SPAN * PATCH_SPAN] {
    if pattern == BayerPattern::Mono {
        return *raw;
    }
    let mut grbg = [0.0_f32; PATCH_SPAN * PATCH_SPAN];
    if pattern == BayerPattern::Grbg {
        grbg = *raw;
    } else {
        let map: [usize; 4] = match pattern {
            BayerPattern::Rggb => [2, 0, 3, 1],
            BayerPattern::Bggr => [1, 3, 0, 2],
            BayerPattern::Gbrg => [0, 2, 1, 3],
            BayerPattern::Mono | BayerPattern::Grbg => [0, 1, 2, 3],
        };
        for by in 0..(PATCH_SPAN / 2) {
            let r0 = by * 2;
            let r1 = r0 + 1;
            for bx in 0..(PATCH_SPAN / 2) {
                let c0 = bx * 2;
                let c1 = c0 + 1;
                let quad = [
                    raw[r0 * PATCH_SPAN + c0],
                    raw[r0 * PATCH_SPAN + c1],
                    raw[r1 * PATCH_SPAN + c0],
                    raw[r1 * PATCH_SPAN + c1],
                ];
                grbg[r0 * PATCH_SPAN + c0] = quad[map[0]];
                grbg[r0 * PATCH_SPAN + c1] = quad[map[1]];
                grbg[r1 * PATCH_SPAN + c0] = quad[map[2]];
                grbg[r1 * PATCH_SPAN + c1] = quad[map[3]];
            }
        }
    }

    let mut green = [0.0_f32; PATCH_SPAN * PATCH_SPAN];
    for r in 0..PATCH_SPAN {
        let ru = reflect_idx_22(r as isize - 1);
        let rd = reflect_idx_22(r as isize + 1);
        for c in 0..PATCH_SPAN {
            let idx = r * PATCH_SPAN + c;
            if (r % 2) == (c % 2) {
                green[idx] = grbg[idx];
            } else if r % 2 == 0 {
                // red site in GRBG -> horizontal G average
                let cl = reflect_idx_22(c as isize - 1);
                let cr = reflect_idx_22(c as isize + 1);
                green[idx] = (grbg[r * PATCH_SPAN + cl] + grbg[r * PATCH_SPAN + cr]) * 0.5_f32;
            } else {
                // blue site in GRBG -> vertical G average
                green[idx] = (grbg[ru * PATCH_SPAN + c] + grbg[rd * PATCH_SPAN + c]) * 0.5_f32;
            }
        }
    }
    green
}

pub fn measure_star_shapes_core<F>(
    get_px: F,
    height: usize,
    width: usize,
    positions: &[[f64; 2]],
    small_shape: (usize, usize),
    pattern: BayerPattern,
    sat_limit: Option<f64>,
    max_stars_measure: usize,
) -> StarShapeFwhmReport
where
    F: Fn(usize, usize) -> f32,
{
    let (sh, sw) = small_shape;
    if sh == 0 || sw == 0 || height < 24 || width < 24 || positions.is_empty() {
        return StarShapeFwhmReport::default();
    }

    let sx = width as f64 / sw as f64;
    let sy = height as f64 / sh as f64;

    // Fast stride-4 sky baseline & MAD
    let mut fin_view: Vec<f64> = Vec::with_capacity(height.div_ceil(4) * width.div_ceil(4));
    let mut max_est = f64::NEG_INFINITY;
    for y in (0..height).step_by(4) {
        for x in (0..width).step_by(4) {
            let v = get_px(y, x) as f64;
            if v.is_finite() {
                if v > max_est {
                    max_est = v;
                }
                fin_view.push(v);
            }
        }
    }
    if fin_view.is_empty() {
        return StarShapeFwhmReport::default();
    }
    let sky_est = exact_median_f64(&mut fin_view);
    let mut devs: Vec<f64> = fin_view.iter().map(|&v| (v - sky_est).abs()).collect();
    let sig_est = (1.4826 * exact_median_f64(&mut devs)).max(1e-4);
    let sat_lim = sat_limit.unwrap_or(if max_est > 20000.0 {
        52000.0
    } else {
        f64::INFINITY
    });

    // Precompute annulus/core masks & local coordinates for the 15x15 stamp
    let mut is_core = [false; STAMP_SPAN * STAMP_SPAN];
    let mut is_annulus = [false; STAMP_SPAN * STAMP_SPAN];
    let mut xx_lut = [0.0_f64; STAMP_SPAN * STAMP_SPAN];
    let mut yy_lut = [0.0_f64; STAMP_SPAN * STAMP_SPAN];
    let mut ann_count = 0_usize;
    for r in 0..STAMP_SPAN {
        let dy = r as f64 - STAMP_HALF_PX as f64;
        for c in 0..STAMP_SPAN {
            let dx = c as f64 - STAMP_HALF_PX as f64;
            let rr = dy.hypot(dx);
            let idx = r * STAMP_SPAN + c;
            xx_lut[idx] = dx;
            yy_lut[idx] = dy;
            is_core[idx] = rr <= CORE_MASK_RADIUS_PX;
            if (ANNULUS_R_MIN_PX..=ANNULUS_R_MAX_PX).contains(&rr) {
                is_annulus[idx] = true;
                ann_count += 1;
            }
        }
    }

    let n_check = positions.len().min(max_stars_measure);
    let mut rows: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(n_check);
    let mut raw_buf = [0.0_f32; PATCH_SPAN * PATCH_SPAN];
    let mut ann_buf: Vec<f64> = Vec::with_capacity(ann_count);
    let mut ann_dev_buf: Vec<f64> = Vec::with_capacity(ann_count);
    let mut patch_buf = [0.0_f64; STAMP_SPAN * STAMP_SPAN];

    for pos in &positions[..n_check] {
        let px_s = pos[0];
        let py_s = pos[1];
        let cx0 = (px_s * sx).round_ties_even() as isize;
        let cy0 = (py_s * sy).round_ties_even() as isize;
        let x0 = (cx0 - PATCH_HALF_CROP as isize) & !1;
        let y0 = (cy0 - PATCH_HALF_CROP as isize) & !1;
        if x0 < 0
            || y0 < 0
            || (x0 as usize) + PATCH_SPAN > width
            || (y0 as usize) + PATCH_SPAN > height
        {
            continue;
        }
        let ux0 = x0 as usize;
        let uy0 = y0 as usize;
        let mut valid_patch = true;
        for r in 0..PATCH_SPAN {
            for c in 0..PATCH_SPAN {
                let v = get_px(uy0 + r, ux0 + c);
                if !v.is_finite() || (v as f64) >= sat_lim {
                    valid_patch = false;
                    break;
                }
                raw_buf[r * PATCH_SPAN + c] = v;
            }
            if !valid_patch {
                break;
            }
        }
        if !valid_patch {
            continue;
        }

        let g = extract_patch_green_22x22(&raw_buf, pattern);
        let mut best_val = f32::NEG_INFINITY;
        let mut best_iy = 0_usize;
        let mut best_ix = 0_usize;
        for iy in 0..12 {
            for ix in 0..12 {
                let val = g[(5 + iy) * PATCH_SPAN + (5 + ix)];
                if val > best_val {
                    best_val = val;
                    best_iy = iy;
                    best_ix = ix;
                }
            }
        }
        let px_c = 5 + best_ix;
        let py_c = 5 + best_iy;
        if px_c < STAMP_HALF_PX
            || py_c < STAMP_HALF_PX
            || px_c + STAMP_HALF_PX + 1 > PATCH_SPAN
            || py_c + STAMP_HALF_PX + 1 > PATCH_SPAN
        {
            continue;
        }

        ann_buf.clear();
        for r in 0..STAMP_SPAN {
            let sr = py_c - STAMP_HALF_PX + r;
            for c in 0..STAMP_SPAN {
                let sc = px_c - STAMP_HALF_PX + c;
                let idx = r * STAMP_SPAN + c;
                let v = g[sr * PATCH_SPAN + sc] as f64;
                patch_buf[idx] = v;
                if is_annulus[idx] {
                    ann_buf.push(v);
                }
            }
        }
        let b_loc = exact_median_f64(&mut ann_buf);
        ann_dev_buf.clear();
        for &v in &ann_buf {
            ann_dev_buf.push((v - b_loc).abs());
        }
        let ann_sig = (1.4826 * exact_median_f64(&mut ann_dev_buf))
            .max(sig_est)
            .max(1e-4);

        let mut pk = 0.0_f64;
        for val in &mut patch_buf {
            *val = (*val - b_loc).max(0.0);
        }
        for r in 5..10 {
            for c in 5..10 {
                let v = patch_buf[r * STAMP_SPAN + c];
                if v > pk {
                    pk = v;
                }
            }
        }
        if pk < 15.0 * ann_sig {
            continue;
        }

        let thresh = 0.12 * pk;
        let mut s_w = 0.0_f64;
        let mut sx_w = 0.0_f64;
        let mut sy_w = 0.0_f64;
        for i in 0..(STAMP_SPAN * STAMP_SPAN) {
            if is_core[i] && patch_buf[i] > thresh {
                let w = patch_buf[i];
                s_w += w;
                sx_w += w * xx_lut[i];
                sy_w += w * yy_lut[i];
            }
        }
        if s_w <= 0.0 {
            continue;
        }
        let mx = sx_w / s_w;
        let my = sy_w / s_w;
        if mx.abs().max(my.abs()) > 3.2 {
            continue;
        }

        let mut ixx_s = 0.0_f64;
        let mut iyy_s = 0.0_f64;
        let mut ixy_s = 0.0_f64;
        for i in 0..(STAMP_SPAN * STAMP_SPAN) {
            if is_core[i] && patch_buf[i] > thresh {
                let w = patch_buf[i];
                let dx = xx_lut[i] - mx;
                let dy = yy_lut[i] - my;
                ixx_s += w * dx * dx;
                iyy_s += w * dy * dy;
                ixy_s += w * dx * dy;
            }
        }
        let ixx = ixx_s / s_w;
        let iyy = iyy_s / s_w;
        let ixy = ixy_s / s_w;
        let tr = ixx + iyy;
        let disc = ((ixx - iyy) * (ixx - iyy) + 4.0 * ixy * ixy).max(0.0);
        let root = disc.sqrt();
        let lam1 = (0.5 * (tr + root)).max(1e-6);
        let lam2 = (0.5 * (tr - root)).max(1e-6);
        let ab = (lam1 / lam2).sqrt();
        let theta_deg = (0.5 * (2.0 * ixy).atan2(ixx - iyy)).to_degrees();
        rows.push(((ux0 + px_c) as f64 + mx, (uy0 + py_c) as f64 + my, ab, theta_deg));
    }

    if rows.len() < 5 {
        if rows.is_empty() {
            return StarShapeFwhmReport::default();
        }
        let mut abs_v: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let med_ab = exact_median_f64(&mut abs_v);
        return StarShapeFwhmReport {
            n_measured: rows.len(),
            median_ab: med_ab,
            median_ellipticity: (1.0 - 1.0 / med_ab).max(0.0),
            theta_coh: 0.0,
            central_ab: med_ab,
            roundness_score: 1.0,
            median_fwhm: 0.0,
        };
    }

    let mut abs_arr: Vec<f64> = Vec::with_capacity(rows.len());
    let mut cos_sum = 0.0_f64;
    let mut sin_sum = 0.0_f64;
    let mut c_abs: Vec<f64> = Vec::with_capacity(rows.len());
    let w_f = width as f64;
    let h_f = height as f64;
    for &(rx, ry, ab, th_deg) in &rows {
        abs_arr.push(ab);
        let a2 = 2.0 * th_deg.to_radians();
        cos_sum += a2.cos();
        sin_sum += a2.sin();
        if (rx - 0.5 * w_f).abs() < 0.30 * w_f && (ry - 0.5 * h_f).abs() < 0.30 * h_f {
            c_abs.push(ab);
        }
    }
    let coh = (cos_sum / rows.len() as f64).hypot(sin_sum / rows.len() as f64);
    let med_ab = exact_median_f64(&mut abs_arr);
    let cen_ab = if c_abs.is_empty() {
        med_ab
    } else {
        exact_median_f64(&mut c_abs)
    };
    let rnd = compute_roundness_score_core(med_ab, coh, Some(cen_ab), rows.len());
    StarShapeFwhmReport {
        n_measured: rows.len(),
        median_ab: med_ab,
        median_ellipticity: (1.0 - 1.0 / med_ab).max(0.0),
        theta_coh: coh,
        central_ab: cen_ab,
        roundness_score: rnd,
        median_fwhm: 0.0,
    }
}

/// Measure radial-profile median FWHM matching `quality_score.median_fwhm_from_positions`
/// + `quality.fwhm.measure_fwhm_profile(..., num_bins=80)`.
pub fn median_fwhm_from_positions_core<F>(
    get_px: F,
    height: usize,
    width: usize,
    stars: &[[f64; 3]],
) -> f64
where
    F: Fn(usize, usize) -> f64,
{
    if height == 0 || width == 0 || stars.is_empty() {
        return 0.0;
    }
    let unsat: Vec<[f64; 3]> = stars.iter().copied().filter(|s| s[2] < 0.98).collect();
    let src = if unsat.len() >= 3 {
        unsat.as_slice()
    } else {
        stars
    };
    let used = &src[..src.len().min(20)];
    let mut fwhm_values: Vec<f64> = Vec::with_capacity(used.len());
    const NUM_BINS: usize = 80;
    let mut counts = [0_usize; NUM_BINS];
    let mut sums = [0.0_f64; NUM_BINS];
    let mut bin_edges = [0.0_f64; NUM_BINS + 1];

    for (idx, star) in used.iter().enumerate() {
        let mut nearest = 32.0_f64;
        if used.len() > 1 {
            let mut min_d = f64::INFINITY;
            for (j, other) in used.iter().enumerate() {
                if j == idx {
                    continue;
                }
                let d = (other[0] - star[0]).hypot(other[1] - star[1]);
                if d > 0.0 && d < min_d {
                    min_d = d;
                }
            }
            if min_d.is_finite() {
                nearest = min_d;
            }
        }
        let size = (2 * ((nearest / 2.0).floor() as usize) + 1).clamp(9, 32);
        let half = (size / 2) as isize;
        let y_min = (star[1].round_ties_even() as isize - half)
            .max(0)
            .min(height.saturating_sub(size) as isize) as usize;
        let x_min = (star[0].round_ties_even() as isize - half)
            .max(0)
            .min(width.saturating_sub(size) as isize) as usize;
        let y_max = (y_min + size).min(height);
        let x_max = (x_min + size).min(width);
        let sh = y_max - y_min;
        let sw = x_max - x_min;
        if sh == 0 || sw == 0 {
            continue;
        }
        let cx = star[0] - x_min as f64;
        let cy = star[1] - y_min as f64;
        let max_r = cx
            .min(cy)
            .min(sw as f64 - cx)
            .min(sh as f64 - cy)
            .max(1.0);
        for (k, slot) in bin_edges.iter_mut().enumerate() {
            *slot = (k as f64) * max_r / (NUM_BINS as f64);
        }
        counts.fill(0);
        sums.fill(0.0);
        for ry in 0..sh {
            let dy = ry as f64 - cy;
            for rx in 0..sw {
                let dx = rx as f64 - cx;
                let r = dx.hypot(dy);
                let pos = bin_edges.partition_point(|&e| e <= r);
                if (1..=NUM_BINS).contains(&pos) {
                    let b = pos - 1;
                    counts[b] += 1;
                    sums[b] += get_px(y_min + ry, x_min + rx);
                }
            }
        }

        let mut radii: Vec<f64> = Vec::with_capacity(NUM_BINS);
        let mut profile: Vec<f64> = Vec::with_capacity(NUM_BINS);
        for b in 0..NUM_BINS {
            if counts[b] > 0 {
                radii.push(0.5 * (bin_edges[b] + bin_edges[b + 1]));
                profile.push(sums[b] / counts[b] as f64);
            }
        }
        if profile.len() < 3 {
            continue;
        }
        let mut peak = f64::NEG_INFINITY;
        for &p in &profile {
            if p > peak {
                peak = p;
            }
        }
        let tail_start = profile.len().saturating_sub(5);
        let mut tail: Vec<f64> = profile[tail_start..].to_vec();
        let bg = exact_median_f64(&mut tail);
        let half_max = bg + 0.5 * (peak - bg);

        let above: Vec<bool> = profile.iter().map(|&p| p >= half_max).collect();
        let n_above: usize = above.iter().filter(|&&b| b).count();
        if n_above < 2 {
            continue;
        }
        let mut rising: Vec<usize> = Vec::new();
        let mut falling: Vec<usize> = Vec::new();
        for i in 0..(above.len() - 1) {
            let d = (above[i + 1] as i8) - (above[i] as i8);
            if d == 1 {
                rising.push(i);
            } else if d == -1 {
                falling.push(i);
            }
        }
        let mut fwhm_meas: Vec<f64> = Vec::new();
        for (&r_idx, &f_idx) in rising.iter().zip(falling.iter()) {
            if r_idx < f_idx {
                let r_left = if r_idx + 1 < profile.len() {
                    let (r1, p1) = (radii[r_idx], profile[r_idx]);
                    let (r2, p2) = (radii[r_idx + 1], profile[r_idx + 1]);
                    if (p2 - p1).abs() > 1e-6 {
                        r1 + (half_max - p1) * (r2 - r1) / (p2 - p1)
                    } else {
                        r1
                    }
                } else {
                    radii[r_idx]
                };
                let r_right = if f_idx + 1 < profile.len() {
                    let (r1, p1) = (radii[f_idx], profile[f_idx]);
                    let (r2, p2) = (radii[f_idx + 1], profile[f_idx + 1]);
                    if (p2 - p1).abs() > 1e-6 {
                        r1 + (half_max - p1) * (r2 - r1) / (p2 - p1)
                    } else {
                        r1
                    }
                } else {
                    radii[f_idx]
                };
                let w_fwhm = 2.0 * (r_right - r_left);
                if w_fwhm > 0.0 {
                    fwhm_meas.push(w_fwhm);
                }
            }
        }
        let fwhm = if !fwhm_meas.is_empty() {
            exact_median_f64(&mut fwhm_meas)
        } else {
            let mut best_idx = 0_usize;
            let mut best_diff = f64::INFINITY;
            for (i, &p) in profile.iter().enumerate() {
                let d = (p - half_max).abs();
                if d < best_diff {
                    best_diff = d;
                    best_idx = i;
                }
            }
            2.0 * radii[best_idx]
        };
        if (0.5..=25.0).contains(&fwhm) {
            fwhm_values.push(fwhm);
        }
    }
    if fwhm_values.is_empty() {
        0.0
    } else {
        exact_median_f64(&mut fwhm_values)
    }
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(
    name = "measure_star_shapes_and_fwhm",
    signature = (
        image,
        positions,
        small_shape,
        *,
        cfa_pattern=None,
        sat_limit=None,
        max_stars_measure=120,
        fwhm_image=None,
        fwhm_stars=None
    )
)]
pub fn measure_star_shapes_and_fwhm_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f32>,
    positions: PyReadonlyArray2<'py, f64>,
    small_shape: (usize, usize),
    cfa_pattern: Option<&str>,
    sat_limit: Option<f64>,
    max_stars_measure: usize,
    fwhm_image: Option<PyReadonlyArray2<'py, f64>>,
    fwhm_stars: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Py<PyAny>> {
    let pattern = BayerPattern::parse(cfa_pattern)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let pos_view = positions.as_array();
    if pos_view.ndim() != 2 || (pos_view.shape()[0] > 0 && pos_view.shape()[1] < 2) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "positions must have shape (N, 2)",
        ));
    }
    let mut pos_vec: Vec<[f64; 2]> = Vec::with_capacity(pos_view.shape()[0]);
    for row in pos_view.rows() {
        pos_vec.push([row[0], row[1]]);
    }

    let fwhm_stars_vec: Option<Vec<[f64; 3]>> = match &fwhm_stars {
        Some(fs) => {
            let fv = fs.as_array();
            if fv.ndim() != 2 || (fv.shape()[0] > 0 && fv.shape()[1] < 3) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "fwhm_stars must have shape (M, 3)",
                ));
            }
            let mut v = Vec::with_capacity(fv.shape()[0]);
            for row in fv.rows() {
                v.push([row[0], row[1], row[2]]);
            }
            Some(v)
        }
        None => None,
    };

    let img_view = image.as_array();
    let (h, w) = img_view.dim();
    let fwhm_view = fwhm_image.as_ref().map(|a| a.as_array());

    let report = py.detach(|| {
        let mut rep = if let Some(slice) = img_view.as_slice() {
            measure_star_shapes_core(
                |y, x| slice[y * w + x],
                h,
                w,
                &pos_vec,
                small_shape,
                pattern,
                sat_limit,
                max_stars_measure,
            )
        } else {
            measure_star_shapes_core(
                |y, x| img_view[[y, x]],
                h,
                w,
                &pos_vec,
                small_shape,
                pattern,
                sat_limit,
                max_stars_measure,
            )
        };
        if let (Some(fv), Some(fs_v)) = (&fwhm_view, &fwhm_stars_vec) {
            let (fh, fw) = fv.dim();
            rep.median_fwhm = if let Some(fslice) = fv.as_slice() {
                median_fwhm_from_positions_core(|y, x| fslice[y * fw + x], fh, fw, fs_v)
            } else {
                median_fwhm_from_positions_core(|y, x| fv[[y, x]], fh, fw, fs_v)
            };
        }
        rep
    });

    let d = PyDict::new(py);
    d.set_item("n_measured", report.n_measured)?;
    d.set_item("median_ab", report.median_ab)?;
    d.set_item("median_ellipticity", report.median_ellipticity)?;
    d.set_item("theta_coh", report.theta_coh)?;
    d.set_item("central_ab", report.central_ab)?;
    d.set_item("roundness_score", report.roundness_score)?;
    d.set_item("median_fwhm", report.median_fwhm)?;
    Ok(d.into_any().unbind())
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(name = "median_fwhm_from_positions", signature = (image, stars))]
pub fn median_fwhm_from_positions_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f64>,
    stars: PyReadonlyArray2<'py, f64>,
) -> PyResult<f64> {
    let sv = stars.as_array();
    if sv.ndim() != 2 || (sv.shape()[0] > 0 && sv.shape()[1] < 3) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "stars must have shape (N, 3)",
        ));
    }
    let mut stars_vec = Vec::with_capacity(sv.shape()[0]);
    for row in sv.rows() {
        stars_vec.push([row[0], row[1], row[2]]);
    }
    let iv = image.as_array();
    let (h, w) = iv.dim();
    let out = py.detach(|| {
        if let Some(slice) = iv.as_slice() {
            median_fwhm_from_positions_core(|y, x| slice[y * w + x], h, w, &stars_vec)
        } else {
            median_fwhm_from_positions_core(|y, x| iv[[y, x]], h, w, &stars_vec)
        }
    });
    Ok(out)
}

#[inline]
fn exact_median_f32(vals: &mut [f32]) -> f64 {
    let n = vals.len();
    debug_assert!(n > 0);
    let mid = n / 2;
    let (_, hi_ref, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = *hi_ref;
    if n.is_multiple_of(2) {
        let lo = vals[..mid]
            .iter()
            .copied()
            .max_by(|a, b| a.total_cmp(b))
            .unwrap_or(hi);
        (0.5_f32 * (lo + hi)) as f64
    } else {
        hi as f64
    }
}

#[inline]
fn median_and_mad_from_hist(hist: &[u32; 65536], total: usize) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let rank_hi = total / 2;
    let rank_lo = if total.is_multiple_of(2) {
        rank_hi - 1
    } else {
        rank_hi
    };
    let mut acc = 0_usize;
    let mut val_lo = 0_u16;
    let mut found_lo = false;
    let mut val_hi = 0_u16;
    for (k, &cnt) in hist.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        acc += cnt as usize;
        if !found_lo && acc > rank_lo {
            val_lo = k as u16;
            found_lo = true;
        }
        if acc > rank_hi {
            val_hi = k as u16;
            break;
        }
    }
    let half_int = !((val_lo as u32 + val_hi as u32).is_multiple_of(2));
    let m_base = ((val_lo as u32 + val_hi as u32) / 2) as isize;

    let mut acc_mad = 0_usize;
    let mut mad_lo = 0.0_f64;
    let mut got_lo = false;
    let mut mad_hi = 0.0_f64;

    if half_int {
        // median = m_base + 0.5 => distances are step + 0.5 for step = 0, 1, ...
        for step in 0..=65535_isize {
            let left = m_base - step;
            let right = m_base + 1 + step;
            if left < 0 && right > 65535 {
                break;
            }
            let c_l = if left >= 0 { hist[left as usize] as usize } else { 0 };
            let c_r = if right <= 65535 { hist[right as usize] as usize } else { 0 };
            let c = c_l + c_r;
            if c == 0 {
                continue;
            }
            let dist = step as f64 + 0.5;
            acc_mad += c;
            if !got_lo && acc_mad > rank_lo {
                mad_lo = dist;
                got_lo = true;
            }
            if acc_mad > rank_hi {
                mad_hi = dist;
                break;
            }
        }
    } else {
        // median = m_base (exact integer) => distances are 0, 1, 2, ...
        let c0 = hist[m_base as usize] as usize;
        if c0 > 0 {
            acc_mad += c0;
            if acc_mad > rank_lo {
                mad_lo = 0.0;
                got_lo = true;
            }
            if acc_mad > rank_hi {
                return 0.0;
            }
        }
        for step in 1..=65535_isize {
            let left = m_base - step;
            let right = m_base + step;
            if left < 0 && right > 65535 {
                break;
            }
            let c_l = if left >= 0 { hist[left as usize] as usize } else { 0 };
            let c_r = if right <= 65535 { hist[right as usize] as usize } else { 0 };
            let c = c_l + c_r;
            if c == 0 {
                continue;
            }
            let dist = step as f64;
            acc_mad += c;
            if !got_lo && acc_mad > rank_lo {
                mad_lo = dist;
                got_lo = true;
            }
            if acc_mad > rank_hi {
                mad_hi = dist;
                break;
            }
        }
    }
    let mad = if total.is_multiple_of(2) {
        0.5 * (mad_lo + mad_hi)
    } else {
        mad_hi
    };
    (mad * 1.4826) as f32
}

/// Exact per-colour-class MAD floors `[c00, c01, c10, c11]` for a 2D `u16` CFA mosaic.
pub fn class_mads_cfa_u16_core(grid: &[u16], h: usize, w: usize) -> [f32; 4] {
    if h == 0 || w == 0 || grid.len() < h * w {
        return [0.0; 4];
    }
    // Split into coarse horizontal bands aligned to 2-row Bayer periods.
    let band_rows = (h / 8).max(64);
    let band_rows = if band_rows.is_multiple_of(2) {
        band_rows
    } else {
        band_rows + 1
    };
    let n_bands = h.div_ceil(band_rows);
    let band_hists: Vec<(Vec<u32>, [usize; 4])> = (0..n_bands)
        .into_par_iter()
        .map(|bi| {
            let y0 = bi * band_rows;
            let y1 = (y0 + band_rows).min(h);
            let mut hists = vec![0_u32; 4 * 65536];
            let mut counts = [0_usize; 4];
            for y in y0..y1 {
                let row = &grid[y * w..(y + 1) * w];
                let r_off = (y & 1) * 2;
                let base0 = r_off * 65536;
                let base1 = (r_off + 1) * 65536;
                let pairs = w / 2;
                for p in 0..pairs {
                    let v0 = row[2 * p] as usize;
                    let v1 = row[2 * p + 1] as usize;
                    hists[base0 + v0] += 1;
                    hists[base1 + v1] += 1;
                }
                counts[r_off] += pairs;
                counts[r_off + 1] += pairs;
                if w % 2 == 1 {
                    let v0 = row[w - 1] as usize;
                    hists[base0 + v0] += 1;
                    counts[r_off] += 1;
                }
            }
            (hists, counts)
        })
        .collect();

    let mut merged = vec![0_u32; 4 * 65536];
    let mut totals = [0_usize; 4];
    for (bh, bc) in band_hists {
        for (dst, src) in merged.iter_mut().zip(bh.iter()) {
            *dst += *src;
        }
        for c in 0..4 {
            totals[c] += bc[c];
        }
    }
    let out_vec: Vec<f32> = (0..4)
        .into_par_iter()
        .map(|cls| {
            let start = cls * 65536;
            let hist_slice: &[u32; 65536] = merged[start..start + 65536]
                .try_into()
                .expect("fixed 65536 histogram");
            median_and_mad_from_hist(hist_slice, totals[cls])
        })
        .collect();
    [out_vec[0], out_vec[1], out_vec[2], out_vec[3]]
}

/// Exact per-colour-class MAD floors `[c00, c01, c10, c11]` for a 2D `f32` CFA mosaic.
pub fn class_mads_cfa_f32_core(grid: &[f32], h: usize, w: usize) -> [f32; 4] {
    if h == 0 || w == 0 || grid.len() < h * w {
        return [0.0; 4];
    }
    let out_vec: Vec<f32> = (0..4)
        .into_par_iter()
        .map(|cls| {
            let r0 = cls / 2;
            let c0 = cls % 2;
            let cap = h.div_ceil(2) * w.div_ceil(2);
            let mut vals: Vec<f32> = Vec::with_capacity(cap);
            for y in (r0..h).step_by(2) {
                let row = &grid[y * w..(y + 1) * w];
                for x in (c0..w).step_by(2) {
                    let v = row[x];
                    if v.is_finite() {
                        vals.push(v);
                    }
                }
            }
            if vals.is_empty() {
                return 0.0;
            }
            let med = exact_median_f32(&mut vals);
            let med_f32 = med as f32;
            for v in &mut vals {
                *v = (*v - med_f32).abs();
            }
            let mad = exact_median_f32(&mut vals);
            (mad * 1.4826) as f32
        })
        .collect();
    [out_vec[0], out_vec[1], out_vec[2], out_vec[3]]
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(name = "class_mads_cfa_u16")]
fn class_mads_cfa_u16_rs<'py>(
    py: Python<'py>,
    mosaic: numpy::PyReadonlyArray2<'py, u16>,
) -> PyResult<Vec<f32>> {
    let view = mosaic.as_array();
    let (h, w) = view.dim();
    let flat: std::borrow::Cow<'_, [u16]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect::<Vec<u16>>()),
    };
    let out = py.detach(|| class_mads_cfa_u16_core(&flat, h, w));
    Ok(out.to_vec())
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(name = "class_mads_cfa_f32")]
fn class_mads_cfa_f32_rs<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, f32>,
) -> PyResult<Vec<f32>> {
    let view = mosaic.as_array();
    let (h, w) = view.dim();
    let flat: std::borrow::Cow<'_, [f32]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect::<Vec<f32>>()),
    };
    let out = py.detach(|| class_mads_cfa_f32_core(&flat, h, w));
    Ok(out.to_vec())
}

// =========================================================================
// Phase B2: Screening stats (CFA class medians + frame_stats 2D) &
//           zero-GPU clean green superpixel extraction for registration
// =========================================================================

#[inline]
fn median_from_hist_u16(hist: &[u32; 65536], total: usize) -> f64 {
    if total == 0 {
        return f64::NAN;
    }
    let rank_hi = total / 2;
    let rank_lo = if total.is_multiple_of(2) {
        rank_hi - 1
    } else {
        rank_hi
    };
    let mut acc = 0_usize;
    let mut val_lo = 0_u16;
    let mut found_lo = false;
    let mut val_hi = 0_u16;
    for (k, &cnt) in hist.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        acc += cnt as usize;
        if !found_lo && acc > rank_lo {
            val_lo = k as u16;
            found_lo = true;
        }
        if acc > rank_hi {
            val_hi = k as u16;
            break;
        }
    }
    0.5 * (val_lo as f64 + val_hi as f64)
}

#[inline]
fn mad_only_from_hist_u16(hist: &[u32; 65536], total: usize, med: f64) -> f64 {
    if total == 0 || !med.is_finite() {
        return f64::NAN;
    }
    let rank_hi = total / 2;
    let rank_lo = if total.is_multiple_of(2) {
        rank_hi - 1
    } else {
        rank_hi
    };
    let dbl = (med * 2.0).round() as isize;
    let half_int = dbl % 2 != 0;
    let m_base = dbl / 2;

    let mut acc_mad = 0_usize;
    let mut mad_lo = 0.0_f64;
    let mut got_lo = false;
    let mut mad_hi = 0.0_f64;

    if half_int {
        for step in 0..=65535_isize {
            let left = m_base - step;
            let right = m_base + 1 + step;
            if left < 0 && right > 65535 {
                break;
            }
            let c_l = if left >= 0 { hist[left as usize] as usize } else { 0 };
            let c_r = if right <= 65535 { hist[right as usize] as usize } else { 0 };
            let c = c_l + c_r;
            if c == 0 {
                continue;
            }
            let dist = step as f64 + 0.5;
            acc_mad += c;
            if !got_lo && acc_mad > rank_lo {
                mad_lo = dist;
                got_lo = true;
            }
            if acc_mad > rank_hi {
                mad_hi = dist;
                break;
            }
        }
    } else {
        let c0 = hist[m_base as usize] as usize;
        if c0 > 0 {
            acc_mad += c0;
            if acc_mad > rank_lo {
                mad_lo = 0.0;
                got_lo = true;
            }
            if acc_mad > rank_hi {
                return 0.0;
            }
        }
        for step in 1..=65535_isize {
            let left = m_base - step;
            let right = m_base + step;
            if left < 0 && right > 65535 {
                break;
            }
            let c_l = if left >= 0 { hist[left as usize] as usize } else { 0 };
            let c_r = if right <= 65535 { hist[right as usize] as usize } else { 0 };
            let c = c_l + c_r;
            if c == 0 {
                continue;
            }
            let dist = step as f64;
            acc_mad += c;
            if !got_lo && acc_mad > rank_lo {
                mad_lo = dist;
                got_lo = true;
            }
            if acc_mad > rank_hi {
                mad_hi = dist;
                break;
            }
        }
    }
    0.5 * (mad_lo + mad_hi)
}

/// Exact per-parity medians `[m00, m01, m10, m11]` over `mosaic[dr::4, dc::4]` for `u16`.
pub fn cfa_class_medians_u16_core(grid: &[u16], h: usize, w: usize) -> [f64; 4] {
    if h == 0 || w == 0 || grid.len() < h * w {
        return [f64::NAN; 4];
    }
    let res: Vec<f64> = [(0_usize, 0_usize), (0, 1), (1, 0), (1, 1)]
        .into_par_iter()
        .map(|(dr, dc)| {
            if dr >= h || dc >= w {
                return f64::NAN;
            }
            let mut hist = vec![0_u32; 65536];
            let mut count = 0_usize;
            for y in (dr..h).step_by(4) {
                let row = &grid[y * w..(y + 1) * w];
                for x in (dc..w).step_by(4) {
                    hist[row[x] as usize] += 1;
                    count += 1;
                }
            }
            let arr: &[u32; 65536] = hist.as_slice().try_into().expect("hist len");
            median_from_hist_u16(arr, count)
        })
        .collect();
    [res[0], res[1], res[2], res[3]]
}

/// Exact per-parity medians `[m00, m01, m10, m11]` over `mosaic[dr::4, dc::4]` for `f32`.
pub fn cfa_class_medians_f32_core(grid: &[f32], h: usize, w: usize) -> [f64; 4] {
    if h == 0 || w == 0 || grid.len() < h * w {
        return [f64::NAN; 4];
    }
    let res: Vec<f64> = [(0_usize, 0_usize), (0, 1), (1, 0), (1, 1)]
        .into_par_iter()
        .map(|(dr, dc)| {
            if dr >= h || dc >= w {
                return f64::NAN;
            }
            let cap = (h - dr).div_ceil(4) * (w - dc).div_ceil(4);
            let mut vals: Vec<f32> = Vec::with_capacity(cap);
            for y in (dr..h).step_by(4) {
                let row = &grid[y * w..(y + 1) * w];
                for x in (dc..w).step_by(4) {
                    let v = row[x];
                    if v.is_finite() {
                        vals.push(v);
                    }
                }
            }
            if vals.is_empty() {
                f64::NAN
            } else {
                exact_median_f32(&mut vals)
            }
        })
        .collect();
    [res[0], res[1], res[2], res[3]]
}

#[derive(Debug, Clone, Copy)]
pub struct FrameStats2D {
    pub n_samples: usize,
    pub raw_median: f64,
    pub star_masked_median: f64,
    pub scale: f64,
}

/// Exact `frame_stats_from_data` over `grid[::4, ::4]` for a 2D `u16` mosaic.
pub fn frame_stats_2d_u16_core(
    grid: &[u16],
    h: usize,
    w: usize,
    min_samples: usize,
    clip_sigma: f64,
    mad_to_sigma: f64,
) -> FrameStats2D {
    if h == 0 || w == 0 || grid.len() < h * w {
        return FrameStats2D {
            n_samples: 0,
            raw_median: f64::NAN,
            star_masked_median: f64::NAN,
            scale: f64::NAN,
        };
    }
    let mut hist = vec![0_u32; 65536];
    let mut n = 0_usize;
    let mut sum = 0.0_f64;
    for y in (0..h).step_by(4) {
        let row = &grid[y * w..(y + 1) * w];
        for x in (0..w).step_by(4) {
            let v = row[x];
            hist[v as usize] += 1;
            sum += v as f64;
            n += 1;
        }
    }
    if n < min_samples {
        return FrameStats2D {
            n_samples: n,
            raw_median: f64::NAN,
            star_masked_median: f64::NAN,
            scale: f64::NAN,
        };
    }
    let arr: &[u32; 65536] = hist.as_slice().try_into().expect("hist len");
    let med = median_from_hist_u16(arr, n);
    let mad = mad_only_from_hist_u16(arr, n, med);
    let scale = if mad > 0.0 {
        mad_to_sigma * mad
    } else {
        let mean = sum / n as f64;
        let mut var = 0.0_f64;
        for (k, &cnt) in arr.iter().enumerate() {
            if cnt > 0 {
                let d = k as f64 - mean;
                var += d * d * cnt as f64;
            }
        }
        (var / n as f64).sqrt()
    };
    let threshold = med + clip_sigma * mad_to_sigma * mad;
    let mut kept_cnt = 0_usize;
    for (k, &cnt) in arr.iter().enumerate() {
        if (k as f64) < threshold {
            kept_cnt += cnt as usize;
        } else {
            break;
        }
    }
    let star_masked = if kept_cnt == 0 {
        med
    } else {
        median_from_hist_u16(arr, kept_cnt)
    };
    FrameStats2D {
        n_samples: n,
        raw_median: med,
        star_masked_median: star_masked,
        scale,
    }
}

/// Exact `frame_stats_from_data` over `grid[::4, ::4]` for a 2D `f32` frame.
pub fn frame_stats_2d_f32_core(
    grid: &[f32],
    h: usize,
    w: usize,
    min_samples: usize,
    clip_sigma: f64,
    mad_to_sigma: f64,
) -> FrameStats2D {
    if h == 0 || w == 0 || grid.len() < h * w {
        return FrameStats2D {
            n_samples: 0,
            raw_median: f64::NAN,
            star_masked_median: f64::NAN,
            scale: f64::NAN,
        };
    }
    let cap = h.div_ceil(4) * w.div_ceil(4);
    let mut vals: Vec<f32> = Vec::with_capacity(cap);
    for y in (0..h).step_by(4) {
        let row = &grid[y * w..(y + 1) * w];
        for x in (0..w).step_by(4) {
            let v = row[x];
            if v.is_finite() {
                vals.push(v);
            }
        }
    }
    let n = vals.len();
    if n < min_samples {
        return FrameStats2D {
            n_samples: n,
            raw_median: f64::NAN,
            star_masked_median: f64::NAN,
            scale: f64::NAN,
        };
    }
    let mut work = vals.clone();
    let med = exact_median_f32(&mut work);
    let med_f32 = med as f32;
    for v in &mut work {
        *v = (*v - med_f32).abs();
    }
    let mad = exact_median_f32(&mut work);
    let scale = if mad > 0.0 {
        mad_to_sigma * mad
    } else {
        let sum: f64 = vals.iter().map(|&x| x as f64).sum();
        let mean = sum / n as f64;
        let var: f64 = vals
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n as f64;
        var.sqrt()
    };
    let threshold = med + clip_sigma * mad_to_sigma * mad;
    let mut kept: Vec<f32> = vals
        .into_iter()
        .filter(|&v| (v as f64) < threshold)
        .collect();
    let star_masked = if kept.is_empty() {
        med
    } else {
        exact_median_f32(&mut kept)
    };
    FrameStats2D {
        n_samples: n,
        raw_median: med,
        star_masked_median: star_masked,
        scale,
    }
}

#[inline(always)]
fn nanmedian_small(buf: &mut [f32], len: usize) -> f32 {
    if len == 0 {
        return f32::NAN;
    }
    for i in 1..len {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > key {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
    }
    let mid = len / 2;
    if len.is_multiple_of(2) {
        0.5_f32 * (buf[mid - 1] + buf[mid])
    } else {
        buf[mid]
    }
}

#[inline(always)]
fn grbg_to_raw_coord(gy: isize, gx: isize, pat: BayerPattern) -> (isize, isize) {
    let by = gy.div_euclid(2) * 2;
    let bx = gx.div_euclid(2) * 2;
    let py = gy.rem_euclid(2);
    let px = gx.rem_euclid(2);
    match pat {
        BayerPattern::Grbg | BayerPattern::Mono => (gy, gx),
        BayerPattern::Rggb => match (py, px) {
            (0, 0) => (by + 1, bx),
            (0, 1) => (by, bx),
            (1, 0) => (by + 1, bx + 1),
            _ => (by, bx + 1),
        },
        BayerPattern::Bggr => match (py, px) {
            (0, 0) => (by, bx + 1),
            (0, 1) => (by + 1, bx + 1),
            (1, 0) => (by, bx),
            _ => (by + 1, bx),
        },
        BayerPattern::Gbrg => match (py, px) {
            (0, 0) => (by, bx),
            (0, 1) => (by + 1, bx),
            (1, 0) => (by, bx + 1),
            _ => (by + 1, bx + 1),
        },
    }
}

#[inline(always)]
fn repair_green_site<F>(
    gy: isize,
    gx: isize,
    h: isize,
    w: isize,
    pat: BayerPattern,
    floor: f32,
    warm_fraction: f32,
    raw_at: &F,
) -> f32
where
    F: Fn(usize, usize) -> f32,
{
    let fetch = |yy: isize, xx: isize| -> f32 {
        if yy < 0 || xx < 0 || yy >= h || xx >= w {
            return f32::NAN;
        }
        let (ry, rx) = grbg_to_raw_coord(yy, xx, pat);
        let v = raw_at(ry as usize, rx as usize);
        if v.is_finite() { v } else { f32::NAN }
    };
    let centre = fetch(gy, gx);
    if !centre.is_finite() {
        return f32::NAN;
    }

    let mut same = [0.0_f32; 8];
    let mut same_len = 0_usize;
    let mut same_max = f32::NEG_INFINITY;
    for dy in [-2_isize, 0, 2] {
        for dx in [-2_isize, 0, 2] {
            if dy == 0 && dx == 0 {
                continue;
            }
            let v = fetch(gy + dy, gx + dx);
            if v.is_finite() {
                same[same_len] = v;
                same_len += 1;
                if v > same_max {
                    same_max = v;
                }
            }
        }
    }
    let mut same_sorted = same;
    let same_median = nanmedian_small(&mut same_sorted, same_len);
    let same_mad = if same_median.is_finite() {
        let mut devs = [0.0_f32; 8];
        for i in 0..same_len {
            devs[i] = (same[i] - same_median).abs();
        }
        let m = nanmedian_small(&mut devs, same_len);
        if m.is_finite() {
            (m * 1.4826_f32).max(floor)
        } else {
            f32::INFINITY
        }
    } else {
        f32::INFINITY
    };

    let mut cross = [0.0_f32; 4];
    let mut cross_len = 0_usize;
    for (dy, dx) in [(-1_isize, 0), (1, 0), (0, -1), (0, 1)] {
        let v = fetch(gy + dy, gx + dx);
        if v.is_finite() {
            cross[cross_len] = v;
            cross_len += 1;
        }
    }
    let cross_median = nanmedian_small(&mut cross, cross_len);

    if !same_median.is_finite() || !cross_median.is_finite() {
        return centre;
    }

    let scale = same_mad.max(1e-6_f32);
    let sigma = 8.0_f32;
    let denom = (centre - same_median).max(1e-6_f32);
    let spike_rho = (centre - cross_median) / denom;
    let spike_like = spike_rho.is_finite() && spike_rho >= 0.75_f32;

    let mut suspect = (centre - same_median).abs() > sigma * scale
        && (centre - cross_median).abs() > sigma * scale
        && centre > same_median
        && centre > cross_median
        && centre > same_max
        && spike_like;

    if !suspect && warm_fraction > 0.0_f32 {
        let level = (warm_fraction * sigma).max(4.0_f32);
        let warm_level = same_median + level * scale;
        suspect = warm_level.is_finite()
            && centre > warm_level
            && centre > cross_median + scale
            && spike_like;
    }

    if suspect { same_median } else { centre }
}

/// Bit-exact clean GRBG green superpixels directly from a raw `u16` or `f32` CFA mosaic.
pub fn grbg_clean_green_superpixels_core<F>(
    h: usize,
    w: usize,
    pat: BayerPattern,
    class_mads: [f32; 4],
    warm_fraction: f32,
    sat_limit: Option<f32>,
    raw_at: F,
) -> Result<Vec<f32>, String>
where
    F: Fn(usize, usize) -> f32 + Sync,
{
    if pat == BayerPattern::Mono {
        return Err("Clean green superpixels require a Bayer pattern".to_string());
    }
    if h == 0 || w == 0 || !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        return Err("GRBG registration requires an even-sized 2D CFA image.".to_string());
    }
    let out_h = h / 2;
    let out_w = w / 2;
    let floor00 = if class_mads[0].is_finite() { class_mads[0] } else { 0.0 };
    let floor11 = if class_mads[3].is_finite() { class_mads[3] } else { 0.0 };
    let hi = h as isize;
    let wi = w as isize;

    let mut out = vec![f32::NAN; out_h * out_w];
    out.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(by, out_row)| {
            let gy0 = (by * 2) as isize;
            let gy1 = gy0 + 1;
            for (bx, cell) in out_row.iter_mut().enumerate() {
                let gx0 = (bx * 2) as isize;
                let gx1 = gx0 + 1;
                let g0 = repair_green_site(
                    gy0, gx0, hi, wi, pat, floor00, warm_fraction, &raw_at,
                );
                let g1 = repair_green_site(
                    gy1, gx1, hi, wi, pat, floor11, warm_fraction, &raw_at,
                );
                let ok0 = g0.is_finite() && sat_limit.is_none_or(|lim| g0 < lim);
                let ok1 = g1.is_finite() && sat_limit.is_none_or(|lim| g1 < lim);
                *cell = match (ok0, ok1) {
                    (true, true) => 0.5_f32 * (g0 + g1),
                    (true, false) => g0,
                    (false, true) => g1,
                    (false, false) => f32::NAN,
                };
            }
        });
    Ok(out)
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(name = "cfa_class_medians_u16")]
fn cfa_class_medians_u16_rs<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, u16>,
) -> PyResult<Vec<f64>> {
    let view = mosaic.as_array();
    let (h, w) = view.dim();
    let flat: std::borrow::Cow<'_, [u16]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect::<Vec<u16>>()),
    };
    let out = py.detach(|| cfa_class_medians_u16_core(&flat, h, w));
    Ok(out.to_vec())
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(name = "cfa_class_medians_f32")]
fn cfa_class_medians_f32_rs<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, f32>,
) -> PyResult<Vec<f64>> {
    let view = mosaic.as_array();
    let (h, w) = view.dim();
    let flat: std::borrow::Cow<'_, [f32]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect::<Vec<f32>>()),
    };
    let out = py.detach(|| cfa_class_medians_f32_core(&flat, h, w));
    Ok(out.to_vec())
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(name = "frame_stats_2d_u16")]
fn frame_stats_2d_u16_rs<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, u16>,
    min_samples: usize,
    clip_sigma: f64,
    mad_to_sigma: f64,
) -> PyResult<(usize, f64, f64, f64)> {
    let view = mosaic.as_array();
    let (h, w) = view.dim();
    let flat: std::borrow::Cow<'_, [u16]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect::<Vec<u16>>()),
    };
    let r = py.detach(|| {
        frame_stats_2d_u16_core(&flat, h, w, min_samples, clip_sigma, mad_to_sigma)
    });
    Ok((r.n_samples, r.raw_median, r.star_masked_median, r.scale))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(name = "frame_stats_2d_f32")]
fn frame_stats_2d_f32_rs<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, f32>,
    min_samples: usize,
    clip_sigma: f64,
    mad_to_sigma: f64,
) -> PyResult<(usize, f64, f64, f64)> {
    let view = mosaic.as_array();
    let (h, w) = view.dim();
    let flat: std::borrow::Cow<'_, [f32]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect::<Vec<f32>>()),
    };
    let r = py.detach(|| {
        frame_stats_2d_f32_core(&flat, h, w, min_samples, clip_sigma, mad_to_sigma)
    });
    Ok((r.n_samples, r.raw_median, r.star_masked_median, r.scale))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(
    name = "grbg_clean_green_superpixels_u16",
    signature = (mosaic, pattern, class_mads, warm_fraction=0.0, sat_limit=None)
)]
fn grbg_clean_green_superpixels_u16_rs<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, u16>,
    pattern: &str,
    class_mads: [f32; 4],
    warm_fraction: f32,
    sat_limit: Option<f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let pat = BayerPattern::parse(Some(pattern))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let view = mosaic.as_array();
    let (h, w) = view.dim();
    let flat: std::borrow::Cow<'_, [u16]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect::<Vec<u16>>()),
    };
    let slice = flat.as_ref();
    let out = py
        .detach(|| {
            grbg_clean_green_superpixels_core(
                h,
                w,
                pat,
                class_mads,
                warm_fraction,
                sat_limit,
                |r, c| slice[r * w + c] as f32,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    PyArray1::from_vec(py, out).reshape([h / 2, w / 2])
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(
    name = "grbg_clean_green_superpixels_f32",
    signature = (mosaic, pattern, class_mads, warm_fraction=0.0, sat_limit=None)
)]
fn grbg_clean_green_superpixels_f32_rs<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, f32>,
    pattern: &str,
    class_mads: [f32; 4],
    warm_fraction: f32,
    sat_limit: Option<f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let pat = BayerPattern::parse(Some(pattern))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let view = mosaic.as_array();
    let (h, w) = view.dim();
    let flat: std::borrow::Cow<'_, [f32]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect::<Vec<f32>>()),
    };
    let slice = flat.as_ref();
    let out = py
        .detach(|| {
            grbg_clean_green_superpixels_core(
                h,
                w,
                pat,
                class_mads,
                warm_fraction,
                sat_limit,
                |r, c| slice[r * w + c],
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    PyArray1::from_vec(py, out).reshape([h / 2, w / 2])
}

#[cfg(feature = "python-module")]
pub fn register_quality_submodule(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "quality")?;
    sub.add_function(wrap_pyfunction!(detect_satellite_trail_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(measure_star_shapes_and_fwhm_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(median_fwhm_from_positions_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(class_mads_cfa_u16_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(class_mads_cfa_f32_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cfa_class_medians_u16_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cfa_class_medians_f32_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(frame_stats_2d_u16_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(frame_stats_2d_f32_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(grbg_clean_green_superpixels_u16_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(grbg_clean_green_superpixels_f32_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(crate::star_detect::detect_and_refine_stars_f32_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(crate::star_detect::detect_and_refine_stars_f64_rs, &sub)?)?;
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

    #[test]
    fn test_exact_median_even_and_odd() {
        let mut odd = vec![9.0, 1.0, 5.0, 3.0, 7.0];
        assert!((exact_median_f64(&mut odd) - 5.0).abs() < 1e-12);
        let mut even = vec![10.0, 2.0, 4.0, 20.0];
        assert!((exact_median_f64(&mut even) - 7.0).abs() < 1e-12);
        let mut two = vec![1.0, 4.0];
        assert!((exact_median_f64(&mut two) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn test_bayer_4_patterns_extract_green_parity() {
        // Uniform G value across true G sites and R/B offset on non-G sites:
        // check bilinear interpolation uses exact G neighbor values per Bayer pattern.
        for &(pat, g_coords) in &[
            (BayerPattern::Grbg, [(0usize, 0usize), (1usize, 1usize)]),
            (BayerPattern::Gbrg, [(0, 0), (1, 1)]),
            (BayerPattern::Rggb, [(0, 1), (1, 0)]),
            (BayerPattern::Bggr, [(0, 1), (1, 0)]),
        ] {
            let mut raw = [100.0_f32; PATCH_SPAN * PATCH_SPAN];
            for r in 0..PATCH_SPAN {
                for c in 0..PATCH_SPAN {
                    let is_g = (r % 2, c % 2) == g_coords[0] || (r % 2, c % 2) == g_coords[1];
                    raw[r * PATCH_SPAN + c] = if is_g { 500.0 } else { 9999.0 };
                }
            }
            let green = extract_patch_green_22x22(&raw, pat);
            for (idx, &v) in green.iter().enumerate() {
                assert!(
                    (v - 500.0).abs() < 1e-3,
                    "pattern={pat:?} leaked non-G site at idx={idx}: {v}"
                );
            }
        }
    }

    #[test]
    fn test_star_shapes_and_fwhm_round_vs_trailed() {
        let (h, w) = (256, 256);
        let mut round_img = vec![100.0_f32; h * w];
        let mut trail_img = vec![100.0_f32; h * w];
        let stars_pos = [
            [40.0, 40.0],
            [128.0, 44.0],
            [210.0, 48.0],
            [48.0, 128.0],
            [128.0, 128.0],
            [204.0, 130.0],
            [44.0, 208.0],
            [132.0, 212.0],
            [208.0, 206.0],
        ];
        for &[sx, sy] in &stars_pos {
            for y in (sy as isize - 10)..=(sy as isize + 10) {
                for x in (sx as isize - 10)..=(sx as isize + 10) {
                    let dx = x as f64 - sx;
                    let dy = y as f64 - sy;
                    round_img[y as usize * w + x as usize] +=
                        (2000.0 * (-(dx * dx + dy * dy) / (2.0 * 1.6 * 1.6)).exp()) as f32;
                    // Coherent elongated stars (a/b ~ 2.0 along x)
                    trail_img[y as usize * w + x as usize] +=
                        (2000.0 * (-(dx * dx / (2.0 * 3.0 * 3.0) + dy * dy / (2.0 * 1.4 * 1.4))).exp())
                            as f32;
                }
            }
        }

        let r_round = measure_star_shapes_core(
            |y, x| round_img[y * w + x],
            h,
            w,
            &stars_pos,
            (h, w),
            BayerPattern::Grbg,
            None,
            120,
        );
        assert_eq!(r_round.n_measured, 9);
        assert!(r_round.median_ab < 1.10, "round ab={}", r_round.median_ab);
        assert!(r_round.roundness_score > 0.99);

        let r_trail = measure_star_shapes_core(
            |y, x| trail_img[y * w + x],
            h,
            w,
            &stars_pos,
            (h, w),
            BayerPattern::Grbg,
            None,
            120,
        );
        assert_eq!(r_trail.n_measured, 9);
        assert!(r_trail.median_ab > 1.5, "trail ab={}", r_trail.median_ab);
        assert!(r_trail.theta_coh > 0.90, "coh={}", r_trail.theta_coh);
        assert!(r_trail.roundness_score < 0.25);

        let fwhm_stars: Vec<[f64; 3]> = stars_pos.iter().map(|&[x, y]| [x, y, 0.5]).collect();
        let fwhm = median_fwhm_from_positions_core(
            |y, x| round_img[y * w + x] as f64,
            h,
            w,
            &fwhm_stars,
        );
        // Gaussian sigma=1.6 -> FWHM = 2.3548 * 1.6 ~ 3.77 px
        assert!((fwhm - 3.77).abs() < 0.45, "fwhm={fwhm}");
    }

    #[test]
    fn test_class_mads_cfa_u16_and_f32_parity() {
        // 5x6 grid tests odd height, even width, and half-integer median on u16.
        let (h, w) = (5, 6);
        let u16_grid: Vec<u16> = (0..(h * w))
            .map(|idx| {
                let r = idx / w;
                let c = idx % w;
                let base = ((r & 1) * 2 + (c & 1)) as u16 * 100;
                base + (idx as u16 % 11) * 3
            })
            .collect();
        let f32_grid: Vec<f32> = u16_grid.iter().map(|&v| v as f32).collect();
        let m_u16 = class_mads_cfa_u16_core(&u16_grid, h, w);
        let m_f32 = class_mads_cfa_f32_core(&f32_grid, h, w);
        for cls in 0..4 {
            assert!(
                (m_u16[cls] - m_f32[cls]).abs() == 0.0,
                "cls={cls}: u16={} f32={}",
                m_u16[cls],
                m_f32[cls]
            );
        }
        // Flat + all-NaN f32 edge cases
        let nans = vec![f32::NAN; 16];
        assert_eq!(class_mads_cfa_f32_core(&nans, 4, 4), [0.0; 4]);
        let flat = vec![512_u16; 16];
        assert_eq!(class_mads_cfa_u16_core(&flat, 4, 4), [0.0; 4]);
    }

    #[test]
    fn test_cfa_class_medians_frame_stats_and_clean_green() {
        let (h, w) = (16_usize, 16_usize);
        let u16_grid: Vec<u16> = (0..(h * w))
            .map(|idx| 1000_u16 + ((idx % 7) * 5) as u16)
            .collect();
        let f32_grid: Vec<f32> = u16_grid.iter().map(|&v| v as f32).collect();

        let cm_u = cfa_class_medians_u16_core(&u16_grid, h, w);
        let cm_f = cfa_class_medians_f32_core(&f32_grid, h, w);
        for i in 0..4 {
            assert!((cm_u[i] - cm_f[i]).abs() == 0.0);
        }

        let st_u = frame_stats_2d_u16_core(&u16_grid, h, w, 4, 3.0, 1.4826);
        let st_f = frame_stats_2d_f32_core(&f32_grid, h, w, 4, 3.0, 1.4826);
        assert_eq!(st_u.n_samples, st_f.n_samples);
        assert!((st_u.raw_median - st_f.raw_median).abs() == 0.0);
        assert!((st_u.star_masked_median - st_f.star_masked_median).abs() == 0.0);
        assert!((st_u.scale - st_f.scale).abs() < 1e-6);

        // Single hot pixel on a G site in each Bayer pattern must be repaired while R/B stay untouched
        for (pat, gy, gx) in [
            (BayerPattern::Grbg, 4_usize, 4_usize),
            (BayerPattern::Rggb, 4, 5),
            (BayerPattern::Bggr, 4, 5),
            (BayerPattern::Gbrg, 4, 4),
        ] {
            let mut m = vec![1000_u16; h * w];
            m[gy * w + gx] = 30000_u16; // isolated green spike
            let mads = [5.0_f32; 4];
            let green = grbg_clean_green_superpixels_core(
                h, w, pat, mads, 0.0, None, |r, c| m[r * w + c] as f32,
            )
            .expect("valid pattern");
            let val = green[(gy / 2) * (w / 2) + (gx / 2)];
            assert!((val - 1000.0).abs() < 1e-3, "pat={pat:?} leaked spike {val}");
        }
    }
}
