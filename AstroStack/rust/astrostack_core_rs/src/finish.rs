//! High-throughput 4K auto-finish & display-stretch CPU kernels (`rayon`, zero-copy `rust-numpy`).
//!
//! Every kernel maintains `max|Δ| <= 1e-4` parity with its NumPy/OpenCV reference and preserves
//! `#![deny(unsafe_code)]`. Callers retain exact Python fallbacks gated by `ASTROSTACK_DISABLE_RUST=1`.

use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "python-module")]
use numpy::ndarray::{Array2, Array3};
#[cfg(feature = "python-module")]
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn,
};
#[cfg(feature = "python-module")]
use pyo3::prelude::*;

#[inline]
fn cmp_finite_f32(a: &f32, b: &f32) -> std::cmp::Ordering {
    if *a < *b {
        std::cmp::Ordering::Less
    } else if *a > *b {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    }
}

#[inline]
fn fast_median_f32_inplace(vals: &mut [f32]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (_, &mut hi, _) = vals.select_nth_unstable_by(mid, cmp_finite_f32);
    if n % 2 == 1 {
        hi as f64
    } else {
        let lo = vals[..mid]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        0.5 * (lo as f64 + hi as f64)
    }
}

#[inline]
fn fast_median_f64_inplace(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (_, &mut hi, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        hi
    } else {
        let lo = vals[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

#[inline]
fn collect_finite_f32(data: &[f32]) -> Vec<f32> {
    if data.par_iter().all(|v| v.is_finite()) {
        data.to_vec()
    } else {
        data.par_iter().copied().filter(|v| v.is_finite()).collect()
    }
}

/// Compute exact median and 1.4826 * MAD over finite values of `data`.
pub fn median_mad_f32_core(data: &[f32]) -> (f64, f64) {
    let mut buf = collect_finite_f32(data);
    if buf.is_empty() {
        return (0.0, 0.0);
    }
    let med = fast_median_f32_inplace(&mut buf);
    let m32 = med as f32;
    buf.par_iter_mut().for_each(|v| {
        *v = (*v - m32).abs();
    });
    let mad = fast_median_f32_inplace(&mut buf) * 1.4826;
    (med, mad)
}

/// Compute exact linear-interpolated percentile `q in [0, 100]` over finite `f32` elements.
pub fn percentile_f32_core(data: &[f32], q: f64) -> f64 {
    let mut buf = collect_finite_f32(data);
    if buf.is_empty() {
        return 0.0;
    }
    let n = buf.len();
    if n == 1 {
        return buf[0] as f64;
    }
    let q_c = q.clamp(0.0, 100.0) * 0.01;
    let pos = q_c * ((n - 1) as f64);
    let lo_idx = (pos.floor() as usize).min(n - 1);
    let hi_idx = (pos.ceil() as usize).min(n - 1);
    let (_, &mut lo_val, _) = buf.select_nth_unstable_by(lo_idx, cmp_finite_f32);
    if lo_idx == hi_idx {
        return lo_val as f64;
    }
    let hi_val = buf[lo_idx + 1..]
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let frac = pos - (lo_idx as f64);
    (lo_val as f64) * (1.0 - frac) + (hi_val as f64) * frac
}

/// Remove isolated 1-px impulse spikes while protecting >=2-px stars (`color_calib.despike_isolated_impulses`).
pub fn despike_isolated_impulses_core(
    rgb: &[f32],
    h: usize,
    w: usize,
    sigma_thr: f32,
) -> (Vec<f32>, usize) {
    let npix = h * w;
    let mut out = rgb.to_vec();
    if h == 0 || w == 0 || rgb.len() != npix * 3 {
        return (out, 0);
    }
    let mut total_repaired = 0usize;
    let mut safe = vec![0.0_f32; npix];
    let mut med3 = vec![0.0_f32; npix];
    let mut resid = vec![0.0_f32; npix];
    let mut fin_vals: Vec<f32> = Vec::with_capacity(npix);

    for c in 0..3 {
        fin_vals.clear();
        for i in 0..npix {
            let v = rgb[i * 3 + c];
            if v.is_finite() {
                fin_vals.push(v);
            }
        }
        if fin_vals.len() < 16 {
            continue;
        }
        let fill = fast_median_f32_inplace(&mut fin_vals) as f32;
        safe.par_iter_mut()
            .enumerate()
            .for_each(|(i, dst)| {
                let v = rgb[i * 3 + c];
                *dst = if v.is_finite() { v } else { fill };
            });

        // 3x3 median filter (replicate border) + residual in parallel by row
        let safe_ref = &safe;
        med3.par_chunks_mut(w)
            .zip(resid.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, (m_row, r_row))| {
                let y0 = y.saturating_sub(1);
                let y2 = (y + 1).min(h - 1);
                for x in 0..w {
                    let x0 = x.saturating_sub(1);
                    let x2 = (x + 1).min(w - 1);
                    let mut win = [
                        safe_ref[y0 * w + x0],
                        safe_ref[y0 * w + x],
                        safe_ref[y0 * w + x2],
                        safe_ref[y * w + x0],
                        safe_ref[y * w + x],
                        safe_ref[y * w + x2],
                        safe_ref[y2 * w + x0],
                        safe_ref[y2 * w + x],
                        safe_ref[y2 * w + x2],
                    ];
                    let (_, &mut mval, _) = win.select_nth_unstable_by(4, |a, b| a.total_cmp(b));
                    m_row[x] = mval;
                    r_row[x] = safe_ref[y * w + x] - mval;
                }
            });

        fin_vals.clear();
        for i in 0..npix {
            if rgb[i * 3 + c].is_finite() {
                fin_vals.push(resid[i].abs());
            }
        }
        let mad = (fast_median_f32_inplace(&mut fin_vals) * 1.4826).max(1e-6) as f32;
        let cand_thr = sigma_thr * mad;
        let resid_ref = &resid;
        let med3_ref = &med3;
        let ch_rep = AtomicUsize::new(0);

        out.par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, out_row)| {
                let y0 = y.saturating_sub(1);
                let y2 = (y + 1).min(h - 1);
                let ys = [y0, y, y2];
                for x in 0..w {
                    let v = rgb[(y * w + x) * 3 + c];
                    if !v.is_finite() {
                        continue;
                    }
                    let rc = resid_ref[y * w + x];
                    let ar = rc.abs();
                    if ar <= cand_thr {
                        continue;
                    }
                    let x0 = x.saturating_sub(1);
                    let x2 = (x + 1).min(w - 1);
                    let xs = [x0, x, x2];
                    let thr_c = 0.35_f32 * ar;
                    let mut sup = 0u32;
                    for &ny in &ys {
                        for &nx in &xs {
                            if ny == y && nx == x {
                                continue;
                            }
                            let nb = resid_ref[ny * w + nx];
                            if (nb * rc >= 0.0) && (nb.abs() >= thr_c) {
                                sup += 1;
                            }
                        }
                    }
                    if sup <= 1 {
                        out_row[x * 3 + c] = med3_ref[y * w + x];
                        ch_rep.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        total_repaired += ch_rep.into_inner();
    }
    (out, total_repaired)
}

/// Parallel sigma-clipped tile medians for `background.tiled_background` (replaces 14k `partition` calls).
pub fn tiled_bg_medians_core(
    img: &[f64],
    mask: Option<&[bool]>,
    h: usize,
    w: usize,
    tile_size: usize,
    sigma_clip: f64,
) -> (Vec<f64>, Vec<bool>, usize, usize) {
    let nty = h.div_ceil(tile_size).max(1);
    let ntx = w.div_ceil(tile_size).max(1);
    let min_pixels = ((tile_size * tile_size) / 20).max(16);
    let n_tiles = nty * ntx;
    let mut grid = vec![f64::NAN; n_tiles];
    let mut valid = vec![false; n_tiles];

    grid.par_iter_mut()
        .zip(valid.par_iter_mut())
        .enumerate()
        .for_each(|(tidx, (g_out, v_out))| {
            let iy = tidx / ntx;
            let ix = tidx % ntx;
            let y0 = iy * tile_size;
            let y1 = h.min(y0 + tile_size);
            let x0 = ix * tile_size;
            let x1 = w.min(x0 + tile_size);
            let mut vals: Vec<f64> = Vec::with_capacity((y1 - y0) * (x1 - x0));
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    let i = row + x;
                    let val = img[i];
                    if !val.is_finite() {
                        continue;
                    }
                    if let Some(m) = mask
                        && m[i]
                    {
                        continue;
                    }
                    vals.push(val);
                }
            }
            if vals.len() < min_pixels {
                *g_out = f64::NAN;
                *v_out = false;
                return;
            }
            let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
            let var = vals
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / (vals.len() as f64);
            let sd = var.sqrt() + 1e-12;
            let mut tmp = vals.clone();
            let med = fast_median_f64_inplace(&mut tmp);
            let limit = sigma_clip * sd;
            vals.retain(|&v| (v - med).abs() < limit);
            *g_out = if vals.is_empty() {
                med
            } else {
                fast_median_f64_inplace(&mut vals)
            };
            *v_out = true;
        });

    (grid, valid, nty, ntx)
}

/// Measure 9x9 background-subtracted star centroid offsets `(R-G, B-G)` in parallel (`color_calib`).
#[allow(clippy::type_complexity)]
pub fn measure_rgb_centroid_offsets_core(
    hwc: &[f32],
    h: usize,
    w: usize,
    centers_xy: &[(f64, f64)],
    sat_cut: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let per_star: Vec<Option<([f64; 2], [f64; 2], [f64; 2])>> = centers_xy
        .par_iter()
        .map(|&(cx0, cy0)| {
            let xi = cx0.round_ties_even() as isize;
            let yi = cy0.round_ties_even() as isize;
            if xi < 8 || yi < 8 || xi >= (w as isize) - 8 || yi >= (h as isize) - 8 {
                return None;
            }
            let x_base = (xi - 4) as usize;
            let y_base = (yi - 4) as usize;
            let mut p_r = [0.0_f32; 81];
            let mut p_g = [0.0_f32; 81];
            let mut p_b = [0.0_f32; 81];
            let mut max_v = f32::NEG_INFINITY;
            for dy in 0..9 {
                let row = (y_base + dy) * w + x_base;
                for dx in 0..9 {
                    let idx = (row + dx) * 3;
                    let r = hwc[idx];
                    let g = hwc[idx + 1];
                    let b = hwc[idx + 2];
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return None;
                    }
                    max_v = max_v.max(r).max(g).max(b);
                    let k = dy * 9 + dx;
                    p_r[k] = r;
                    p_g[k] = g;
                    p_b[k] = b;
                }
            }
            if (max_v as f64) >= sat_cut {
                return None;
            }
            let centroid = |patch: &[f32; 81]| -> Option<(f64, f64)> {
                let mut sorted = *patch;
                let (_, &mut bg, _) = sorted.select_nth_unstable_by(16, |a, b| a.total_cmp(b));
                let bg64 = bg as f64;
                let mut sw = 0.0_f64;
                let mut sx = 0.0_f64;
                let mut sy = 0.0_f64;
                for dy in 0..9 {
                    let py = (y_base + dy) as f64;
                    for dx in 0..9 {
                        let px = (x_base + dx) as f64;
                        let wt = (patch[dy * 9 + dx] as f64 - bg64).max(0.0);
                        sw += wt;
                        sx += wt * px;
                        sy += wt * py;
                    }
                }
                if sw <= 0.0 {
                    None
                } else {
                    Some((sx / sw, sy / sw))
                }
            };
            let cg = centroid(&p_g)?;
            let cr = centroid(&p_r)?;
            let cb = centroid(&p_b)?;
            let drx = cr.0 - cg.0;
            let dry = cr.1 - cg.1;
            let dbx = cb.0 - cg.0;
            let dby = cb.1 - cg.1;
            if drx.abs() < 3.0 && dry.abs() < 3.0 && dbx.abs() < 3.0 && dby.abs() < 3.0 {
                Some(([drx, dry], [dbx, dby], [cg.0, cg.1]))
            } else {
                None
            }
        })
        .collect();

    let mut rg = Vec::new();
    let mut bg = Vec::new();
    let mut xy = Vec::new();
    for item in per_star.into_iter().flatten() {
        rg.push(item.0);
        bg.push(item.1);
        xy.push(item.2);
    }
    (rg, bg, xy)
}

/// Fused star-apron fringe clamp (`color_calib.suppress_star_chromatic_fringe` tail).
#[allow(clippy::too_many_arguments)]
pub fn apply_fringe_clamp_core(
    arr: &[f32],
    safe: &[f32],
    bg_cons: &[f32],
    rg_ref: &[f32],
    bg_ref: &[f32],
    annulus_w: &[f32],
    sig_psf: f32,
    r_tol: f32,
    b_tol: f32,
    strength: f32,
    min_abs_adj: f32,
) -> (Vec<f32>, usize) {
    let mut out = arr.to_vec();
    let str_clamped = strength.clamp(0.0, 1.0);
    let thr_s = 1.8_f32 * sig_psf;
    let total_adj = AtomicUsize::new(0);

    out.par_chunks_mut(3)
        .enumerate()
        .for_each(|(i, dst)| {
            let i3 = i * 3;
            let ar = arr[i3];
            let ag = arr[i3 + 1];
            let ab = arr[i3 + 2];
            if !(ar.is_finite() && ag.is_finite() && ab.is_finite()) {
                return;
            }
            let aw = annulus_w[i];
            if aw <= 0.04 {
                return;
            }
            let rgr = rg_ref[i];
            let bgr = bg_ref[i];
            let sr = safe[i3] - bg_cons[i3];
            let sg = safe[i3 + 1] - bg_cons[i3 + 1];
            let sb = safe[i3 + 2] - bg_cons[i3 + 2];
            if sr <= thr_s && sb <= thr_s {
                return;
            }
            let sg_pos = sg.max(0.0);
            let sw = str_clamped * aw;
            let mut local_adj = 0usize;

            let cap_r = sg_pos * rgr * r_tol;
            if sr > cap_r {
                let safe_r = safe[i3];
                let floor_r = safe_r.min(bg_cons[i3].max(safe[i3 + 1] * 0.95));
                let new_r = (safe_r - (sr - cap_r) * sw).max(floor_r);
                dst[0] = new_r;
                if (safe_r - new_r) > min_abs_adj.max(0.01 * safe_r.abs()) {
                    local_adj += 1;
                }
            }
            let cap_b = sg_pos * bgr * b_tol;
            if sb > cap_b {
                let safe_b = safe[i3 + 2];
                let new_b = safe_b - (sb - cap_b) * sw;
                dst[2] = new_b;
                if (safe_b - new_b) > min_abs_adj.max(0.01 * safe_b.abs()) {
                    local_adj += 1;
                }
            }
            if local_adj > 0 {
                total_adj.fetch_add(local_adj, Ordering::Relaxed);
            }
        });
    (out, total_adj.into_inner())
}

/// Fused BT.601 Y/Cb/Cr split (`chroma_denoise_mid` & `denoise_nebula_chroma_fine`).
pub fn rgb_to_ycbcr_bt601_core(rgb: &[f32], npix: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<bool>) {
    let mut y_v = vec![0.0_f32; npix];
    let mut cb_v = vec![0.0_f32; npix];
    let mut cr_v = vec![0.0_f32; npix];
    let mut fin_v = vec![false; npix];

    y_v.par_iter_mut()
        .zip(cb_v.par_iter_mut())
        .zip(cr_v.par_iter_mut())
        .zip(fin_v.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((yo, cbo), cro), fo))| {
            let i3 = i * 3;
            let r = rgb[i3];
            let g = rgb[i3 + 1];
            let b = rgb[i3 + 2];
            let fin = r.is_finite() && g.is_finite() && b.is_finite();
            *fo = fin;
            let y = 0.299_f32 * r + 0.587_f32 * g + 0.114_f32 * b;
            *yo = y;
            *cbo = if fin { (b - y) / 1.772_f32 } else { 0.0 };
            *cro = if fin { (r - y) / 1.402_f32 } else { 0.0 };
        });
    (y_v, cb_v, cr_v, fin_v)
}

/// Fused Y-preserving opponent inverse + blend (`chroma_denoise_mid` / `denoise_nebula_chroma_fine`).
#[allow(clippy::too_many_arguments)]
pub fn ycbcr_blend_to_rgb_core(
    rgb_orig: &[f32],
    y_arr: &[f32],
    cb_in: &[f32],
    cr_in: &[f32],
    cb_low: &[f32],
    cr_low: &[f32],
    w: &[f32],
    fin: &[bool],
) -> Vec<f32> {
    let npix = y_arr.len();
    let mut out = vec![0.0_f32; npix * 3];
    out.par_chunks_mut(3).enumerate().for_each(|(i, dst)| {
        if !fin[i] {
            let i3 = i * 3;
            dst[0] = rgb_orig[i3];
            dst[1] = rgb_orig[i3 + 1];
            dst[2] = rgb_orig[i3 + 2];
            return;
        }
        let wi = w[i];
        let cb2 = cb_in[i] * (1.0 - wi) + cb_low[i] * wi;
        let cr2 = cr_in[i] * (1.0 - wi) + cr_low[i] * wi;
        let y = y_arr[i];
        let r2 = y + 1.402_f32 * cr2;
        let b2 = y + 1.772_f32 * cb2;
        let mut g2 = (y - 0.299_f32 * r2 - 0.114_f32 * b2) / 0.587_f32;
        let y_back = 0.299_f32 * r2 + 0.587_f32 * g2 + 0.114_f32 * b2;
        g2 += (y - y_back) / 0.587_f32;
        dst[0] = r2;
        dst[1] = g2;
        dst[2] = b2;
    });
    out
}

#[inline]
fn eval_lut(lut: &[f32; 65536], x: f32) -> f32 {
    let idx = x.clamp(0.0, 1.0) * 65535.0_f32;
    let i0 = idx as usize;
    let i1 = (i0 + 1).min(65535);
    let frac = idx - (i0 as f32);
    lut[i0] + frac * (lut[i1] - lut[i0])
}

/// Single-pass 4K GHS curve + shoulder + smoothstep white convergence + saturation boost (`stretch.py`).
#[allow(clippy::too_many_arguments)]
pub fn auto_ghs_apply_core(
    arr: &[f32],
    lut1: &[f32; 65536],
    lut2: Option<&[f32; 65536]>,
    mask: Option<&[f32]>,
    npix: usize,
    lo: f32,
    span: f32,
    gamma: f32,
    eff_contrast_d: f32,
    sat_boost: f32,
    sky_med: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; npix * 3];
    let use_gamma = gamma > 1.001;
    let use_contrast = eff_contrast_d > 0.0 && mask.is_some() && lut2.is_some();
    let use_sat = (sat_boost - 1.0).abs() > 1e-4 && mask.is_some();
    let inv_span = 1.0_f32 / span.max(1e-12);
    let log_denom1 = (24.0_f32 / 1.15_f32).ln();
    let log_denom2 = (10.0_f32 / 0.85_f32).ln();
    const KNEE: f32 = 0.78;
    const CEIL: f32 = 0.992;
    const SCALE_HI: f32 = 0.50;

    out.par_chunks_mut(3).enumerate().for_each(|(i, dst)| {
        let i3 = i * 3;
        let r0 = arr[i3];
        let g0 = arr[i3 + 1];
        let b0 = arr[i3 + 2];
        let fin = r0.is_finite() && g0.is_finite() && b0.is_finite();
        let rs = if fin { r0 } else { sky_med };
        let gs = if fin { g0 } else { sky_med };
        let bs = if fin { b0 } else { sky_med };
        let lum_s = 0.2126_f32 * rs + 0.7152_f32 * gs + 0.0722_f32 * bs;
        let x_lin = ((lum_s - lo) * inv_span).clamp(0.0, 1.0);
        let x_adj = if use_gamma { x_lin.powf(gamma) } else { x_lin };
        let y1 = eval_lut(lut1, x_adj);

        let y_lum = if use_contrast {
            let l2 = lut2.unwrap();
            let mk = mask.unwrap()[i];
            let y2 = eval_lut(l2, y1);
            (y1 + mk * (y2 - y1)).clamp(0.0, 1.0)
        } else {
            y1.clamp(0.0, 1.0)
        };

        let (mut rr, mut gg, mut bb) = if x_lin > 1e-5_f32 {
            let gain = y_lum / x_lin.max(1e-5_f32);
            (
                ((rs - lo) * inv_span).max(0.0) * gain,
                ((gs - lo) * inv_span).max(0.0) * gain,
                ((bs - lo) * inv_span).max(0.0) * gain,
            )
        } else {
            (y_lum, y_lum, y_lum)
        };

        let peak = rr.max(gg).max(bb);
        if peak > KNEE {
            let dl = peak - KNEE;
            let mapped = KNEE + (CEIL - KNEE) * (dl / (dl + SCALE_HI));
            let sc = mapped / peak.max(1e-6_f32);
            let hr = rr * sc;
            let hg = gg * sc;
            let hb = bb * sc;
            // mid channel of (rr, gg, bb)
            let mid_ch = (rr + gg + bb) - rr.min(gg).min(bb) - peak;
            let t1 = ((peak.max(1.15) / 1.15).ln() / log_denom1).clamp(0.0, 1.0);
            let s1 = t1 * t1 * (3.0 - 2.0 * t1);
            let t2 = ((mid_ch.max(0.85) / 0.85).ln() / log_denom2).clamp(0.0, 1.0);
            let s2 = t2 * t2 * (3.0 - 2.0 * t2);
            let w_wh = s1.max(0.80 * s2);
            rr = hr * (1.0 - w_wh) + mapped * w_wh;
            gg = hg * (1.0 - w_wh) + mapped * w_wh;
            bb = hb * (1.0 - w_wh) + mapped * w_wh;
        }

        rr = rr.clamp(0.0, 1.0);
        gg = gg.clamp(0.0, 1.0);
        bb = bb.clamp(0.0, 1.0);

        if use_sat {
            let pk = rr.max(gg).max(bb);
            let hi_guard = ((0.80 - pk) / 0.40).clamp(0.0, 1.0);
            let smap = 1.0 + (sat_boost - 1.0) * (mask.unwrap()[i] * hi_guard);
            let yc = 0.2126_f32 * rr + 0.7152_f32 * gg + 0.0722_f32 * bb;
            rr = (yc + (rr - yc) * smap).clamp(0.0, 1.0);
            gg = (yc + (gg - yc) * smap).clamp(0.0, 1.0);
            bb = (yc + (bb - yc) * smap).clamp(0.0, 1.0);
        }

        if r0.is_finite() {
            dst[0] = rr;
        } else {
            dst[0] = f32::NAN;
        }
        if g0.is_finite() {
            dst[1] = gg;
        } else {
            dst[1] = f32::NAN;
        }
        if b0.is_finite() {
            dst[2] = bb;
        } else {
            dst[2] = f32::NAN;
        }
    });
    out
}

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn median_mad_f32_rs<'py>(arr: PyReadonlyArrayDyn<'py, f32>) -> PyResult<(f64, f64)> {
    let a = arr.as_array();
    if let Some(s) = a.as_slice() {
        Ok(median_mad_f32_core(s))
    } else {
        let v: Vec<f32> = a.iter().copied().collect();
        Ok(median_mad_f32_core(&v))
    }
}

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn percentile_f32_rs<'py>(arr: PyReadonlyArrayDyn<'py, f32>, q: f64) -> PyResult<f64> {
    let a = arr.as_array();
    if let Some(s) = a.as_slice() {
        Ok(percentile_f32_core(s, q))
    } else {
        let v: Vec<f32> = a.iter().copied().collect();
        Ok(percentile_f32_core(&v, q))
    }
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (rgb, sigma_thr=12.0))]
pub fn despike_isolated_impulses_rs<'py>(
    py: Python<'py>,
    rgb: PyReadonlyArray3<'py, f32>,
    sigma_thr: f32,
) -> PyResult<(Bound<'py, PyArray3<f32>>, usize)> {
    let a = rgb.as_array();
    let (h, w, c) = a.dim();
    if c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected RGB (H, W, 3)",
        ));
    }
    let slice_owned;
    let s = if let Some(sl) = a.as_slice() {
        sl
    } else {
        slice_owned = a.iter().copied().collect::<Vec<f32>>();
        &slice_owned
    };
    let (out, n) = py.detach(|| despike_isolated_impulses_core(s, h, w, sigma_thr));
    let arr3 = Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((arr3.into_pyarray(py), n))
}

#[cfg(feature = "python-module")]
type TiledBgArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<bool>>);

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (img, mask=None, tile_size=64, sigma_clip=3.0))]
pub fn tiled_bg_medians_rs<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, f64>,
    mask: Option<PyReadonlyArray2<'py, bool>>,
    tile_size: usize,
    sigma_clip: f64,
) -> PyResult<TiledBgArrays<'py>> {
    let a = img.as_array();
    let (h, w) = a.dim();
    let img_owned;
    let img_s = if let Some(s) = a.as_slice() {
        s
    } else {
        img_owned = a.iter().copied().collect::<Vec<f64>>();
        &img_owned
    };
    let mask_owned: Option<Vec<bool>> = mask.as_ref().map(|m| {
        let ma = m.as_array();
        ma.iter().copied().collect()
    });
    let (grid, valid, nty, ntx) = py.detach(|| {
        tiled_bg_medians_core(img_s, mask_owned.as_deref(), h, w, tile_size, sigma_clip)
    });
    let g2 = Array2::from_shape_vec((nty, ntx), grid)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let v2 = Array2::from_shape_vec((nty, ntx), valid)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((g2.into_pyarray(py), v2.into_pyarray(py)))
}

#[cfg(feature = "python-module")]
type CentroidArrays<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn measure_rgb_centroid_offsets_rs<'py>(
    py: Python<'py>,
    hwc: PyReadonlyArray3<'py, f32>,
    centers_xy: PyReadonlyArray2<'py, f64>,
    sat_cut: f64,
) -> PyResult<CentroidArrays<'py>> {
    let a = hwc.as_array();
    let (h, w, c) = a.dim();
    if c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("Expected (H, W, 3)"));
    }
    let c_arr = centers_xy.as_array();
    let (n, cc) = c_arr.dim();
    if cc != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err("centers_xy must be (N, 2)"));
    }
    let pts: Vec<(f64, f64)> = (0..n).map(|i| (c_arr[[i, 0]], c_arr[[i, 1]])).collect();
    let owned;
    let s = if let Some(sl) = a.as_slice() {
        sl
    } else {
        owned = a.iter().copied().collect::<Vec<f32>>();
        &owned
    };
    let (rg, bg, xy) = py.detach(|| measure_rgb_centroid_offsets_core(s, h, w, &pts, sat_cut));
    let m = rg.len();
    let to_arr = |v: Vec<[f64; 2]>| -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut flat = Vec::with_capacity(m * 2);
        for p in v {
            flat.push(p[0]);
            flat.push(p[1]);
        }
        Array2::from_shape_vec((m, 2), flat)
            .map(|x| x.into_pyarray(py))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    };
    Ok((to_arr(rg)?, to_arr(bg)?, to_arr(xy)?))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn apply_fringe_clamp_rs<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray3<'py, f32>,
    safe: PyReadonlyArray3<'py, f32>,
    bg_cons: PyReadonlyArray3<'py, f32>,
    rg_ref: PyReadonlyArray2<'py, f32>,
    bg_ref: PyReadonlyArray2<'py, f32>,
    annulus_w: PyReadonlyArray2<'py, f32>,
    sig_psf: f32,
    r_tol: f32,
    b_tol: f32,
    strength: f32,
    min_abs_adj: f32,
) -> PyResult<(Bound<'py, PyArray3<f32>>, usize)> {
    let aa = arr.as_array();
    let (h, w, c) = aa.dim();
    if c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("Expected (H, W, 3)"));
    }
    let arr_v: Vec<f32> = aa.iter().copied().collect();
    let safe_v: Vec<f32> = safe.as_array().iter().copied().collect();
    let bg_v: Vec<f32> = bg_cons.as_array().iter().copied().collect();
    let rg_v: Vec<f32> = rg_ref.as_array().iter().copied().collect();
    let bgr_v: Vec<f32> = bg_ref.as_array().iter().copied().collect();
    let aw_v: Vec<f32> = annulus_w.as_array().iter().copied().collect();
    let (out, n_adj) = py.detach(|| {
        apply_fringe_clamp_core(
            &arr_v, &safe_v, &bg_v, &rg_v, &bgr_v, &aw_v,
            sig_psf, r_tol, b_tol, strength, min_abs_adj,
        )
    });
    let out3 = Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((out3.into_pyarray(py), n_adj))
}

#[cfg(feature = "python-module")]
type YCbCrArrays<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<bool>>,
);

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn rgb_to_ycbcr_bt601_rs<'py>(
    py: Python<'py>,
    rgb: PyReadonlyArray3<'py, f32>,
) -> PyResult<YCbCrArrays<'py>> {
    let a = rgb.as_array();
    let (h, w, c) = a.dim();
    if c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("Expected (H, W, 3)"));
    }
    let owned;
    let s = if let Some(sl) = a.as_slice() {
        sl
    } else {
        owned = a.iter().copied().collect::<Vec<f32>>();
        &owned
    };
    let (yv, cbv, crv, fv) = py.detach(|| rgb_to_ycbcr_bt601_core(s, h * w));
    let mk_f = |v: Vec<f32>| {
        Array2::from_shape_vec((h, w), v)
            .map(|x| x.into_pyarray(py))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    };
    let f2 = Array2::from_shape_vec((h, w), fv)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    Ok((mk_f(yv)?, mk_f(cbv)?, mk_f(crv)?, f2))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn ycbcr_blend_to_rgb_rs<'py>(
    py: Python<'py>,
    rgb_orig: PyReadonlyArray3<'py, f32>,
    y_arr: PyReadonlyArray2<'py, f32>,
    cb_in: PyReadonlyArray2<'py, f32>,
    cr_in: PyReadonlyArray2<'py, f32>,
    cb_low: PyReadonlyArray2<'py, f32>,
    cr_low: PyReadonlyArray2<'py, f32>,
    w_arr: PyReadonlyArray2<'py, f32>,
    fin: PyReadonlyArray2<'py, bool>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let aa = rgb_orig.as_array();
    let (h, w, c) = aa.dim();
    if c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("Expected (H, W, 3)"));
    }
    let rgb_v: Vec<f32> = aa.iter().copied().collect();
    let y_v: Vec<f32> = y_arr.as_array().iter().copied().collect();
    let cbi_v: Vec<f32> = cb_in.as_array().iter().copied().collect();
    let cri_v: Vec<f32> = cr_in.as_array().iter().copied().collect();
    let cbl_v: Vec<f32> = cb_low.as_array().iter().copied().collect();
    let crl_v: Vec<f32> = cr_low.as_array().iter().copied().collect();
    let w_v: Vec<f32> = w_arr.as_array().iter().copied().collect();
    let f_v: Vec<bool> = fin.as_array().iter().copied().collect();
    let out = py.detach(|| {
        ycbcr_blend_to_rgb_core(&rgb_v, &y_v, &cbi_v, &cri_v, &cbl_v, &crl_v, &w_v, &f_v)
    });
    let out3 = Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(out3.into_pyarray(py))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (arr, lut1, lut2=None, mask=None, lo=0.0, span=1.0, gamma=1.0, eff_contrast_d=0.0, sat_boost=1.0, sky_med=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn auto_ghs_apply_rs<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray3<'py, f32>,
    lut1: PyReadonlyArray1<'py, f32>,
    lut2: Option<PyReadonlyArray1<'py, f32>>,
    mask: Option<PyReadonlyArray2<'py, f32>>,
    lo: f32,
    span: f32,
    gamma: f32,
    eff_contrast_d: f32,
    sat_boost: f32,
    sky_med: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let aa = arr.as_array();
    let (h, w, c) = aa.dim();
    if c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("Expected (H, W, 3)"));
    }
    let l1_s = lut1.as_slice()?;
    if l1_s.len() != 65536 {
        return Err(pyo3::exceptions::PyValueError::new_err("lut1 must have 65536 entries"));
    }
    let l1_arr: &[f32; 65536] = l1_s.try_into().unwrap();
    let l2_arr: Option<&[f32; 65536]> = if let Some(ref l2) = lut2 {
        let s = l2.as_slice()?;
        if s.len() != 65536 {
            return Err(pyo3::exceptions::PyValueError::new_err("lut2 must have 65536 entries"));
        }
        Some(s.try_into().unwrap())
    } else {
        None
    };
    let arr_owned;
    let arr_s = if let Some(s) = aa.as_slice() {
        s
    } else {
        arr_owned = aa.iter().copied().collect::<Vec<f32>>();
        &arr_owned
    };
    let mask_owned: Option<Vec<f32>> = mask.as_ref().map(|m| m.as_array().iter().copied().collect());
    let out = py.detach(|| {
        auto_ghs_apply_core(
            arr_s,
            l1_arr,
            l2_arr,
            mask_owned.as_deref(),
            h * w,
            lo,
            span,
            gamma,
            eff_contrast_d,
            sat_boost,
            sky_med,
        )
    });
    let out3 = Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(out3.into_pyarray(py))
}

/// Build `(6, H, W)` Dual-Range tensor (3-ch `y_asinh` + 3-ch `y_hdr_log`) in a single parallel pass.
pub fn build_6ch_dual_range_core(
    lin_hwc: &[f32],
    h: usize,
    w: usize,
    sky_rgb: [f32; 3],
    scale_asinh: f32,
    s_hdr: f32,
    softness: f32,
    sky_pedestal_norm: f32,
    ceil_ref: f32,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0_f32; 6 * hw];
    if hw == 0 || lin_hwc.len() < hw * 3 {
        return out;
    }

    let scale_pos = scale_asinh.max(1e-6);
    let k = softness.max(1e-3);
    let asinh_denom = k.asinh();
    let black = [
        sky_rgb[0] - sky_pedestal_norm * scale_asinh,
        sky_rgb[1] - sky_pedestal_norm * scale_asinh,
        sky_rgb[2] - sky_pedestal_norm * scale_asinh,
    ];
    let ceil_eff = if ceil_ref > 0.0 {
        ceil_ref
    } else if scale_asinh > 0.0 && scale_asinh < 10.0 {
        1.0
    } else {
        65535.0
    };
    let s_hdr_pos = s_hdr.max(1e-6);
    let log_denom = (ceil_eff / s_hdr_pos).ln_1p().max(1e-6);

    let (p0, rest) = out.split_at_mut(hw);
    let (p1, rest) = rest.split_at_mut(hw);
    let (p2, rest) = rest.split_at_mut(hw);
    let (p3, rest) = rest.split_at_mut(hw);
    let (p4, p5) = rest.split_at_mut(hw);

    let row_len = w.max(1);
    (
        p0.par_chunks_mut(row_len),
        p1.par_chunks_mut(row_len),
        p2.par_chunks_mut(row_len),
        p3.par_chunks_mut(row_len),
        p4.par_chunks_mut(row_len),
        p5.par_chunks_mut(row_len),
        lin_hwc[..hw * 3].par_chunks(row_len * 3),
    )
        .into_par_iter()
        .for_each(|(r0, r1, r2, r3, r4, r5, src)| {
            let n = r0.len();
            for x in 0..n {
                let s_idx = x * 3;
                let vr = src[s_idx];
                let vg = src[s_idx + 1];
                let vb = src[s_idx + 2];

                if vr.is_finite() {
                    let xn = ((vr - black[0]) / scale_pos).max(0.0);
                    r0[x] = ((k * xn).asinh() / asinh_denom).clamp(0.0, 1.0);
                    let ex = (vr - sky_rgb[0]).max(0.0);
                    r3[x] = ((ex / s_hdr_pos).ln_1p() / log_denom).clamp(0.0, 1.0);
                } else {
                    r0[x] = vr;
                    r3[x] = vr;
                }

                if vg.is_finite() {
                    let xn = ((vg - black[1]) / scale_pos).max(0.0);
                    r1[x] = ((k * xn).asinh() / asinh_denom).clamp(0.0, 1.0);
                    let ex = (vg - sky_rgb[1]).max(0.0);
                    r4[x] = ((ex / s_hdr_pos).ln_1p() / log_denom).clamp(0.0, 1.0);
                } else {
                    r1[x] = vg;
                    r4[x] = vg;
                }

                if vb.is_finite() {
                    let xn = ((vb - black[2]) / scale_pos).max(0.0);
                    r2[x] = ((k * xn).asinh() / asinh_denom).clamp(0.0, 1.0);
                    let ex = (vb - sky_rgb[2]).max(0.0);
                    r5[x] = ((ex / s_hdr_pos).ln_1p() / log_denom).clamp(0.0, 1.0);
                } else {
                    r2[x] = vb;
                    r5[x] = vb;
                }
            }
        });

    out
}

/// Fused parallel `Exact Unscreen` + `Screen(sl_st_deep, T_star)` recomposition.
pub fn exact_unscreen_recompose_core(
    orig_st_ref: &[f32],
    sl_st_anchor: &[f32],
    sl_st_deep: &[f32],
    denom_floor: f32,
) -> Vec<f32> {
    let n = orig_st_ref
        .len()
        .min(sl_st_anchor.len())
        .min(sl_st_deep.len());
    let n3 = (n / 3) * 3;
    let mut out = vec![0.0_f32; n3];
    if n3 == 0 {
        return out;
    }
    let floor_v = denom_floor.max(1e-4);
    (
        orig_st_ref[..n3].par_chunks(3),
        sl_st_anchor[..n3].par_chunks(3),
        sl_st_deep[..n3].par_chunks(3),
        out.par_chunks_mut(3),
    )
        .into_par_iter()
        .for_each(|(o, a, d, dst)| {
            let fin_d = d[0].is_finite() && d[1].is_finite() && d[2].is_finite();
            if !fin_d {
                dst[0] = f32::NAN;
                dst[1] = f32::NAN;
                dst[2] = f32::NAN;
                return;
            }
            let fin_oa = o[0].is_finite()
                && o[1].is_finite()
                && o[2].is_finite()
                && a[0].is_finite()
                && a[1].is_finite()
                && a[2].is_finite();
            for c in 0..3 {
                let t_star = if fin_oa {
                    let oc = o[c].clamp(0.0, 1.0);
                    let ac = a[c].clamp(0.0, 1.0);
                    let den = (1.0 - ac).max(floor_v);
                    ((oc - ac) / den).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dc = d[c].clamp(0.0, 1.0);
                dst[c] = (1.0 - (1.0 - dc) * (1.0 - t_star)).clamp(0.0, 1.0);
            }
        });
    out
}

/// Fused parallel ``out = clamp((1 - w) * base + w * alt, 0, 1)`` for 2D weight mask ``w[y, x]``.
pub fn masked_lerp_01_core(base: &[f32], alt: &[f32], mask: &[f32], h: usize, w: usize) -> Vec<f32> {
    let n_px = h.saturating_mul(w);
    let n3 = n_px.saturating_mul(3);
    let mut out = vec![0.0_f32; n3];
    if n_px == 0 || base.len() < n3 || alt.len() < n3 || mask.len() < n_px {
        return out;
    }
    (
        base[..n3].par_chunks(3),
        alt[..n3].par_chunks(3),
        mask[..n_px].par_iter(),
        out.par_chunks_mut(3),
    )
        .into_par_iter()
        .for_each(|(b, a, &wt, dst)| {
            let wv = if wt.is_finite() { wt.clamp(0.0, 1.0) } else { 0.0 };
            let inv = 1.0 - wv;
            for c in 0..3 {
                let bv = b[c];
                let av = a[c];
                dst[c] = if bv.is_finite() && av.is_finite() {
                    (inv * bv + wv * av).clamp(0.0, 1.0)
                } else {
                    f32::NAN
                };
            }
        });
    out
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (lin_hwc, sky_rgb, scale_asinh, s_hdr, softness=24.0, sky_pedestal_norm=0.010, ceil_ref=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn build_6ch_dual_range_rs<'py>(
    py: Python<'py>,
    lin_hwc: PyReadonlyArray3<'py, f32>,
    sky_rgb: PyReadonlyArray1<'py, f32>,
    scale_asinh: f32,
    s_hdr: f32,
    softness: f32,
    sky_pedestal_norm: f32,
    ceil_ref: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let aa = lin_hwc.as_array();
    let (h, w, c) = aa.dim();
    if c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("Expected (H, W, 3)"));
    }
    let sky_arr = sky_rgb.as_array();
    if sky_arr.len() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("sky_rgb must have 3 elements"));
    }
    let sky_v = [sky_arr[0], sky_arr[1], sky_arr[2]];
    let lin_owned;
    let lin_s = if let Some(s) = aa.as_slice() {
        s
    } else {
        lin_owned = aa.iter().copied().collect::<Vec<f32>>();
        &lin_owned
    };
    let out = py.detach(|| {
        build_6ch_dual_range_core(
            lin_s,
            h,
            w,
            sky_v,
            scale_asinh,
            s_hdr,
            softness,
            sky_pedestal_norm,
            ceil_ref,
        )
    });
    let out3 = Array3::from_shape_vec((6, h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(out3.into_pyarray(py))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (orig_st_ref, sl_st_anchor, sl_st_deep, denom_floor=0.05))]
pub fn exact_unscreen_recompose_rs<'py>(
    py: Python<'py>,
    orig_st_ref: PyReadonlyArray3<'py, f32>,
    sl_st_anchor: PyReadonlyArray3<'py, f32>,
    sl_st_deep: PyReadonlyArray3<'py, f32>,
    denom_floor: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let oa = orig_st_ref.as_array();
    let aa = sl_st_anchor.as_array();
    let da = sl_st_deep.as_array();
    let (h, w, c) = oa.dim();
    if c != 3 || aa.dim() != (h, w, 3) || da.dim() != (h, w, 3) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected three matching (H, W, 3) arrays",
        ));
    }
    let o_owned;
    let o_s = if let Some(s) = oa.as_slice() {
        s
    } else {
        o_owned = oa.iter().copied().collect::<Vec<f32>>();
        &o_owned
    };
    let a_owned;
    let a_s = if let Some(s) = aa.as_slice() {
        s
    } else {
        a_owned = aa.iter().copied().collect::<Vec<f32>>();
        &a_owned
    };
    let d_owned;
    let d_s = if let Some(s) = da.as_slice() {
        s
    } else {
        d_owned = da.iter().copied().collect::<Vec<f32>>();
        &d_owned
    };
    let out = py.detach(|| exact_unscreen_recompose_core(o_s, a_s, d_s, denom_floor));
    let out3 = Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(out3.into_pyarray(py))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (base01, alt01, mask2d))]
pub fn masked_lerp_01_rs<'py>(
    py: Python<'py>,
    base01: PyReadonlyArray3<'py, f32>,
    alt01: PyReadonlyArray3<'py, f32>,
    mask2d: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let ba = base01.as_array();
    let aa = alt01.as_array();
    let ma = mask2d.as_array();
    let (h, w, c) = ba.dim();
    if c != 3 || aa.dim() != (h, w, 3) || ma.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected base01/alt01 (H, W, 3) and mask2d (H, W)",
        ));
    }
    let b_owned;
    let b_s = if let Some(s) = ba.as_slice() {
        s
    } else {
        b_owned = ba.iter().copied().collect::<Vec<f32>>();
        &b_owned
    };
    let a_owned;
    let a_s = if let Some(s) = aa.as_slice() {
        s
    } else {
        a_owned = aa.iter().copied().collect::<Vec<f32>>();
        &a_owned
    };
    let m_owned;
    let m_s = if let Some(s) = ma.as_slice() {
        s
    } else {
        m_owned = ma.iter().copied().collect::<Vec<f32>>();
        &m_owned
    };
    let out = py.detach(|| masked_lerp_01_core(b_s, a_s, m_s, h, w));
    let out3 = Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(out3.into_pyarray(py))
}

// ============================================================================
// AP-40: AI Scene/Regime Classifier Feature Extraction & MLP16 Inference
// ============================================================================

#[inline]
fn erf_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax <= 3.5 {
        // Exact alternating series converges below 1e-16 within 45 terms for |x| <= 3.5
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = term;
        for n in 1..48 {
            term *= -x2 / (n as f64);
            let contrib = term / ((2 * n + 1) as f64);
            sum += contrib;
            if contrib.abs() <= 1e-16 * sum.abs() {
                break;
            }
        }
        sign * std::f64::consts::FRAC_2_SQRT_PI * sum
    } else if ax >= 8.0 {
        sign
    } else {
        // Modified Lentz continued fraction for erfc(ax): exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + (2/2)/(x + ...)))
        let mut b = ax;
        let mut c = 1.0e30_f64;
        let mut d = 1.0 / b;
        let mut h = d;
        for k in 1..40 {
            let a = (k as f64) * 0.5;
            b = ax;
            d = b + a * d;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + a / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let erfc = (-ax * ax).exp() * (0.5 * std::f64::consts::FRAC_2_SQRT_PI) * h;
        sign * (1.0 - erfc)
    }
}

#[inline]
fn kth_f32_inplace(vals: &mut [f32], k: usize) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let kk = k.min(vals.len() - 1);
    let (_, &mut val, _) = vals.select_nth_unstable_by(kk, cmp_finite_f32);
    val
}

fn ap40_part_qs(vals: &mut [f32]) -> (f64, f64, f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let k0 = n / 2;
    let k1 = (n - 1).min((0.95 * (n as f64)) as usize).max(k0);
    let k2 = (n - 1).min((0.999 * (n as f64)) as usize).max(k1);
    let k3 = (n - 1).min((0.9999 * (n as f64)) as usize).max(k2);
    let p0 = kth_f32_inplace(vals, k0) as f64;
    let p1 = kth_f32_inplace(&mut vals[k0..], k1 - k0) as f64;
    let p2 = kth_f32_inplace(&mut vals[k1..], k2 - k1) as f64;
    let p3 = kth_f32_inplace(&mut vals[k2..], k3 - k2) as f64;
    (p0, p1, p2, p3)
}

fn ap40_gauss_kernel_1d(sigma: f64) -> Vec<f32> {
    let rad = (3.0 * sigma).ceil() as isize;
    let len = (2 * rad + 1) as usize;
    let mut k64 = Vec::with_capacity(len);
    let mut sum = 0.0_f64;
    for d in -rad..=rad {
        let df = d as f64;
        let v = (-0.5 * (df / sigma) * (df / sigma)).exp();
        k64.push(v);
        sum += v;
    }
    k64.into_iter().map(|v| (v / sum) as f32).collect()
}

fn ap40_gauss_sep_2d(img: &[f32], h: usize, w: usize, kernel: &[f32]) -> Vec<f32> {
    let r = (kernel.len() - 1) / 2;
    let chunk_rows = (h / 8).max(16);
    let chunk = w * chunk_rows;
    let mut tmp = vec![0.0_f32; h * w];
    tmp.par_chunks_mut(chunk).enumerate().for_each(|(ci, out_block)| {
        let y_start = ci * chunk_rows;
        let rows = out_block.len() / w;
        for ly in 0..rows {
            let y = y_start + ly;
            let row = &img[y * w..(y + 1) * w];
            let out_row = &mut out_block[ly * w..(ly + 1) * w];
            for (x, out_val) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for (ki, &kv) in kernel.iter().enumerate() {
                    let sx = (x as isize + ki as isize - r as isize)
                        .clamp(0, (w - 1) as isize) as usize;
                    acc += kv * row[sx];
                }
                *out_val = acc;
            }
        }
    });
    let mut out = vec![0.0_f32; h * w];
    out.par_chunks_mut(chunk).enumerate().for_each(|(ci, out_block)| {
        let y_start = ci * chunk_rows;
        let rows = out_block.len() / w;
        for ly in 0..rows {
            let y = y_start + ly;
            let out_row = &mut out_block[ly * w..(ly + 1) * w];
            for (ki, &kv) in kernel.iter().enumerate() {
                let sy = (y as isize + ki as isize - r as isize)
                    .clamp(0, (h - 1) as isize) as usize;
                let src_row = &tmp[sy * w..(sy + 1) * w];
                for (dst, &sv) in out_row.iter_mut().zip(src_row.iter()) {
                    *dst += kv * sv;
                }
            }
        }
    });
    out
}

const MED25_NET: [(usize, usize); 140] = [
    (0,1), (2,3), (4,5), (6,7), (8,9), (10,11), (12,13), (14,15), (16,17), (18,19), (20,21), (22,23),
    (0,2), (1,3), (4,6), (5,7), (8,10), (9,11), (12,14), (13,15), (16,18), (17,19), (20,22), (21,23),
    (1,2), (5,6), (9,10), (13,14), (17,18), (21,22), (0,4), (1,5), (2,6), (3,7), (8,12), (9,13),
    (10,14), (11,15), (16,20), (17,21), (18,22), (19,23), (2,4), (3,5), (10,12), (11,13), (18,20),
    (19,21), (1,2), (3,4), (5,6), (9,10), (11,12), (13,14), (17,18), (19,20), (21,22), (0,8),
    (1,9), (2,10), (3,11), (4,12), (5,13), (6,14), (7,15), (16,24), (4,8), (5,9), (6,10), (7,11),
    (20,24), (2,4), (3,5), (6,8), (7,9), (10,12), (11,13), (18,20), (19,21), (22,24), (1,2),
    (3,4), (5,6), (7,8), (9,10), (11,12), (13,14), (17,18), (19,20), (21,22), (23,24), (0,16),
    (1,17), (2,18), (3,19), (4,20), (5,21), (6,22), (7,23), (8,24), (8,16), (9,17), (10,18),
    (11,19), (12,20), (13,21), (14,22), (15,23), (4,8), (5,9), (6,10), (7,11), (12,16), (13,17),
    (14,18), (15,19), (20,24), (2,4), (3,5), (6,8), (7,9), (10,12), (11,13), (14,16), (15,17),
    (18,20), (19,21), (22,24), (1,2), (3,4), (5,6), (7,8), (9,10), (11,12), (13,14), (15,16),
    (17,18), (19,20), (21,22), (23,24),
];

#[inline]
fn fast_median_25(win: &mut [f32; 25]) -> f32 {
    for &(i, j) in &MED25_NET {
        let a = win[i];
        let b = win[j];
        win[i] = a.min(b);
        win[j] = a.max(b);
    }
    win[12]
}

#[inline]
fn fast_median_25_x8(mut win: [[f32; 8]; 25]) -> [f32; 8] {
    for &(i, j) in &MED25_NET {
        for l in 0..8 {
            let a = win[i][l];
            let b = win[j][l];
            win[i][l] = a.min(b);
            win[j][l] = a.max(b);
        }
    }
    win[12]
}

fn ap40_median5x5_2d(img: &[f32], h: usize, w: usize) -> Vec<f32> {
    let chunk_rows = (h / 8).max(16);
    let chunk = w * chunk_rows;
    let mut out = vec![0.0_f32; h * w];
    let run_block = |(ci, out_block): (usize, &mut [f32])| {
        let y_start = ci * chunk_rows;
        let rows = out_block.len() / w;
        for ly in 0..rows {
            let y = y_start + ly;
            let ys = [
                (y as isize - 2).clamp(0, (h - 1) as isize) as usize,
                (y as isize - 1).clamp(0, (h - 1) as isize) as usize,
                y,
                (y as isize + 1).clamp(0, (h - 1) as isize) as usize,
                (y as isize + 2).clamp(0, (h - 1) as isize) as usize,
            ];
            let r0 = &img[ys[0] * w..(ys[0] + 1) * w];
            let r1 = &img[ys[1] * w..(ys[1] + 1) * w];
            let r2 = &img[ys[2] * w..(ys[2] + 1) * w];
            let r3 = &img[ys[3] * w..(ys[3] + 1) * w];
            let r4 = &img[ys[4] * w..(ys[4] + 1) * w];
            let out_row = &mut out_block[ly * w..(ly + 1) * w];
            let mut x = 0usize;
            while x < 2 && x < w {
                let xs = [
                    (x as isize - 2).clamp(0, (w - 1) as isize) as usize,
                    (x as isize - 1).clamp(0, (w - 1) as isize) as usize,
                    x,
                    (x + 1).min(w - 1),
                    (x + 2).min(w - 1),
                ];
                let mut win = [0.0_f32; 25];
                for (ri, row) in [r0, r1, r2, r3, r4].iter().enumerate() {
                    for (xi, &xx) in xs.iter().enumerate() {
                        win[ri * 5 + xi] = row[xx];
                    }
                }
                out_row[x] = fast_median_25(&mut win);
                x += 1;
            }
            while x >= 2 && x + 10 <= w {
                let mut win8 = [[0.0_f32; 8]; 25];
                for (ri, row) in [r0, r1, r2, r3, r4].iter().enumerate() {
                    for dx in 0..5 {
                        let base = x + dx - 2;
                        let slot = &mut win8[ri * 5 + dx];
                        slot.copy_from_slice(&row[base..base + 8]);
                    }
                }
                let res = fast_median_25_x8(win8);
                out_row[x..x + 8].copy_from_slice(&res);
                x += 8;
            }
            while x < w {
                let xs = [
                    (x as isize - 2).clamp(0, (w - 1) as isize) as usize,
                    (x as isize - 1).clamp(0, (w - 1) as isize) as usize,
                    x,
                    (x + 1).min(w - 1),
                    (x + 2).min(w - 1),
                ];
                let mut win = [0.0_f32; 25];
                for (ri, row) in [r0, r1, r2, r3, r4].iter().enumerate() {
                    for (xi, &xx) in xs.iter().enumerate() {
                        win[ri * 5 + xi] = row[xx];
                    }
                }
                out_row[x] = fast_median_25(&mut win);
                x += 1;
            }
        }
    };
    if h * w >= 20_000 {
        out.par_chunks_mut(chunk).enumerate().for_each(run_block);
    } else {
        out.chunks_mut(chunk).enumerate().for_each(run_block);
    }
    out
}

fn ap40_box_area_2d(img: &[f32], sh: usize, sw: usize, th: usize, tw: usize) -> Vec<f32> {
    let w1 = sw + 1;
    let mut cs = vec![0.0_f64; (sh + 1) * w1];
    for y in 0..sh {
        let mut row_sum = 0.0_f64;
        for x in 0..sw {
            row_sum += img[y * sw + x] as f64;
            cs[(y + 1) * w1 + (x + 1)] = cs[y * w1 + (x + 1)] + row_sum;
        }
    }
    let mut out = vec![0.0_f32; th * tw];
    for r in 0..th {
        let y0 = (r * sh) / th;
        let y1 = (((r + 1) * sh) / th).max(y0 + 1);
        let dy = (y1 - y0) as f64;
        for c in 0..tw {
            let x0 = (c * sw) / tw;
            let x1 = (((c + 1) * sw) / tw).max(x0 + 1);
            let sum = cs[y1 * w1 + x1] - cs[y0 * w1 + x1] - cs[y1 * w1 + x0] + cs[y0 * w1 + x0];
            out[r * tw + c] = (sum / (dy * ((x1 - x0) as f64))) as f32;
        }
    }
    out
}

fn ap40_bilinear_2d(img: &[f32], sh: usize, sw: usize, th: usize, tw: usize) -> Vec<f32> {
    let mut xs_idx0 = Vec::with_capacity(tw);
    let mut xs_idx1 = Vec::with_capacity(tw);
    let mut xs_w = Vec::with_capacity(tw);
    for c in 0..tw {
        let xf = (((c as f64) + 0.5) * (sw as f64) / (tw as f64) - 0.5)
            .clamp(0.0, (sw - 1) as f64);
        let x0 = xf.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        xs_idx0.push(x0);
        xs_idx1.push(x1);
        xs_w.push((xf - (x0 as f64)) as f32);
    }
    let mut out = vec![0.0_f32; th * tw];
    for r in 0..th {
        let yf = (((r as f64) + 0.5) * (sh as f64) / (th as f64) - 0.5)
            .clamp(0.0, (sh - 1) as f64);
        let y0 = yf.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (yf - (y0 as f64)) as f32;
        let r0 = &img[y0 * sw..(y0 + 1) * sw];
        let r1 = &img[y1 * sw..(y1 + 1) * sw];
        let o = &mut out[r * tw..(r + 1) * tw];
        for c in 0..tw {
            let wx = xs_w[c];
            let x0 = xs_idx0[c];
            let x1 = xs_idx1[c];
            let v0 = (1.0 - wx) * r0[x0] + wx * r0[x1];
            let v1 = (1.0 - wx) * r1[x0] + wx * r1[x1];
            o[c] = (1.0 - wy) * v0 + wy * v1;
        }
    }
    out
}

fn solve_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> [f64; 6] {
    for i in 0..6 {
        let mut piv = i;
        let mut max_v = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            if row[i].abs() > max_v {
                max_v = row[i].abs();
                piv = r;
            }
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = if a[i][i].abs() > 1e-12 { a[i][i] } else { 1e-12 };
        for r in (i + 1)..6 {
            let f = a[r][i] / diag;
            for c in i..6 {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = [0.0_f64; 6];
    for i in (0..6).rev() {
        let mut s = b[i];
        for c in (i + 1)..6 {
            s -= a[i][c] * x[c];
        }
        let diag = if a[i][i].abs() > 1e-12 { a[i][i] } else { 1e-12 };
        x[i] = s / diag;
    }
    x
}

fn ap40_fast_poly_bg(lum: &[f32], th: usize, tw: usize) -> Vec<f32> {
    const GW: usize = 40;
    const GH: usize = 24;
    let sm = ap40_box_area_2d(lum, th, tw, GH, GW);
    let n = GW * GH;
    let mut z: Vec<f64> = sm.iter().map(|&v| v as f64).collect();
    let mut z_sort = z.clone();
    let k1 = (0.65 * (n as f64)) as usize;
    let (_, &mut q65, _) = z_sort.select_nth_unstable_by(k1, |a, b| a.total_cmp(b));

    let mut poly_rows = Vec::with_capacity(n);
    for yy in 0..GH {
        let yn = ((yy as f64) - 12.0) / 12.0;
        for xx in 0..GW {
            let xn = ((xx as f64) - 20.0) / 20.0;
            poly_rows.push([1.0, xn, yn, xn * xn, yn * yn, xn * yn]);
        }
    }

    let fit_coef = |mask: &[bool]| -> Option<[f64; 6]> {
        let mut count = 0usize;
        let mut ata = [[0.0_f64; 6]; 6];
        let mut atb = [0.0_f64; 6];
        for idx in 0..n {
            if mask[idx] {
                count += 1;
                let r = &poly_rows[idx];
                let zi = z[idx];
                for i in 0..6 {
                    atb[i] += r[i] * zi;
                    for j in 0..6 {
                        ata[i][j] += r[i] * r[j];
                    }
                }
            }
        }
        if count < 12 {
            return None;
        }
        for (i, row) in ata.iter_mut().enumerate() {
            row[i] += 1e-4;
        }
        Some(solve_6x6(ata, atb))
    };

    let mask1: Vec<bool> = z.iter().map(|&v| v <= q65).collect();
    let Some(mut coef) = fit_coef(&mask1) else {
        let med = fast_median_f64_inplace(&mut z) as f32;
        return vec![med; th * tw];
    };
    let res: Vec<f64> = (0..n)
        .map(|i| {
            let r = &poly_rows[i];
            let pred: f64 = (0..6).map(|k| r[k] * coef[k]).sum();
            z[i] - pred
        })
        .collect();
    let mut res_sort = res.clone();
    let k2 = (0.75 * (n as f64)) as usize;
    let (_, &mut q75, _) = res_sort.select_nth_unstable_by(k2, |a, b| a.total_cmp(b));
    let mask2: Vec<bool> = res.iter().map(|&v| v <= q75).collect();
    if let Some(c2) = fit_coef(&mask2) {
        coef = c2;
    }
    let mut bg_sm = vec![0.0_f32; n];
    for i in 0..n {
        let r = &poly_rows[i];
        let pred: f64 = (0..6).map(|k| r[k] * coef[k]).sum();
        bg_sm[i] = pred as f32;
    }
    ap40_bilinear_2d(&bg_sm, GH, GW, th, tw)
}

fn ap40_cc8_largest_stats(mask: &[u8], h: usize, w: usize) -> (usize, usize, usize) {
    let n = h * w;
    let mut visited = vec![0u8; n];
    let mut queue = Vec::with_capacity(256);
    let mut best_area = 0usize;
    let mut best_bw = 0usize;
    let mut best_bh = 0usize;
    for sy in 0..h {
        for sx in 0..w {
            let sidx = sy * w + sx;
            if mask[sidx] == 0 || visited[sidx] != 0 {
                continue;
            }
            visited[sidx] = 1;
            queue.clear();
            queue.push(sidx);
            let mut head = 0usize;
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            while head < queue.len() {
                let cur = queue[head];
                head += 1;
                let cy = cur / w;
                let cx = cur % w;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                for dy in -1_isize..=1 {
                    let ny = cy as isize + dy;
                    if ny < 0 || ny >= h as isize {
                        continue;
                    }
                    let nyu = ny as usize;
                    for dx in -1_isize..=1 {
                        if dy == 0 && dx == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        if nx < 0 || nx >= w as isize {
                            continue;
                        }
                        let nidx = nyu * w + (nx as usize);
                        if mask[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            queue.push(nidx);
                        }
                    }
                }
            }
            let area = queue.len();
            if area > best_area {
                best_area = area;
                best_bw = max_x - min_x + 1;
                best_bh = max_y - min_y + 1;
            }
        }
    }
    (best_area, best_bw, best_bh)
}

#[inline]
fn ap40_std_stride4(vals: &[f32]) -> f64 {
    let mut cnt = 0usize;
    let mut sum = 0.0_f64;
    let mut sum2 = 0.0_f64;
    for v in vals.iter().step_by(4) {
        let vf = *v as f64;
        sum += vf;
        sum2 += vf * vf;
        cnt += 1;
    }
    if cnt == 0 {
        return 0.0;
    }
    let mean = sum / (cnt as f64);
    (sum2 / (cnt as f64) - mean * mean).max(0.0).sqrt()
}

pub struct Ap40Output {
    pub features: [f32; 26],
    pub probs: [f32; 4],
    pub d_ood: f64,
    pub is_valid: bool,
    pub snr_9999: f32,
    pub star_pk: f32,
    pub ch_diff: f32,
    pub nan_frac: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn ap40_extract_and_infer_core<F>(
    h: usize,
    w: usize,
    pixel_at: F,
    is_lp: f64,
    is_bb: f64,
    star_density: Option<f64>,
    median_fwhm: f64,
    scaler_med: &[f32; 26],
    scaler_scale: &[f32; 26],
    ws: &[f32; 4 * 26],
    bs: &[f32; 4],
    w1: &[f32; 16 * 26],
    b1: &[f32; 16],
    w2: &[f32; 4 * 16],
    b2: &[f32; 4],
    temperature: f64,
) -> Ap40Output
where
    F: Fn(usize, usize) -> [f32; 3] + Sync,
{
    let y0 = if h >= 64 { (0.06_f64 * (h as f64)).round() as usize } else { 0 };
    let x0 = if w >= 64 { (0.06_f64 * (w as f64)).round() as usize } else { 0 };
    let y1 = (y0 + 1).max(h.saturating_sub(y0)).min(h);
    let x1 = (x0 + 1).max(w.saturating_sub(x0)).min(w);
    let ch = y1.saturating_sub(y0).max(1);
    let cw = x1.saturating_sub(x0).max(1);
    let max_dim = ch.max(cw);
    let (th, tw) = if max_dim <= 280 {
        (ch, cw)
    } else {
        let s = 280.0 / (max_dim as f64);
        (
            ((ch as f64 * s).round() as usize).max(16),
            ((cw as f64 * s).round() as usize).max(16),
        )
    };
    let ys: Vec<usize> = (0..th).map(|r| ((r * ch) / th).min(ch - 1)).collect();
    let xs: Vec<usize> = (0..tw).map(|c| ((c * cw) / tw).min(cw - 1)).collect();

    let mut thumb = vec![0.0_f32; th * tw * 3];
    if ch >= 256 {
        thumb
            .par_chunks_mut(tw * 3)
            .enumerate()
            .for_each(|(r, row_out)| {
                let sy = y0 + ys[r];
                for c in 0..tw {
                    let p = pixel_at(sy, x0 + xs[c]);
                    row_out[c * 3] = p[0];
                    row_out[c * 3 + 1] = p[1];
                    row_out[c * 3 + 2] = p[2];
                }
            });
    } else {
        for (r, &yr) in ys.iter().enumerate() {
            let sy = y0 + yr;
            for (c, &xc) in xs.iter().enumerate() {
                let p = pixel_at(sy, x0 + xc);
                let base = (r * tw + c) * 3;
                thumb[base] = p[0];
                thumb[base + 1] = p[1];
                thumb[base + 2] = p[2];
            }
        }
    }

    let n_px = th * tw;
    let mut lum_raw = vec![0.0_f32; n_px];
    let mut fin_vals = Vec::with_capacity(n_px);
    let mut fin_mask = vec![true; n_px];
    for i in 0..n_px {
        let r = thumb[i * 3];
        let g = thumb[i * 3 + 1];
        let b = thumb[i * 3 + 2];
        let l = 0.2126_f32 * r + 0.7152_f32 * g + 0.0722_f32 * b;
        if l.is_finite() && r.is_finite() && g.is_finite() && b.is_finite() {
            lum_raw[i] = l;
            fin_vals.push(l);
        } else {
            fin_mask[i] = false;
        }
    }
    let n_fin = fin_vals.len();
    let nan_frac = 1.0_f64 - (n_fin as f64) / (n_px.max(1) as f64);
    if nan_frac > 0.5 || n_fin == 0 {
        let zero_out = [0.0_f32; 26];
        let (probs, d_ood) = ap40_infer_mlp16(
            &zero_out, scaler_med, scaler_scale, ws, bs, w1, b1, w2, b2, temperature,
        );
        return Ap40Output {
            features: zero_out,
            probs,
            d_ood,
            is_valid: false,
            snr_9999: 0.0,
            star_pk: 0.0,
            ch_diff: 0.0,
            nan_frac: nan_frac as f32,
        };
    }
    if n_fin < n_px {
        let med_ok = fast_median_f32_inplace(&mut fin_vals) as f32;
        for i in 0..n_px {
            if !fin_mask[i] {
                thumb[i * 3] = med_ok;
                thumb[i * 3 + 1] = med_ok;
                thumb[i * 3 + 2] = med_ok;
                lum_raw[i] = med_ok;
            }
        }
    }

    let mut max_rg = 0.0_f32;
    let mut max_bg = 0.0_f32;
    for r in (0..th).step_by(4) {
        for c in (0..tw).step_by(4) {
            let b = (r * tw + c) * 3;
            max_rg = max_rg.max((thumb[b] - thumb[b + 1]).abs());
            max_bg = max_bg.max((thumb[b + 2] - thumb[b + 1]).abs());
        }
    }
    let ch_diff = (max_rg + max_bg) as f64;

    let bg = ap40_fast_poly_bg(&lum_raw, th, tw);
    let lum_flat: Vec<f32> = lum_raw.iter().zip(bg.iter()).map(|(&a, &b)| a - b).collect();

    let k15 = ap40_gauss_kernel_1d(1.5);
    let k35 = ap40_gauss_kernel_1d(3.5);
    let k40 = ap40_gauss_kernel_1d(4.0);
    let k50 = ap40_gauss_kernel_1d(5.0);

    let q_w = (tw / 4).max(8);
    let q_h = (th / 4).max(8);
    let h_w = (tw / 2).max(8);
    let h_h = (th / 2).max(8);

    let ((g15, g35, g8), ((med_h, bg20), med_rgb_ch)) = rayon::join(
        || {
            let (g15, (g35, g8)) = rayon::join(
                || ap40_gauss_sep_2d(&lum_flat, th, tw, &k15),
                || {
                    rayon::join(
                        || ap40_gauss_sep_2d(&lum_flat, th, tw, &k35),
                        || {
                            let half_lum = ap40_box_area_2d(&lum_flat, th, tw, h_h, h_w);
                            let half_blur = ap40_gauss_sep_2d(&half_lum, h_h, h_w, &k40);
                            ap40_bilinear_2d(&half_blur, h_h, h_w, th, tw)
                        },
                    )
                },
            );
            (g15, g35, g8)
        },
        || {
            rayon::join(
                || {
                    let med_h = ap40_median5x5_2d(&lum_flat, th, tw);
                    let med_q = ap40_box_area_2d(&med_h, th, tw, q_h, q_w);
                    let med_q_blur = ap40_gauss_sep_2d(&med_q, q_h, q_w, &k50);
                    let bg20 = ap40_bilinear_2d(&med_q_blur, q_h, q_w, th, tw);
                    (med_h, bg20)
                },
                || {
                    (0..3)
                        .into_par_iter()
                        .map(|c| {
                            let ch_plane: Vec<f32> = (0..n_px).map(|i| thumb[i * 3 + c]).collect();
                            let c_sm = ap40_box_area_2d(&ch_plane, th, tw, h_h, h_w);
                            ap40_median5x5_2d(&c_sm, h_h, h_w)
                        })
                        .collect::<Vec<Vec<f32>>>()
                },
            )
        },
    );
    let hp: Vec<f32> = lum_flat.iter().zip(g15.iter()).map(|(&a, &b)| a - b).collect();
    let mut hp_sub: Vec<f32> = hp.iter().step_by(4).copied().collect();
    let hp_k = hp_sub.len() / 2;
    let hp_m = kth_f32_inplace(&mut hp_sub, hp_k);
    let mut hp_dev: Vec<f32> = hp_sub.iter().map(|&v| (v - hp_m).abs()).collect();
    let hp_dev_k = hp_dev.len() / 2;
    let hp_mad = kth_f32_inplace(&mut hp_dev, hp_dev_k) as f64;
    let sig_hp = (1.4826 * hp_mad).max(1e-9);

    let hp_star: Vec<f32> = lum_flat.iter().zip(med_h.iter()).map(|(&a, &b)| a - b).collect();
    let diff_bgsub: Vec<f32> = med_h.iter().zip(bg20.iter()).map(|(&a, &b)| a - b).collect();

    let mut dh_sub: Vec<f32> = med_h.iter().step_by(4).copied().collect();
    let (dh_m0, d_poly95, _, _) = ap40_part_qs(&mut dh_sub);
    let half_dh = (dh_sub.len() / 2).max(1);
    let dh_low = &dh_sub[..half_dh];
    let sig_df = if dh_low.len() >= 16 {
        let mean_low: f64 = dh_low.iter().map(|&v| v as f64).sum::<f64>() / (dh_low.len() as f64);
        let mut dev_low: Vec<f32> = dh_low.iter().map(|&v| ((v as f64) - mean_low).abs() as f32).collect();
        let dev_low_k = dev_low.len() / 2;
        let m_low = kth_f32_inplace(&mut dev_low, dev_low_k) as f64;
        (1.4826 * m_low).max(sig_hp * 0.25).max(1e-9)
    } else {
        (sig_hp * 0.35).max(sig_hp * 0.25).max(1e-9)
    };

    let mut lum_sub: Vec<f32> = lum_flat.iter().step_by(2).copied().collect();
    let (b0_f, q95, q999, q9999) = ap40_part_qs(&mut lum_sub);
    let snr_9999 = ((q9999 - b0_f) / sig_hp).max(0.0);
    let snr_999 = ((q999 - b0_f) / sig_hp).max(0.0);
    let tail_conc = (q999 - q95).max(0.0) / (q999 - b0_f).max(sig_hp);

    let thr_6sig = (6.0 * sig_hp) as f32;
    let n_star6 = hp_star.iter().filter(|&&v| v > thr_6sig).count();
    let star_pk = (n_star6 as f64) / (n_px as f64);
    let mut is_valid = (ch_diff > 1e-5) && (snr_9999 >= 30.0) && (star_pk >= 0.0006);
    if (ch_diff > 1e-5) && !is_valid && ch.min(cw) >= 128 {
        let mut g2_sample = Vec::new();
        let mut g2max = f32::NEG_INFINITY;
        for gy in (0..ch).step_by(2) {
            let sy = y0 + gy;
            let take_med_row = (gy / 2) % 4 == 0;
            for gx in (0..cw).step_by(2) {
                let g = pixel_at(sy, x0 + gx)[1];
                if g.is_finite() {
                    if g > g2max {
                        g2max = g;
                    }
                    if take_med_row && ((gx / 2) % 4 == 0) {
                        g2_sample.push(g);
                    }
                }
            }
        }
        if !g2_sample.is_empty() && g2max.is_finite() {
            let g2m = fast_median_f32_inplace(&mut g2_sample);
            let gm = g2max as f64;
            is_valid = (gm / g2m.abs().max(1e-6)) >= 2.2
                || ((g2m.abs() < 50.0) && ((gm - g2m) / sig_hp) >= 35.0);
        }
    }

    let mut d_sub: Vec<f32> = diff_bgsub.iter().step_by(2).copied().collect();
    let (d0, dq95, dq999, dq9999) = ap40_part_qs(&mut d_sub);
    let diff_9999 = ((dq9999 - d0) / sig_df).max(0.0);
    let diff_999 = ((dq999 - d0) / sig_df).max(0.0);
    let poly_d95 = (d_poly95 - dh_m0).max(0.0) / sig_df;
    let diff_95 = (((dq95 - d0) / sig_df).max(0.0)).max(poly_d95);

    let tot_pos = lum_flat.iter().map(|&v| v.max(0.0) as f64).sum::<f64>().max(1e-6);
    let hp_pos = hp_star.iter().map(|&v| v.max(0.0) as f64).sum::<f64>();
    let hp_flux_frac = (hp_pos / tot_pos).clamp(0.0, 1.0);

    let d0_f32 = d0 as f32;
    let sig_df_f32 = sig_df as f32;
    let d_snr_map: Vec<f32> = diff_bgsub
        .iter()
        .map(|&v| (v - d0_f32).max(0.0) / sig_df_f32)
        .collect();
    let core_diff_20sig = (d_snr_map.iter().filter(|&&v| v >= 20.0).count() as f64) / (n_px as f64);
    let cc_mask: Vec<u8> = d_snr_map.iter().map(|&v| u8::from(v >= 15.0)).collect();
    let (max_area, bw_c, bh_c) = ap40_cc8_largest_stats(&cc_mask, th, tw);
    let (largest_cc_frac, compactness) = if max_area > 0 {
        (
            (max_area as f64) / (n_px as f64),
            (max_area as f64) / ((bw_c.max(1) * bh_c.max(1)) as f64),
        )
    } else {
        (0.0, 0.0)
    };
    let thr_8sig = (8.0 * sig_hp) as f32;
    let n_star_peaks_pct =
        ((hp_star.iter().filter(|&&v| v > thr_8sig).count() as f64) / (n_px as f64)) * 100.0;

    let mut argmax_idx = 0usize;
    let mut argmax_val = med_h[0];
    for (idx, &v) in med_h.iter().enumerate() {
        if v > argmax_val {
            argmax_val = v;
            argmax_idx = idx;
        }
    }
    let py = argmax_idx / tw;
    let px = argmax_idx % tw;
    let rmax = ((0.40 * (th.min(tw) as f64)) as usize).max(4);
    let mut rad_hist = vec![0.0_f64; rmax + 1];
    let ry_lo = py.saturating_sub(rmax);
    let ry_hi = (py + rmax + 1).min(th);
    let rx_lo = px.saturating_sub(rmax);
    let rx_hi = (px + rmax + 1).min(tw);
    for ry in ry_lo..ry_hi {
        let dy = (ry as f64) - (py as f64);
        let dy2 = dy * dy;
        let row = &diff_bgsub[ry * tw..(ry + 1) * tw];
        for (rx, &val) in row.iter().enumerate().take(rx_hi).skip(rx_lo) {
            let dx = (rx as f64) - (px as f64);
            let rr = (dy2 + dx * dx).sqrt() as usize;
            if rr <= rmax {
                rad_hist[rr] += val.max(0.0) as f64;
            }
        }
    }
    let tot_r: f64 = rad_hist.iter().sum();
    let radial_r20_r80 = if tot_r > 1e-9 {
        let mut cs = 0.0_f64;
        let t20 = 0.20 * tot_r;
        let t80 = 0.80 * tot_r;
        let mut r20 = rad_hist.len();
        let mut r80 = rad_hist.len();
        for (idx, &v) in rad_hist.iter().enumerate() {
            cs += v;
            if r20 == rad_hist.len() && cs >= t20 {
                r20 = idx;
            }
            if r80 == rad_hist.len() && cs >= t80 {
                r80 = idx;
                break;
            }
        }
        (r20 as f64) / (r80 as f64).max(1.0)
    } else {
        0.25
    };

    let g15_g35: Vec<f32> = g15.iter().zip(g35.iter()).map(|(&a, &b)| a - b).collect();
    let g35_g8: Vec<f32> = g35.iter().zip(g8.iter()).map(|(&a, &b)| a - b).collect();
    let g8_bg20: Vec<f32> = g8.iter().zip(bg20.iter()).map(|(&a, &b)| a - b).collect();
    let dog_fine = ap40_std_stride4(&hp) / sig_hp;
    let dog_mid = ap40_std_stride4(&g15_g35) / sig_hp;
    let dog_broad = ap40_std_stride4(&g35_g8) / sig_hp;
    let dog_mottle = ap40_std_stride4(&g8_bg20) / sig_hp;
    let mid_to_broad = dog_mid / (dog_broad + dog_mottle).max(1e-6);

    let active_diff_4 = (d_snr_map.iter().filter(|&&v| v >= 4.0).count() as f64) / (n_px as f64);
    let thr_20sig = (20.0 * sig_hp) as f32;
    let b0_f32 = b0_f as f32;
    let active_star_20 =
        (lum_flat.iter().filter(|&&v| (v - b0_f32) > thr_20sig).count() as f64) / (n_px as f64);
    let nc = h_h * h_w;
    let mut sky_rgb = [0.0_f32; 3];
    for c in 0..3 {
        let mut flat_c: Vec<f32> = med_rgb_ch[c].iter().step_by(2).copied().collect();
        let qk = flat_c.len() / 4;
        sky_rgb[c] = kth_f32_inplace(&mut flat_c, qk);
    }

    let mut pts_r3 = Vec::new();
    let mut pts_g3 = Vec::new();
    let mut pts_b3 = Vec::new();
    let mut pts_r15 = Vec::new();
    let mut pts_g15 = Vec::new();
    let mut pts_b15 = Vec::new();
    for ry in 0..h_h {
        let sy = ry * 2;
        if sy >= th {
            break;
        }
        for rx in 0..h_w {
            let sx = rx * 2;
            if sx >= tw {
                break;
            }
            let snr_c = d_snr_map[sy * tw + sx];
            let idx_c = ry * h_w + rx;
            if snr_c >= 1.5 {
                let rr = med_rgb_ch[0][idx_c] - sky_rgb[0];
                let gg = med_rgb_ch[1][idx_c] - sky_rgb[1];
                let bb = med_rgb_ch[2][idx_c] - sky_rgb[2];
                pts_r15.push(rr);
                pts_g15.push(gg);
                pts_b15.push(bb);
                if snr_c >= 3.0 {
                    pts_r3.push(rr);
                    pts_g3.push(gg);
                    pts_b3.push(bb);
                }
            }
        }
    }
    let (rg_diff, bg_diff, rb_halo) = if pts_r3.len() >= 4 {
        let r_m = fast_median_f32_inplace(&mut pts_r3);
        let g_m = fast_median_f32_inplace(&mut pts_g3);
        let b_m = fast_median_f32_inplace(&mut pts_b3);
        (
            (r_m / g_m.abs().max(sig_df)).clamp(-2.0, 6.0),
            (b_m / g_m.abs().max(sig_df)).clamp(-2.0, 6.0),
            (b_m - r_m) / (r_m.abs() + b_m.abs() + g_m.abs()).max(sig_df),
        )
    } else {
        (1.0, 1.0, 0.0)
    };
    let rb_contrast = if pts_r15.len() >= 8 && pts_r3.len() >= 4 {
        let r_a = fast_median_f32_inplace(&mut pts_r15);
        let g_a = fast_median_f32_inplace(&mut pts_g15);
        let b_a = fast_median_f32_inplace(&mut pts_b15);
        let rb_base = (b_a - r_a) / (r_a.abs() + b_a.abs() + g_a.abs()).max(sig_df);
        (rb_halo - rb_base).clamp(-2.0, 2.0)
    } else {
        rb_halo.clamp(-2.0, 2.0)
    };

    let sd_val = star_density.unwrap_or_else(|| {
        let area_mpx = (((h * w) as f64) / 1.0e6).max(0.1);
        (n_star6 as f64) / area_mpx
    });

    let raw_vec = [
        snr_9999.ln_1p(),
        snr_999.ln_1p(),
        diff_9999.ln_1p(),
        diff_999.ln_1p(),
        diff_95.ln_1p(),
        tail_conc,
        hp_flux_frac,
        core_diff_20sig,
        largest_cc_frac,
        n_star_peaks_pct,
        compactness,
        radial_r20_r80,
        dog_fine.max(0.0).ln_1p(),
        dog_mid.max(0.0).ln_1p(),
        dog_broad.max(0.0).ln_1p(),
        dog_mottle.max(0.0).ln_1p(),
        mid_to_broad.clamp(0.0, 10.0),
        active_diff_4,
        active_star_20,
        rg_diff,
        bg_diff,
        rb_contrast,
        is_lp,
        is_bb,
        sd_val.max(0.0).ln_1p(),
        median_fwhm.max(0.0).ln_1p(),
    ];
    let mut features = [0.0_f32; 26];
    for i in 0..26 {
        let v = raw_vec[i];
        features[i] = if v.is_nan() {
            0.0
        } else if v.is_infinite() {
            if v.is_sign_positive() { 10.0 } else { -10.0 }
        } else {
            v as f32
        };
    }

    let (probs, d_ood) = ap40_infer_mlp16(
        &features, scaler_med, scaler_scale, ws, bs, w1, b1, w2, b2, temperature,
    );
    let _ = nc;
    Ap40Output {
        features,
        probs,
        d_ood,
        is_valid,
        snr_9999: snr_9999 as f32,
        star_pk: star_pk as f32,
        ch_diff: ch_diff as f32,
        nan_frac: nan_frac as f32,
    }
}

pub fn ap40_infer_mlp16(
    features: &[f32; 26],
    scaler_med: &[f32; 26],
    scaler_scale: &[f32; 26],
    ws: &[f32; 4 * 26],
    bs: &[f32; 4],
    w1: &[f32; 16 * 26],
    b1: &[f32; 16],
    w2: &[f32; 4 * 16],
    b2: &[f32; 4],
    temperature: f64,
) -> ([f32; 4], f64) {
    let mut x = [0.0_f64; 26];
    let mut d_sum = 0.0_f64;
    for i in 0..26 {
        let s = if scaler_scale[i].abs() > 1e-12 {
            scaler_scale[i] as f64
        } else {
            1e-12
        };
        let xi = (((features[i] as f64) - (scaler_med[i] as f64)) / s).clamp(-8.0, 8.0);
        x[i] = xi;
        d_sum += xi * xi;
    }
    let d_ood = (d_sum / 26.0).sqrt();

    let mut hidden = [0.0_f64; 16];
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    for j in 0..16 {
        let mut h = b1[j] as f64;
        let row = &w1[j * 26..(j + 1) * 26];
        for i in 0..26 {
            h += (row[i] as f64) * x[i];
        }
        hidden[j] = 0.5 * h * (1.0 + erf_f64(h * inv_sqrt2));
    }

    let mut logits = [0.0_f64; 4];
    for c in 0..4 {
        let mut s_val = bs[c] as f64;
        let s_row = &ws[c * 26..(c + 1) * 26];
        for i in 0..26 {
            s_val += (s_row[i] as f64) * x[i];
        }
        let mut d_val = b2[c] as f64;
        let d_row = &w2[c * 16..(c + 1) * 16];
        for j in 0..16 {
            d_val += (d_row[j] as f64) * hidden[j];
        }
        logits[c] = (s_val + 0.5 * d_val) / temperature.max(1e-6);
    }

    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps = [0.0_f64; 4];
    let mut sum_e = 0.0_f64;
    for c in 0..4 {
        let e = (logits[c] - max_l).exp();
        exps[c] = e;
        sum_e += e;
    }
    let mut probs = [0.0_f32; 4];
    for c in 0..4 {
        probs[c] = (exps[c] / sum_e) as f32;
    }
    (probs, d_ood)
}

#[cfg(feature = "python-module")]
type Ap40InferPyResult = (Vec<f32>, Vec<f32>, f64, bool, f32, f32, f32, f32);

#[cfg(feature = "python-module")]
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn ap40_extract_and_infer_rs<'py>(
    py: Python<'py>,
    hwc: PyReadonlyArray3<'py, f32>,
    is_lp: f64,
    is_bb: f64,
    star_density: f64,
    median_fwhm: f64,
    scaler_med: PyReadonlyArray1<'py, f32>,
    scaler_scale: PyReadonlyArray1<'py, f32>,
    ws_flat: PyReadonlyArray1<'py, f32>,
    bs4: PyReadonlyArray1<'py, f32>,
    w1_flat: PyReadonlyArray1<'py, f32>,
    b1_16: PyReadonlyArray1<'py, f32>,
    w2_flat: PyReadonlyArray1<'py, f32>,
    b2_4: PyReadonlyArray1<'py, f32>,
    temperature: f64,
) -> PyResult<Ap40InferPyResult> {
    let arr = hwc.as_array();
    let (d0, d1, d2) = arr.dim();
    let is_chw_layout = d0 == 3 && d2 != 3;
    let (h_img, w_img) = if is_chw_layout { (d1, d2) } else { (d0, d1) };
    if !(d2 == 3 || is_chw_layout) || h_img == 0 || w_img == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "ap40_extract_and_infer_rs expects (H, W, 3) or (3, H, W) non-empty array, got ({d0}, {d1}, {d2})"
        )));
    }
    fn to_fixed<const N: usize>(a: PyReadonlyArray1<'_, f32>, name: &str) -> PyResult<[f32; N]> {
        let v = a.as_array();
        if v.len() != N {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name} expected length {N}, got {}",
                v.len()
            )));
        }
        let mut out = [0.0_f32; N];
        for (dst, &src) in out.iter_mut().zip(v.iter()) {
            *dst = src;
        }
        Ok(out)
    }
    let s_med = to_fixed::<26>(scaler_med, "scaler_med")?;
    let s_scale = to_fixed::<26>(scaler_scale, "scaler_scale")?;
    let ws = to_fixed::<{ 4 * 26 }>(ws_flat, "ws_flat")?;
    let bs = to_fixed::<4>(bs4, "bs4")?;
    let w1 = to_fixed::<{ 16 * 26 }>(w1_flat, "w1_flat")?;
    let b1 = to_fixed::<16>(b1_16, "b1_16")?;
    let w2 = to_fixed::<{ 4 * 16 }>(w2_flat, "w2_flat")?;
    let b2 = to_fixed::<4>(b2_4, "b2_4")?;
    let sd_opt = if star_density.is_finite() && star_density >= 0.0 {
        Some(star_density)
    } else {
        None
    };

    let res = py.detach(|| {
        if let Some(slice) = arr.as_slice() {
            if is_chw_layout {
                let plane = h_img * w_img;
                ap40_extract_and_infer_core(
                    h_img,
                    w_img,
                    |y, x| {
                        let off = y * w_img + x;
                        [slice[off], slice[plane + off], slice[2 * plane + off]]
                    },
                    is_lp,
                    is_bb,
                    sd_opt,
                    median_fwhm,
                    &s_med,
                    &s_scale,
                    &ws,
                    &bs,
                    &w1,
                    &b1,
                    &w2,
                    &b2,
                    temperature,
                )
            } else {
                ap40_extract_and_infer_core(
                    h_img,
                    w_img,
                    |y, x| {
                        let idx = (y * w_img + x) * 3;
                        [slice[idx], slice[idx + 1], slice[idx + 2]]
                    },
                    is_lp,
                    is_bb,
                    sd_opt,
                    median_fwhm,
                    &s_med,
                    &s_scale,
                    &ws,
                    &bs,
                    &w1,
                    &b1,
                    &w2,
                    &b2,
                    temperature,
                )
            }
        } else if is_chw_layout {
            ap40_extract_and_infer_core(
                h_img,
                w_img,
                |y, x| [arr[[0, y, x]], arr[[1, y, x]], arr[[2, y, x]]],
                is_lp,
                is_bb,
                sd_opt,
                median_fwhm,
                &s_med,
                &s_scale,
                &ws,
                &bs,
                &w1,
                &b1,
                &w2,
                &b2,
                temperature,
            )
        } else {
            ap40_extract_and_infer_core(
                h_img,
                w_img,
                |y, x| [arr[[y, x, 0]], arr[[y, x, 1]], arr[[y, x, 2]]],
                is_lp,
                is_bb,
                sd_opt,
                median_fwhm,
                &s_med,
                &s_scale,
                &ws,
                &bs,
                &w1,
                &b1,
                &w2,
                &b2,
                temperature,
            )
        }
    });
    Ok((
        res.features.to_vec(),
        res.probs.to_vec(),
        res.d_ood,
        res.is_valid,
        res.snr_9999,
        res.star_pk,
        res.ch_diff,
        res.nan_frac,
    ))
}

#[cfg(feature = "python-module")]
pub fn register_finish_submodule(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "finish")?;
    sub.add_function(wrap_pyfunction!(median_mad_f32_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(percentile_f32_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(despike_isolated_impulses_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tiled_bg_medians_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(measure_rgb_centroid_offsets_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(apply_fringe_clamp_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rgb_to_ycbcr_bt601_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ycbcr_blend_to_rgb_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(auto_ghs_apply_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_6ch_dual_range_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(exact_unscreen_recompose_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(masked_lerp_01_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ap40_extract_and_infer_rs, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_despike_repairs_1px_spike_preserves_star_and_nan() {
        let h = 48usize;
        let w = 48usize;
        let mut rgb = vec![0.0_f32; h * w * 3];
        let mut st: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..(h * w) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (((st >> 32) as f32) / (u32::MAX as f32)) - 0.5;
            let n = u * 8.0;
            rgb[i * 3] = 10.0 + n;
            rgb[i * 3 + 1] = 10.0 + n;
            rgb[i * 3 + 2] = 10.0 + n;
        }
        // Plant 1-px spike at (8, 8) on R
        rgb[(8 * w + 8) * 3] = 5000.0;
        // Plant real smooth Gaussian star (sigma=2.5) centered at (24, 24)
        for y in 0_usize..h {
            for x in 0_usize..w {
                let r2 = ((y as f32 - 24.0).powi(2) + (x as f32 - 24.0).powi(2)) / (2.0 * 2.5_f32.powi(2));
                rgb[(y * w + x) * 3] += 250.0 * (-r2).exp();
            }
        }
        // NaN pixel stays NaN
        rgb[0] = f32::NAN;
        let (out, n) = despike_isolated_impulses_core(&rgb, h, w, 12.0);
        assert_eq!(n, 1);
        assert!(out[0].is_nan());
        assert!((out[(8 * w + 8) * 3] - 10.0).abs() < 3.0);
        assert!(out[(24 * w + 24) * 3] > 250.0);
    }

    #[test]
    fn test_tiled_bg_medians_and_percentile_exactness() {
        let mut vals = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0];
        assert!((fast_median_f32_inplace(&mut vals) - 3.0).abs() < 1e-6);
        assert!((percentile_f32_core(&[10.0, 20.0, 30.0, 40.0, 50.0], 25.0) - 20.0).abs() < 1e-6);
        let img = vec![100.0_f64; 80 * 80];
        let (grid, valid, nty, ntx) = tiled_bg_medians_core(&img, None, 80, 80, 32, 3.0);
        assert_eq!((nty, ntx), (3, 3));
        assert!(valid.iter().all(|&v| v));
        assert!(grid.iter().all(|&g| (g - 100.0).abs() < 1e-9));
    }

    #[test]
    fn test_dual_range_and_exact_unscreen_recompose_core() {
        let lin = vec![100.0_f32, 200.0, 40000.0, f32::NAN, 100.0, 100.0];
        let out6 = build_6ch_dual_range_core(&lin, 1, 2, [90.0, 90.0, 90.0], 1000.0, 250.0, 24.0, 0.010, 0.0);
        assert_eq!(out6.len(), 12);
        assert!(out6[1].is_nan());
        assert!(out6[7].is_nan());
        assert!(out6[4] > out6[0]); // vg > vr
        assert!(out6[10] > 0.90);   // hdr channel strong at 40000

        let orig = vec![0.8_f32, 0.6, 0.4, 0.2, 0.2, 0.2];
        let anc = vec![0.4_f32, 0.3, 0.2, 0.2, 0.2, 0.2];
        let deep = vec![0.5_f32, 0.4, 0.3, f32::NAN, 0.2, 0.2];
        let rec = exact_unscreen_recompose_core(&orig, &anc, &deep, 0.05);
        assert_eq!(rec.len(), 6);
        // t_star[0] = (0.8 - 0.4) / 0.6 = 0.6667 -> 1 - 0.5 * 0.3333 = 0.8333
        assert!((rec[0] - (1.0 - 0.5 * (1.0 - (0.8 - 0.4) / 0.6))).abs() < 1e-5);
        assert!(rec[3].is_nan());

        let base = vec![0.2_f32, 0.4, 0.6, f32::NAN, 0.2, 0.2];
        let alt = vec![0.8_f32, 0.8, 0.8, 0.5, 0.5, 0.5];
        let mask = vec![0.25_f32, 0.5];
        let blended = masked_lerp_01_core(&base, &alt, &mask, 1, 2);
        assert!((blended[0] - 0.35).abs() < 1e-6);
        assert!((blended[1] - 0.50).abs() < 1e-6);
        assert!(blended[3].is_nan());
    }

    #[test]
    fn test_ap40_extract_and_infer_erf_and_ood_core() {
        assert!((erf_f64(0.0)).abs() < 1e-12);
        assert!((erf_f64(1.0) - 0.8427007929497149).abs() < 1e-10);
        assert!((erf_f64(-4.0) + 0.9999999845827421).abs() < 1e-10);

        let h = 128usize;
        let w = 160usize;
        let med = [0.0_f32; 26];
        let scale = [1.0_f32; 26];
        let ws = [0.0_f32; 4 * 26];
        let bs = [0.0_f32; 4];
        let w1 = [0.0_f32; 16 * 26];
        let b1 = [0.0_f32; 16];
        let w2 = [0.0_f32; 4 * 16];
        let b2 = [0.0_f32; 4];

        // Mono flat image must fail integrity OOD check
        let mono_out = ap40_extract_and_infer_core(
            h, w, |_, _| [100.0, 100.0, 100.0], 0.0, 1.0, None, 3.5,
            &med, &scale, &ws, &bs, &w1, &b1, &w2, &b2, 2.7,
        );
        assert!(!mono_out.is_valid);
        for p in mono_out.probs {
            assert!((p - 0.25).abs() < 1e-5);
        }
        // Verify fast_median_25 matches kth_f32_inplace(12) bit-for-bit on pseudo-random 25-element slice
        let mut a = [0.0_f32; 25];
        let mut s = 1234567_u64;
        for v in &mut a {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((s >> 32) as f32) * 1e-5;
        }
        let mut b = a;
        let m_net = fast_median_25(&mut a);
        let m_kth = kth_f32_inplace(&mut b, 12);
        assert_eq!(m_net.to_bits(), m_kth.to_bits());
    }
}
