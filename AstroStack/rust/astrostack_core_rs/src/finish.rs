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
}
