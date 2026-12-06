//! AP-41: Fast CPU Spatially-Varying PSF Field Estimation (`3x3 Poly2+Ridge`)
//! and Overlap-Add (OLA) Target-PSF Wavelet-RL Deconvolution (`rayon`, `rustfft`).
//!
//! Preserves `#![deny(unsafe_code)]`, bit-exact NaN masking, and `<= 1e-4` parity
//! with `astrostack.ai.spatial_deconv` Python/NumPy fallbacks.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use num_complex::Complex;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

#[cfg(feature = "python-module")]
use numpy::ndarray::Array3;
#[cfg(feature = "python-module")]
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn};
#[cfg(feature = "python-module")]
use pyo3::prelude::*;
#[cfg(feature = "python-module")]
use pyo3::types::{PyDict, PyList};

use crate::star_detect::{detect_and_refine_stars_core, percentile_linear_f64};

// ── Spatial Image Filtering Helpers ──────────────────────────────────────────

fn gaussian_kernel_1d(ksize: usize, sigma: f64) -> Vec<f32> {
    let k = ksize | 1;
    let half = (k / 2) as f64;
    let s = if sigma > 0.0 {
        sigma
    } else {
        0.3 * ((k as f64 - 1.0) * 0.5 - 1.0) + 0.8
    };
    let inv2s2 = 1.0 / (2.0 * s * s);
    let mut ker = Vec::with_capacity(k);
    let mut sum = 0.0_f64;
    for i in 0..k {
        let x = i as f64 - half;
        let v = (-x * x * inv2s2).exp();
        ker.push(v);
        sum += v;
    }
    let inv = 1.0 / sum.max(1e-12);
    ker.into_iter().map(|v| (v * inv) as f32).collect()
}

pub fn gaussian_blur_2d_rep(src: &[f32], h: usize, w: usize, ksize: usize, sigma: f64) -> Vec<f32> {
    if h == 0 || w == 0 || ksize <= 1 {
        return src.to_vec();
    }
    let ker = gaussian_kernel_1d(ksize, sigma);
    let r_u = ker.len() / 2;
    let r = r_u as isize;
    let wm1 = (w - 1) as isize;
    let hm1 = (h - 1) as isize;

    let mut tmp = vec![0.0_f32; h * w];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * w..(y + 1) * w];
        if w > 2 * r_u {
            let inner_w = w - 2 * r_u;
            for (x, dst) in out_row.iter_mut().enumerate().take(r_u) {
                let xi = x as isize;
                let mut acc = 0.0_f32;
                for (ki, &kv) in ker.iter().enumerate() {
                    let sx = (xi + ki as isize - r).clamp(0, wm1) as usize;
                    acc += kv * in_row[sx];
                }
                *dst = acc;
            }
            let out_inner = &mut out_row[r_u..w - r_u];
            out_inner.fill(0.0);
            for (ki, &kv) in ker.iter().enumerate() {
                let s0 = ki;
                for (dst, &sv) in out_inner.iter_mut().zip(&in_row[s0..s0 + inner_w]) {
                    *dst += kv * sv;
                }
            }
            for (x, dst) in out_row.iter_mut().enumerate().skip(w - r_u) {
                let xi = x as isize;
                let mut acc = 0.0_f32;
                for (ki, &kv) in ker.iter().enumerate() {
                    let sx = (xi + ki as isize - r).clamp(0, wm1) as usize;
                    acc += kv * in_row[sx];
                }
                *dst = acc;
            }
        } else {
            for (x, dst) in out_row.iter_mut().enumerate() {
                let xi = x as isize;
                let mut acc = 0.0_f32;
                for (ki, &kv) in ker.iter().enumerate() {
                    let sx = (xi + ki as isize - r).clamp(0, wm1) as usize;
                    acc += kv * in_row[sx];
                }
                *dst = acc;
            }
        }
    });

    let mut out = vec![0.0_f32; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let yi = y as isize;
        out_row.fill(0.0);
        for (ki, &kv) in ker.iter().enumerate() {
            let sy = (yi + ki as isize - r).clamp(0, hm1) as usize;
            let srow = &tmp[sy * w..(sy + 1) * w];
            for (dst, &sv) in out_row.iter_mut().zip(srow.iter()) {
                *dst += kv * sv;
            }
        }
    });
    out
}

fn ellipse_offsets(ksize: usize) -> Vec<(isize, isize)> {
    let k = (ksize | 1).max(1);
    let r = (k / 2) as isize;
    let rx = (r as f64).max(0.5);
    let inv_r2 = 1.0 / (rx * rx);
    let mut offs = Vec::with_capacity(k * k);
    for dy in -r..=r {
        for dx in -r..=r {
            if ((dx * dx + dy * dy) as f64) * inv_r2 <= 1.0 + 1e-6 {
                offs.push((dy, dx));
            }
        }
    }
    offs
}

pub fn dilate_ellipse_2d(src: &[f32], h: usize, w: usize, ksize: usize) -> Vec<f32> {
    if h == 0 || w == 0 || ksize <= 1 {
        return src.to_vec();
    }
    let k = (ksize | 1).max(1);
    let r_u = k / 2;
    let r_i = r_u as isize;
    let offs = ellipse_offsets(k);
    let hm1 = (h - 1) as isize;
    let wm1 = (w - 1) as isize;
    let mut out = vec![0.0_f32; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let yi = y as isize;
        let y_interior = y >= r_u && y + r_u < h;
        if y_interior && w > 2 * r_u {
            let inner_w = w - 2 * r_u;
            for (x, dst) in out_row.iter_mut().enumerate().take(r_u) {
                let xi = x as isize;
                let mut mx = f32::NEG_INFINITY;
                for &(dy, dx) in &offs {
                    let sy = (yi + dy) as usize;
                    let sx = (xi + dx).clamp(0, wm1) as usize;
                    mx = mx.max(src[sy * w + sx]);
                }
                *dst = mx;
            }
            let out_inner = &mut out_row[r_u..w - r_u];
            out_inner.fill(f32::NEG_INFINITY);
            for &(dy, dx) in &offs {
                let sy = (yi + dy) as usize;
                let sx0 = (r_i + dx) as usize;
                let srow = &src[sy * w + sx0..sy * w + sx0 + inner_w];
                for (d, &s) in out_inner.iter_mut().zip(srow.iter()) {
                    if s > *d {
                        *d = s;
                    }
                }
            }
            for (x, dst) in out_row.iter_mut().enumerate().skip(w - r_u) {
                let xi = x as isize;
                let mut mx = f32::NEG_INFINITY;
                for &(dy, dx) in &offs {
                    let sy = (yi + dy) as usize;
                    let sx = (xi + dx).clamp(0, wm1) as usize;
                    mx = mx.max(src[sy * w + sx]);
                }
                *dst = mx;
            }
        } else {
            for (x, dst) in out_row.iter_mut().enumerate() {
                let xi = x as isize;
                let mut mx = f32::NEG_INFINITY;
                for &(dy, dx) in &offs {
                    let sy = (yi + dy).clamp(0, hm1) as usize;
                    let sx = (xi + dx).clamp(0, wm1) as usize;
                    mx = mx.max(src[sy * w + sx]);
                }
                *dst = mx;
            }
        }
    });
    out
}

fn dilate_box_bool_2d(src: &[bool], h: usize, w: usize, radius: isize) -> Vec<bool> {
    if h == 0 || w == 0 || radius <= 0 {
        return src.to_vec();
    }
    let hm1 = (h - 1) as isize;
    let wm1 = (w - 1) as isize;
    let mut tmp = vec![false; h * w];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let srow = &src[y * w..(y + 1) * w];
        for (x, dst) in out_row.iter_mut().enumerate() {
            let xi = x as isize;
            let mut any = false;
            for dx in -radius..=radius {
                if srow[(xi + dx).clamp(0, wm1) as usize] {
                    any = true;
                    break;
                }
            }
            *dst = any;
        }
    });
    let mut out = vec![false; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let yi = y as isize;
        for (x, dst) in out_row.iter_mut().enumerate() {
            let mut any = false;
            for dy in -radius..=radius {
                if tmp[(yi + dy).clamp(0, hm1) as usize * w + x] {
                    any = true;
                    break;
                }
            }
            *dst = any;
        }
    });
    out
}

#[inline]
fn cv2_cubic_weights(t: f64) -> [f64; 4] {
    // OpenCV INTER_CUBIC parameter a = -0.75
    const A: f64 = -0.75;
    let w0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let w2 = ((A + 2.0) * (1.0 - t) - (A + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

fn bicubic_resize_rep(src: &[f32], sh: usize, sw: usize, dh: usize, dw: usize) -> Vec<f32> {
    if sh == 0 || sw == 0 || dh == 0 || dw == 0 {
        return vec![0.0_f32; dh * dw];
    }
    let shm1 = (sh - 1) as isize;
    let swm1 = (sw - 1) as isize;

    let mut x_idx = Vec::with_capacity(dw);
    let mut x_wts = Vec::with_capacity(dw);
    let scale_x = sw as f64 / dw as f64;
    for dx in 0..dw {
        let sx = (dx as f64 + 0.5) * scale_x - 0.5;
        let fx = sx.floor();
        let ix = fx as isize;
        x_idx.push([
            (ix - 1).clamp(0, swm1) as usize,
            ix.clamp(0, swm1) as usize,
            (ix + 1).clamp(0, swm1) as usize,
            (ix + 2).clamp(0, swm1) as usize,
        ]);
        x_wts.push(cv2_cubic_weights(sx - fx));
    }

    let scale_y = sh as f64 / dh as f64;
    let mut out = vec![0.0_f32; dh * dw];
    out.par_chunks_mut(dw).enumerate().for_each(|(dy, out_row)| {
        let sy = (dy as f64 + 0.5) * scale_y - 0.5;
        let fy = sy.floor();
        let iy = fy as isize;
        let y_id = [
            (iy - 1).clamp(0, shm1) as usize,
            iy.clamp(0, shm1) as usize,
            (iy + 1).clamp(0, shm1) as usize,
            (iy + 2).clamp(0, shm1) as usize,
        ];
        let y_wt = cv2_cubic_weights(sy - fy);

        for dx in 0..dw {
            let xi = x_idx[dx];
            let xw = x_wts[dx];
            let mut acc = 0.0_f64;
            for (ry, &wy) in y_id.iter().zip(y_wt.iter()) {
                let row = &src[ry * sw..(ry + 1) * sw];
                let hval = row[xi[0]] as f64 * xw[0]
                    + row[xi[1]] as f64 * xw[1]
                    + row[xi[2]] as f64 * xw[2]
                    + row[xi[3]] as f64 * xw[3];
                acc += wy * hval;
            }
            out_row[dx] = acc as f32;
        }
    });
    out
}

/// Smooth 2D sky pedestal `(H, W, 3)` interleaved + robust per-channel noise `[f32; 3]`.
pub fn estimate_sky_and_noise_core(hwc: &[f32], fin: &[bool], h: usize, w: usize) -> (Vec<f32>, [f32; 3]) {
    let any_fin = fin.iter().any(|&b| b);
    let mut g_med = [0.0_f32; 3];
    if any_fin {
        for ch in 0..3 {
            let mut vals = Vec::with_capacity((h / 4 + 1) * (w / 4 + 1));
            for y in (0..h).step_by(4) {
                for x in (0..w).step_by(4) {
                    let v = hwc[(y * w + x) * 3 + ch];
                    if v.is_finite() {
                        vals.push(v as f64);
                    }
                }
            }
            if !vals.is_empty() {
                g_med[ch] = percentile_linear_f64(&mut vals, 50.0) as f32;
            }
        }
    }

    let mut safe_planes = [
        vec![0.0_f32; h * w],
        vec![0.0_f32; h * w],
        vec![0.0_f32; h * w],
    ];
    for idx in 0..(h * w) {
        if fin[idx] {
            safe_planes[0][idx] = hwc[idx * 3];
            safe_planes[1][idx] = hwc[idx * 3 + 1];
            safe_planes[2][idx] = hwc[idx * 3 + 2];
        } else {
            safe_planes[0][idx] = g_med[0];
            safe_planes[1][idx] = g_med[1];
            safe_planes[2][idx] = g_med[2];
        }
    }

    let gh = 12_usize;
    let gw = 16_usize;
    let mut coarse = [vec![0.0_f32; gh * gw], vec![0.0_f32; gh * gw], vec![0.0_f32; gh * gw]];
    for r in 0..gh {
        let y0 = (r * h) / gh;
        let y1 = ((r + 1) * h) / gh;
        for c in 0..gw {
            let x0 = (c * w) / gw;
            let x1 = ((c + 1) * w) / gw;
            let mut n_fin = 0_usize;
            for y in (y0..y1).step_by(2) {
                for x in (x0..x1).step_by(2) {
                    if fin[y * w + x] {
                        n_fin += 1;
                    }
                }
            }
            if n_fin >= 16 {
                for ch in 0..3 {
                    let mut vals = Vec::with_capacity(n_fin);
                    for y in (y0..y1).step_by(2) {
                        for x in (x0..x1).step_by(2) {
                            let idx = y * w + x;
                            if fin[idx] {
                                vals.push(safe_planes[ch][idx] as f64);
                            }
                        }
                    }
                    coarse[ch][r * gw + c] = percentile_linear_f64(&mut vals, 20.0) as f32;
                }
            } else {
                for ch in 0..3 {
                    coarse[ch][r * gw + c] = g_med[ch];
                }
            }
        }
    }

    let mut sky_planes = [Vec::new(), Vec::new(), Vec::new()];
    for ch in 0..3 {
        let sm = gaussian_blur_2d_rep(&coarse[ch], gh, gw, 3, 0.9);
        sky_planes[ch] = bicubic_resize_rep(&sm, gh, gw, h, w);
    }

    let mut sky_hwc = vec![0.0_f32; h * w * 3];
    for idx in 0..(h * w) {
        sky_hwc[idx * 3] = sky_planes[0][idx];
        sky_hwc[idx * 3 + 1] = sky_planes[1][idx];
        sky_hwc[idx * 3 + 2] = sky_planes[2][idx];
    }

    let yi0 = h / 10;
    let yi1 = (9 * h) / 10;
    let xi0 = w / 10;
    let xi1 = (9 * w) / 10;
    let sub_h = (yi1.saturating_sub(yi0)).div_ceil(2);
    let sub_w = (xi1.saturating_sub(xi0)).div_ceil(2);
    let mut sig_sky = [1e-6_f32; 3];
    if sub_h >= 2 && sub_w >= 2 {
        for ch in 0..3 {
            let mut diffs = Vec::with_capacity(sub_h * sub_w * 2);
            for sr in 0..sub_h {
                let y = yi0 + sr * 2;
                for sc in 0..sub_w {
                    let x = xi0 + sc * 2;
                    let v0 = safe_planes[ch][y * w + x];
                    if sc + 1 < sub_w {
                        let vx = safe_planes[ch][y * w + x + 2];
                        diffs.push(((vx - v0).abs()) as f64);
                    }
                    if sr + 1 < sub_h {
                        let vy = safe_planes[ch][(y + 2) * w + x];
                        diffs.push(((vy - v0).abs()) as f64);
                    }
                }
            }
            if !diffs.is_empty() {
                let med_abs = percentile_linear_f64(&mut diffs, 50.0);
                sig_sky[ch] = ((1.4826 * med_abs) / std::f64::consts::SQRT_2).max(1e-6) as f32;
            }
        }
    }
    (sky_hwc, sig_sky)
}

// ── Fast 3x3 Stratified PSF Field Measurement + Poly2 Ridge ──────────────────

#[derive(Clone, Debug)]
pub struct PsfStarSample {
    pub x: f64,
    pub y: f64,
    pub u: f64,
    pub v: f64,
    pub cell: (usize, usize),
    pub fwhm_iso: f64,
    pub beta: f64,
    pub ab: f64,
    pub theta_rad: f64,
    pub e1: f64,
    pub e2: f64,
    pub r2: f64,
    pub snr: f64,
}

#[derive(Clone, Debug)]
pub struct SpatialPsfFieldData {
    pub width: usize,
    pub height: usize,
    pub beta_med: f64,
    pub coef_fwhm: [f64; 6],
    pub coef_e1: [f64; 6],
    pub coef_e2: [f64; 6],
    pub fwhm_center: f64,
    pub fwhm_corners_mean: f64,
    pub ab_corners_mean: f64,
    pub cell_counts: [usize; 9],
    pub samples: Vec<PsfStarSample>,
    pub fallback_mode: String,
    pub median_r2: f64,
    pub fwhm_bounds: [f64; 2],
}

impl SpatialPsfFieldData {
    pub fn eval_at_px(&self, x: f64, y: f64) -> (f64, f64, f64, f64) {
        let u = 2.0 * x / (self.width.max(1) as f64) - 1.0;
        let v = 2.0 * y / (self.height.max(1) as f64) - 1.0;
        let phi = [1.0, u, v, u * u, v * v, u * v];
        let mut fwhm = 0.0;
        let mut e1 = 0.0;
        let mut e2 = 0.0;
        for i in 0..6 {
            fwhm += phi[i] * self.coef_fwhm[i];
            e1 += phi[i] * self.coef_e1[i];
            e2 += phi[i] * self.coef_e2[i];
        }
        fwhm = fwhm.clamp(self.fwhm_bounds[0], self.fwhm_bounds[1]);
        let emag = e1.hypot(e2).min(0.85);
        let ab = ((1.0 + emag) / (1.0 - emag).max(1e-6)).sqrt();
        let theta = 0.5 * e2.atan2(e1);
        (fwhm, ab, theta, self.beta_med)
    }
}

fn solve_nxn<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let av = row[col].abs();
            if av > piv_val {
                piv_val = av;
                piv_row = r;
            }
        }
        if piv_val < 1e-14 || !piv_val.is_finite() {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let inv = 1.0 / a[col][col];
        for r in (col + 1)..N {
            let factor = a[r][col] * inv;
            if factor == 0.0 {
                continue;
            }
            a[r][col] = 0.0;
            for c in (col + 1)..N {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0_f64; N];
    for r in (0..N).rev() {
        let mut sum = b[r];
        for c in (r + 1)..N {
            sum -= a[r][c] * x[c];
        }
        x[r] = sum / a[r][r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[inline]
fn extract_stamp_21x21(plane: &[f64], h: usize, w: usize, gx: f64, gy: f64) -> Option<([f64; 441], f64, f64)> {
    let half = 10_isize;
    let cx = gx.round_ties_even() as isize;
    let cy = gy.round_ties_even() as isize;
    let x0 = cx - half;
    let y0 = cy - half;
    if x0 < 0 || y0 < 0 || (x0 as usize + 21) > w || (y0 as usize + 21) > h {
        return None;
    }
    let ux0 = x0 as usize;
    let uy0 = y0 as usize;
    let mut stamp = [0.0_f64; 441];
    for dy in 0..21 {
        let row = &plane[(uy0 + dy) * w + ux0..(uy0 + dy) * w + ux0 + 21];
        for dx in 0..21 {
            let v = row[dx];
            if !v.is_finite() {
                return None;
            }
            stamp[dy * 21 + dx] = v;
        }
    }
    Some((stamp, gx - x0 as f64, gy - y0 as f64))
}

fn fit_moffat_soft_l1(stamp: &[f64; 441], cx: f64, cy: f64, beta_max: f64) -> (bool, f64, f64, f64) {
    let mut sorted = stamp.to_vec();
    let bg0 = percentile_linear_f64(&mut sorted, 25.0);
    let max_v = sorted[440];
    let min_v = sorted[0];
    let amp0 = (max_v - bg0).max(1e-6);
    let f_scale = (amp0 * 0.05).max(1e-4);
    let inv_fs2 = 1.0 / (f_scale * f_scale);

    let lb = [0.0_f64, 0.4, 1.2, min_v - 10.0 * amp0.abs() - 100.0];
    let ub = [1e12_f64, 10.5, beta_max.max(1.3), max_v + bg0.abs() + 1.0];

    let mut r2_dist = [0.0_f64; 441];
    for dy in 0..21 {
        let fy = dy as f64 - cy;
        for dx in 0..21 {
            let fx = dx as f64 - cx;
            r2_dist[dy * 21 + dx] = fx * fx + fy * fy;
        }
    }

    let eval_cost = |p: &[f64; 4]| -> f64 {
        let inv_a2 = 1.0 / (p[1] * p[1]);
        let mut c = 0.0_f64;
        for i in 0..441 {
            let u = 1.0 + r2_dist[i] * inv_a2;
            let pred = p[0] * u.powf(-p[2]) + p[3];
            let res = pred - stamp[i];
            let z = res * res * inv_fs2;
            c += 2.0 * ((1.0 + z).sqrt() - 1.0);
        }
        c
    };

    let mut p = [amp0, 2.5_f64.clamp(lb[1], ub[1]), 4.0_f64.clamp(lb[2], ub[2]), bg0.clamp(lb[3], ub[3])];
    let mut cost = eval_cost(&p);
    let mut lambda = 1e-3_f64;

    for _ in 0..35 {
        let inv_a2 = 1.0 / (p[1] * p[1]);
        let inv_a3 = inv_a2 / p[1];
        let mut h_mat = [[0.0_f64; 4]; 4];
        let mut grad = [0.0_f64; 4];

        for i in 0..441 {
            let r2v = r2_dist[i];
            let u = 1.0 + r2v * inv_a2;
            let m = u.powf(-p[2]);
            let pred = p[0] * m + p[3];
            let res = pred - stamp[i];
            // Soft-L1 derivative / IRLS local quadratic weight
            let z = res * res * inv_fs2;
            let rho1 = 1.0 / (1.0 + z).sqrt();
            let j = [
                m,
                2.0 * p[0] * p[2] * m * r2v * inv_a3 / u,
                -p[0] * m * u.ln(),
                1.0,
            ];
            for r in 0..4 {
                grad[r] += rho1 * j[r] * res;
                for c in r..4 {
                    h_mat[r][c] += rho1 * j[r] * j[c];
                }
            }
        }
        for r in 0..4 {
            for c in 0..r {
                h_mat[r][c] = h_mat[c][r];
            }
            h_mat[r][r] += lambda * (h_mat[r][r].max(1e-6));
        }

        let rhs = [-grad[0], -grad[1], -grad[2], -grad[3]];
        let Some(step) = solve_nxn(h_mat, rhs) else {
            lambda *= 10.0;
            if lambda > 1e8 {
                break;
            }
            continue;
        };

        let mut cand = [0.0_f64; 4];
        for k in 0..4 {
            cand[k] = (p[k] + step[k]).clamp(lb[k], ub[k]);
        }
        let cand_cost = eval_cost(&cand);
        if cand_cost < cost {
            let rel = (cost - cand_cost) / cost.max(1e-12);
            p = cand;
            cost = cand_cost;
            lambda = (lambda * 0.4).max(1e-7);
            if rel < 1e-7 && step[1].abs() < 1e-5 {
                break;
            }
        } else {
            lambda *= 5.0;
            if lambda > 1e8 {
                break;
            }
        }
    }

    let inv_a2 = 1.0 / (p[1] * p[1]);
    let mean_z = stamp.iter().sum::<f64>() / 441.0;
    let mut ss_res = 0.0_f64;
    let mut ss_tot = 0.0_f64;
    for i in 0..441 {
        let pred = p[0] * (1.0 + r2_dist[i] * inv_a2).powf(-p[2]) + p[3];
        let dz = stamp[i] - pred;
        ss_res += dz * dz;
        let dt = stamp[i] - mean_z;
        ss_tot += dt * dt;
    }
    let r2_sq = 1.0 - ss_res / (ss_tot + 1e-12);
    let fwhm = 2.0 * p[1] * (2.0_f64.powf(1.0 / p[2]) - 1.0).max(0.0).sqrt();
    let ok = fwhm.is_finite() && r2_sq.is_finite() && p[0] > 0.0;
    (ok, fwhm, p[2], r2_sq)
}

fn measure_2nd_moment_shape(stamp: &[f64; 441], cx: f64, cy: f64, bg: f64, bg_sig: f64) -> Option<(f64, f64, f64, f64)> {
    let thresh = 2.0 * bg_sig;
    let mut w_sum = 0.0_f64;
    let mut wx = 0.0_f64;
    let mut wy = 0.0_f64;
    let mut count = 0_usize;
    let mut w_vals = [0.0_f64; 441];
    for dy in 0..21 {
        let fy = dy as f64 - cy;
        for dx in 0..21 {
            let fx = dx as f64 - cx;
            if fx.hypot(fy) <= 7.0 {
                let res = stamp[dy * 21 + dx] - bg;
                if res > thresh {
                    let i = dy * 21 + dx;
                    w_vals[i] = res;
                    w_sum += res;
                    wx += res * (dx as f64);
                    wy += res * (dy as f64);
                    count += 1;
                }
            }
        }
    }
    if count < 6 || w_sum <= 0.0 {
        return None;
    }
    let mx = wx / w_sum;
    let my = wy / w_sum;
    let mut ixx = 0.0_f64;
    let mut iyy = 0.0_f64;
    let mut ixy = 0.0_f64;
    for dy in 0..21 {
        let ddy = dy as f64 - my;
        for dx in 0..21 {
            let wv = w_vals[dy * 21 + dx];
            if wv > 0.0 {
                let ddx = dx as f64 - mx;
                ixx += wv * ddx * ddx;
                iyy += wv * ddy * ddy;
                ixy += wv * ddx * ddy;
            }
        }
    }
    ixx /= w_sum;
    iyy /= w_sum;
    ixy /= w_sum;
    let tr = ixx + iyy;
    if tr <= 1e-9 {
        return None;
    }
    let diff = ixx - iyy;
    let disc = (diff * diff + 4.0 * ixy * ixy).max(0.0).sqrt();
    let lam1 = 0.5 * (tr + disc);
    let lam2 = 0.5 * (tr - disc);
    if lam2 <= 1e-9 || lam1 <= 0.0 {
        return None;
    }
    let ab = (lam1 / lam2).sqrt();
    let theta = 0.5 * (2.0 * ixy).atan2(diff);
    let e1 = diff / tr;
    let e2 = (2.0 * ixy) / tr;
    Some((ab, theta, e1, e2))
}

pub fn fit_field_from_samples_core(
    samples: Vec<PsfStarSample>,
    cell_counts: [usize; 9],
    w: usize,
    h: usize,
    beta_max: f64,
    ridge_lambda: f64,
) -> SpatialPsfFieldData {
    let mut r2_vals: Vec<f64> = samples.iter().map(|s| s.r2).collect();
    let med_r2 = if r2_vals.is_empty() {
        0.0
    } else {
        percentile_linear_f64(&mut r2_vals, 50.0)
    };
    if samples.len() < 5 || med_r2 < 0.70 {
        return SpatialPsfFieldData {
            width: w,
            height: h,
            beta_med: 4.765,
            coef_fwhm: [0.0; 6],
            coef_e1: [0.0; 6],
            coef_e2: [0.0; 6],
            fwhm_center: 0.0,
            fwhm_corners_mean: 0.0,
            ab_corners_mean: 1.0,
            cell_counts,
            samples,
            fallback_mode: "skip_no_psf".to_string(),
            median_r2: med_r2,
            fwhm_bounds: [1.4, 14.0],
        };
    }

    let corners = [0_usize, 2, 6, 8];
    let n_sparse = corners.iter().filter(|&&idx| cell_counts[idx] < 3).count();
    let sparse = n_sparse >= 1;
    let mode = if sparse {
        "poly2_ridge_sparse"
    } else {
        "poly2_full"
    };

    let n = samples.len() as f64;
    let mult = if n_sparse >= 2 {
        18.0
    } else if sparse {
        8.0
    } else {
        1.0
    };
    let base_diag = if n_sparse >= 2 {
        [0.0, 0.5, 0.5, 2.0, 2.0, 8.0]
    } else {
        [0.0, 0.25, 0.25, 1.0, 1.0, 1.0]
    };
    let mut reg_diag = [0.0_f64; 6];
    for i in 0..6 {
        reg_diag[i] = base_diag[i] * ridge_lambda * n * mult;
    }

    let build_solve = |reg: &[f64; 6]| -> ([f64; 6], [f64; 6], [f64; 6]) {
        let mut ata = [[0.0_f64; 6]; 6];
        let mut rhs_f = [0.0_f64; 6];
        let mut rhs_e1 = [0.0_f64; 6];
        let mut rhs_e2 = [0.0_f64; 6];
        for s in &samples {
            let wt = s.snr.clamp(18.0, 200.0); // sqrt(wt)^2 = wt
            let phi = [1.0, s.u, s.v, s.u * s.u, s.v * s.v, s.u * s.v];
            for r in 0..6 {
                rhs_f[r] += wt * phi[r] * s.fwhm_iso;
                rhs_e1[r] += wt * phi[r] * s.e1;
                rhs_e2[r] += wt * phi[r] * s.e2;
                for c in r..6 {
                    ata[r][c] += wt * phi[r] * phi[c];
                }
            }
        }
        for r in 0..6 {
            for c in 0..r {
                ata[r][c] = ata[c][r];
            }
            ata[r][r] += reg[r];
        }
        let cf = solve_nxn(ata, rhs_f).unwrap_or([samples[0].fwhm_iso, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let ce1 = solve_nxn(ata, rhs_e1).unwrap_or([0.0; 6]);
        let ce2 = solve_nxn(ata, rhs_e2).unwrap_or([0.0; 6]);
        (cf, ce1, ce2)
    };

    let (mut c_f, c_e1, c_e2) = build_solve(&reg_diag);
    let mut fwhm_bounds = [1.4_f64, 14.0_f64];
    if sparse {
        let mut cell_meds = Vec::new();
        for (idx, &cnt) in cell_counts.iter().enumerate() {
            if cnt >= 3 {
                let cr = idx / 3;
                let cc = idx % 3;
                let mut vals: Vec<f64> = samples
                    .iter()
                    .filter(|s| s.cell == (cr, cc))
                    .map(|s| s.fwhm_iso)
                    .collect();
                cell_meds.push(percentile_linear_f64(&mut vals, 50.0));
            }
        }
        let (obs_hi, obs_lo) = if !cell_meds.is_empty() {
            let mx = cell_meds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mn = cell_meds.iter().copied().fold(f64::INFINITY, f64::min);
            (mx * if n_sparse >= 2 { 1.06 } else { 1.12 }, mn * 0.92)
        } else {
            let mut yf: Vec<f64> = samples.iter().map(|s| s.fwhm_iso).collect();
            (percentile_linear_f64(&mut yf, 90.0), percentile_linear_f64(&mut yf, 10.0))
        };
        fwhm_bounds = [obs_lo.max(1.4), obs_hi.min(14.0).max(obs_lo.max(1.4))];
        let corner_uv = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
        let mut cmax = f64::NEG_INFINITY;
        let mut cmin = f64::INFINITY;
        for &(uc, vc) in &corner_uv {
            let phi = [1.0, uc, vc, uc * uc, vc * vc, uc * vc];
            let v: f64 = phi.iter().zip(c_f.iter()).map(|(a, b)| a * b).sum();
            cmax = cmax.max(v);
            cmin = cmin.min(v);
        }
        if cmax > obs_hi || cmin < obs_lo {
            let reg_t = [
                0.0,
                2.0 * ridge_lambda * n * 24.0,
                2.0 * ridge_lambda * n * 24.0,
                6.0 * ridge_lambda * n * 24.0,
                6.0 * ridge_lambda * n * 24.0,
                12.0 * ridge_lambda * n * 24.0,
            ];
            let (cf2, _, _) = build_solve(&reg_t);
            c_f = cf2;
        }
    }

    let mut betas: Vec<f64> = samples.iter().map(|s| s.beta).collect();
    let beta_med = percentile_linear_f64(&mut betas, 50.0).clamp(2.2, beta_max);
    let mut sum_cf = 0.0_f64;
    let mut sum_cab = 0.0_f64;
    for &(uc, vc) in &[(-0.75, -0.75), (0.75, -0.75), (-0.75, 0.75), (0.75, 0.75)] {
        let phi = [1.0, uc, vc, uc * uc, vc * vc, uc * vc];
        let mut f_v = 0.0;
        let mut e1_v = 0.0;
        let mut e2_v = 0.0;
        for i in 0..6 {
            f_v += phi[i] * c_f[i];
            e1_v += phi[i] * c_e1[i];
            e2_v += phi[i] * c_e2[i];
        }
        sum_cf += f_v.clamp(fwhm_bounds[0], fwhm_bounds[1]);
        let em = e1_v.hypot(e2_v).min(0.85);
        sum_cab += ((1.0 + em) / (1.0 - em).max(1e-6)).sqrt();
    }

    SpatialPsfFieldData {
        width: w,
        height: h,
        beta_med,
        coef_fwhm: c_f,
        coef_e1: c_e1,
        coef_e2: c_e2,
        fwhm_center: c_f[0],
        fwhm_corners_mean: sum_cf * 0.25,
        ab_corners_mean: sum_cab * 0.25,
        cell_counts,
        samples,
        fallback_mode: mode.to_string(),
        median_r2: med_r2,
        fwhm_bounds,
    }
}

fn eval_star_stamp(
    plane: &[f64],
    h: usize,
    w: usize,
    gx: f64,
    gy: f64,
    cell: (usize, usize),
    sat_lim: f64,
    snr_min: f64,
    r2_min: f64,
    beta_max: f64,
    check_blend: bool,
) -> Option<PsfStarSample> {
    let (stamp, cx, cy) = extract_stamp_21x21(plane, h, w, gx, gy)?;
    let mut ann = Vec::with_capacity(180);
    let mut core = Vec::with_capacity(48);
    let mut blend = Vec::with_capacity(180);
    for dy in 0..21 {
        let fy = dy as f64 - cy;
        for dx in 0..21 {
            let fx = dx as f64 - cx;
            let rr = fx.hypot(fy);
            let v = stamp[dy * 21 + dx];
            if (7.5..=10.5).contains(&rr) {
                ann.push(v);
            }
            if rr <= 3.5 {
                core.push(v);
            }
            if check_blend && (5.5..=9.0).contains(&rr) {
                blend.push(v);
            }
        }
    }
    if ann.len() < 20 || core.is_empty() {
        return None;
    }
    let bg = percentile_linear_f64(&mut ann, 50.0);
    let mut devs: Vec<f64> = ann.iter().map(|&v| (v - bg).abs()).collect();
    let bg_sig = (1.4826 * percentile_linear_f64(&mut devs, 50.0)).max(1e-9);
    let peak = core.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let amp = peak - bg;
    let snr = amp / bg_sig;
    if snr < snr_min || peak >= sat_lim {
        return None;
    }
    let plat_cnt = core.iter().filter(|&&v| (v - bg) > 0.96 * amp).count();
    if plat_cnt >= 4 {
        return None;
    }
    if check_blend && !blend.is_empty() {
        let p95 = percentile_linear_f64(&mut blend, 95.0);
        if (p95 - bg) > 0.28 * amp {
            return None;
        }
    }

    let (ok_m, fwhm_m, beta_m, r2_m) = fit_moffat_soft_l1(&stamp, cx, cy, beta_max);
    if !ok_m || !(1.2..=14.0).contains(&fwhm_m) || r2_m < r2_min {
        return None;
    }
    let (ab, theta, e1, e2) = measure_2nd_moment_shape(&stamp, cx, cy, bg, bg_sig)?;
    Some(PsfStarSample {
        x: gx,
        y: gy,
        u: 2.0 * gx / (w.max(1) as f64) - 1.0,
        v: 2.0 * gy / (h.max(1) as f64) - 1.0,
        cell,
        fwhm_iso: fwhm_m,
        beta: beta_m,
        ab,
        theta_rad: theta,
        e1,
        e2,
        r2: r2_m,
        snr,
    })
}

pub fn estimate_spatial_psf_field_core(
    plane: &[f64],
    fin: &[bool],
    h: usize,
    w: usize,
    sat_ref_opt: Option<f64>,
    max_per_cell: usize,
    beta_max: f64,
    ridge_lambda: f64,
    drop_mask: [bool; 9],
) -> SpatialPsfFieldData {
    let mut fin_vals = Vec::with_capacity((h / 4 + 1) * (w / 4 + 1));
    let mut max_v = f64::NEG_INFINITY;
    for y in (0..h).step_by(4) {
        for x in (0..w).step_by(4) {
            let idx = y * w + x;
            if fin[idx] {
                let v = plane[idx];
                max_v = max_v.max(v);
                fin_vals.push(v);
            }
        }
    }
    if fin_vals.is_empty() {
        return fit_field_from_samples_core(Vec::new(), [0; 9], w, h, beta_max, ridge_lambda);
    }
    let global_bg = percentile_linear_f64(&mut fin_vals, 50.0);
    let sat_ref = sat_ref_opt.unwrap_or_else(|| {
        if max_v > 100.0 {
            65535.0
        } else {
            percentile_linear_f64(&mut fin_vals, 99.999).max(1.0)
        }
    });

    let margin = 18_usize;
    let cells: Vec<(usize, usize)> = (0..3).flat_map(|r| (0..3).map(move |c| (r, c))).collect();
    let per_cell: Vec<(usize, Vec<PsfStarSample>)> = cells
        .into_par_iter()
        .map(|(r, c)| {
            let cell_idx = r * 3 + c;
            if drop_mask[cell_idx] {
                return (cell_idx, Vec::new());
            }
            let y0 = ((r * h) / 3).max(margin);
            let y1 = (((r + 1) * h) / 3).min(h.saturating_sub(margin));
            let x0 = ((c * w) / 3).max(margin);
            let x1 = (((c + 1) * w) / 3).min(w.saturating_sub(margin));
            if y1 < y0 + 32 || x1 < x0 + 32 {
                return (cell_idx, Vec::new());
            }
            let sh = y1 - y0;
            let sw = x1 - x0;
            let mut sub_vals = Vec::with_capacity(sh * sw);
            let mut sub_raw = Vec::with_capacity(sh * sw);
            let mut n_fin = 0_usize;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let idx = yy * w + xx;
                    let v = if fin[idx] {
                        n_fin += 1;
                        plane[idx]
                    } else {
                        global_bg
                    };
                    sub_raw.push(v);
                    sub_vals.push(v);
                }
            }
            if (n_fin as f64) / ((sh * sw) as f64) < 0.25 {
                return (cell_idx, Vec::new());
            }
            let mut sub_copy = sub_vals.clone();
            let s_med = percentile_linear_f64(&mut sub_copy, 50.0);
            let s_max = percentile_linear_f64(&mut sub_vals, 99.95);
            let mut devs: Vec<f64> = sub_raw.iter().map(|&v| (v - s_med).abs()).collect();
            let s_mad = 1.4826 * percentile_linear_f64(&mut devs, 50.0);
            let denom = (s_max - s_med).max(s_mad * 20.0).max(1e-6);
            let inv_d = 1.0 / denom;
            let sub_norm: Vec<f64> = sub_raw.into_iter().map(|v| ((v - s_med) * inv_d).clamp(0.0, 2.0)).collect();

            let det = detect_and_refine_stars_core(&sub_norm, sh, sw, 2.0, 3.5, 12, Some(65), true, true);
            let mut accepted = Vec::with_capacity(max_per_cell);
            for st in det.stars {
                if accepted.len() >= max_per_cell {
                    break;
                }
                let gx = x0 as f64 + st.x;
                let gy = y0 as f64 + st.y;
                let ix = gx.round_ties_even() as isize;
                let iy = gy.round_ties_even() as isize;
                if ix < margin as isize || ix >= (w as isize - margin as isize) || iy < margin as isize || iy >= (h as isize - margin as isize) {
                    continue;
                }
                if let Some(sample) = eval_star_stamp(
                    plane,
                    h,
                    w,
                    gx,
                    gy,
                    (r, c),
                    0.86 * sat_ref,
                    18.0,
                    0.72,
                    beta_max,
                    true,
                ) {
                    accepted.push(sample);
                }
            }
            (cell_idx, accepted)
        })
        .collect();

    let mut samples = Vec::new();
    let mut counts = [0_usize; 9];
    for (idx, list) in per_cell {
        counts[idx] = list.len();
        samples.extend(list);
    }
    fit_field_from_samples_core(samples, counts, w, h, beta_max, ridge_lambda)
}

pub fn estimate_rgb_psf_fields_core(
    hwc: &[f32],
    h: usize,
    w: usize,
    sat_ref_opt: Option<f64>,
    max_per_cell: usize,
    rgb_max_per_cell: usize,
    beta_max: f64,
    ridge_lambda: f64,
) -> (SpatialPsfFieldData, [SpatialPsfFieldData; 3]) {
    let npix = h * w;
    let mut lum = vec![0.0_f64; npix];
    let mut fin = vec![false; npix];
    for idx in 0..npix {
        let r = hwc[idx * 3];
        let g = hwc[idx * 3 + 1];
        let b = hwc[idx * 3 + 2];
        if r.is_finite() && g.is_finite() && b.is_finite() {
            fin[idx] = true;
            lum[idx] = 0.2126 * (r as f64) + 0.7152 * (g as f64) + 0.0722 * (b as f64);
        }
    }

    let lum_fld = estimate_spatial_psf_field_core(
        &lum,
        &fin,
        h,
        w,
        sat_ref_opt,
        max_per_cell,
        beta_max,
        ridge_lambda,
        [false; 9],
    );
    if lum_fld.fallback_mode == "skip_no_psf" {
        return (lum_fld.clone(), [lum_fld.clone(), lum_fld.clone(), lum_fld]);
    }

    let sat_ref = sat_ref_opt.unwrap_or_else(|| {
        let mut mx = f64::NEG_INFINITY;
        let mut vals = Vec::with_capacity(npix / 8);
        for (i, &f) in fin.iter().enumerate() {
            if f {
                for ch in 0..3 {
                    let v = hwc[i * 3 + ch] as f64;
                    mx = mx.max(v);
                    if i % 8 == 0 {
                        vals.push(v);
                    }
                }
            }
        }
        if mx > 100.0 {
            65535.0
        } else {
            percentile_linear_f64(&mut vals, 99.999).max(1.0)
        }
    });

    let lum_samples = &lum_fld.samples;
    let mut ch_flds: Vec<SpatialPsfFieldData> = (0_usize..3)
        .into_par_iter()
        .map(|ch| {
            let mut plane = vec![f64::NAN; npix];
            for (idx, &f) in fin.iter().enumerate() {
                if f {
                    plane[idx] = hwc[idx * 3 + ch] as f64;
                }
            }
            let mut ch_samples = Vec::new();
            let mut ch_counts = [0_usize; 9];
            for s in lum_samples {
                let cidx = s.cell.0 * 3 + s.cell.1;
                if ch_counts[cidx] >= rgb_max_per_cell {
                    continue;
                }
                if let Some(cs) = eval_star_stamp(
                    &plane,
                    h,
                    w,
                    s.x,
                    s.y,
                    s.cell,
                    0.88 * sat_ref,
                    14.0,
                    0.70,
                    beta_max,
                    false,
                ) {
                    ch_samples.push(cs);
                    ch_counts[cidx] += 1;
                }
            }
            let fld_c = fit_field_from_samples_core(ch_samples, ch_counts, w, h, beta_max, ridge_lambda);
            if fld_c.fallback_mode == "skip_no_psf" {
                lum_fld.clone()
            } else {
                fld_c
            }
        })
        .collect();

    let b_fld = ch_flds.pop().unwrap();
    let g_fld = ch_flds.pop().unwrap();
    let r_fld = ch_flds.pop().unwrap();
    (lum_fld, [r_fld, g_fld, b_fld])
}

// ── Fast 2D Real FFT + Kernel Factorization + OLA Wavelet-RL ────────────────

pub fn next_fast_len_235(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut cur = n;
    loop {
        let mut x = cur;
        while x.is_multiple_of(2) {
            x /= 2;
        }
        while x.is_multiple_of(3) {
            x /= 3;
        }
        while x.is_multiple_of(5) {
            x /= 5;
        }
        if x == 1 {
            return cur;
        }
        cur += 1;
    }
}

struct Rfft2Plan {
    h: usize,
    w: usize,
    hw: usize,
    row_fft: Arc<dyn Fft<f32>>,
    row_ifft: Arc<dyn Fft<f32>>,
    col_fft: Arc<dyn Fft<f32>>,
    col_ifft: Arc<dyn Fft<f32>>,
    max_scratch: usize,
}

struct FftScratch {
    row_buf: Vec<Complex<f32>>,
    row_tmp: Vec<Complex<f32>>,
    col_tmp: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
}

impl FftScratch {
    fn new(plan: &Rfft2Plan) -> Self {
        let z = Complex::new(0.0_f32, 0.0_f32);
        Self {
            row_buf: vec![z; plan.w],
            row_tmp: vec![z; plan.h * plan.hw],
            col_tmp: vec![z; plan.hw * plan.h],
            fft_scratch: vec![z; plan.max_scratch],
        }
    }
}

type Rfft2PlanMap = HashMap<(usize, usize), Arc<Rfft2Plan>>;
static RFFT2_PLAN_CACHE: OnceLock<Mutex<Rfft2PlanMap>> = OnceLock::new();

impl Rfft2Plan {
    fn new(h: usize, w: usize) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let row_fft = planner.plan_fft_forward(w);
        let row_ifft = planner.plan_fft_inverse(w);
        let col_fft = planner.plan_fft_forward(h);
        let col_ifft = planner.plan_fft_inverse(h);
        let max_scratch = row_fft
            .get_inplace_scratch_len()
            .max(row_ifft.get_inplace_scratch_len())
            .max(col_fft.get_inplace_scratch_len())
            .max(col_ifft.get_inplace_scratch_len());
        Self {
            h,
            w,
            hw: w / 2 + 1,
            row_fft,
            row_ifft,
            col_fft,
            col_ifft,
            max_scratch,
        }
    }

    fn cached(h: usize, w: usize) -> Arc<Self> {
        let map = RFFT2_PLAN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(guard.entry((h, w)).or_insert_with(|| Arc::new(Self::new(h, w))))
    }

    fn rfft2_transposed(&self, real_hw: &[f32], spec_t: &mut Vec<Complex<f32>>, sc: &mut FftScratch) {
        let h = self.h;
        let w = self.w;
        let hw = self.hw;
        spec_t.resize(hw * h, Complex::new(0.0, 0.0));

        let mut r = 0_usize;
        while r + 1 < h {
            let ra = &real_hw[r * w..(r + 1) * w];
            let rb = &real_hw[(r + 1) * w..(r + 2) * w];
            for x in 0..w {
                sc.row_buf[x] = Complex::new(ra[x], rb[x]);
            }
            self.row_fft
                .process_with_scratch(&mut sc.row_buf, &mut sc.fft_scratch);
            let (s0, s1) = sc.row_tmp.split_at_mut((r + 1) * hw);
            let out0 = &mut s0[r * hw..];
            let out1 = &mut s1[..hw];
            out0[0] = Complex::new(sc.row_buf[0].re, 0.0);
            out1[0] = Complex::new(sc.row_buf[0].im, 0.0);
            for k in 1..hw {
                let z0 = sc.row_buf[k];
                let z1 = sc.row_buf[w - k].conj();
                out0[k] = Complex::new(0.5 * (z0.re + z1.re), 0.5 * (z0.im + z1.im));
                out1[k] = Complex::new(0.5 * (z0.im - z1.im), -0.5 * (z0.re - z1.re));
            }
            r += 2;
        }
        if r < h {
            let ra = &real_hw[r * w..(r + 1) * w];
            for x in 0..w {
                sc.row_buf[x] = Complex::new(ra[x], 0.0);
            }
            self.row_fft
                .process_with_scratch(&mut sc.row_buf, &mut sc.fft_scratch);
            sc.row_tmp[r * hw..(r + 1) * hw].copy_from_slice(&sc.row_buf[..hw]);
        }

        transpose::transpose(&sc.row_tmp, spec_t, hw, h);
        for c in 0..hw {
            self.col_fft
                .process_with_scratch(&mut spec_t[c * h..(c + 1) * h], &mut sc.fft_scratch);
        }
    }

    fn irfft2_transposed(&self, spec_t: &[Complex<f32>], out_real: &mut Vec<f32>, sc: &mut FftScratch) {
        let h = self.h;
        let w = self.w;
        let hw = self.hw;
        out_real.resize(h * w, 0.0);

        sc.col_tmp.copy_from_slice(spec_t);
        for c in 0..hw {
            self.col_ifft
                .process_with_scratch(&mut sc.col_tmp[c * h..(c + 1) * h], &mut sc.fft_scratch);
        }
        transpose::transpose(&sc.col_tmp, &mut sc.row_tmp, h, hw);

        let inv_hw = 1.0_f32 / ((h * w) as f32);
        let i_unit = Complex::new(0.0_f32, 1.0_f32);
        let mut r = 0_usize;
        while r + 1 < h {
            let row0 = &sc.row_tmp[r * hw..(r + 1) * hw];
            let row1 = &sc.row_tmp[(r + 1) * hw..(r + 2) * hw];
            sc.row_buf[0] = Complex::new(row0[0].re, row1[0].re);
            for k in 1..hw {
                sc.row_buf[k] = row0[k] + i_unit * row1[k];
            }
            for k in 1..(w - hw + 1) {
                sc.row_buf[w - k] = row0[k].conj() + i_unit * row1[k].conj();
            }
            self.row_ifft
                .process_with_scratch(&mut sc.row_buf, &mut sc.fft_scratch);
            let (o0, o1) = out_real.split_at_mut((r + 1) * w);
            let out0 = &mut o0[r * w..];
            let out1 = &mut o1[..w];
            for x in 0..w {
                out0[x] = sc.row_buf[x].re * inv_hw;
                out1[x] = sc.row_buf[x].im * inv_hw;
            }
            r += 2;
        }
        if r < h {
            let row0 = &sc.row_tmp[r * hw..(r + 1) * hw];
            sc.row_buf[0] = Complex::new(row0[0].re, 0.0);
            sc.row_buf[1..hw].copy_from_slice(&row0[1..hw]);
            for k in 1..(w - hw + 1) {
                sc.row_buf[w - k] = row0[k].conj();
            }
            self.row_ifft
                .process_with_scratch(&mut sc.row_buf, &mut sc.fft_scratch);
            let out0 = &mut out_real[r * w..(r + 1) * w];
            for x in 0..w {
                out0[x] = sc.row_buf[x].re * inv_hw;
            }
        }
    }

    #[cfg(test)]
    fn rfft2(&self, real_hw: &[f32], spec: &mut Vec<Complex<f32>>) {
        let mut sc = FftScratch::new(self);
        let mut spec_t = Vec::new();
        self.rfft2_transposed(real_hw, &mut spec_t, &mut sc);
        spec.resize(self.h * self.hw, Complex::new(0.0, 0.0));
        transpose::transpose(&spec_t, spec, self.h, self.hw);
    }

    #[cfg(test)]
    fn irfft2(&self, spec: &[Complex<f32>], out_real: &mut Vec<f32>) {
        let mut sc = FftScratch::new(self);
        let mut spec_t = vec![Complex::new(0.0, 0.0); self.hw * self.h];
        transpose::transpose(spec, &mut spec_t, self.hw, self.h);
        self.irfft2_transposed(&spec_t, out_real, &mut sc);
    }
}

struct Fft2Plan64 {
    n: usize,
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
    scratch_len: usize,
}

type Fft64PlanMap = HashMap<usize, Arc<Fft2Plan64>>;
static FFT64_PLAN_CACHE: OnceLock<Mutex<Fft64PlanMap>> = OnceLock::new();

impl Fft2Plan64 {
    fn cached(n: usize) -> Arc<Self> {
        let map = FFT64_PLAN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(guard.entry(n).or_insert_with(|| {
            let mut planner = FftPlanner::<f64>::new();
            let fwd = planner.plan_fft_forward(n);
            let inv = planner.plan_fft_inverse(n);
            let scratch_len = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
            Arc::new(Self {
                n,
                fwd,
                inv,
                scratch_len,
            })
        }))
    }

    fn forward_real_into(
        &self,
        src: &[f64],
        out_spec: &mut [Complex<f64>],
        col: &mut [Complex<f64>],
        scratch: &mut [Complex<f64>],
    ) {
        let n = self.n;
        for (dst, &v) in out_spec.iter_mut().zip(src.iter()) {
            *dst = Complex::new(v, 0.0);
        }
        for r in 0..n {
            self.fwd
                .process_with_scratch(&mut out_spec[r * n..(r + 1) * n], scratch);
        }
        for c in 0..n {
            for r in 0..n {
                col[r] = out_spec[r * n + c];
            }
            self.fwd.process_with_scratch(col, scratch);
            for r in 0..n {
                out_spec[r * n + c] = col[r];
            }
        }
    }

    fn inverse_real_into(
        &self,
        spec_buf: &mut [Complex<f64>],
        out_real: &mut [f64],
        col: &mut [Complex<f64>],
        scratch: &mut [Complex<f64>],
    ) {
        let n = self.n;
        for r in 0..n {
            self.inv
                .process_with_scratch(&mut spec_buf[r * n..(r + 1) * n], scratch);
        }
        for c in 0..n {
            for r in 0..n {
                col[r] = spec_buf[r * n + c];
            }
            self.inv.process_with_scratch(col, scratch);
            for r in 0..n {
                spec_buf[r * n + c] = col[r];
            }
        }
        let scale = 1.0 / ((n * n) as f64);
        for (dst, &z) in out_real.iter_mut().zip(spec_buf.iter()) {
            *dst = z.re * scale;
        }
    }
}

pub fn synthesize_anisotropic_moffat_core(fwhm_iso: f64, ab: f64, theta_rad: f64, beta: f64, size: usize) -> Vec<f32> {
    let sz = size | 1;
    let ab_c = ab.clamp(1.0, 2.5);
    let fwhm_maj = fwhm_iso * ab_c.sqrt();
    let fwhm_min = fwhm_iso / ab_c.sqrt();
    let den = 2.0 * (2.0_f64.powf(1.0 / beta.max(1.5)) - 1.0).sqrt();
    let a_maj = (fwhm_maj / den).max(0.25);
    let a_min = (fwhm_min / den).max(0.25);

    let half = (sz / 2) as isize;
    let ct = theta_rad.cos();
    let st = theta_rad.sin();
    let inv_amaj2 = 1.0 / (a_maj * a_maj);
    let inv_amin2 = 1.0 / (a_min * a_min);

    let mut ker = vec![0.0_f64; sz * sz];
    let mut sum = 0.0_f64;
    for y in 0..sz {
        let yy = (y as isize - half) as f64;
        for x in 0..sz {
            let xx = (x as isize - half) as f64;
            let xr = xx * ct + yy * st;
            let yr = -xx * st + yy * ct;
            let r2 = xr * xr * inv_amaj2 + yr * yr * inv_amin2;
            let v = (1.0 + r2).powf(-beta);
            ker[y * sz + x] = v;
            sum += v;
        }
    }
    if !sum.is_finite() || sum <= 0.0 {
        let mut out = vec![0.0_f32; sz * sz];
        let h = sz / 2;
        out[h * sz + h] = 1.0;
        return out;
    }
    let inv = 1.0 / sum;
    ker.into_iter().map(|v| (v * inv) as f32).collect()
}

pub fn factor_relative_kernel_core(psf_meas: &[f32], psf_tgt: &[f32], ksize: usize, iters: usize) -> Vec<f32> {
    let np = ksize * ksize;
    let mut p_m: Vec<f64> = psf_meas.iter().map(|&v| (v as f64).max(0.0)).collect();
    let sm = p_m.iter().sum::<f64>().max(1e-12);
    for v in &mut p_m {
        *v /= sm;
    }
    let mut p_t: Vec<f64> = psf_tgt.iter().map(|&v| (v as f64).max(0.0)).collect();
    let st = p_t.iter().sum::<f64>().max(1e-12);
    for v in &mut p_t {
        *v /= st;
    }

    let fft_sz = next_fast_len_235(ksize * 2);
    let pad = fft_sz / 2 - ksize / 2;
    let half = ksize / 2;

    let mut em = vec![0.0_f64; fft_sz * fft_sz];
    for r in 0..ksize {
        let rr = (r + fft_sz - half) % fft_sz;
        for c in 0..ksize {
            let cc = (c + fft_sz - half) % fft_sz;
            em[rr * fft_sz + cc] = p_t[r * ksize + c];
        }
    }
    let plan = Fft2Plan64::cached(fft_sz);
    let n2 = fft_sz * fft_sz;
    let mut col_buf = vec![Complex::new(0.0, 0.0); fft_sz];
    let mut scratch = vec![Complex::new(0.0, 0.0); plan.scratch_len];
    let mut otf_t = vec![Complex::new(0.0, 0.0); n2];
    plan.forward_real_into(&em, &mut otf_t, &mut col_buf, &mut scratch);

    let mut k_init = vec![0.0_f64; np];
    let mut ks_sum = 0.0_f64;
    for r in 0..ksize {
        let dy = (r as isize - half as isize) as f64;
        for c in 0..ksize {
            let dx = (c as isize - half as isize) as f64;
            let v = (-(dx * dx + dy * dy) / (2.0 * 0.7 * 0.7)).exp();
            k_init[r * ksize + c] = v;
            ks_sum += v;
        }
    }
    for v in &mut k_init {
        *v /= ks_sum;
    }

    let mut y_emb = vec![0.0_f64; n2];
    let mut est = vec![0.0_f64; n2];
    for r in 0..ksize {
        for c in 0..ksize {
            y_emb[(pad + r) * fft_sz + (pad + c)] = p_m[r * ksize + c];
            est[(pad + r) * fft_sz + (pad + c)] = k_init[r * ksize + c];
        }
    }

    let eps = 1e-9_f64;
    let mut prod = vec![Complex::new(0.0, 0.0); n2];
    let mut real_tmp = vec![0.0_f64; n2];
    let mut sub = vec![0.0_f64; np];
    for _ in 0..iters {
        plan.forward_real_into(&est, &mut prod, &mut col_buf, &mut scratch);
        for (p_el, &o_el) in prod.iter_mut().zip(otf_t.iter()) {
            *p_el *= o_el;
        }
        plan.inverse_real_into(&mut prod, &mut real_tmp, &mut col_buf, &mut scratch);
        for (rt, &ye) in real_tmp.iter_mut().zip(y_emb.iter()) {
            *rt = if *rt > eps { ye / (*rt + eps) } else { 0.0 };
        }
        plan.forward_real_into(&real_tmp, &mut prod, &mut col_buf, &mut scratch);
        for (p_el, &o_el) in prod.iter_mut().zip(otf_t.iter()) {
            *p_el *= o_el.conj();
        }
        plan.inverse_real_into(&mut prod, &mut real_tmp, &mut col_buf, &mut scratch);
        let mut s = 0.0_f64;
        for r in 0..ksize {
            for c in 0..ksize {
                let idx = (pad + r) * fft_sz + (pad + c);
                let nv = (est[idx] * real_tmp[idx]).max(0.0);
                sub[r * ksize + c] = nv;
                s += nv;
            }
        }
        if s > eps {
            let inv_s = 1.0 / s;
            for v in &mut sub {
                *v *= inv_s;
            }
        } else {
            sub.fill(0.0);
            sub[half * ksize + half] = 1.0;
        }
        est.fill(0.0);
        for r in 0..ksize {
            let off = (pad + r) * fft_sz + pad;
            est[off..off + ksize].copy_from_slice(&sub[r * ksize..(r + 1) * ksize]);
        }
        if s <= eps {
            break;
        }
    }

    let mut out = vec![0.0_f32; np];
    let mut s_out = 0.0_f64;
    for r in 0..ksize {
        for c in 0..ksize {
            let v = est[(pad + r) * fft_sz + (pad + c)] as f32;
            out[r * ksize + c] = v;
            s_out += v as f64;
        }
    }
    if s_out <= 0.0 {
        out.fill(0.0);
        out[half * ksize + half] = 1.0;
        return out;
    }
    let inv_s = (1.0 / s_out) as f32;
    for v in &mut out {
        *v *= inv_s;
    }
    out
}

fn build_tile_kernel_core(
    psf_field: &SpatialPsfFieldData,
    cx_px: f64,
    cy_px: f64,
    classic_rl: bool,
    target_c: f64,
    fwhm_floor: f64,
    fwhm_target_override: Option<f64>,
) -> (Vec<f32>, usize) {
    let (fwhm_loc, ab_loc, theta_loc, beta_med) = psf_field.eval_at_px(cx_px, cy_px);
    let ks = ((4.2 * fwhm_loc.max(3.0)).ceil() as usize | 1).clamp(15, 39);
    let psf_meas = synthesize_anisotropic_moffat_core(fwhm_loc, ab_loc, theta_loc, beta_med, ks);
    if classic_rl {
        return (psf_meas, ks);
    }
    let base_tgt = fwhm_target_override.unwrap_or_else(|| fwhm_floor.max(target_c * psf_field.fwhm_center));
    let fwhm_tgt_eff = base_tgt.min((0.96 * fwhm_loc).max(1.75));
    if fwhm_loc <= fwhm_tgt_eff + 0.04 && ab_loc <= 1.04 {
        let mut ident = vec![0.0_f32; ks * ks];
        ident[(ks / 2) * ks + (ks / 2)] = 1.0;
        return (ident, ks);
    }
    let psf_tgt = synthesize_anisotropic_moffat_core(fwhm_tgt_eff, 1.0, 0.0, beta_med, ks);
    let k_rel = factor_relative_kernel_core(&psf_meas, &psf_tgt, ks, 50);
    (k_rel, ks)
}

fn taper_weights_2d(h: usize, w: usize, kh: usize, kw: usize) -> Vec<f32> {
    let mut wy = vec![1.0_f64; h];
    let mut wx = vec![1.0_f64; w];
    let pi = std::f64::consts::PI;
    if kh > 1 {
        let den_y = (2 * kh - 1) as f64;
        for (r, wy_val) in wy.iter_mut().enumerate() {
            if r < kh {
                let s = (r as f64 * pi / den_y).sin();
                *wy_val = s * s;
            } else if r > h - kh {
                let s = ((h - 1 - r) as f64 * pi / den_y).sin();
                *wy_val = s * s;
            }
        }
    }
    if kw > 1 {
        let den_x = (2 * kw - 1) as f64;
        for (c, wx_val) in wx.iter_mut().enumerate() {
            if c < kw {
                let s = (c as f64 * pi / den_x).sin();
                *wx_val = s * s;
            } else if c > w - kw {
                let s = ((w - 1 - c) as f64 * pi / den_x).sin();
                *wx_val = s * s;
            }
        }
    }
    let mut out = vec![0.0_f32; h * w];
    for r in 0..h {
        let wyr = wy[r];
        for c in 0..w {
            out[r * w + c] = (wyr * wx[c]) as f32;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn tv_and_rl_update_inplace(
    est: &mut [f32],
    corr: &[f32],
    h: usize,
    w: usize,
    reg_lambda: f64,
    real_lam: f32,
    lam_pad: Option<&[f32]>,
    step_pad: Option<&[f32]>,
    act_pad: Option<&[bool]>,
    check_stop: bool,
    prev_uy: &mut [f32],
) -> (f64, f64, usize) {
    let eps = f32::EPSILON;
    let eps_tv = 1e-7_f32;
    let use_tv = reg_lambda > 0.0;
    prev_uy.fill(0.0);

    let mut diff_sum = 0.0_f64;
    let mut ref_sum = 0.0_f64;
    let mut act_cnt = 0_usize;

    for y in 0..h {
        let roff = y * w;
        let has_next = y + 1 < h;
        let mut left_ux = 0.0_f32;
        for (x, prev_uy_slot) in prev_uy.iter_mut().enumerate().take(w) {
            let idx = roff + x;
            let cur = est[idx];
            let cand_val = if use_tv {
                let gx = if x + 1 < w { est[idx + 1] - cur } else { 0.0 };
                let gy = if has_next { est[idx + w] - cur } else { 0.0 };
                let inv_mag = 1.0_f32 / (gx.hypot(gy) + eps);
                let cur_ux = gx * inv_mag;
                let cur_uy = gy * inv_mag;
                let up_uy = *prev_uy_slot;
                *prev_uy_slot = cur_uy;
                let div = cur_ux + cur_uy - left_ux - up_uy;
                left_ux = cur_ux;
                let lam = lam_pad.map_or(real_lam, |lp| lp[idx]);
                let tv = 1.0 - lam * div;
                let tv_s = if tv.abs() > eps_tv { tv } else { 1.0 };
                (cur * (corr[idx] / tv_s)).max(0.0)
            } else {
                (cur * corr[idx]).max(0.0)
            };
            let u_val = match step_pad {
                Some(sp) => cur + sp[idx] * (cand_val - cur),
                None => cand_val,
            };
            if check_stop && act_pad.is_none_or(|ap| ap[idx]) {
                diff_sum += (u_val - cur).abs() as f64;
                ref_sum += cur as f64;
                act_cnt += 1;
            }
            est[idx] = u_val;
        }
    }
    (diff_sum, ref_sum, act_cnt)
}

fn otf_transposed_from_kernel(
    ker: &[f32],
    kh: usize,
    fft_h: usize,
    fft_w: usize,
    plan: &Rfft2Plan,
    sc: &mut FftScratch,
) -> Vec<Complex<f32>> {
    let mut em = vec![0.0_f32; fft_h * fft_w];
    let half = kh / 2;
    for r in 0..kh {
        let rr = (r + fft_h - half) % fft_h;
        for c in 0..kh {
            let cc = (c + fft_w - half) % fft_w;
            em[rr * fft_w + cc] = ker[r * kh + c];
        }
    }
    let mut spec_t = Vec::new();
    plan.rfft2_transposed(&em, &mut spec_t, sc);
    spec_t
}

#[allow(clippy::too_many_arguments)]
fn rl_patch_weighted_3ch_core(
    patch_hw3: &[f32],
    valid_w: &[f32],
    hp: usize,
    wp: usize,
    kernels_3: &[(&[f32], usize); 3],
    iters_per_ch: [usize; 3],
    reg_lambda: f64,
    stop_criterion: f64,
    act_mask: Option<&[bool]>,
    step_map: Option<&[f32]>,
    sb_map: Option<&[f32]>,
) -> (Vec<f32>, usize) {
    let ks_max = kernels_3.iter().map(|(_, ks)| *ks).max().unwrap_or(15);
    let half = ks_max / 2;

    let mut norm_kernels: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut skip_ch = [false; 3];
    for c in 0..3 {
        let (k, kh) = kernels_3[c];
        let mut buf = vec![0.0_f32; ks_max * ks_max];
        if kh < ks_max {
            let off = (ks_max - kh) / 2;
            for r in 0..kh {
                for cc in 0..kh {
                    buf[(off + r) * ks_max + (off + cc)] = k[r * kh + cc];
                }
            }
        } else {
            buf.copy_from_slice(k);
        }
        let s: f64 = buf.iter().map(|&v| v as f64).sum();
        if s > 0.0 {
            let inv = (1.0 / s) as f32;
            for v in &mut buf {
                *v *= inv;
            }
        }
        let center_v = buf[(ks_max / 2) * ks_max + (ks_max / 2)];
        skip_ch[c] = (center_v - 1.0).abs() < 1e-4 && s <= 1.0001;
        norm_kernels[c] = buf;
    }

    if skip_ch.iter().all(|&b| b) {
        return (patch_hw3.to_vec(), 0);
    }

    let mut dmax = [0.0_f32; 3];
    for i in 0..(hp * wp) {
        for c in 0..3 {
            let v = patch_hw3[i * 3 + c];
            if v > dmax[c] {
                dmax[c] = v;
            }
        }
    }
    if dmax.iter().all(|&v| v <= 1e-7) {
        return (patch_hw3.to_vec(), 0);
    }
    let dmax_safe = [dmax[0].max(1e-7), dmax[1].max(1e-7), dmax[2].max(1e-7)];

    let fft_h = next_fast_len_235(hp + 2 * half);
    let fft_w = next_fast_len_235(wp + 2 * half);
    let n_fft = fft_h * fft_w;
    let plan = Rfft2Plan::cached(fft_h, fft_w);
    let mut sc = FftScratch::new(&plan);

    let pad_edge_2d = |src: &[f32]| -> Vec<f32> {
        let mut dst = vec![0.0_f32; n_fft];
        for r in 0..fft_h {
            let sr = (r as isize - half as isize).clamp(0, (hp - 1) as isize) as usize;
            for c in 0..fft_w {
                let sc_col = (c as isize - half as isize).clamp(0, (wp - 1) as isize) as usize;
                dst[r * fft_w + c] = src[sr * wp + sc_col];
            }
        }
        dst
    };

    let mut f_pad: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut otf_3: [Option<Arc<Vec<Complex<f32>>>>; 3] = [None, None, None];
    let mut norm_den: [Option<Arc<Vec<f32>>>; 3] = [None, None, None];
    let tw = taper_weights_2d(fft_h, fft_w, ks_max, ks_max);

    let w_pad = pad_edge_2d(valid_w);
    let mut w_fft = Vec::new();
    plan.rfft2_transposed(&w_pad, &mut w_fft, &mut sc);

    let mut f_spec = Vec::new();
    let mut tmp_real = Vec::new();
    let mut p_norm = vec![0.0_f32; hp * wp];

    for c in 0..3 {
        let same_as_0 = c > 0 && norm_kernels[c] == norm_kernels[0];
        let same_as_1 = c == 2 && !same_as_0 && norm_kernels[2] == norm_kernels[1];
        let (otf, nd) = if same_as_0 {
            (
                Arc::clone(otf_3[0].as_ref().expect("ch0 otf")),
                Arc::clone(norm_den[0].as_ref().expect("ch0 norm_den")),
            )
        } else if same_as_1 {
            (
                Arc::clone(otf_3[1].as_ref().expect("ch1 otf")),
                Arc::clone(norm_den[1].as_ref().expect("ch1 norm_den")),
            )
        } else {
            let otf = Arc::new(otf_transposed_from_kernel(&norm_kernels[c], ks_max, fft_h, fft_w, &plan, &mut sc));
            f_spec.resize(w_fft.len(), Complex::new(0.0, 0.0));
            for i in 0..f_spec.len() {
                f_spec[i] = w_fft[i] * otf[i].conj();
            }
            let mut nd = Vec::new();
            plan.irfft2_transposed(&f_spec, &mut nd, &mut sc);
            for v in &mut nd {
                if *v < 1e-4 {
                    *v = 1e-4;
                }
            }
            (otf, Arc::new(nd))
        };

        let inv_d = 1.0_f32 / dmax_safe[c];
        for i in 0..(hp * wp) {
            p_norm[i] = patch_hw3[i * 3 + c] * inv_d;
        }
        let mut fp = pad_edge_2d(&p_norm);
        for _ in 0..2 {
            plan.rfft2_transposed(&fp, &mut f_spec, &mut sc);
            for i in 0..f_spec.len() {
                f_spec[i] *= otf[i];
            }
            plan.irfft2_transposed(&f_spec, &mut tmp_real, &mut sc);
            for i in 0..n_fft {
                fp[i] = tw[i] * fp[i] + (1.0 - tw[i]) * tmp_real[i];
            }
        }
        for v in &mut fp {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        f_pad[c] = fp;
        otf_3[c] = Some(otf);
        norm_den[c] = Some(nd);
    }

    let step_pad = step_map.map(pad_edge_2d);
    let real_lam = (0.5 * reg_lambda) as f32;
    let lam_pad = sb_map.map(|sb| {
        let sbp = pad_edge_2d(sb);
        sbp.into_iter().map(|v| real_lam * (1.0 + 8.0 * v)).collect::<Vec<f32>>()
    });

    let act_pad = act_mask.map(|am| {
        let mut ap = vec![false; n_fft];
        for r in 0..hp {
            for c in 0..wp {
                ap[(r + half) * fft_w + (c + half)] = am[r * wp + c];
            }
        }
        ap
    });

    let mut wf_pad: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut est: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for c in 0..3 {
        wf_pad[c] = w_pad.iter().zip(f_pad[c].iter()).map(|(&w, &f)| w * f).collect();
        est[c] = f_pad[c].iter().map(|&v| v.max(1e-7)).collect();
    }
    let w_valid: Vec<bool> = w_pad.iter().map(|&w| w > 0.01).collect();

    let max_iters = *iters_per_ch.iter().max().unwrap_or(&0);
    let eps = 1e-7_f32;
    let mut used = 0_usize;
    let mut prev_uy = vec![0.0_f32; fft_w];

    for it in 0..max_iters {
        used = it + 1;
        let mut max_rel = 0.0_f64;
        let check_stop = stop_criterion > 0.0 && it >= 3;

        for c in 0..3 {
            if it >= iters_per_ch[c] || skip_ch[c] || dmax[c] <= 1e-7 {
                continue;
            }
            let otf = otf_3[c].as_ref().expect("otf");
            let nd = norm_den[c].as_ref().expect("norm_den");
            plan.rfft2_transposed(&est[c], &mut f_spec, &mut sc);
            for i in 0..f_spec.len() {
                f_spec[i] *= otf[i];
            }
            plan.irfft2_transposed(&f_spec, &mut tmp_real, &mut sc);
            for i in 0..n_fft {
                tmp_real[i] = if w_valid[i] {
                    wf_pad[c][i] / tmp_real[i].max(eps)
                } else {
                    0.0
                };
            }
            plan.rfft2_transposed(&tmp_real, &mut f_spec, &mut sc);
            for i in 0..f_spec.len() {
                f_spec[i] *= otf[i].conj();
            }
            plan.irfft2_transposed(&f_spec, &mut tmp_real, &mut sc);
            for (cv_ref, &nd_v) in tmp_real.iter_mut().zip(nd.iter()) {
                *cv_ref = if nd_v > 0.02 { *cv_ref / nd_v } else { 1.0 };
            }

            let (diff_sum, ref_sum, act_cnt) = tv_and_rl_update_inplace(
                &mut est[c],
                &tmp_real,
                fft_h,
                fft_w,
                reg_lambda,
                real_lam,
                lam_pad.as_deref(),
                step_pad.as_deref(),
                act_pad.as_deref(),
                check_stop,
                &mut prev_uy,
            );
            if check_stop && act_cnt > 0 {
                let rel = (diff_sum / act_cnt as f64) / ((ref_sum / act_cnt as f64) + 1e-6);
                if rel > max_rel {
                    max_rel = rel;
                }
            }
        }
        if check_stop && max_rel > 0.0 && max_rel < stop_criterion {
            break;
        }
    }

    let mut out = vec![0.0_f32; hp * wp * 3];
    for c in 0..3 {
        if skip_ch[c] || dmax[c] <= 1e-7 {
            for r in 0..hp {
                for cc in 0..wp {
                    out[(r * wp + cc) * 3 + c] = patch_hw3[(r * wp + cc) * 3 + c];
                }
            }
        } else {
            let sc = dmax_safe[c];
            for r in 0..hp {
                for cc in 0..wp {
                    out[(r * wp + cc) * 3 + c] = est[c][(r + half) * fft_w + (cc + half)] * sc;
                }
            }
        }
    }
    (out, used)
}

fn tile_starts(length: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let step = (tile.saturating_sub(overlap)).max(16);
    let mut pts: Vec<usize> = (0..=(length - tile)).step_by(step).collect();
    if *pts.last().unwrap_or(&0) != length - tile {
        pts.push(length - tile);
    }
    pts
}

fn raised_cosine_1d(n: usize, overlap: usize) -> Vec<f32> {
    let mut w = vec![1.0_f32; n];
    if overlap > 0 {
        let ov = overlap.min(n / 2);
        let pi = std::f64::consts::PI;
        for i in 0..ov {
            let val = (0.5 * (1.0 - (pi * (i as f64 + 0.5) / ov as f64).cos())).max(1e-3) as f32;
            w[i] = val;
            w[n - 1 - i] = val;
        }
    }
    w
}

pub struct OlaDeconvParams {
    pub classic_rl: bool,
    pub target_c: f64,
    pub fwhm_floor: f64,
    pub tile: usize,
    pub overlap: usize,
    pub pad: usize,
    pub iters_per_ch: [usize; 3],
    pub reg_lambda: f64,
    pub stop_criterion: f64,
    pub snr_gate_lo: f64,
    pub snr_gate_hi: f64,
    pub snr_dilate_ksize: usize,
    pub snr_blur_sigma: f64,
    pub sat_frac_ref: f64,
    pub bright_damp: bool,
    pub wavelet_grain_snr_hi: f64,
    pub wavelet_grain_ksize: usize,
    pub wavelet_grain_sigma: f64,
    pub is_stars_only: bool,
}

pub struct OlaDeconvResult {
    pub out_hwc: Vec<f32>,
    pub n_tiles: usize,
    pub mean_iters: f64,
    pub sky_bg_s: f64,
    pub ola_s: f64,
    pub sig_sky: [f32; 3],
    pub target_fwhm: f64,
}

#[inline]
fn pad_edge_f32(src: &[f32], h: usize, w: usize, pad: usize) -> Vec<f32> {
    let nh = h + 2 * pad;
    let nw = w + 2 * pad;
    let mut out = vec![0.0_f32; nh * nw];
    for r in 0..nh {
        let sr = (r as isize - pad as isize).clamp(0, (h - 1) as isize) as usize;
        for c in 0..nw {
            let sc = (c as isize - pad as isize).clamp(0, (w - 1) as isize) as usize;
            out[r * nw + c] = src[sr * w + sc];
        }
    }
    out
}

pub fn deconvolve_spatial_ola_core(
    hwc: &[f32],
    h: usize,
    w: usize,
    psf_lum: &SpatialPsfFieldData,
    psf_rgb: Option<&[SpatialPsfFieldData; 3]>,
    protect_mask_2d: Option<&[f32]>,
    sky_bg_override: Option<&[f32]>,
    sig_sky_override: Option<[f32; 3]>,
    params: &OlaDeconvParams,
) -> OlaDeconvResult {
    let npix = h * w;
    let mut fin = vec![false; npix];
    for i in 0..npix {
        fin[i] = hwc[i * 3].is_finite() && hwc[i * 3 + 1].is_finite() && hwc[i * 3 + 2].is_finite();
    }

    let t_bg0 = std::time::Instant::now();
    let (sky_2d, sig_sky) = match (sky_bg_override, sig_sky_override) {
        (Some(sb), Some(ss)) => (sb.to_vec(), ss),
        _ if params.is_stars_only => {
            let (_, ss) = estimate_sky_and_noise_core(hwc, &fin, h, w);
            (vec![0.0_f32; npix * 3], ss)
        }
        _ => estimate_sky_and_noise_core(hwc, &fin, h, w),
    };
    let sky_bg_s = t_bg0.elapsed().as_secs_f64();

    let mut g_fill = vec![0.0_f32; npix * 3];
    let mut rel = vec![0.0_f32; npix * 3];
    let mut y_zero_ch = [vec![0.0_f32; npix], vec![0.0_f32; npix], vec![0.0_f32; npix]];
    let mut max_gfill = 0.0_f32;
    let mut max_each_px = vec![0.0_f32; npix];
    for i in 0..npix {
        let mut pmax = f32::NEG_INFINITY;
        for c in 0..3 {
            let v = if fin[i] { hwc[i * 3 + c] } else { sky_2d[i * 3 + c] };
            g_fill[i * 3 + c] = v;
            let rv = v - sky_2d[i * 3 + c];
            rel[i * 3 + c] = rv;
            y_zero_ch[c][i] = rv.max(0.0);
            if v > max_gfill {
                max_gfill = v;
            }
            if v > pmax {
                pmax = v;
            }
        }
        max_each_px[i] = pmax;
    }

    let sat_ref = if max_gfill > 100.0 {
        if max_gfill >= 40000.0 {
            0.95 * (max_gfill as f64)
        } else {
            65535.0
        }
    } else {
        let mut vals = Vec::with_capacity((h / 2 + 1) * (w / 2 + 1) * 3);
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                let i = y * w + x;
                for c in 0..3 {
                    vals.push(g_fill[i * 3 + c] as f64);
                }
            }
        }
        percentile_linear_f64(&mut vals, 99.999).max(1.0)
    };
    let sat_lim = (params.sat_frac_ref * sat_ref) as f32;
    let sat_2d: Vec<bool> = max_each_px.iter().map(|&v| v >= sat_lim).collect();
    let any_sat = sat_2d.iter().any(|&b| b);

    let (sat_dil, alpha_sat) = if any_sat {
        let sd = dilate_box_bool_2d(&sat_2d, h, w, 2);
        let s_f32: Vec<f32> = sat_2d.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        let s_halo = dilate_ellipse_2d(&s_f32, h, w, 17);
        let a_sat = gaussian_blur_2d_rep(&s_halo, h, w, 21, 4.5);
        (sd, Some(a_sat))
    } else {
        (sat_2d, None)
    };

    let valid_w_full: Vec<f32> = (0..npix)
        .map(|i| if sat_dil[i] || !fin[i] { 0.0 } else { 1.0 })
        .collect();

    let sig_lum = (0.2126 * sig_sky[0] as f64 + 0.7152 * sig_sky[1] as f64 + 0.0722 * sig_sky[2] as f64) as f32;
    let rel_lum: Vec<f32> = (0..npix)
        .map(|i| 0.2126 * y_zero_ch[0][i] + 0.7152 * y_zero_ch[1][i] + 0.0722 * y_zero_ch[2][i])
        .collect();

    let dk = (params.snr_dilate_ksize | 1).max(3);
    let mut w_sig_3_ch = [vec![0.0_f32; npix], vec![0.0_f32; npix], vec![0.0_f32; npix]];
    for c in 0..3 {
        let sm0 = gaussian_blur_2d_rep(&y_zero_ch[c], h, w, 5, 1.0);
        let sm1 = dilate_ellipse_2d(&sm0, h, w, dk);
        let sm2 = gaussian_blur_2d_rep(&sm1, h, w, dk, params.snr_blur_sigma);
        let lo_c = (params.snr_gate_lo as f32) * sig_sky[c];
        let hi_c = (params.snr_gate_hi as f32) * sig_sky[c];
        let span_c = (hi_c - lo_c).max(1e-6);
        for i in 0..npix {
            let t = ((sm2[i] - lo_c) / span_c).clamp(0.0, 1.0);
            w_sig_3_ch[c][i] = t * t * (3.0 - 2.0 * t);
        }
    }

    let mut sm_lum_act = vec![false; npix];
    for i in 0..npix {
        let mv = w_sig_3_ch[0][i].max(w_sig_3_ch[1][i]).max(w_sig_3_ch[2][i]);
        let mut atten = 1.0_f32;
        if let Some(ref asat) = alpha_sat {
            atten *= 1.0 - asat[i].clamp(0.0, 1.0);
        }
        if let Some(pm) = protect_mask_2d {
            atten *= 1.0 - pm[i].clamp(0.0, 1.0);
        }
        w_sig_3_ch[0][i] *= atten;
        w_sig_3_ch[1][i] *= atten;
        w_sig_3_ch[2][i] *= atten;
        sm_lum_act[i] = mv > 0.25;
    }

    let tile = params.tile.min(h).min(w);
    let ov = params.overlap.min(tile / 3);
    let pad = params.pad;
    let ext_h = h + 2 * pad;
    let ext_w = w + 2 * pad;

    let (sb_ext, step_ext) = if params.bright_damp {
        let damp_src = if params.is_stars_only {
            rel_lum.clone()
        } else {
            let bg_lp = gaussian_blur_2d_rep(&rel_lum, h, w, 31, 6.5);
            rel_lum
                .iter()
                .zip(bg_lp.iter())
                .map(|(&v, &b)| (v - b).max(0.0))
                .collect()
        };
        let sm_d = dilate_ellipse_2d(&damp_src, h, w, 15);
        let sm_b = gaussian_blur_2d_rep(&sm_d, h, w, 15, 3.0);
        let lo_b = 100.0 * sig_lum;
        let den_b = (800.0 * sig_lum).max(1.0);
        let mut sb_full = vec![0.0_f32; npix];
        let mut step_full = vec![0.0_f32; npix];
        for i in 0..npix {
            let fb = ((sm_b[i] - lo_b) / den_b).clamp(0.0, 1.0);
            let sbv = fb * fb * (3.0 - 2.0 * fb);
            sb_full[i] = sbv;
            step_full[i] = 1.0 - 0.78 * sbv;
        }
        (
            Some(pad_edge_f32(&sb_full, h, w, pad)),
            Some(pad_edge_f32(&step_full, h, w, pad)),
        )
    } else {
        (None, None)
    };

    let ys = tile_starts(h, tile, ov);
    let xs = tile_starts(w, tile, ov);
    let wy = raised_cosine_1d(tile, ov);
    let wx = raised_cosine_1d(tile, ov);
    let mut win2d = vec![0.0_f32; tile * tile];
    for r in 0..tile {
        for c in 0..tile {
            win2d[r * tile + c] = wy[r] * wx[c];
        }
    }

    let mut y_ext = vec![0.0_f32; ext_h * ext_w * 3];
    let mut vw_ext = vec![0.0_f32; ext_h * ext_w];
    let mut wsig_ext = vec![false; ext_h * ext_w];
    for r in 0..ext_h {
        let sr = (r as isize - pad as isize).clamp(0, (h - 1) as isize) as usize;
        for c in 0..ext_w {
            let sc = (c as isize - pad as isize).clamp(0, (w - 1) as isize) as usize;
            let s_idx = sr * w + sc;
            let d_idx = r * ext_w + c;
            vw_ext[d_idx] = valid_w_full[s_idx];
            wsig_ext[d_idx] = sm_lum_act[s_idx];
            y_ext[d_idx * 3] = y_zero_ch[0][s_idx];
            y_ext[d_idx * 3 + 1] = y_zero_ch[1][s_idx];
            y_ext[d_idx * 3 + 2] = y_zero_ch[2][s_idx];
        }
    }

    let ref_fld = psf_rgb.map(|r| &r[1]).unwrap_or(psf_lum);
    let shared_tgt_fwhm = params.fwhm_floor.max(params.target_c * ref_fld.fwhm_center);

    let coords: Vec<(usize, usize)> = ys
        .iter()
        .flat_map(|&y0| xs.iter().map(move |&x0| (y0, x0)))
        .collect();
    let n_tiles = coords.len();

    let t_ola0 = std::time::Instant::now();
    let hp = tile + 2 * pad;
    let wp = tile + 2 * pad;

    let ola_threads = std::env::var("ASTROSTACK_AP41_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(8, |n| n.get().clamp(1, 8))
        });
    static OLA_POOL_CACHE: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let pool = {
        let map = OLA_POOL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        guard.entry(ola_threads).or_insert_with(|| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(ola_threads)
                    .build()
                    .unwrap_or_else(|_| rayon::ThreadPoolBuilder::new().build().expect("default rayon pool")),
            )
        }).clone()
    };

    type TileOut = (usize, usize, Option<(Vec<f32>, usize)>);
    let tile_results: Vec<TileOut> = pool.install(|| {
        coords
            .into_par_iter()
            .map(|(y0, x0)| {
            let mut has_act = false;
            for r in 0..hp {
                let row = &wsig_ext[(y0 + r) * ext_w + x0..(y0 + r) * ext_w + x0 + wp];
                if row.iter().any(|&b| b) {
                    has_act = true;
                    break;
                }
            }
            if !has_act {
                return (y0, x0, None);
            }

            let cx = x0 as f64 + 0.5 * (tile as f64);
            let cy = y0 as f64 + 0.5 * (tile as f64);
            let (k0, k1, k2) = match psf_rgb {
                None => {
                    let k = build_tile_kernel_core(
                        psf_lum,
                        cx,
                        cy,
                        params.classic_rl,
                        params.target_c,
                        params.fwhm_floor,
                        Some(shared_tgt_fwhm),
                    );
                    (k.clone(), k.clone(), k)
                }
                Some(flds) => (
                    build_tile_kernel_core(&flds[0], cx, cy, params.classic_rl, params.target_c, params.fwhm_floor, Some(shared_tgt_fwhm)),
                    build_tile_kernel_core(&flds[1], cx, cy, params.classic_rl, params.target_c, params.fwhm_floor, Some(shared_tgt_fwhm)),
                    build_tile_kernel_core(&flds[2], cx, cy, params.classic_rl, params.target_c, params.fwhm_floor, Some(shared_tgt_fwhm)),
                ),
            };
            let k_refs = [
                (k0.0.as_slice(), k0.1),
                (k1.0.as_slice(), k1.1),
                (k2.0.as_slice(), k2.1),
            ];

            let mut p_in3 = vec![0.0_f32; hp * wp * 3];
            let mut vw_p = vec![0.0_f32; hp * wp];
            let mut act_p = vec![false; hp * wp];
            let mut p_step = step_ext.as_ref().map(|_| vec![0.0_f32; hp * wp]);
            let mut p_sb = sb_ext.as_ref().map(|_| vec![0.0_f32; hp * wp]);

            for r in 0..hp {
                let s_off = (y0 + r) * ext_w + x0;
                let d_off = r * wp;
                vw_p[d_off..d_off + wp].copy_from_slice(&vw_ext[s_off..s_off + wp]);
                act_p[d_off..d_off + wp].copy_from_slice(&wsig_ext[s_off..s_off + wp]);
                p_in3[d_off * 3..(d_off + wp) * 3].copy_from_slice(&y_ext[s_off * 3..(s_off + wp) * 3]);
                if let (Some(se), Some(ps)) = (step_ext.as_ref(), p_step.as_mut()) {
                    ps[d_off..d_off + wp].copy_from_slice(&se[s_off..s_off + wp]);
                }
                if let (Some(sb), Some(psb)) = (sb_ext.as_ref(), p_sb.as_mut()) {
                    psb[d_off..d_off + wp].copy_from_slice(&sb[s_off..s_off + wp]);
                }
            }

            let (p_dec3, used) = rl_patch_weighted_3ch_core(
                &p_in3,
                &vw_p,
                hp,
                wp,
                &k_refs,
                params.iters_per_ch,
                params.reg_lambda,
                params.stop_criterion,
                Some(&act_p),
                p_step.as_deref(),
                p_sb.as_deref(),
            );
            let mut crop3 = vec![0.0_f32; tile * tile * 3];
            for r in 0..tile {
                let s_off = (r + pad) * wp + pad;
                let d_off = r * tile;
                crop3[d_off * 3..(d_off + tile) * 3].copy_from_slice(&p_dec3[s_off * 3..(s_off + tile) * 3]);
            }
            (y0, x0, Some((crop3, used)))
            })
            .collect()
    });
    let ola_s = t_ola0.elapsed().as_secs_f64();

    let mut accum = vec![0.0_f32; npix * 3];
    let mut w_sum = vec![0.0_f32; npix];
    let mut iter_sum = 0_usize;
    let mut iter_cnt = 0_usize;

    for (y0, x0, res_opt) in tile_results {
        match res_opt {
            None => {
                for r in 0..tile {
                    for c in 0..tile {
                        let wyx = win2d[r * tile + c];
                        let gi = (y0 + r) * w + (x0 + c);
                        accum[gi * 3] += y_zero_ch[0][gi] * wyx;
                        accum[gi * 3 + 1] += y_zero_ch[1][gi] * wyx;
                        accum[gi * 3 + 2] += y_zero_ch[2][gi] * wyx;
                        w_sum[gi] += wyx;
                    }
                }
            }
            Some((crop3, used)) => {
                iter_sum += used;
                iter_cnt += 1;
                for r in 0..tile {
                    for c in 0..tile {
                        let ti = r * tile + c;
                        let wyx = win2d[ti];
                        let gi = (y0 + r) * w + (x0 + c);
                        accum[gi * 3] += crop3[ti * 3] * wyx;
                        accum[gi * 3 + 1] += crop3[ti * 3 + 1] * wyx;
                        accum[gi * 3 + 2] += crop3[ti * 3 + 2] * wyx;
                        w_sum[gi] += wyx;
                    }
                }
            }
        }
    }

    let mut delta_ch = [vec![0.0_f32; npix], vec![0.0_f32; npix], vec![0.0_f32; npix]];
    for i in 0..npix {
        let ws = w_sum[i].max(1e-6);
        for c in 0..3 {
            delta_ch[c][i] = (accum[i * 3 + c] / ws) - rel[i * 3 + c];
        }
    }

    if params.wavelet_grain_snr_hi > params.snr_gate_hi {
        let gk = (params.wavelet_grain_ksize | 1).max(3);
        let sm_raw = gaussian_blur_2d_rep(&rel_lum, h, w, 5, 1.0);
        let g_lo = (params.snr_gate_hi as f32) * sig_lum;
        let g_hi = (params.wavelet_grain_snr_hi as f32) * sig_lum;
        let g_span = (g_hi - g_lo).max(1e-6);
        let mut w_d1 = vec![0.0_f32; npix];
        for i in 0..npix {
            let tg = ((sm_raw[i] - g_lo) / g_span).clamp(0.0, 1.0);
            w_d1[i] = tg * tg * (3.0 - 2.0 * tg);
        }
        for d_ch in &mut delta_ch {
            let d_sm = gaussian_blur_2d_rep(d_ch, h, w, gk, params.wavelet_grain_sigma);
            for i in 0..npix {
                let d1 = d_ch[i] - d_sm[i];
                d_ch[i] = d_sm[i] + w_d1[i] * d1;
            }
        }
    }

    let mut out_hwc = vec![0.0_f32; npix * 3];
    let hi_shoulder = max_gfill > 100.0;
    for i in 0..npix {
        if !fin[i] {
            out_hwc[i * 3] = f32::NAN;
            out_hwc[i * 3 + 1] = f32::NAN;
            out_hwc[i * 3 + 2] = f32::NAN;
            continue;
        }
        let a_s = alpha_sat.as_ref().map(|a| a[i]).unwrap_or(0.0);
        for c in 0..3 {
            let blended = rel[i * 3 + c] + w_sig_3_ch[c][i] * delta_ch[c][i];
            let mut val = sky_2d[i * 3 + c] + blended;
            if a_s > 0.0 {
                val = a_s * g_fill[i * 3 + c] + (1.0 - a_s) * val;
            }
            if hi_shoulder && val > 55000.0 {
                val = 55000.0 + 9500.0 * ((val - 55000.0) / 9500.0).tanh();
            }
            out_hwc[i * 3 + c] = val;
        }
    }

    OlaDeconvResult {
        out_hwc,
        n_tiles,
        mean_iters: if iter_cnt > 0 { iter_sum as f64 / iter_cnt as f64 } else { 0.0 },
        sky_bg_s,
        ola_s,
        sig_sky,
        target_fwhm: shared_tgt_fwhm,
    }
}

// ── PyO3 Wrappers ────────────────────────────────────────────────────────────

#[cfg(feature = "python-module")]
fn field_to_pydict(py: Python<'_>, fld: &SpatialPsfFieldData) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("width", fld.width)?;
    d.set_item("height", fld.height)?;
    d.set_item("beta_med", fld.beta_med)?;
    d.set_item("coef_fwhm", fld.coef_fwhm.to_vec())?;
    d.set_item("coef_e1", fld.coef_e1.to_vec())?;
    d.set_item("coef_e2", fld.coef_e2.to_vec())?;
    d.set_item("fwhm_center", fld.fwhm_center)?;
    d.set_item("fwhm_corners_mean", fld.fwhm_corners_mean)?;
    d.set_item("ab_corners_mean", fld.ab_corners_mean)?;
    d.set_item("cell_counts", fld.cell_counts.to_vec())?;
    d.set_item("fallback_mode", &fld.fallback_mode)?;
    d.set_item("median_r2", fld.median_r2)?;
    d.set_item("fwhm_bounds", fld.fwhm_bounds.to_vec())?;

    let slist = PyList::empty(py);
    for s in &fld.samples {
        slist.append((
            (s.x, s.y, s.u, s.v),
            (s.cell.0, s.cell.1),
            (s.fwhm_iso, s.beta, s.ab, s.theta_rad, s.e1, s.e2, s.r2, s.snr),
        ))?;
    }
    d.set_item("samples", slist)?;
    Ok(d.unbind())
}

#[cfg(feature = "python-module")]
fn field_from_pydict(obj: &Bound<'_, PyAny>) -> PyResult<SpatialPsfFieldData> {
    let cf: Vec<f64> = obj.getattr("coef_fwhm")?.extract()?;
    let ce1: Vec<f64> = obj.getattr("coef_e1")?.extract()?;
    let ce2: Vec<f64> = obj.getattr("coef_e2")?.extract()?;
    let fb: Vec<f64> = obj.getattr("fwhm_bounds")?.extract()?;
    if cf.len() != 6 || ce1.len() != 6 || ce2.len() != 6 || fb.len() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err("Invalid SpatialPSFField coefficients"));
    }
    let mut coef_fwhm = [0.0_f64; 6];
    let mut coef_e1 = [0.0_f64; 6];
    let mut coef_e2 = [0.0_f64; 6];
    coef_fwhm.copy_from_slice(&cf);
    coef_e1.copy_from_slice(&ce1);
    coef_e2.copy_from_slice(&ce2);
    Ok(SpatialPsfFieldData {
        width: obj.getattr("width")?.extract()?,
        height: obj.getattr("height")?.extract()?,
        beta_med: obj.getattr("beta_med")?.extract()?,
        coef_fwhm,
        coef_e1,
        coef_e2,
        fwhm_center: obj.getattr("fwhm_center")?.extract()?,
        fwhm_corners_mean: obj.getattr("fwhm_corners_mean")?.extract()?,
        ab_corners_mean: obj.getattr("ab_corners_mean")?.extract()?,
        cell_counts: [0; 9],
        samples: Vec::new(),
        fallback_mode: obj.getattr("fallback_mode")?.extract()?,
        median_r2: obj.getattr("median_r2")?.extract()?,
        fwhm_bounds: [fb[0], fb[1]],
    })
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(
    name = "estimate_psf_grid",
    signature = (image, *, max_per_cell=30, rgb_max_per_cell=12, beta_max=10.0, ridge_lambda=1e-2, sat_ref=None, drop_cells=None)
)]
fn estimate_psf_grid_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, f32>,
    max_per_cell: usize,
    rgb_max_per_cell: usize,
    beta_max: f64,
    ridge_lambda: f64,
    sat_ref: Option<f64>,
    drop_cells: Option<Vec<(usize, usize)>>,
) -> PyResult<Py<PyAny>> {
    let arr = image.as_array();
    let shape = arr.shape();
    let mut drop_mask = [false; 9];
    if let Some(dcs) = drop_cells {
        for (r, c) in dcs {
            if r < 3 && c < 3 {
                drop_mask[r * 3 + c] = true;
            }
        }
    }

    if shape.len() == 2 {
        let (h, w) = (shape[0], shape[1]);
        let flat: std::borrow::Cow<'_, [f32]> = match arr.as_slice() {
            Some(s) => std::borrow::Cow::Borrowed(s),
            None => std::borrow::Cow::Owned(arr.iter().copied().collect()),
        };
        let s = flat.as_ref();
        let lum_fld = py.detach(|| {
            let plane: Vec<f64> = s.iter().map(|&v| v as f64).collect();
            let fin: Vec<bool> = s.iter().map(|v| v.is_finite()).collect();
            estimate_spatial_psf_field_core(
                &plane,
                &fin,
                h,
                w,
                sat_ref,
                max_per_cell,
                beta_max,
                ridge_lambda,
                drop_mask,
            )
        });
        let out = PyDict::new(py);
        out.set_item("lum", field_to_pydict(py, &lum_fld)?)?;
        return Ok(out.into_any().unbind());
    }

    if shape.len() == 3 && shape[2] == 3 {
        let (h, w) = (shape[0], shape[1]);
        let flat: std::borrow::Cow<'_, [f32]> = match arr.as_slice() {
            Some(s) => std::borrow::Cow::Borrowed(s),
            None => std::borrow::Cow::Owned(arr.iter().copied().collect()),
        };
        let s = flat.as_ref();
        let (lum_fld, rgb_flds) = py.detach(|| {
            estimate_rgb_psf_fields_core(
                s,
                h,
                w,
                sat_ref,
                max_per_cell,
                rgb_max_per_cell,
                beta_max,
                ridge_lambda,
            )
        });
        let out = PyDict::new(py);
        out.set_item("lum", field_to_pydict(py, &lum_fld)?)?;
        let rgb_list = PyList::empty(py);
        for rf in &rgb_flds {
            rgb_list.append(field_to_pydict(py, rf)?)?;
        }
        out.set_item("rgb", rgb_list)?;
        return Ok(out.into_any().unbind());
    }

    Err(pyo3::exceptions::PyValueError::new_err(
        "estimate_psf_grid expects (H, W) or (H, W, 3) float32 array",
    ))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(
    name = "deconvolve_spatial_ola",
    signature = (
        image,
        psf_lum,
        *,
        psf_rgb=None,
        classic_rl=false,
        target_c=0.80,
        fwhm_floor=2.02,
        tile=384,
        overlap=48,
        pad=24,
        iters_per_ch=(14, 14, 14),
        reg_lambda=0.00125,
        stop_criterion=0.0005,
        snr_gate_lo=1.8,
        snr_gate_hi=4.5,
        snr_dilate_ksize=11,
        snr_blur_sigma=2.3,
        sat_frac_ref=0.85,
        bright_damp=true,
        wavelet_grain_snr_hi=14.0,
        wavelet_grain_ksize=3,
        wavelet_grain_sigma=0.85,
        is_stars_only=false,
        protect_mask_2d=None,
        sky_bg_override=None,
        sig_sky_override=None
    )
)]
fn deconvolve_spatial_ola_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, f32>,
    psf_lum: Bound<'_, PyAny>,
    psf_rgb: Option<Vec<Bound<'_, PyAny>>>,
    classic_rl: bool,
    target_c: f64,
    fwhm_floor: f64,
    tile: usize,
    overlap: usize,
    pad: usize,
    iters_per_ch: (usize, usize, usize),
    reg_lambda: f64,
    stop_criterion: f64,
    snr_gate_lo: f64,
    snr_gate_hi: f64,
    snr_dilate_ksize: usize,
    snr_blur_sigma: f64,
    sat_frac_ref: f64,
    bright_damp: bool,
    wavelet_grain_snr_hi: f64,
    wavelet_grain_ksize: usize,
    wavelet_grain_sigma: f64,
    is_stars_only: bool,
    protect_mask_2d: Option<PyReadonlyArray2<'py, f32>>,
    sky_bg_override: Option<PyReadonlyArray3<'py, f32>>,
    sig_sky_override: Option<[f32; 3]>,
) -> PyResult<(Py<PyArray3<f32>>, Py<PyAny>)> {
    let view = image.as_array();
    let (h, w, ch) = view.dim();
    if ch != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("image must have shape (H, W, 3)"));
    }
    let lum_data = field_from_pydict(&psf_lum)?;
    let rgb_data: Option<[SpatialPsfFieldData; 3]> = match psf_rgb {
        Some(v) if v.len() == 3 => {
            Some([field_from_pydict(&v[0])?, field_from_pydict(&v[1])?, field_from_pydict(&v[2])?])
        }
        Some(_) => return Err(pyo3::exceptions::PyValueError::new_err("psf_rgb must have 3 fields")),
        None => None,
    };

    let hwc_cow: std::borrow::Cow<'_, [f32]> = match view.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(view.iter().copied().collect()),
    };
    let prot_vec: Option<Vec<f32>> = protect_mask_2d.map(|p| p.as_array().iter().copied().collect());
    let sky_vec: Option<Vec<f32>> = sky_bg_override.map(|s| s.as_array().iter().copied().collect());

    let params = OlaDeconvParams {
        classic_rl,
        target_c,
        fwhm_floor,
        tile,
        overlap,
        pad,
        iters_per_ch: [iters_per_ch.0, iters_per_ch.1, iters_per_ch.2],
        reg_lambda,
        stop_criterion,
        snr_gate_lo,
        snr_gate_hi,
        snr_dilate_ksize,
        snr_blur_sigma,
        sat_frac_ref,
        bright_damp,
        wavelet_grain_snr_hi,
        wavelet_grain_ksize,
        wavelet_grain_sigma,
        is_stars_only,
    };

    let res = py.detach(|| {
        deconvolve_spatial_ola_core(
            hwc_cow.as_ref(),
            h,
            w,
            &lum_data,
            rgb_data.as_ref(),
            prot_vec.as_deref(),
            sky_vec.as_deref(),
            sig_sky_override,
            &params,
        )
    });

    let arr3 = Array3::from_shape_vec((h, w, 3), res.out_hwc)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let info = PyDict::new(py);
    info.set_item("n_tiles", res.n_tiles)?;
    info.set_item("mean_iters", res.mean_iters)?;
    info.set_item("sky_bg_s", (res.sky_bg_s * 10000.0).round() / 10000.0)?;
    info.set_item("ola_s", (res.ola_s * 10000.0).round() / 10000.0)?;
    info.set_item("sig_sky", res.sig_sky.to_vec())?;
    info.set_item("target_fwhm", (res.target_fwhm * 1000.0).round() / 1000.0)?;
    Ok((arr3.into_pyarray(py).unbind(), info.into_any().unbind()))
}

#[cfg(feature = "python-module")]
pub fn register_deconv_submodule(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "deconv")?;
    sub.add_function(wrap_pyfunction!(estimate_psf_grid_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(deconvolve_spatial_ola_rs, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rfft2_irfft2_roundtrip_even_and_odd_h() {
        for &(h, w) in &[(16, 20), (15, 24)] {
            let plan = Rfft2Plan::new(h, w);
            let mut input = vec![0.0_f32; h * w];
            for i in 0..(h * w) {
                input[i] = ((i * 37 % 97) as f32) * 0.03 - 1.1;
            }
            let mut spec = Vec::new();
            let mut recon = Vec::new();
            plan.rfft2(&input, &mut spec);
            plan.irfft2(&spec, &mut recon);
            let max_err = input
                .iter()
                .zip(recon.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_err < 1e-5, "max_err={} for ({},{})", max_err, h, w);
        }
    }

    #[test]
    fn test_moffat_fit_and_psf_field_recovery() {
        let (h, w) = (256_usize, 256_usize);
        let mut hwc = vec![1200.0_f32; h * w * 3];
        let fin = vec![true; h * w];
        // Plant isolated Gaussian/Moffat stars across 3x3 cells (beta=4.5, fwhm=3.2)
        let fwhm_true = 3.2_f64;
        let beta_true = 4.5_f64;
        let alpha = fwhm_true / (2.0 * (2.0_f64.powf(1.0 / beta_true) - 1.0).sqrt());
        for gy in [42_isize, 128, 214] {
            for gx in [42_isize, 128, 214] {
                for y in (gy - 12)..=(gy + 12) {
                    for x in (gx - 12)..=(gx + 12) {
                        let dx = (x - gx) as f64;
                        let dy = (y - gy) as f64;
                        let r2 = dx * dx + dy * dy;
                        let val = 8000.0 * (1.0 + r2 / (alpha * alpha)).powf(-beta_true);
                        let i = (y as usize) * w + (x as usize);
                        hwc[i * 3] += val as f32;
                        hwc[i * 3 + 1] += val as f32;
                        hwc[i * 3 + 2] += val as f32;
                    }
                }
            }
        }
        let lum: Vec<f64> = (0..h * w).map(|i| hwc[i * 3] as f64).collect();
        let fld = estimate_spatial_psf_field_core(&lum, &fin, h, w, Some(65535.0), 30, 10.0, 1e-2, [false; 9]);
        assert_eq!(fld.samples.len(), 9);
        assert!((fld.fwhm_center - fwhm_true).abs() < 0.08, "got {}", fld.fwhm_center);
        assert!((fld.beta_med - beta_true).abs() < 0.25, "got {}", fld.beta_med);
    }

    #[test]
    fn test_ola_nan_and_nyquist_preserve() {
        let (h, w) = (128_usize, 128_usize);
        let mut hwc = vec![500.0_f32; h * w * 3];
        for y in 40..88 {
            for x in 40..88 {
                let r2 = ((y as f64 - 64.0).powi(2) + (x as f64 - 64.0).powi(2)) / (2.0 * 1.45 * 1.45);
                let v = 9000.0 * (-r2).exp() as f32;
                let idx = (y * w + x) * 3;
                hwc[idx] += v;
                hwc[idx + 1] += v;
                hwc[idx + 2] += v;
            }
        }
        // NaN corner
        for y in 0..4 {
            for x in 0..4 {
                hwc[(y * w + x) * 3] = f32::NAN;
            }
        }
        let fld = SpatialPsfFieldData {
            width: w,
            height: h,
            beta_med: 5.0,
            coef_fwhm: [3.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            coef_e1: [0.0; 6],
            coef_e2: [0.0; 6],
            fwhm_center: 3.2,
            fwhm_corners_mean: 3.2,
            ab_corners_mean: 1.0,
            cell_counts: [5; 9],
            samples: Vec::new(),
            fallback_mode: "poly2_full".to_string(),
            median_r2: 0.99,
            fwhm_bounds: [1.4, 14.0],
        };
        let params = OlaDeconvParams {
            classic_rl: false,
            target_c: 0.80,
            fwhm_floor: 2.02,
            tile: 64,
            overlap: 16,
            pad: 12,
            iters_per_ch: [10, 10, 10],
            reg_lambda: 1.0 / 900.0,
            stop_criterion: 0.0005,
            snr_gate_lo: 1.8,
            snr_gate_hi: 4.5,
            snr_dilate_ksize: 11,
            snr_blur_sigma: 2.3,
            sat_frac_ref: 0.85,
            bright_damp: true,
            wavelet_grain_snr_hi: 14.0,
            wavelet_grain_ksize: 3,
            wavelet_grain_sigma: 0.85,
            is_stars_only: false,
        };
        let res = deconvolve_spatial_ola_core(&hwc, h, w, &fld, None, None, None, None, &params);
        assert!(res.out_hwc[0].is_nan());
        assert!(res.out_hwc[(64 * w + 64) * 3].is_finite());
        assert!(res.out_hwc[(64 * w + 64) * 3] > 9000.0);
    }
}
