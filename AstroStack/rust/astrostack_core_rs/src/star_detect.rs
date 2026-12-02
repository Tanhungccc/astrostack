//! AP-37 / Rank 1b: GIL-free LoG star detection + background + P25 linear centroid polish.
//!
//! Mirrors `astrostack.quality.star_detection` (`estimate_background` coarse=True,
//! `detect_stars_log`, `refine_centroid`, `detect_and_refine_stars`) bit-closely,
//! operating zero-copy on host `f32`/`f64` 2D arrays via `py.detach`.

#![deny(unsafe_code)]

use std::collections::{HashMap, VecDeque};

#[cfg(feature = "python-module")]
use numpy::PyReadonlyArray2;
#[cfg(feature = "python-module")]
use pyo3::prelude::*;
#[cfg(feature = "python-module")]
use pyo3::types::{PyDict, PyList};

/// Exact NumPy `np.percentile(..., q, method="linear")` via O(n) quickselect.
/// Computes linear interpolation at `v = (q / 100.0) * (n - 1)`.
pub fn percentile_linear_f64(vals: &mut [f64], q: f64) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return vals[0];
    }
    let pos = (q.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    vals.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let v_lo = vals[lo];
    if hi == lo {
        return v_lo;
    }
    let frac = pos - (lo as f64);
    let mut v_hi = f64::INFINITY;
    for &v in &vals[(lo + 1)..] {
        if v.total_cmp(&v_hi).is_lt() {
            v_hi = v;
        }
    }
    v_lo + frac * (v_hi - v_lo)
}

/// Exact NumPy `np.median` (`(lo + hi) * 0.5` on even length) via quickselect.
#[inline]
fn median_exact_f64(vals: &mut [f64]) -> f64 {
    percentile_linear_f64(vals, 50.0)
}

/// SciPy `mode='reflect'` (`d c b a | a b c d | d c b a`) index wrapping.
#[inline]
fn scipy_reflect_idx(mut idx: isize, len: usize) -> usize {
    debug_assert!(len > 0);
    let n = len as isize;
    while idx < 0 || idx >= n {
        if idx < 0 {
            idx = -1 - idx;
        }
        if idx >= n {
            idx = 2 * n - 1 - idx;
        }
    }
    idx as usize
}

/// Exact SciPy `ndimage.median_filter(small, size=k_small, mode='reflect')`.
/// Uses stack `select_nth_unstable_by` on interior slices to avoid heap/memmove overhead.
pub fn median_filter_reflect_f64(src: &[f64], h: usize, w: usize, size: usize) -> Vec<f64> {
    if h == 0 || w == 0 || size <= 1 {
        return src.to_vec();
    }
    let left_r = size / 2;
    let right_r = size - 1 - left_r; // e.g. size=10 -> left=5, right=4; size=9 -> 4, 4
    let win_len = size * size;
    let rank_idx = win_len / 2;

    let mut out = vec![0.0_f64; h * w];
    let mut stack_buf = [0.0_f64; 256];
    let mut heap_buf: Vec<f64> = if win_len > 256 { vec![0.0_f64; win_len] } else { Vec::new() };
    let interior_x_start = left_r.min(w);
    let interior_x_end = w.saturating_sub(right_r).max(interior_x_start);

    for y in 0..h {
        let interior_y = y >= left_r && y + right_r < h;
        let mut row_lut = [0_usize; 32];
        let use_lut = size <= 32;
        if use_lut {
            for (k, slot) in row_lut[..size].iter_mut().enumerate() {
                *slot = scipy_reflect_idx(y as isize - (left_r as isize) + (k as isize), h);
            }
        }

        let buf: &mut [f64] = if win_len <= 256 {
            &mut stack_buf[..win_len]
        } else {
            &mut heap_buf[..win_len]
        };

        if interior_y && use_lut && interior_x_start < interior_x_end {
            for x in 0..interior_x_start {
                let mut idx = 0;
                for &ry in &row_lut[..size] {
                    let row = &src[ry * w..(ry + 1) * w];
                    for dx in 0..size {
                        let rx = scipy_reflect_idx(x as isize - (left_r as isize) + (dx as isize), w);
                        buf[idx] = row[rx];
                        idx += 1;
                    }
                }
                buf.select_nth_unstable_by(rank_idx, |a, b| a.total_cmp(b));
                out[y * w + x] = buf[rank_idx];
            }
            let y0 = y - left_r;
            for x in interior_x_start..interior_x_end {
                let x0 = x - left_r;
                let mut off = 0;
                for dy in 0..size {
                    let r_start = (y0 + dy) * w + x0;
                    buf[off..off + size].copy_from_slice(&src[r_start..r_start + size]);
                    off += size;
                }
                buf.select_nth_unstable_by(rank_idx, |a, b| a.total_cmp(b));
                out[y * w + x] = buf[rank_idx];
            }
            for x in interior_x_end..w {
                let mut idx = 0;
                for &ry in &row_lut[..size] {
                    let row = &src[ry * w..(ry + 1) * w];
                    for dx in 0..size {
                        let rx = scipy_reflect_idx(x as isize - (left_r as isize) + (dx as isize), w);
                        buf[idx] = row[rx];
                        idx += 1;
                    }
                }
                buf.select_nth_unstable_by(rank_idx, |a, b| a.total_cmp(b));
                out[y * w + x] = buf[rank_idx];
            }
        } else {
            for (x, dst_cell) in out[y * w..(y + 1) * w].iter_mut().enumerate() {
                let mut idx = 0;
                for dy in 0..size {
                    let ry = scipy_reflect_idx(y as isize - (left_r as isize) + (dy as isize), h);
                    let row = &src[ry * w..(ry + 1) * w];
                    for dx in 0..size {
                        let rx = scipy_reflect_idx(x as isize - (left_r as isize) + (dx as isize), w);
                        buf[idx] = row[rx];
                        idx += 1;
                    }
                }
                buf.select_nth_unstable_by(rank_idx, |a, b| a.total_cmp(b));
                *dst_cell = buf[rank_idx];
            }
        }
    }
    out
}

/// Coarse 2x2 blockmean + reflect median filter + `zoom(order=1, mode='nearest')`.
pub fn estimate_background_coarse_f64(
    src: &[f64],
    height: usize,
    width: usize,
    window_size: usize,
) -> Vec<f64> {
    if height < 64 || width < 64 {
        return median_filter_reflect_f64(src, height, width, window_size);
    }
    let hs = height / 2;
    let ws = width / 2;
    let mut small = vec![0.0_f64; hs * ws];
    for sy in 0..hs {
        let r0 = (2 * sy) * width;
        let r1 = (2 * sy + 1) * width;
        for sx in 0..ws {
            let c0 = 2 * sx;
            small[sy * ws + sx] =
                0.25 * (src[r0 + c0] + src[r0 + c0 + 1] + src[r1 + c0] + src[r1 + c0 + 1]);
        }
    }
    let k_small = (window_size / 2).max(3);
    let bg_small = median_filter_reflect_f64(&small, hs, ws, k_small);

    // Match scipy.ndimage.zoom(bg_small, 2.0, order=1, mode='nearest') + edge crop/pad
    let hz = hs * 2;
    let wz = ws * 2;
    let mut horiz = vec![0.0_f64; hs * wz];
    let scale_x = if wz > 1 { (ws - 1) as f64 / (wz - 1) as f64 } else { 0.0 };
    let mut x_idx0 = Vec::with_capacity(wz);
    let mut x_idx1 = Vec::with_capacity(wz);
    let mut x_frac = Vec::with_capacity(wz);
    for zx in 0..wz {
        let cx = (zx as f64) * scale_x;
        let i0 = (cx.floor() as usize).min(ws - 1);
        let i1 = (i0 + 1).min(ws - 1);
        x_idx0.push(i0);
        x_idx1.push(i1);
        x_frac.push(cx - (i0 as f64));
    }
    for sy in 0..hs {
        let row = &bg_small[sy * ws..(sy + 1) * ws];
        let out_row = &mut horiz[sy * wz..(sy + 1) * wz];
        for zx in 0..wz {
            let v0 = row[x_idx0[zx]];
            let v1 = row[x_idx1[zx]];
            out_row[zx] = v0 + x_frac[zx] * (v1 - v0);
        }
    }

    let mut out = vec![0.0_f64; height * width];
    let scale_y = if hz > 1 { (hs - 1) as f64 / (hz - 1) as f64 } else { 0.0 };
    for y in 0..height {
        let zy = y.min(hz - 1);
        let cy = (zy as f64) * scale_y;
        let j0 = (cy.floor() as usize).min(hs - 1);
        let j1 = (j0 + 1).min(hs - 1);
        let fy = cy - (j0 as f64);
        let r0 = &horiz[j0 * wz..(j0 + 1) * wz];
        let r1 = &horiz[j1 * wz..(j1 + 1) * wz];
        let dst_row = &mut out[y * width..(y + 1) * width];
        for (x, dst_cell) in dst_row.iter_mut().enumerate() {
            let zx = x.min(wz - 1);
            *dst_cell = r0[zx] + fy * (r1[zx] - r0[zx]);
        }
    }
    out
}

/// Separable 2D Gaussian filter matching `scipy.ndimage.gaussian_filter(truncate=4.0, mode='reflect')`.
fn gaussian_filter_2d_f64(src: &[f64], h: usize, w: usize, sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 || h == 0 || w == 0 {
        return src.to_vec();
    }
    let lw = (4.0 * sigma + 0.5) as isize;
    let k_len = (2 * lw + 1) as usize;
    let mut kernel = Vec::with_capacity(k_len);
    let mut k_sum = 0.0_f64;
    let inv2s2 = -0.5 / (sigma * sigma);
    for d in -lw..=lw {
        let df = d as f64;
        let val = (inv2s2 * df * df).exp();
        kernel.push(val);
        k_sum += val;
    }
    for v in &mut kernel {
        *v /= k_sum;
    }

    // Horizontal pass (rows)
    let mut tmp = vec![0.0_f64; h * w];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * w..(y + 1) * w];
        for (x, slot) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (ki, d) in (-lw..=lw).enumerate() {
                let rx = scipy_reflect_idx(x as isize + d, w);
                acc += row[rx] * kernel[ki];
            }
            *slot = acc;
        }
    }

    // Vertical pass (row-wise contiguous accumulation for SIMD & L1 cache locality)
    let mut out = vec![0.0_f64; h * w];
    for y in 0..h {
        let out_row = &mut out[y * w..(y + 1) * w];
        for (ki, d) in (-lw..=lw).enumerate() {
            let ry = scipy_reflect_idx(y as isize + d, h);
            let kw = kernel[ki];
            let src_row = &tmp[ry * w..(ry + 1) * w];
            for (dst, &s) in out_row.iter_mut().zip(src_row.iter()) {
                *dst += s * kw;
            }
        }
    }
    out
}

/// Negated 4-neighbor Laplacian `-scipy.ndimage.laplace(g, mode='reflect')`.
fn neg_laplace_2d_f64(g: &[f64], h: usize, w: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; h * w];
    for y in 0..h {
        let yu = scipy_reflect_idx(y as isize - 1, h);
        let yd = scipy_reflect_idx(y as isize + 1, h);
        for x in 0..w {
            let xl = scipy_reflect_idx(x as isize - 1, w);
            let xr = scipy_reflect_idx(x as isize + 1, w);
            let c = g[y * w + x];
            let lap = g[yu * w + x] + g[yd * w + x] + g[y * w + xl] + g[y * w + xr] - 4.0 * c;
            out[y * w + x] = -lap;
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct DetectedStarItem {
    pub x: f64,
    pub y: f64,
    pub brightness: f64,
    pub background: f64,
    pub snr: f64,
}

#[derive(Debug, Clone)]
pub struct DetectRefineResult {
    pub stars: Vec<DetectedStarItem>,
    pub total_count: usize,
    pub candidates_out: Vec<DetectedStarItem>,
}

/// Intensity-weighted centroid polish with P25 linear background (2 rounds),
/// matching `star_detection.refine_centroid(image, x, y, window_size=15)`.
pub fn refine_centroid_core(
    image: &[f64],
    h: usize,
    w: usize,
    x: f64,
    y: f64,
    window_size: usize,
) -> (f64, f64) {
    let win = (window_size / 2).max(2) as isize;
    let xi = x.round_ties_even() as isize;
    let yi = y.round_ties_even() as isize;
    let x0 = (xi - win).max(0) as usize;
    let x1 = (xi + win + 1).min(w as isize).max(0) as usize;
    let y0 = (yi - win).max(0) as usize;
    let y1 = (yi + win + 1).min(h as isize).max(0) as usize;
    let pw = x1.saturating_sub(x0);
    let ph = y1.saturating_sub(y0);
    if pw * ph < 9 {
        return (x, y);
    }

    let mut patch_sorted = Vec::with_capacity(pw * ph);
    for yy in y0..y1 {
        for xx in x0..x1 {
            patch_sorted.push(image[yy * w + xx]);
        }
    }

    let mut cx = x;
    let mut cy = y;
    for _ in 0..2 {
        let bg = percentile_linear_f64(&mut patch_sorted, 25.0);
        let mut total = 0.0_f64;
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        for yy in y0..y1 {
            let yf = yy as f64;
            let row = &image[yy * w..(yy + 1) * w];
            for (xx, &cell) in row[..x1].iter().enumerate().skip(x0) {
                let w_val = (cell - bg).max(0.0);
                if w_val > 0.0 {
                    total += w_val;
                    sx += w_val * (xx as f64);
                    sy += w_val * yf;
                }
            }
        }
        if total <= 0.0 {
            return (cx, cy);
        }
        cx = sx / total;
        cy = sy / total;
    }
    (cx, cy)
}

#[allow(clippy::too_many_arguments)]
pub fn detect_and_refine_stars_core(
    host_image: &[f64],
    height: usize,
    width: usize,
    sigma: f64,
    threshold: f64,
    min_separation: usize,
    max_stars: Option<usize>,
    refine: bool,
    coarse: bool,
) -> DetectRefineResult {
    if height == 0 || width == 0 || host_image.len() < height * width {
        return DetectRefineResult {
            stars: Vec::new(),
            total_count: 0,
            candidates_out: Vec::new(),
        };
    }

    let window_size = ((sigma * 5.0) as usize) * 2 + 1;
    let background = if coarse {
        estimate_background_coarse_f64(host_image, height, width, window_size)
    } else {
        median_filter_reflect_f64(host_image, height, width, window_size)
    };

    let n_px = height * width;
    let mut image_sub = Vec::with_capacity(n_px);
    let mut sum_sub = 0.0_f64;
    for i in 0..n_px {
        let d = host_image[i] - background[i];
        image_sub.push(d);
        sum_sub += d;
    }
    let mean_sub = sum_sub / (n_px as f64);
    let mut var_sub = 0.0_f64;
    for &d in &image_sub {
        let diff = d - mean_sub;
        var_sub += diff * diff;
    }
    let background_std = (var_sub / (n_px as f64)).sqrt();

    let gaussian = gaussian_filter_2d_f64(&image_sub, height, width, sigma);
    let log = neg_laplace_2d_f64(&gaussian, height, width);

    let mut log_work = log.clone();
    let log_median = median_exact_f64(&mut log_work);
    for v in &mut log_work {
        *v = (*v - log_median).abs();
    }
    let mut log_std = median_exact_f64(&mut log_work) / 0.6744897501960817;
    if log_std <= 0.0 {
        let mean_l = log.iter().sum::<f64>() / (n_px as f64);
        let var_l = log.iter().map(|&v| (v - mean_l) * (v - mean_l)).sum::<f64>() / (n_px as f64);
        log_std = var_l.sqrt().max(1e-6);
    }
    let detection_threshold = log_median + threshold * log_std;

    // 4-connected component labeling matching scipy.ndimage.label(detected)
    let mut visited = vec![false; n_px];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(64);
    let mut raw_cands: Vec<DetectedStarItem> = Vec::new();

    for y in 0..height {
        for x in 0..width {
            let start = y * width + x;
            if visited[start] || log[start].is_nan() || log[start] <= detection_threshold {
                continue;
            }
            visited[start] = true;
            queue.push_back(start);
            let mut sum_w = 0.0_f64;
            let mut sum_wx = 0.0_f64;
            let mut sum_wy = 0.0_f64;

            while let Some(idx) = queue.pop_front() {
                let cy = idx / width;
                let cx = idx % width;
                let w_val = log[idx];
                sum_w += w_val;
                sum_wx += w_val * (cx as f64);
                sum_wy += w_val * (cy as f64);

                if cy > 0 {
                    let nb = idx - width;
                    if !visited[nb] && log[nb] > detection_threshold {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
                if cy + 1 < height {
                    let nb = idx + width;
                    if !visited[nb] && log[nb] > detection_threshold {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
                if cx > 0 {
                    let nb = idx - 1;
                    if !visited[nb] && log[nb] > detection_threshold {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
                if cx + 1 < width {
                    let nb = idx + 1;
                    if !visited[nb] && log[nb] > detection_threshold {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }

            if sum_w == 0.0 {
                continue;
            }
            let x_com = sum_wx / sum_w;
            let y_com = sum_wy / sum_w;
            let xi = (x_com.round_ties_even() as isize).clamp(0, width as isize - 1) as usize;
            let yi = (y_com.round_ties_even() as isize).clamp(0, height as isize - 1) as usize;
            let p_idx = yi * width + xi;
            let brightness = host_image[p_idx];
            let bg = background[p_idx];
            let snr = if background_std > 0.0 {
                (brightness - bg) / background_std
            } else {
                0.0
            };
            raw_cands.push(DetectedStarItem {
                x: x_com,
                y: y_com,
                brightness,
                background: bg,
                snr,
            });
        }
    }

    if raw_cands.is_empty() {
        return DetectRefineResult {
            stars: Vec::new(),
            total_count: 0,
            candidates_out: Vec::new(),
        };
    }

    // Stable descending sort by brightness (matches np.argsort(-brightness, kind='mergesort'))
    raw_cands.sort_by(|a, b| b.brightness.total_cmp(&a.brightness));

    let sep2 = (min_separation as f64) * (min_separation as f64);
    let mut all_candidates: Vec<DetectedStarItem> = Vec::with_capacity(raw_cands.len());
    let need_all = refine || max_stars.is_none();
    let cap = if need_all {
        usize::MAX
    } else {
        max_stars.unwrap_or(usize::MAX)
    };

    if sep2 <= 0.0 {
        for item in raw_cands {
            all_candidates.push(item);
            if all_candidates.len() >= cap {
                break;
            }
        }
    } else {
        let inv_cell = 1.0 / (min_separation as f64);
        let mut grid: HashMap<(isize, isize), Vec<(f64, f64)>> = HashMap::new();
        for item in raw_cands {
            let gx = (item.x * inv_cell) as isize;
            let gy = (item.y * inv_cell) as isize;
            let mut too_close = false;
            'nbr: for nx in (gx - 1)..=(gx + 1) {
                for ny in (gy - 1)..=(gy + 1) {
                    if let Some(bucket) = grid.get(&(nx, ny)) {
                        for &(kx, ky) in bucket {
                            let dx = item.x - kx;
                            let dy = item.y - ky;
                            if dx * dx + dy * dy < sep2 {
                                too_close = true;
                                break 'nbr;
                            }
                        }
                    }
                }
            }
            if !too_close {
                grid.entry((gx, gy)).or_default().push((item.x, item.y));
                all_candidates.push(item);
                if all_candidates.len() >= cap {
                    break;
                }
            }
        }
    }

    let total_count = all_candidates.len();
    let candidates_out: Vec<DetectedStarItem> = all_candidates.iter().take(120).cloned().collect();
    let mut stars: Vec<DetectedStarItem> = match max_stars {
        Some(m) => all_candidates.into_iter().take(m).collect(),
        None => all_candidates,
    };

    if refine {
        for s in &mut stars {
            let (rx, ry) = refine_centroid_core(host_image, height, width, s.x, s.y, 15);
            s.x = rx;
            s.y = ry;
        }
    }

    DetectRefineResult {
        stars,
        total_count,
        candidates_out,
    }
}

#[cfg(feature = "python-module")]
fn pack_detect_result(py: Python<'_>, res: DetectRefineResult) -> PyResult<Py<PyAny>> {
    let to_py_list = |items: &[DetectedStarItem]| -> PyResult<Py<PyList>> {
        let lst = PyList::empty(py);
        for it in items {
            lst.append((it.x, it.y, it.brightness, it.background, it.snr))?;
        }
        Ok(lst.unbind())
    };
    let d = PyDict::new(py);
    d.set_item("stars", to_py_list(&res.stars)?)?;
    d.set_item("total_count", res.total_count)?;
    d.set_item("candidates_out", to_py_list(&res.candidates_out)?)?;
    Ok(d.into_any().unbind())
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(
    name = "detect_and_refine_stars",
    signature = (image, *, sigma=2.0, threshold=3.0, min_separation=5, max_stars=None, refine=true, coarse=true)
)]
pub fn detect_and_refine_stars_f32_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f32>,
    sigma: f64,
    threshold: f64,
    min_separation: usize,
    max_stars: Option<usize>,
    refine: bool,
    coarse: bool,
) -> PyResult<Py<PyAny>> {
    let view = image.as_array();
    let (h, w) = view.dim();
    let res = py.detach(|| {
        let host: Vec<f64> = view.iter().map(|&v| v as f64).collect();
        detect_and_refine_stars_core(&host, h, w, sigma, threshold, min_separation, max_stars, refine, coarse)
    });
    pack_detect_result(py, res)
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(
    name = "detect_and_refine_stars_f64",
    signature = (image, *, sigma=2.0, threshold=3.0, min_separation=5, max_stars=None, refine=true, coarse=true)
)]
pub fn detect_and_refine_stars_f64_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f64>,
    sigma: f64,
    threshold: f64,
    min_separation: usize,
    max_stars: Option<usize>,
    refine: bool,
    coarse: bool,
) -> PyResult<Py<PyAny>> {
    let view = image.as_array();
    let (h, w) = view.dim();
    let res = py.detach(|| {
        if let Some(slice) = view.as_slice() {
            detect_and_refine_stars_core(slice, h, w, sigma, threshold, min_separation, max_stars, refine, coarse)
        } else {
            let owned: Vec<f64> = view.iter().copied().collect();
            detect_and_refine_stars_core(&owned, h, w, sigma, threshold, min_separation, max_stars, refine, coarse)
        }
    });
    pack_detect_result(py, res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_percentile_linear_25_exact() {
        let mut a = vec![10.0, 20.0, 30.0, 40.0];
        // pos = 0.25 * 3 = 0.75 -> 10 + 0.75*(20-10) = 17.5
        assert!((percentile_linear_f64(&mut a, 25.0) - 17.5).abs() < 1e-12);
        let mut b = vec![50.0, 10.0, 40.0, 20.0, 30.0];
        // pos = 0.25 * 4 = 1.0 -> 20.0
        assert!((percentile_linear_f64(&mut b, 25.0) - 20.0).abs() < 1e-12);
        let mut c = vec![100.0, 0.0];
        // pos = 0.25 * 1 = 0.25 -> 25.0
        assert!((percentile_linear_f64(&mut c, 25.0) - 25.0).abs() < 1e-12);
    }

    #[test]
    fn test_median_filter_reflect_even_size_matches_scipy() {
        let a: Vec<f64> = (1..=20).map(|i| i as f64).collect();
        let out = median_filter_reflect_f64(&a, 1, 20, 4);
        assert_eq!(&out[..6], &[2.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_detect_and_refine_stars_synthetic_subpixel() {
        let (h, w) = (192, 192);
        let mut img = vec![100.0_f64; h * w];
        let true_stars = [(48.35, 52.70, 2000.0), (132.15, 141.80, 1400.0), (95.60, 44.25, 900.0)];
        for &(sx, sy, amp) in &true_stars {
            for y in (sy as isize - 10)..=(sy as isize + 10) {
                for x in (sx as isize - 10)..=(sx as isize + 10) {
                    let dx = x as f64 - sx;
                    let dy = y as f64 - sy;
                    img[y as usize * w + x as usize] += amp * (-(dx * dx + dy * dy) / (2.0 * 1.6 * 1.6)).exp();
                }
            }
        }
        let res = detect_and_refine_stars_core(&img, h, w, 2.0, 3.0, 10, Some(10), true, true);
        assert_eq!(res.total_count, 3);
        assert_eq!(res.stars.len(), 3);
        for (det, &(tx, ty, _)) in res.stars.iter().zip(true_stars.iter()) {
            assert!((det.x - tx).abs() < 0.08, "dx: {} vs {}", det.x, tx);
            assert!((det.y - ty).abs() < 0.08, "dy: {} vs {}", det.y, ty);
        }
    }
}
