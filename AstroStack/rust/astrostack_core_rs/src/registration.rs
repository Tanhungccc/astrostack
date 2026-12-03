//! AP-37 / Rank 1: Triangle pattern matching + stack-allocated RANSAC 2D affine solver.
//!
//! Mirrors `astrostack.registration.star_alignment` (`build_triangle_patterns`,
//! `match_triangles`, `compute_affine_transform`) with zero Python loop overhead
//! and stack-based 3x3 + Householder QR solvers replacing ~16k `np.linalg.lstsq` calls.

#![deny(unsafe_code)]

use std::collections::HashSet;

#[cfg(feature = "python-module")]
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray2};
#[cfg(feature = "python-module")]
use pyo3::prelude::*;
#[cfg(feature = "python-module")]
use pyo3::types::PyDict;

use crate::quality::exact_median_f64;

#[derive(Debug, Clone, Copy)]
pub struct TrianglePattern {
    pub indices: [usize; 3],
    pub ratio1: f64,
    pub ratio2: f64,
    pub largest_angle: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct TriangleMatch {
    pub ref_tri_idx: usize,
    pub mov_tri_idx: usize,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct TriangleRansacResult {
    pub matrix: Option<[[f64; 3]; 3]>,
    pub confidence: f64,
    pub n_matches: usize,
    pub n_inliers: usize,
    pub matched_pairs: Vec<[usize; 2]>,
    pub support_inliers: usize,
    pub support_median_residual: f64,
}

pub fn build_triangle_patterns_core(
    stars: &[[f64; 2]],
    max_triangles: usize,
) -> Vec<TrianglePattern> {
    if stars.len() < 3 || max_triangles == 0 {
        return Vec::new();
    }
    let n = stars.len().min(30);
    let mut tris = Vec::with_capacity(max_triangles.min(4060));
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                if tris.len() >= max_triangles {
                    return tris;
                }
                let (xi, yi) = (stars[i][0], stars[i][1]);
                let (xj, yj) = (stars[j][0], stars[j][1]);
                let (xk, yk) = (stars[k][0], stars[k][1]);

                let mut s0 = (xi - xj).hypot(yi - yj);
                let mut s1 = (xi - xk).hypot(yi - yk);
                let mut s2 = (xj - xk).hypot(yj - yk);
                if s0 > s1 {
                    std::mem::swap(&mut s0, &mut s1);
                }
                if s1 > s2 {
                    std::mem::swap(&mut s1, &mut s2);
                }
                if s0 > s1 {
                    std::mem::swap(&mut s0, &mut s1);
                }
                if s0 < 5.0 {
                    continue;
                }
                let ratio1 = s1 / s0;
                let ratio2 = s2 / s0;
                let cos_angle = ((s0 * s0 + s1 * s1 - s2 * s2) / (2.0 * s0 * s1 + 1e-12))
                    .clamp(-1.0, 1.0);
                tris.push(TrianglePattern {
                    indices: [i, j, k],
                    ratio1,
                    ratio2,
                    largest_angle: cos_angle.acos(),
                });
            }
        }
    }
    tris
}

pub fn match_triangles_core(
    ref_tris: &[TrianglePattern],
    mov_tris: &[TrianglePattern],
    ratio_tolerance: f64,
    angle_tolerance: f64,
) -> Vec<TriangleMatch> {
    let mut matches = Vec::new();
    for (ri, rt) in ref_tris.iter().enumerate() {
        for (mi, mt) in mov_tris.iter().enumerate() {
            let dr1 = (rt.ratio1 - mt.ratio1).abs() / (rt.ratio1 + 1e-6);
            if dr1 > ratio_tolerance {
                continue;
            }
            let dr2 = (rt.ratio2 - mt.ratio2).abs() / (rt.ratio2 + 1e-6);
            if dr2 > ratio_tolerance {
                continue;
            }
            let dangle = (rt.largest_angle - mt.largest_angle).abs();
            if dangle > angle_tolerance {
                continue;
            }
            let score = 1.0 / (1.0 + dr1 + dr2 + dangle);
            matches.push(TriangleMatch {
                ref_tri_idx: ri,
                mov_tri_idx: mi,
                score,
            });
        }
    }
    matches.sort_by(|a, b| b.score.total_cmp(&a.score));
    matches
}

/// Solve 3x3 affine hypothesis `[src_x, src_y, 1] * M^T = [dst_x, dst_y]` directly on the stack.
fn estimate_affine_3pts(src: &[[f64; 2]; 3], dst: &[[f64; 2]; 3]) -> Option<[[f64; 3]; 3]> {
    let mut aug = [
        [src[0][0], src[0][1], 1.0, dst[0][0], dst[0][1]],
        [src[1][0], src[1][1], 1.0, dst[1][0], dst[1][1]],
        [src[2][0], src[2][1], 1.0, dst[2][0], dst[2][1]],
    ];

    for col in 0..3 {
        let mut piv_row = col;
        let mut piv_val = aug[col][col].abs();
        for (r, row_vals) in aug.iter().enumerate().skip(col + 1) {
            let v = row_vals[col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val < 1e-12 || !piv_val.is_finite() {
            return None;
        }
        if piv_row != col {
            aug.swap(col, piv_row);
        }
        let inv_piv = 1.0 / aug[col][col];
        for r in (col + 1)..3 {
            let factor = aug[r][col] * inv_piv;
            aug[r][col] = 0.0;
            for c in (col + 1)..5 {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }

    let mut px = [0.0_f64; 3];
    let mut py = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut sx = aug[i][3];
        let mut sy = aug[i][4];
        for c in (i + 1)..3 {
            sx -= aug[i][c] * px[c];
            sy -= aug[i][c] * py[c];
        }
        px[i] = sx / aug[i][i];
        py[i] = sy / aug[i][i];
        if !px[i].is_finite() || !py[i].is_finite() {
            return None;
        }
    }

    Some([
        [px[0], px[1], px[2]],
        [py[0], py[1], py[2]],
        [0.0, 0.0, 1.0],
    ])
}

/// Least-squares 2D affine `[src_x, src_y, 1] -> [dst_x, dst_y]` via Householder QR.
fn estimate_affine_qr(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<[[f64; 3]; 3]> {
    let n = src.len();
    if n < 3 || dst.len() != n {
        return None;
    }
    if n == 3 {
        return estimate_affine_3pts(&[src[0], src[1], src[2]], &[dst[0], dst[1], dst[2]]);
    }

    // Store columns explicitly for cache-local Householder reflections:
    // cols[0..3] = A, cols[3] = bx, cols[4] = by
    let mut cols: [Vec<f64>; 5] = [
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        vec![1.0; n],
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    ];
    for i in 0..n {
        cols[0].push(src[i][0]);
        cols[1].push(src[i][1]);
        cols[3].push(dst[i][0]);
        cols[4].push(dst[i][1]);
    }

    for k in 0..3 {
        let mut norm2 = 0.0_f64;
        for &v in &cols[k][k..n] {
            norm2 += v * v;
        }
        let norm = norm2.sqrt();
        if norm < 1e-12 || !norm.is_finite() {
            return None;
        }
        let alpha = if cols[k][k] >= 0.0 { -norm } else { norm };
        let v0 = cols[k][k] - alpha;
        cols[k][k] = v0;
        let mut beta2 = v0 * v0;
        for &v in &cols[k][(k + 1)..n] {
            beta2 += v * v;
        }
        if beta2 < 1e-24 {
            return None;
        }
        let scale = 2.0 / beta2;
        for j in (k + 1)..5 {
            let mut dot = 0.0_f64;
            for i in k..n {
                dot += cols[k][i] * cols[j][i];
            }
            let tau = scale * dot;
            for i in k..n {
                cols[j][i] -= tau * cols[k][i];
            }
        }
        cols[k][k] = alpha;
    }

    let mut px = [0.0_f64; 3];
    let mut py = [0.0_f64; 3];
    for i in (0..3).rev() {
        let diag = cols[i][i];
        if diag.abs() < 1e-12 || !diag.is_finite() {
            return None;
        }
        let mut sx = cols[3][i];
        let mut sy = cols[4][i];
        for c in (i + 1)..3 {
            sx -= cols[c][i] * px[c];
            sy -= cols[c][i] * py[c];
        }
        px[i] = sx / diag;
        py[i] = sy / diag;
        if !px[i].is_finite() || !py[i].is_finite() {
            return None;
        }
    }

    Some([
        [px[0], px[1], px[2]],
        [py[0], py[1], py[2]],
        [0.0, 0.0, 1.0],
    ])
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[allow(clippy::too_many_arguments)]
pub fn match_triangles_ransac_core(
    ref_stars: &[[f64; 2]],
    mov_stars: &[[f64; 2]],
    max_triangles: usize,
    ratio_tolerance: f64,
    angle_tolerance: f64,
    min_inliers: usize,
    ransac_iterations: usize,
    ransac_threshold: f64,
    seed: u64,
    support_tol: f64,
) -> TriangleRansacResult {
    let ref_tris = build_triangle_patterns_core(ref_stars, max_triangles);
    let mov_tris = build_triangle_patterns_core(mov_stars, max_triangles);
    if ref_tris.is_empty() || mov_tris.is_empty() {
        return TriangleRansacResult {
            matrix: None,
            confidence: 0.0,
            n_matches: 0,
            n_inliers: 0,
            matched_pairs: Vec::new(),
            support_inliers: 0,
            support_median_residual: f64::INFINITY,
        };
    }

    let matches = match_triangles_core(&ref_tris, &mov_tris, ratio_tolerance, angle_tolerance);
    if matches.is_empty() {
        return TriangleRansacResult {
            matrix: None,
            confidence: 0.0,
            n_matches: 0,
            n_inliers: 0,
            matched_pairs: Vec::new(),
            support_inliers: 0,
            support_median_residual: f64::INFINITY,
        };
    }

    // Collect deduplicated (ref_idx, mov_idx) vertex pairs across ALL matches
    // (identical semantics to `registration/pipeline.py::_affine_inlier_stats`).
    let mut pair_set: HashSet<(usize, usize)> = HashSet::with_capacity(matches.len().min(512) * 3);
    let mut matched_pairs: Vec<[usize; 2]> = Vec::new();
    for m in &matches {
        let r_ids = ref_tris[m.ref_tri_idx].indices;
        let m_ids = mov_tris[m.mov_tri_idx].indices;
        for (&ri, &mi) in r_ids.iter().zip(m_ids.iter()) {
            if pair_set.insert((ri, mi)) {
                matched_pairs.push([ri, mi]);
            }
        }
    }

    const PERMS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let head = matches.len().min(20);
    let n_groups = head * 6;
    let total_pts = n_groups * 3;
    let mut ref_pts: Vec<[f64; 2]> = Vec::with_capacity(total_pts);
    let mut mov_pts: Vec<[f64; 2]> = Vec::with_capacity(total_pts);
    let mut pair_ids: Vec<[usize; 2]> = Vec::with_capacity(total_pts);
    let mut unique_ransac_pairs: HashSet<(usize, usize)> = HashSet::with_capacity(total_pts);

    for m in &matches[..head] {
        let r_ids = ref_tris[m.ref_tri_idx].indices;
        let m_ids = mov_tris[m.mov_tri_idx].indices;
        for perm in &PERMS {
            for (&ri, &p_col) in r_ids.iter().zip(perm.iter()) {
                let mi = m_ids[p_col];
                ref_pts.push(ref_stars[ri]);
                mov_pts.push(mov_stars[mi]);
                pair_ids.push([ri, mi]);
                unique_ransac_pairs.insert((ri, mi));
            }
        }
    }

    let thr2 = ransac_threshold * ransac_threshold;
    let mut rng_state = seed;
    let mut seen = vec![false; n_groups];
    let mut seen_count = 0_usize;
    let mut best_inliers = 0_usize;
    let mut best_unique_inliers = 0_usize;
    let mut best_matrix: Option<[[f64; 3]; 3]> = None;

    for _ in 0..ransac_iterations {
        if n_groups == 0 {
            break;
        }
        let g_idx = (splitmix64_next(&mut rng_state) as usize) % n_groups;
        if seen[g_idx] {
            continue;
        }
        seen[g_idx] = true;
        seen_count += 1;

        let g0 = g_idx * 3;
        let src_sample = [mov_pts[g0], mov_pts[g0 + 1], mov_pts[g0 + 2]];
        let dst_sample = [ref_pts[g0], ref_pts[g0 + 1], ref_pts[g0 + 2]];
        let Some(mat) = estimate_affine_3pts(&src_sample, &dst_sample) else {
            if seen_count >= n_groups {
                break;
            }
            continue;
        };

        let det = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
        if !det.is_finite() || det < 0.5 {
            if seen_count >= n_groups {
                break;
            }
            continue;
        }
        let scale = det.sqrt();
        if !(0.7..=1.3).contains(&scale) {
            if seen_count >= n_groups {
                break;
            }
            continue;
        }
        // Anisotropy guard: s1/s2 <= 1.25  <=>  ||M||_F^2 <= det * (1.25 + 1/1.25).
        let frob2 = mat[0][0] * mat[0][0]
            + mat[0][1] * mat[0][1]
            + mat[1][0] * mat[1][0]
            + mat[1][1] * mat[1][1];
        if !frob2.is_finite() || frob2 > det * 2.05 {
            if seen_count >= n_groups {
                break;
            }
            continue;
        }

        let mut num_inliers = 0_usize;
        for i in 0..total_pts {
            let mx = mov_pts[i][0];
            let my = mov_pts[i][1];
            let px = mat[0][0] * mx + mat[0][1] * my + mat[0][2];
            let py = mat[1][0] * mx + mat[1][1] * my + mat[1][2];
            let dx = px - ref_pts[i][0];
            let dy = py - ref_pts[i][1];
            if dx * dx + dy * dy < thr2 {
                num_inliers += 1;
            }
        }
        if num_inliers > best_inliers {
            best_inliers = num_inliers;
            best_matrix = Some(mat);
            let mut uniq: HashSet<(usize, usize)> = HashSet::with_capacity(num_inliers);
            for i in 0..total_pts {
                let mx = mov_pts[i][0];
                let my = mov_pts[i][1];
                let px = mat[0][0] * mx + mat[0][1] * my + mat[0][2];
                let py = mat[1][0] * mx + mat[1][1] * my + mat[1][2];
                let dx = px - ref_pts[i][0];
                let dy = py - ref_pts[i][1];
                if dx * dx + dy * dy < thr2 {
                    uniq.insert((pair_ids[i][0], pair_ids[i][1]));
                }
            }
            best_unique_inliers = uniq.len();
        }
        if seen_count >= n_groups {
            break;
        }
    }

    let Some(bm) = best_matrix else {
        return TriangleRansacResult {
            matrix: None,
            confidence: 0.0,
            n_matches: matches.len(),
            n_inliers: 0,
            matched_pairs,
            support_inliers: 0,
            support_median_residual: f64::INFINITY,
        };
    };
    if best_inliers < min_inliers {
        return TriangleRansacResult {
            matrix: None,
            confidence: 0.0,
            n_matches: matches.len(),
            n_inliers: best_inliers,
            matched_pairs,
            support_inliers: 0,
            support_median_residual: f64::INFINITY,
        };
    }

    let mut src_inl = Vec::with_capacity(best_inliers);
    let mut dst_inl = Vec::with_capacity(best_inliers);
    for i in 0..total_pts {
        let mx = mov_pts[i][0];
        let my = mov_pts[i][1];
        let px = bm[0][0] * mx + bm[0][1] * my + bm[0][2];
        let py = bm[1][0] * mx + bm[1][1] * my + bm[1][2];
        if (px - ref_pts[i][0]).hypot(py - ref_pts[i][1]) < ransac_threshold {
            src_inl.push(mov_pts[i]);
            dst_inl.push(ref_pts[i]);
        }
    }
    let refined = estimate_affine_qr(&src_inl, &dst_inl).unwrap_or(bm);
    let unique_total = unique_ransac_pairs.len().max(1);
    let confidence = best_unique_inliers as f64 / unique_total as f64;

    let mut sup_residuals: Vec<f64> = Vec::with_capacity(matched_pairs.len());
    for &[ri, mi] in &matched_pairs {
        let ms = mov_stars[mi];
        let rs = ref_stars[ri];
        let mx = refined[0][0] * ms[0] + refined[0][1] * ms[1] + refined[0][2];
        let my = refined[1][0] * ms[0] + refined[1][1] * ms[1] + refined[1][2];
        let r = (rs[0] - mx).hypot(rs[1] - my);
        if r <= support_tol {
            sup_residuals.push(r);
        }
    }
    let support_inliers = sup_residuals.len();
    let support_median_residual = if sup_residuals.is_empty() {
        f64::INFINITY
    } else {
        exact_median_f64(&mut sup_residuals)
    };

    TriangleRansacResult {
        matrix: Some(refined),
        confidence,
        n_matches: matches.len(),
        n_inliers: best_inliers,
        matched_pairs,
        support_inliers,
        support_median_residual,
    }
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(
    name = "match_triangles_ransac",
    signature = (
        ref_stars,
        mov_stars,
        *,
        max_triangles=200,
        ratio_tolerance=0.02,
        angle_tolerance=0.05,
        min_inliers=3,
        ransac_iterations=500,
        ransac_threshold=2.0,
        seed=12345,
        support_tol=2.0
    )
)]
pub fn match_triangles_ransac_rs<'py>(
    py: Python<'py>,
    ref_stars: PyReadonlyArray2<'py, f64>,
    mov_stars: PyReadonlyArray2<'py, f64>,
    max_triangles: usize,
    ratio_tolerance: f64,
    angle_tolerance: f64,
    min_inliers: usize,
    ransac_iterations: usize,
    ransac_threshold: f64,
    seed: u64,
    support_tol: f64,
) -> PyResult<Py<PyAny>> {
    let rv = ref_stars.as_array();
    let mv = mov_stars.as_array();
    if rv.ndim() != 2 || (rv.shape()[0] > 0 && rv.shape()[1] < 2) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "ref_stars must have shape (N, >=2)",
        ));
    }
    if mv.ndim() != 2 || (mv.shape()[0] > 0 && mv.shape()[1] < 2) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mov_stars must have shape (N, >=2)",
        ));
    }

    let mut r_pts = Vec::with_capacity(rv.shape()[0]);
    for row in rv.rows() {
        r_pts.push([row[0], row[1]]);
    }
    let mut m_pts = Vec::with_capacity(mv.shape()[0]);
    for row in mv.rows() {
        m_pts.push([row[0], row[1]]);
    }

    let res = py.detach(|| {
        match_triangles_ransac_core(
            &r_pts,
            &m_pts,
            max_triangles,
            ratio_tolerance,
            angle_tolerance,
            min_inliers,
            ransac_iterations,
            ransac_threshold,
            seed,
            support_tol,
        )
    });

    let d = PyDict::new(py);
    match res.matrix {
        Some(mat) => {
            let flat: Vec<f64> = vec![
                mat[0][0], mat[0][1], mat[0][2], mat[1][0], mat[1][1], mat[1][2], mat[2][0],
                mat[2][1], mat[2][2],
            ];
            let arr = flat.into_pyarray(py).reshape((3, 3))?;
            d.set_item("matrix", arr)?;
        }
        None => {
            d.set_item("matrix", py.None())?;
        }
    }
    let pairs_flat: Vec<i64> = res
        .matched_pairs
        .iter()
        .flat_map(|p| [p[0] as i64, p[1] as i64])
        .collect();
    let pairs_arr = pairs_flat
        .into_pyarray(py)
        .reshape((res.matched_pairs.len(), 2))?;
    d.set_item("confidence", res.confidence)?;
    d.set_item("n_matches", res.n_matches)?;
    d.set_item("n_inliers", res.n_inliers)?;
    d.set_item("matched_pairs", pairs_arr)?;
    d.set_item("support_inliers", res.support_inliers)?;
    d.set_item("support_median_residual", res.support_median_residual)?;
    Ok(d.into_any().unbind())
}

#[cfg(feature = "python-module")]
pub fn register_registration_submodule(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "registration")?;
    sub.add_function(wrap_pyfunction!(match_triangles_ransac_rs, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_stars() -> Vec<[f64; 2]> {
        vec![
            [113.4, 147.2],
            [462.8, 173.1],
            [841.3, 219.7],
            [211.9, 417.5],
            [637.2, 463.9],
            [933.6, 541.3],
            [164.5, 742.1],
            [508.1, 809.4],
            [879.7, 813.8],
            [349.3, 291.6],
            [723.9, 619.2],
            [394.7, 918.5],
        ]
    }

    #[test]
    fn test_triangle_ransac_rotation_0_to_180_deg() {
        let mov = synth_stars();
        let cx = 500.0_f64;
        let cy = 500.0_f64;
        for &angle_deg in &[0.0_f64, 37.5, 90.0, 145.0, -172.0, 180.0] {
            let th = angle_deg.to_radians();
            let (c, s) = (th.cos(), th.sin());
            let tx_true = 28.4_f64;
            let ty_true = -19.7_f64;
            let ref_pts: Vec<[f64; 2]> = mov
                .iter()
                .map(|&[x, y]| {
                    let rx = c * (x - cx) - s * (y - cy) + cx + tx_true;
                    let ry = s * (x - cx) + c * (y - cy) + cy + ty_true;
                    [rx, ry]
                })
                .collect();
            let res = match_triangles_ransac_core(
                &ref_pts, &mov, 200, 0.02, 0.05, 6, 500, 2.0, 12345, 2.0,
            );
            let mat = res
                .matrix
                .unwrap_or_else(|| panic!("expected affine at rot={angle_deg}"));
            assert!(res.confidence >= 0.05, "conf={}", res.confidence);
            assert!(res.support_median_residual < 1e-6);
            for (&m_p, &r_p) in mov.iter().zip(ref_pts.iter()) {
                let px = mat[0][0] * m_p[0] + mat[0][1] * m_p[1] + mat[0][2];
                let py = mat[1][0] * m_p[0] + mat[1][1] * m_p[1] + mat[1][2];
                assert!(
                    (px - r_p[0]).hypot(py - r_p[1]) < 1e-6,
                    "rot={angle_deg}: ({px},{py}) vs ({},{})",
                    r_p[0],
                    r_p[1]
                );
            }
        }
    }

    #[test]
    fn test_rejects_mirror_flip_negative_det() {
        // Chiral 6-star pattern mirrored across x=500: every exact vertex match has det < 0
        // (must never pass det >= 0.5), and swapped-chirality hypotheses can match at most
        // one sheared 3-star triangle (never all 6 unique stars).
        let mov = vec![
            [110.0, 120.0],
            [140.0, 410.0],
            [390.0, 460.0],
            [270.0, 190.0],
            [470.0, 310.0],
            [195.0, 620.0],
        ];
        let ref_mirrored: Vec<[f64; 2]> = mov.iter().map(|&[x, y]| [1000.0 - x, y]).collect();
        let res = match_triangles_ransac_core(
            &ref_mirrored,
            &mov,
            200,
            0.01,
            0.02,
            6,
            500,
            1.5,
            12345,
            1.5,
        );
        if let Some(mat) = res.matrix {
            let det = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
            assert!(det >= 0.5, "negative-det matrix leaked: det={det}");
            assert!(
                res.support_inliers < 6,
                "mirrored stars must not gain full-field consensus: support={}",
                res.support_inliers
            );
        }
    }
}
