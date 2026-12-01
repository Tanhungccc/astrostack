//! Pure-Rust CPU core for AP-32 (`wcs` submodule):
//! 8-direction Decoy-Poisson WCS verification + effective focal length calculation.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

#[cfg(feature = "python-module")]
use pyo3::prelude::*;

pub const ARCSEC_PER_RAD_MM: f64 = 206.26480624709636;

/// Log-gamma via 9-term Lanczos approximation (double precision ~1e-14).
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().abs().ln() - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Regularized lower incomplete gamma `P(a, x) = gammainc(a, x)` (= Poisson `P(X >= a | x)`).
pub fn gammainc_lower(a: f64, x: f64) -> f64 {
    if a <= 0.0 {
        return 1.0;
    }
    if x <= 0.0 {
        return 0.0;
    }
    let log_pref = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..2000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        (sum * log_pref.exp()).clamp(0.0, 1.0)
    } else {
        // Modified Lentz continued fraction for Q(a, x), then P = 1 - Q
        let fpmin = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / fpmin;
        let mut d = 1.0 / b.max(fpmin);
        let mut h = d;
        for i in 1..2000 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = b + an / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let q = (log_pref.exp() * h).clamp(0.0, 1.0);
        (1.0 - q).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy)]
struct Point3 {
    xyz: [f64; 3],
}

#[derive(Clone, Copy)]
struct KdNode {
    point: [f64; 3],
    axis: u8,
    left: Option<usize>,
    right: Option<usize>,
}

struct KdTree3 {
    nodes: Vec<KdNode>,
    root: Option<usize>,
}

impl KdTree3 {
    fn new(points: &[[f64; 3]]) -> Self {
        let mut pts: Vec<Point3> = points.iter().map(|&xyz| Point3 { xyz }).collect();
        let mut nodes = Vec::with_capacity(pts.len());
        let root = Self::build(&mut pts, 0, &mut nodes);
        Self { nodes, root }
    }

    fn build(pts: &mut [Point3], depth: usize, nodes: &mut Vec<KdNode>) -> Option<usize> {
        if pts.is_empty() {
            return None;
        }
        let axis = depth % 3;
        let mid = pts.len() / 2;
        pts.select_nth_unstable_by(mid, |a, b| {
            a.xyz[axis]
                .partial_cmp(&b.xyz[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let median_pt = pts[mid].xyz;
        let (left_slice, right_with_mid) = pts.split_at_mut(mid);
        let right_slice = &mut right_with_mid[1..];
        let idx = nodes.len();
        nodes.push(KdNode {
            point: median_pt,
            axis: axis as u8,
            left: None,
            right: None,
        });
        let left = Self::build(left_slice, depth + 1, nodes);
        let right = Self::build(right_slice, depth + 1, nodes);
        nodes[idx].left = left;
        nodes[idx].right = right;
        Some(idx)
    }

    fn has_within_chord2(&self, query: [f64; 3], chord2: f64) -> bool {
        let Some(root) = self.root else {
            return false;
        };
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        stack[sp] = root;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            let dx = query[0] - node.point[0];
            let dy = query[1] - node.point[1];
            let dz = query[2] - node.point[2];
            if dx * dx + dy * dy + dz * dz <= chord2 {
                return true;
            }
            let axis = node.axis as usize;
            let diff = query[axis] - node.point[axis];
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            if diff * diff <= chord2
                && let Some(f) = far
                && sp < stack.len()
            {
                stack[sp] = f;
                sp += 1;
            }
            if let Some(n) = near
                && sp < stack.len()
            {
                stack[sp] = n;
                sp += 1;
            }
        }
        false
    }
}

#[inline]
fn to_unit(ra_deg: f64, dec_deg: f64) -> [f64; 3] {
    let r = ra_deg.to_radians();
    let d = dec_deg.to_radians();
    let cd = d.cos();
    [cd * r.cos(), cd * r.sin(), d.sin()]
}

#[inline]
fn wrap_ra_signed(delta_deg: f64) -> f64 {
    (delta_deg + 180.0).rem_euclid(360.0) - 180.0
}

#[allow(clippy::too_many_arguments)]
pub fn decoy_poisson_wcs_check_core(
    det_ra_deg: &[f64],
    det_dec_deg: &[f64],
    cat_ra_deg: &[f64],
    cat_dec_deg: &[f64],
    radius_arcsec: f64,
    offset_arcsec: f64,
    chance_p: f64,
    min_catalog_stars: i64,
    min_detections: i64,
) -> Result<(String, usize, f64, f64, usize, usize), String> {
    if det_ra_deg.len() != det_dec_deg.len() {
        return Err("det_ra_deg and det_dec_deg length mismatch".to_string());
    }
    if cat_ra_deg.len() != cat_dec_deg.len() {
        return Err("cat_ra_deg and cat_dec_deg length mismatch".to_string());
    }

    let mut det_ra = Vec::with_capacity(det_ra_deg.len());
    let mut det_dec = Vec::with_capacity(det_dec_deg.len());
    for (&r, &d) in det_ra_deg.iter().zip(det_dec_deg.iter()) {
        if r.is_finite() && d.is_finite() {
            det_ra.push(r.rem_euclid(360.0));
            det_dec.push(d.clamp(-90.0, 90.0));
        }
    }
    let mut cat_ra = Vec::with_capacity(cat_ra_deg.len());
    let mut cat_dec = Vec::with_capacity(cat_dec_deg.len());
    for (&r, &d) in cat_ra_deg.iter().zip(cat_dec_deg.iter()) {
        if r.is_finite() && d.is_finite() {
            cat_ra.push(r.rem_euclid(360.0));
            cat_dec.push(d.clamp(-90.0, 90.0));
        }
    }

    let n_det = det_ra.len();
    if det_ra.is_empty() || cat_ra.is_empty() {
        return Ok(("unknown".to_string(), 0, 0.0, 1.0, n_det, 0));
    }

    let mut ra_sorted = det_ra.clone();
    ra_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let ra0 = if ra_sorted.len() % 2 == 1 {
        ra_sorted[ra_sorted.len() / 2]
    } else {
        0.5 * (ra_sorted[ra_sorted.len() / 2 - 1] + ra_sorted[ra_sorted.len() / 2])
    };

    let mut d_rel_min = f64::INFINITY;
    let mut d_rel_max = f64::NEG_INFINITY;
    let mut d_dec_min = f64::INFINITY;
    let mut d_dec_max = f64::NEG_INFINITY;
    for (&r, &d) in det_ra.iter().zip(det_dec.iter()) {
        let rel = wrap_ra_signed(r - ra0);
        d_rel_min = d_rel_min.min(rel);
        d_rel_max = d_rel_max.max(rel);
        d_dec_min = d_dec_min.min(d);
        d_dec_max = d_dec_max.max(d);
    }

    let mut n_cat = 0usize;
    let mut cat_pts = Vec::with_capacity(cat_ra.len());
    for (&r, &d) in cat_ra.iter().zip(cat_dec.iter()) {
        let rel = wrap_ra_signed(r - ra0);
        if rel >= d_rel_min && rel <= d_rel_max && d >= d_dec_min && d <= d_dec_max {
            n_cat += 1;
        }
        cat_pts.push(to_unit(r, d));
    }

    let tree = KdTree3::new(&cat_pts);
    let chord = 2.0 * ((radius_arcsec / 3600.0).to_radians() * 0.5).sin();
    let chord2 = chord * chord;

    let count_matches = |shift_e: f64, shift_n: f64| -> usize {
        let mut cnt = 0usize;
        for (&r, &d) in det_ra.iter().zip(det_dec.iter()) {
            let (rr, dd) = if shift_e == 0.0 && shift_n == 0.0 {
                (r, d)
            } else {
                let d_new = (d + shift_n / 3600.0).clamp(-90.0, 90.0);
                let cosd = d_new.to_radians().cos().max(1e-6);
                let r_new = (r + shift_e / 3600.0 / cosd).rem_euclid(360.0);
                (r_new, d_new)
            };
            if tree.has_within_chord2(to_unit(rr, dd), chord2) {
                cnt += 1;
            }
        }
        cnt
    };

    let matched = count_matches(0.0, 0.0);
    let mut shifted_sum = 0.0;
    for k in 0..8 {
        let ang = (k as f64) * PI / 4.0;
        let east = offset_arcsec * ang.cos();
        let north = offset_arcsec * ang.sin();
        shifted_sum += count_matches(east, north) as f64;
    }
    let chance = shifted_sum / 8.0;
    let p = if matched == 0 {
        1.0
    } else if chance <= 0.0 {
        0.0
    } else {
        gammainc_lower(matched as f64, chance)
    };

    let verdict = if (n_cat as i64) < min_catalog_stars || (n_det as i64) < min_detections {
        "unknown".to_string()
    } else if p > chance_p || (matched as f64) < 2.0 * chance {
        "bad".to_string()
    } else {
        "good".to_string()
    };

    Ok((verdict, matched, chance, p, n_det, n_cat))
}

pub fn effective_focal_length_mm_core(
    plate_scale_arcsec_per_px: f64,
    pixel_size_um: f64,
) -> Result<f64, String> {
    if !(plate_scale_arcsec_per_px.is_finite()
        && plate_scale_arcsec_per_px > 0.0
        && pixel_size_um.is_finite()
        && pixel_size_um > 0.0)
    {
        return Err(format!(
            "Invalid optics inputs for f_eff: scale={plate_scale_arcsec_per_px}, pixel_um={pixel_size_um}"
        ));
    }
    Ok(ARCSEC_PER_RAD_MM * pixel_size_um / plate_scale_arcsec_per_px)
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn decoy_poisson_wcs_check_rs(
    det_ra_deg: Vec<f64>,
    det_dec_deg: Vec<f64>,
    cat_ra_deg: Vec<f64>,
    cat_dec_deg: Vec<f64>,
    radius_arcsec: f64,
    offset_arcsec: f64,
    chance_p: f64,
    min_catalog_stars: i64,
    min_detections: i64,
) -> PyResult<(String, usize, f64, f64, usize, usize)> {
    decoy_poisson_wcs_check_core(
        &det_ra_deg,
        &det_dec_deg,
        &cat_ra_deg,
        &cat_dec_deg,
        radius_arcsec,
        offset_arcsec,
        chance_p,
        min_catalog_stars,
        min_detections,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn effective_focal_length_mm_rs(
    plate_scale_arcsec_per_px: f64,
    pixel_size_um: f64,
) -> PyResult<f64> {
    effective_focal_length_mm_core(plate_scale_arcsec_per_px, pixel_size_um)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python-module")]
pub fn register_wcs_submodule(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "wcs")?;
    sub.add_function(wrap_pyfunction!(decoy_poisson_wcs_check_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(effective_focal_length_mm_rs, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gammainc_and_focal_length() {
        // Known identity: P(1, lambda) = 1 - exp(-lambda)
        let p = gammainc_lower(1.0, 2.0);
        assert!((p - (1.0 - (-2.0_f64).exp())).abs() < 1e-12);
        let f = effective_focal_length_mm_core(3.739, 2.9).unwrap();
        assert!((f - 159.98).abs() < 0.1);
    }

    #[test]
    fn test_decoy_poisson_good_vs_dense_bad() {
        let mut cat_ra = Vec::new();
        let mut cat_dec = Vec::new();
        for i in 0..10 {
            for j in 0..10 {
                cat_ra.push(185.0 + (i as f64 - 5.0) * 0.08);
                cat_dec.push(-60.0 + (j as f64 - 5.0) * 0.08);
            }
        }
        // Sample 20 stars spanning the full 10x10 catalog footprint
        let det_ra: Vec<f64> = (0..20).map(|k| cat_ra[k * 5]).collect();
        let det_dec: Vec<f64> = (0..20).map(|k| cat_dec[k * 5]).collect();
        let (v_good, m_good, _, p_good, _, _) = decoy_poisson_wcs_check_core(
            &det_ra, &det_dec, &cat_ra, &cat_dec, 3.0, 60.0, 0.01, 15, 10,
        )
        .unwrap();
        assert_eq!(v_good, "good");
        assert_eq!(m_good, 20);
        assert!(p_good < 1e-9);

        // Displaced offset (wrong field Card 101): 0 matches inside dense footprint
        let bad_ra: Vec<f64> = det_ra.iter().map(|r| r + 0.04).collect();
        let bad_dec: Vec<f64> = det_dec.iter().map(|d| d + 0.04).collect();
        let (v_bad, m_bad, _, _, _, n_cat) = decoy_poisson_wcs_check_core(
            &bad_ra, &bad_dec, &cat_ra, &cat_dec, 3.0, 60.0, 0.01, 15, 10,
        )
        .unwrap();
        assert!(n_cat >= 15);
        assert_eq!(v_bad, "bad");
        assert_eq!(m_bad, 0);
    }
}
