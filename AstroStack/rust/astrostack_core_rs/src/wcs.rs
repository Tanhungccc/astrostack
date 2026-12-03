//! Pure-Rust CPU core for AP-32 & AP-33 (`wcs` submodule):
//! - AP-32: 8-direction Decoy-Poisson WCS verification + effective focal length
//! - AP-33: Packed 6-byte star index via `memmap2` singleton + Dominance Distance + hard `deadline_ms`

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use memmap2::Mmap;
#[cfg(feature = "python-module")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python-module")]
use pyo3::prelude::*;
#[cfg(feature = "python-module")]
use pyo3::types::PyDict;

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

// ---------------------------------------------------------------------------
// AP-33: Memmap 6-byte star index + Dominance Distance + hard deadline_ms
// ---------------------------------------------------------------------------

const INDEX_MAGIC: &[u8; 8] = b"ASTIDX01";
const INDEX_MAGIC_V2: &[u8; 8] = b"ASTIDX02";
const INDEX_HEADER_BYTES: usize = 32;
const INDEX_RECORD_BYTES: usize = 6;
const INDEX_RECORD_BYTES_V2: usize = 8;
const FLAG_SORTED_DEC: u32 = 1;
const FLAG_COLOR_BPRP: u32 = 2;
const FLAG_COLOR_TEFF: u32 = 4;
const BPRP_SENTINEL: i16 = i16::MIN;
const Q20_MAX: f64 = 1_048_575.0; // 2^20 - 1

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    None = 0,
    BpRpMilli = 1,
    TeffKelvin = 2,
}

#[derive(Debug)]
pub struct MmapStarIndex {
    mmap: Mmap,
    pub n_stars: usize,
    pub version: u32,
    pub record_bytes: usize,
    pub color_mode: ColorMode,
    star_offset: usize,
}

static MMAP_INDEX_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<MmapStarIndex>>>> = OnceLock::new();

fn mmap_cache() -> &'static Mutex<HashMap<PathBuf, Arc<MmapStarIndex>>> {
    MMAP_INDEX_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[inline]
fn encode_star_6b(ra_deg: f64, dec_deg: f64, mag: f64) -> ([u8; 6], u32, u32, u8) {
    let ra_wrap = ra_deg.rem_euclid(360.0);
    let dec_clamp = dec_deg.clamp(-90.0, 90.0);
    let ra_q = ((ra_wrap / 360.0) * Q20_MAX).round().clamp(0.0, Q20_MAX) as u32;
    let dec_q = (((dec_clamp + 90.0) / 180.0) * Q20_MAX)
        .round()
        .clamp(0.0, Q20_MAX) as u32;
    let mag_q = (((mag + 2.0) * 10.0).round().clamp(0.0, 255.0)) as u8;
    let word: u64 = (ra_q as u64) | ((dec_q as u64) << 20) | ((mag_q as u64) << 40);
    let le = word.to_le_bytes();
    (
        [le[0], le[1], le[2], le[3], le[4], le[5]],
        dec_q,
        ra_q,
        mag_q,
    )
}

#[inline]
fn decode_star_6b(rec: &[u8]) -> (f64, f64, f64, u32) {
    let word = u64::from_le_bytes([rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], 0, 0]);
    let ra_q = (word & 0xF_FFFF) as u32;
    let dec_q = ((word >> 20) & 0xF_FFFF) as u32;
    let mag_q = ((word >> 40) & 0xFF) as u8;
    let ra_deg = (ra_q as f64 / Q20_MAX) * 360.0;
    let dec_deg = (dec_q as f64 / Q20_MAX) * 180.0 - 90.0;
    let mag = (mag_q as f64 / 10.0) - 2.0;
    (ra_deg, dec_deg, mag, dec_q)
}

#[inline]
fn bp_rp_to_teff_k(bp_rp: f64) -> f64 {
    if !bp_rp.is_finite() {
        return f64::NAN;
    }
    let x = bp_rp.clamp(-0.4, 4.0);
    let denom_a = 0.92 * x + 1.7;
    let denom_b = 0.92 * x + 0.62;
    if denom_a.abs() < 1e-9 || denom_b.abs() < 1e-9 {
        return 5800.0;
    }
    (4600.0 * (1.0 / denom_a + 1.0 / denom_b)).clamp(2400.0, 40000.0)
}

#[inline]
fn teff_k_to_bp_rp(teff_k: f64) -> f64 {
    if !teff_k.is_finite() || teff_k <= 0.0 {
        return f64::NAN;
    }
    let t = teff_k.clamp(2400.0, 40000.0);
    let r = t / 4600.0;
    let b = 2.32 * r - 2.0;
    let c = 1.054 * r - 2.32;
    let disc = (b * b - 4.0 * r * c).max(0.0);
    let u = (-b + disc.sqrt()) / (2.0 * r);
    (u / 0.92).clamp(-0.5, 4.5)
}

#[inline]
fn decode_color_2b(rec: &[u8], mode: ColorMode) -> (f64, f64) {
    match mode {
        ColorMode::None => (f64::NAN, f64::NAN),
        ColorMode::BpRpMilli => {
            let raw = i16::from_le_bytes([rec[6], rec[7]]);
            if raw == BPRP_SENTINEL {
                (f64::NAN, f64::NAN)
            } else {
                let bp_rp = (raw as f64) * 0.001;
                (bp_rp, bp_rp_to_teff_k(bp_rp))
            }
        }
        ColorMode::TeffKelvin => {
            let raw = u16::from_le_bytes([rec[6], rec[7]]);
            if raw == 0 {
                (f64::NAN, f64::NAN)
            } else {
                let teff = raw as f64;
                (teff_k_to_bp_rp(teff), teff)
            }
        }
    }
}

pub fn build_star_index_v2_file_core(
    path: &Path,
    ra_deg: &[f64],
    dec_deg: &[f64],
    mag: &[f64],
    bp_rp: Option<&[f64]>,
    teff_k: Option<&[f64]>,
) -> Result<usize, String> {
    if ra_deg.len() != dec_deg.len() || ra_deg.len() != mag.len() {
        return Err("ra_deg, dec_deg, mag length mismatch".to_string());
    }
    if let Some(b) = bp_rp
        && b.len() != ra_deg.len()
    {
        return Err("bp_rp length mismatch".to_string());
    }
    if let Some(t) = teff_k
        && t.len() != ra_deg.len()
    {
        return Err("teff_k length mismatch".to_string());
    }
    if bp_rp.is_none() && teff_k.is_none() {
        return build_star_index_file_core(path, ra_deg, dec_deg, mag);
    }

    let use_teff = bp_rp.is_none() && teff_k.is_some();
    let mode_flag = if use_teff {
        FLAG_COLOR_TEFF
    } else {
        FLAG_COLOR_BPRP
    };
    let mut records: Vec<(u32, u32, u8, [u8; 8])> = Vec::with_capacity(ra_deg.len());
    for i in 0..ra_deg.len() {
        let (ra, dec, m) = (ra_deg[i], dec_deg[i], mag[i]);
        if ra.is_finite() && dec.is_finite() && m.is_finite() {
            let (b6, dec_q, ra_q, mag_q) = encode_star_6b(ra, dec, m);
            let c2 = if use_teff {
                let tv = teff_k.map_or(f64::NAN, |arr| arr[i]);
                let q: u16 = if tv.is_finite() && tv > 0.0 {
                    tv.round().clamp(1.0, u16::MAX as f64) as u16
                } else {
                    0
                };
                q.to_le_bytes()
            } else {
                let bv = bp_rp.map_or(f64::NAN, |arr| arr[i]);
                let q: i16 = if bv.is_finite() {
                    (bv * 1000.0)
                        .round()
                        .clamp((BPRP_SENTINEL + 1) as f64, i16::MAX as f64) as i16
                } else {
                    BPRP_SENTINEL
                };
                q.to_le_bytes()
            };
            records.push((
                dec_q,
                ra_q,
                mag_q,
                [b6[0], b6[1], b6[2], b6[3], b6[4], b6[5], c2[0], c2[1]],
            ));
        }
    }
    records.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let n_stars = records.len();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }

    let tmp_path = path.with_extension("astidx.tmp");
    {
        let mut f =
            File::create(&tmp_path).map_err(|e| format!("create temp index failed: {e}"))?;
        let mut hdr = [0_u8; INDEX_HEADER_BYTES];
        hdr[0..8].copy_from_slice(INDEX_MAGIC_V2);
        hdr[8..12].copy_from_slice(&2_u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&(n_stars as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&(INDEX_HEADER_BYTES as u64).to_le_bytes());
        hdr[24..28].copy_from_slice(&(FLAG_SORTED_DEC | mode_flag).to_le_bytes());
        f.write_all(&hdr)
            .map_err(|e| format!("write header failed: {e}"))?;
        let mut buf = Vec::with_capacity(n_stars * INDEX_RECORD_BYTES_V2);
        for (_, _, _, bytes) in &records {
            buf.extend_from_slice(bytes);
        }
        f.write_all(&buf)
            .map_err(|e| format!("write records failed: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("sync index failed: {e}"))?;
    }
    fs::rename(&tmp_path, path).map_err(|e| format!("atomic rename failed: {e}"))?;
    let key = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if let Ok(mut guard) = mmap_cache().lock() {
        guard.remove(&key);
        guard.remove(path);
    }
    Ok(n_stars)
}

pub fn build_star_index_file_core(
    path: &Path,
    ra_deg: &[f64],
    dec_deg: &[f64],
    mag: &[f64],
) -> Result<usize, String> {
    if ra_deg.len() != dec_deg.len() || ra_deg.len() != mag.len() {
        return Err("ra_deg, dec_deg, mag length mismatch".to_string());
    }
    let mut records: Vec<(u32, u32, u8, [u8; 6])> = Vec::with_capacity(ra_deg.len());
    for i in 0..ra_deg.len() {
        let (ra, dec, m) = (ra_deg[i], dec_deg[i], mag[i]);
        if ra.is_finite() && dec.is_finite() && m.is_finite() {
            let (bytes, dec_q, ra_q, mag_q) = encode_star_6b(ra, dec, m);
            records.push((dec_q, ra_q, mag_q, bytes));
        }
    }
    records.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let n_stars = records.len();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }

    let tmp_path = path.with_extension("astidx.tmp");
    {
        let mut f =
            File::create(&tmp_path).map_err(|e| format!("create temp index failed: {e}"))?;
        let mut hdr = [0_u8; INDEX_HEADER_BYTES];
        hdr[0..8].copy_from_slice(INDEX_MAGIC);
        hdr[8..12].copy_from_slice(&1_u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&(n_stars as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&(INDEX_HEADER_BYTES as u64).to_le_bytes());
        hdr[24..28].copy_from_slice(&1_u32.to_le_bytes());
        f.write_all(&hdr)
            .map_err(|e| format!("write header failed: {e}"))?;
        let mut buf = Vec::with_capacity(n_stars * INDEX_RECORD_BYTES);
        for (_, _, _, bytes) in &records {
            buf.extend_from_slice(bytes);
        }
        f.write_all(&buf)
            .map_err(|e| format!("write records failed: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("sync index failed: {e}"))?;
    }
    fs::rename(&tmp_path, path).map_err(|e| format!("atomic rename failed: {e}"))?;
    // Invalidate any stale singleton entry for the same path
    let key = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if let Ok(mut guard) = mmap_cache().lock() {
        guard.remove(&key);
        guard.remove(path);
    }
    Ok(n_stars)
}

pub fn open_or_get_mmap_index(path: &Path) -> Result<(Arc<MmapStarIndex>, bool, f64), String> {
    let t0 = Instant::now();
    let key = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    {
        let guard = mmap_cache()
            .lock()
            .map_err(|_| "mmap singleton cache lock poisoned".to_string())?;
        if let Some(existing) = guard.get(&key) {
            return Ok((
                Arc::clone(existing),
                true,
                t0.elapsed().as_secs_f64() * 1000.0,
            ));
        }
    }

    let file = File::open(&key).map_err(|e| format!("open star index failed: {e}"))?;
    // SAFETY: `.astidx` files are written atomically and opened read-only for immutable memory mapping.
    // The header magic, offsets, and total file size are verified immediately before any slice access.
    #[allow(unsafe_code)]
    let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("memmap2::Mmap::map failed: {e}"))? };

    if mmap.len() < INDEX_HEADER_BYTES {
        return Err("Invalid .astidx header size".to_string());
    }
    let magic = &mmap[0..8];
    if magic != INDEX_MAGIC && magic != INDEX_MAGIC_V2 {
        return Err("Invalid .astidx header magic".to_string());
    }
    let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
    if version != 1 && version != 2 {
        return Err(format!("Unsupported .astidx version: {version}"));
    }
    let flags = u32::from_le_bytes(mmap[24..28].try_into().unwrap());
    let (record_bytes, color_mode) = if version == 1 {
        (INDEX_RECORD_BYTES, ColorMode::None)
    } else if (flags & FLAG_COLOR_TEFF) != 0 {
        (INDEX_RECORD_BYTES_V2, ColorMode::TeffKelvin)
    } else if (flags & FLAG_COLOR_BPRP) != 0 {
        (INDEX_RECORD_BYTES_V2, ColorMode::BpRpMilli)
    } else {
        (INDEX_RECORD_BYTES, ColorMode::None)
    };
    let n_stars = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;
    let star_offset = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
    let needed = star_offset
        .checked_add(n_stars * record_bytes)
        .ok_or_else(|| "star index size overflow".to_string())?;
    if mmap.len() < needed {
        return Err(format!(
            "Truncated .astidx file: len {} < required {}",
            mmap.len(),
            needed
        ));
    }

    let entry = Arc::new(MmapStarIndex {
        mmap,
        n_stars,
        version,
        record_bytes,
        color_mode,
        star_offset,
    });
    let mut guard = mmap_cache()
        .lock()
        .map_err(|_| "mmap singleton cache lock poisoned".to_string())?;
    guard.insert(key, Arc::clone(&entry));
    Ok((entry, false, t0.elapsed().as_secs_f64() * 1000.0))
}

#[inline]
fn radec_to_vec3(ra_deg: f64, dec_deg: f64) -> [f64; 3] {
    let ra = ra_deg.to_radians();
    let dec = dec_deg.to_radians();
    let cd = dec.cos();
    [cd * ra.cos(), cd * ra.sin(), dec.sin()]
}

impl MmapStarIndex {
    fn dec_q_at(&self, idx: usize) -> u32 {
        let off = self.star_offset + idx * self.record_bytes;
        let b = &self.mmap[off..off + INDEX_RECORD_BYTES];
        let word = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], 0, 0]);
        ((word >> 20) & 0xF_FFFF) as u32
    }

    fn lower_bound_dec_q(&self, target: u32) -> usize {
        let mut lo = 0_usize;
        let mut hi = self.n_stars;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.dec_q_at(mid) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    pub fn query_cone(
        &self,
        ra_deg: f64,
        dec_deg: f64,
        radius_deg: f64,
        max_stars: usize,
    ) -> Vec<(f64, f64, f64)> {
        self.query_cone_color(ra_deg, dec_deg, radius_deg, max_stars)
            .into_iter()
            .map(|(ra, dec, mag, _, _)| (ra, dec, mag))
            .collect()
    }

    pub fn query_cone_color(
        &self,
        ra_deg: f64,
        dec_deg: f64,
        radius_deg: f64,
        max_stars: usize,
    ) -> Vec<(f64, f64, f64, f64, f64)> {
        if self.n_stars == 0 || radius_deg <= 0.0 {
            return Vec::new();
        }
        let dec_lo = (dec_deg - radius_deg).clamp(-90.0, 90.0);
        let dec_hi = (dec_deg + radius_deg).clamp(-90.0, 90.0);
        let dq_lo = (((dec_lo + 90.0) / 180.0) * Q20_MAX)
            .floor()
            .clamp(0.0, Q20_MAX) as u32;
        let dq_hi = (((dec_hi + 90.0) / 180.0) * Q20_MAX)
            .ceil()
            .clamp(0.0, Q20_MAX) as u32;

        let i_start = self.lower_bound_dec_q(dq_lo);
        let i_end = self.lower_bound_dec_q(dq_hi.saturating_add(1));

        let center = radec_to_vec3(ra_deg.rem_euclid(360.0), dec_deg.clamp(-90.0, 90.0));
        let max_chord2 = {
            let half = (radius_deg.min(180.0).to_radians() * 0.5).sin();
            4.0 * half * half
        };

        let mut hits: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        for idx in i_start..i_end {
            let off = self.star_offset + idx * self.record_bytes;
            let rec = &self.mmap[off..off + self.record_bytes];
            let (s_ra, s_dec, s_mag, _) = decode_star_6b(&rec[..INDEX_RECORD_BYTES]);
            let p = radec_to_vec3(s_ra, s_dec);
            let dx = p[0] - center[0];
            let dy = p[1] - center[1];
            let dz = p[2] - center[2];
            if dx * dx + dy * dy + dz * dz <= max_chord2 {
                let (bp_rp, teff_k) = decode_color_2b(rec, self.color_mode);
                hits.push((s_ra, s_dec, s_mag, bp_rp, teff_k));
            }
        }
        hits.sort_unstable_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then(a.1.total_cmp(&b.1))
                .then(a.0.total_cmp(&b.0))
        });
        if max_stars > 0 && hits.len() > max_stars {
            hits.truncate(max_stars);
        }
        hits
    }
}

/// Dominance Distance star selection (clean-room skyshot-solver Apache-2.0 pattern).
///
/// For each star `i`, `d_i = min_{j : flux[j] > flux[i]} hypot(x_i - x_j, y_i - y_j)`.
/// The globally brightest star receives the bounding-box diagonal. Ranking is
/// invariant under any strictly monotone brightness transformation (exposure/gain).
pub fn select_dominance_stars_core(
    xy: &[(f64, f64)],
    flux: &[f64],
    max_stars: usize,
) -> Result<(Vec<usize>, Vec<f64>), String> {
    if xy.len() != flux.len() {
        return Err("xy and flux length mismatch".to_string());
    }
    let n = xy.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut order: Vec<usize> = Vec::with_capacity(n);
    for (i, (&(x, y), &f)) in xy.iter().zip(flux.iter()).enumerate() {
        if x.is_finite() && y.is_finite() && f.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            order.push(i);
        }
    }
    if order.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let diag = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2))
        .sqrt()
        .max(1.0);
    // Descending by flux; ties broken deterministically by original index
    order.sort_unstable_by(|&a, &b| flux[b].total_cmp(&flux[a]).then(a.cmp(&b)));

    let m = order.len();
    let mut dom = vec![diag; m];
    for rank in 1..m {
        let i = order[rank];
        let (xi, yi) = xy[i];
        let fi = flux[i];
        let mut best_d2 = f64::INFINITY;
        for &j in &order[0..rank] {
            if flux[j] > fi {
                let dx = xi - xy[j].0;
                let dy = yi - xy[j].1;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        dom[rank] = if best_d2.is_finite() {
            best_d2.sqrt()
        } else {
            diag
        };
    }

    let mut paired: Vec<(usize, f64, f64)> = order
        .into_iter()
        .zip(dom)
        .map(|(idx, d)| (idx, d, flux[idx]))
        .collect();
    paired.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then(b.2.total_cmp(&a.2))
            .then(a.0.cmp(&b.0))
    });

    let keep = if max_stars > 0 {
        paired.len().min(max_stars)
    } else {
        paired.len()
    };
    let out_idx = paired[..keep].iter().map(|p| p.0).collect();
    let out_dom = paired[..keep].iter().map(|p| p.1).collect();
    Ok((out_idx, out_dom))
}

#[derive(Clone, Copy)]
struct Quad4 {
    idx: [usize; 4],
    feats: [f64; 4], // (rx, ry, sx, sy) normalized to longest diagonal AB=(-0.5,0)..(+0.5,0)
}

fn push_canonical_quad(pts: &[(f64, f64)], ids: [usize; 4], quads: &mut Vec<Quad4>) {
    let mut best_d2 = -1.0_f64;
    let mut a_pos = 0_usize;
    let mut b_pos = 1_usize;
    for p in 0..4 {
        for q in (p + 1)..4 {
            let dx = pts[ids[q]].0 - pts[ids[p]].0;
            let dy = pts[ids[q]].1 - pts[ids[p]].1;
            let d2 = dx * dx + dy * dy;
            if d2 > best_d2 {
                best_d2 = d2;
                a_pos = p;
                b_pos = q;
            }
        }
    }
    let len = best_d2.sqrt();
    if len < 1e-6 {
        return;
    }
    let ax = pts[ids[a_pos]].0;
    let ay = pts[ids[a_pos]].1;
    let bx = pts[ids[b_pos]].0;
    let by = pts[ids[b_pos]].1;
    let ux = (bx - ax) / len;
    let uy = (by - ay) / len;
    let vx = -uy;
    let vy = ux;
    let mx = 0.5 * (ax + bx);
    let my = 0.5 * (ay + by);

    let mut rem = [0_usize; 2];
    let mut rc = 0_usize;
    for (p, &id_val) in ids.iter().enumerate() {
        if p != a_pos && p != b_pos {
            rem[rc] = id_val;
            rc += 1;
        }
    }
    let proj = |pt: (f64, f64)| -> (f64, f64) {
        let dx = pt.0 - mx;
        let dy = pt.1 - my;
        ((dx * ux + dy * uy) / len, (dx * vx + dy * vy) / len)
    };
    let mut p1 = proj(pts[rem[0]]);
    let mut p2 = proj(pts[rem[1]]);
    let (mut ia, mut ib, mut ic, mut id) = (ids[a_pos], ids[b_pos], rem[0], rem[1]);
    if (p1.0, p1.1) > (p2.0, p2.1) {
        std::mem::swap(&mut p1, &mut p2);
        std::mem::swap(&mut ic, &mut id);
    }
    if p1.0 + p2.0 < 0.0 {
        std::mem::swap(&mut ia, &mut ib);
        p1 = (-p1.0, -p1.1);
        p2 = (-p2.0, -p2.1);
        std::mem::swap(&mut p1, &mut p2);
        std::mem::swap(&mut ic, &mut id);
    }
    quads.push(Quad4 {
        idx: [ia, ib, ic, id],
        feats: [p1.0, p1.1, p2.0, p2.1],
    });
}

fn build_norm_quads(pts: &[(f64, f64)], k_nbrs: usize, max_quads: usize) -> Vec<Quad4> {
    let n = pts.len().min(180);
    if n < 4 {
        return Vec::new();
    }
    let k_eff = k_nbrs.max(4).min(n - 1);
    let mut seen: std::collections::HashSet<[usize; 4]> = std::collections::HashSet::new();
    let mut quads = Vec::new();
    let mut dists: Vec<(f64, usize)> = Vec::with_capacity(n);

    'outer: for i in 0..n {
        dists.clear();
        let (xi, yi) = pts[i];
        for (j, &(xj, yj)) in pts[..n].iter().enumerate() {
            if i != j {
                let dx = xj - xi;
                let dy = yj - yi;
                dists.push((dx * dx + dy * dy, j));
            }
        }
        dists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let nbrs: Vec<usize> = dists[..k_eff].iter().map(|d| d.1).collect();
        for a in 0..nbrs.len() {
            for b in (a + 1)..nbrs.len() {
                for c in (b + 1)..nbrs.len() {
                    let mut key = [i, nbrs[a], nbrs[b], nbrs[c]];
                    key.sort_unstable();
                    if seen.insert(key) {
                        push_canonical_quad(pts, key, &mut quads);
                        if quads.len() >= max_quads {
                            break 'outer;
                        }
                    }
                }
            }
        }
    }
    quads
}

#[inline]
fn radec_to_tangent_arcsec(
    ra_deg: f64,
    dec_deg: f64,
    ra0_deg: f64,
    dec0_deg: f64,
) -> Option<(f64, f64)> {
    let ra = ra_deg.to_radians();
    let dec = dec_deg.to_radians();
    let ra0 = ra0_deg.to_radians();
    let dec0 = dec0_deg.to_radians();
    let cos_dec = dec.cos();
    let sin_dec = dec.sin();
    let cos_dec0 = dec0.cos();
    let sin_dec0 = dec0.sin();
    let d_ra = ra - ra0;
    let denom = sin_dec0 * sin_dec + cos_dec0 * cos_dec * d_ra.cos();
    if denom <= 0.05 {
        return None;
    }
    let rad_to_arcsec = 180.0 * 3600.0 / PI;
    let xi = (cos_dec * d_ra.sin()) / denom * rad_to_arcsec;
    let eta = (cos_dec0 * sin_dec - sin_dec0 * cos_dec * d_ra.cos()) / denom * rad_to_arcsec;
    Some((xi, eta))
}

#[inline]
fn tangent_arcsec_to_radec(
    xi_arcsec: f64,
    eta_arcsec: f64,
    ra0_deg: f64,
    dec0_deg: f64,
) -> (f64, f64) {
    let arcsec_to_rad = PI / (180.0 * 3600.0);
    let x = xi_arcsec * arcsec_to_rad;
    let y = eta_arcsec * arcsec_to_rad;
    let ra0 = ra0_deg.to_radians();
    let dec0 = dec0_deg.to_radians();
    let rho = (x * x + y * y).sqrt();
    if rho < 1e-12 {
        return (ra0_deg.rem_euclid(360.0), dec0_deg);
    }
    let c = rho.atan();
    let (sin_c, cos_c) = (c.sin(), c.cos());
    let dec = (cos_c * dec0.sin() + (y * sin_c * dec0.cos()) / rho).asin();
    let ra = ra0 + (x * sin_c).atan2(rho * dec0.cos() * cos_c - y * sin_c * dec0.sin());
    (ra.to_degrees().rem_euclid(360.0), dec.to_degrees())
}

/// Fit 2D linear affine `(tx, ty) = M * (ix, iy) + t` (2x3 row-major) using ordinary least squares.
fn fit_affine_2d(src: &[(f64, f64)], dst: &[(f64, f64)]) -> Option<[f64; 6]> {
    if src.len() < 3 || src.len() != dst.len() {
        return None;
    }
    let mut xtx = [[0.0_f64; 3]; 3];
    let mut xty_x = [0.0_f64; 3];
    let mut xty_y = [0.0_f64; 3];
    for (&(x, y), &(u, v)) in src.iter().zip(dst.iter()) {
        let row = [x, y, 1.0];
        for r in 0..3 {
            xty_x[r] += row[r] * u;
            xty_y[r] += row[r] * v;
            for c in 0..3 {
                xtx[r][c] += row[r] * row[c];
            }
        }
    }
    let solve_3x3 = |mut a: [[f64; 3]; 3], mut b: [f64; 3]| -> Option<[f64; 3]> {
        for col in 0..3 {
            let mut piv = col;
            for r in (col + 1)..3 {
                if a[r][col].abs() > a[piv][col].abs() {
                    piv = r;
                }
            }
            if a[piv][col].abs() < 1e-12 {
                return None;
            }
            a.swap(col, piv);
            b.swap(col, piv);
            let div = a[col][col];
            for slot in a[col].iter_mut().skip(col) {
                *slot /= div;
            }
            b[col] /= div;
            for r in 0..3 {
                if r != col {
                    let f = a[r][col];
                    for k in col..3 {
                        a[r][k] -= f * a[col][k];
                    }
                    b[r] -= f * b[col];
                }
            }
        }
        Some(b)
    };
    let cx = solve_3x3(xtx, xty_x)?;
    let cy = solve_3x3(xtx, xty_y)?;
    Some([cx[0], cx[1], cx[2], cy[0], cy[1], cy[2]])
}

#[derive(Debug, Clone)]
pub struct MemmapSolveOutcome {
    pub status: String,
    pub crval_ra: f64,
    pub crval_dec: f64,
    pub crpix_x: f64,
    pub crpix_y: f64,
    pub cd: [[f64; 2]; 2],
    pub scale_arcsec: f64,
    pub rms_arcsec: f64,
    pub n_matches: usize,
    pub decoy_verdict: String,
    pub decoy_p: f64,
    pub elapsed_ms: f64,
    pub index_already_loaded: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn solve_plate_memmap_core(
    index_path: &Path,
    img_xy: &[(f64, f64)],
    img_flux: &[f64],
    img_height: usize,
    img_width: usize,
    seed_ra_deg: f64,
    seed_dec_deg: f64,
    pixel_scale_arcsec: Option<f64>,
    scale_tolerance: f64,
    search_radius_deg: f64,
    max_stars: usize,
    deadline_ms: u64,
) -> Result<MemmapSolveOutcome, String> {
    let t0 = Instant::now();
    let deadline_reached =
        || -> bool { (t0.elapsed().as_secs_f64() * 1000.0) >= (deadline_ms as f64) };
    let abort_deadline = |already_loaded: bool| MemmapSolveOutcome {
        status: "wcs_deadline_exceeded".to_string(),
        crval_ra: 0.0,
        crval_dec: 0.0,
        crpix_x: 0.0,
        crpix_y: 0.0,
        cd: [[0.0; 2]; 2],
        scale_arcsec: 0.0,
        rms_arcsec: 0.0,
        n_matches: 0,
        decoy_verdict: "unknown".to_string(),
        decoy_p: 1.0,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        index_already_loaded: already_loaded,
    };

    if deadline_ms == 0 {
        return Ok(abort_deadline(false));
    }

    let (idx, already_loaded, _) = open_or_get_mmap_index(index_path)?;
    if deadline_reached() {
        return Ok(abort_deadline(already_loaded));
    }
    if img_xy.len() < 4 || img_xy.len() != img_flux.len() {
        return Err("wcs_few_stars: need at least 4 detected stars".to_string());
    }

    let cone = idx.query_cone(seed_ra_deg, seed_dec_deg, search_radius_deg, 500);
    if cone.len() < 4 {
        return Err("wcs_no_catalog: fewer than 4 catalog stars in cone".to_string());
    }
    if deadline_reached() {
        return Ok(abort_deadline(already_loaded));
    }

    // Dominance selection on detections
    let keep_stars = max_stars.clamp(12, 48);
    let (det_order, _) = select_dominance_stars_core(img_xy, img_flux, keep_stars)?;
    let det_pts: Vec<(f64, f64)> = det_order.iter().map(|&i| img_xy[i]).collect();

    // Tangent-plane projection & dominance selection on catalog cone stars
    let mut cat_tan_all = Vec::with_capacity(cone.len());
    let mut cat_flux_all = Vec::with_capacity(cone.len());
    let mut cat_radec_all = Vec::with_capacity(cone.len());
    for &(ra, dec, mag) in &cone {
        if let Some(tan) = radec_to_tangent_arcsec(ra, dec, seed_ra_deg, seed_dec_deg) {
            cat_tan_all.push(tan);
            cat_flux_all.push(10.0_f64.powf(-0.4 * mag));
            cat_radec_all.push((ra, dec));
        }
    }
    let (cat_order, _) =
        select_dominance_stars_core(&cat_tan_all, &cat_flux_all, (keep_stars * 4).clamp(64, 160))?;
    let cat_pts: Vec<(f64, f64)> = cat_order.iter().map(|&i| cat_tan_all[i]).collect();

    let img_quads = build_norm_quads(&det_pts, 8, 2500);
    let mut cat_quads = build_norm_quads(&cat_pts, 9, 8000);
    if img_quads.is_empty() || cat_quads.is_empty() {
        return Err("wcs_few_quads: insufficient quads for solve".to_string());
    }
    cat_quads.sort_unstable_by(|a, b| a.feats[0].total_cmp(&b.feats[0]));

    let mut best_fit: Option<(usize, f64, [f64; 6])> = None;
    let feat_tol = 0.015_f64;
    let clip_arcsec = 18.0_f64;
    let clip_arcsec2 = clip_arcsec * clip_arcsec;

    'search: for iq in &img_quads {
        if deadline_reached() {
            return Ok(abort_deadline(already_loaded));
        }
        let img4 = [
            det_pts[iq.idx[0]],
            det_pts[iq.idx[1]],
            det_pts[iq.idx[2]],
            det_pts[iq.idx[3]],
        ];
        let lo = cat_quads.partition_point(|c| c.feats[0] < iq.feats[0] - feat_tol);
        for cq in &cat_quads[lo..] {
            if cq.feats[0] > iq.feats[0] + feat_tol {
                break;
            }
            if (iq.feats[1] - cq.feats[1]).abs() > feat_tol
                || (iq.feats[2] - cq.feats[2]).abs() > feat_tol
                || (iq.feats[3] - cq.feats[3]).abs() > feat_tol
            {
                continue;
            }
            let cat4 = [
                cat_pts[cq.idx[0]],
                cat_pts[cq.idx[1]],
                cat_pts[cq.idx[2]],
                cat_pts[cq.idx[3]],
            ];
            let Some(m) = fit_affine_2d(&img4, &cat4) else {
                continue;
            };
            // Goniometric scale & orthogonality sanity check
            let sx = (m[0] * m[0] + m[3] * m[3]).sqrt();
            let sy = (m[1] * m[1] + m[4] * m[4]).sqrt();
            if sx < 0.05 || sy < 0.05 || (sx / sy - 1.0).abs() > 0.12 {
                continue;
            }
            let scale_mean = 0.5 * (sx + sy);
            if let Some(ref_scale) = pixel_scale_arcsec
                && (scale_mean - ref_scale).abs() > scale_tolerance * ref_scale
            {
                continue;
            }

            let mut matched_src = Vec::new();
            let mut matched_dst = Vec::new();
            for &p in &det_pts {
                let tx = m[0] * p.0 + m[1] * p.1 + m[2];
                let ty = m[3] * p.0 + m[4] * p.1 + m[5];
                let mut best_d2 = f64::INFINITY;
                let mut best_c = (0.0, 0.0);
                for &cp in &cat_tan_all {
                    let dx = tx - cp.0;
                    let dy = ty - cp.1;
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_c = cp;
                    }
                }
                if best_d2 <= clip_arcsec2 {
                    matched_src.push(p);
                    matched_dst.push(best_c);
                }
            }
            if matched_src.len() < 4 {
                continue;
            }
            let Some(refit) = fit_affine_2d(&matched_src, &matched_dst) else {
                continue;
            };
            let mut sum_d2 = 0.0_f64;
            for (p, cp) in matched_src.iter().zip(matched_dst.iter()) {
                let tx = refit[0] * p.0 + refit[1] * p.1 + refit[2];
                let ty = refit[3] * p.0 + refit[4] * p.1 + refit[5];
                let dx = tx - cp.0;
                let dy = ty - cp.1;
                sum_d2 += dx * dx + dy * dy;
            }
            let rms = (sum_d2 / matched_src.len() as f64).sqrt();
            let replace = match best_fit {
                None => true,
                Some((bn, brms, _)) => {
                    matched_src.len() > bn || (matched_src.len() == bn && rms < brms)
                }
            };
            if replace {
                best_fit = Some((matched_src.len(), rms, refit));
            }
            if matched_src.len() >= det_pts.len().min(20) && rms < 1.5 {
                break 'search;
            }
        }
    }

    let Some((mut n_matches, mut rms_arcsec, mut sol)) = best_fit else {
        return Ok(MemmapSolveOutcome {
            status: "wcs_no_match".to_string(),
            crval_ra: 0.0,
            crval_dec: 0.0,
            crpix_x: 0.0,
            crpix_y: 0.0,
            cd: [[0.0; 2]; 2],
            scale_arcsec: 0.0,
            rms_arcsec: 0.0,
            n_matches: 0,
            decoy_verdict: "unknown".to_string(),
            decoy_p: 1.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            index_already_loaded: already_loaded,
        });
    };

    let crpix_x = (img_width as f64 + 1.0) * 0.5;
    let crpix_y = (img_height as f64 + 1.0) * 0.5;
    let cx0 = crpix_x - 1.0;
    let cy0 = crpix_y - 1.0;
    let xi0 = sol[0] * cx0 + sol[1] * cy0 + sol[2];
    let eta0 = sol[3] * cx0 + sol[4] * cy0 + sol[5];
    let (mut crval_ra, mut crval_dec) =
        tangent_arcsec_to_radec(xi0, eta0, seed_ra_deg, seed_dec_deg);

    // Final full-frame refit across ALL `img_xy` stars in the `(crval_ra, crval_dec)` tangent plane
    // to eliminate tilt / projection drift across wide Seestar FOVs.
    let ref_tan: Vec<((f64, f64), (f64, f64))> = cat_radec_all
        .iter()
        .filter_map(|&(ra, dec)| {
            radec_to_tangent_arcsec(ra, dec, crval_ra, crval_dec).map(|t| (t, (ra, dec)))
        })
        .collect();
    let mut all_src = Vec::with_capacity(img_xy.len());
    let mut all_dst = Vec::with_capacity(img_xy.len());
    let tight_clip2 = 8.0 * 8.0;
    for &(px, py) in img_xy {
        let xi_s = sol[0] * px + sol[1] * py + sol[2];
        let eta_s = sol[3] * px + sol[4] * py + sol[5];
        let (ra_p, dec_p) = tangent_arcsec_to_radec(xi_s, eta_s, seed_ra_deg, seed_dec_deg);
        if let Some((tx, ty)) = radec_to_tangent_arcsec(ra_p, dec_p, crval_ra, crval_dec) {
            let mut best_d2 = f64::INFINITY;
            let mut best_c = (0.0, 0.0);
            for &(ct, _) in &ref_tan {
                let dx = tx - ct.0;
                let dy = ty - ct.1;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = ct;
                }
            }
            if best_d2 <= tight_clip2 {
                all_src.push((px - cx0, py - cy0));
                all_dst.push(best_c);
            }
        }
    }
    if all_src.len() >= 6
        && let Some(full_sol) = fit_affine_2d(&all_src, &all_dst)
    {
        let (nc_ra, nc_dec) =
            tangent_arcsec_to_radec(full_sol[2], full_sol[5], crval_ra, crval_dec);
        crval_ra = nc_ra;
        crval_dec = nc_dec;
        sol = [
            full_sol[0],
            full_sol[1],
            -full_sol[0] * cx0 - full_sol[1] * cy0,
            full_sol[3],
            full_sol[4],
            -full_sol[3] * cx0 - full_sol[4] * cy0,
        ];
        n_matches = all_src.len();
        let mut s2 = 0.0_f64;
        for (p, cp) in all_src.iter().zip(all_dst.iter()) {
            let dx = (full_sol[0] * p.0 + full_sol[1] * p.1 + full_sol[2]) - cp.0;
            let dy = (full_sol[3] * p.0 + full_sol[4] * p.1 + full_sol[5]) - cp.1;
            s2 += dx * dx + dy * dy;
        }
        rms_arcsec = (s2 / all_src.len() as f64).sqrt();
    }

    let cd = [
        [sol[0] / 3600.0, sol[1] / 3600.0],
        [sol[3] / 3600.0, sol[4] / 3600.0],
    ];
    let scale_x = (sol[0] * sol[0] + sol[3] * sol[3]).sqrt();
    let scale_y = (sol[1] * sol[1] + sol[4] * sol[4]).sqrt();
    let scale_arcsec = 0.5 * (scale_x + scale_y);

    // AP-32 Decoy-Poisson validation on solved coordinates
    let mut sky_ra = Vec::with_capacity(img_xy.len());
    let mut sky_dec = Vec::with_capacity(img_xy.len());
    for &(px, py) in img_xy {
        let xi = sol[0] * (px - cx0) + sol[1] * (py - cy0);
        let eta = sol[3] * (px - cx0) + sol[4] * (py - cy0);
        let (ra, dec) = tangent_arcsec_to_radec(xi, eta, crval_ra, crval_dec);
        sky_ra.push(ra);
        sky_dec.push(dec);
    }
    let cat_ra_vec: Vec<f64> = cat_radec_all.iter().map(|c| c.0).collect();
    let cat_dec_vec: Vec<f64> = cat_radec_all.iter().map(|c| c.1).collect();
    let (decoy_verdict, _, _, decoy_p, _, _) = decoy_poisson_wcs_check_core(
        &sky_ra,
        &sky_dec,
        &cat_ra_vec,
        &cat_dec_vec,
        (3.0 * scale_arcsec).max(3.0),
        60.0,
        0.01,
        10,
        4,
    )?;

    let status = if decoy_verdict == "bad" {
        "wcs_decoy_rejected".to_string()
    } else {
        "ok".to_string()
    };

    Ok(MemmapSolveOutcome {
        status,
        crval_ra,
        crval_dec,
        crpix_x,
        crpix_y,
        cd,
        scale_arcsec,
        rms_arcsec,
        n_matches,
        decoy_verdict,
        decoy_p,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        index_already_loaded: already_loaded,
    })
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
#[pyfunction]
pub fn build_star_index_rs<'py>(
    path: &str,
    ra_deg: PyReadonlyArray1<'py, f64>,
    dec_deg: PyReadonlyArray1<'py, f64>,
    mag: PyReadonlyArray1<'py, f64>,
) -> PyResult<usize> {
    let ra_s = ra_deg.as_slice()?;
    let dec_s = dec_deg.as_slice()?;
    let mag_s = mag.as_slice()?;
    build_star_index_file_core(Path::new(path), ra_s, dec_s, mag_s)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (path, ra_deg, dec_deg, mag, bp_rp=None, teff_k=None))]
pub fn build_star_index_v2_rs<'py>(
    path: &str,
    ra_deg: PyReadonlyArray1<'py, f64>,
    dec_deg: PyReadonlyArray1<'py, f64>,
    mag: PyReadonlyArray1<'py, f64>,
    bp_rp: Option<PyReadonlyArray1<'py, f64>>,
    teff_k: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<usize> {
    let ra_s = ra_deg.as_slice()?;
    let dec_s = dec_deg.as_slice()?;
    let mag_s = mag.as_slice()?;
    let bp_s = bp_rp.as_ref().map(|a| a.as_slice()).transpose()?;
    let teff_s = teff_k.as_ref().map(|a| a.as_slice()).transpose()?;
    build_star_index_v2_file_core(Path::new(path), ra_s, dec_s, mag_s, bp_s, teff_s)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn open_star_index_mmap_rs<'py>(py: Python<'py>, path: &str) -> PyResult<Py<PyAny>> {
    let (idx, already_loaded, init_ms) = open_or_get_mmap_index(Path::new(path))
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("path", path)?;
    d.set_item("n_stars", idx.n_stars)?;
    d.set_item("version", idx.version)?;
    d.set_item(
        "color_mode",
        match idx.color_mode {
            ColorMode::None => "none",
            ColorMode::BpRpMilli => "bp_rp",
            ColorMode::TeffKelvin => "teff_k",
        },
    )?;
    d.set_item("already_loaded", already_loaded)?;
    d.set_item("init_ms", init_ms)?;
    Ok(d.into_any().unbind())
}

#[cfg(feature = "python-module")]
#[pyfunction]
pub fn clear_star_index_mmap_cache_rs() -> usize {
    if let Ok(mut guard) = mmap_cache().lock() {
        let count = guard.len();
        guard.clear();
        count
    } else {
        0
    }
}

#[cfg(feature = "python-module")]
type ConeQueryArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[cfg(feature = "python-module")]
type ConeQueryColorArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[cfg(feature = "python-module")]
type DominanceArrays<'py> = (Bound<'py, PyArray1<usize>>, Bound<'py, PyArray1<f64>>);

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (path, ra_deg, dec_deg, radius_deg, max_stars=500))]
pub fn query_star_index_cone_rs<'py>(
    py: Python<'py>,
    path: &str,
    ra_deg: f64,
    dec_deg: f64,
    radius_deg: f64,
    max_stars: usize,
) -> PyResult<ConeQueryArrays<'py>> {
    let (idx, _, _) = open_or_get_mmap_index(Path::new(path))
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let hits = idx.query_cone(ra_deg, dec_deg, radius_deg, max_stars);
    let mut ra_v = Vec::with_capacity(hits.len());
    let mut dec_v = Vec::with_capacity(hits.len());
    let mut mag_v = Vec::with_capacity(hits.len());
    for (r, d, m) in hits {
        ra_v.push(r);
        dec_v.push(d);
        mag_v.push(m);
    }
    Ok((
        ra_v.into_pyarray(py),
        dec_v.into_pyarray(py),
        mag_v.into_pyarray(py),
    ))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (path, ra_deg, dec_deg, radius_deg, max_stars=500))]
pub fn query_star_index_cone_color_rs<'py>(
    py: Python<'py>,
    path: &str,
    ra_deg: f64,
    dec_deg: f64,
    radius_deg: f64,
    max_stars: usize,
) -> PyResult<ConeQueryColorArrays<'py>> {
    let (idx, _, _) = open_or_get_mmap_index(Path::new(path))
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let hits = idx.query_cone_color(ra_deg, dec_deg, radius_deg, max_stars);
    let mut ra_v = Vec::with_capacity(hits.len());
    let mut dec_v = Vec::with_capacity(hits.len());
    let mut mag_v = Vec::with_capacity(hits.len());
    let mut bprp_v = Vec::with_capacity(hits.len());
    let mut teff_v = Vec::with_capacity(hits.len());
    for (r, d, m, b, t) in hits {
        ra_v.push(r);
        dec_v.push(d);
        mag_v.push(m);
        bprp_v.push(b);
        teff_v.push(t);
    }
    Ok((
        ra_v.into_pyarray(py),
        dec_v.into_pyarray(py),
        mag_v.into_pyarray(py),
        bprp_v.into_pyarray(py),
        teff_v.into_pyarray(py),
    ))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[pyo3(signature = (xy, flux, max_stars=60))]
pub fn select_dominance_stars_rs<'py>(
    py: Python<'py>,
    xy: PyReadonlyArray2<'py, f64>,
    flux: PyReadonlyArray1<'py, f64>,
    max_stars: usize,
) -> PyResult<DominanceArrays<'py>> {
    let xy_arr = xy.as_array();
    let (n, c) = xy_arr.dim();
    if c != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "xy must have shape (N, 2)",
        ));
    }
    let pts: Vec<(f64, f64)> = (0..n).map(|i| (xy_arr[[i, 0]], xy_arr[[i, 1]])).collect();
    let flux_s = flux.as_slice()?;
    let (order, dom) = select_dominance_stars_core(&pts, flux_s, max_stars)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((order.into_pyarray(py), dom.into_pyarray(py)))
}

#[cfg(feature = "python-module")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (index_path, img_xy, img_flux, img_height, img_width, seed_ra_deg, seed_dec_deg, pixel_scale_arcsec=None, scale_tolerance=0.25, search_radius_deg=3.0, max_stars=36, deadline_ms=1500))]
pub fn solve_plate_memmap_rs<'py>(
    py: Python<'py>,
    index_path: &str,
    img_xy: PyReadonlyArray2<'py, f64>,
    img_flux: PyReadonlyArray1<'py, f64>,
    img_height: usize,
    img_width: usize,
    seed_ra_deg: f64,
    seed_dec_deg: f64,
    pixel_scale_arcsec: Option<f64>,
    scale_tolerance: f64,
    search_radius_deg: f64,
    max_stars: usize,
    deadline_ms: u64,
) -> PyResult<Py<PyAny>> {
    let xy_arr = img_xy.as_array();
    let (n, c) = xy_arr.dim();
    if c != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "img_xy must have shape (N, 2)",
        ));
    }
    let pts: Vec<(f64, f64)> = (0..n).map(|i| (xy_arr[[i, 0]], xy_arr[[i, 1]])).collect();
    let flux_v = img_flux.as_slice()?.to_vec();
    let res = py
        .detach(|| {
            solve_plate_memmap_core(
                Path::new(index_path),
                &pts,
                &flux_v,
                img_height,
                img_width,
                seed_ra_deg,
                seed_dec_deg,
                pixel_scale_arcsec,
                scale_tolerance,
                search_radius_deg,
                max_stars,
                deadline_ms,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let d = PyDict::new(py);
    d.set_item("status", res.status)?;
    d.set_item("crval_ra", res.crval_ra)?;
    d.set_item("crval_dec", res.crval_dec)?;
    d.set_item("crpix_x", res.crpix_x)?;
    d.set_item("crpix_y", res.crpix_y)?;
    d.set_item("cd1_1", res.cd[0][0])?;
    d.set_item("cd1_2", res.cd[0][1])?;
    d.set_item("cd2_1", res.cd[1][0])?;
    d.set_item("cd2_2", res.cd[1][1])?;
    d.set_item("scale_arcsec", res.scale_arcsec)?;
    d.set_item("rms_arcsec", res.rms_arcsec)?;
    d.set_item("n_matches", res.n_matches)?;
    d.set_item("decoy_verdict", res.decoy_verdict)?;
    d.set_item("decoy_p", res.decoy_p)?;
    d.set_item("elapsed_ms", res.elapsed_ms)?;
    d.set_item("index_already_loaded", res.index_already_loaded)?;
    Ok(d.into_any().unbind())
}

#[cfg(feature = "python-module")]
pub fn register_wcs_submodule(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "wcs")?;
    sub.add_function(wrap_pyfunction!(decoy_poisson_wcs_check_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(effective_focal_length_mm_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_star_index_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_star_index_v2_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(open_star_index_mmap_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(clear_star_index_mmap_cache_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(query_star_index_cone_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(query_star_index_cone_color_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(select_dominance_stars_rs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_plate_memmap_rs, &sub)?)?;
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

    #[test]
    fn test_dominance_distance_exposure_invariance() {
        let pts = vec![
            (10.0, 10.0),
            (14.0, 10.0),
            (50.0, 80.0),
            (80.0, 20.0),
            (95.0, 90.0),
        ];
        let flux_a: Vec<f64> = vec![1000.0, 800.0, 750.0, 600.0, 400.0];
        let flux_b: Vec<f64> = flux_a.iter().map(|&f| (f * 0.25).powf(0.85)).collect();
        let (ord_a, _) = select_dominance_stars_core(&pts, &flux_a, 5).unwrap();
        let (ord_b, _) = select_dominance_stars_core(&pts, &flux_b, 5).unwrap();
        assert_eq!(ord_a, ord_b);
        assert_eq!(ord_a[0], 0);
    }

    #[test]
    fn test_memmap_star_index_and_warm_solve_with_deadline() {
        let dir = std::env::temp_dir().join("astrostack_wcs_test");
        let idx_path = dir.join("test_patch.astidx");
        let seed_ra = 83.82_f64;
        let seed_dec = -5.39_f64;

        let mut cat_ra = Vec::new();
        let mut cat_dec = Vec::new();
        let mut cat_mag = Vec::new();
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for s in 0..120_usize {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let xi = (((state >> 32) as f64 / u32::MAX as f64) - 0.5) * 3200.0;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let eta = (((state >> 32) as f64 / u32::MAX as f64) - 0.5) * 3200.0;
            let (ra, dec) = tangent_arcsec_to_radec(xi, eta, seed_ra, seed_dec);
            cat_ra.push(ra);
            cat_dec.push(dec);
            cat_mag.push(8.0 + (s as f64) * 0.08);
        }
        let n = build_star_index_file_core(&idx_path, &cat_ra, &cat_dec, &cat_mag).unwrap();
        assert_eq!(n, 120);

        let (_, cached0, init_ms) = open_or_get_mmap_index(&idx_path).unwrap();
        assert!(!cached0);
        assert!(init_ms < 20.0);
        let (_, cached1, _) = open_or_get_mmap_index(&idx_path).unwrap();
        assert!(cached1);

        // Project top 18 catalog stars onto rotated 3.74"/px detector pixels
        let scale = 3.74_f64;
        let angle = 0.35_f64;
        let (ca, sa) = (angle.cos(), angle.sin());
        let mut img_xy = Vec::new();
        let mut img_flux = Vec::new();
        for i in 0..18_usize {
            let (xi, eta) =
                radec_to_tangent_arcsec(cat_ra[i], cat_dec[i], seed_ra, seed_dec).unwrap();
            let u = xi / scale;
            let v = eta / scale;
            let px = 540.0 + u * ca + v * sa;
            let py = 960.0 - u * sa + v * ca;
            img_xy.push((px, py));
            img_flux.push(10.0_f64.powf(-0.4 * cat_mag[i]) * 1e6);
        }

        let sol = solve_plate_memmap_core(
            &idx_path,
            &img_xy,
            &img_flux,
            1920,
            1080,
            seed_ra + 0.05,
            seed_dec - 0.04,
            Some(scale),
            0.25,
            3.0,
            24,
            1500,
        )
        .unwrap();
        assert_eq!(sol.status, "ok", "unexpected solve outcome: {:?}", sol);
        assert!(sol.n_matches >= 10);
        assert!((sol.scale_arcsec - scale).abs() < 0.05);
        assert!(sol.elapsed_ms < 500.0);

        // Hard deadline = 0 triggers immediate typed cancellation
        let aborted = solve_plate_memmap_core(
            &idx_path,
            &img_xy,
            &img_flux,
            1920,
            1080,
            seed_ra,
            seed_dec,
            Some(scale),
            0.25,
            3.0,
            24,
            0,
        )
        .unwrap();
        assert_eq!(aborted.status, "wcs_deadline_exceeded");
        let _ = fs::remove_file(&idx_path);
    }

    #[test]
    fn test_astidx02_bprp_and_teff_roundtrip_plus_v1_compat() {
        let dir = std::env::temp_dir().join("astrostack_wcs_v2_test");
        let p_bprp = dir.join("bprp.astidx");
        let p_teff = dir.join("teff.astidx");
        let ra = [10.0, 20.0, 30.0];
        let dec = [-5.0, 0.0, 5.0];
        let mag = [9.5, 11.2, 13.0];
        let bp_rp = [0.652, f64::NAN, 1.845];
        let teff = [5800.0, 0.0, 3950.0];

        assert_eq!(
            build_star_index_v2_file_core(&p_bprp, &ra, &dec, &mag, Some(&bp_rp), None).unwrap(),
            3
        );
        assert_eq!(fs::metadata(&p_bprp).unwrap().len(), 32 + 8 * 3);
        let (idx_b, _, _) = open_or_get_mmap_index(&p_bprp).unwrap();
        assert_eq!(idx_b.version, 2);
        assert_eq!(idx_b.color_mode, ColorMode::BpRpMilli);
        let hits_b = idx_b.query_cone_color(20.0, 0.0, 1.0, 10);
        assert_eq!(hits_b.len(), 1);
        assert!(hits_b[0].3.is_nan() && hits_b[0].4.is_nan());
        let hits_all = idx_b.query_cone_color(10.0, -5.0, 1.0, 10);
        assert!((hits_all[0].3 - 0.652).abs() < 0.002);
        assert!(hits_all[0].4.is_finite() && (hits_all[0].4 - 5750.0).abs() < 200.0);

        assert_eq!(
            build_star_index_v2_file_core(&p_teff, &ra, &dec, &mag, None, Some(&teff)).unwrap(),
            3
        );
        let (idx_t, _, _) = open_or_get_mmap_index(&p_teff).unwrap();
        assert_eq!(idx_t.color_mode, ColorMode::TeffKelvin);
        let ht0 = idx_t.query_cone_color(10.0, -5.0, 1.0, 10);
        assert!((ht0[0].4 - 5800.0).abs() < 1e-6);
        let ht1 = idx_t.query_cone_color(20.0, 0.0, 1.0, 10);
        assert!(ht1[0].4.is_nan());

        let _ = fs::remove_file(&p_bprp);
        let _ = fs::remove_file(&p_teff);
    }
}
