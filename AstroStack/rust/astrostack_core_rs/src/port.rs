//! Rust port of `src/astrostack/celestial/wcs_check.py` (delegating to `crate::wcs`).

#![forbid(unsafe_code)]

use crate::wcs::{decoy_poisson_wcs_check_core, effective_focal_length_mm_core};

fn extract_f64_scalar(v: &serde_json::Value) -> Result<f64, String> {
    match v {
        serde_json::Value::Null => Ok(f64::NAN),
        serde_json::Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        serde_json::Value::Number(n) => Ok(n.as_f64().unwrap_or(f64::NAN)),
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.eq_ignore_ascii_case("nan") {
                Ok(f64::NAN)
            } else if trimmed.eq_ignore_ascii_case("inf")
                || trimmed.eq_ignore_ascii_case("infinity")
            {
                Ok(f64::INFINITY)
            } else if trimmed.eq_ignore_ascii_case("-inf")
                || trimmed.eq_ignore_ascii_case("-infinity")
            {
                Ok(f64::NEG_INFINITY)
            } else {
                trimmed
                    .parse::<f64>()
                    .map_err(|_| format!("ValueError: could not convert string to float: '{s}'"))
            }
        }
        serde_json::Value::Object(map) => {
            if let Some(serde_json::Value::String(tag)) = map.get("$num") {
                match tag.as_str() {
                    "NaN" => Ok(f64::NAN),
                    "Infinity" => Ok(f64::INFINITY),
                    "-Infinity" => Ok(f64::NEG_INFINITY),
                    "-0" => Ok(-0.0),
                    _ => Err(format!("TypeError: invalid $num {tag}")),
                }
            } else {
                Err(
                    "TypeError: float() argument must be a string or a real number, not 'dict'"
                        .to_string(),
                )
            }
        }
        serde_json::Value::Array(_) => {
            Err("ValueError: setting an array element with a sequence.".to_string())
        }
    }
}

fn extract_f64_vec(v: &serde_json::Value) -> Result<Vec<f64>, String> {
    match v {
        serde_json::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(extract_f64_scalar(item)?);
            }
            Ok(out)
        }
        other => Ok(vec![extract_f64_scalar(other)?]),
    }
}

/// Port of `decoy_poisson_wcs_check` (`src/astrostack/celestial/wcs_check.py`).
#[allow(clippy::too_many_arguments)]
pub fn decoy_poisson_wcs_check(
    det_ra_deg: serde_json::Value,
    det_dec_deg: serde_json::Value,
    cat_ra_deg: serde_json::Value,
    cat_dec_deg: serde_json::Value,
    radius_arcsec: Option<f64>,
    offset_arcsec: Option<f64>,
    chance_p: Option<f64>,
    min_catalog_stars: Option<i64>,
    min_detections: Option<i64>,
) -> Result<serde_json::Value, String> {
    let det_ra = extract_f64_vec(&det_ra_deg)?;
    let det_dec = extract_f64_vec(&det_dec_deg)?;
    let cat_ra = extract_f64_vec(&cat_ra_deg)?;
    let cat_dec = extract_f64_vec(&cat_dec_deg)?;

    let (verdict, matched, chance, p, n_det, n_cat) = decoy_poisson_wcs_check_core(
        &det_ra,
        &det_dec,
        &cat_ra,
        &cat_dec,
        radius_arcsec.unwrap_or(3.0),
        offset_arcsec.unwrap_or(60.0),
        chance_p.unwrap_or(0.01),
        min_catalog_stars.unwrap_or(15),
        min_detections.unwrap_or(10),
    )
    .map_err(|e| format!("astrostack.errors.StackError: {e}"))?;

    Ok(serde_json::json!({
        "verdict": verdict,
        "matched": matched,
        "chance": chance,
        "p": p,
        "n_det": n_det,
        "n_cat": n_cat,
    }))
}

/// Port of `compute_effective_focal_length_mm` (`src/astrostack/celestial/wcs_check.py`).
pub fn compute_effective_focal_length_mm(
    plate_scale_arcsec_per_px: f64,
    pixel_size_um: f64,
) -> Result<f64, String> {
    effective_focal_length_mm_core(plate_scale_arcsec_per_px, pixel_size_um)
        .map_err(|e| format!("astrostack.errors.StackError: {e}"))
}
