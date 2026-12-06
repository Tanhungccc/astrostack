//! Python bindings for `src/astrostack/celestial/wcs_check.py`: generated from the signatures in `port.rs` by rust-anything.
//! Regenerate with `rust-anything refresh` after changing them.

#![deny(unsafe_code)]
#![allow(clippy::too_many_arguments)]
// Without the module (a front door links the crate as a plain library) nothing calls these.
#![cfg_attr(not(feature = "python-module"), allow(dead_code, unused_imports))]

use pyo3::prelude::*;

pub mod deconv;
pub mod finish;
pub mod fits_meta;
pub mod js;
pub mod port;
pub mod pyconv;
pub mod pynum;
pub mod quality;
pub mod registration;
pub mod star_detect;
pub mod wcs;

#[allow(unused_imports)]
use pynum::Num;

fn error(message: String) -> PyErr {
    use pyo3::exceptions as e;
    const ORIGINAL_PACKAGES: &[&str] = &["astrostack"];
    /// `Err("Kind: text")` for a `Kind` the match below does not know: a built-in exception's name or
    /// `package.module.Class`, called with the text. None when it names no `Exception` subclass or the
    /// class cannot be made from the text alone (its constructor takes more arguments).
    fn named_error(kind: &str, text: &str) -> Option<PyErr> {
        Python::attach(|py| {
            // Each dotted part must be a Python identifier, by Python's own rules (`str.isidentifier`).
            let identifier = |part: &str| {
                pyo3::types::PyString::new(py, part)
                    .call_method0("isidentifier")
                    .and_then(|ok| ok.extract::<bool>())
                    .unwrap_or(false)
            };
            if !kind.split('.').all(identifier) {
                return None;
            }
            let (module, name) = kind.rsplit_once('.').unwrap_or(("builtins", kind));
            let target_mod = if module == "builtins" {
                py.import("builtins").ok()?.into_any()
            } else {
                let sys_modules = py.import("sys").ok()?.getattr("modules").ok()?;
                let top = module.split('.').next().unwrap_or(module);
                match sys_modules.get_item(module) {
                    Ok(loaded) => loaded,
                    Err(_) if ORIGINAL_PACKAGES.contains(&top) => {
                        py.import(module).ok()?.into_any()
                    }
                    Err(_) => return None,
                }
            };
            let class = target_mod.getattr(name).ok()?;
            let class = class.cast_into::<pyo3::types::PyType>().ok()?;
            if !class
                .is_subclass_of::<pyo3::exceptions::PyException>()
                .ok()?
            {
                return None;
            }
            let value = class.call1((text,)).ok()?;
            if !value.is_instance(&class).ok()? {
                return None;
            }
            Some(PyErr::from_value(value))
        })
    }
    let (kind, text) = message.split_once(": ").unwrap_or(("", message.as_str()));
    let text = text.to_string();
    match kind {
        "TypeError" => e::PyTypeError::new_err(text),
        "KeyError" => e::PyKeyError::new_err(text),
        "IndexError" => e::PyIndexError::new_err(text),
        "OverflowError" => e::PyOverflowError::new_err(text),
        "ZeroDivisionError" => e::PyZeroDivisionError::new_err(text),
        "AttributeError" => e::PyAttributeError::new_err(text),
        "RuntimeError" => e::PyRuntimeError::new_err(text),
        "NotImplementedError" => e::PyNotImplementedError::new_err(text),
        "LookupError" => e::PyLookupError::new_err(text),
        "ArithmeticError" => e::PyArithmeticError::new_err(text),
        "UnicodeError" => e::PyUnicodeError::new_err(text),
        "ValueError" => e::PyValueError::new_err(text),
        _ => named_error(kind, &text).unwrap_or_else(|| e::PyValueError::new_err(message)),
    }
}

fn decoy_poisson_wcs_check_inner(
    det_ra_deg: Bound<'_, PyAny>,
    det_dec_deg: Bound<'_, PyAny>,
    cat_ra_deg: Bound<'_, PyAny>,
    cat_dec_deg: Bound<'_, PyAny>,
    radius_arcsec: Option<f64>,
    offset_arcsec: Option<f64>,
    chance_p: Option<f64>,
    min_catalog_stars: Option<i64>,
    min_detections: Option<i64>,
) -> Result<serde_json::Value, String> {
    let det_ra_deg: serde_json::Value = crate::pyconv::FromPy::from_py(&det_ra_deg)?;
    let det_dec_deg: serde_json::Value = crate::pyconv::FromPy::from_py(&det_dec_deg)?;
    let cat_ra_deg: serde_json::Value = crate::pyconv::FromPy::from_py(&cat_ra_deg)?;
    let cat_dec_deg: serde_json::Value = crate::pyconv::FromPy::from_py(&cat_dec_deg)?;
    let out = port::decoy_poisson_wcs_check(
        det_ra_deg,
        det_dec_deg,
        cat_ra_deg,
        cat_dec_deg,
        radius_arcsec,
        offset_arcsec,
        chance_p,
        min_catalog_stars,
        min_detections,
    )?;
    Ok(out)
}

/// `decoy_poisson_wcs_check`.
#[pyfunction]
#[pyo3(name = "decoy_poisson_wcs_check", signature = (det_ra_deg, det_dec_deg, cat_ra_deg, cat_dec_deg, *, radius_arcsec=None, offset_arcsec=None, chance_p=None, min_catalog_stars=None, min_detections=None))]
fn decoy_poisson_wcs_check(
    py: Python<'_>,
    det_ra_deg: Bound<'_, PyAny>,
    det_dec_deg: Bound<'_, PyAny>,
    cat_ra_deg: Bound<'_, PyAny>,
    cat_dec_deg: Bound<'_, PyAny>,
    radius_arcsec: Option<f64>,
    offset_arcsec: Option<f64>,
    chance_p: Option<f64>,
    min_catalog_stars: Option<i64>,
    min_detections: Option<i64>,
) -> PyResult<Py<PyAny>> {
    decoy_poisson_wcs_check_inner(
        det_ra_deg,
        det_dec_deg,
        cat_ra_deg,
        cat_dec_deg,
        radius_arcsec,
        offset_arcsec,
        chance_p,
        min_catalog_stars,
        min_detections,
    )
    .map_err(error)
    .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn compute_effective_focal_length_mm_inner(
    plate_scale_arcsec_per_px: f64,
    pixel_size_um: f64,
) -> Result<f64, String> {
    let out = port::compute_effective_focal_length_mm(plate_scale_arcsec_per_px, pixel_size_um)?;
    Ok(out)
}

/// `compute_effective_focal_length_mm`.
#[pyfunction]
#[pyo3(name = "compute_effective_focal_length_mm", signature = (plate_scale_arcsec_per_px, pixel_size_um))]
fn compute_effective_focal_length_mm(
    plate_scale_arcsec_per_px: f64,
    pixel_size_um: f64,
) -> PyResult<f64> {
    compute_effective_focal_length_mm_inner(plate_scale_arcsec_per_px, pixel_size_um).map_err(error)
}

#[cfg(feature = "python-module")]
#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decoy_poisson_wcs_check, m)?)?;
    m.add_function(wrap_pyfunction!(compute_effective_focal_length_mm, m)?)?;
    wcs::register_wcs_submodule(m)?;
    fits_meta::register_fits_meta_submodule(m)?;
    quality::register_quality_submodule(m)?;
    registration::register_registration_submodule(m)?;
    finish::register_finish_submodule(m)?;
    deconv::register_deconv_submodule(m)?;
    Ok(())
}
