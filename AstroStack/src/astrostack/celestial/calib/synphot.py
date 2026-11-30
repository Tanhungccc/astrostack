"""Spectrophotometry helpers for PCC v2 (card 44).

Pure, device-agnostic functions: instrument response loading (JSON schema
compatible with the Siril spcc-database format so users can install vendor
profiles), photon-weighted synthetic photometry over xp_sampled spectra
(Siril 1.4.5 spec: ``src/algos/spcc.c:88 flux_to_relcount`` — flux × λ,
normalised at 550 nm; ``spcc.c:230 integrate_xpsampled`` — trapezoid), and
blackbody spectra for Teff-based white references.

No I/O in the math functions; the JSON loaders are the only file access.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# xp_sampled wavelength grid (card 42 / spec §3): 336..1020 nm step 2 nm.
XP_GRID_NM = np.arange(336.0, 1020.01, 2.0)

#: 550 nm normalisation index (Siril spcc.c uses XPSAMPLED index 82 = 550 nm).
_I550 = int(np.argmin(np.abs(XP_GRID_NM - 550.0)))

#: Default repo-anchored directory for user-installed sensor profiles
#: (same semantics as Siril pack env vars: unset = repo default,
#: empty = disable user lookup, non-empty = override path).
_REPO_PROFILES_DIR = (
    Path(__file__).resolve().parents[4] / "data" / "calib" / "sensor_profiles"
)
PROFILES_DIR = Path(
    os.environ.get("ASTROSTACK_SENSOR_PROFILES") or str(_REPO_PROFILES_DIR)
)


def resolve_profiles_dir(profiles_dir: Path | None = None) -> Path | None:
    """Resolve the active sensor-profile directory (AP-11 contract).

    Order: explicit ``profiles_dir`` -> ``ASTROSTACK_SENSOR_PROFILES`` env
    (empty string disables user-dir lookup and returns ``None``) -> repo
    ``PROFILES_DIR``.
    """
    if profiles_dir is not None:
        return Path(profiles_dir)
    env_val = os.environ.get("ASTROSTACK_SENSOR_PROFILES")
    if env_val is not None:
        return Path(env_val) if env_val.strip() else None
    return PROFILES_DIR


@dataclass(frozen=True)
class ResponseCurve:
    """One response/transmittance curve sampled on an ascending grid (nm)."""

    name: str
    wl_nm: np.ndarray
    values: np.ndarray

    def on(self, grid_nm: np.ndarray) -> np.ndarray:
        """Interpolate onto a grid, zero outside support (physical cut-off)."""
        return np.interp(
            grid_nm, self.wl_nm, self.values, left=0.0, right=0.0
        )


def load_curve_json(path: str | Path) -> list[ResponseCurve]:
    """Load one spcc-database-style JSON file into response curves.

    Schema (Siril spcc-database): a list of records with ``channel``,
    ``wavelength`` and ``values``; each may be a plain list or a dict with
    ``value``.  Wavelengths may be nm or angstrom (``units`` key); Å is
    converted to nm.
    """
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    out: list[ResponseCurve] = []
    for rec in records:
        wl = rec["wavelength"]
        v = rec["values"]
        wl_v = np.asarray(wl["value"] if isinstance(wl, dict) else wl, float)
        v_v = np.asarray(v["value"] if isinstance(v, dict) else v, float)
        units = (wl.get("units") if isinstance(wl, dict) else "") or ""
        if units.lower().startswith("ang"):
            wl_v = wl_v / 10.0
        order = np.argsort(wl_v)
        out.append(
            ResponseCurve(
                name=str(rec.get("name") or rec.get("model") or Path(path).stem),
                wl_nm=wl_v[order],
                values=v_v[order],
            )
        )
    if not out:
        raise ValueError(f"no response records in {path}")
    return out


def load_sensor_profile(
    name: str, *, profiles_dir: Path | None = None
) -> tuple[dict[str, ResponseCurve], list[ResponseCurve]]:
    """Load a sensor profile by short name or explicit JSON path.

    ``<profiles_dir>/<name>.json`` must contain three ``OSC_SENSOR`` records
    with canonical uppercase channel keys ``"RED"``, ``"GREEN"``, ``"BLUE"``
    (never ``"R"``/``"G"``/``"B"``), plus optional ``OSC_FILTER`` / ``OSC_LPF``
    records.  Returns ``(sensor, filt)`` where ``sensor`` maps
    ``{"RED": ..., "GREEN": ..., "BLUE": ...}`` to :class:`ResponseCurve`
    and ``filt`` is the list of filter curves (multiplied at grid time).
    """
    d = resolve_profiles_dir(profiles_dir)
    name_arg = str(name)
    if "/" in name_arg or "\\" in name_arg or name_arg.endswith(".json"):
        path = Path(name_arg)  # direct path (bench/vendor files)
    elif d is not None:
        path = d / f"{name}.json"
    else:
        path = Path("__disabled__")
    if not path.is_file():
        # bundled model profiles ship inside the package
        bundled = Path(__file__).parent / "profiles" / f"{name}.json"
        if bundled.is_file():
            path = bundled
        else:
            raise FileNotFoundError(
                f"sensor profile '{name}' not found at {path} — install a "
                "profile JSON (spcc-database schema) or pass "
                "sensor_profile explicitly"
            )
    curves = load_curve_json(path)
    sensor: dict[str, ResponseCurve] = {}
    filt: list[ResponseCurve] = []
    for c in curves:
        if c.name == "__all__":
            continue
    # channel/type live on the raw records; re-walk them for classification.
    records = json.loads(path.read_text(encoding="utf-8"))
    by_name = {c.name: c for c in curves}
    for rec in records:
        rtype = rec.get("type", "")
        nm = rec.get("name") or rec.get("model")
        if rtype == "OSC_SENSOR" and nm in by_name:
            sensor[rec.get("channel", "?").upper()] = by_name[nm]
        elif rtype in ("OSC_FILTER", "OSC_LPF") and nm in by_name:
            filt.append(by_name[nm])
    missing = {"RED", "GREEN", "BLUE"} - set(sensor)
    if missing:
        raise ValueError(f"profile {name}: missing OSC_SENSOR channels {missing}")
    if filt:
        for ch in sensor:
            sensor[ch] = ResponseCurve(
                name=f"{sensor[ch].name}×{filt[0].name}",
                wl_nm=sensor[ch].wl_nm,
                values=sensor[ch].values,  # multiplied at grid time
            )
    return sensor, filt


def photon_weight(spectrum: np.ndarray, grid_nm: np.ndarray) -> np.ndarray:
    """Convert flux (W m⁻² nm⁻¹) to relative photon counts (Siril spec).

    ``spcc.c:88 flux_to_relcount``: multiply by λ, normalise at 550 nm so
    star spectra, white references and camera responses share one scale
    (photon-counting CMOS behaviour).
    """
    ph = np.asarray(spectrum, float) * np.asarray(grid_nm, float)[None, :]
    norm = ph[..., _I550 : _I550 + 1]
    return ph / np.clip(norm, 1e-300, None)


def integrate_response(
    spectrum_photon: np.ndarray, response_on_grid: np.ndarray, grid_nm: np.ndarray
) -> np.ndarray:
    """Trapezoid integral of spectrum × response over the xp grid."""
    return np.trapezoid(
        np.asarray(spectrum_photon, float) * response_on_grid[None, :],
        np.asarray(grid_nm, float),
        axis=-1,
    )


def blackbody_spectrum(teff_k: float, grid_nm: np.ndarray) -> np.ndarray:
    """Planck spectral radiance B_λ(T) on the xp grid (W·m⁻²·sr⁻¹·nm⁻¹).

    B_λ = 2hc²/λ⁵ / (exp(hc/(λkT)) − 1), λ in nm.  Only ratios through a
    response matter, so absolute scale is irrelevant but units are recorded.
    """
    lam_m = np.asarray(grid_nm, float) * 1e-9
    h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
    x = (h * c) / (lam_m * k * float(teff_k))
    return (2.0 * h * c**2) / (lam_m**5) / np.expm1(np.clip(x, 1e-12, None))


def expected_channel_ratios(
    xp_flux: np.ndarray,
    grid_nm: np.ndarray,
    responses: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Star-colour expectations (card 44 §2.3-2.4, Siril photometric_cc.c:470-506).

    Photon-weight each xp spectrum, multiply by the per-channel response,
    integrate; return ``(crg, cbg)`` = expected R/G and B/G flux ratios.
    """
    ph = photon_weight(xp_flux, grid_nm)
    f = {
        ch: integrate_response(ph, resp, grid_nm) for ch, resp in responses.items()
    }
    g = np.clip(f["GREEN"], 1e-30, None)
    return f["RED"] / g, f["BLUE"] / g


def white_reference_ratios(
    white_spectrum: np.ndarray, responses: dict[str, np.ndarray], grid_nm: np.ndarray
) -> tuple[float, float]:
    """White-reference ratios through the same response (Siril :529-535)."""
    ph = photon_weight(white_spectrum[None, :], grid_nm)[0]
    f = {
        ch: float(np.trapezoid(ph * resp, grid_nm))
        for ch, resp in responses.items()
    }
    return f["RED"] / f["GREEN"], f["BLUE"] / f["GREEN"]


def white_reference_spectrum(
    white_ref: str, grid_nm: np.ndarray, profiles_dir: Path | None = None
) -> np.ndarray:
    """Build the white-reference spectrum.

    ``teff:<K>`` (default ``teff:6500``) → Planck blackbody at that
    temperature (card 44 §3).  ``sed:<name>`` → a user-installed
    whiteref JSON (``<profiles_dir>/sed_<name>.json``, spcc-database
    WB_REF schema) — benchmark-only whiterefs must live outside the exe.
    """
    if white_ref.startswith("teff:"):
        return blackbody_spectrum(float(white_ref.split(":", 1)[1]), grid_nm)
    if white_ref.startswith("sed:"):
        arg = white_ref.split(":", 1)[1]
        d = resolve_profiles_dir(profiles_dir)
        if "/" in arg or "\\" in arg or arg.endswith(".json"):
            path = Path(arg)
        elif d is not None:
            path = d / f"sed_{arg}.json"
        else:
            raise FileNotFoundError(
                f"white-reference SED '{arg}' unavailable (user profiles dir disabled)"
            )
        if not path.is_file():
            raise FileNotFoundError(f"white-reference SED not found: {path}")
        curve = load_curve_json(path)[0]
        return curve.on(grid_nm)
    raise ValueError(
        f"white_ref must be 'teff:<K>' or 'sed:<name>', got {white_ref!r}"
    )


__all__ = [
    "ResponseCurve",
    "XP_GRID_NM",
    "PROFILES_DIR",
    "resolve_profiles_dir",
    "load_curve_json",
    "load_sensor_profile",
    "photon_weight",
    "integrate_response",
    "blackbody_spectrum",
    "expected_channel_ratios",
    "white_reference_ratios",
    "white_reference_spectrum",
]
