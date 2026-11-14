"""Pure CPU-reference stellar aperture photometry.

This module provides side-effect-free measurement primitives for PCC and
related pipelines.  It does not perform detection, matching, WCS transforms,
or color fitting.

Primary API:
    measure_star_photometry(image_linear, detections, params=None)

Formulas (CPU reference, explicit contract)
-------------------------------------------
- Local background per sample set (annulus ring around the star center, in
  pixels): by default (``r_in == r_ap``) samples satisfy
  ``r_ap^2 < r^2 <= r_out^2`` matching the legacy ``color_calib._aperture_flux``
  partition; if ``r_in != r_ap`` the annulus uses ``r_in^2 <= r^2 <= r_out^2``.
  Robust background level ``B = median(samples)``
  and background scatter ``sigma_B = 1.4826 * MAD(samples)`` (Gaussian-scaled
  MAD; falls back to ``std`` when MAD is zero but samples vary).  Samples are
  finite pixels inside the image; non-finite values are ignored.
  Source/assumption: standard aperture-photometry local background estimation
  with a robust ring estimator (cf. DAOPHOT-style local sky annuli; SExtractor
  background concepts).  The annulus is the local-sky reference; robustness is
  preferred over mean because of contamination tails.

- Aperture flux (per channel ``c``): for aperture pixels with
  ``r^2 <= r_ap^2`` inside the image (legacy-compatible partition),
      ``F_c = sum(I_c - B_c)`` over valid aperture pixels
            ``= sum(I_c) - B_c * N_ap_valid``.
  This is the background-subtracted source sum in image units (ADU/e- as given;
  no gain/read-noise terms are assumed).  A negative net flux is retained in
  the numeric field and reflected by SNR/flags (no silent clipping to "valid").

- SNR (scalar gate metric): computed on luminance/aggregate signal
  ``S = sum(flux_c)`` for multichannel input (or ``flux`` for mono).
  Background-noise model (aperture photometry, background-dominated form,
  ignoring object Poisson and read/dark terms because gain/read noise are not
  provided to this pure array API):
      ``sigma_src = sigma_B_lum * sqrt(N_ap * (1 + N_ap / N_bkg))``
  so ``SNR = S / sigma_src`` (0 when ``sigma_src`` is non-positive/invalid).
  Assumption/source: CCD equation background term, e.g. Howell, *Handbook of
  CCD Astronomy* / standard aperture-photometry SNR; the ``(1 + N_ap/N_bkg)``
  factor accounts for background-estimation uncertainty from a finite annulus.
  When gain/read-noise are known, a higher-fidelity SNR must be computed by a
  caller that has those calibrations; this value is a deterministic quality
  gate, not a calibrated photometric uncertainty.

- Saturation flag: raised when any finite sample in the aperture (or, if
  configured, relevant region) is ``>= saturation_adu``.  The threshold is an
  explicit parameter (instrument/image-dependent); no hidden default saturation
  level is invented.

- Edge flag: raised when the requested aperture or annulus would extend
  outside the image bounds for the star center.

- Crowding flag: raised when another detection center lies within
  ``crowd_sep_px`` (parameter) of the star.  This is a geometric proximity
  proxy (no deblending).

Fail-loud contract
------------------
Invalid/unusable measurements are never silently treated as valid: flags are
set and ``usable`` is ``False`` with reasons.  The function does not mutate
the input image and does not perform network or I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

__all__ = [
    "PhotometryParams",
    "StarPhotometry",
    "measure_star_photometry",
]


@dataclass(frozen=True)
class PhotometryParams:
    """Parameters for :func:`measure_star_photometry`.

    Defaults mirror the historical ``color_calib._aperture_flux`` geometry
    (r_aperture=6, annulus [6,12)) so parity can be asserted for legacy cases.
    """

    r_aperture: float = 6.0
    r_in_annulus: float = 6.0
    r_out_annulus: float = 12.0
    saturation_adu: float | None = None
    min_snr: float = 5.0
    edge_margin: float = 0.0
    crowd_sep_px: float | None = 8.0
    min_annulus_samples: int = 16

    def __post_init__(self) -> None:
        if self.r_aperture <= 0:
            raise ValueError(f"r_aperture must be > 0, got {self.r_aperture}")
        if not (0 <= self.r_in_annulus < self.r_out_annulus):
            raise ValueError(
                "require 0 <= r_in_annulus < r_out_annulus, "
                f"got [{self.r_in_annulus}, {self.r_out_annulus})"
            )
        if self.min_snr < 0:
            raise ValueError(f"min_snr must be >= 0, got {self.min_snr}")
        if self.edge_margin < 0:
            raise ValueError(f"edge_margin must be >= 0, got {self.edge_margin}")
        if self.min_annulus_samples < 1:
            raise ValueError(
                f"min_annulus_samples must be >= 1, got {self.min_annulus_samples}"
            )
        if self.crowd_sep_px is not None and self.crowd_sep_px < 0:
            raise ValueError(
                f"crowd_sep_px must be >= 0 or None, got {self.crowd_sep_px}"
            )


@dataclass(frozen=True)
class StarPhotometry:
    """Per-star photometry result (pure measurement, no matching/color fit)."""

    x: float
    y: float
    flux: tuple[float, ...]
    flux_sum: float
    background: tuple[float, ...]
    background_sigma: tuple[float, ...]
    snr: float
    n_aperture: int
    n_annulus: int
    flags: tuple[str, ...]
    usable: bool

    @property
    def ok(self) -> bool:
        return self.usable and not self.flags


def _coerce_xy(det: Any) -> tuple[float, float]:
    if isinstance(det, dict):
        return float(det["x"]), float(det["y"])
    if isinstance(det, (tuple, list, np.ndarray)) and len(det) >= 2:
        return float(det[0]), float(det[1])
    if hasattr(det, "x") and hasattr(det, "y"):
        return float(getattr(det, "x")), float(getattr(det, "y"))
    raise TypeError(f"Unsupported detection element type: {type(det)!r}")


def _robust_sigma(samples: np.ndarray) -> float:
    """Gaussian-scaled MAD; falls back to std if MAD is zero but data varies."""
    if samples.size == 0:
        return float("nan")
    med = float(np.median(samples))
    mad = float(np.median(np.abs(samples - med)))
    sigma = 1.4826 * mad
    if sigma == 0.0 and samples.size > 1:
        sigma = float(np.std(samples))
    return float(sigma)


def _measure_one(
    img: np.ndarray,  # (H,W,C)
    x: float,
    y: float,
    params: PhotometryParams,
    crowded: bool,
) -> StarPhotometry:
    h, w, c = img.shape
    r_out = float(params.r_out_annulus)
    r_ap = float(params.r_aperture)
    r_in = float(params.r_in_annulus)
    margin = float(params.edge_margin)

    # Box bounds mirror legacy _aperture_flux for parity (floor/ceil extents).
    ext = r_out + margin
    x0f = int(np.floor(x - ext))
    x1f = int(np.ceil(x + ext + 1))
    y0f = int(np.floor(y - ext))
    y1f = int(np.ceil(y + ext + 1))
    flags: list[str] = []
    if x0f < 0 or y0f < 0 or x1f > w or y1f > h:
        flags.append("edge")

    y0 = max(y0f, 0)
    y1 = min(y1f, h)
    x0 = max(x0f, 0)
    x1 = min(x1f, w)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r2 = (xx - x) ** 2 + (yy - y) ** 2
    # Geometry matches legacy _aperture_flux partition: aperture r^2 <= r_ap^2,
    # annulus r_ap^2 < r^2 <= r_out^2 (with configurable r_in; default r_in==r_ap).
    ap_mask = r2 <= r_ap**2
    if r_in == r_ap:
        ann_mask = (r2 > r_ap**2) & (r2 <= r_out**2)
    else:
        ann_mask = (r2 >= r_in**2) & (r2 <= r_out**2)

    n_aperture_total = int(np.count_nonzero(ap_mask))
    n_annulus_total = int(np.count_nonzero(ann_mask))

    if crowded:
        flags.append("crowded")

    flux: list[float] = []
    bkg: list[float] = []
    bkg_sigma: list[float] = []
    n_annulus_valid = 0
    n_aperture_valid = 0

    for ch in range(c):
        ch_img = np.asarray(img[y0:y1, x0:x1, ch], dtype=np.float64)
        ann_vals = ch_img[ann_mask]
        ann_vals = ann_vals[np.isfinite(ann_vals)]
        ap_vals = ch_img[ap_mask]
        ap_vals = ap_vals[np.isfinite(ap_vals)]

        n_annulus_valid = int(ann_vals.size)
        n_aperture_valid = int(ap_vals.size)

        if ann_vals.size < params.min_annulus_samples:
            bkg.append(float("nan"))
            bkg_sigma.append(float("nan"))
            flux.append(float("nan"))
            continue

        b = float(np.median(ann_vals))
        bs = _robust_sigma(ann_vals)
        bkg.append(b)
        bkg_sigma.append(bs)
        flux.append(float(np.sum(ap_vals) - b * ap_vals.size))

    if (
        any(not np.isfinite(v) for v in bkg)
        or any(not np.isfinite(v) for v in bkg_sigma)
        or any(not np.isfinite(v) for v in flux)
    ):
        flags.append("bad_background")

    # Saturation: any finite aperture sample at/above threshold.
    if params.saturation_adu is not None:
        sat = float(params.saturation_adu)
        ap_all = np.asarray(img[y0:y1, x0:x1, :], dtype=np.float64)[ap_mask]
        finite_ap = ap_all[np.isfinite(ap_all)]
        if finite_ap.size and float(np.max(finite_ap)) >= sat:
            flags.append("saturated")

    flux_arr = np.asarray(flux, dtype=np.float64)
    finite_flux = flux_arr[np.isfinite(flux_arr)]
    flux_sum = float(np.sum(finite_flux)) if finite_flux.size else float("nan")

    if c == 1:
        sigma_b_lum = float(bkg_sigma[0]) if bkg_sigma else float("nan")
    else:
        sigs = np.asarray(bkg_sigma, dtype=np.float64)
        finite_sigs = sigs[np.isfinite(sigs)]
        sigma_b_lum = (
            float(np.sqrt(np.mean(finite_sigs**2))) if finite_sigs.size else float("nan")
        )

    snr = 0.0
    if (
        np.isfinite(flux_sum)
        and np.isfinite(sigma_b_lum)
        and sigma_b_lum > 0
        and n_aperture_valid > 0
        and n_annulus_valid > 0
    ):
        sigma_src = sigma_b_lum * math.sqrt(
            float(n_aperture_valid)
            * (1.0 + float(n_aperture_valid) / float(n_annulus_valid))
        )
        snr = float(flux_sum / sigma_src) if sigma_src > 0 else 0.0
    else:
        snr = 0.0

    if np.isfinite(snr) and snr < float(params.min_snr):
        flags.append("low_snr")

    hard_fail = {"edge", "saturated", "bad_background"}
    usable = not any(f in hard_fail for f in flags)

    seen: set[str] = set()
    flags_out: list[str] = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            flags_out.append(f)

    return StarPhotometry(
        x=float(x),
        y=float(y),
        flux=tuple(float(v) for v in flux),
        flux_sum=flux_sum,
        background=tuple(float(v) for v in bkg),
        background_sigma=tuple(float(v) for v in bkg_sigma),
        snr=snr,
        n_aperture=n_aperture_total,
        n_annulus=n_annulus_total,
        flags=tuple(flags_out),
        usable=usable,
    )


def measure_star_photometry(
    image_linear: np.ndarray,
    detections: Iterable[Any],
    params: PhotometryParams | None = None,
) -> list[StarPhotometry]:
    """Measure aperture photometry for detected stars (pure, CPU reference).

    Parameters
    ----------
    image_linear : np.ndarray
        Linear image array, shape ``(H, W)`` or ``(H, W, C)``. Not modified.
    detections : iterable
        Star detections providing pixel-center positions ``(x, y)``. Each
        element may be a ``(x, y)`` pair/list, a mapping with ``x``/``y``, or
        an object with ``.x``/``.y`` attributes.
    params : PhotometryParams, optional
        Measurement parameters. Defaults to :class:`PhotometryParams`.

    Returns
    -------
    list[StarPhotometry]
        One result per detection, in input order.
    """
    if params is None:
        params = PhotometryParams()

    img = np.asarray(image_linear)
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    elif img.ndim == 3:
        if img.shape[2] < 1:
            raise ValueError(
                f"image_linear must have >=1 channel, got shape {img.shape}"
            )
    else:
        raise ValueError(
            f"image_linear must be 2D (H,W) or 3D (H,W,C), got ndim={img.ndim}"
        )
    if not np.issubdtype(img.dtype, np.number):
        raise TypeError(f"image_linear must be numeric, got dtype {img.dtype}")

    det_list = list(detections)
    coords = [_coerce_xy(d) for d in det_list]

    crowded_flags = [False] * len(coords)
    if params.crowd_sep_px is not None and len(coords) > 1:
        sep = float(params.crowd_sep_px)
        sep2 = sep * sep
        for i in range(len(coords)):
            xi, yi = coords[i]
            for j in range(i + 1, len(coords)):
                xj, yj = coords[j]
                dx = xi - xj
                dy = yi - yj
                if dx * dx + dy * dy <= sep2:
                    crowded_flags[i] = True
                    crowded_flags[j] = True

    return [
        _measure_one(img, x, y, params, crowded=crowded)
        for (x, y), crowded in zip(coords, crowded_flags)
    ]
