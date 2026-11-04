"""Narrowband palette mapping for AstroStack (false-color conventions).

Scientific color conventions for narrowband data:

- ``SHO`` (Hubble palette): SII→R, Hα→G, OIII→B.  The convention HST made
  famous — each channel exposes one ion's spatial distribution.
- ``HOO``: Hα→R, OIII→G and B.  The honest mapping for a dual-band filter
  on a Bayer sensor (L-Extreme / L-Ultimate / NBZ class): the split planes
  carry at most two distinct bands, and merging the two OIII planes uses
  the full OIII photon budget (√2 SNR vs leaving them split).
- ``FORAXX`` (Bill Blanshan's dynamic combination): per-pixel blend of SII
  and Hα into red (and Hα/OIII into green) weighted by which signal
  dominates — suppresses the "green stars" problem of static SHO.

All functions preserve LINEAR flux: masks/weights are derived from
normalized copies, but the output values remain photon ratios so any later
display stretch sees real data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

SCIENTIFIC_PALETTES = ("SHO", "HOO", "FORAXX")


def hubble_palette(sii: np.ndarray, ha: np.ndarray, oiii: np.ndarray) -> np.ndarray:
    """Hubble palette (SHO): SII->R, H-alpha->G, OIII->B."""
    s = np.asarray(sii, dtype=np.float32)
    h = np.asarray(ha, dtype=np.float32)
    o = np.asarray(oiii, dtype=np.float32)
    return np.stack([s, h, o], axis=-1).astype(np.float32)


def hoo_palette(ha: np.ndarray, oiii: np.ndarray, oiii2: np.ndarray = None) -> np.ndarray:
    """HOO: H-alpha->R, OIII->G and B."""
    h = np.asarray(ha, dtype=np.float32)
    o = np.asarray(oiii, dtype=np.float32)
    if oiii2 is None:
        o2 = o
    else:
        o2 = np.asarray(oiii2, dtype=np.float32)
    return np.stack([h, o, o2], axis=-1).astype(np.float32)


def _norm_for_mask(x: np.ndarray) -> np.ndarray:
    """Robust per-plane normalization to [0, 1] for mask computation.

    Foraxx's masks were designed for stretched data; on linear stacks the
    values are far below 1 and every weight collapses.  Normalizing by the
    99.5th percentile shapes the masks without touching the flux.
    """
    x = np.asarray(x, dtype=np.float64)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros_like(x)
    hi = float(np.percentile(finite, 99.5))
    if hi <= 0 or not np.isfinite(hi):
        return np.zeros_like(x)
    return np.clip(np.nan_to_num(x / hi, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def foraxx_palette(sii: np.ndarray, ha: np.ndarray, oiii: np.ndarray) -> np.ndarray:
    """Foraxx palette — Bill Blanshan's dynamic narrowband combination.

    R = (OIII^~OIII)·SII + (1 − OIII^~OIII)·Hα
    G = ((Hα·OIII)^(~(Hα·OIII)))·Hα + (1 − that mask)·OIII
    B = OIII

    (``~x`` = 1 − x, powers computed on per-plane normalized copies; the
    blended OUTPUT stays in linear flux units.)
    """
    s = np.asarray(sii, dtype=np.float32)
    h = np.asarray(ha, dtype=np.float32)
    o = np.asarray(oiii, dtype=np.float32)

    o_n = _norm_for_mask(o)
    mask_r = np.power(o_n, 1.0 - o_n)  # ~1 where OIII dominates
    r = mask_r * s + (1.0 - mask_r) * h

    ho = _norm_for_mask(h) * o_n
    mask_g = np.power(ho, 1.0 - ho)  # ~1 where Hα dominates over OIII
    g = mask_g * h + (1.0 - mask_g) * o

    return np.stack([r, g, o], axis=-1).astype(np.float32)


PALETTES = {
    "SHO": hubble_palette,
    "HOO": hoo_palette,
    "FORAXX": foraxx_palette,
}


def apply_palette(name: str, planes: dict) -> np.ndarray:
    """Apply a named palette to a dict of narrowband planes.

    planes must contain keys: 'sii','ha','oiii' (for SHO/FORAXX) or
    'ha','oiii' (for HOO).
    """
    name = name.upper()
    if name == "SHO":
        return hubble_palette(planes["sii"], planes["ha"], planes["oiii"])
    if name == "HOO":
        return hoo_palette(planes["ha"], planes["oiii"], planes.get("oiii2"))
    if name == "FORAXX":
        return foraxx_palette(planes["sii"], planes["ha"], planes["oiii"])
    raise ValueError(f"Unknown palette: {name}")


def map_planes(rgb: np.ndarray, palette: str) -> np.ndarray:
    """Map stacked band planes through a scientific palette.

    Accepts channels-last ``(H, W, 3)`` or channels-first ``(3, H, W)``
    stacks and returns the SAME layout.  For a single Bayer mosaic the
    planes are (Ha, OIII, OIII) — HOO merges the two OIII planes (mean,
    photon-conserving); SHO keeps the plane order (correct when the planes
    genuinely are SII/Hα/OIII, e.g. from ``combine``); FORAXX applies the
    dynamic blend.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or 3 not in (rgb.shape[0], rgb.shape[-1]):
        raise ValueError(f"Expected a 3-channel stack, got shape {rgb.shape}.")
    channels_first = rgb.shape[0] == 3 and rgb.shape[-1] != 3
    planes_rgb = np.moveaxis(rgb, 0, -1) if channels_first else rgb

    palette = str(palette).upper()
    if palette == "HOO":
        out = hoo_palette(planes_rgb[..., 0], 0.5 * (
            planes_rgb[..., 1] + planes_rgb[..., 2]
        ))
    elif palette == "SHO":
        out = planes_rgb.copy()
    elif palette == "FORAXX":
        out = foraxx_palette(*np.moveaxis(planes_rgb, -1, 0))
    else:
        raise ValueError(f"Unknown palette: {palette}")

    return np.moveaxis(out, -1, 0).astype(np.float32) if channels_first else out


def combine_filter_stacks(
    plane_paths: Mapping[str, Path],
    palette: str,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Combine separate per-filter mono stacks into one palette-mapped RGB.

    ``plane_paths`` keys per palette — SHO/FORAXX: 'sii', 'ha', 'oiii';
    HOO: 'ha', 'oiii'.  Each input is a stacked (2-D) mono FITS from any
    AstroStack stack path.  Output is channels-first (3, H, W) with a
    PALETTE header card (plus one SRC card per input for provenance).
    """
    from astropy.io import fits

    palette = str(palette).upper()
    required = {"ha", "oiii"} if palette == "HOO" else {"sii", "ha", "oiii"}
    missing = required - set(plane_paths)
    if missing:
        raise ValueError(
            f"Palette {palette} needs planes {sorted(required)}; missing "
            f"{sorted(missing)}"
        )

    planes = {}
    ref_shape = None
    for key in sorted(required):
        path = Path(plane_paths[key])
        with fits.open(path, mode="readonly", memmap=False) as hdul:
            data = None
            for hdu in hdul:
                if getattr(hdu, "data", None) is not None:
                    data = hdu.data
                    break
        if data is None:
            raise ValueError(f"No image data in {path}")
        image = np.asarray(data, dtype=np.float32)
        if image.ndim != 2:
            raise ValueError(
                f"Plane '{key}' ({path.name}) must be a mono 2-D stack, "
                f"got shape {image.shape}."
            )
        if ref_shape is None:
            ref_shape = image.shape
        elif image.shape != ref_shape:
            raise ValueError(
                f"Plane '{key}' shape {image.shape} does not match "
                f"{ref_shape} — all sessions must be stacked at the same "
                "resolution (drizzle scale included)."
            )
        planes[key] = image

    rgb = apply_palette(palette, planes)  # channels-last (H, W, 3)
    out = np.moveaxis(rgb, -1, 0).astype(np.float32)

    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise ValueError(f"Output exists: {output_path} (use overwrite)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(data=out)
    hdu.header["PALETTE"] = palette
    for i, key in enumerate(sorted(required), start=1):
        hdu.header[f"SRC{i}"] = (str(Path(plane_paths[key]).name), f"{key} session")
    hdu.writeto(output_path, overwrite=True)
    return output_path


__all__ = [
    "SCIENTIFIC_PALETTES",
    "hubble_palette",
    "hoo_palette",
    "foraxx_palette",
    "apply_palette",
    "map_planes",
    "combine_filter_stacks",
    "PALETTES",
]
