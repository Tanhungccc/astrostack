"""Annotation overlay: WCS -> catalog objects -> pixel entries.

astronomy.net style: small objects (stars, compact DSOs) get a circle plus a
name label; large objects (galaxies/nebulae with a real angular size) get a
name label only — no giant circles covering the target.

No network, no guessing, no synthesis.  Coordinates come from the FITS WCS
(written by a plate solve) and the vendored Siril catalogs
(``siril-master/data/*.csv``).  Without a WCS the overlay is empty and the
GUI explains why instead of drawing wrong circles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Radius (arcmin) above which an object is "large": label only.
LARGE_RADIUS_ARCMIN = 8.0
# Pixel radius used when the catalog has no size for the object.
DEFAULT_SMALL_RADIUS_PX = 10.0


def _data_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "siril-master" / "data"


def _load_catalog_frames() -> list:
    """Load vendored catalogs as one frame list (lazy pandas import)."""
    import pandas as pd

    frames = []
    base = _data_dir()
    for name in ("stars.csv", "messier.csv", "ngc.csv", "ic.csv", "sh2.csv", "ldn.csv"):
        path = base / name
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        df = df.copy()
        df["_src"] = name
        frames.append(df)
    return frames


def _columns(df):
    cols = {c.lower(): c for c in df.columns}
    def col(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None
    return (
        col("ra", "raj2000", "ra_deg"),
        col("dec", "dej2000", "dec_deg", "de"),
        col("mag", "magnitude", "vmag"),
        col("diameter", "size", "size_arcmin", "major", "diam"),
        col("name", "id", "designation", "object"),
        col("type", "otype", "kind", "class"),
    )


def entries_for_view(wcs, image, *, solve_if_missing: bool = False) -> list[dict]:
    """Build overlay entries for the current view.

    ``wcs``: astropy WCS (or None). ``image``: display array for the shape.
    Returns ``[{x, y, radius_px|None, label, kind}]`` in image pixels.
    Empty list when there is nothing defensible to draw.
    """
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) < 2:
        return []
    if len(shape) == 3 and shape[0] == 3 and shape[2] != 3:
        _, height, width = (int(v) for v in shape)
    else:
        height, width = int(shape[0]), int(shape[1])
    if wcs is None:
        return []

    try:
        from astropy.wcs.utils import proj_plane_pixel_scales
        import astropy.units as u

        scales = proj_plane_pixel_scales(wcs)  # deg/pix per axis
        arcsec_per_px = float(np.mean(np.abs(scales))) * 3600.0
        if not np.isfinite(arcsec_per_px) or arcsec_per_px <= 0:
            return []
    except Exception:
        return []

    try:
        frames = _load_catalog_frames()
    except Exception:
        return []
    if not frames:
        return []

    # View footprint in RA/Dec: project the four corners.  RA is wrapped to
    # the nearest 360° branch around the centre so a frame spanning the
    # RA=0/360 seam still yields a sane [min, max] interval.
    try:
        import astropy.units as u

        xs = np.array([0, width, width, 0], dtype=float)
        ys = np.array([0, 0, height, height], dtype=float)
        world = wcs.pixel_to_world(xs, ys)
        ra_raw = np.asarray(world.ra.to_value(u.deg), dtype=float).ravel()
        dec_c = np.asarray(world.dec.to_value(u.deg), dtype=float).ravel()
        ra_centre = float(np.median(ra_raw))
        ra_c = ((ra_raw - ra_centre + 180.0) % 360.0) - 180.0 + ra_centre
    except Exception:
        return []
    ra0, ra1 = float(np.min(ra_c)), float(np.max(ra_c))
    dec0, dec1 = float(np.min(dec_c)), float(np.max(dec_c))
    if not all(np.isfinite([ra0, ra1, dec0, dec1])):
        return []

    entries: list[dict] = []
    for df in frames:
        src_name = ""
        try:
            got = df["_src"]
            vals = got.tolist() if hasattr(got, "tolist") else list(got)
            src_name = str(vals[0]) if vals else ""
        except Exception:
            src_name = ""
        ra_col, dec_col, mag_c, dia_c, name_c, type_c = _columns(df)
        if ra_col is None or dec_col is None:
            continue
        try:
            ra = df[ra_col].to_numpy(dtype=float)
            dec = df[dec_col].to_numpy(dtype=float)
        except Exception:
            continue
        ra_shift = ((ra - ra_centre + 180.0) % 360.0) - 180.0 + ra_centre
        inside = (ra_shift >= ra0) & (ra_shift <= ra1) & (dec >= dec0) & (dec <= dec1)
        if not bool(np.any(inside)):
            continue
        sub = df.loc[inside]
        # Project per object (vectorised through the WCS).
        try:
            px, py = wcs.world_to_pixel_values(
                sub[ra_col].to_numpy(dtype=float),
                sub[dec_col].to_numpy(dtype=float),
            )
        except Exception:
            continue
        px = np.asarray(px, dtype=float).ravel()
        py = np.asarray(py, dtype=float).ravel()
        on_screen = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        idx = np.nonzero(on_screen)[0]
        # Cap density: brightest ~120 objects so the overlay stays readable.
        if mag_c is not None and len(idx) > 120:
            try:
                mags = sub.iloc[idx][mag_c].to_numpy(dtype=float)
                order = np.argsort(np.where(np.isfinite(mags), mags, 99.0))[:120]
                idx = idx[order]
            except Exception:
                idx = idx[:120]
        elif len(idx) > 120:
            idx = idx[:120]
        for i in idx:
            row = sub.iloc[int(i)]
            label = str(row[name_c]) if name_c is not None else str(row.get("name", "?"))
            kind = str(row[type_c]).lower() if type_c is not None else ""
            radius_arcmin = None
            if dia_c is not None:
                try:
                    radius_arcmin = float(row[dia_c]) / 2.0
                except Exception:
                    radius_arcmin = None
            if radius_arcmin is not None and np.isfinite(radius_arcmin) and radius_arcmin >= LARGE_RADIUS_ARCMIN:
                entries.append({
                    "x": float(px[i]),
                    "y": float(py[i]),
                    "radius_px": None,  # large: name only
                    "label": label,
                    "kind": kind or "dso",
                })
            else:
                radius_px = DEFAULT_SMALL_RADIUS_PX
                if radius_arcmin is not None and np.isfinite(radius_arcmin) and radius_arcmin > 0:
                    radius_px = max(4.0, (radius_arcmin * 60.0) / max(arcsec_per_px, 1e-9))
                    radius_px = min(radius_px, 60.0)
                entries.append({
                    "x": float(px[i]),
                    "y": float(py[i]),
                    "radius_px": float(radius_px),
                    "label": label,
                    "kind": kind or ("star" if src_name == "stars.csv" else "dso"),
                })
    return entries


__all__ = ["entries_for_view", "LARGE_RADIUS_ARCMIN", "DEFAULT_SMALL_RADIUS_PX"]
