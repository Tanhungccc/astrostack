"""AP-33: Memmap 6-byte Star Index Provider, Dominance Distance Selection, & Deadline-Guarded Solver.

Clean-room architecture anchored to ``skyshot-solver`` (Apache-2.0):
  1. Compact binary ``ASTIDX01`` file format (32-byte header + packed 6-byte star records
     sorted by quantized declination) mapped read-only via ``memmap2`` once per session
     in a process-wide singleton cache (``< 5 ms`` warm/cold init).
  2. Dominance Distance selection:
     ``d_i = min_{j : flux[j] > flux[i]} hypot(x_i - x_j, y_i - y_j)``
     making bright anchor rankings invariant under arbitrary exposure depth scaling.
  3. Hard ``deadline_ms`` guard (default ``1500 ms``) returning ``wcs_deadline_exceeded``
     instead of stalling on blind/star-poor fields.

CPU acceleration: Rust PyO3 ``astrostack_core_rs.wcs`` with safe Python/NumPy ``mmap`` fallback
controlled by ``ASTROSTACK_DISABLE_RUST=1``.
"""

from __future__ import annotations

import math
import mmap
import os
from pathlib import Path
import struct
import time
from typing import Any, Mapping

import numpy as np
from astropy.wcs import WCS

from astrostack.celestial.plate_solving.triangle import PlateMatch, PlateSolution
from astrostack.celestial.wcs_check import decoy_poisson_wcs_check
from astrostack.errors import WCSBootstrapError

DEFAULT_SOLVE_DEADLINE_MS = 1500.0
_INDEX_MAGIC = b"ASTIDX01"
_INDEX_HEADER_BYTES = 32
_INDEX_RECORD_BYTES = 6
_Q20_MAX = float((1 << 20) - 1)

# Python-side singleton mmap fallback cache (when ASTROSTACK_DISABLE_RUST=1)
_PY_MMAP_CACHE: dict[Path, tuple[mmap.mmap, Any, int, int]] = {}


def _rust_wcs():
    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        mod = getattr(astrostack_core_rs, "wcs", None)
        if mod is not None and hasattr(mod, "open_star_index_mmap_rs"):
            return mod
    except Exception:
        pass
    from pathlib import Path as _Path
    import sys as _sys

    rs_py = _Path(__file__).resolve().parents[4] / "rust" / "astrostack_core_rs" / "python"
    if rs_py.is_dir() and str(rs_py) not in _sys.path:
        _sys.path.insert(0, str(rs_py))
        try:
            import astrostack_core_rs  # type: ignore

            mod = getattr(astrostack_core_rs, "wcs", None)
            if mod is not None and hasattr(mod, "open_star_index_mmap_rs"):
                return mod
        except Exception:
            return None
    return None


def _build_star_index_python(path: Path, ra: np.ndarray, dec: np.ndarray, mag: np.ndarray) -> int:
    fin = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
    ra_v = np.mod(ra[fin], 360.0)
    dec_v = np.clip(dec[fin], -90.0, 90.0)
    mag_v = mag[fin]
    ra_q = np.clip(np.rint((ra_v / 360.0) * _Q20_MAX), 0, _Q20_MAX).astype(np.uint64)
    dec_q = np.clip(np.rint(((dec_v + 90.0) / 180.0) * _Q20_MAX), 0, _Q20_MAX).astype(np.uint64)
    mag_q = np.clip(np.rint((mag_v + 2.0) * 10.0), 0, 255).astype(np.uint64)

    order = np.lexsort((mag_q, ra_q, dec_q))
    ra_q = ra_q[order]
    dec_q = dec_q[order]
    mag_q = mag_q[order]
    n_stars = int(order.size)

    words = (ra_q | (dec_q << 20) | (mag_q << 40)).astype("<u8")
    raw6 = words.view(np.uint8).reshape(n_stars, 8)[:, :6].tobytes()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".astidx.tmp")
    hdr = struct.pack("<8sIIQII", _INDEX_MAGIC, 1, n_stars, _INDEX_HEADER_BYTES, 1, 0)
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        f.write(raw6)
    os.replace(tmp_path, path)
    _PY_MMAP_CACHE.pop(path.resolve(), None)
    return n_stars


def build_star_index(
    path: str | Path,
    ra_deg: Any,
    dec_deg: Any,
    mag: Any,
) -> int:
    """Build an atomic 6-byte/star packed binary index sorted by declination."""
    p = Path(path)
    ra = np.ascontiguousarray(np.asarray(ra_deg, dtype=np.float64).ravel())
    dec = np.ascontiguousarray(np.asarray(dec_deg, dtype=np.float64).ravel())
    m = np.ascontiguousarray(np.asarray(mag, dtype=np.float64).ravel())
    if ra.size != dec.size or ra.size != m.size:
        raise ValueError("ra_deg, dec_deg, mag lengths must match")
    rs = _rust_wcs()
    if rs is not None and hasattr(rs, "build_star_index_rs"):
        return int(rs.build_star_index_rs(str(p), ra, dec, m))
    return _build_star_index_python(p, ra, dec, m)


def build_star_index_from_csv(csv_path: str | Path, out_path: str | Path | None = None) -> Path:
    """Convert a Gaia CSV cache file (``ra,dec,phot_g_mean_mag``) to `.astidx` memmap index."""
    import pandas as pd

    src = Path(csv_path)
    dst = Path(out_path) if out_path is not None else src.with_suffix(".astidx")
    df = pd.read_csv(src)
    mag_col = "phot_g_mean_mag" if "phot_g_mean_mag" in df.columns else "mag"
    mag_vals = (
        df[mag_col].to_numpy(dtype=np.float64)
        if mag_col in df.columns
        else np.full(len(df), 12.0, dtype=np.float64)
    )
    build_star_index(dst, df["ra"].to_numpy(dtype=np.float64), df["dec"].to_numpy(dtype=np.float64), mag_vals)
    return dst


def _open_star_index_python(path: Path) -> tuple[mmap.mmap, int, int, bool, float]:
    t0 = time.perf_counter()
    key = path.resolve()
    cached = _PY_MMAP_CACHE.get(key)
    if cached is not None:
        mm, _fh, n_stars, star_off = cached
        return mm, n_stars, star_off, True, (time.perf_counter() - t0) * 1000.0
    fh = open(key, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    magic, version, n_stars, star_off, _flags, _res = struct.unpack(
        "<8sIIQII", mm[:_INDEX_HEADER_BYTES]
    )
    if magic != _INDEX_MAGIC or version != 1:
        mm.close()
        fh.close()
        raise ValueError("Invalid .astidx file")
    if len(mm) < star_off + n_stars * _INDEX_RECORD_BYTES:
        mm.close()
        fh.close()
        raise ValueError("Truncated .astidx file")
    _PY_MMAP_CACHE[key] = (mm, fh, n_stars, star_off)
    return mm, n_stars, star_off, False, (time.perf_counter() - t0) * 1000.0


def open_star_index_mmap(path: str | Path) -> dict[str, Any]:
    """Map an ``.astidx`` binary index into the process-wide singleton cache."""
    p = Path(path)
    rs = _rust_wcs()
    if rs is not None and hasattr(rs, "open_star_index_mmap_rs"):
        return dict(rs.open_star_index_mmap_rs(str(p)))
    _, n_stars, _, already_loaded, init_ms = _open_star_index_python(p)
    return {
        "path": str(p),
        "n_stars": int(n_stars),
        "already_loaded": bool(already_loaded),
        "init_ms": float(init_ms),
    }


def clear_star_index_cache() -> int:
    """Release cached memmap index handles (primarily for tests)."""
    total = 0
    rs = _rust_wcs()
    if rs is not None and hasattr(rs, "clear_star_index_mmap_cache_rs"):
        total += int(rs.clear_star_index_mmap_cache_rs())
    for mm, fh, _, _ in _PY_MMAP_CACHE.values():
        try:
            mm.close()
        finally:
            fh.close()
        total += 1
    _PY_MMAP_CACHE.clear()
    return total


def _query_cone_python(
    path: Path, ra_deg: float, dec_deg: float, radius_deg: float, max_stars: int
) -> np.ndarray:
    mm, n_stars, star_off, _, _ = _open_star_index_python(path)
    if n_stars == 0 or radius_deg <= 0.0:
        return np.zeros((0, 3), dtype=np.float64)
    buf = np.frombuffer(
        mm, dtype=np.uint8, count=n_stars * _INDEX_RECORD_BYTES, offset=star_off
    ).reshape(n_stars, 6)
    padded = np.zeros((n_stars, 8), dtype=np.uint8)
    padded[:, :6] = buf
    words = padded.view("<u8").ravel()
    dec_q_all = (words >> 20) & np.uint64(0xFFFFF)
    dq_lo = int(max(0, math.floor(((max(-90.0, dec_deg - radius_deg) + 90.0) / 180.0) * _Q20_MAX)))
    dq_hi = int(min(int(_Q20_MAX), math.ceil(((min(90.0, dec_deg + radius_deg) + 90.0) / 180.0) * _Q20_MAX)))
    i0 = int(np.searchsorted(dec_q_all, dq_lo, side="left"))
    i1 = int(np.searchsorted(dec_q_all, dq_hi, side="right"))
    if i1 <= i0:
        return np.zeros((0, 3), dtype=np.float64)

    sub = words[i0:i1]
    s_ra = ((sub & np.uint64(0xFFFFF)).astype(np.float64) / _Q20_MAX) * 360.0
    s_dec = (((sub >> 20) & np.uint64(0xFFFFF)).astype(np.float64) / _Q20_MAX) * 180.0 - 90.0
    s_mag = ((sub >> 40) & np.uint64(0xFF)).astype(np.float64) / 10.0 - 2.0

    ra0r, dec0r = math.radians(ra_deg % 360.0), math.radians(max(-90.0, min(90.0, dec_deg)))
    rar, decr = np.radians(s_ra), np.radians(s_dec)
    a = np.sin((decr - dec0r) * 0.5) ** 2 + math.cos(dec0r) * np.cos(decr) * np.sin((rar - ra0r) * 0.5) ** 2
    sep = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    mask = sep <= math.radians(radius_deg)
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float64)
    out = np.column_stack([s_ra[mask], s_dec[mask], s_mag[mask]])
    out = out[np.argsort(out[:, 2], kind="mergesort")]
    if max_stars > 0 and len(out) > max_stars:
        out = out[:max_stars]
    return out


def query_star_index_cone(
    path: str | Path,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    max_stars: int = 500,
) -> np.ndarray:
    """Query `(ra, dec, mag)` array within cone from mmap star index."""
    p = Path(path)
    rs = _rust_wcs()
    if rs is not None and hasattr(rs, "query_star_index_cone_rs"):
        ra, dec, mag = rs.query_star_index_cone_rs(
            str(p), float(ra_deg), float(dec_deg), float(radius_deg), int(max_stars)
        )
        if len(ra) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        return np.column_stack([ra, dec, mag])
    return _query_cone_python(p, float(ra_deg), float(dec_deg), float(radius_deg), int(max_stars))


def _select_dominance_python(xy: np.ndarray, flux: np.ndarray, max_stars: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(xy.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.float64)
    diag = max(1.0, float(np.hypot(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))))
    order = np.argsort(-flux, kind="mergesort")
    dom = np.full(n, diag, dtype=np.float64)
    for rank in range(1, n):
        i = int(order[rank])
        brighter = order[:rank]
        strictly = brighter[flux[brighter] > flux[i]]
        if strictly.size > 0:
            d = np.hypot(xy[i, 0] - xy[strictly, 0], xy[i, 1] - xy[strictly, 1])
            dom[rank] = float(np.min(d))
    rank_order = np.lexsort((-flux[order], -dom))
    sel = order[rank_order]
    sel_dom = dom[rank_order]
    if max_stars > 0:
        sel = sel[:max_stars]
        sel_dom = sel_dom[:max_stars]
    return sel.astype(np.intp), sel_dom


def select_dominance_stars(
    xy: Any,
    flux: Any,
    *,
    max_stars: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank stars by Dominance Distance (exposure-depth invariant anchor ordering)."""
    pts = np.ascontiguousarray(np.asarray(xy, dtype=np.float64))
    fl = np.ascontiguousarray(np.asarray(flux, dtype=np.float64).ravel())
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"xy must have shape (N, 2), got {pts.shape}")
    if pts.shape[0] != fl.size:
        raise ValueError("xy and flux lengths must match")
    rs = _rust_wcs()
    if rs is not None and hasattr(rs, "select_dominance_stars_rs"):
        idx, dom = rs.select_dominance_stars_rs(pts, fl, int(max_stars))
        return np.asarray(idx, dtype=np.intp), np.asarray(dom, dtype=np.float64)
    return _select_dominance_python(pts, fl, int(max_stars))


def _wcs_from_cd_outcome(res: Mapping[str, Any]) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [float(res["crval_ra"]), float(res["crval_dec"])]
    w.wcs.crpix = [float(res["crpix_x"]), float(res["crpix_y"])]
    w.wcs.cd = np.array(
        [
            [float(res["cd1_1"]), float(res["cd1_2"])],
            [float(res["cd2_1"]), float(res["cd2_2"])],
        ],
        dtype=np.float64,
    )
    return w


def solve_plate_memmap(
    index_path: str | Path,
    img_xy: Any,
    img_flux: Any,
    image_shape: tuple[int, int],
    *,
    seed_radec: tuple[float, float],
    pixel_scale_arcsec: float | None = None,
    scale_tolerance: float = 0.25,
    search_radius_deg: float = 3.0,
    max_stars: int = 36,
    deadline_ms: float = DEFAULT_SOLVE_DEADLINE_MS,
) -> PlateSolution:
    """Solve WCS offline using memmapped `.astidx` + Dominance Distance + hard `deadline_ms`."""
    t0 = time.perf_counter()
    pts = np.ascontiguousarray(np.asarray(img_xy, dtype=np.float64))
    fl = np.ascontiguousarray(np.asarray(img_flux, dtype=np.float64).ravel())
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 4:
        raise WCSBootstrapError("wcs_few_stars", f"Need >=4 detections, got {pts.shape}")
    h, w = int(image_shape[0]), int(image_shape[1])
    seed_ra, seed_dec = float(seed_radec[0]), float(seed_radec[1])
    dl_ms = max(0, int(round(float(deadline_ms))))

    rs = _rust_wcs()
    if rs is not None and hasattr(rs, "solve_plate_memmap_rs"):
        try:
            res = rs.solve_plate_memmap_rs(
                str(index_path),
                pts,
                fl,
                h,
                w,
                seed_ra,
                seed_dec,
                None if pixel_scale_arcsec is None else float(pixel_scale_arcsec),
                float(scale_tolerance),
                float(search_radius_deg),
                int(max_stars),
                dl_ms,
            )
        except ValueError as exc:
            msg = str(exc)
            reason = msg.split(":", 1)[0].strip() if ":" in msg else "wcs_no_match"
            raise WCSBootstrapError(reason, msg) from exc
        status = str(res["status"])
        if status == "wcs_deadline_exceeded":
            raise WCSBootstrapError(
                "wcs_deadline_exceeded",
                f"memmap plate solve exceeded deadline_ms={dl_ms}ms (elapsed={res['elapsed_ms']:.2f}ms)",
            )
        if status != "ok":
            raise WCSBootstrapError(
                status,
                f"memmap plate solve failed ({status}, decoy={res.get('decoy_verdict')}, p={res.get('decoy_p')})",
            )
        wcs = _wcs_from_cd_outcome(res)
        n_m = int(res["n_matches"])
        rms = float(res["rms_arcsec"])
        conf = min(1.0, n_m / max(1, pts.shape[0])) * math.exp(-rms / 10.0)
        return PlateSolution(
            wcs=wcs,
            matches=tuple(PlateMatch(i, i, (0.0, 0.0), (0.0, 0.0), rms) for i in range(n_m)),
            rms_arcsec=rms,
            confidence=float(conf),
            method="memmap_quad",
            quads_matched=n_m,
            catalog_id=str(index_path),
        )

    # Pure-Python fallback respecting exact same deadline_ms + dominance selection + Decoy-Poisson
    if dl_ms == 0:
        raise WCSBootstrapError("wcs_deadline_exceeded", "memmap fallback exceeded deadline_ms=0ms")
    cone = query_star_index_cone(
        index_path, seed_ra, seed_dec, float(search_radius_deg), max_stars=500
    )
    if (time.perf_counter() - t0) * 1000.0 >= float(dl_ms):
        raise WCSBootstrapError("wcs_deadline_exceeded", f"memmap fallback exceeded {dl_ms}ms")
    if len(cone) < 4:
        raise WCSBootstrapError("wcs_no_catalog", "fewer than 4 stars in cone")
    from astrostack.celestial.plate_solving.solver import QuadHashParams, solve_from_pixels

    rem_ms = max(1.0, float(dl_ms) - (time.perf_counter() - t0) * 1000.0)
    ord_idx, _ = select_dominance_stars(pts, fl, max_stars=max_stars)
    sol = solve_from_pixels(
        pts[ord_idx],
        cone,
        seed=(seed_ra, seed_dec),
        image_shape=(h, w),
        params=QuadHashParams(
            pixel_scale_arcsec=pixel_scale_arcsec,
            scale_tolerance=float(scale_tolerance),
            search_radius_deg=float(search_radius_deg),
            deadline_ms=rem_ms,
        ),
        catalog_id=str(index_path),
    )
    sky = sol.wcs.all_pix2world(pts, 0)
    decoy = decoy_poisson_wcs_check(sky[:, 0], sky[:, 1], cone[:, 0], cone[:, 1])
    if decoy["verdict"] == "bad":
        raise WCSBootstrapError("wcs_decoy_rejected", "memmap fallback rejected by Decoy-Poisson")
    return sol
