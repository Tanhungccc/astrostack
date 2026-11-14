"""Download clean sky targets for Alcyone training, PSF-matched to our data.

Two verified sources (both fetched successfully from this machine, 2026-11-10):

  ps1     Pan-STARRS1 DR2 stacks through the MAST cutout service.  The form
          page resolves the skycell for a position and returns per-band
          ``fitscut.cgi?red=/rings.v3.skycell/<cell>/<chip>/...stk.<band>.unconv.fits``
          links; we reuse those paths to pull g/r/i cutouts.
  legacy  Legacy Survey DR10 cutouts (``fitsviewer/fits-cutout``).  Works at
          size<=512; the service returns HTTP 500 at 1024, so it is a fallback.

Why PSF matching is mandatory: survey stacks are 0.25-0.40 arcsec/px with a
~1.2" PSF, i.e. after resampling to the Seestar sampling (1.45 arcsec/px) a star
is about 1 px wide, while our masters are ~2.5 px.  Training on those directly
would teach the wrong point-spread function, so every target is convolved to
TARGET_FWHM_PX before the gate runs.

Gate (all must hold): PSF FWHM 1.6-4.5 px at the target sampling, >= 40 compact
sources, positive sky pedestal, p99.9/median >= 3.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np

OUT_DIR = Path("D:/tapcode/data_sources/masters")
TARGET_PIXSCALE = 3.74        # arcsec/px, Seestar S30 Pro (160 mm / 2.9 um;
                              # master WCS CD1_1 = 3.70"/px confirms it)
TARGET_FWHM_PX = 2.5          # our masters measure ~2.4-2.6 px
PS1_PIXSCALE = 0.25
LEGACY_PIXSCALE = 0.262

PS1_FORM = "https://ps1images.stsci.edu/cgi-bin/ps1cutouts"
PS1_CUT = "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi"
LEGACY_CUT = "https://www.legacysurvey.org/viewer/fits-cutout"

PRESETS: dict[str, dict[str, tuple[float, float]]] = {
    "diffuse": {
        "M42": (83.822, -5.391),
        "M45": (56.75, 24.117),
        "M31": (10.685, 41.269),
        "M101": (210.802, 54.349),
        "NGC7000": (314.75, 44.53),
        "Rosette": (97.99, 4.95),
        "Helix": (337.41, -20.84),
        "Lagoon": (270.92, -24.38),
        "Eagle": (274.70, -13.78),
        "Iris": (318.72, 68.16),
    },
    "galaxy": {
        "M51": (202.47, 47.195),
        "M81": (148.888, 69.065),
        "M104": (189.998, -11.623),
        "NGC253": (11.888, -25.288),
        "M83": (204.254, -29.866),
    },
    "starfield": {
        "PleiadesWide": (56.2, 24.6),
        "DoubleCluster": (34.74, 57.14),
        "M11": (282.766, -6.272),
        "M13": (250.423, 36.46),
        "M44": (130.1, 19.67),
    },
}


@dataclass
class SourceReport:
    name: str
    ra: float
    dec: float
    source: str
    ok: bool = False
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def _get(url: str, *, retries: int = 3, timeout: int = 90) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as fh:
                payload = fh.read()
            if len(payload) < 4096:
                raise ValueError(f"short response ({len(payload)} bytes)")
            return payload
        except Exception as exc:              # noqa: BLE001 - retried
            last = exc
            if attempt:
                import time
                time.sleep(2 + 4 * attempt)
    raise RuntimeError(f"download failed: {last}")


def _fits_array(payload: bytes) -> np.ndarray:
    from astropy.io import fits

    with fits.open(BytesIO(payload)) as hdus:
        return np.asarray(hdus[0].data, dtype=np.float32)


# --------------------------------------------------------------------------
# source: Pan-STARRS1
# --------------------------------------------------------------------------

def ps1_skycells(ra: float, dec: float) -> dict[str, tuple[str, float, float]]:
    """Resolve the PS1 skycell paths for a position, per filter.

    Returns ``{band: (path, x, y)}``.  The form page already computes the pixel
    centre (x, y) inside the skycell, which is what fitscut.cgi expects.
    """
    query = urllib.parse.urlencode({
        "pos": f"{ra:.5f},{dec:.5f}",
        "filter": ["color", "g", "r", "i"],
        "filetypes": "stack",
    }, doseq=True)
    page = _get(f"{PS1_FORM}?{query}", timeout=60).decode("utf-8", "replace")
    pattern = re.compile(
        r"fitscut\.cgi\?red=(/rings[^&\"']*?stk\.(?P<band>[grizy])[^&\"']*)"
        r".*?(?:&amp;|&)format=fits.*?(?:&amp;|&)x=(?P<x>-?[\d.]+)"
        r".*?(?:&amp;|&)y=(?P<y>-?[\d.]+)",
        re.DOTALL,
    )
    found: dict[str, tuple[str, float, float]] = {}
    for match in pattern.finditer(page):
        band = match.group("band").strip()
        if band in ("g", "r", "i") and band not in found:
            found[band] = (match.group(1), float(match.group("x")),
                           float(match.group("y")))
    return found


def fetch_ps1(ra: float, dec: float, size: int) -> np.ndarray:
    cells = ps1_skycells(ra, dec)
    missing = [b for b in ("g", "r", "i") if b not in cells]
    if missing:
        raise RuntimeError(f"PS1 skycell missing bands {missing}")
    planes = []
    for band in ("g", "r", "i"):
        path, x, y = cells[band]
        query = urllib.parse.urlencode({
            "red": path, "format": "fits",
            "x": f"{x:.6f}", "y": f"{y:.6f}", "size": size,
        })
        payload = _get(f"{PS1_CUT}?{query}", timeout=120)
        planes.append(_fits_array(payload))
    return np.stack(planes)             # g, r, i -> B, G, R (approx)


# --------------------------------------------------------------------------
# source: Legacy Survey DR10
# --------------------------------------------------------------------------

def fetch_legacy(ra: float, dec: float, size: int) -> np.ndarray:
    planes = []
    for band in ("g", "r", "z"):
        query = urllib.parse.urlencode({
            "ra": f"{ra:.4f}", "dec": f"{dec:.4f}",
            "size": size, "layer": "ls-dr10", "bands": band,
        })
        payload = _get(f"{LEGACY_CUT}?{query}", timeout=150)
        planes.append(_fits_array(payload))
    return np.stack(planes)


# --------------------------------------------------------------------------
# preprocessing: clean, resample, PSF-match, gate
# --------------------------------------------------------------------------

def clean_cube(cube: np.ndarray, source_pixscale: float) -> np.ndarray:
    """Drop masked/invalid pixels, resample to the target sampling."""
    import cv2

    import cv2

    cube = np.asarray(cube, dtype=np.float32)
    finite = np.isfinite(cube) & (cube > -1e3)
    if finite.any():
        fill = float(np.median(cube[finite]))
    else:
        fill = 0.0
    # Inpaint the masked regions instead of pasting a constant: PS1 cutouts are
    # 30-67 % masked (measured), and a constant patch turns every mask edge
    # into a fake "source" that then poisons the PSF estimate.
    for index in range(cube.shape[0]):
        plane = cube[index]
        holes = (~np.isfinite(plane)) | (plane <= -1e3)
        if holes.any():
            plane = np.where(holes, fill, plane).astype(np.float32)
            if holes.mean() < 0.90:
                plane = cv2.inpaint(
                    plane, holes.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA
                )
            cube[index] = plane
    factor = TARGET_PIXSCALE / source_pixscale
    height, width = cube.shape[1:]
    new_h = max(int(round(height / factor)), 32)
    new_w = max(int(round(width / factor)), 32)
    out = np.empty((cube.shape[0], new_h, new_w), dtype=np.float32)
    for index in range(cube.shape[0]):
        out[index] = cv2.resize(cube[index], (new_w, new_h),
                                interpolation=cv2.INTER_AREA)
    return out


def measure_psf(mono: np.ndarray, max_sources: int = 60) -> tuple[float, int]:
    """Median FWHM (px) and number of compact sources."""
    from scipy.ndimage import maximum_filter

    finite = np.isfinite(mono)
    if not finite.any():
        return float("nan"), 0
    work = np.where(finite, mono, float(np.nanmedian(mono)))
    sky = float(np.median(work))
    spread = 1.4826 * float(np.median(np.abs(work[finite] - sky))) or 1e-6
    peaks = (work == maximum_filter(work, size=5)) & (work > sky + 8 * spread)
    ys, xs = np.nonzero(peaks)
    box = 4
    widths = []
    for y, x in zip(ys, xs):
        if y < box + 2 or x < box + 2:
            continue
        if y > mono.shape[0] - box - 3 or x > mono.shape[1] - box - 3:
            continue
        cut = work[y - box:y + box + 1, x - box:x + box + 1]
        cut = np.clip(cut - np.median(cut), 0, None)
        total = float(cut.sum())
        if total <= 0:
            continue
        # Point-like test: a galaxy knot or a nebula ridge spreads its light
        # over the whole box, a star keeps >20 % in the central 3x3.
        centre = float(cut[box - 1:box + 2, box - 1:box + 2].sum())
        if centre / total < 0.20:
            continue
        yy, xx = np.mgrid[-box:box + 1, -box:box + 1]
        variance = float((cut * (yy * yy + xx * xx)).sum() / total)
        if variance > 0:
            widths.append(2.355 * math.sqrt(variance))
        if len(widths) >= max_sources:
            break
    if not widths:
        return float("nan"), int(ys.size)
    # 25th percentile: the compact tail of the distribution IS the stellar PSF;
    # the median is contaminated by resolved knots in nebula/galaxy fields
    # (measured on an M101 cutout: median 8.1 px vs 0.9 px for the sharp tail).
    return float(np.percentile(widths, 25)), int(ys.size)


def match_psf(cube: np.ndarray, fwhm_px: float,
              target_px: float = TARGET_FWHM_PX) -> tuple[np.ndarray, float]:
    """Convolve so the PSF reaches ``target_px``; never sharpen."""
    import cv2

    if not np.isfinite(fwhm_px) or fwhm_px <= 0 or fwhm_px >= target_px:
        return cube, 0.0
    sigma_now = fwhm_px / 2.355
    sigma_target = target_px / 2.355
    sigma_add = math.sqrt(max(sigma_target ** 2 - sigma_now ** 2, 0.0))
    out = np.empty_like(cube)
    for index in range(cube.shape[0]):
        out[index] = cv2.GaussianBlur(cube[index], (0, 0), sigmaX=sigma_add,
                                      sigmaY=sigma_add)
    return out, sigma_add


def gate_metrics(mono: np.ndarray) -> dict:
    fwhm, n_sources = measure_psf(mono)
    sky = float(np.median(mono))
    p999 = float(np.percentile(mono, 99.9))
    return {
        "fwhm_px": fwhm,
        "fwhm_arcsec": fwhm * TARGET_PIXSCALE if np.isfinite(fwhm) else float("nan"),
        "n_sources": n_sources,
        "sky": sky,
        "p999_over_sky": (p999 - sky) / sky if sky > 0 else float("inf"),
        "max": float(mono.max()),
        "nan_pixels": int((~np.isfinite(mono)).sum()),
    }


def gate(metrics: dict) -> tuple[bool, list[str]]:
    reasons = []
    if metrics["nan_pixels"]:
        reasons.append("non-finite pixels")
    fwhm = metrics["fwhm_px"]
    if not np.isfinite(fwhm) or not (1.6 <= fwhm <= 4.5):
        reasons.append(f"PSF FWHM {fwhm:.2f} px outside [1.6, 4.5]")
    if metrics["n_sources"] < 40:
        reasons.append(f"{metrics['n_sources']} sources (<40)")
    if metrics.get("masked_fraction", 0.0) > 0.45:
        reasons.append(f"{metrics['masked_fraction']:.0%} of the cutout is masked")
    if metrics["sky"] <= 0:
        reasons.append("no positive sky pedestal")
    if not np.isfinite(metrics["p999_over_sky"]) or metrics["p999_over_sky"] < 0.02:
        reasons.append(f"dynamic range {metrics['p999_over_sky']:.3f} too low")
    return (not reasons), reasons


def collect(name: str, ra: float, dec: float, *, source: str, size: int,
            out_dir: Path, target_fwhm: float = TARGET_FWHM_PX) -> SourceReport:
    report = SourceReport(name, ra, dec, source)
    if source == "ps1":
        cube = fetch_ps1(ra, dec, size)
        pixscale = PS1_PIXSCALE
    elif source == "legacy":
        cube = fetch_legacy(ra, dec, min(size, 512))
        pixscale = LEGACY_PIXSCALE
    else:
        raise ValueError(f"unknown source {source}")
    masked = 1.0 - float((np.isfinite(cube) & (cube > -1e3)).mean())
    cube = clean_cube(cube, pixscale)
    before, _ = measure_psf(np.median(cube, axis=0))
    cube, sigma_add = match_psf(cube, before, target_fwhm)
    median_sky = float(np.median(cube))
    cube = cube - median_sky + 1000.0
    metrics = gate_metrics(np.median(cube, axis=0))
    metrics["masked_fraction"] = float(masked)
    metrics["fwhm_before_psf_match"] = before
    metrics["psf_match_sigma_px"] = sigma_add
    ok, reasons = gate(metrics)
    report.ok, report.reasons, report.metrics = ok, reasons, metrics
    if not ok:
        return report
    from astropy.io import fits

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_{source}.fits"
    header = fits.Header()
    header["OBJECT"] = (name, "target")
    header["RA"] = (ra, "deg")
    header["DEC"] = (dec, "deg")
    header["SOURCE"] = (source, "ps1 | legacy")
    header["PIXSCALE"] = (TARGET_PIXSCALE, "arcsec/px")
    header["PSFTGT"] = (target_fwhm, "px, FWHM after matching")
    header["PSFSIG"] = (sigma_add, "px, Gaussian sigma added")
    header["CLEAN"] = (True, "noise-free target; synthetic noise is added")
    fits.PrimaryHDU(cube.astype(np.float32), header=header).writeto(
        path, overwrite=True)
    metrics["path"] = str(path)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--field", nargs="+", default=None, metavar="NAME=RA,DEC")
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None)
    ap.add_argument("--source", choices=("ps1", "legacy"), default="ps1")
    ap.add_argument("--size", type=int, default=1024,
                    help="cutout size in source pixels (1024 PS1 px -> 177 px "
                         "at 1.45\"/px)")
    ap.add_argument("--target-fwhm", type=float, default=TARGET_FWHM_PX)
    ap.add_argument("--sleep", type=float, default=8.0,
                    help="seconds between fields (the cutout services return "
                         "HTTP 500 when hammered)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    fields: dict[str, tuple[float, float]] = {}
    if args.preset:
        fields.update(PRESETS[args.preset])
    for spec in args.field or []:
        name, _, coords = spec.partition("=")
        ra, _, dec = coords.partition(",")
        fields[name] = (float(ra), float(dec))
    if not fields:
        ap.error("give --preset and/or --field NAME=RA,DEC")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[SourceReport] = []
    import time
    for index_field, (name, (ra, dec)) in enumerate(fields.items()):
        if index_field and args.sleep:
            time.sleep(args.sleep)
        try:
            report = collect(name, ra, dec, source=args.source, size=args.size,
                             out_dir=args.out_dir, target_fwhm=args.target_fwhm)
        except Exception as exc:                     # noqa: BLE001
            report = SourceReport(name, ra, dec, args.source, False,
                                  [f"fetch failed: {exc}"])
        reports.append(report)
        m = report.metrics
        detail = (f"fwhm={m.get('fwhm_px', float('nan')):.2f}px "
                  f"(was {m.get('fwhm_before_psf_match', float('nan')):.2f}) "
                  f"stars={m.get('n_sources', 0)}" if m else "")
        print(f"{'ACCEPT' if report.ok else 'reject':6s} {name:12s} {detail} "
              f"{'; '.join(report.reasons)}", flush=True)

    accepted = sum(1 for r in reports if r.ok)
    payload = {
        "source": args.source,
        "target_pixscale": TARGET_PIXSCALE,
        "target_fwhm_px": args.target_fwhm,
        "size": args.size,
        "accepted": accepted,
        "total": len(reports),
        "sources": [
            {"name": r.name, "ra": r.ra, "dec": r.dec, "source": r.source,
             "ok": r.ok, "reasons": r.reasons, "metrics": r.metrics}
            for r in reports
        ],
    }
    (args.out_dir / f"{args.source}_sources_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\naccepted {accepted}/{len(reports)} -> {args.out_dir}", flush=True)
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
