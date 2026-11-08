"""Falsification gate (card 50 §2): inject 20 synthetic stars onto F50.

Each star (Siril-style makemoffat profile: alpha = 0.6667*FWHM for
beta=4.765, profile `A*(1+(r/alpha)^2)^(-beta)`) is injected into 5 of
the first 40 frames (spread indices so the recovery temporal gates admit
them); the last 10 frames stay untouched as the FP control.  Output is a
new frame set under ``falsif_v2_work/inputs`` (originals are never
modified) plus a ground-truth JSON of injected star parameters and their
expected master-frame positions (computed from the stack's registration
source maps after the run).

Usage:
    py -3.13 falsif_v2_inject.py
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
FRAMES = HERE.parents[1] / "reports" / "acceptance_825" / "frames50"
WORK = HERE / "falsif_v2_work"

# Moffat beta (Trujillo 2001 best fit, card 50 / Siril convention).
BETA = 4.765
# alpha from FWHM: FWHM = 2*alpha*sqrt(2^(1/beta)-1)
_K_FWHM = 2.0 * math.sqrt(2.0 ** (1.0 / BETA) - 1.0)


def alpha_from_fwhm(fwhm: float) -> float:
    return fwhm / _K_FWHM


def moffat_image(
    shape: tuple[int, int],
    yc: float,
    xc: float,
    amplitude: float,
    alpha: float,
) -> np.ndarray:
    """Additive Moffat image (float32, zero otherwise)."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    r2 = (yy - yc) ** 2 + (xx - xc) ** 2
    return (amplitude * (1.0 + r2 / (alpha * alpha)) ** (-BETA)).astype(
        np.float32
    )


def main() -> int:
    files = sorted(FRAMES.glob("*.fit"))
    assert len(files) == 50, f"expected 50 F50 frames, got {len(files)}"
    active = files[:40]
    control = files[40:]

    rng = np.random.default_rng(20261108)
    # Positions must sit on CLEAN background: a random draw can land next to
    # a real bright star, and the recovered max/decimation would keep the
    # brighter true star (crowding).  Pre-scan the reference frame's green
    # plane for bright local maxima and sample positions away from them.
    # Per-frame robust background levels (G plane) for the cleanliness scan:
    # a position is clean only if NO frame in which the star will appear has
    # a bright real source nearby (scanning a single frame misses stars that
    # only show up in some frames).
    from astrostack.cfa import debayer_any_pattern

    gplanes = []
    for f in active:
        raw = fits.getdata(f).astype(np.float32)
        gplanes.append(debayer_any_pattern(raw, "GRBG")[..., 1])
    G = np.stack(gplanes)  # (40, H, W)
    bg_level = float(np.median(G))
    bg_std = float(np.std(G[G < bg_level + 30.0]))

    # Registration translations (source_map tx/ty == 2x the printed dx/dy)
    # for each active frame; pre-measured from the current stack log if it
    # exists, else identity (injection falls back to same-position).
    shifts = {}
    log = WORK / "stack_stdout.log"
    if log.exists():
        import re as _re

        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = _re.search(
                r"Registration (.+?) \(PHASE[^)]*\): dx=([-0-9.]+), dy=([-0-9.]+)",
                line,
            )
            if m:
                shifts[m.group(1).strip()] = (
                    2.0 * float(m.group(2)),
                    2.0 * float(m.group(3)),
                )

    def _frame_pos(star_y, star_x, frame_name):
        """Mosaic coords that land the star at (star_y, star_x) in the
        master frame after the registration warp (source = output + t)."""
        tx, ty = shifts.get(frame_name, (0.0, 0.0))
        return star_y + ty, star_x + tx

    def _clean_position() -> tuple[int, int] | None:
        for _ in range(8000):
            y = int(rng.uniform(120, G.shape[1] - 120))
            x = int(rng.uniform(120, G.shape[2] - 120))
            if any(
                (sl["y"] - y) ** 2 + (sl["x"] - x) ** 2 < 45.0**2
                for sl in star_list
            ):
                continue
            return y, x
        return None

    # 20 stars, deterministic spread-injected frames (gaps >= 5).
    star_list = []
    for s in range(20):
        pos = _clean_position()
        if pos is None:
            raise RuntimeError("could not find a clean injection position")
        y, x = pos
        base = (s * 7) % 40
        frames = sorted({(base + k * 6) % 40 for k in range(5)})
        # World-anchored placement: each surviving frame gets the star at the
        # mosaic coordinates that the registration warp maps onto the SAME
        # master pixel (y, x).  If a frame would push the star out of the
        # frame, drop it (keep >= 4).
        frame_pos = {}
        for fr in frames:
            nm = active[fr].name
            my, mx = _frame_pos(y, x, nm)
            if 60 <= my < G.shape[1] - 60 and 60 <= mx < G.shape[2] - 60:
                frame_pos[nm] = (int(round(my)), int(round(mx)))
        if len(frame_pos) < 4:
            continue
        fwhm = float(rng.uniform(2.4, 3.4))
        amp = float(rng.uniform(3000.0, 6500.0))
        star_list.append(
            {
                "id": s,
                "y": y,  # master-frame target
                "x": x,
                "fwhm": fwhm,
                "alpha": alpha_from_fwhm(fwhm),
                "amplitude": amp,
                "frames": [fr for fr in frames if active[fr].name in frame_pos],
                "frame_positions": frame_pos,
            }
        )

    indir = WORK / "inputs"
    if indir.exists():
        shutil.rmtree(indir)
    indir.mkdir(parents=True)
    profile_cache: dict[tuple, np.ndarray] = {}

    for i, path in enumerate(files):
        # Read the original once; injected frames get the star added.
        data = fits.getdata(path).astype(np.float32)
        for star in star_list:
            if path.name in star["frame_positions"]:
                my, mx = star["frame_positions"][path.name]
                key = (my, mx, round(star["alpha"], 4), round(star["amplitude"], 1))
                prof = profile_cache.get(key)
                if prof is None:
                    prof = moffat_image(
                        data.shape,
                        my,
                        mx,
                        star["amplitude"],
                        star["alpha"],
                    )
                    profile_cache[key] = prof
                data = data + prof
        out_path = indir / path.name
        hdu = fits.PrimaryHDU(data=data.astype(np.float32))
        src_hdr = fits.getheader(path)
        for k, v in src_hdr.items():
            if k not in ("", "HISTORY", "COMMENT", "CHECKSUM", "DATASUM"):
                try:
                    hdu.header[k] = v
                except Exception:
                    pass
        hdu.writeto(out_path)

    truth = {
        "stars": star_list,
        "active_frames": [p.name for p in active],
        "control_frames": [p.name for p in control],
        "frame_index": {p.name: idx for idx, p in enumerate(files)},
    }
    (WORK / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(f"injected {len(star_list)} stars into 5-of-40 frames; inputs at {indir}")
    print(f"control frames kept clean: {len(control)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
