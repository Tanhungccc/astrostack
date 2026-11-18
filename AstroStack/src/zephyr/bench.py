r"""Synthetic ground-truth benchmark: ZEPHYR against Siril's actual resampler.

Why synthetic at all, when the repo has four real fields (card 50): because
"sharper" and "less ringing" are only falsifiable against a *known* image.  A
real field has no ground truth, so any metric on it can be moved by the choice
of debayer, stretch or sky annulus — the trap card 50 and card 52 both fell
into.  Here the truth is analytic: pixel-integrated Gaussians, so the exact
cell value is known to ``erf`` precision, and every candidate is scored against
the same array (:func:`zephyr.psf_qa.recon_report` refuses unequal canvases).

Two measurements are run:

``single``
    one frame, one sub-pixel shift.  Isolates stage 1 from stage 2 — this is
    the head-to-head against ``cv2.INTER_LANCZOS4`` + Siril's clamp
    (``opencv.cpp:533-546``) with the same 8-cell support.

``stack``
    N frames with random sub-pixel dither, noise and optional cosmic rays.
    Stage 2 (ZEPHYR drizzle) against the "Siril-style" recipe: the same
    clamped-Lanczos warp per frame, then a sigma-clipped mean (what
    ``seqapplyreg -> stack rej 3 3`` does).

Read the table, not an adjective: ``flux_error_pct`` and ``undershoot`` are the
axes where Lanczos-4 clamping is structurally wrong (card 04 §1.1), ``fwhm_px``
is where an over-smoothed engine pretends to win.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from zephyr.competitors import lanczos4_warp, siril_clamped_lanczos4
from zephyr.drizzle import zephyr_stack
from zephyr.psf_qa import ReconReport, compare_reconstructions, halo_depth
from zephyr.types import ReconReport as _RR  # noqa: F401  (re-export surface)
from zephyr.types import WarpConfig, ZephyrConfig, robust_sky_stats
from zephyr.weno import shift2d

__all__ = ["benchmark_synthetic", "format_table", "sigma_clip_mean", "star_field"]


def star_field(shape, stars, sigma, sky=1000.0) -> np.ndarray:
    r"""Exact pixel-box-integrated Gaussian stars on a flat sky.

    ``stars`` is a sequence of ``(x, y, flux)`` with sub-pixel positions.  The
    value of a pixel is the analytic integral of the Gaussian over the pixel
    square, ``flux * Ex * Ey``, with ``Ex`` from ``erf`` — *not* a point sample,
    which is the whole premise of the undersampling argument (Lauer 2002: the
    detector integrates over the pixel area, ``I = O (x) (P (x) Pi) · Ш + N``).
    """
    from scipy.special import erf

    h, w = shape
    out = np.full(shape, float(sky), dtype=np.float64)
    s2 = math.sqrt(2.0) * float(sigma)
    xs = np.arange(w)
    ys = np.arange(h)
    for (x0, y0, flux) in stars:
        ex = 0.5 * (erf((xs + 0.5 - x0) / s2) - erf((xs - 0.5 - x0) / s2))
        ey = 0.5 * (erf((ys + 0.5 - y0) / s2) - erf((ys - 0.5 - y0) / s2))
        out += flux * np.outer(ey, ex)
    return out


def _place_stars(shape, n, rng, min_sep=30.0, margin=22.0):
    h, w = shape
    stars: list[tuple[float, float, float]] = []
    for _ in range(4000):
        if len(stars) >= n:
            break
        x = rng.uniform(margin, w - 1 - margin)
        y = rng.uniform(margin, h - 1 - margin)
        if all((x - a) ** 2 + (y - b) ** 2 > min_sep ** 2 for a, b, _ in stars):
            stars.append((x, y, rng.uniform(6.0e4, 4.0e5)))
    return stars


def sigma_clip_mean(stack, k_low=3.0, k_high=3.0, iters=3) -> np.ndarray:
    """Siril's ``rej 3 3``: iterative symmetric sigma-clipped mean.

    Implemented here (rather than imported) so the benchmark measures the
    *recipe*, not our production engine, and because the comparison must stay
    honest about which rejection rule the competitor used.
    """
    a = np.array(stack, dtype=np.float64)
    keep = np.isfinite(a)
    for _ in range(int(iters)):
        m = np.where(keep, a, np.nan)
        mu = np.nanmedian(m, axis=0)
        mad = np.nanmedian(np.abs(m - mu), axis=0)
        sigma = np.maximum(1.4826 * mad, 1e-9)
        new = np.isfinite(a) & (a - mu <= k_high * sigma) & (a - mu >= -k_low * sigma)
        if np.array_equal(new, keep):
            break
        keep = new
    with np.errstate(invalid="ignore"):
        out = np.nanmean(np.where(keep, a, np.nan), axis=0)
    return np.where(np.any(keep, axis=0), out, np.nan)


def benchmark_synthetic(*, size: int = 161, n_stars: int = 12, fwhm: float = 2.6,
                        n_frames: int = 12, n_cr: int = 0, noise: float = 9.0,
                        seed: int = 7, phase: float = 0.37, sky: float = 1000.0,
                        cfg: WarpConfig | None = None,
                        params: ZephyrConfig | None = None) -> list[ReconReport]:
    """Run both measurements and return ranked :class:`ReconReport` lists.

    The returned list is the concatenation ``[single…, stack…]``; names carry
    the stage prefix so a table row can never be misread as the other stage.
    """
    rng = np.random.default_rng(int(seed))
    shape = (int(size), int(size))
    sigma_px = float(fwhm) / 2.3548200450309493
    stars = _place_stars(shape, n_stars, rng)
    cfg = cfg or WarpConfig(block_rows=max(16, min(256, size)))
    reports: list[ReconReport] = []

    # ---------- stage 1: single frame, one sub-pixel shift
    truth1 = star_field(shape, [(x + phase, y - 0.5 * phase, f)
                                for x, y, f in stars], sigma_px, sky)
    frame1 = star_field(shape, stars, sigma_px, sky)
    f32 = frame1.astype(np.float32)
    cand = {
        "single ZEPHYR FV-WENO6": shift2d(frame1, phase, -0.5 * phase, cfg),
        "single Siril clamped L4 (default)": siril_clamped_lanczos4(f32, phase, -0.5 * phase),
        "single Lanczos-4 unclamped": lanczos4_warp(f32, phase, -0.5 * phase),
    }
    iy, ix = np.unravel_index(int(np.argmax(truth1)), shape)
    reports += compare_reconstructions(cand, truth1, edge={"jump": 5000.0},
                                       halo_at=(iy, ix))

    # ---------- stage 2: dithered stack with noise (+ optional CRs)
    if n_frames > 1:
        shifts = [(rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6))
                  for _ in range(n_frames)]
        frames = [star_field(shape, [(x + dx, y + dy, f) for x, y, f in stars],
                             sigma_px, sky) + rng.normal(scale=noise, size=shape)
                  for dx, dy in shifts]
        n_injected = 0
        for k in range(min(n_cr, len(frames)) if n_cr else 0):
            idx = rng.choice(shape[0] * shape[1], size=25, replace=False)
            yy, xx = np.unravel_index(idx, shape)
            for y, x in zip(yy, xx):
                if frames[k][y, x] < sky + 3.0 * noise:
                    frames[k][y, x] += rng.uniform(3.0e3, 9.0e3)
                    n_injected += 1
        p = params or ZephyrConfig()
        # SIGN CONVENTION (card 04 §5, pinned by test_zephyr_stack_aligns_stars):
        # a frame whose content sits at (+dx, +dy) relative to the target grid
        # must be drizzled with (-dx, -dy), because ``shifts`` is the
        # displacement ZEPHYR *applies* (same contract as weno.shift2d).
        inv_shifts = [(-dx, -dy) for dx, dy in shifts]
        res = zephyr_stack(frames, inv_shifts, p)
        stacked = np.stack([shift2d(f, -dx, -dy, cfg) for f, (dx, dy) in zip(frames, shifts)])
        siril_like = np.stack([siril_clamped_lanczos4(f.astype(np.float32), -dx, -dy)
                               for f, (dx, dy) in zip(frames, shifts)])
        l4_like = np.stack([lanczos4_warp(f.astype(np.float32), -dx, -dy)
                            for f, (dx, dy) in zip(frames, shifts)])
        truth2 = star_field(shape, [(x + np.mean([dx for dx, _ in shifts]),
                                    y + np.mean([dy for _, dy in shifts]), f)
                                   for x, y, f in stars], sigma_px, sky)
        # ZEPHYR's own reference grid is frame 0, so compare on frame 0's grid
        truth0 = star_field(shape, stars, sigma_px, sky)
        cand2 = {
            "stack ZEPHYR drizzle": res.image[0],
            "stack ZEPHYR warp + clip": sigma_clip_mean(stacked),
            "stack Siril clamped L4 + rej 3 3": sigma_clip_mean(siril_like),
            "stack Lanczos-4 + rej 3 3": sigma_clip_mean(l4_like),
        }
        rs = compare_reconstructions(cand2, truth0, edge={"jump": 5000.0},
                                     halo_at=(iy, ix))
        for r in rs:
            extra = dict(r.extra)
            extra["cr_injected"] = n_injected
            extra["gate_clamped"] = res.n_clamped
            extra["gate_rejected"] = res.n_rejected
            extra["pixfrac"] = [round(x, 4) for x in res.pixfrac]
            extra["entropy"] = round(res.dither_entropy, 4)
            r = ReconReport(**{**r.__dict__, "extra": extra})
            reports.append(r)
        reports += _bench_supersample(shape, stars, sigma_px, sky, noise, rng,
                                     frames, shifts, cfg, p, n_injected)
    return reports


def _bench_supersample(shape, stars, sigma_px, sky, noise, rng, frames, shifts,
                       cfg, params, n_injected):
    r"""Stage 2 on a ``2x`` output grid — the regime drizzle is built for.

    Card 02 §2.2 is explicit that FWHM recovery comes from ``S > 1``, not from
    drizzle at native scale, so measuring only at ``S = 1`` would be measuring
    the wrong claim.  The truth is generated analytically **on the output
    grid**, and every rival is resampled onto that same grid with its own
    kernel (:mod:`zephyr.rivals`), so no number compares two samplings (the
    card-50 trap) and no rival is handicapped by an upsampling shortcut.
    """
    from dataclasses import replace

    from zephyr.drizzle import zephyr_stack
    from zephyr.rivals import warp_to_grid, warp_to_grid_siril, zephyr_warp_to_grid

    s = 2.0
    big = (shape[0] * int(s), shape[1] * int(s))
    # UNITS on the fine grid (this is the whole trap at S > 1): the delivered
    # master is *counts per output pixel* (F&H eq. 5 divides by S^2), so the
    # analytic truth must put sky/S^2 in each fine pixel and every rival -- which
    # preserves the input pixel's ADU value -- must be divided by S^2 too.
    # Getting only half of this right is how the first S=2 run "showed" ZEPHYR
    # -30% flux and the rivals +300%: both were unit bugs, not engines.
    truth = star_field(big, [(s * x, s * y, f) for x, y, f in stars],
                       s * sigma_px, sky / (s * s))
    p = replace(params, scale=s)
    inv = [(-dx, -dy) for dx, dy in shifts]
    res = zephyr_stack(frames, inv, p)
    conv = 1.0 / (s * s)
    zep = np.stack([zephyr_warp_to_grid(f, ax, ay, s, cfg) * conv
                    for f, (ax, ay) in zip(frames, inv)])
    sir = np.stack([warp_to_grid_siril(f, ax, ay, s) * conv
                    for f, (ax, ay) in zip(frames, inv)])
    l4 = np.stack([warp_to_grid(f, ax, ay, s, "lanczos4") * conv
                   for f, (ax, ay) in zip(frames, inv)])
    cands = {
        "stack2x ZEPHYR drizzle S=2": res.image[0],
        "stack2x ZEPHYR warp2x + clip": sigma_clip_mean(zep),
        "stack2x Siril clamped L4 + rej": sigma_clip_mean(sir),
        "stack2x Lanczos-4 + rej": sigma_clip_mean(l4),
    }
    iy, ix = np.unravel_index(int(np.argmax(truth)), big)
    out = compare_reconstructions(cands, truth, edge={"jump": 5000.0},
                                  halo_at=(iy, ix), sample_step=s)
    for r in out:
        extra = dict(r.extra)
        extra.update({"scale": s, "pixfrac": [round(x, 4) for x in res.pixfrac],
                      "gate_rejected": res.n_rejected,
                      "gate_clamped": res.n_clamped,
                      "cr_injected": n_injected})
        r.__dict__.update(ReconReport(**{**r.__dict__, "extra": extra}).__dict__)
    return out


def format_table(reports) -> str:
    head = (f"{'name':38s} {'fwhm':>7s} {'elong':>6s} {'flux%':>8s} {'rmse':>8s} "
            f"{'rmse_int':>8s} {'psnr':>7s} {'halo%':>7s} {'bias':>7s} {'n':>4s}")
    lines = [head, "-" * len(head)]
    for r in reports:
        halo = 100.0 * r.undershoot if np.isfinite(r.undershoot) else float("nan")
        bias = r.extra.get("centroid_bias_px", float("nan"))
        rmse_int = r.extra.get("rmse_interior", float("nan"))
        lines.append(
            f"{r.name:38s} {r.fwhm_px:7.4f} {r.elongation:6.3f} "
            f"{r.flux_error_pct:+8.4f} {r.rmse:8.3f} {rmse_int:8.3f} {r.psnr:7.2f} "
            f"{halo:7.3f} {bias:7.4f} {r.n_stars:4d}"
        )
    return "\n".join(lines)
