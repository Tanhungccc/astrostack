r"""Stage 2B — ZEPHYR's co-addition engine: exact-area drizzle with adaptive
drop size, an iterated in-loop Blot gate, and a coverage guarantee.

Why gather and not scatter
--------------------------
Scatter (loop input pixels, add into output) needs atomics or a locked
accumulator, so the result depends on thread order — the defect the repo calls
**S27** ("the tiled engine is NOT tile-invariant": 1503 differing pixels,
median |Δ| = 0.000 ADU, max |Δ| = 547.9 ADU).  Here every output pixel is
computed independently from the same small set of input pixels, so

* the result is bit-identical for any band size (``tile_rows`` is a RAM knob,
  never a quality knob) — asserted with ``max |Δ| == 0``, not ``median == 0``;
* no atomics, no sort, no frame-order dependence;
* the drop weight is a true overlap area (translation × scalar scale separates
  exactly; the general quad path is :func:`zephyr.geometry.clip_area`).

The contract is Fruchter & Hook 2002, PASP 114, 144 eq. (2)-(5)::

    W_o = sum_i a_io w_i,      I_o = sum_i d_i a_io w_i / W_o / S^2

with ``a_io >= 0`` everywhere: **no negative weight exists in stage 2**, which
is the structural reason it cannot ring (card 02 §2.2).

Adaptive pixfrac (the card-04 §1.3 correction)
----------------------------------------------
The report's ``p_opt = max(0.35, 1/sqrt(N_frames))`` is wrong twice: it ignores
that a Bayer channel covers only a fraction ``f_c`` of the sensor
(``f_R = f_B = 0.25``), and that dither may not fill phase space at all.
ZEPHYR measures the phase entropy ``eta`` of the realized sub-pixel offsets on
a ``B x B`` grid and solves for the largest drop that still guarantees
``tau_cov`` effective drops per output pixel per channel::

    E_c = N * f_c * eta * p^2 / S^2 >= tau_cov
    p   = sqrt(tau_cov * S^2 / (N * f_c * eta)),  clamped to [p_min, p_max]

``S^2`` sits in the numerator: upscaling *buys* coverage.  A sequence that
never dithers (``eta -> 0``) lands on ``p = p_max = 1`` — no holes — instead of
the NaN swiss cheese the fixed formula produces.

Iterated pilot (the card-04 §1.5 correction)
---------------------------------------------
One Blot pass is not enough and this is measurable, not theoretical: the pilot
is a mean, so a cosmic ray sits **inside its own reference**, and the
derivative term of the tolerance is then inflated by that very ray (measured:
with one pass a 4000-ADU spike in 1 of 5 frames survives as a +800 ADU bump).
AstroDrizzle dodges this by blotting against a *median* (F&H 2002 §6 steps
1-2).  ZEPHYR reaches the same state with a clamped mean iterated
``params.pilot_iters`` times: pass ``k``'s pilot is built from the clamped
samples of pass ``k-1``, so the tolerance collapses onto the real sky and the
spike is rejected — while the accumulator stays O(1) per pixel (no median
buffer, no ``drizztmp`` files on disk like Siril's ``applyreg.c:623``).
"""

from __future__ import annotations

import math

import warnings

import numpy as np

from zephyr.blot import blot_gate, blot_reference
from zephyr.geometry import channel_of_matrix, clip_area, drop_quad, map_corners
from zephyr.steering import kr_grid, steer_matrix
from zephyr.types import (
    CFA_FILL,
    SteeringConfig,
    WarpConfig,
    ZephyrConfig,
    ZephyrError,
    ZephyrResult,
    robust_sky_stats,
)

__all__ = [
    "phase_entropy",
    "adaptive_pixfrac",
    "noise_correlation_r",
    "drizzle_accumulate",
    "drizzle_finalize",
    "zephyr_stack",
    "zephyr_stack_tiled",
    "drizzle_accumulate_polygon",
]

_PHASE_BINS = 4
_W_COVERAGE = 0.35      # weight below this fraction of the median counts as thin


def phase_entropy(shifts, bins: int = _PHASE_BINS) -> float:
    r"""Normalized Shannon entropy of the realized sub-pixel dither phases.

    ``eta = H / log(bins^2)`` in ``[0, 1]``: 0 when every frame shares a phase
    (a small drop would cut holes), 1 when the phases fill the pixel evenly.
    Both axes are binned because a single-axis dither — the common case — is
    exactly what a 1-D formula misses.
    """
    ph = np.asarray(shifts, dtype=np.float64)
    if ph.ndim != 2 or ph.shape[1] != 2:
        raise ZephyrError(f"shifts must be (N, 2), got {ph.shape}")
    if ph.shape[0] < 2:
        return 0.0
    p = np.mod(ph, 1.0)
    ia = np.minimum((p[:, 0] * bins).astype(np.int64), bins - 1)
    ib = np.minimum((p[:, 1] * bins).astype(np.int64), bins - 1)
    hist = np.zeros((bins, bins), dtype=np.float64)
    np.add.at(hist, (ia, ib), 1.0)
    prob = hist / hist.sum()
    nz = prob > 0.0
    h = float(-np.sum(prob[nz] * np.log(prob[nz])))
    return min(1.0, h / math.log(bins * bins))


def noise_correlation_r(pixfrac: float, scale: float) -> float:
    r"""Fruchter & Hook 2002 eq. (11), in the **output-scale** convention.

    The paper writes ``s = dx_out/dx_in <= 1`` and ``r = p/s``; this package
    uses ``S = 1/s >= 1`` (Siril/AstroStack convention, card 04 §1.3), so the
    dimensionless ratio is ``r = p * S``::

        R = r / (1 - 1/(3r))   for r >= 1
        R = 1 / (1 - r/3)      for r <= 1

    ``R`` says how far the per-pixel sigma *understates* the sigma of a summed
    aperture: photometric error bars must be multiplied by ``R`` (variance by
    ``R^2``).  Reported per channel, since each channel has its own drop size.
    """
    r = float(pixfrac) * float(scale)
    if r <= 0.0:
        raise ZephyrError(f"pixfrac*scale must be > 0, got {r}")
    if r >= 1.0:
        return r / (1.0 - 1.0 / (3.0 * r))
    return 1.0 / (1.0 - r / 3.0)


def adaptive_pixfrac(n_frames: int, fill: float, entropy: float, scale: float,
                     params: ZephyrConfig) -> float:
    """Largest drop with ``tau_cov`` effective drops per output pixel.

    An explicit ``params.pixfrac`` overrides everything — that is the user's
    pinned knob, and it is honoured verbatim.
    """
    if params.pixfrac is not None:
        return float(params.pixfrac)
    denom = max(float(n_frames) * float(fill) * max(float(entropy), 1e-6), 1e-12)
    p = math.sqrt(params.tau_cov * float(scale) ** 2 / denom)
    return float(min(max(p, params.p_min), params.p_max))


def drizzle_accumulate(
    img: np.ndarray, wht: np.ndarray, ncont: np.ndarray, frame: np.ndarray,
    weight_map: np.ndarray, params: ZephyrConfig, dx: float, dy: float, *,
    pixfrac: float | None = None, frame_weight: float = 1.0, out_y0: int = 0,
) -> dict:
    r"""Add one frame into ``img``/``wht``/``ncont`` in place (gather form).

    ``img``/``wht`` are ``(C, band, W_out)`` float64, ``ncont`` is
    ``(band, W_out)`` int32, ``frame`` is the input plane (mono) or mosaic
    (CFA), ``weight_map`` its per-sample weight (0 = drop this sample), and
    ``out_y0`` the global output row where this band starts.

    Input pixel ``(x, y)`` is a square of side 1 shrunk to ``p`` and mapped to
    ``((x + dx) * S, (y + dy) * S)``.  A translation times a scalar separates,
    so x- and y-overlaps are exact closed forms and a whole band fills with a
    handful of broadcast operations.  A CFA mosaic routes each sample to its own
    channel by **detector** parity — the rule Siril's ``cdrizzlebox.c`` and the
    in-repo v2 core use — so channel identity is never created by interpolation.

    ``ncont`` is ``(band, W_out)`` int32 counting contributing samples of any
    channel.  For per-channel drop sizes (the CFA default) call once per channel
    with the weight map zeroed outside it — ``_accumulate_frame`` does that, and
    the shared ``ncont`` then counts every sample exactly once (audit M1).
    """
    if params.backend != "numpy":
        from zephyr.drizzle_numba import (
            drizzle_accumulate_fused, numba_available)
        if numba_available():
            return drizzle_accumulate_fused(
                img, wht, ncont, frame, weight_map, params, dx, dy,
                pixfrac=pixfrac, frame_weight=frame_weight, out_y0=out_y0)
        if params.backend == "numba":
            raise ZephyrError(
                "backend='numba' but the numba toolchain is not available "
                "(refusing to pretend — doctrine #5)")
        warnings.warn(
            "zephyr: numba unavailable — drizzle_accumulate falls back to the "
            "NumPy reference (loud by contract, card 04 §9.1)", stacklevel=2)
    a = np.asarray(frame, dtype=np.float64)
    wm = np.asarray(weight_map, dtype=np.float64) * float(frame_weight)
    if a.ndim != 2:
        raise ZephyrError(f"drizzle_accumulate needs a 2-D plane, got {a.shape}")
    if wm.shape != a.shape:
        raise ZephyrError(f"weight/frame shape mismatch {wm.shape} vs {a.shape}")
    s = float(params.scale)
    if pixfrac is None and params.pixfrac is None:
        raise ZephyrError(
            "drizzle_accumulate needs an explicit pixfrac (or a config with "
            "one): the adaptive value is computed by zephyr_stack, not here "
            "(audit N1)"
        )
    p = float(params.pixfrac if pixfrac is None else pixfrac)
    if not (0.0 < p <= 1.0):
        raise ZephyrError(f"pixfrac must be in (0, 1], got {p}")
    h_in, w_in = a.shape
    channels = img.shape[0]
    out_h, out_w = img.shape[1], img.shape[2]
    if wht.shape != img.shape or ncont.shape != (out_h, out_w):
        raise ZephyrError("accumulator shapes do not match the requested band")
    half = 0.5 * p
    chan_map = channel_of_matrix(params.cfa, h_in, w_in)

    jh = np.arange(out_w, dtype=np.float64)
    lo_x = (jh - 0.5) / s - float(dx)
    hi_x = (jh + 0.5) / s - float(dx)
    ix0 = np.ceil(lo_x - half).astype(np.int64)
    ix1 = np.floor(hi_x + half).astype(np.int64)
    # span per output pixel (uniform for a translation), NOT the global
    # index range: the latter made the loop O(W) per pixel and the stage
    # quadratic in frame size.
    kk_x = int((ix1 - ix0).max()) + 1 if out_w else 0

    iv = np.arange(out_h, dtype=np.float64) + out_y0
    lo_y = (iv - 0.5) / s - float(dy)
    hi_y = (iv + 0.5) / s - float(dy)
    iy0 = np.ceil(lo_y - half).astype(np.int64)
    iy1 = np.floor(hi_y + half).astype(np.int64)
    kk_y = int((iy1 - iy0).max()) + 1 if out_h else 0

    hit = 0
    miss = 0
    for ky in range(kk_y):
        iy = iy0 + ky
        ovy = np.maximum(np.minimum(hi_y, iy + half) - np.maximum(lo_y, iy - half), 0.0)
        ovy = np.where((iy <= iy1) & (iy >= 0) & (iy < h_in), ovy, 0.0)
        if not ovy.any():
            continue
        ry = np.clip(iy, 0, h_in - 1)
        for kx in range(kk_x):
            ix = ix0 + kx
            ovx = np.maximum(np.minimum(hi_x, ix + half) - np.maximum(lo_x, ix - half), 0.0)
            ovx = np.where((ix <= ix1) & (ix >= 0) & (ix < w_in), ovx, 0.0)
            area = ovy[:, None] * ovx[None, :]
            take = area > 0.0
            if not take.any():
                continue
            rx = np.clip(ix, 0, w_in - 1)
            vals = a[np.ix_(ry, rx)]
            wts = wm[np.ix_(ry, rx)]
            good = take & np.isfinite(vals) & np.isfinite(wts) & (wts > 0.0)
            miss += int(np.count_nonzero(take & ~good))
            if not good.any():
                continue
            aw = np.where(good, area * wts, 0.0)
            hit += int(np.count_nonzero(good))
            if chan_map is None:
                img[0] += np.where(good, vals, 0.0) * aw
                wht[0] += aw
                ncont += good.astype(np.int32)
            else:
                # parity is read at the *input* indices of this sub-window, so
                # sliding the window cannot rotate the Bayer pattern
                sub = chan_map[np.ix_(ry, rx)]
                for c in range(channels):
                    sel = good & (sub == c)
                    if not sel.any():
                        continue
                    # BOTH the numerator and the weight are channel-masked:
                    # adding every site's area into one channel's weight while
                    # only summing that channel's values divided the R flux by
                    # 4 and the G flux by 2 (a CFA master 4x too dark, caught by
                    # tests/test_zephyr_drizzle.py::test_cfa_drizzle_routes...)
                    img[c] += np.where(sel, vals, 0.0) * aw
                    wht[c] += np.where(sel, aw, 0.0)
                ncont += good.astype(np.int32)
    return {"nhit": hit, "nmiss": miss}


def drizzle_finalize(img: np.ndarray, wht: np.ndarray, params: ZephyrConfig
                     ) -> tuple[np.ndarray, np.ndarray]:
    """``(image, weight)``; pixels with no contribution stay NaN, never filled."""
    out = np.full(img.shape, np.nan, dtype=np.float64)
    ok = wht > 0.0
    out[ok] = img[ok] / wht[ok]
    if params.units == "counts":
        out[ok] = out[ok] / (params.scale ** 2)
    return out, np.where(ok, wht, 0.0)


def _coverage_blend(image, weight, wht_sharp, img_safe, wht_safe,
                    params: ZephyrConfig, expected: np.ndarray,
                    floor: float = _W_COVERAGE):
    r"""Two-radius coverage guarantee (card 04 §2.2.3).

    Pixels whose weight is below ``floor`` × the *analytic expected* weight are
    the ones a sharp drop leaves noisy or empty; they are blended toward the
    same accumulation taken with the safe drop (``p = p_max``) by

        alpha = clip((w_floor - w) / w_floor, 0, 1)

    so ``alpha = 0`` wherever coverage is healthy: well-covered pixels stay
    bit-for-bit the plain drizzle answer and only thin pixels are touched.

    ``expected[c] = N_frames * fill_c * p_c^2``: the exact mean weight of an
    output pixel under random-phase dither — each frame contributes ``p^2`` of
    area and the input-pixel density per output pixel cancels the ``S^2`` of the
    drop area, so the expectation is scale-independent.  The threshold is
    ANALYTIC, not a band-local median: the median version changed the master
    when the band size changed (audit M4: 8 pixels, max 43.5 ADU — S27 broken on
    the DEFAULT path, because the tile test disabled ``steering_infill``).  A
    threshold computed from whichever data the band happens to hold can never
    be tile-invariant.
    """
    safe, safe_w = drizzle_finalize(img_safe, wht_safe, params)
    out = image.copy()
    wout = weight.copy()
    for c in range(image.shape[0]):
        thr = floor * float(expected[c])
        if not np.isfinite(thr) or thr <= 0.0:
            continue
        thin = (weight[c] > 0.0) & (weight[c] < thr) & np.isfinite(safe[c])
        if not thin.any():
            continue
        alpha = np.clip((thr - weight[c]) / thr, 0.0, 1.0)
        out[c] = np.where(thin, (1.0 - alpha) * image[c] + alpha * safe[c], image[c])
        wout[c] = np.where(thin, np.maximum(weight[c], alpha * safe_w[c]), weight[c])
    return out, wout


def _expected_weight(n_frames: int, pixfracs, params: ZephyrConfig) -> np.ndarray:
    """Mean accumulated weight per output pixel per channel (analytic)."""
    fills = CFA_FILL if params.cfa else (1.0,) * len(pixfracs)
    return np.array(
        [n_frames * fills[c] * float(pixfracs[c]) ** 2 for c in range(len(pixfracs))]
    )


def _accumulate_frame(acc, accw, nc, frame, wmap, params, dx, dy, pixfracs,
                      out_y0=0):
    """One frame with per-channel drop sizes (audit M1).

    CFA channels are quarter/half-sampled, so their coverage-optimal drops
    differ (``res.pixfrac``); applying ``max(pixfracs)`` everywhere made the
    reported per-channel ``pixfrac``/``noise_correlation_r``/``ZPIXFRA``
    describe a run that did not happen (and understated R by 9.3 % — council
    R4).  Each channel accumulates with its own drop through its own weight
    mask; the shared ``nc`` counts every sample exactly once because a sample
    belongs to exactly one channel.
    """
    if len(pixfracs) == 1 or len(set(float(p) for p in pixfracs)) == 1:
        rep = drizzle_accumulate(acc, accw, nc, frame, wmap, params, dx, dy,
                                 pixfrac=float(pixfracs[0]), out_y0=out_y0)
        return int(rep["nmiss"])
    chan = channel_of_matrix(params.cfa, *np.asarray(frame).shape)
    n_miss = 0
    for c, p_c in enumerate(pixfracs):
        w_c = np.where(chan == c, wmap, 0.0)
        rep = drizzle_accumulate(acc, accw, nc, frame, w_c, params, dx, dy,
                                 pixfrac=float(p_c), out_y0=out_y0)
        n_miss += int(rep["nmiss"])
    return n_miss


def _chroma_balance(image: np.ndarray, weight: np.ndarray) -> np.ndarray:
    r"""Luminance-guided chroma conditioning (card 04 §2.2.4).

    R and B carry half the samples of G, so their per-pixel noise is larger,
    and ``delta_e_sky`` measures exactly that colour noise.  Only the
    **difference** ``R - G`` / ``B - G`` is smoothed, with a kernel steered by
    the dense green plane: filaments keep their edges in every channel, flat sky
    loses its colour grain, and nothing is invented.  Uncovered pixels stay NaN.
    """
    if image.shape[0] != 3:
        return image
    cfg = SteeringConfig(window_radius=2, h=1.0, order=2)
    g = image[1]
    okg = np.isfinite(g)
    if not okg.any():
        return image
    g_med = float(np.median(g[okg]))
    sigma_g = max(robust_sky_stats(g).sigma, 1e-9)
    base = kr_grid(np.where(okg, g, g_med), cfg, sigma=sigma_g, mask=okg)
    c = steer_matrix(base, cfg)
    out = np.array(image, dtype=np.float64, copy=True)
    for ch in (0, 2):
        diff = image[ch] - g
        ok = np.isfinite(diff) & np.isfinite(weight[ch]) & np.isfinite(weight[1])
        if not ok.any():
            continue
        med = float(np.median(diff[ok]))
        sig = max(float(robust_sky_stats(diff[ok]).sigma), 1e-9)
        filled = kr_grid(np.where(ok, diff, med), cfg, sigma=sig, mask=ok, c=c)["value"]
        out[ch] = np.where(np.isfinite(image[ch]), g + filled, np.nan)
    return out


def _blot_one(frame, pilot, dx, dy, params: ZephyrConfig, sky_sigma, cfg_warp):
    """Blot the pilot into this frame's grid and gate the residual.

    Mono: one plane.  CFA: every channel is compared against **its own**
    channel plane (a red star judged against a green reference would be flagged
    as a cosmic ray on every bright star); samples of other channels are passed
    as NaN, which :func:`zephyr.blot.blot_gate` already weights to zero.
    """
    ascale = float(params.scale)
    if params.cfa is None:
        blot = blot_reference(pilot[0], dx, dy, cfg_warp, scale=ascale,
                              target_shape=frame.shape, units=params.units)
        return blot_gate(frame, blot, params, sky_sigma=sky_sigma)
    chan = channel_of_matrix(params.cfa, *frame.shape)
    values = np.array(frame, dtype=np.float64)
    weights = np.ones(frame.shape, dtype=np.float64)
    tallies = []
    for c in range(3):
        sel = chan == c
        if not sel.any():
            continue
        blot = blot_reference(pilot[c], dx, dy, cfg_warp, scale=ascale,
                              target_shape=frame.shape, units=params.units)
        val, wgt, tally = blot_gate(np.where(sel, frame, np.nan), blot, params,
                                    sky_sigma=sky_sigma)
        values = np.where(sel, val, values)
        weights = np.where(sel, wgt, weights)
        tallies.append(tally)
    merged = {
        "n_clamped": sum(t["n_clamped"] for t in tallies),
        "n_rejected": sum(t["n_rejected"] for t in tallies),
        "n_nan": sum(t["n_nan"] for t in tallies),
        "tol_median": float(np.mean([t["tol_median"] for t in tallies])) if tallies else 0.0,
        "tol_max": max((t["tol_max"] for t in tallies), default=0.0),
        "sky_sigma": float(sky_sigma),
    }
    return values, weights, merged


def _prep(frames, shifts, weights, sky_sigmas):
    fr = [np.asarray(f, dtype=np.float64) for f in frames]
    if not fr:
        raise ZephyrError("zephyr_stack needs at least one frame")
    sh = [(float(a), float(b)) for a, b in
          np.asarray(shifts, dtype=np.float64).reshape(-1, 2)]
    if len(fr) != len(sh):
        raise ZephyrError(f"frames/shifts mismatch: {len(fr)} vs {len(sh)}")
    if not all(np.isfinite(a) and np.isfinite(b) for a, b in sh):
        raise ZephyrError(
            "shifts must be finite: a NaN shift used to reach the index math as "
            "int64 min and raise a bare IndexError (audit N3)"
        )
    wt = ([np.asarray(w, dtype=np.float64) for w in weights] if weights is not None
          else [np.ones(f.shape, dtype=np.float64) for f in fr])
    sg = ([float(x) for x in sky_sigmas] if sky_sigmas is not None
          else [robust_sky_stats(f).sigma for f in fr])
    if len(wt) != len(fr) or len(sg) != len(fr):
        raise ZephyrError("weights/sky_sigmas need exactly one entry per frame")
    return fr, sh, wt, sg


def _shapes(fr, params: ZephyrConfig, out_shape):
    h_in, w_in = fr[0].shape
    for i, f in enumerate(fr):
        if f.ndim != 2:
            raise ZephyrError(f"frame {i} is {f.ndim}-D; pass one plane at a time")
        if f.shape != (h_in, w_in):
            raise ZephyrError(
                f"frame {i} shape {f.shape} != frame 0 shape {(h_in, w_in)}; "
                "ZEPHYR does not pad variable-size sequences"
            )
    if params.cfa and (h_in % 2 or w_in % 2):
        raise ZephyrError(f"CFA drizzle needs even dimensions, got {(h_in, w_in)}")
    s = float(params.scale)
    channels = 3 if params.cfa else 1
    out_h, out_w = out_shape or (int(round(h_in * s)), int(round(w_in * s)))
    if out_h < 1 or out_w < 1:
        raise ZephyrError(f"bad output shape {(out_h, out_w)}")
    return out_h, out_w, channels


def _accumulate_all(fr, sh, wt, params, out_h, out_w, channels, pixfracs,
                    tile_rows=None):
    """Whole-frame or banded accumulation; returns ``(img, wht, ncont, n_miss)``.

    ``pixfracs`` is one drop size per channel (mono: one entry) — the CFA
    default sizes R/B smaller than G, and applying one global ``max`` would
    make the provenance describe a run that did not happen (audit M1).
    """
    band_h = out_h if tile_rows is None else int(tile_rows)
    img = np.zeros((channels, out_h, out_w))
    wht = np.zeros((channels, out_h, out_w))
    ncont = np.zeros((out_h, out_w), dtype=np.int32)
    n_miss = 0
    for y0 in range(0, out_h, band_h):
        band = min(band_h, out_h - y0)
        acc = np.zeros((channels, band, out_w))
        accw = np.zeros((channels, band, out_w))
        nc = np.zeros((band, out_w), dtype=np.int32)
        for frame, (dx, dy), w in zip(fr, sh, wt):
            n_miss += _accumulate_frame(acc, accw, nc, frame, w, params, dx, dy,
                                        pixfracs, out_y0=y0)
        img[:, y0:y0 + band] = acc
        wht[:, y0:y0 + band] = accw
        ncont[y0:y0 + band] = nc
    return img, wht, ncont, n_miss


def _deliver(gated, sh, gw, params, out_h, out_w, channels, pixfracs, tile_rows):
    r"""Final accumulation + finalize, band by band, shared by both drivers.

    Because this is *the same* code path the un-banded driver runs, a band
    cannot change a value by accident — and ``tests/test_zephyr_drizzle.py``
    asserts ``max |Δ| == 0`` across band sizes **with the default config
    (steering_infill ON)**, because S27 taught that a band offset *can* change
    a value when any threshold is band-local (audit M4).
    """
    band_h = out_h if tile_rows is None else int(tile_rows)
    image = np.full((channels, out_h, out_w), np.nan)
    weight = np.zeros((channels, out_h, out_w))
    ncont = np.zeros((out_h, out_w), dtype=np.int32)
    expected = _expected_weight(len(gated), pixfracs, params)
    safe_pix = tuple(float(params.p_max) for _ in pixfracs)
    n_miss = 0
    for y0 in range(0, out_h, band_h):
        band = min(band_h, out_h - y0)
        acc = np.zeros((channels, band, out_w))
        accw = np.zeros((channels, band, out_w))
        nc = np.zeros((band, out_w), dtype=np.int32)
        accs = np.zeros_like(acc) if params.steering_infill else None
        accws = np.zeros_like(accw) if params.steering_infill else None
        nc_skip = np.zeros((band, out_w), dtype=np.int32)
        for frame, (dx, dy), w in zip(gated, sh, gw):
            n_miss += _accumulate_frame(acc, accw, nc, frame, w, params, dx, dy,
                                        pixfracs, out_y0=y0)
            if params.steering_infill:
                _accumulate_frame(accs, accws, nc_skip, frame, w, params, dx, dy,
                                  safe_pix, out_y0=y0)
        img_b, w_b = drizzle_finalize(acc, accw, params)
        if params.steering_infill:
            img_b, w_b = _coverage_blend(img_b, w_b, accw, accs, accws, params,
                                         expected)
        image[:, y0:y0 + band] = img_b
        weight[:, y0:y0 + band] = w_b
        ncont[y0:y0 + band] = nc
    return image, weight, ncont, n_miss


def _gate_loop(fr, sh, wt, sg, params, out_h, out_w, channels, cfg_warp, tile_rows):
    """Iterated pilot + Blot gate; returns the gated frames and the tally.

    Each pass: accumulate the current samples with ``pixfrac = 1`` (F&H 2002 §6
    step 1 — the reference must be the smoothest legal estimate, not the
    sharpest), blot it back into every frame, gate.  ``pilot_iters`` passes cost
    ``pilot_iters + 1`` accumulations in total, because the delivered master is
    accumulated once more from the final gated samples; that is the honest price
    of converging without a median buffer, and measured (card 04 §5 evidence)
    it is what takes CR residue from ``1086 ADU`` (no gate) to ``10 ADU``.
    """
    gated = list(fr)
    gw = list(wt)
    tally = {"n_clamped": 0, "n_rejected": 0}
    for _step in range(int(params.pilot_iters)):
        img_p, wht_p, _nc, _miss = _accumulate_all(
            gated, sh, gw, params, out_h, out_w, channels,
            (1.0,) * channels, tile_rows)
        pilot, _pw = drizzle_finalize(img_p, wht_p, params)
        new_g, new_w, nc, nr = [], [], 0, 0
        for frame, (dx, dy), w, sigma in zip(fr, sh, wt, sg):
            val, gweight, t = _blot_one(frame, pilot, dx, dy, params, sigma, cfg_warp)
            new_g.append(val)
            new_w.append(w * gweight)
            nc += t["n_clamped"]
            nr += t["n_rejected"]
        gated, gw = new_g, new_w
        tally = {"n_clamped": nc, "n_rejected": nr}
        del new_g, new_w, img_p, wht_p
    return gated, gw, tally, pilot


def frame_normalize(frames, mode: str):
    """Per-frame normalization before stacking (Siril's ``-norm=addscale`` class).

    Measured reason (2026-11-17, Helix LP 20 frames): per-frame sky drifts
    +-20 ADU on real LP data, and comparing against a stacker that normalizes
    per frame while this engine did not is a normalization-class gap, not an
    engine gap.  With ``sky_i`` the robust median of frame ``i`` and
    ``proxy_i = p99.5(frame_i) - sky_i`` the robust scene level:

    ``f'_i = (f_i - sky_i) * k_i + sky_0`` with ``k_i = proxy_0 / proxy_i``

    so frame 0 (the reference-frame invariant) fixes both the sky level and
    the transparency unit of the master.

    ``mode="addscale"`` (default) removes the per-frame sky **field**, not
    just its level: adaptive-drizzle coverage is heterogeneous (measured Helix
    LP: channel weights 0.02..9.6), so a drifting sky imprints into the master
    — 2.3x the raw gradient before this term, and after the first (planar)
    version still a low-frequency correlation of r = -0.30 between master
    residuals and the weight map.  The field is a smooth 2-D model built from
    tile medians (source-robust) and applied as ``f - field_i + field_0``:
    the celestial structure is registered and identical across frames, so it
    cancels in the field DIFFERENCE and only the drifting sky leaves.  This is
    the flat-free "self-flat" trick — Siril's own ``addscale`` (its
    ``normalization.c``) is scalar offset + noise-scale and gets by only
    because it never routes CFA and thus has homogeneous coverage.
    ``"offset"`` is the scalar term only; ``"none"`` returns the frames
    untouched.  Flat scenes (``proxy <= 0``) skip the scale with ``k_i = 1``.
    """
    if mode not in {"addscale", "offset", "none"}:
        raise ZephyrError(f"unknown frame_norm mode {mode!r}")
    fr = [np.asarray(f, dtype=np.float64) for f in frames]
    if mode == "none" or len(fr) == 0:
        return list(fr), [0.0] * len(fr), [1.0] * len(fr), None
    skies = [float(np.median(f)) for f in fr]
    offsets = [skies[0] - sk for sk in skies]
    scales = [1.0] * len(fr)
    if mode == "addscale":
        proxies = [float(np.percentile(f, 99.5)) - sk for f, sk in zip(fr, skies)]
        if proxies[0] > 0.0 and all(pv > 0.0 for pv in proxies):
            scales = [proxies[0] / pv for pv in proxies]
    ref_sky = skies[0]
    planes = None
    ref_plane = None
    if mode == "addscale":
        planes = [_sky_field(f) for f in fr]
        ref_plane = planes[0]
    out = []
    for i, (f, sk, k, off) in enumerate(zip(fr, skies, scales, offsets)):
        if mode == "addscale":
            # SUBTRACT ONLY here.  The reference field is added back in MASTER
            # space by the drivers: adding it pre-warp feeds each frame's own
            # dither to F_0, smearing the reference field across the master.
            out.append((f - planes[i]) * k if i or planes[i].any() else f)
        elif i == 0 and off == 0.0 and k == 1.0:
            out.append(f)     # trivial: (f - sky) + sky is not f bitwise
        else:
            out.append((f - sk) * k + ref_sky)
    return out, offsets, scales, ref_plane


def _smooth_grid(g: np.ndarray) -> np.ndarray:
    """[1,2,1]/4 separable smoothing with EDGE padding.

    Zero padding contaminates a small grid from its border inward (measured:
    median level fell 95 ADU on an 8x8 grid before this was caught).
    """
    out = g
    for axis in (0, 1):
        pad = [(1, 1) if ax == axis else (0, 0) for ax in range(2)]
        gp = np.pad(out, pad, mode="edge")
        idx = [slice(1, -1) if ax == axis else slice(None) for ax in range(2)]
        lo = [slice(0, -2) if ax == axis else slice(None) for ax in range(2)]
        hi = [slice(2, None) if ax == axis else slice(None) for ax in range(2)]
        out = 0.25 * (gp[tuple(lo)] + 2.0 * gp[tuple(idx)] + gp[tuple(hi)])
    return out


def self_flat_frames(frames, cfa: str | None):
    """Flat-from-lights: the multiplicative detector field, from the data.

    Model: ``f_i = a_i * S(W_i x) * I(x) + b_i``.  The illumination ``I`` is
    fixed to the DETECTOR while the scene drifts across it with the dither, so
    a robust per-pixel median of level-normalized frames (in detector coords!)
    keeps ``I`` and averages the scene away.  Each photosite class gets its own
    smooth model on its own lattice (a CFA mosaic's classes are different
    filters), normalized to mean 1 per class so channel ratios survive exactly.

    The median runs BLOCKED over rows: a full float64 stack of 20 4K frames is
    1.3 GB and exhausted the machine mid-warp (measured ``_ArrayMemoryError``);
    median is per-pixel independent, so blocking changes nothing but the peak.

    Requires >= 3 frames (with one frame the "flat" IS the scene).  Returns
    ``(divided_frames, flat_map, amplitude_pp)``.
    """
    fr = [np.asarray(f, dtype=np.float64) for f in frames]
    if len(fr) < 3:
        return list(fr), np.ones(fr[0].shape), 0.0
    levels = [max(float(np.median(f)), 1e-30) for f in fr]
    H, W = fr[0].shape
    stack = np.empty((H, W), dtype=np.float64)
    for y0 in range(0, H, 256):
        y1 = min(y0 + 256, H)
        blk = np.stack([f[y0:y1] / lv for f, lv in zip(fr, levels)], axis=0)
        stack[y0:y1] = np.median(blk, axis=0)
        del blk
    flat = np.ones((H, W))
    if not cfa:
        model = _sky_field(stack, reject_structure=False)
        mean = float(np.mean(model))
        flat = model / mean if mean > 0 else np.ones_like(model)
    else:
        chan = channel_of_matrix(cfa, H, W)
        for c in np.unique(chan):
            ys, xs = np.nonzero(chan == c)
            if not ys.size:
                continue
            r0, c0 = int(ys[0] % 2), int(xs[0] % 2)     # Bayer parity lattice
            sub = stack[r0::2, c0::2]
            model = _sky_field(sub, reject_structure=False)
            mean = float(np.mean(model))
            flat[r0::2, c0::2] = model / mean if mean > 0 else 1.0
    amp = float(np.max(flat) - np.min(flat))
    out = [f / flat for f in fr]
    return out, flat, amp


def _resample_field(field: np.ndarray, out_h: int, out_w: int, s: float) -> np.ndarray:
    """Bilinear sampling of an input-grid field onto the output grid."""
    H, W = field.shape
    gy = (np.arange(out_h, dtype=np.float64) + 0.5) / s - 0.5
    gx = (np.arange(out_w, dtype=np.float64) + 0.5) / s - 0.5
    gy = np.clip(gy, 0.0, H - 1.0000001)
    gx = np.clip(gx, 0.0, W - 1.0000001)
    y0 = np.floor(gy).astype(int); x0 = np.floor(gx).astype(int)
    y1 = np.minimum(y0 + 1, H - 1); x1 = np.minimum(x0 + 1, W - 1)
    wy = gy - y0; wx = gx - x0
    top = field[y0][:, x0] * (1 - wx) + field[y0][:, x1] * wx
    bot = field[y1][:, x0] * (1 - wx) + field[y1][:, x1] * wx
    return top * (1 - wy)[:, None] + bot * wy[:, None]


def _sky_field(frame: np.ndarray, reject_structure: bool = True) -> np.ndarray:
    """Smooth 2-D sky model of ``frame`` from tile medians (source-robust).

    A 16x16 grid of tile medians (medians shrug off stars and cosmic rays),
    Gaussian-smoothed in grid space and bilinearly expanded to the frame.
    The model captures drifting sky structure, not sources; it exists to be
    DIFFERENCED between frames (:func:`frame_normalize`), where registered
    celestial structure cancels and only the drift leaves.
    """
    H, W = frame.shape
    tiles = int(min(16, max(4, H // 8, W // 8)))
    ys = np.linspace(0, H, tiles + 1).astype(int)
    xs = np.linspace(0, W, tiles + 1).astype(int)
    grid = np.full((tiles, tiles), np.nan)
    for i in range(tiles):
        for j in range(tiles):
            blk = frame[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if blk.size:
                v = float(np.nanmedian(blk))
                grid[i, j] = v
    finite = np.isfinite(grid)
    if finite.sum() < 4:
        return np.zeros(frame.shape)
    if not finite.all():
        grid = np.where(finite, grid, np.nanmedian(grid[finite]))
    # SKY tiles only (the darkest half — the same rule delta_e_sky uses):
    # a sky model must model the sky.  Fitting the nebula too made the
    # f - field_i + field_0 difference ghost the (warp-displaced) nebula
    # structure back into the master — measured as the G channel REGRESSING
    # 0.055 -> 0.081 while R/B improved.  Bright tiles are inpainted from the
    # sky tiles by hold-and-smooth.
    # Robust detrend-then-cut: fit a plane to the tile grid FIRST (a sky
    # gradient must survive — a value-based cut removes the bright half of the
    # ramp itself and the model then captures only ~half the slope, measured),
    # then reject STRUCTURE outliers on the plane-removed residual (the
    # nebula tiles), then model = plane + smoothed residual of the kept tiles.
    Hm, Wm = grid.shape
    ii, jj = np.mgrid[0:Hm, 0:Wm]
    A = np.stack([np.ones(Hm * Wm), ii.ravel() / Hm, jj.ravel() / Wm], axis=1)
    for _ in range(2):                      # IRLS-ish: refit on kept tiles
        coef, *_ = np.linalg.lstsq(A, grid.ravel(), rcond=None)
        resid = grid - (coef[0] + coef[1] * ii / Hm + coef[2] * jj / Wm)
        med_r = float(np.median(resid))
        mad_r = float(np.median(np.abs(resid - med_r))) + 1e-30
        if reject_structure:
            keep = np.abs(resid - med_r) <= 2.5 * mad_r
            if int(keep.sum()) < 6:
                keep = np.ones_like(grid, dtype=bool)
        else:
            # self-flat's median stack has already averaged the scene away:
            # here the extreme residuals are the VIGNETTING ITSELF (radial
            # corners after a linear detrend) and cutting them halved the
            # captured falloff (measured: model 0.967 vs true 0.943).
            keep = np.ones_like(grid, dtype=bool)
    base = float(np.median(resid[keep]))
    g = np.where(keep, resid, base)
    for _ in range(3):
        g = _smooth_grid(g)
        g = np.where(keep, resid, g)
    g = g + (coef[0] + coef[1] * ii / Hm + coef[2] * jj / Wm)
    # smooth in grid space: the model is drift-scale, not source-scale.
    g = _smooth_grid(g)
    g = _smooth_grid(g)
    # bilinear expansion to the frame (numpy only, deterministic)
    gy = (np.arange(H) + 0.5) * tiles / H - 0.5
    gx = (np.arange(W) + 0.5) * tiles / W - 0.5
    gy = np.clip(gy, 0.0, tiles - 1.0000001)
    gx = np.clip(gx, 0.0, tiles - 1.0000001)
    y0 = np.floor(gy).astype(int); x0 = np.floor(gx).astype(int)
    y1 = np.minimum(y0 + 1, tiles - 1); x1 = np.minimum(x0 + 1, tiles - 1)
    wy = gy - y0; wx = gx - x0
    top = g[y0][:, x0] * (1 - wx) + g[y0][:, x1] * wx
    bot = g[y1][:, x0] * (1 - wx) + g[y1][:, x1] * wx
    return top * (1 - wy)[:, None] + bot * wy[:, None]


def grey_field_equalize(image: np.ndarray):
    """Master-level grey-field channel equalization (card 54 class).

    The raw Seestar sky is 2.1 % short in red before any processing, and a
    stacked CFA master carries that cast straight into ``delta_e_sky``
    (measured 1.296 vs Siril's 0.083 on Helix LP).  Per-channel skies are
    measured on the darkest-half tiles of the luminance (the sky, not the
    target, defines neutral — the same rule ``delta_e_sky`` itself uses), and

    ``g_c = mean(sky) / sky_c``

    equalizes them while keeping the mean sky level.  Mono masters pass
    through untouched.  A genuinely chromatic sky biases the gains — that is
    the documented, measurement-matched assumption, not an oversight.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3:
        raise ZephyrError(f"grey_field_equalize needs (C, H, W), got {arr.shape}")
    if arr.shape[0] == 1:
        return arr, (1.0,)
    if arr.shape[0] != 3:
        raise ZephyrError(
            f"grey_field_equalize handles mono or 3 channels, got {arr.shape[0]}")
    lum = 0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2]
    tiles = 16
    H, W = lum.shape
    ys = np.linspace(0, H, tiles + 1).astype(int)
    xs = np.linspace(0, W, tiles + 1).astype(int)
    grid = np.full((tiles, tiles), np.nan)
    for i in range(tiles):
        for j in range(tiles):
            blk = lum[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if blk.size:
                grid[i, j] = np.nanmedian(blk)
    finite = np.isfinite(grid)
    if finite.sum() < 4:
        raise ZephyrError("grey_field_equalize: fewer than 4 finite sky tiles")
    keep = finite & (grid <= np.nanmedian(grid[finite]))
    skies = []
    for c in range(3):
        vals = []
        for i in range(tiles):
            for j in range(tiles):
                if keep[i, j]:
                    v = np.nanmedian(arr[c, ys[i]:ys[i + 1], xs[j]:xs[j + 1]])
                    if np.isfinite(v):
                        vals.append(float(v))
        skies.append(float(np.median(vals)) if vals else float("nan"))
    if not all(np.isfinite(sk) and sk > 0.0 for sk in skies):
        raise ZephyrError(f"grey_field_equalize: non-positive channel skies {skies}")
    target = sum(skies) / 3.0
    gains = tuple(target / sk for sk in skies)
    return arr * np.asarray(gains)[:, None, None], gains


def _finalize_master(image: np.ndarray, params: ZephyrConfig):
    """Post-accumulation transforms shared by both drivers (equalize step)."""
    if params.equalize_cfa and params.cfa and image.shape[0] == 3:
        return grey_field_equalize(image)
    return image, (1.0,) * image.shape[0]


def zephyr_stack(
    frames, shifts, params: ZephyrConfig | None = None, *, out_shape=None,
    weights=None, sky_sigmas=None, cfg_warp: WarpConfig | None = None,
) -> ZephyrResult:
    r"""ZEPHYR's multi-frame co-add: adaptive drizzle + iterated Blot gate.

    ``frames[i]`` is a 2-D plane (mono, or a Bayer mosaic when ``params.cfa``
    is set); ``shifts[i] = (dx, dy)`` is that frame's content displacement into
    the output grid, in **input** pixel units.  Below three frames the gate
    switches itself off — with two, the pilot *is* one of the outliers — and
    ``stats["blot_gate"]`` records that it did.
    """
    params = params or ZephyrConfig()
    fr, sh, wt, sg = _prep(frames, shifts, weights, sky_sigmas)
    flat_amp = 0.0
    if params.self_flat and len(fr) >= 3:
        fr, _flat, flat_amp = self_flat_frames(fr, params.cfa)
    fr, fn_off, fn_scale, ref_field = frame_normalize(fr, params.frame_norm)
    out_h, out_w, channels = _shapes(fr, params, out_shape)
    s = float(params.scale)
    ent = phase_entropy(sh)
    fills = CFA_FILL if params.cfa else (1.0,) * channels
    pixfracs = [adaptive_pixfrac(len(fr), fills[c], ent, s, params) for c in range(channels)]

    use_gate = bool(params.blot_gate) and len(fr) > 2
    if use_gate:
        gated, gw, tally, _pilot = _gate_loop(fr, sh, wt, sg, params, out_h, out_w,
                                              channels, cfg_warp, None)
    else:
        gated, gw, tally = list(fr), list(wt), {"n_clamped": 0, "n_rejected": 0}

    image, weight, ncont, n_miss = _deliver(
        gated, sh, gw, params, out_h, out_w, channels, pixfracs, None)
    if ref_field is not None:
        image = image + _resample_field(ref_field, out_h, out_w, s) * \
            (1.0 / (s * s) if params.units == "counts" else 1.0)
    if params.cfa_luminance_guide and channels == 3:
        image = _chroma_balance(image, weight)
    image, eq_gains = _finalize_master(image, params)

    stats = {
        "n_frames": len(fr), "output_shape": (out_h, out_w), "channels": channels,
        "scale": s, "units": params.units, "cfa": params.cfa,
        "pixfrac_used": tuple(float(p) for p in pixfracs),
        "dither_entropy": ent, "blot_gate": use_gate,
        "pilot_iters": int(params.pilot_iters) if use_gate else 0,
        "gamma_shot": float(params.gamma_shot),
        "frame_norm": params.frame_norm,
        "frame_norm_offsets": tuple(float(x) for x in fn_off),
        "frame_norm_scales": tuple(float(x) for x in fn_scale),
        "eq_gains": tuple(float(x) for x in eq_gains),
        "self_flat_amp": float(flat_amp),
        "coverage_floor": _W_COVERAGE,
        "n_miss": int(n_miss),
        "nan_fraction": float(np.mean(~np.isfinite(image))),
    }
    return ZephyrResult(
        image=image.astype(np.float32), weight=weight.astype(np.float32),
        ncont=ncont,
        pixfrac=tuple(float(p) for p in pixfracs),
        noise_correlation_r=tuple(noise_correlation_r(p, s) for p in pixfracs),
        dither_entropy=float(ent), n_clamped=int(tally["n_clamped"]),
        n_rejected=int(tally["n_rejected"]), stats=stats,
    )


def zephyr_stack_tiled(
    frames, shifts, params: ZephyrConfig | None = None, *, tile_rows: int = 16,
    out_shape=None, weights=None, sky_sigmas=None,
    cfg_warp: WarpConfig | None = None,
) -> ZephyrResult:
    """Banded driver — it exists to *prove* the S27 gate, not to be clever.

    Only the delivered master is written band by band (``_deliver``), so peak
    scratch memory is one band of float64 accumulators rather than a second
    full-size pair; the pilot still has to exist whole, because Blot reads it.
    Input frames are supplied in memory — file-level streaming belongs to the
    CLI reader, not to this kernel.
    """
    params = params or ZephyrConfig()
    if tile_rows < 1:
        raise ZephyrError(f"tile_rows must be >= 1, got {tile_rows!r}")
    fr, sh, wt, sg = _prep(frames, shifts, weights, sky_sigmas)
    flat_amp = 0.0
    if params.self_flat and len(fr) >= 3:
        fr, _flat, flat_amp = self_flat_frames(fr, params.cfa)
    fr, fn_off, fn_scale, ref_field = frame_normalize(fr, params.frame_norm)
    out_h, out_w, channels = _shapes(fr, params, out_shape)
    s = float(params.scale)
    ent = phase_entropy(sh)
    fills = CFA_FILL if params.cfa else (1.0,) * channels
    pixfracs = [adaptive_pixfrac(len(fr), fills[c], ent, s, params) for c in range(channels)]

    use_gate = bool(params.blot_gate) and len(fr) > 2
    if use_gate:
        gated, gw, tally, _pilot = _gate_loop(fr, sh, wt, sg, params, out_h, out_w,
                                              channels, cfg_warp, tile_rows)
    else:
        gated, gw, tally = list(fr), list(wt), {"n_clamped": 0, "n_rejected": 0}

    image, weight, ncont, n_miss = _deliver(
        gated, sh, gw, params, out_h, out_w, channels, pixfracs, tile_rows)
    if ref_field is not None:
        image = image + _resample_field(ref_field, out_h, out_w, s) * \
            (1.0 / (s * s) if params.units == "counts" else 1.0)
    if params.cfa_luminance_guide and channels == 3:
        image = _chroma_balance(image, weight)
    image, eq_gains = _finalize_master(image, params)
    return ZephyrResult(
        image=image.astype(np.float32), weight=weight.astype(np.float32),
        ncont=ncont,
        pixfrac=tuple(float(p) for p in pixfracs),
        noise_correlation_r=tuple(noise_correlation_r(p, s) for p in pixfracs),
        dither_entropy=float(ent), n_clamped=int(tally["n_clamped"]),
        n_rejected=int(tally["n_rejected"]),
        stats={"tiled": True, "tile_rows": tile_rows, "blot_gate": use_gate,
               "pilot_iters": int(params.pilot_iters) if use_gate else 0,
               "gamma_shot": float(params.gamma_shot),
               "frame_norm": params.frame_norm,
               "frame_norm_offsets": tuple(float(x) for x in fn_off),
               "frame_norm_scales": tuple(float(x) for x in fn_scale),
               "eq_gains": tuple(float(x) for x in eq_gains),
               "self_flat_amp": float(flat_amp),
               "scale": s, "units": params.units, "cfa": params.cfa,
               "pixfrac_used": tuple(float(p) for p in pixfracs),
               "n_miss": int(n_miss),
               "nan_fraction": float(np.mean(~np.isfinite(image)))},
    )


def drizzle_accumulate_polygon(img, wht, ncont, frame, weight_map, params, matrix,
                               *, model="affine", out_y0=0, out_x0=0):
    r"""General geometry (rotation / distortion): exact quad-to-pixel overlap.

    One Sutherland-Hodgman clip per (input pixel × output pixel) pair, so this
    is the slow reference; the separable kernel is the fast path, and this
    function is what the parity test measures against when the map is not a
    translation.  ``matrix`` maps **input pixel centres to output pixel
    centres** with ``scale`` already folded in (see
    :func:`zephyr.types.forward_matrix_from_source_map`).
    """
    a = np.asarray(frame, dtype=np.float64)
    wm = np.asarray(weight_map, dtype=np.float64)
    if a.ndim != 2 or wm.shape != a.shape:
        raise ZephyrError(f"frame/weight mismatch {a.shape} vs {wm.shape}")
    h_in, w_in = a.shape
    p = 1.0 if params.pixfrac is None else float(params.pixfrac)
    if not (0.0 < p <= 1.0):
        raise ZephyrError(f"pixfrac must be in (0, 1], got {p}")
    chan = channel_of_matrix(params.cfa, h_in, w_in)
    mat = np.asarray(matrix, dtype=np.float64)
    hit = 0
    for y in range(h_in):
        for x in range(w_in):
            val = a[y, x]
            w = wm[y, x]
            if not (np.isfinite(val) and np.isfinite(w)) or w <= 0.0:
                continue
            quad = map_corners(drop_quad(float(x), float(y), p), mat, model)
            ox0 = max(int(math.floor(quad[:, 0].min() - 0.5)) - out_x0, 0)
            ox1 = min(int(math.ceil(quad[:, 0].max() + 0.5)) - out_x0, img.shape[2])
            oy0 = max(int(math.floor(quad[:, 1].min() - 0.5)) - out_y0, 0)
            oy1 = min(int(math.ceil(quad[:, 1].max() + 0.5)) - out_y0, img.shape[1])
            c = 0 if chan is None else int(chan[y, x])
            for oy in range(oy0, oy1):
                gy = oy + out_y0
                for ox in range(ox0, ox1):
                    gx = ox + out_x0
                    area = clip_area(quad, gx - 0.5, gy - 0.5, gx + 0.5, gy + 0.5)
                    if area <= 0.0:
                        continue
                    img[c, oy, ox] += val * area * w
                    wht[c, oy, ox] += area * w
                    ncont[oy, ox] += 1
                    hit += 1
    return {"nhit": hit}
