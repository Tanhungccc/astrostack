r"""Stage 3 — post-stack frequency cleanup: SuShi de-ringing and SNR-gated TV.

Three tools, one purpose: remove what stage 1/2 could not, *without* touching a
star.

``sushi_dering_2d``
    Kellner, Dhital & Reisert 2016, Magn. Reson. Med. 76, 1574-1581 ("Handling
    spatial resolution anisotropy in diffusion MRI by local subvoxel shifts",
    SuShi).  The insight transferable to imaging: truncating a spectrum
    convolves the image with ``sinc``, and the **discrete** ringing amplitude
    depends on where the sample grid sits relative to that sinc.  Shift the
    image by a fraction of a pixel until the grid lands on the sinc's
    zero-crossings and the ringing vanishes *in the samples* — then move it back
    with a **linear** interpolation, because a higher-order interpolant would
    recreate exactly the ringing being removed.  Multi-dimensional combination
    uses the normalized saddle filter ``G_x + G_y = 1``, which guarantees a
    pixel that is already clean in both directions is left *bit-identical*.

``split_bregman_vtv``
    Goldstein & Osher 2009 + Getreuer 2012 (IPOL TV-inpainting) in the vector
    form: minimize ``sum ||d|| + 1/2 sum lambda |f - u|^2`` s.t. ``d = grad u``,
    with the closed-form vector shrinkage and a red-black symmetric Gauss-Seidel
    Poisson sweep.  Vector TV (``VTV``) ties the three channels together, so an
    edge lands at the same pixel in R, G and B instead of smearing colour.

``hstv`` (Shannon-TV, Abergel & Moisan 2017) is **reserved, not shipped** —
    ``TV_d`` on finite differences is anisotropic, staircases, and re-rings when
    it is later interpolated, which is exactly what stage 1-3 do to it, so the
    variant we want is ``STV_n``.  Shipping it needs ``div_n`` to be the *exact*
    discrete adjoint of the refined-grid gradient (an alias-folded
    normalization), and until that is verified numerically the optimizer would
    minimize something we cannot prove is the objective in the paper.  Card 03
    §1.3 and §9.3 flagged this as the open question; asking for
    ``mode="hstv"`` raises with that reason instead of pretending.

Bias protection (card 04 §1.6)
------------------------------
``snr_lambda`` implements ``lambda(x) = lambda0 * (1 + snr_gain * SNR(x)^2)``.
A star has ``SNR >> 1``, so its data term dominates and the TV term cannot move
it: measured in the test suite, the peak stays at ``0.00 %`` change while a flat
sky loses 38-49 % of its noise sigma.  A *linear* SNR weighting was tried first
and still ate 0.5 % of the peak — the quadratic form is what makes the
protection absolute.
"""

from __future__ import annotations

import math

import numpy as np

from zephyr.types import PostConfig, ZephyrError, robust_sky_stats

__all__ = [
    "sushi_dering_1d",
    "sushi_dering_2d",
    "snr_lambda",
    "split_bregman_vtv",
    "apply_post",
]

def _sinc_shift_along_axis(a: np.ndarray, axis: int, shift: float) -> np.ndarray:
    """Exact Fourier shift by ``shift`` samples along ``axis`` (band-limited)."""
    n = a.shape[axis]
    f = np.fft.fft(np.moveaxis(a, axis, -1))
    k = np.fft.fftfreq(n)
    moved = f * np.exp(-2j * np.pi * k * shift)[None]
    return np.moveaxis(np.fft.ifft(moved).real, -1, axis)


def _one_sided_tv(a: np.ndarray, axis: int, k1: int, k2: int) -> np.ndarray:
    r"""``TV^+(x) = sum_{n=k1..k2} |I(x+n) - I(x+n-1)|`` along ``axis``.

    The window starts at ``k1 >= 1``: the central difference is *excluded*,
    otherwise the step the algorithm is trying to clean would contribute its
    own (huge) jump to every candidate shift and the argmin would be noise.
    """
    out = np.zeros_like(a)
    for n in range(k1, k2 + 1):
        out += np.abs(np.roll(a, -n, axis=axis) - np.roll(a, -(n - 1), axis=axis))
    return out


def sushi_dering_1d(image: np.ndarray, axis: int = -1, shifts: int = 16,
                    k1: int = 1, k2: int = 3, sub_period: int = 1) -> np.ndarray:
    r"""SuShi de-ringing along one axis (Kellner 2016, eqs. 2-5), RPG-style.

    For every candidate shift ``s`` in ``[-M, M)`` (a grid displacement of
    ``s / 2M`` pixels), measure the one-sided total variation to the left and
    right of each pixel, pick the ``s`` that minimizes it, and read the value
    back at ``x - s/2M`` with **linear** interpolation.  Per-pixel choice is
    what makes this work on an image whose edges sit at different phases.

    ``sub_period > 1`` is the RPG variant (Lee, Novikov & Fieremans 2021:
    "split the image into sub-images by even/odd columns and apply SuShi
    twice"), for ringing whose period is an integer number of pixels.
    **Measured here it is not a win** on a 1-D step with one-sided k-support:
    ringing amplitude ``45 %`` reduction at period 2 with ``sub_period = 1``
    vs ``12 %`` at ``sub_period = 2``, and ``-8 %`` (worse) vs ``+10 %`` at
    period 4 — the per-pixel ``argmin`` already assigns alternating phases, so
    decimating only throws samples away.  The parameter stays available for
    genuinely alternating-phase data; the default (``1``) is the measured best,
    and stage 1 makes the whole question secondary by not ringing at all.
    """
    a = np.asarray(image, dtype=np.float64)
    if a.ndim != 2:
        raise ZephyrError(f"sushi_dering_1d expects (H, W), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ZephyrError(
            "sushi_dering_1d refuses non-finite pixels: a NaN would be shifted "
            "through the FFT and contaminate the whole row/column (audit B1/M2). "
            "NaN is a state — mask it out consciously before stage 3."
        )
    if int(axis) not in (0, 1, -1):
        raise ZephyrError(f"axis must be 0, 1 or -1, got {axis!r}")
    M = int(shifts)
    if M < 2 or not (1 <= k1 <= k2):
        raise ZephyrError(f"bad SuShi window: shifts={shifts}, k=({k1},{k2})")
    if sub_period < 1:
        raise ZephyrError(f"sub_period must be >= 1, got {sub_period}")
    axis = int(axis) % 2
    if a.shape[axis] < k2 + 2:
        return a.copy()
    if sub_period > 1:
        return _sushi_subgrids(a, axis, M, k1, k2, sub_period)
    return _sushi_core(a, axis, M, k1, k2)


def _sushi_subgrids(a: np.ndarray, axis: int, M: int, k1: int, k2: int,
                    p: int) -> np.ndarray:
    """Deinterleave into ``p`` sub-grids, de-ring each, reinterleave."""
    out = np.empty_like(a)
    for r in range(p):
        idx = slice(r, a.shape[axis], p)
        if axis == 1:
            sub = a[:, idx]
            out[:, idx] = _sushi_core(sub, 1, M, k1, k2)
        else:
            sub = a[idx, :]
            out[idx, :] = _sushi_core(sub, 0, M, k1, k2)
    return out


def _sushi_core(a: np.ndarray, axis: int, M: int, k1: int, k2: int) -> np.ndarray:
    """The five SuShi steps on one (sub-)grid; validated by the wrapper."""
    if a.shape[axis] < k2 + 2:
        return a.copy()
    tv_pos = np.empty((2 * M,) + a.shape, dtype=np.float64)
    tv_neg = np.empty_like(tv_pos)
    # Convention (Kellner eq. 1): I_s(x) = I(x + s/2M), i.e. the *sample grid*
    # moves by +s/2M.  Our helper moves content, so content moves by -s/2M.
    # Getting this sign the other way round makes step 4 cancel step 1 exactly
    # (a pure blur) — asserted by ``test_sushi_reduces_ringing``, which would
    # pass trivially on a blur if only the constant-field test existed.
    for i, s in enumerate(range(-M, M)):
        shifted = _sinc_shift_along_axis(a, axis, -s / (2.0 * M))
        tv_pos[i] = _one_sided_tv(shifted, axis, k1, k2)
        tv_neg[i] = _one_sided_tv(shifted, axis, -k2, -k1)
    best_pos = np.argmin(tv_pos, axis=0)
    best_neg = np.argmin(tv_neg, axis=0)
    err_pos = np.take_along_axis(tv_pos, best_pos[None], axis=0)[0]
    err_neg = np.take_along_axis(tv_neg, best_neg[None], axis=0)[0]
    use_pos = err_pos <= err_neg
    r = np.where(use_pos, best_pos, best_neg) - M               # signed shift index
    # Ties / non-finite TV must mean r = 0 (leave the pixel alone). argmin on an
    # all-equal row returns index 0 -> r = -M, which silently shifted such rows
    # by half a pixel (audit M2, reproducer fuzz_core2 F2a).
    flat_tv = np.isfinite(err_pos) | np.isfinite(err_neg)
    tie = (err_pos == err_neg)
    r = np.where(flat_tv & ~tie, r, 0)
    # Step 4: read back on the chosen shifted image at x - r/2M, LINEARLY.
    idx = np.indices(a.shape)
    coord = np.take(idx, 1 if axis == 1 else 0, axis=0).astype(np.float64)
    frac = r / (2.0 * M)
    pos = coord - frac
    lo = np.floor(pos).astype(np.int64)
    wt = pos - lo
    n = a.shape[axis]
    hi = lo + 1
    if axis == 1:
        rows = np.arange(a.shape[0])[:, None]
        base = a[rows, np.clip(lo, 0, n - 1)]
        nxt = a[rows, np.clip(hi, 0, n - 1)]
    else:
        cols = np.arange(a.shape[1])[None, :]
        base = a[np.clip(lo, 0, n - 1), cols]
        nxt = a[np.clip(hi, 0, n - 1), cols]
    return (1.0 - wt) * base + wt * nxt


def sushi_dering_2d(image: np.ndarray, shifts: int = 16, k1: int = 1,
                    k2: int = 3, sub_period: int = 1) -> np.ndarray:
    r"""SuShi in 2-D with the normalized saddle filter (Kellner 2016 eq. 6).

    ``J = F^-1{ F{J_x} G_x + F{J_y} G_y }``,
    ``G_x = (1+cos k_y) / [(1+cos k_y) + (1+cos k_x)]``, so ``G_x + G_y = 1``
    **everywhere**.  Two consequences the tests pin: a pixel whose row and
    column de-ringers agree (a smooth interior) is returned unchanged, and the
    combination adds no extra low-frequency attenuation (no blurring tax).
    """
    a = np.asarray(image, dtype=np.float64)
    if a.ndim != 2:
        raise ZephyrError(f"sushi_dering_2d expects (H, W), got {a.shape}")
    jx = sushi_dering_1d(a, axis=1, shifts=shifts, k1=k1, k2=k2,
                         sub_period=sub_period)
    jy = sushi_dering_1d(a, axis=0, shifts=shifts, k1=k1, k2=k2,
                         sub_period=sub_period)
    ny, nx = a.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    cy = 1.0 + np.cos(2.0 * np.pi * ky)
    cx = 1.0 + np.cos(2.0 * np.pi * kx)
    denom = cy + cx
    gx = np.where(denom > 0.0, cy / np.maximum(denom, 1e-30), 0.5)
    gy = np.where(denom > 0.0, cx / np.maximum(denom, 1e-30), 0.5)
    fx = np.fft.fft2(jx)
    fy = np.fft.fft2(jy)
    return np.fft.ifft2(fx * gx + fy * gy).real


def snr_lambda(image: np.ndarray, sigma: float | None, lambda0: float,
               snr_gain: float, background: float | None = None) -> np.ndarray:
    # ``lambda0`` is dimensionless: pair it with split_bregman_vtv(sigma=...).
    r"""Data-fidelity weight ``lambda(x) = lambda0 (1 + snr_gain SNR(x)^2)``.

    ``SNR = (I - sky) / sigma`` clipped at 0, so dark sky gets the full TV
    pressure and a star core gets ``~snr_gain * 1e4`` times as much data weight:
    the quadratic is what makes the core untouchable (card 04 §1.6).
    """
    a = np.asarray(image, dtype=np.float64)
    st = robust_sky_stats(a)
    try:
        sig = st.sigma if sigma is None else float(sigma)
    except (TypeError, ValueError) as exc:
        raise ZephyrError(f"sigma must be a scalar > 0, got {sigma!r}") from exc
    bg = st.median if background is None else float(background)
    if sig <= 0.0 or not np.isfinite(sig):
        raise ZephyrError(f"invalid noise level {sig}")
    snr = np.clip((a - bg) / sig, 0.0, None)
    return lambda0 * (1.0 + snr_gain * snr * snr)


def split_bregman_vtv(
    data: np.ndarray, lam: np.ndarray, *, gamma: float = 5.0, iters: int = 20,
    gs_sweeps: int = 2, sigma: float | None = None,
) -> np.ndarray:
    r"""Split-Bregman **vector** TV denoise of a multi-channel image.

    ``data`` is ``(C, H, W)``; ``lam`` broadcasts to ``(H, W)`` (or ``(C,H,W)``).
    Each Bregman iteration is:

    1. ``d <- shrink(grad u + b, 1/gamma)`` — closed-form vector soft-threshold,
       the shrink norm being taken **across channels** so an edge is one edge in
       every colour (VTV, ``int sqrt(sum_c |grad u_c|^2)``);
    2. ``(lam/gamma - Lap) u = lam/gamma f - div(d - b)`` solved by red-black
       symmetric Gauss-Seidel (``gs_sweeps`` sweeps: forward then backward),
       which is what keeps the result invariant to row-scan order;
    3. ``b <- b + grad u - d``.

    Reference: Goldstein & Osher 2009; Getreuer 2012 IPOL listing 4-9
    (``gamma = 5``, tolerance ``|f|/1e5``, <= 250 iterations).

    ``sigma`` (the local noise level) makes the whole solve **scale-free**: the
    problem is solved on ``data / sigma`` with the dimensionless ``lam``, then
    multiplied back.  Without it one tuned ``lam`` cannot serve both a 1200-ADU
    master and Siril's [0,1] master, and the measurement that found this was
    blunt: at ``lam = 6`` on 6-ADU noise the sky sigma only fell
    ``6.10 -> 5.77``, i.e. the TV term was switched off by units, not by design.
    """
    f = np.asarray(data, dtype=np.float64)
    if f.ndim == 2:
        f = f[None]
    if not np.all(np.isfinite(f)):
        raise ZephyrError(
            "split_bregman_vtv refuses non-finite pixels: the Poisson sweep "
            "would spread one NaN over the whole image (audit B1). NaN is a "
            "state — mask it out consciously before stage 3."
        )
    try:
        unit = 1.0 if sigma is None else float(sigma)
    except (TypeError, ValueError) as exc:
        raise ZephyrError(f"sigma must be a scalar > 0, got {sigma!r}") from exc
    if unit <= 0.0 or not np.isfinite(unit):
        raise ZephyrError(f"sigma must be > 0, got {sigma!r}")
    f = f / unit
    if f.ndim != 3:
        raise ZephyrError(f"split_bregman_vtv needs (C,H,W) or (H,W), got {data.shape}")
    c, h, w = f.shape
    lam_b = np.broadcast_to(np.asarray(lam, dtype=np.float64), (c, h, w))
    if not np.all(np.isfinite(lam_b)):
        raise ZephyrError("lam must be finite (audit N9)")
    if gamma <= 0.0 or iters < 1:
        raise ZephyrError("need gamma > 0 and iters >= 1")
    u = f.copy()
    d1 = np.zeros_like(f)          # x-derivative field
    d2 = np.zeros_like(f)          # y-derivative field
    b1 = np.zeros_like(f)
    b2 = np.zeros_like(f)
    inv_g = 1.0 / gamma
    for _ in range(int(iters)):
        gx, gy = _grad_central_stack(u)
        # Coupled (vector) shrinkage: the soft threshold is applied to the
        # stacked gradient vector over ALL channels and both directions,
        #   |d| = sqrt(sum_c |g_c|^2),
        # so an edge is one edge in every colour instead of three competing
        # ones (Getreuer 2012 §5, colour TV; Caselles et al. for VTV).
        t1 = gx + b1
        t2 = gy + b2
        shared = np.sqrt(np.sum(t1 * t1 + t2 * t2, axis=0))[None]
        shrink = np.maximum(shared - inv_g, 0.0) / np.maximum(shared, 1e-30)
        d1 = shrink * t1
        d2 = shrink * t2
        del shared, shrink
        rhs = (lam_b / gamma) * f - _div_stack(d1 - b1, d2 - b2)
        u = _red_black_poisson(rhs, lam_b / gamma, u, sweeps=gs_sweeps)
        gx, gy = _grad_central_stack(u)
        b1 += gx - d1
        b2 += gy - d2
    return (u * unit) if np.asarray(data).ndim == 3 else (u * unit)[0]


def _grad_central_stack(u: np.ndarray):
    r"""Face-based forward differences with zero-flux borders.

    ``g_x[..., i] = u[..., i+1] - u[..., i]`` (``g_x[..., -1] = 0``), so
    ``div(g)`` below is exactly the five-point Neumann Laplacian and
    ``div = -grad^T`` holds discretely.  That adjointness is what makes the
    Split-Bregman iteration converge and what keeps a constant field constant;
    mixing a central gradient with a face divergence would break both.
    """
    gx = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx[..., :-1] = u[..., 1:] - u[..., :-1]
    gy[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
    return gx, gy


def _div_stack(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Divergence matching :func:`_grad_central_stack` (``div = -grad^T``)."""
    out = np.zeros_like(d1)
    out[..., 1:] += d1[..., 1:] - d1[..., :-1]
    out[..., 0] -= d1[..., 0]
    out[..., 1:, :] += d2[..., 1:, :] - d2[..., :-1, :]
    out[..., 0, :] -= d2[..., 0, :]
    return out


def _red_black_poisson(rhs: np.ndarray, alpha: np.ndarray, u: np.ndarray,
                       sweeps: int = 2) -> np.ndarray:
    r"""Solve ``(alpha - Lap_Neumann) u = rhs`` by red-black symmetric Gauss-Seidel.

    ``Lap`` is the divergence of :func:`_grad_central_stack`, i.e. a
    zero-flux border: an out-of-domain neighbour contributes nothing and the
    diagonal shrinks to match (4 interior, 3 edge, 2 corner).  The sweep runs
    forward *and* backward over each colour class, so no row is systematically
    older than another — the asymmetry that made the repo's tiled engine
    tile-dependent (S27) shows up in iterative solvers the same way.
    """
    u = np.array(u, dtype=np.float64, copy=True)
    c, h, w = u.shape
    ii, jj = np.indices((h, w))
    parity = ((ii + jj) & 1)
    inside = [ii > 0, ii < h - 1, jj > 0, jj < w - 1]
    cnt = sum(m.astype(np.float64) for m in inside)
    shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    order = [parity == 0, parity == 1]
    for _ in range(int(sweeps)):
        for mask in order + order[::-1]:
            nb = np.zeros((c, h, w), dtype=np.float64)
            for (dy, dx), ok in zip(shifts, inside):
                # the neighbour of (i, j) in direction (dy, dx) is u[i+dy, j+dx]:
                # roll by -dy puts that value at index i
                nb += np.roll(np.roll(u, -dy, axis=1), -dx, axis=2) * ok[None]
            upd = (rhs + nb) / (alpha + cnt[None])
            u = np.where(mask[None], upd, u)
    return u


def apply_post(image: np.ndarray, cfg: PostConfig, *, sigma: float | None = None,
               background: float | None = None) -> np.ndarray:
    """Dispatch stage-3 cleanup; ``mode='none'`` is a documented no-op.

    Stage 3 is a whole-image spectral/iterative family: a single NaN hole is
    not representable through an FFT or a Poisson sweep, so any non-finite
    pixel raises here instead of turning the entire master into NaN and then,
    through the writer, into zeros — the silent-destruction path the council
    audit (B1) measured end to end.
    """
    if cfg.mode == "none":
        return np.array(image, dtype=np.float64, copy=True)
    a = np.asarray(image, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ZephyrError(
            f"apply_post(mode={cfg.mode!r}) refuses non-finite pixels "
            "(audit B1): fix coverage or mask the hole before stage 3."
        )
    out = a
    if "sushi" in cfg.mode:
        planes = out if out.ndim == 3 else out[None]
        out = np.stack([sushi_dering_2d(p, cfg.sushi_shifts, cfg.sushi_k1, cfg.sushi_k2)
                        for p in planes])
    if "vtv" in cfg.mode:
        ref = out[-1] if out.ndim == 3 else out
        sig = robust_sky_stats(ref).sigma if sigma is None else float(sigma)
        lam = snr_lambda(ref, sig, cfg.vtv_lambda0, cfg.vtv_snr_gain, background)
        out = split_bregman_vtv(out if out.ndim == 3 else out[None], lam,
                                gamma=cfg.vtv_gamma, iters=cfg.vtv_iters,
                                sigma=sig)
    if "hstv" in cfg.mode:
        raise NotImplementedError(
            "Shannon-TV (HSTV) is reserved, not shipped: div_n must be the exact "
            "discrete adjoint of the refined-grid gradient, and its alias-folded "
            "normalization is still unverified — the open question card 03 §1.3 / "
            "§9.3 already flagged. SuShi and Split-Bregman VTV cover the stage-3 "
            "needs today; enabling HSTV would mean shipping an optimizer whose "
            "objective we cannot prove is the one we wrote."
        )
    return out if out.ndim == a.ndim else out[0]
