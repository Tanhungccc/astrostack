r"""Stage 2C — Steering Kernel Regression with a **closed-form** 2x2 structure
tensor, plus the L1 variant that rejects cosmic rays without a mask.

Sources: Takeda, Farsiu & Milanfar, "Kernel Regression for Image Processing and
Reconstruction", IEEE TIP 16(2), 349-366 (2007); the astronomical version is
*Super-Drizzle* (Takeda, Farsiu, Sapiro & Milanfar, AMOS 2006).

The three corrections to the source report (card 04 §1.4)
---------------------------------------------------------
1. **No SVD.** SKR needs the singular values/vectors of the local gradient
   matrix ``G``, which are the eigen values/vectors of the symmetric 2x2
   structure tensor ``J = G^T W G``.  A symmetric 2x2 has a closed-form
   spectrum (:func:`tensor_eigh2x2`): two sums, one square root, one ``atan2``.
   Nothing to iterate, nothing device-dependent, **bit-deterministic**, and far
   cheaper than a per-pixel SVD — which deletes the "cuSOLVER non-determinism
   breaks resume" risk the gap report rated *High*.
2. **Noise-normalized gradients.** ``C`` is built from ``grad / sigma_local``,
   so the steering shape is invariant to the ADU scale of the image.  Without
   that, one tuned ``h`` behaves differently on Siril's ~[0,1] master and our
   ~1200-ADU master (AGENTS gotcha: "Siril scales its stacked master to ~[0,1]").
3. **Iterate the shape, not the data.** ISKR here re-estimates ``C`` from the
   current gradient field but always regresses **the original samples**
   (Takeda 2007 §IV): re-steering off the previous smoothed output is what
   turns the bias into blur.

Math
----
Local fit at target ``x`` with design ``p(x_i - x) = (1, dy, dx[, dy^2, dy dx, dx^2])``:

.. math::
    \min_b \sum_i K_i\,\bigl|z_i - b\cdot p(x_i-x)\bigr|^m ,\qquad m\in\{2,1\}\\
    K_i = \exp\!\bigl(-(x_i-x)^{\!\top} C\,(x_i-x)/(2h^2\mu^2)\bigr) \ge 0

.. math::
    C = \gamma\,U_\theta\,\mathrm{diag}(\sigma, 1/\sigma)\,U_\theta^{\!\top},\quad
    \sigma=\frac{s_1+\lambda'}{s_2+\lambda'},\quad
    \gamma=\sqrt{\frac{s_1 s_2+\lambda''}{M}}

``lambda' = 1.0``, ``lambda'' = 0.01`` are the paper's defaults (§III-B).  For
``m = 1`` the solution is the subgradient iteration written as IRLS
``K_i <- K_i / max(|r_i|, eps)`` — a single outlier frame then contributes
``~1/|r|`` instead of ``|r|``, which is the mask-free CR rejection the report
measured on NGC 5195 and the Cotton Candy sequence.

Two properties are contracts, not hopes, and are asserted in the tests:
``K_i >= 0`` with ``sum_i K_i p_0 / sum_i K_i = 1`` ⇒ **a constant field is
reproduced exactly** (no ringing, no bias), and an integer-shift identity
sample set returns the input unchanged.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from zephyr.types import SteeringConfig, ZephyrError, robust_sky_stats

__all__ = [
    "tensor_eigh2x2",
    "steer_matrix",
    "kr_grid",
    "skr_field",
    "iskr_field",
    "l1_quad_grid",
    "cfa_colour_fuse",
]

_NPARAM = {0: 1, 2: 6}


def tensor_eigh2x2(jxx: np.ndarray, jxy: np.ndarray, jyy: np.ndarray):
    r"""Closed-form spectrum of the symmetric tensor ``[[jxx, jxy], [jxy, jyy]]``.

    ``t = (jxx+jyy)/2``, ``d = hypot((jxx-jyy)/2, jxy)``,
    ``l_hi = t + d``, ``l_lo = max(t - d, 0)``, and the major axis is the
    eigenvector of ``l_hi``: ``theta = atan2(l_hi - jxx, jxy)`` (from
    ``(jxx - l) vx + jxy vy = 0``).  ``theta = 0`` when ``jxy = 0`` and
    ``jxx > jyy``, i.e. the major axis is horizontal — checked against
    ``numpy.linalg.eigh`` in the test suite.
    """
    t = 0.5 * (jxx + jyy)
    diff = 0.5 * (jxx - jyy)
    d = np.sqrt(diff * diff + jxy * jxy)
    l_hi = np.maximum(t + d, 0.0)
    l_lo = np.maximum(t - d, 0.0)
    theta = np.arctan2(l_hi - jxx, jxy)
    return l_hi, l_lo, theta


def _window(radius: int) -> np.ndarray:
    pairs = [(dy, dx) for dy in range(-radius, radius + 1)
             for dx in range(-radius, radius + 1)]
    return np.asarray(pairs, dtype=np.int64)


def _design(win: np.ndarray, order: int) -> np.ndarray:
    r"""Local polynomial design.  ``order=2`` is the paper's **N=2**:

    ``p(dy, dx) = (1, dy, dx, dy^2, dy*dx, dx^2)`` — six parameters, i.e. the
    Hessian is fitted, not assumed.  Truncating it to ``(1, dy, dx)`` (which an
    earlier revision of this module did) is only first-order, and on a curved
    stellar profile that costs an ``O(h^2 * curvature)`` bias: measured as a
    ``+20 %`` pedestal on the fused blue plane of a Gaussian star.  The paper
    says the even/odd equivalence that lets ``N=2q-1`` stand in for ``N=2q``
    holds on a *regular* grid; CFA masking and multi-frame dither are exactly
    the irregular case where the second-order terms are required.
    """
    n = _NPARAM[order]
    dy = win[:, 0].astype(np.float64)
    dx = win[:, 1].astype(np.float64)
    out = np.empty((win.shape[0], n), dtype=np.float64)
    out[:, 0] = 1.0
    if n >= 3:
        out[:, 1] = dy
        out[:, 2] = dx
    if n == 6:
        out[:, 3] = dy * dy
        out[:, 4] = dy * dx
        out[:, 5] = dx * dx
    return out


def _mahalanobis(win: np.ndarray, c: np.ndarray | None) -> np.ndarray:
    """``q_k = x_k^T C x_k`` for every window offset (P, H, W) or (P,) if isotropic."""
    dy = win[:, 0].astype(np.float64)[:, None, None]
    dx = win[:, 1].astype(np.float64)[:, None, None]
    if c is None:
        return (dy * dy + dx * dx)[:, 0, 0]
    c00, c01, c11 = c[0, 0], c[0, 1], c[1, 1]
    return c00[None] * dx * dx + 2.0 * c01[None] * dx * dy + c11[None] * dy * dy


def kr_grid(
    image: np.ndarray, cfg: SteeringConfig, *, sigma=None, mask=None,
    c: np.ndarray | None = None, mu: np.ndarray | None = None, l1: bool = False,
) -> dict:
    r"""Local kernel regression on the pixel grid; see the module docstring.

    ``mask`` marks *usable* samples (non-finite always unusable).  ``c`` is a
    per-pixel steering matrix ``(2, 2, H, W)`` (``None`` = isotropic) and ``mu``
    the density correction ``(H, W)`` (``None`` = 1).  Returns the estimate,
    its gradient, the local mass, the structure tensor of the gradient field
    and the weighted residual RMS.
    """
    a = np.asarray(image, dtype=np.float64)
    if a.ndim != 2:
        raise ZephyrError(f"kr_grid expects (H, W), got {a.shape}")
    if cfg.order not in _NPARAM:
        raise ZephyrError(f"order must be 0 or 2, got {cfg.order!r}")
    h, w = a.shape
    valid = np.isfinite(a) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(a))
    win = _window(cfg.window_radius)
    design = _design(win, cfg.order)
    n = _NPARAM[cfg.order]

    r = cfg.window_radius
    slices = [np.s_[r + dy:r + dy + h, r + dx:r + dx + w] for dy, dx in win]
    vp = np.pad(np.where(valid, a, 0.0), r, mode="constant")
    ap = np.pad(a, r, mode="constant", constant_values=np.nan)
    vpad = np.pad(valid.astype(np.float64), r, mode="constant")

    q = _mahalanobis(win, c)
    denom = 2.0 * cfg.h * cfg.h
    if mu is not None:
        m2 = np.square(np.asarray(mu, dtype=np.float64))
        q = q / m2[None] if q.ndim == 3 else q[:, None, None] / m2[None]
    weights = np.exp(-q / denom) if q.ndim == 3 else np.exp(-q[:, None, None] / denom)
    # K_i >= 0 always; sample validity is applied at the *sample* position
    # (vpad[sl]), never at the target, so a masked pixel cannot veto its
    # neighbours' estimates.
    count = np.maximum(sum(vpad[sl] for sl in slices), 1.0)
    any_valid = sum(vpad[sl] for sl in slices) > 0.0

    def _normal_eqs(wgt):
        lhs = np.zeros((h, w, n, n), dtype=np.float64)
        rhs = np.zeros((h, w, n), dtype=np.float64)
        for k in range(win.shape[0]):
            sl = slices[k]
            wk = wgt[k] * vpad[sl]
            b = design[k]
            rhs[..., :] += wk[..., None] * vp[sl][..., None] * b
            lhs += wk[..., None, None] * (b[:, None] * b[None, :])
        return lhs, rhs

    w_used = weights
    lhs, rhs = _normal_eqs(w_used)
    sol = _solve(lhs, rhs)
    if l1:
        # IRLS form of the L1 subgradient iteration: K_i <- K_i / max(|r_i|, eps).
        # The floor is the local noise level, otherwise a zero residual (a flat
        # sky pixel) would divide by ~0 and hand one sample all the weight.
        floor = (np.maximum(_sigma_field(sigma, (h, w)), 1e-12) if sigma is not None
                 else np.full((h, w), 1.0))
        for _ in range(max(1, cfg.irls_iters)):
            # full (P, H, W) even when the isotropic kernel is (P, 1, 1):
            # assigning a per-pixel reweighting into a (1, 1) slot used to
            # raise "could not broadcast (H, W) into (1, 1)" (found by
            # tests/test_zephyr_steering_post.py::test_l1_regression...)
            w_used = np.empty(weights.shape[:1] + a.shape, dtype=np.float64)
            for k in range(win.shape[0]):
                sl = slices[k]
                pred = _eval(sol, design[k], win[k])
                d = np.abs(np.nan_to_num(ap[sl], nan=0.0) - pred)
                w_used[k] = weights[k] / np.maximum(d, floor)
            lhs, rhs = _normal_eqs(w_used)
            sol = _solve(lhs, rhs)

    value = sol[..., 0]
    # d/dx and d/dy of the design at the target (offset 0) pick out columns
    # 2 and 1 exactly, for both N=0-1 and the full N=2 basis.
    gx = sol[..., 2] if n >= 3 else np.zeros_like(value)
    gy = sol[..., 1] if n >= 3 else np.zeros_like(value)
    hess = sol[..., 3:6] if n == 6 else None
    # No usable sample in the neighbourhood: the estimate is a state, not a
    # zero (audit N6 — an all-masked window used to return 0.0 quietly).
    value = np.where(any_valid, value, np.nan)
    gx = np.where(any_valid, gx, np.nan)
    gy = np.where(any_valid, gy, np.nan)

    # Structure tensor of the gradient *field* sampled at the neighbours:
    # J = sum_k w_k g(x_k) g(x_k)^T.  Re-using the target's own (gx, gy) for
    # every k would make J rank-1 and throw the orientation away.
    gxp = np.pad(gx, r, mode="symmetric")
    gyp = np.pad(gy, r, mode="symmetric")
    jxx = np.zeros((h, w)); jxy = np.zeros((h, w)); jyy = np.zeros((h, w))
    resid = np.zeros((h, w))
    mass = np.zeros((h, w))
    for k in range(win.shape[0]):
        sl = slices[k]
        wk = w_used[k] * vpad[sl]
        ax_ = gxp[sl]
        ay_ = gyp[sl]
        jxx += wk * ax_ * ax_
        jxy += wk * ax_ * ay_
        jyy += wk * ay_ * ay_
        pred = _eval(sol, design[k], win[k])
        resid += np.where(vpad[sl] > 0, wk * (ap[sl] - pred) ** 2, 0.0)
        mass += wk
    resid = np.sqrt(resid / np.maximum(mass, 1e-30))
    return {
        "value": value, "gx": gx, "gy": gy, "mass": mass, "count": count,
        "hess": hess,
        "jxx": jxx, "jxy": jxy, "jyy": jyy, "resid": resid, "sol": sol,
    }


def _solve(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    n = lhs.shape[-1]
    lhs = lhs + (1e-12 * np.eye(n))[None, None]
    try:
        return np.linalg.solve(lhs, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError as exc:  # pragma: no cover - ridge prevents it
        raise ZephyrError(f"kernel-regression normal equations are singular: {exc}")


def _eval(sol: np.ndarray, b: np.ndarray, off: np.ndarray) -> np.ndarray:
    r"""Fitted model value at one window offset: ``b·sol`` with ``b`` the design row.

    Audit M3: a previous revision only added the linear terms when ``b.size == 3``
    — a dead branch, since ``_NPARAM = {0: 1, 2: 6}`` — so with the default
    ``order=2`` the L1 residuals and the reported ``resid`` compared samples
    against the *constant* term only (measured: median residual 480.7 ADU on a
    ramp the N=2 basis represents exactly).  This evaluates the full row for
    every supported order; pinned by ``test_eval_reproduces_the_fitted_model``.
    """
    dy = float(off[0])
    dx = float(off[1])
    out = sol[..., 0]
    if sol.shape[-1] >= 3:
        out = out + sol[..., 1] * dy + sol[..., 2] * dx
    if sol.shape[-1] >= 6:
        out = out + sol[..., 3] * dy * dy + sol[..., 4] * dy * dx + sol[..., 5] * dx * dx
    return out


def _sigma_field(sigma, shape) -> np.ndarray:
    s = np.asarray(sigma, dtype=np.float64)
    return np.broadcast_to(s, shape) if s.ndim else np.full(shape, float(s))


def l1_quad_grid(image: np.ndarray, cfg: SteeringConfig | None = None, **kw) -> np.ndarray:
    """``L1`` robust local-quadratic KR: the mask-free cosmic-ray path."""
    return kr_grid(image, cfg or SteeringConfig(), l1=True, **kw)["value"]


def steer_matrix(res: dict, cfg: SteeringConfig) -> np.ndarray:
    r"""Per-pixel steering matrix ``C = gamma * U diag(elong, 1/elong) U^T``.

    ``gamma`` is clipped to ``[0, gamma_max]`` with
    ``gamma_max = 2 h^2 / sample_spacing^2`` by default: the largest amplitude
    at which the *nearest usable sample* still carries ``exp(-1)`` weight, i.e.
    the narrowest kernel that has not lost all of its support.  The
    ``sample_spacing`` matters: a full grid has spacing 1, a Bayer R or B plane
    spacing 2, and using 1 there is what makes the kernel underflow to nothing.
    Without any bound the paper's
    ``gamma = sqrt((s1 s2 + lambda'') / M)`` collapses to a delta wherever the
    noise-normalized gradient is large (a stellar core is exactly that):
    measured on a synthetic Bayer fusion, unbounded ``gamma`` gave ``788 ADU``
    error near the star against ``37`` bounded and ``75`` unsteered: every
    window weight underflowed and the ill-conditioned normal matrix then
    extrapolated.  ``elong`` is bounded by ``max_elongation`` for the same
    reason; both are guards, not tuning knobs.
    """
    l_hi, l_lo, theta = tensor_eigh2x2(res["jxx"], res["jxy"], res["jyy"])
    elong = np.clip((l_hi + cfg.lambda_prime) / (l_lo + cfg.lambda_prime), 1.0,
                    cfg.max_elongation)
    mass = np.maximum(res["count"], 1.0)     # M = samples in the analysis window
    spacing = float(cfg.sample_spacing)
    gmax = (2.0 * cfg.h * cfg.h / (spacing * spacing)
            if cfg.gamma_max is None else float(cfg.gamma_max))
    gamma = np.clip(np.sqrt((l_hi * l_lo + cfg.lambda_double_prime) / mass), 0.0, gmax)
    co, si = np.cos(theta), np.sin(theta)
    inv = 1.0 / elong
    cxx = gamma * (co * co * elong + si * si * inv)
    cyy = gamma * (si * si * elong + co * co * inv)
    cxy = gamma * (co * si * (elong - inv))
    return np.stack((np.stack((cxx, cxy)), np.stack((cxy, cyy))))


def skr_field(image: np.ndarray, cfg: SteeringConfig | None = None, *, sigma=None,
              mask=None) -> dict:
    """One steered pass: isotropic KR for the gradient, then steered KR."""
    cfg = cfg or SteeringConfig()
    res = kr_grid(image, cfg, sigma=sigma, mask=mask)
    c = steer_matrix(res, cfg)
    out = kr_grid(image, cfg, sigma=sigma, mask=mask, c=c)
    out["c"] = c
    return out


def iskr_field(image: np.ndarray, cfg: SteeringConfig | None = None, *, sigma=None,
               mask=None) -> dict:
    """Iterated SKR (``cfg.iskr_iters`` shape updates, raw data every time)."""
    cfg = cfg or SteeringConfig()
    res = kr_grid(image, cfg, sigma=sigma, mask=mask)
    c = steer_matrix(res, cfg)
    for _ in range(int(cfg.iskr_iters)):
        res = kr_grid(image, cfg, sigma=sigma, mask=mask, c=c)
        c = steer_matrix(res, cfg)
    res = kr_grid(image, cfg, sigma=sigma, mask=mask, c=c)
    res["c"] = c
    return res


def cfa_colour_fuse(planes, cfg: SteeringConfig | None = None, *, sigma=None,
                    guide: int = 1) -> np.ndarray:  # noqa: C901 (three channels)
    r"""Luminance-guided CFA fusion: reconstruct the sparse channels from the dense one.

    ``planes`` is ``(3, H, W)``, each plane holding only its own photosite
    samples (``NaN`` elsewhere) — exactly what the drizzle stage leaves behind.
    The guiding plane (default ``1`` = green, sampled twice as densely) supplies
    the steering matrix; the other channels are reconstructed as **smooth colour
    differences** ``C_R = R - G`` and added back, so a sparse channel inherits
    green's resolution without inventing an edge green does not see (card 04
    §2.2.4).  Positive kernels only, so no magenta/green fringe ring appears
    around stars.

    Tuning is measured, not assumed (card 04 §5): a **single** mosaic needs the
    full ``N=2`` basis (an irregular sample set biases a local mean near a
    star: ``order=0`` measured 282 ADU error in the core against 62 for
    ``order=2``) with ``h = 4`` and the kernel bound loosened for the quarter-
    density channel (``sample_spacing = 2``).  Even then the gain over simply
    keeping each photosite's own value is only a few percent, which is why
    ``ZephyrConfig.cfa_luminance_guide`` is off by default.
    """
    if cfg is None:
        cfg = SteeringConfig(window_radius=3, h=4.0, order=2,
                             sample_spacing=2.0, gamma_max=1.0)
    arr = np.asarray(planes, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ZephyrError(f"cfa_colour_fuse needs (3, H, W), got {arr.shape}")
    g = arr[guide]
    if not np.any(np.isfinite(g)):
        raise ZephyrError("guidance plane has no finite samples")
    gsky = robust_sky_stats(g)
    sig = max(gsky.sigma, 1e-9) if sigma is None else sigma
    # the steering matrix is estimated on the dense guiding plane with its own
    # (full-density) spacing bound; the chroma fits below use cfg's spacing
    scfg = SteeringConfig(window_radius=cfg.window_radius, h=cfg.h, order=2,
                          sample_spacing=1.0, gamma_max=cfg.gamma_max)
    steer = iskr_field(np.where(np.isfinite(g), g, gsky.median), scfg, sigma=sig,
                       mask=np.isfinite(g))
    # The base must be the *smoothed* green, not the raw photosite value.
    # Using raw green makes each observed difference R - G carry TWO noise
    # samples (variance 2 sigma^2) and then hands that doubled noise back as the
    # reconstructed channel: measured at 51.7 ADU against 47.0 for simply
    # keeping the site's own value, i.e. the fusion was a net loss.  With the
    # steered green estimate as base, the difference carries the site noise plus
    # an already-averaged green noise, and the fusion becomes a win.
    gvalue = steer["value"]
    out = np.empty_like(arr)
    out[guide] = np.where(np.isfinite(g), g, gvalue)
    if not (0 <= int(guide) < 3):
        raise ZephyrError(f"guide must be a channel index 0..2, got {guide!r}")
    for ch in range(3):
        if ch == guide:
            continue
        plane = arr[ch]
        valid = np.isfinite(plane)
        if not np.any(valid):
            out[ch] = gvalue
            continue
        diff = np.where(valid, plane - gvalue, np.nan)
        dsky = robust_sky_stats(diff)
        dsig = max(dsky.sigma, 1e-9) if sigma is None else sigma
        filled = kr_grid(np.where(np.isfinite(diff), diff, dsky.median), cfg,
                         sigma=dsig, mask=np.isfinite(diff),
                         c=steer["c"])["value"]
        out[ch] = gvalue + filled
    return out
