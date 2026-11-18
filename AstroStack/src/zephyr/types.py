"""ZEPHYR domain types, frozen parameter contracts, and NaN-safe primitives.

Research card: ``reports/research_20261113/04_research_card_zephyr_engine.md``.
Standalone contract: zero imports from ``astrostack`` so ZEPHYR develops, tests
and benchmarks independently of the main application build.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

#: MAD -> Gaussian sigma consistency factor, ``1 / Phi^{-1}(0.75)``
#: (Rousseeuw & Croux 1993, JASA 88(424), 1273-1283).
MAD_TO_SIGMA: float = 1.482602218505602

#: Bayer CFA map: ``(row_parity, col_parity) -> channel index`` with
#: 0=R, 1=G, 2=B.  Same convention as ``astrostack.stacking.drizzle_core``.
CFA_LAYOUT: dict[str, tuple[tuple[int, int], ...]] = {
    "RGGB": ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)),
    "GRBG": ((0, 0, 1), (0, 1, 0), (1, 0, 2), (1, 1, 1)),
    "BGGR": ((0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)),
    "GBRG": ((0, 0, 1), (0, 1, 2), (1, 0, 0), (1, 1, 1)),
}

#: Flat integer code for the four supported patterns (0 = mono).
CFA_CODE: dict[str | None, int] = {None: 0, "RGGB": 1, "GRBG": 2, "BGGR": 3, "GBRG": 4}

#: Fraction of sensor photosites carrying each channel (mono, R, G, B).
#: Source: Bayer 1975 (US3971064) — 2 green / 1 red / 1 blue per 2x2 block.
CFA_FILL: tuple[float, float, float] = (0.25, 0.50, 0.25)


class ZephyrError(ValueError):
    """Raised loudly on invalid geometry, coverage or configuration."""


@dataclass(frozen=True)
class SkyStats:
    """Finite-sample background summary.  NaN is a state, never a value."""

    median: float
    sigma: float
    nan_fraction: float


def robust_sky_stats(data: np.ndarray) -> SkyStats:
    r"""Median and ``1.4826 * MAD`` over the finite pixels of ``data``.

    Formula: ``sigma = MAD_TO_SIGMA * median(|x - median|)`` on finite samples
    (Rousseeuw & Croux 1993).  Raises :class:`ZephyrError` when no finite
    pixel exists — a silent NaN sigma would poison every downstream gate.
    """
    arr = np.asarray(data, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ZephyrError("cannot estimate sky statistics on an empty array")
    finite = arr[np.isfinite(arr)]
    nan_frac = float(arr.size - finite.size) / float(arr.size)
    if finite.size < 4:
        raise ZephyrError(
            f"cannot estimate sky statistics: only {finite.size} finite pixels"
        )
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    return SkyStats(median=med, sigma=MAD_TO_SIGMA * mad, nan_fraction=nan_frac)


def validate_cfa(cfa: str | None) -> str | None:
    """Normalize/validate a Bayer pattern string; ``None`` means mono."""
    if cfa is None:
        return None
    norm = str(cfa).strip().upper()
    if norm not in CFA_LAYOUT:
        raise ZephyrError(
            f"unsupported CFA pattern {cfa!r}; expected one of {tuple(CFA_LAYOUT)}"
        )
    return norm


def fill_factors(cfa: str | None, channels: int) -> tuple[float, ...]:
    """Spatial sampling fraction of every output channel."""
    if cfa is None:
        return tuple(1.0 for _ in range(channels))
    validate_cfa(cfa)
    if channels != 3:
        raise ZephyrError(f"CFA drizzle always has 3 channels, got {channels}")
    return CFA_FILL


def channel_of(y: int, x: int, cfa: str | None) -> int:
    """Channel index of sensor pixel ``(y, x)``; ``0`` for mono."""
    if cfa is None:
        return 0
    return CFA_LAYOUT[cfa][(y & 1) * 2 + (x & 1)][2]


def forward_matrix_from_source_map(
    source_map: np.ndarray, scale: float = 1.0
) -> np.ndarray:
    r"""Turn an output->source map into the 3x3 forward (input->output) map.

    ``source_map`` is ``2x3`` (affine) or ``3x3`` (homography) with
    ``x_src = H(x_out)``.  The result maps *input pixel centres* to *scaled
    output pixel centres*: ``x_out_px = S * H^{-1}(x_src)``.
    Source: Fruchter & Hook 2002, PASP 114, 144, section 2 (output scale).
    """
    if not math.isfinite(scale) or scale <= 0.0:
        raise ZephyrError(f"scale must be finite and > 0, got {scale!r}")
    m = np.asarray(source_map, dtype=np.float64)
    if m.shape == (2, 3):
        h = np.eye(3, dtype=np.float64)
        h[:2, :] = m
    elif m.shape == (3, 3):
        h = m
    else:
        raise ZephyrError(f"source_map must be 2x3 or 3x3, got {m.shape}")
    try:
        inv = np.linalg.inv(h)
    except np.linalg.LinAlgError as exc:
        raise ZephyrError("singular registration matrix; refusing to warp") from exc
    if not np.all(np.isfinite(inv)) or abs(inv[2, 2]) < 1e-12:
        raise ZephyrError("degenerate projective scale in registration matrix")
    inv = inv / inv[2, 2]
    return np.diag([scale, scale, 1.0]) @ inv


@dataclass(frozen=True)
class WarpConfig:
    r"""Stage 1 ``FV-WENO6-SYM`` contract.

    Sources
    -------
    ``c_z = 20.0`` — Hu, Wang & Adams 2010, J. Comput. Phys. 229, 8952-8974,
    eq. (18) (WENO-CU6): the sixth-order low-dissipation balance point.
    ``c_sigma = 12.0`` — the floor of the *normalized* indicators.  Each
    ``beta_k`` is divided by its own measured ``E[beta_k] / sigma^2``
    (``weno.BETA_NOISE_EXPECTATION = (33, 13, 7, 28)``, Monte-Carlo, pinned by
    ``tests/test_zephyr_weno.py::test_beta_noise_expectations_are_measured_not_claimed``)
    and rescaled to the common reference 12, so one epsilon means one thing for
    all four substencils.  The single ``13 sigma^2`` derivation in the first
    draft of card 04 was right for exactly one of the four; the measurement is
    now the source.
    ``eps0`` — Borges et al. 2008, JCP 227, 3191 (WENO-Z) order floor.
    ``kxrcf_threshold`` — Kan et al. 1994 / May & Lee 2024 ApJ 966, 174: the
    jump detector only pays for the nonlinear path where it matters.
    """

    c_z: float = 20.0
    eps0: float = 1.0e-12
    c_sigma: float = 12.0
    kxrcf_threshold: float = 3.0
    border: str = "edge"          # "edge" | "zero"
    block_rows: int = 256
    backend: str = "auto"         # "auto" | "numpy" | "numba"
    #: Flux weight map: "weno" = WENO-CU6 nonlinear (jump-safe: a step edge is
    #: monotone to the last ADU — the property that removes dark halos) or
    #: "linear" = the pure convex 6th-order weights ``d_k`` (no nonlinearity).
    #: MEASURED TRADE (council R2 probe, t=0.5, mean of 3 phases):
    #:   period 2.5 px  transmission  weno 0.32 / linear 0.62 / Lanczos-4 0.79
    #:   step edge      overshoot     weno 0 ADU / linear +1865 ADU
    #: Linear buys near-Nyquist modulation at the price of Gibbs overshoot;
    #: WENO is the product-safe default for astronomy (a dark halo around a
    #: star is worse than 0.8xNyquist attenuation), and the knob exists so the
    #: trade is a *choice*, not a surprise (tests/test_zephyr_weno.py pins both
    #: sides).
    weights: str = "weno"         # "weno" | "linear"

    def __post_init__(self) -> None:
        if self.c_z <= 0.0 or not math.isfinite(self.c_z):
            raise ZephyrError(f"c_z must be > 0, got {self.c_z!r}")
        if self.eps0 <= 0.0 or not math.isfinite(self.eps0):
            raise ZephyrError(f"eps0 must be > 0, got {self.eps0!r}")
        if self.c_sigma < 0.0 or not math.isfinite(self.c_sigma):
            raise ZephyrError(f"c_sigma must be >= 0, got {self.c_sigma!r}")
        if self.border != "edge":
            raise ZephyrError(
                f"border='zero' is accepted by no kernel: only edge-extend is "
                f"implemented (N4 audit); got {self.border!r}"
            )
        if self.block_rows < 1:
            raise ZephyrError(f"block_rows must be >= 1, got {self.block_rows!r}")
        if self.weights not in {"weno", "linear"}:
            raise ZephyrError(f"weights must be 'weno' or 'linear', got {self.weights!r}")
        if self.backend == "numba":
            raise NotImplementedError(
                "the Numba twin does not exist yet; the gate it must pass is "
                ">=2x measured speed AND max|d| <= 1e-11 parity (card 04 §6.8). "
                "Silently running numpy would be a named-fallback violation "
                "(doctrine #5) — this raises instead."
            )
        if self.backend not in {"auto", "numpy"}:
            raise ZephyrError(f"backend must be auto/numpy, got {self.backend!r}")


@dataclass(frozen=True)
class SteeringConfig:
    """Stage 2C closed-form Steering Kernel Regression (SKR / ISKR).

    Sources: Takeda, Farsiu & Milanfar 2006 (AMOS "Super-Drizzle") and 2007
    (IEEE TIP 16(2), 349-366): ``N=2`` local quadratic, steering
    ``H = h * mu_i * C_i^{-1/2}``, ``sigma_i = (s1 + lambda')/(s2 + lambda')``,
    ``gamma_i = sqrt((s1*s2 + lambda'')/M)``, density exponent ``alpha = 0.5``.
    """

    h: float = 1.15
    window_radius: int = 3
    order: int = 2
    norm: str = "l2"               # "l2" | "l1" (robust, mask-free CR rejection)
    irls_iters: int = 4
    iskr_iters: int = 1
    lambda_prime: float = 1.0
    lambda_double_prime: float = 0.01
    alpha: float = 0.5
    max_elongation: float = 5.0
    gamma_max: float | None = None
    #: spacing between usable samples in pixels: 1.0 on a full grid, 2.0 for a
    #: Bayer R/B plane (quarter density -> the nearest same-colour site is 2 px
    #: away, so the kernel bound has to be four times looser there).
    sample_spacing: float = 1.0

    def __post_init__(self) -> None:
        if self.h <= 0.0 or not math.isfinite(self.h):
            raise ZephyrError(f"h must be > 0, got {self.h!r}")
        if self.window_radius < 1:
            raise ZephyrError(f"window_radius must be >= 1, got {self.window_radius!r}")
        if self.order not in {0, 2}:
            raise ZephyrError(f"order must be 0 or 2 (N=1 == N=0 on a regular grid)")
        if self.norm not in {"l1", "l2"}:
            raise ZephyrError(f"norm must be 'l1' or 'l2', got {self.norm!r}")
        if self.iskr_iters < 0 or self.irls_iters < 1:
            raise ZephyrError("need iskr_iters >= 0 and irls_iters >= 1")
        if self.lambda_prime < 0.0 or self.lambda_double_prime < 0.0:
            raise ZephyrError("steering regularizers must be >= 0")
        if self.gamma_max is not None and self.gamma_max <= 0.0:
            raise ZephyrError(f"gamma_max must be > 0 or None, got {self.gamma_max!r}")
        if self.sample_spacing <= 0.0:
            raise ZephyrError(f"sample_spacing must be > 0, got {self.sample_spacing!r}")


@dataclass(frozen=True)
class PostConfig:
    """Stage 3 frequency de-ringing (SuShi) and SNR-gated TV/HSTV.

    Sources: Kellner, Dhital & Reisert 2016, MRM 76, 1574-1581 (SuShi, ``M=16``,
    ``K = 1..3``); Goldstein & Osher 2009 + Getreuer 2012 IPOL (Split Bregman,
    ``gamma = 5``); Abergel & Moisan 2017, JMIV 59, 341 (STV/HSTV, ``n >= 2``).
    """

    mode: str = "none"             # none|sushi|vtv|hstv|sushi+vtv
    sushi_shifts: int = 16
    sushi_k1: int = 1
    sushi_k2: int = 3
    vtv_lambda0: float = 2.0
    vtv_snr_gain: float = 0.5
    vtv_gamma: float = 5.0
    vtv_iters: int = 20
    stv_upsample: int = 2
    huber_alpha: float = 0.02

    def __post_init__(self) -> None:
        valid = {"none", "sushi", "vtv", "hstv", "sushi+vtv"}
        if self.mode not in valid:
            raise ZephyrError(f"mode must be in {valid}, got {self.mode!r}")
        if self.sushi_shifts < 2:
            raise ZephyrError("sushi_shifts must be >= 2")
        if self.sushi_k1 < 1 or self.sushi_k2 < self.sushi_k1:
            raise ZephyrError("need 1 <= k1 <= k2 for the SuShi TV window")
        if self.stv_upsample < 2:
            raise ZephyrError(f"stv_upsample must be >= 2, got {self.stv_upsample!r}")
        if self.vtv_iters < 1 or self.vtv_gamma <= 0.0:
            raise ZephyrError("invalid Split-Bregman budget")


@dataclass(frozen=True)
class ZephyrConfig:
    """Master contract for the ZEPHYR multi-stage hybrid engine.

    ``pixfrac=None`` activates phase-entropy + per-channel-fill adaptive drop
    sizing (card 04 section 2.2), clamped to ``[p_min, p_max]``.
    ``tau_cov`` is the target effective drops per output pixel; PHANGS-JWST
    AstroDrizzle uses ``p = 0.75`` as the smallest drop that still leaves no
    holes in the weight map at ``S = 1`` (Law et al. 2023), i.e. ``tau_cov``
    ``~ 0.75^2 * N`` — the derivation lives in ``drizzle.adaptive_pixfrac``.

    ``pilot_iters`` is how many times the Blot gate is re-run against a freshly
    rebuilt pilot.  One pass is *not* enough and this is measurable: the pilot
    is a mean, so a cosmic ray sits inside its own reference and the
    derivative term of ``tolerance_field`` is inflated by that same ray —
    AstroDrizzle avoids it by blotting against a *median* (F&H 2002 §6 steps
    1-2).  Re-building the pilot from the clamped samples converges to the
    same state with one extra accumulation and no median buffer, so the
    accumulator stays O(1) per pixel (card 04 §1.5).
    """

    scale: float = 1.0
    pixfrac: float | None = None
    p_min: float = 0.45
    p_max: float = 1.0
    tau_cov: float = 4.0
    units: str = "counts"          # "counts" (flux) | "cps" (surface brightness)
    cfa: str | None = None
    #: Per-frame normalization class before stacking.  "addscale" (default,
    #: the same class Siril's `stack -norm=addscale` runs — measured 2026-11-17
    #: on Helix LP: per-frame sky drifts +-20 ADU and the gap between this
    #: engine's defaults and Siril's IS a normalization-class gap): offset from
    #: each frame's robust sky to frame 0's, then scale by the robust scene
    #: level (p99.5 - sky) ratio.  "offset" = additive only; "none" = raw.
    frame_norm: str = "addscale"
    #: Master-level grey-field channel equalization for CFA runs (card 54
    #: class: the Seestar sky is 2.1 % short in red before any processing and
    #: a stacked master carries that cast as delta_e_sky 1.30 vs Siril 0.08).
    #: Gains equalize the three channel skies measured on darkest-half tiles;
    #: neutral-sky targets only — a genuinely chromatic sky biases it, and the
    #: measurement standard (delta_e_sky) makes the same assumption.
    equalize_cfa: bool = True
    #: Flat-from-lights (self-flat): divide out the multiplicative detector
    #: field estimated from the run itself (>= 3 frames).  Vignetting is
    #: detector-fixed while the scene drifts with the dither, so a robust
    #: per-pixel median of level-normalized frames separates them — the part
    #: no additive sky model can touch.  Class maps keep channel ratios.
    self_flat: bool = True
    blot_gate: bool = True
    pilot_iters: int = 2
    kappa_winsor: float = 3.0
    kappa_cr: float = 6.0
    beta_deriv: float = 0.65       # Fruchter & Hook 2002 sec. 6 (driz_cr_scale)
    gamma_shot: float = 0.0        # >0 adds Poisson term; 0 = read-noise-only
    #: Steered chroma conditioning of a CFA master.  **OFF by default on
    #: measurement**: on a synthetic Bayer field with 60-ADU site noise the
    #: fused R plane scored 47.2 ADU mean error against 49.4 for simply keeping
    #: each photosite's own value -- ~4 %, because a quarter-sampled channel
    #: offers only ~pi h^2 / 4 ~ 12 samples to a 6-parameter N=2 fit, so
    #: variance eats the bias it removes.  It is a real tool for a *drizzled*
    #: master (where each channel plane already pooled N frames) and a
    #: regression on a single mosaic, so it must be chosen, not assumed.
    #: Pinned by tests/test_zephyr_steering_post.py.
    cfa_luminance_guide: bool = False
    steering_infill: bool = True
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    post: PostConfig = field(default_factory=PostConfig)
    backend: str = "auto"          # auto|reference|numba

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ZephyrError(f"scale must be > 0, got {self.scale!r}")
        if self.pixfrac is not None and not (0.0 < self.pixfrac <= 1.0):
            raise ZephyrError(f"pixfrac must be in (0, 1] or None, got {self.pixfrac!r}")
        if not (0.0 < self.p_min <= self.p_max <= 1.0):
            raise ZephyrError(f"need 0 < p_min <= p_max <= 1, got {self.p_min}, {self.p_max}")
        if self.tau_cov <= 0.0:
            raise ZephyrError(f"tau_cov must be > 0, got {self.tau_cov!r}")
        if self.units not in {"counts", "cps"}:
            raise ZephyrError(f"units must be counts/cps, got {self.units!r}")
        if self.frame_norm not in {"addscale", "offset", "none"}:
            raise ZephyrError(
                f"frame_norm must be addscale/offset/none, got {self.frame_norm!r}")
        object.__setattr__(self, "cfa", validate_cfa(self.cfa))
        if self.kappa_winsor <= 0.0 or self.kappa_cr < self.kappa_winsor:
            raise ZephyrError("need 0 < kappa_winsor <= kappa_cr")
        if self.pilot_iters < 1:
            raise ZephyrError(f"pilot_iters must be >= 1, got {self.pilot_iters!r}")
        if self.beta_deriv < 0.0:
            raise ZephyrError("beta_deriv must be >= 0")
        if self.gamma_shot < 0.0 or not math.isfinite(self.gamma_shot):
            raise ZephyrError(f"gamma_shot must be >= 0, got {self.gamma_shot!r}")
        if self.backend == "numba":
            raise NotImplementedError(
                "the Numba twin does not exist yet (card 04 §6.8); refusing to "
                "pretend (doctrine #5)."
            )
        if self.backend not in {"auto", "reference"}:
            raise ZephyrError(f"backend must be auto/reference, got {self.backend!r}")


@dataclass(frozen=True)
class ZephyrResult:
    """Output bundle of :func:`zephyr.drizzle.zephyr_stack`."""

    image: np.ndarray                 # (C, H, W) float32, NaN where uncovered
    weight: np.ndarray                # (C, H, W) float32 drop weight
    ncont: np.ndarray                 # (H, W) int32 contribution count (any channel)
    pixfrac: tuple[float, ...]        # effective drop size per channel
    noise_correlation_r: tuple[float, ...]  # Fruchter & Hook 2002 eq. (11)
    dither_entropy: float             # normalized phase entropy in [0, 1]
    n_clamped: int                    # winsorized (kept, clipped) samples
    n_rejected: int                   # zero-weighted (CR / hot) samples
    stats: dict


@dataclass(frozen=True)
class ReconReport:
    """Head-to-head numbers for one reconstruction of one synthetic/real field."""

    name: str
    fwhm_px: float
    elongation: float
    flux_error_pct: float
    rmse: float
    overshoot: float
    undershoot: float
    psnr: float
    n_stars: int
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class MoffatPSF:
    """Pixel-free elliptical Moffat fit (Bertin et al. 2010, PSFEx section 3)."""

    fwhm_px: float
    fwhm_major: float
    fwhm_minor: float
    ellipticity: float
    theta_rad: float
    beta: float
    amplitude: float
    background: float
    xc: float
    yc: float
    flux: float
    chi2_red: float


__all__ = [
    "CFA_CODE",
    "CFA_FILL",
    "CFA_LAYOUT",
    "MAD_TO_SIGMA",
    "MoffatPSF",
    "PostConfig",
    "ReconReport",
    "SkyStats",
    "SteeringConfig",
    "WarpConfig",
    "ZephyrConfig",
    "ZephyrError",
    "ZephyrResult",
    "channel_of",
    "fill_factors",
    "forward_matrix_from_source_map",
    "robust_sky_stats",
    "validate_cfa",
]
