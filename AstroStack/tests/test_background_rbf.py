"""Card 35 (C35) background-extraction tests: golden poly, golden RBF-TPS
(+ SciPy thin-plate parity anchor), gradient-descent sampling, boundary
overshoot gate, correction guards, determinism, loud singular-K failure, and
the ABE-untouched byte-identity proof.

Spec: reports/research_20261107/35_research_card_background_extraction.md
§2.2 (Siril formulas), §5 (interfaces), §8 (test plan), §10 (fallback).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import astrostack.background as bgmod
from astrostack.background import (
    SAMPLE_SIZE,
    divide_background,
    extract_background,
    generate_background_samples,
    gradient_descent_to_dim_spot,
    poly_2d_surface,
    rbf_tps_surface,
    sample_grid,
    sample_random_quadrants,
    subtract_background,
)
from astrostack.errors import StackError


def _vignette_scene(h=128, w=192, seed=11, stars=True):
    """Synthetic gradient + vignette scene (card §8.5) as (3, H, W)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    true = (
        0.35
        + 0.15 * (xx / w)
        - 0.10 * (yy / h)
        + 0.25 * (1 - ((xx - w / 2) / (w / 2)) ** 2 - ((yy - h / 2) / (h / 2)) ** 2)
    )
    img = np.stack([true] * 3, 0).astype(np.float32)
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    if stars:
        for sy, sx, amp in [
            (20, 30, 0.6), (40, 160, 0.5), (90, 50, 0.7), (110, 150, 0.4),
            (64, 96, 0.9), (15, 100, 0.5), (100, 20, 0.6), (60, 180, 0.5),
        ]:
            img[0, sy, sx] += amp
            img[1, sy, sx] += amp * 0.9
            img[2, sy, sx] += amp * 0.8
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx or dy:
                        img[:, sy + dy, sx + dx] += amp * 0.25
    return img, true


def _corner_5pct_max(bg_plane, true_plane):
    """max |bg - true| over the four corner blocks of 5% side each."""
    h, w = true_plane.shape
    cy, cx = max(1, h // 20), max(1, w // 20)
    return max(
        float(np.abs(bg_plane[:cy, :cx] - true_plane[:cy, :cx]).max()),
        float(np.abs(bg_plane[:cy, -cx:] - true_plane[:cy, -cx:]).max()),
        float(np.abs(bg_plane[-cy:, :cx] - true_plane[-cy:, :cx]).max()),
        float(np.abs(bg_plane[-cy:, -cx:] - true_plane[-cy:, -cx:]).max()),
    )


# ---------------------------------------------------------------------------
# 1. Golden poly (card §8.1)
# ---------------------------------------------------------------------------

def test_golden_poly_reconstructs_quadratic():
    """Noise-free a + b x + c y + d x^2 reconstructs to +-1e-6 on a dense
    grid (v4-compatible; Siril computeBackground_Polynom)."""
    rng = np.random.default_rng(7)
    pts = rng.uniform(0, 100, (12, 2))
    truth = lambda X, Y: 0.3 + 0.01 * X - 0.02 * Y + 0.0005 * X**2  # noqa: E731
    vals = truth(pts[:, 0], pts[:, 1])
    ev = poly_2d_surface(pts[:, 0], pts[:, 1], vals, np.ones(12), order=2)
    assert ev is not None
    gx, gy = np.meshgrid(np.linspace(0, 100, 21), np.linspace(0, 100, 17))
    err = float(np.max(np.abs(ev(gx, gy) - truth(gx, gy))))
    assert err < 1e-6, f"poly reconstruction error {err:.3e} >= 1e-6"


def test_golden_poly_order_1_and_3():
    rng = np.random.default_rng(8)
    pts = rng.uniform(-40, 40, (16, 2))
    plane = lambda X, Y: 5.0 - 0.3 * X + 0.7 * Y  # noqa: E731
    ev = poly_2d_surface(
        pts[:, 0], pts[:, 1], plane(pts[:, 0], pts[:, 1]), np.ones(16), order=1
    )
    gx, gy = np.meshgrid(np.linspace(-40, 40, 9), np.linspace(-40, 40, 9))
    assert float(np.max(np.abs(ev(gx, gy) - plane(gx, gy)))) < 1e-6
    cubic = lambda X, Y: 1.0 + X**3 - 2.0 * X**2 * Y  # noqa: E731
    ev3 = poly_2d_surface(
        pts[:, 0], pts[:, 1], cubic(pts[:, 0], pts[:, 1]), np.ones(16), order=3
    )
    assert float(np.max(np.abs(ev3(gx, gy) - cubic(gx, gy)))) < 1e-6


def test_poly_degenerate_returns_none():
    """n < nparam and collinear samples -> None (Siril 313-317; card §7)."""
    rng = np.random.default_rng(9)
    pts = rng.uniform(0, 50, (5, 2))  # order 2 needs 6 params
    assert poly_2d_surface(pts[:, 0], pts[:, 1], np.ones(5), np.ones(5),
                           order=2) is None
    line = np.column_stack([np.arange(8, dtype=float)] * 2)  # collinear
    assert poly_2d_surface(line[:, 0], line[:, 1], np.ones(8), np.ones(8),
                           order=2) is None


# ---------------------------------------------------------------------------
# 2. Golden RBF-TPS (card §8.2)
# ---------------------------------------------------------------------------

def test_rbf_tps_near_exact_at_samples():
    """With the default smoothing the Siril mapping adds only
    s = 1e-4*mean(K) to the diagonal, so the surface is near-exact at the
    samples (residual ~1e-4 of the value scale)."""
    rng = np.random.default_rng(42)
    # sample positions exactly on the 1/4-eval grid knots of a 64x64 image
    pts = (rng.integers(2, 15, (9, 2)) * 4).astype(float)
    vals = 0.2 + 0.5 * np.sin(pts[:, 0] / 12) + 0.3 * np.cos(pts[:, 1] / 15)
    ev = rbf_tps_surface(pts[:, 0], pts[:, 1], vals, smoothing=0.5)
    yy, xx = np.mgrid[0:64, 0:64]
    surf = ev(xx, yy)
    at = surf[pts[:, 1].astype(int), pts[:, 0].astype(int)]
    scale = float(np.max(np.abs(vals)))
    resid = float(np.max(np.abs(at - vals)))
    assert resid <= 2e-3 * scale, (
        f"RBF residual at samples {resid:.3e} vs scale {scale:.3e}"
    )


def test_rbf_parity_scipy_thin_plate():
    """Parity anchor (doctrine 2): the Siril kernel 0.5*r^2*log(r^2) is
    identically SciPy's thin_plate_spline r^2*log(r), so with the same
    diagonal addition s the surfaces agree to <=1e-8 at the eval knots.

    Pinned on scipy 1.18.x semantics (verify-once-and-pin per the task):
    other scipy versions may change RBFInterpolator internals -> skip.
    """
    import scipy
    from scipy.interpolate import RBFInterpolator

    ver = tuple(int(p) for p in scipy.__version__.split(".")[:2])
    if ver != (1, 18):
        pytest.skip(
            f"scipy RBFInterpolator parity pinned on 1.18.x, found "
            f"{scipy.__version__}"
        )

    rng = np.random.default_rng(42)
    pts = (rng.integers(2, 15, (9, 2)) * 4).astype(float)
    vals = 0.2 + 0.5 * np.sin(pts[:, 0] / 12) + 0.3 * np.cos(pts[:, 1] / 15)
    smoothing = 0.5
    ev = rbf_tps_surface(pts[:, 0], pts[:, 1], vals, smoothing=smoothing)
    yy, xx = np.mgrid[0:64, 0:64]
    surf = ev(xx, yy)

    d2 = (pts[:, None] - pts[None, :]) ** 2 + (pts[None, :, :] * 0)  # noqa
    d2 = (pts[:, None, 0] - pts[None, :, 0]) ** 2 + (
        pts[:, None, 1] - pts[None, :, 1]
    ) ** 2
    k_pairs = bgmod._tps_kernel(d2)
    s = 1e-4 * 10.0 ** ((smoothing - 0.5) * 3.0) * float(k_pairs.mean())
    rbf = RBFInterpolator(
        pts, vals, kernel="thin_plate_spline", smoothing=s
    )
    ky, kx = np.mgrid[0:64:4, 0:64:4]  # eval knots: bilinear is exact there
    mine = surf[ky.ravel(), kx.ravel()]
    theirs = rbf(np.stack([kx.ravel(), ky.ravel()], axis=1))
    diff = float(np.max(np.abs(mine - theirs)))
    assert diff <= 1e-8, f"scipy parity diff {diff:.3e} > 1e-8"


# ---------------------------------------------------------------------------
# 3. Golden gradient descent (card §8.3)
# ---------------------------------------------------------------------------

def test_gradient_descent_finds_local_min():
    """A dark blob on a gradient pulls the walk to the blob (patch-median
    descent, Siril 633-687).  The start must sit inside the blob's basin —
    from farther away the raw image gradient dominates (correctly)."""
    rng = np.random.default_rng(3)
    h, w = 80, 80
    yy, xx = np.mgrid[0:h, 0:w]
    lum = 0.5 + 0.002 * xx + 0.001 * yy
    lum += 0.02 * rng.random(lum.shape)
    cy, cx = 52, 30  # blob centre (away from the start point)
    blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 9.0**2)))
    lum = lum - 0.4 * blob
    fx, fy = gradient_descent_to_dim_spot(lum, 22, 38, size=9, max_iter=100)
    assert (fx - cx) ** 2 + (fy - cy) ** 2 <= 9, (
        f"descent ended at ({fx},{fy}), blob at ({cx},{cy})"
    )


def test_gradient_descent_clamps_interior():
    h, w = 40, 40
    lum = np.full((h, w), 0.5)
    lum[: 3, :] = 0.0  # darkest region touches the border
    fx, fy = gradient_descent_to_dim_spot(lum, 15, 15, size=9, max_iter=100)
    half = 4  # size 9 -> patch must stay in bounds
    assert half <= fx <= w - 1 - half and half <= fy <= h - 1 - half


# ---------------------------------------------------------------------------
# 4. Boundary overshoot metric (card §8.5)
# ---------------------------------------------------------------------------

def test_boundary_overshoot_vignette():
    """Regression gate: on the synthetic gradient+vignette scene the full
    frame residual sigma and the corner-5% max |bg - true| stay pinned.
    Measured on 2026-11-08 (card 35): poly sigma 0.0008 / corner 0.0036;
    rbf sigma 0.0086 / corner 0.0624.  Thresholds = measured + margin."""
    img, true = _vignette_scene()
    bg_p, meta_p = extract_background(img, model="poly", samples=20, seed=5)
    assert bg_p is not None, meta_p.get("reason")
    sigma_p = float((bg_p[0] - true).std())
    corner_p = _corner_5pct_max(bg_p[0], true)
    assert sigma_p <= 0.005, f"poly residual sigma {sigma_p:.4f} > 0.005"
    assert corner_p <= 0.02, f"poly corner overshoot {corner_p:.4f} > 0.02"

    bg_r, meta_r = extract_background(img, model="rbf", samples=20, seed=5)
    assert bg_r is not None
    sigma_r = float((bg_r[0] - true).std())
    corner_r = _corner_5pct_max(bg_r[0], true)
    assert sigma_r <= 0.02, f"rbf residual sigma {sigma_r:.4f} > 0.02"
    assert corner_r <= 0.12, f"rbf corner overshoot {corner_r:.4f} > 0.12"
    # sanity: the noise floor is 0.01 — rbf must stay within ~2x of it
    assert sigma_r <= 2.5 * 0.01


def test_bg_border_and_smoothing_knobs_move_metrics():
    """The --bg-border / --bg-smoothing knobs must be wired through the
    dispatcher (they change the fit; exact direction is scene-dependent)."""
    img, _ = _vignette_scene()
    _, meta0 = extract_background(img, model="rbf", samples=20, seed=5)
    _, meta1 = extract_background(
        img, model="rbf", samples=20, seed=5, border=8
    )
    assert meta1["border"] == 8
    bg0, _ = extract_background(img, model="rbf", samples=20, seed=5,
                                smoothing=0.9)
    bg1, _ = extract_background(img, model="rbf", samples=20, seed=5,
                                smoothing=0.1)
    assert not np.array_equal(bg0, bg1), "smoothing knob had no effect"


# ---------------------------------------------------------------------------
# 5. Correction helpers (card §2.2 remove_gradient)
# ---------------------------------------------------------------------------

def test_subtract_background_restores_mean_and_clips():
    img = np.full((2, 4, 6), 1.0, dtype=np.float32)
    bg_surf = np.full((2, 4, 6), 0.3, dtype=np.float32)
    out = subtract_background(img, bg_surf, np.array([0.3, 0.3]).reshape(2, 1, 1))
    np.testing.assert_allclose(out, np.full((2, 4, 6), 1.0), atol=1e-7)
    out2 = subtract_background(img, img, 0.0)  # bg == img -> all clipped
    assert float(out2.min()) == 0.0


def test_divide_background_guard_and_mean():
    img = np.full((1, 4, 4), 2.0, dtype=np.float32)
    bg_surf = np.full((1, 4, 4), 0.5, dtype=np.float32)
    out = divide_background(img, bg_surf)  # 2/0.5 * mean(2.0) = 8
    np.testing.assert_allclose(out, np.full((1, 4, 4), 8.0), atol=1e-6)
    # guard: |bg| <= 1e-6 pixels are left unchanged (Siril 1687-1688)
    bg_zero = np.zeros((1, 4, 4), dtype=np.float32)
    out2 = divide_background(img, bg_zero)
    np.testing.assert_allclose(out2, img, atol=1e-7)
    assert np.isfinite(out2).all()
    # channels-last layout: per-channel mean
    img_hwc = np.zeros((4, 4, 3), dtype=np.float32)
    img_hwc[..., 0] = 4.0
    img_hwc[..., 1] = 1.0
    img_hwc[..., 2] = 2.0
    bg_hwc = np.full((4, 4, 3), 1.0, dtype=np.float32)
    out3 = divide_background(img_hwc, bg_hwc)
    np.testing.assert_allclose(out3[..., 0], 16.0, atol=1e-5)
    np.testing.assert_allclose(out3[..., 1], 1.0, atol=1e-5)
    np.testing.assert_allclose(out3[..., 2], 4.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Sampling: grid, random quadrants, dedupe, dispatch
# ---------------------------------------------------------------------------

def test_sample_grid_positions_in_bounds_and_deduped():
    pos = sample_grid(96, 128, n_per_line=5, size=SAMPLE_SIZE)
    half = SAMPLE_SIZE // 2
    assert pos.shape[0] > 0 and pos.shape[1] == 2
    assert (pos[:, 0] >= half).all() and (pos[:, 0] <= 128 - 1 - half).all()
    assert (pos[:, 1] >= half).all() and (pos[:, 1] <= 96 - 1 - half).all()
    if pos.shape[0] > 1:
        d = np.hypot(
            pos[:, None, 0] - pos[None, :, 0],
            pos[:, None, 1] - pos[None, :, 1],
        )
        np.fill_diagonal(d, np.inf)
        assert d.min() >= SAMPLE_SIZE, "dedupe within SAMPLE_SIZE violated"


def test_sample_grid_dense_grid_dedupes():
    """A 10x10 grid on a 100x100 image has ~9px spacing < SAMPLE_SIZE=25:
    dedupe must keep the first of each cluster (Siril 612-631)."""
    pos = sample_grid(100, 100, n_per_line=10, size=SAMPLE_SIZE)
    assert 0 < pos.shape[0] < 100
    d = np.hypot(
        pos[:, None, 0] - pos[None, :, 0], pos[:, None, 1] - pos[None, :, 1]
    )
    np.fill_diagonal(d, np.inf)
    assert d.min() >= SAMPLE_SIZE


def test_sample_grid_tolerance_rejects_bright():
    """One very bright quadrant's patches must be rejected by the Siril
    tolerance rule (median + 1.4826*MAD*tol).  The base level carries noise
    so the candidate-median MAD is > 0 (a perfectly flat field disables the
    upper rejection by design — MAD=0 would reject everything)."""
    rng = np.random.default_rng(6)
    lum = 0.4 + 0.01 * rng.random((120, 120))
    lum[:60, :60] = 5.0 + 0.01 * rng.random((60, 60))  # bright quadrant
    positions = generate_background_samples(lum, mode="grid", n=36, size=11,
                                            tolerance=2.0, seed=0)
    assert positions.shape[0] < 36, "tolerance rejection did nothing"
    assert positions.shape[0] >= 20, "rejection kept too few samples"
    for px, py in positions:
        cx = int(np.clip(round(px), 5, 114))
        cy = int(np.clip(round(py), 5, 114))
        patch = lum[cy - 5:cy + 6, cx - 5:cx + 6]
        assert float(np.median(patch)) < 5.0, (
            "bright-quadrant sample survived tolerance rejection"
        )


def test_sample_random_quadrants_deterministic_seeded():
    rng = np.random.default_rng(4)
    lum = 0.4 + 0.05 * rng.random((100, 140))
    a = sample_random_quadrants(lum, n=12, size=9, seed=123)
    b = sample_random_quadrants(lum, n=12, size=9, seed=123)
    np.testing.assert_array_equal(a, b)
    c = sample_random_quadrants(lum, n=12, size=9, seed=124)
    assert not np.array_equal(a, c), "different seeds gave identical samples"
    assert a.shape[0] >= 9  # 9 anchors always present


def test_dispatcher_grid_vs_random_and_border():
    lum = np.full((90, 110), 0.4)
    grid = generate_background_samples(lum, mode="grid", n=20, size=11,
                                       seed=0)
    rnd = generate_background_samples(lum, mode="random", n=20, size=11,
                                      seed=0)
    assert grid.shape[1] == rnd.shape[1] == 2
    assert not np.array_equal(grid, rnd)
    with_border = generate_background_samples(lum, mode="grid", n=20,
                                              size=11, border=20, seed=0)
    assert (with_border[:, 0] >= 5 + 20).all()  # half (size//2) + border
    assert (with_border[:, 0] <= 110 - 1 - 5 - 20).all()
    with pytest.raises(ValueError):
        generate_background_samples(lum, mode="bogus")


# ---------------------------------------------------------------------------
# 7. Dispatcher extract_background: models, layouts, meta, fallbacks
# ---------------------------------------------------------------------------

def test_extract_background_meta_and_layouts():
    img, _ = _vignette_scene(stars=False)
    for layout_arr, expect_shape in (
        (img, (3, 128, 192)),
        (np.transpose(img, (1, 2, 0)), (128, 192, 3)),
        (img[0], (128, 192)),
    ):
        bg, meta = extract_background(
            layout_arr, model="rbf", samples=12, seed=2
        )
        assert bg is not None and bg.shape == expect_shape
        assert bg.dtype == np.float32
        assert meta["model"] == "rbf"
        assert meta["n_samples"] >= 1
        assert meta["n_samples_requested"] == 12
        assert meta["time_ms"] > 0 and "sample_ms" in meta and "fit_eval_ms" in meta
        if meta["layout"] == "channels_first":
            assert np.shape(meta["bg_mean"]) == (3, 1, 1)
        elif meta["layout"] == "channels_last":
            assert np.shape(meta["bg_mean"]) == (3,)
        else:
            assert np.ndim(meta["bg_mean"]) == 0


def test_extract_background_poly_degenerate_returns_none():
    """Poly degeneracy -> (None, meta with reason); the caller falls back to
    the global median (card §7/§10).  RBF with zero usable samples raises
    loudly instead (doctrine 5)."""
    img = np.full((3, 40, 40), 0.5, dtype=np.float32)
    # order 3 needs 10 params; samples=5 -> npl=3 -> 9 candidates < 10
    bg, meta = extract_background(img, model="poly", order=3, samples=5)
    assert bg is None and "reason" in meta
    assert "not enough samples" in meta["reason"]
    # 20x20 frame: no fully in-bounds 25px patch centre exists -> n = 0
    tiny = np.full((3, 20, 20), 0.5, dtype=np.float32)
    with pytest.raises(StackError):
        extract_background(tiny, model="rbf", samples=5)


def test_extract_background_rejects_bad_args():
    img = np.zeros((3, 64, 64), dtype=np.float32)
    with pytest.raises(ValueError):
        extract_background(img, model="spline")
    with pytest.raises(ValueError):
        extract_background(img, model="poly", correction="multiply")


# ---------------------------------------------------------------------------
# 8. Determinism (card §7 / §8)
# ---------------------------------------------------------------------------

def test_extract_background_deterministic_run_twice():
    img, _ = _vignette_scene()
    kw = dict(model="rbf", samples=20, seed=77, random=True,
              grad_descent=True)
    bg1, meta1 = extract_background(img, **kw)
    bg2, meta2 = extract_background(img, **kw)
    assert bg1 is not None and bg2 is not None
    np.testing.assert_array_equal(bg1, bg2)
    assert meta1["n_samples"] == meta2["n_samples"]
    # random+descent sampling itself is seed-stable
    lum = img.mean(0)
    s1 = sample_random_quadrants(lum, n=15, size=25, grad_descent=True, seed=9)
    s2 = sample_random_quadrants(lum, n=15, size=25, grad_descent=True, seed=9)
    np.testing.assert_array_equal(s1, s2)


# ---------------------------------------------------------------------------
# 9. Loud singular-K failure (card §10 / doctrine 5)
# ---------------------------------------------------------------------------

def test_rbf_singular_k_raises_stackerror_loud():
    """Exactly duplicated samples make the augmented kernel matrix singular:
    with s == 0 (smoothing underflowed) LAPACK raises; with the default
    smoothing the system is near-singular and the solution-norm guard trips.
    Either way: loud StackError naming the reason and the --bg-model poly
    escape hatch — never a silent fallback (doctrine 5)."""
    xs = [0.0, 0.0, 10.0, 50.0, 80.0]  # p0 == p1
    ys = [0.0, 0.0, 10.0, 50.0, 80.0]
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    for smoothing in (-1000.0, 0.5):
        with pytest.raises(StackError) as ei:
            rbf_tps_surface(xs, ys, vals, smoothing=smoothing)
        msg = str(ei.value)
        assert "singular" in msg.lower()
        assert "--bg-model poly" in msg


# ---------------------------------------------------------------------------
# 10. ABE untouched proof (byte-identical default poly path)
# ---------------------------------------------------------------------------

def test_abe_background_subtract_byte_identical():
    """auto_optimize.py is untouched by card 35 (fresh poly implementation
    in background.py, no ABE import-tidy): the ABE output on a fixed
    synthetic must keep its pre-change sha256 (captured 2026-11-08 from the
    unmodified module)."""
    from astrostack.auto_optimize import abe_background_subtract

    rng = np.random.default_rng(2026)
    h, w = 96, 128
    yy, xx = np.mgrid[0:h, 0:w]
    true = (
        0.35 + 0.15 * (xx / w) - 0.10 * (yy / h)
        + 0.25 * (1 - ((xx - w / 2) / (w / 2)) ** 2
                  - ((yy - h / 2) / (h / 2)) ** 2)
    )
    rgb = np.stack([true] * 3, -1).astype(np.float32)
    rgb += rng.normal(0, 0.01, rgb.shape).astype(np.float32)
    out, info = abe_background_subtract(rgb)
    assert out is not None and info["order"] == 2
    digest = hashlib.sha256(np.ascontiguousarray(out)).hexdigest()
    assert digest == (
        "553c5b6faca5767648cdba0504e238cbdb7bda377f891ddd938fae2e77329675"
    ), "ABE output changed — auto_optimize.py was modified (card 35 keeps it frozen)"


# ---------------------------------------------------------------------------
# 11. CLI wiring: flags, opt-in gate, in-place application
# ---------------------------------------------------------------------------

def _stub_pipeline(monkeypatch, written):
    """Replace IntegratedPipeline with a stub that "stacks" by writing a
    fixed synthetic FITS, so cmd_stack's default-path and bg-pass wiring can
    be tested end-to-end without the real pipeline.  ``written`` collects
    (sha256 of the raw file bytes, float32 data copy) per run."""
    from astrostack.integration import pipeline as plmod

    class _StubResult:
        processed_count = 2
        rejected_count = 0
        processing_time = 0.1
        quality_scores = None
        warnings: list = []
        metadata: dict = {}

    class _StubPipeline:
        def __init__(self, config):
            self.config = config

        def process(self, input_files, output_path=None, progress_callback=None):
            # 128x192: the 25px sample patches fit a 5x5 grid without
            # dedupe collapse, so both bg models can actually fit.
            img, _ = _vignette_scene(stars=False)
            fits.PrimaryHDU(data=img).writeto(output_path, overwrite=True)
            raw = Path(output_path).read_bytes()
            written.append(
                (hashlib.sha256(raw).hexdigest(),
                 np.asarray(img, dtype=np.float32).copy())
            )
            return _StubResult()

    monkeypatch.setattr(plmod, "IntegratedPipeline", _StubPipeline)


def _two_input_fits(tmp_path):
    from astrostack.fits_io import find_fits_files

    d = tmp_path / "frames"
    d.mkdir()
    for i in range(2):
        fits.PrimaryHDU(
            data=np.full((3, 8, 8), 100.0 + i, dtype=np.float32)
        ).writeto(d / f"f{i}.fit", overwrite=True)
    return [str(p) for p in sorted(d.glob("*.fit"))]


def test_cli_bg_flags_default_path_byte_identical(tmp_path, monkeypatch):
    """With no --bg-* flags the stack output is byte-identical (sha256 of
    the raw FITS bytes) to what the pipeline wrote — no post pass runs, no
    BGPROC card appears."""
    from astrostack.cli_advanced import main as adv_main

    inputs = _two_input_fits(tmp_path)
    out = tmp_path / "stack.fits"
    written: list = []
    _stub_pipeline(monkeypatch, written)
    rc = adv_main(["stack", *inputs, "-o", str(out), "--no-gpu", "-q"])
    assert rc == 0
    raw_hash, data_ref = written[0]
    assert hashlib.sha256(out.read_bytes()).hexdigest() == raw_hash
    with fits.open(out) as hdul:
        assert "BGPROC" not in hdul[0].header
    np.testing.assert_array_equal(
        np.asarray(fits.getdata(out), dtype=np.float32), data_ref
    )


def test_cli_bg_flags_defaults_parse_as_card_freezes(tmp_path, monkeypatch):
    """The argparse defaults match the frozen card-35 values."""
    from astrostack.cli_advanced import main as adv_main

    inputs = _two_input_fits(tmp_path)
    out = tmp_path / "stack.fits"
    captured = {}

    import astrostack.cli_advanced as ca

    real_gate = ca._bg_custom_requested

    def spy(args):
        captured.update(
            {k: getattr(args, k) for k in ca._BG_DEFAULTS}
        )
        return real_gate(args)

    monkeypatch.setattr(ca, "_bg_custom_requested", spy)
    _stub_pipeline(monkeypatch, [])
    assert adv_main(["stack", *inputs, "-o", str(out), "--no-gpu", "-q"]) == 0
    assert captured == ca._BG_DEFAULTS


def test_cli_bg_model_rbf_applied_to_output(tmp_path, monkeypatch):
    """--bg-model rbf stamps BGPROC=RBF-TPS + BGSAMP and actually removes
    the background (residual std drops)."""
    from astrostack.cli_advanced import main as adv_main

    inputs = _two_input_fits(tmp_path)
    out = tmp_path / "stack_rbf.fits"
    _stub_pipeline(monkeypatch, [])
    rc = adv_main(
        ["stack", *inputs, "-o", str(out), "--no-gpu", "-q",
         "--bg-model", "rbf", "--bg-random", "--bg-border", "4"]
    )
    assert rc == 0
    with fits.open(out) as hdul:
        assert hdul[0].header["BGPROC"] == "RBF-TPS"
        assert hdul[0].header["BGSAMP"] >= 1
        data = np.asarray(hdul[0].data, dtype=np.float32)
    assert float(data.std()) < 0.05  # scene noise floor ~0.01 after removal


def test_cli_bg_poly_explicit_order_applies(tmp_path, monkeypatch):
    """--bg-order 3 (poly, non-default) runs the card-35 poly pass and
    stamps BGPROC=POLY3."""
    from astrostack.cli_advanced import main as adv_main

    inputs = _two_input_fits(tmp_path)
    out = tmp_path / "stack_poly.fits"
    _stub_pipeline(monkeypatch, [])
    rc = adv_main(
        ["stack", *inputs, "-o", str(out), "--no-gpu", "-q",
         "--bg-order", "3"]
    )
    assert rc == 0
    with fits.open(out) as hdul:
        assert hdul[0].header["BGPROC"] == "POLY3"


def test_cli_bg_flag_validation(tmp_path):
    from astrostack.cli_advanced import main as adv_main

    inputs = _two_input_fits(tmp_path)
    out = tmp_path / "never.fits"
    assert adv_main(
        ["stack", *inputs, "-o", str(out), "--no-gpu", "-q",
         "--bg-order", "5"]
    ) == 1
    assert adv_main(
        ["stack", *inputs, "-o", str(out), "--no-gpu", "-q",
         "--bg-smoothing", "1.5"]
    ) == 1
