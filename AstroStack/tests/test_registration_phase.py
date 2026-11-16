"""PR2 golden vectors: PC last-resort estimator (card 41 A.9, card 28 §8).

Pins ``astrostack.registration.phase.estimate_pc_translation`` — the promoted
hierarchical phase-correlation estimator that serves as ladder rung 4 — to
the frozen golden-vector gates:

1.  integer shift (+7, -3)            -> |err| <= 0.05 px, ratio >= 1.5
2.  half-pixel shift                  -> |err| <= 0.05 px
3.  sub-tenth shift                   -> |err| <= 0.05 px
4.  large shift 60 px                 -> |err| <= 0.05 px (clip-bug class)
5.  Q9 subpixel-bias sweep            -> per-axis |bias| < 0.2 px (freeze
    gate; 0.05 px is the Q9 *evidence* bar that decides the default
    subpixel method) + table written to
    ``reports/perf_cpu_gpu/q9_bias_table.json``
6.  sparse two-star field             -> PC registers without star detection
7.  saturated blob mask A/B (Q13)     -> saturation_mask=True recovers truth
8.  degenerates raise TYPED reasons   -> pc_flat_field / pc_no_peak /
    pc_shift_out_of_bounds / pc_ratio_below_gate; never a silent (0, 0)
9.  two-lobe ratio excludes the disk  -> shoulder inside the 2 px Chebyshev
    disk is excluded; two equal lobes raise pc_ratio_below_gate
10. wrap sign end-to-end              -> smallest signed shift + exactly one
    negation through ``_apply_affine`` (card 28 §7.9, A1 regression trap)

Scenes are band-limited full-resolution star fields translated with the
DFT shift theorem (exact for band-limited content), so measured errors
isolate the estimator, not the generator.  All CPU, no GPU required.

Known deviation (documented): card 28 §8 vector 8 calls for a "200 px
wrong-order -> pc_shift_out_of_bounds" case at default parameters, but the
smallest-signed wrap makes the post-guard magnitude mathematically
<= max_shift_frac * frame at the default 0.5 (the ported legacy guard
``cfa.py:463-467`` has the same property — card 28 §6 "keep the tighter PC
bound, report, let the ladder decide").  The out-of-bounds reason is
therefore exercised with a shift inside the measured +/-60 px envelope and a
tightened ``max_shift_frac`` — the documented caller/ladder lever.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from astrostack.errors import PCRegistrationError
from astrostack.cfa import estimate_translation_hierarchical
from astrostack.registration.phase import (
    PCParams,
    estimate_pc_translation,
    extract_registration_plane,
    peak_secondary_ratio,
    prepare_phase_image,
)
from tests.synth import frames as fx

SHIFT_TOL_PX = 0.05
GATE_TOL_PX = 0.2
RATIO_MIN = 1.5

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports" / "perf_cpu_gpu"


def _scene(
    shape: tuple[int, int],
    stars: list[tuple[float, float, float]],
    *,
    sky: float = 1000.0,
    sigma: float = 0.8,
) -> np.ndarray:
    """Constant sky + Gaussian stars (sigma in pixels), float32."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    img = np.full((h, w), sky, dtype=np.float64)
    for cx, cy, flux in stars:
        amp = flux / (2.0 * math.pi * sigma * sigma)
        img += amp * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / (sigma * sigma))
    return img.astype(np.float32)


def _shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Exact band-limited translate: out[r, c] = img[r - dy, c - dx]."""
    h, w = img.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    phase = np.exp(-2.0j * np.pi * (dy * fy + dx * fx))
    return (np.fft.ifft2(np.fft.fft2(img) * phase)).real.astype(np.float32)


REG_STARS = [
    (60.0, 70.0, 30000.0),
    (180.0, 90.0, 25000.0),
    (120.0, 200.0, 20000.0),
    (220.0, 230.0, 18000.0),
    (95.0, 160.0, 12000.0),
]


# ---------------------------------------------------------------------------
# 1-4: golden shifts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "truth", [(7.0, -3.0), (0.5, 0.25), (0.1, -0.08), (60.0, 0.0), (-60.0, 10.0)],
    ids=["int-7m3", "half-pixel", "subtenth", "plus60", "minus60"],
)
def test_pc_golden_shifts(truth: tuple[float, float]) -> None:
    ref = _scene((256, 256), REG_STARS)
    mov = _shift(ref, *truth)
    est = estimate_pc_translation(ref, mov)
    err = max(abs(est.dx - truth[0]), abs(est.dy - truth[1]))
    assert err <= SHIFT_TOL_PX, (
        f"truth {truth}: est ({est.dx:.4f}, {est.dy:.4f}) err {err:.4f} px"
    )
    assert est.peak_ratio >= RATIO_MIN
    assert est.response_z > 0
    # 256-px frame: Hann guard must have skipped the window (card 28 §7.5).
    assert est.hann is False


def test_pc_integer_shift_7m3_under_005px() -> None:
    ref = _scene((256, 256), REG_STARS)
    mov = _shift(ref, 7.0, -3.0)
    est = estimate_pc_translation(ref, mov)
    assert abs(est.dx - 7.0) <= SHIFT_TOL_PX
    assert abs(est.dy - (-3.0)) <= SHIFT_TOL_PX
    assert est.peak_ratio >= RATIO_MIN


def test_pc_half_pixel_shift() -> None:
    ref = _scene((256, 256), REG_STARS)
    mov = _shift(ref, 0.5, 0.25)
    est = estimate_pc_translation(ref, mov)
    assert abs(est.dx - 0.5) <= SHIFT_TOL_PX
    assert abs(est.dy - 0.25) <= SHIFT_TOL_PX


def test_pc_subtenth_shift() -> None:
    ref = _scene((256, 256), REG_STARS)
    mov = _shift(ref, 0.08, -0.06)
    est = estimate_pc_translation(ref, mov)
    assert abs(est.dx - 0.08) <= SHIFT_TOL_PX
    assert abs(est.dy - (-0.06)) <= SHIFT_TOL_PX


def test_pc_large_shift_60px() -> None:
    ref = _scene((256, 256), REG_STARS)
    mov = _shift(ref, 60.0, -12.0)
    est = estimate_pc_translation(ref, mov)
    assert abs(est.dx - 60.0) <= SHIFT_TOL_PX
    assert abs(est.dy - (-12.0)) <= SHIFT_TOL_PX
    # Clip-bug regression class: never the silent (0, 0).
    assert not (est.dx == 0.0 and est.dy == 0.0)


# ---------------------------------------------------------------------------
# 5: Q9 subpixel-bias sweep (Seestar sampling FWHM 2.2 px)
# ---------------------------------------------------------------------------

def test_pc_bias_sweep_snr_table() -> None:
    """Q9 evidence: bias vs subpixel shift x SNR at Seestar sampling.

    FWHM 2.2 px (sigma = 2.2 / 2.3548), 40-star field (Seestar-like
    density), peak SNR convention per ``frames.snr_to_flux`` (peak
    amplitude / pixel noise sigma), independent noise realizations for
    reference and moving frame.  Freeze gate: per-axis |bias| < 0.2 px over
    the ACCEPTED points.  Typed rejections (card 41 A.6: e.g. the
    fine-grid-edge refine raise) are recorded per row — a loud reject is
    the designed behavior on marginal frames, not a bias sample.  The
    0.05 px evidence bar (which decides the default subpixel method) is
    RECORDED, not asserted — the accumulated table is the Q9 debias
    evidence (card 41 A.4.3/A.10.3).
    """
    rng = np.random.default_rng(41)
    sigma = 2.2 / 2.3548
    shape = (256, 256)
    positions: list[tuple[float, float]] = []
    while len(positions) < 40:
        x = float(rng.uniform(20.0, shape[1] - 20.0))
        y = float(rng.uniform(20.0, shape[0] - 20.0))
        if all((x - sx) ** 2 + (y - sy) ** 2 > 12.0 ** 2 for sx, sy in positions):
            positions.append((x, y))
    noise_sigma = 30.0
    snr_levels = [10.0, 20.0, 50.0, 100.0]
    shifts = [round(0.1 * k, 1) for k in range(10)]  # [0, 1) px
    dy_fixed = 0.4
    table = []
    for snr in snr_levels:
        # Brightest-star peak SNR (project convention, frames.snr_to_flux):
        # peak amplitude = snr * noise_sigma -> flux = amp * 2 pi sigma^2.
        amp0 = snr * noise_sigma
        flux0 = amp0 * 2.0 * math.pi * sigma * sigma
        fluxes = [flux0 * (0.5 + 0.5 * float(rng.uniform())) for _ in positions]
        ref = _scene(
            shape,
            [(x, y, f) for (x, y), f in zip(positions, fluxes)],
            sky=800.0,
            sigma=sigma,
        )
        bias_x, bias_y = [], []
        rejected = 0
        for dx in shifts:
            mov_clean = _shift(ref, dx, dy_fixed)
            mov = mov_clean + rng.normal(0.0, noise_sigma, shape).astype(np.float32)
            ref_noisy = ref + rng.normal(0.0, noise_sigma, shape).astype(np.float32)
            try:
                est = estimate_pc_translation(
                    ref_noisy, mov, PCParams(hann=False)
                )
            except PCRegistrationError:
                rejected += 1  # loud typed reject: recorded, not a bias sample
                continue
            bias_x.append(est.dx - dx)
            bias_y.append(est.dy - dy_fixed)
        assert len(bias_x) >= 7, (
            f"SNR {snr}: {rejected}/{len(shifts)} points typed-rejected"
        )
        row = {
            "snr": snr,
            "bias_x_px": float(np.mean(bias_x)),
            "bias_y_px": float(np.mean(bias_y)),
            "max_abs_err_x": float(np.max(np.abs(bias_x))),
            "max_abs_err_y": float(np.max(np.abs(bias_y))),
            "n_accepted": len(bias_x),
            "n_rejected": rejected,
        }
        table.append(row)
        assert abs(row["bias_x_px"]) < GATE_TOL_PX, f"SNR {snr}: {row}"
        assert abs(row["bias_y_px"]) < GATE_TOL_PX, f"SNR {snr}: {row}"
        print(
            f"\nQ9 SNR {snr:>5.0f}: bias_x {row['bias_x_px']:+.4f} px, "
            f"bias_y {row['bias_y_px']:+.4f} px "
            f"(max |err| {row['max_abs_err_x']:.3f}/{row['max_abs_err_y']:.3f}, "
            f"rejected {rejected}/{len(shifts)})"
        )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generator": "tests/test_registration_phase.py::test_pc_bias_sweep_snr_table",
        "sampling": "FWHM 2.2 px (Seestar), 40 stars, shifts swept [0,1) px "
        "at dy=0.4, peak-SNR convention (frames.snr_to_flux)",
        "gate": "per-axis |bias| < 0.2 px (freeze); 0.05 px = Q9 evidence bar",
        "rows": table,
    }
    (REPORTS_DIR / "q9_bias_table.json").write_text(json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# 6: sparse two-star field (PC needs no star detection)
# ---------------------------------------------------------------------------

def test_pc_sparse_two_star_field() -> None:
    ref = _scene((256, 256), [(80.0, 90.0, 40000.0), (190.0, 170.0, 30000.0)])
    mov = _shift(ref, 5.5, -3.25)
    est = estimate_pc_translation(ref, mov)
    assert abs(est.dx - 5.5) <= GATE_TOL_PX
    assert abs(est.dy - (-3.25)) <= GATE_TOL_PX
    assert est.peak_ratio >= RATIO_MIN


# ---------------------------------------------------------------------------
# 7: saturated blob mask A/B (Q13)
# ---------------------------------------------------------------------------

def test_pc_saturated_blob_mask_ab() -> None:
    """A moving saturated blob must not own the correlation when masked."""
    ref = _scene((256, 256), REG_STARS)
    mov = _shift(ref, 7.0, -3.0)
    # A saturated blob that stays PUT while the stars move by (7, -3):
    # unmasked it mints a strong static zero-lag structure.
    blob = slice(30, 55), slice(150, 175)
    ref_b = ref.copy()
    mov_b = mov.copy()
    ref_b[blob] = 65535.0
    mov_b[blob] = 65535.0

    est_on = estimate_pc_translation(ref_b, mov_b, PCParams(saturation_mask=True))
    assert abs(est_on.dx - 7.0) <= GATE_TOL_PX, (
        f"mask ON: est ({est_on.dx:.4f}, {est_on.dy:.4f})"
    )
    assert abs(est_on.dy - (-3.0)) <= GATE_TOL_PX
    try:
        est_off = estimate_pc_translation(ref_b, mov_b, PCParams(saturation_mask=False))
        print(
            f"\nQ13 A/B: mask ON ({est_on.dx:.3f}, {est_on.dy:.3f}) vs OFF "
            f"({est_off.dx:.3f}, {est_off.dy:.3f})"
        )
    except PCRegistrationError as exc:
        print(f"\nQ13 A/B: mask ON recovered truth; OFF rejected [{exc.reason}]")


# ---------------------------------------------------------------------------
# 8: degenerates raise typed reasons — no silent (0, 0)
# ---------------------------------------------------------------------------

def test_pc_degenerates_raise_typed_reasons() -> None:
    ref = _scene((256, 256), REG_STARS)

    # all-NaN -> pc_flat_field
    nan_img = np.full((256, 256), np.nan, dtype=np.float32)
    with pytest.raises(PCRegistrationError) as excinfo:
        estimate_pc_translation(nan_img, nan_img.copy())
    assert excinfo.value.reason == "pc_flat_field"

    # flat field -> pc_no_peak
    flat = np.full((256, 256), 100.0, dtype=np.float32)
    with pytest.raises(PCRegistrationError) as excinfo:
        estimate_pc_translation(flat, flat.copy())
    assert excinfo.value.reason == "pc_no_peak"

    # shift beyond the (tightened) frame bound -> pc_shift_out_of_bounds.
    # See module docstring: at the default 0.5 the post-wrap magnitude is
    # mathematically <= 0.5 * frame, so the guard is exercised with the
    # documented caller lever (card 28 §6 "let the ladder decide").
    mov60 = _shift(ref, 60.0, 0.0)
    with pytest.raises(PCRegistrationError) as excinfo:
        estimate_pc_translation(ref, mov60, PCParams(max_shift_frac=0.05))
    assert excinfo.value.reason == "pc_shift_out_of_bounds"

    # two equal lobes -> pc_ratio_below_gate
    two_lobe = 0.5 * _shift(ref, 6.0, 0.0) + 0.5 * _shift(ref, -6.0, 0.0)
    with pytest.raises(PCRegistrationError) as excinfo:
        estimate_pc_translation(ref, two_lobe)
    assert excinfo.value.reason == "pc_ratio_below_gate"

    # No silent (0, 0): every failure above raised; none returned an estimate.
    # (A (0, 0) return would have made the pytest.raises blocks fail.)


# ---------------------------------------------------------------------------
# 9: two-lobe ratio excludes the 2 px Chebyshev disk
# ---------------------------------------------------------------------------

def test_pc_ratio_two_lobe_excludes_disk() -> None:
    """Hand-built surface: a shoulder INSIDE the disk must not be c_second."""
    surface = np.zeros((32, 32), dtype=np.float64)
    surface[10, 10] = 1.0        # peak
    surface[10, 11] = 0.97       # shoulder inside the 2 px disk (excluded)
    surface[10, 20] = 0.5        # true secondary, outside the disk
    ratio = peak_secondary_ratio(surface, 10, 10)
    assert abs(ratio - 1.0 / 0.5) < 1e-9, f"ratio {ratio} != 2.0"

    # Without the exclusion the shoulder (0.97) would give ~1.03.
    naive = 1.0 / 0.97
    assert abs(ratio - naive) > 0.5

    # End-to-end: two equal lobes (both inside the fine window) reject.
    ref = _scene((256, 256), REG_STARS)
    two_lobe = 0.5 * _shift(ref, 6.0, 0.0) + 0.5 * _shift(ref, -6.0, 0.0)
    with pytest.raises(PCRegistrationError) as excinfo:
        estimate_pc_translation(ref, two_lobe)
    assert excinfo.value.reason == "pc_ratio_below_gate"


# ---------------------------------------------------------------------------
# 10: wrap sign end-to-end (one negation through _apply_affine)
# ---------------------------------------------------------------------------

def test_pc_wrap_sign_end_to_end() -> None:
    from astrostack.registration import register_images
    from astrostack.registration.pipeline import _apply_affine

    # Stars kept >= 100 px from the borders so the -60 px shift cannot wrap
    # content cyclically across the frame edge (the wrap must live in the
    # SURFACE arithmetic, not in missing flux).
    wrap_stars = [
        (150.0, 128.0, 40000.0),
        (190.0, 90.0, 25000.0),
        (110.0, 200.0, 20000.0),
        (215.0, 170.0, 18000.0),
    ]
    ref = _scene((256, 256), wrap_stars)
    truth = (-60.0, 10.0)
    mov = _shift(ref, *truth)

    est = estimate_pc_translation(ref, mov)
    # Smallest signed wrap of a cyclic surface: measured displacement.
    assert abs(est.dx - truth[0]) <= SHIFT_TOL_PX
    assert abs(est.dy - truth[1]) <= SHIFT_TOL_PX

    # End-to-end through the ladder: the PC result's matrix/translation is
    # the mov->ref CORRECTION (star-path contract, exactly one negation in
    # _register_phase); _apply_affine moves content by +t = -d, so the
    # warped mov must land back on ref.
    result = register_images(ref, mov, method="dft")
    warped = _apply_affine(mov, np.asarray(result.transform_matrix))
    # Residual displacement of warped vs ref must be ~0 on the surface.
    from astrostack.registration.phase import phase_correlate_surface

    surf = phase_correlate_surface(
        ref, np.asarray(warped, dtype=np.float32)
    )
    py, px = np.unravel_index(np.argmax(surf), surf.shape)
    residual_x = px if px < 128 else px - 256
    residual_y = py if py < 128 else py - 256
    assert abs(residual_x) <= GATE_TOL_PX, f"residual dx {residual_x}"
    assert abs(residual_y) <= GATE_TOL_PX, f"residual dy {residual_y}"

    # Centroid the brightest star (150, 128) in the warped mov.
    yy, xx = np.mgrid[0:256, 0:256]
    core = (xx - 150.0) ** 2 + (yy - 128.0) ** 2 <= 64.0
    weights = np.clip(warped - float(np.median(warped)), 0.0, None)
    total = float(weights[core].sum())
    assert total > 0, "star missing from the centroid core after warp"
    cx = float((xx[core] * weights[core]).sum() / total)
    cy = float((yy[core] * weights[core]).sum() / total)
    assert abs(cx - 150.0) <= GATE_TOL_PX, f"warped centroid x {cx:.3f}"
    assert abs(cy - 128.0) <= GATE_TOL_PX, f"warped centroid y {cy:.3f}"
    # The reported translation is the correction (negated displacement).
    assert abs(result.translation[0] - 60.0) <= SHIFT_TOL_PX
    assert abs(result.translation[1] - (-10.0)) <= SHIFT_TOL_PX


# ---------------------------------------------------------------------------
# Supporting units: green-plane extraction + Hann guard (C3 / C1)
# ---------------------------------------------------------------------------

def test_extract_registration_plane_green_channels_first_and_last() -> None:
    rng = np.random.default_rng(7)
    chw = rng.normal(0.0, 1.0, (3, 8, 8)).astype(np.float32)
    hwc = np.transpose(chw, (1, 2, 0))
    np.testing.assert_array_equal(extract_registration_plane(chw), chw[1])
    np.testing.assert_array_equal(extract_registration_plane(hwc), chw[1])
    mono = rng.normal(0.0, 1.0, (8, 8)).astype(np.float32)
    np.testing.assert_array_equal(extract_registration_plane(mono), mono)


def test_pc_green_plane_matches_manual_green() -> None:
    rng = np.random.default_rng(11)
    chw = np.abs(rng.normal(1000.0, 50.0, (3, 128, 128))).astype(np.float32)
    green = chw[1]
    mov = _shift(green, 3.0, -2.0)
    mov_chw = mov[None, ...].repeat(3, axis=0)
    mov_chw[0] = green + 500.0   # other planes must not influence the result
    mov_chw[2] = green - 500.0
    est_direct = estimate_pc_translation(green, mov)
    est_plane = estimate_pc_translation(chw, mov_chw)
    assert abs(est_direct.dx - est_plane.dx) < 1e-9
    assert abs(est_direct.dy - est_plane.dy) < 1e-9


def test_pc_hann_guard_and_effective_flag() -> None:
    """Hann applies only when min(H, W) >= 512 (card 28 §7.5)."""
    small = _scene((256, 256), REG_STARS)
    est_small = estimate_pc_translation(small, _shift(small, 3.0, 1.0), PCParams(hann=True))
    assert est_small.hann is False

    big = _scene((640, 640), [(x + 150.0, y + 150.0, f) for x, y, f in REG_STARS])
    est_big = estimate_pc_translation(big, _shift(big, 12.0, -8.0), PCParams(hann=True))
    assert est_big.hann is True
    assert abs(est_big.dx - 12.0) <= SHIFT_TOL_PX
    assert abs(est_big.dy - (-8.0)) <= SHIFT_TOL_PX


# ---------------------------------------------------------------------------
# C2 criterion 1: sub-pixel accuracy of the hierarchical estimator
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dy,dx", [(0.3, 0.0), (-1.7, 0.0), (5.0, 0.0), (27.0, 0.0)])
def test_hierarchical_subpixel_accuracy_005(dy, dx):
    """C2 criterion 1: known sub-pixel shifts must land within 0.05 px.

    Measured 2026-11-10 before the 2-D refine: fractional shifts came back
    biased by -0.1 px (0.30 -> 0.20, -1.70 -> -1.80), which smears an
    undersampled PSF a little more every with each dithered frame.
    """
    ref = _scene((512, 512), REG_STARS)
    # _shift(img, dx, dy) shifts x first — keep the truth in the same order.
    mov = _shift(ref, float(dx), float(dy))
    est = estimate_translation_hierarchical(
        prepare_phase_image(ref), prepare_phase_image(mov))
    assert abs(est.dx - dx) <= 0.05, f"dx {est.dx:.3f} vs {dx}"
    assert abs(est.dy - dy) <= 0.05, f"dy {est.dy:.3f} vs {dy}"


def test_star_map_beats_static_pattern_zero_lag():
    """A static sensor pattern must not pin the shift to (0, 0).

    Measured on real Eagle/M16 frames (2026-11-10): the pattern correlates at
    zero lag with 0.25 while the dithered sky only reaches 0.010, so PHASE
    reported (0, 0) for frames that had moved 15-60 px; those frames were
    then stacked unaligned and every star was erased (master had 0 px above
    2000 ADU, a single frame through the same pipeline had 142).
    """
    from astrostack.cfa import prefer_star_shift
    from astrostack.registration.phase import star_map_translation

    rng = np.random.default_rng(1234)
    height, width = 320, 320
    pattern = rng.normal(0.0, 40.0, (height, width)).astype(np.float32)
    sky = 1000.0
    star_y = rng.integers(40, height - 40, 70)
    star_x = rng.integers(40, width - 40, 70)
    stars = np.zeros((height, width), np.float32)
    stars[star_y, star_x] = 4000.0

    def frame(dy: float, dx: float) -> np.ndarray:
        sky_part = sky + pattern.copy()
        moved = np.zeros_like(stars)
        for y, x in zip(star_y, star_x):
            yy, xx = int(round(y + dy)), int(round(x + dx))
            if 0 <= yy < height and 0 <= xx < width:
                moved[yy, xx] += 4000.0
        img = sky_part + moved + rng.normal(0.0, 12.0, (height, width))
        return img.astype(np.float32)

    reference = frame(0, 0)
    truth = (17.0, -11.0)          # (dx, dy)
    moving = frame(truth[1], truth[0])

    found = star_map_translation(reference, moving)
    assert found is not None, "star map must see enough stars"
    assert abs(found[0] - truth[0]) <= 0.4, found
    assert abs(found[1] - truth[1]) <= 0.4, found

    # the guarded estimator must not keep the (0, 0) answer PHASE would give
    dx, dy = prefer_star_shift(reference, moving, 0.0, 0.0)
    assert abs(dx - truth[0]) <= 0.4, (dx, dy)
    assert abs(dy - truth[1]) <= 0.4, (dx, dy)


# --------------------------------------------------------------------------
# degenerate correlation surfaces must fail TYPED, not crash (lesson S30)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["identical", "flat", "all_nan"])
def test_coarse_peak_rejects_degenerate_pairs_with_a_typed_error(kind):
    """``_coarse_peak`` used to raise ZeroDivisionError, not StackError.

    The ``spread <= 0`` guard sat UNDER the division, so a degenerate pair —
    two identical frames, or a flat one (lens-cap light, a dark handed in as a
    light) — reached ``(peak - mean) / 0.0`` first.  Found 2026-11-16 while
    probing the autonomous door with a noiseless synthetic session: the door
    returned an untyped crash instead of a reason a user could act on.
    """
    from astrostack.errors import StackError
    from astrostack.registration.phase import _coarse_peak

    ref = np.full((64, 64), 100.0, dtype=np.float32)
    if kind == "identical":
        mov = ref.copy()
    elif kind == "flat":
        mov = np.full((64, 64), 55.0, dtype=np.float32)
    else:
        mov = np.full((64, 64), np.nan, dtype=np.float32)

    with pytest.raises(StackError) as exc:
        _coarse_peak(ref, mov)
    assert "degenerate" in str(exc.value).lower() or "reliable peak" in str(exc.value)


def test_coarse_peak_still_accepts_a_real_pair():
    """The typed guard must not disarm the normal path (tripwire symmetry)."""
    from astrostack.registration.phase import _coarse_peak

    rng = np.random.default_rng(4)
    ref = rng.normal(100.0, 8.0, (64, 64)).astype(np.float32)
    for (y, x) in ((20, 30), (41, 12), (11, 50)):
        ref[y - 1:y + 2, x - 1:x + 2] += 900.0
    mov = np.roll(ref, (3, -2), axis=(0, 1))
    peak_x, peak_y, response = _coarse_peak(ref, mov)
    assert response > 0 and np.isfinite(response)
