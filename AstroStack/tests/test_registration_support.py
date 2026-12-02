"""Card 48 — star-support arbitration for translation registration.

Two things are pinned here.

1. **The formula** (:func:`test_star_pair_support_matches_the_documented_formula`):
   ``support``/``residual`` are defined in ``registration/support.py``'s module
   docstring, and that docstring is the contract other code and the card quote.
2. **The behaviour**: on a synthetic field whose fixed-pattern noise is strong
   enough to make production phase correlation answer ``(0, 0)`` for a 18x-9 px
   dither, the gate must (a) *notice* (``state != ok``), (b) *repair* it to the
   true shift, and (c) end-to-end keep the stars in the master.  Measured with
   ``ASTROSTACK_REG_GATE=off`` on the same pixels the master is flat
   (``star_integrity`` refuses it) — that asymmetry is the whole point of the
   gate, so it is asserted as an A/B pair inside one test.

Real-field numbers (Helix LP: 53 contradicted pairs out of 139, margin 54x) are
pinned by the probe instead of pytest, so the suite stays data-independent:
``scripts/probe_registration_zerolag_20261116.py`` +
``reports/research_20261106/48_registration_support_evidence.json``.

Card 49 adds the fused device route: a 2x block-mean probe decides, and only a
frame the probe cannot pass pays the native arbitration -- so the fused answer
must equal the tiled answer wherever the gate touches pixels.  That parity, and
the "healthy frames never download a plane" economics, are pinned below.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack import cfa
from astrostack.celestial.calib import star_integrity
from astrostack.cli import main
from astrostack.errors import StackError
from astrostack.fits_stack import _cull_unsupported_frames
from astrostack.registration import support
from astrostack.registration.support import (
    SupportGateParams,
    gate_estimate,
    gate_mode,
    star_pair_support,
)

FPN_SIGMA = 200.0        # ADU: amplitude at which phase collapse was reproduced
COLLAPSE_TRUTH = (18.0, -9.0)   # full-res mosaic px (dy, dx) of the sky dither


def _scene(height=512, width=512, n_stars=60, seed=11, dy=0.0, dx=0.0,
           pattern=None, read_noise=8.0) -> np.ndarray:
    """GRBG mosaic of a star field whose sky moved by (dy, dx) mosaic px.

    The star list is rendered at offset positions while the static pattern and
    the CFA grid stay on the sensor — the situation that defeats phase
    correlation (same construction as tests/test_registration_lattice.py).
    """
    rng = np.random.default_rng(seed)
    stars = [
        (rng.uniform(40, height - 40), rng.uniform(40, width - 40),
         rng.uniform(400.0, 4000.0), rng.uniform(1.0, 1.4))
        for _ in range(n_stars)
    ]
    yy, xx = np.mgrid[0:height, 0:width]
    mosaic = np.full((height, width), 1000.0, dtype=np.float32)
    for y, x, amp, sigma in stars:
        mosaic += amp * np.exp(
            -(((yy - (y + dy)) ** 2 + (xx - (x + dx)) ** 2) / (2 * sigma ** 2))
        )
    if pattern is not None:
        mosaic = mosaic + pattern
    if read_noise > 0:
        mosaic = mosaic + rng.normal(0.0, read_noise, mosaic.shape).astype(np.float32)
    return np.asarray(mosaic, dtype=np.float32)


def _fpn(seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).normal(
        0.0, FPN_SIGMA, (512, 512)).astype(np.float32)


def _planes(dy: float, dx: float, *, pattern=None, **kw):
    """Reference and moving green planes; a static pattern lives in BOTH."""
    ref = cfa.grbg_green_superpixels(_scene(seed=11, pattern=pattern, **kw))
    mov = cfa.grbg_green_superpixels(_scene(seed=11, dy=dy, dx=dx, pattern=pattern, **kw))
    return ref, mov


# --------------------------------------------------------------------------
# formula
# --------------------------------------------------------------------------
def test_star_pair_support_matches_the_documented_formula() -> None:
    ref = np.array([[0.0, 0.0], [0.0, 10.0], [10.0, 0.0]])
    # moving = reference shifted by dy=5, dx=0, plus one extra source.
    mov = ref + np.array([[5.0, 0.0]])
    mov = np.vstack([mov, [[500.0, 500.0]]])

    good = star_pair_support(ref, mov, 0.0, 5.0, tol_px=2.0)
    assert good.support == pytest.approx(1.0)          # all 3 reference stars pair
    assert good.support_fwd == pytest.approx(1.0)
    assert good.residual_px == pytest.approx(0.0, abs=1e-9)
    assert (good.n_ref, good.n_mov) == (3, 4)          # denominator = min(|R|,|M|)

    wrong = star_pair_support(ref, mov, 0.0, 0.0, tol_px=2.0)
    assert wrong.support == pytest.approx(0.0)         # nothing pairs at zero lag
    assert np.isnan(wrong.residual_px)                 # and residual is undefined

    # The max over both directions is what `support` reports; a one-sided
    # answer must stay visible in the raw fields (sign-convention tripwire).
    lopsided = star_pair_support(ref, mov[:1], 0.0, 5.0, tol_px=2.0)
    assert lopsided.support_fwd == pytest.approx(1.0)
    assert lopsided.support == pytest.approx(1.0)


def test_gate_params_reject_nonsense() -> None:
    with pytest.raises(ValueError):
        SupportGateParams(s_min=0.0)
    with pytest.raises(ValueError):
        SupportGateParams(s_ok=1.5)
    with pytest.raises(ValueError):
        SupportGateParams(tol_px=0.0)
    with pytest.raises(ValueError):
        SupportGateParams(max_shift_frac=0.8)


def test_gate_mode_env_is_loud_but_explicit(monkeypatch) -> None:
    monkeypatch.delenv(support.MODE_ENV, raising=False)
    assert gate_mode() == "enforce"
    monkeypatch.setenv(support.MODE_ENV, "OFF")
    assert gate_mode() == "off"
    monkeypatch.setenv(support.MODE_ENV, "0")
    assert gate_mode() == "off"
    monkeypatch.setenv(support.MODE_ENV, "report")
    assert gate_mode() == "warn"
    monkeypatch.setenv(support.MODE_ENV, "bananas")   # unknown -> safest = enforce
    assert gate_mode() == "enforce"


# --------------------------------------------------------------------------
# behaviour
# --------------------------------------------------------------------------
def test_premise_static_pattern_really_collapses_phase() -> None:
    """Without this, the override test below would be vacuous.

    Card 48 measured the same collapse on real Helix LP frames; here it is
    reproduced from the FPN alone, so the test cannot rot silently.
    """
    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    est = cfa.estimate_translation_hierarchical(ref, mov)
    assert abs(est.dx) < 0.5 and abs(est.dy) < 0.5, (
        f"phase no longer collapses on this vector (got {est.dx}, {est.dy}); "
        "retune FPN_SIGMA — the gate test below needs a live failure"
    )


def test_collapse_is_detected_and_repaired_to_the_true_shift() -> None:
    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    est = cfa.estimate_translation_hierarchical(ref, mov)
    verdict = support.arbitrate(ref, mov, est.dx, est.dy)

    assert verdict.state == "override"
    truth = (COLLAPSE_TRUTH[1] / 2.0, COLLAPSE_TRUTH[0] / 2.0)   # (dx, dy) superpx
    assert verdict.support < 0.05                       # accepted answer pairs ~nothing
    best = verdict.best
    assert best is not None and best.support >= 0.9
    assert abs(best.shift[0] - truth[0]) <= 0.5, best.shift
    assert abs(best.shift[1] - truth[1]) <= 0.5, best.shift
    assert best.residual_px <= 0.5                      # matched stars land sub-pixel


def test_clean_field_needs_no_override() -> None:
    ref, mov = _planes(*COLLAPSE_TRUTH)
    est = cfa.estimate_translation_hierarchical(ref, mov)
    verdict = support.arbitrate(ref, mov, est.dx, est.dy)
    assert verdict.state == "ok"
    assert verdict.support >= SupportGateParams().s_min


def test_star_poor_field_is_declared_blind_not_verified() -> None:
    """Fewer centroids than ``min_stars`` must never produce a confident verdict."""
    ref, mov = _planes(30.0, -20.0, n_stars=2)
    verdict = support.arbitrate(ref, mov, 0.0, 0.0)
    assert verdict.state == "unmeasured"
    assert verdict.best_key == "n/a"
    assert verdict.candidates == {}


def test_pure_rotation_is_refused_rather_than_guessed() -> None:
    """No translation hypothesis pairs a rotated field -> ``unreliable``.

    This is the class card 48 measured at 11/139 (long baselines): the honest
    answer is "refuse the frame", not the best-fitting wrong shift.
    """
    import cv2

    base = _scene(seed=21, n_stars=80)
    matrix = cv2.getRotationMatrix2D((256, 256), 5.0, 1.0)
    rotated = cv2.warpAffine(base, matrix, (512, 512), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
    ref = cfa.grbg_green_superpixels(base)
    mov = cfa.grbg_green_superpixels(rotated)
    verdict = support.arbitrate(ref, mov, 0.0, 0.0)
    assert verdict.state == "unreliable"


@pytest.mark.parametrize("tol", [1.0, 2.0, 3.0])
def test_verdict_is_invariant_to_the_matching_tolerance(tol: float) -> None:
    """Card 48 §5.3: detection must not depend on tuning ``tol``."""
    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    params = SupportGateParams(tol_px=tol)
    verdict = support.arbitrate(ref, mov, 0.0, 0.0, params=params)
    assert verdict.state == "override"


def test_warn_mode_measures_without_moving_pixels() -> None:
    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    est = cfa.estimate_translation_hierarchical(ref, mov)
    gated, verdict = gate_estimate(ref, mov, est, mode="warn")
    assert verdict.state == "ok"                     # would have overridden...
    assert gated.dx == est.dx and gated.dy == est.dy  # ...but changed nothing
    assert gated.reg_state == "ok"


def test_gate_estimate_rewrites_source_map_in_full_resolution_units() -> None:
    """The override must scale like every other translation branch (audit B-P1)."""
    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    est = cfa.estimate_translation_hierarchical(ref, mov)
    gated, verdict = gate_estimate(ref, mov, est, scale=2.0)
    assert verdict.state == "override"
    assert gated.dx == pytest.approx(gated.source_map[0][2] / 2.0)
    assert gated.dy == pytest.approx(gated.source_map[1][2] / 2.0)
    assert gated.support >= 0.9
    assert gated.reg_state == "override"
    assert gated.method == est.method                 # telemetry contract unchanged


def test_gate_off_is_loud_once(monkeypatch, capsys) -> None:
    monkeypatch.setenv(support.MODE_ENV, "off")
    monkeypatch.setattr(support, "_OFF_NOTICED", False)
    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    est = cfa.estimate_translation_hierarchical(ref, mov)
    tally: dict[str, int] = {}
    gated, verdict = support.gate_translation_estimate(
        ref, mov, est, scale=2.0, name="x.fit", tally=tally)
    again, _ = support.gate_translation_estimate(
        ref, mov, est, scale=2.0, name="y.fit", tally=tally)
    out = capsys.readouterr().err
    assert verdict is None and gated is est            # untouched
    assert out.count("star-support registration gate DISABLED") == 1
    assert tally == {}
    assert again is est


def test_cull_keeps_reference_and_drops_only_unreliable() -> None:
    def est(state: str, dx: float = 0.0) -> cfa.RegistrationEstimate:
        return cfa.RegistrationEstimate(
            source_map=((1.0, 0.0, dx), (0.0, 1.0, 0.0)), response=1.0,
            method="PHASE_HIER", dx=dx, dy=0.0, support=0.0, reg_state=state)

    paths = [f"f{i}.fit" for i in range(5)]
    estimates = [est("unmeasured"), est("ok", 1.0), est("unreliable"),
                 est("override", 4.5), est("ok", 2.0)]
    tally: dict[str, int] = {}
    kept = _cull_unsupported_frames(paths, estimates, tally)
    assert [e.reg_state for e in kept] == ["unmeasured", "ok", "override", "ok"]
    assert paths == ["f0.fit", "f1.fit", "f3.fit", "f4.fit"]   # reference survives
    assert tally["culled"] == 1


def test_cull_refuses_when_nothing_can_be_placed() -> None:
    def est(state: str) -> cfa.RegistrationEstimate:
        return cfa.RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), response=1.0,
            method="PHASE_HIER", dx=0.0, dy=0.0, support=0.0, reg_state=state)

    paths = ["f0.fit", "f1.fit", "f2.fit"]
    estimates = [est("unmeasured"), est("unreliable"), est("unreliable")]
    with pytest.raises(StackError, match="star-support registration gate refused"):
        _cull_unsupported_frames(paths, estimates, {})


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------
def _write_frames(tmp_path, frames) -> list:
    paths = []
    for index, mosaic in enumerate(frames):
        path = tmp_path / f"f{index}.fit"
        hdu = fits.PrimaryHDU(data=np.asarray(mosaic, np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(path, overwrite=True)
        paths.append(path)
    return paths


def _stack(tmp_path, monkeypatch, gate: str):
    monkeypatch.setenv(support.MODE_ENV, gate)
    monkeypatch.setenv("ASTROSTACK_REG_DEVICE", "cpu")
    output = tmp_path / f"stack_{gate}.fits"
    assert main([
        "stack", str(tmp_path / "frames"), str(output), "--engine", "tiled",
        "--register", "--registration-model", "translation", "--combine", "mean",
        "--overwrite",
    ]) == 0
    with fits.open(output, memmap=False) as hdus:
        header = hdus[0].header
        data = np.asarray(hdus[0].data, np.float32)
    return header, star_integrity.measure_star_integrity(np.moveaxis(data, 0, -1))


def test_gate_protects_stars_end_to_end(tmp_path, monkeypatch, capsys) -> None:
    """Same pixels, gate on vs off: the difference is measured, not asserted."""
    fpn = _fpn()
    dy_dx = [(0.0, 0.0), (18.0, -9.0), (-12.0, 25.0), (30.0, 12.0)]
    frames = [_scene(seed=11, pattern=fpn, dy=dy, dx=dx) for dy, dx in dy_dx]
    capsys.readouterr()
    (tmp_path / "frames").mkdir()
    _write_frames(tmp_path / "frames", frames)
    # The "gate disabled" notice is printed once per process by design, so the
    # latch is cleared here rather than weakened in production.
    monkeypatch.setattr(support, "_OFF_NOTICED", False)

    header_off, integrity_off = _stack(tmp_path, monkeypatch, "off")
    header_on, integrity_on = _stack(tmp_path, monkeypatch, "enforce")
    err = capsys.readouterr().err

    assert "DISABLED" in err
    assert "registration star-support gate (card 48): override=3" in err
    assert header_off["REGMETH"] == "PHASE"
    assert header_on["REGMETH"] == "PHASE+SUPPORT"
    assert any("state=override" in line for line in header_on["HISTORY"])
    assert not any("state=" in line for line in header_off["HISTORY"])
    # The proof: stars survive only with the gate.
    assert integrity_on.ok and integrity_on.n_peaks > 0
    assert integrity_on.n_peaks > 5 * max(integrity_off.n_peaks, 1)
    assert integrity_on.peak_sky_ratio > integrity_off.peak_sky_ratio


def test_registration_cache_roundtrip_preserves_gate_provenance(tmp_path) -> None:
    from astrostack import fits_stack

    estimate = cfa.RegistrationEstimate(
        source_map=((1.0, 0.0, -9.16), (0.0, 1.0, 18.0)), response=203.5,
        method="PHASE_HIER", dx=-4.58, dy=9.0, support=0.96, reg_state="override")
    path = tmp_path / "registration.json"
    fits_stack._write_registration_cache(
        path, config_hash="abc", shape=(512, 512), estimates=[estimate])
    loaded = fits_stack._load_registration_cache(path, config_hash="abc", n_frames=1)
    assert loaded is not None and len(loaded) == 1
    assert loaded[0].reg_state == "override"
    assert loaded[0].support == pytest.approx(0.96)

    # ``support: null`` (gate never ran on that frame) must survive as NaN.
    # A silent 0.0 would read back as "gate says this shift pairs no stars".
    unmeasured = cfa.RegistrationEstimate(
        source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), response=1.0,
        method="IDENTITY", dx=0.0, dy=0.0)
    fits_stack._write_registration_cache(
        path, config_hash="abc", shape=(512, 512),
        estimates=[estimate, unmeasured])
    loaded = fits_stack._load_registration_cache(path, config_hash="abc", n_frames=2)
    assert loaded is not None, "null support must not invalidate the cache"
    assert np.isnan(loaded[1].support)
    assert loaded[1].reg_state == "unmeasured"


# --------------------------------------------------------------------------
# the other engines must not be able to bypass the gate silently
# --------------------------------------------------------------------------
def _write_mosaics(dir_path, mosaics) -> list:
    paths = []
    for index, mosaic in enumerate(mosaics):
        path = dir_path / f"f{index}.fit"
        hdu = fits.PrimaryHDU(data=np.asarray(mosaic, np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(path, overwrite=True)
        paths.append(path)
    return paths


def test_drizzle_v2_prepass_uses_the_same_gate(tmp_path) -> None:
    """``--drizzle-engine v2`` shares the arbitration, in superpixel units."""
    from astrostack.stacking.drizzle_v2_stack import _estimate_registrations

    fpn = _fpn()
    paths = _write_mosaics(tmp_path, [
        _scene(seed=11, pattern=fpn),
        _scene(seed=11, pattern=fpn, dy=COLLAPSE_TRUTH[0], dx=COLLAPSE_TRUTH[1]),
    ])
    estimates, used = _estimate_registrations(list(paths), model="translation",
                                              min_quality=0.0)
    assert used == "translation"
    gate = estimates[1]
    assert gate.reg_state == "override"
    # drizzle reports full-resolution sensor pixels (x2 superpixel shift).
    assert gate.dx == pytest.approx(COLLAPSE_TRUTH[1], abs=1.5)
    assert gate.dy == pytest.approx(COLLAPSE_TRUTH[0], abs=1.5)
    assert gate.support >= 0.9


def test_drizzle_v2_prepass_refuses_unplaceable_frames(tmp_path) -> None:
    """Rotation-only session -> the pre-pass stops instead of stacking (0,0)."""
    import cv2

    from astrostack.stacking.drizzle_v2_stack import _estimate_registrations

    base = _scene(seed=21, n_stars=80)
    matrix = cv2.getRotationMatrix2D((256, 256), 5.0, 1.0)
    rotated = cv2.warpAffine(base, matrix, (512, 512), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
    paths = _write_mosaics(tmp_path, [base, rotated])
    with pytest.raises(StackError, match="registration gate"):
        _estimate_registrations(list(paths), model="translation", min_quality=0.0)


def test_fused_gate_notice_is_loud_only_when_it_adds_something(capsys, monkeypatch) -> None:
    """Card 49 replaced the "not applied" notice with a gate that runs."""
    from astrostack.stacking.fused_gpu import fused_gate_notice

    monkeypatch.delenv(support.MODE_ENV, raising=False)
    assert fused_gate_notice("translation", replayed=False) == "enforce"
    assert capsys.readouterr().err == ""          # the normal case needs no sermon
    assert fused_gate_notice("translation", replayed=True) == "replayed"
    assert fused_gate_notice("star", replayed=False) == "skipped"
    assert capsys.readouterr().err == ""

    monkeypatch.setenv(support.MODE_ENV, "off")
    assert fused_gate_notice("translation", replayed=False) == "off"
    text = capsys.readouterr().err
    assert "UNARBITRATED" in text and "card 48" in text

    monkeypatch.setenv(support.MODE_ENV, "warn")
    assert fused_gate_notice("translation", replayed=False) == "warn"
    assert "warn mode" in capsys.readouterr().err


def test_fused_gate_stamp_claims_only_what_happened() -> None:
    from astrostack.stacking.fused_gpu import fused_gate_stamp

    assert fused_gate_stamp("enforce", replayed=True, tally={}) == "REPLAYED"
    assert fused_gate_stamp("skipped", replayed=False, tally={}) == "NOT_APPLIED"
    assert fused_gate_stamp("off", replayed=False, tally={}) == "OFF"
    assert fused_gate_stamp("enforce", replayed=False, tally={}) == "NOT_APPLIED"
    assert fused_gate_stamp(
        "enforce", replayed=False, tally={"scored": 9}) == "PROBE"
    assert fused_gate_stamp(
        "enforce", replayed=False,
        tally={"scored": 9, "escalated": 1}) == "PROBE+SUPPORT"


# --------------------------------------------------------------------------
# card 49 — stage 1: the block-mean probe
# --------------------------------------------------------------------------
def test_blockmean_probe_matches_the_documented_block_means() -> None:
    """``probe[y,x] = mean(plane[y*s:(y+1)*s, x*s:(x+1)*s])``, edges dropped."""
    plane = np.arange(24, dtype=np.float32).reshape(4, 6)
    got = support.blockmean_probe(plane, 2)
    np.testing.assert_allclose(got, [[3.5, 5.5, 7.5], [15.5, 17.5, 19.5]])
    assert got.dtype == np.float32 and got.shape == (2, 3)
    # a trailing partial block is dropped, never averaged short (card 49 §5)
    assert support.blockmean_probe(np.zeros((5, 7), np.float32), 2).shape == (2, 3)
    # batches reduce over the last two axes, which is how the device calls it
    batch = np.stack([plane, plane * 2.0])
    np.testing.assert_allclose(support.blockmean_probe(batch, 2)[1],
                               support.blockmean_probe(plane, 2) * 2.0)
    assert support.blockmean_probe(plane, 1) is plane        # identity, no copy
    with pytest.raises(ValueError):
        support.blockmean_probe(plane, 0)
    with pytest.raises(ValueError):
        support.blockmean_probe(np.zeros((3, 3), np.float32), 4)


def test_probe_decides_the_collapse_and_passes_the_healthy_field() -> None:
    """Q1 of card 49, on the synthetic vector the whole gate was built from."""
    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    est = cfa.estimate_translation_hierarchical(ref, mov)
    verdict = support.probe_gate(support.blockmean_probe(ref, support.PROBE_SCALE),
                                 support.blockmean_probe(mov, support.PROBE_SCALE),
                                 est.dx, est.dy)
    assert verdict.state != "ok", (
        "the probe stopped seeing the collapse card 49 measured (12x margin "
        "on 77 real pairs) — do not lower the probe resolution further")

    clean_ref, clean_mov = _planes(*COLLAPSE_TRUTH)
    clean_est = cfa.estimate_translation_hierarchical(clean_ref, clean_mov)
    healthy = support.probe_gate(
        support.blockmean_probe(clean_ref, support.PROBE_SCALE),
        support.blockmean_probe(clean_mov, support.PROBE_SCALE),
        clean_est.dx, clean_est.dy)
    assert healthy.state == "ok" and healthy.support >= SupportGateParams().s_min


def _fused_gate_state(ref_plane: np.ndarray, *, calls: list) -> dict:
    return {
        "ready": True,
        "scale": support.PROBE_SCALE,
        "mode": "enforce",
        "ref_probe": support.blockmean_probe(ref_plane, support.PROBE_SCALE),
        "ref_plane": None,
        "prime_full": lambda: calls.append("full") or ref_plane,
    }


def test_fused_escalation_reproduces_the_native_answer_exactly() -> None:
    """Engine parity is the contract: the probe may decide, never answer.

    The escalated shift must be bit-for-bit what the tiled route's gate produces
    on the same planes, otherwise ``--engine fused`` and ``--engine tiled``
    would stack different pixels from the same frames (doctrine #7).
    """
    from astrostack.cfa import RegistrationEstimate
    from astrostack.stacking.fused_gpu import _gate_fused_shifts

    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    est = cfa.estimate_translation_hierarchical(ref, mov)
    calls: list = []
    lum = np.stack([ref, mov])
    shifts = [(0.0, 0.0), (est.dx, est.dy)]
    tally: dict = {}
    gated = _gate_fused_shifts(np, lum, shifts,
                              gate=_fused_gate_state(ref, calls=calls), tally=tally,
                              start=0, names=["ref.fit", "mov.fit"])

    reference_est, native_verdict = support.gate_translation_estimate(
        ref, mov,
        RegistrationEstimate(((1.0, 0.0, est.dx * 2.0), (0.0, 1.0, est.dy * 2.0)),
                             float("nan"), "PHASE", est.dx, est.dy),
        scale=2.0, name="mov.fit", tally={})
    assert gated[0] == shifts[0]                  # reference untouched
    assert gated[1] == (reference_est.dx, reference_est.dy)   # exact, not approximate
    assert native_verdict.state == "override"
    truth = (COLLAPSE_TRUTH[1] / 2.0, COLLAPSE_TRUTH[0] / 2.0)
    assert abs(gated[1][0] - truth[0]) <= 0.5 and abs(gated[1][1] - truth[1]) <= 0.5
    assert tally["escalated"] == 1 and tally["scored"] == 1
    assert tally.get("probe_ok", 0) == 0 and tally["probe_override"] == 1
    assert tally["frames"] == [(1, pytest.approx(0.957, abs=1e-3), "override")]
    assert calls == ["full"]                      # full plane fetched once, on demand
    assert tally["bytes"] > ref.size * 4          # probe + escalation accounted


def test_healthy_fused_frame_never_downloads_a_full_plane() -> None:
    """The whole economics of card 49, pinned: stage 1 alone on a good field."""
    from astrostack.stacking.fused_gpu import _gate_fused_shifts

    ref, mov = _planes(*COLLAPSE_TRUTH)
    est = cfa.estimate_translation_hierarchical(ref, mov)

    def never():
        raise AssertionError("stage 2 ran on a healthy field")

    gate = _fused_gate_state(ref, calls=[])
    gate["prime_full"] = never
    tally: dict = {}
    out = _gate_fused_shifts(np, np.stack([ref, mov]), [(0.0, 0.0), (est.dx, est.dy)],
                            gate=gate, tally=tally, start=0,
                            names=["ref.fit", "mov.fit"])
    assert out == [(0.0, 0.0), (est.dx, est.dy)]  # device answer stands
    assert tally.get("escalated", 0) == 0 and tally["probe_ok"] == 1


def test_fused_route_refuses_an_unplaceable_frame_loudly() -> None:
    """``unreliable`` on the fused route raises; culling would desync its path list."""
    import cv2

    from astrostack.stacking.fused_gpu import _gate_fused_shifts

    base = _scene(seed=21, n_stars=80)
    rotated = cv2.warpAffine(
        base, cv2.getRotationMatrix2D((256, 256), 5.0, 1.0), (512, 512),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    ref = cfa.grbg_green_superpixels(base)
    mov = cfa.grbg_green_superpixels(rotated)
    calls: list = []
    with pytest.raises(StackError, match="registration gate"):
        _gate_fused_shifts(np, np.stack([ref, mov]), [(0.0, 0.0), (0.0, 0.0)],
                          gate=_fused_gate_state(ref, calls=calls), tally={},
                          start=0, names=["ref.fit", "mov.fit"])


def _star_plane(dy=0.0, dx=0.0, *, seed=5, n=14, size=128):
    """A small green-style plane of isolated Gaussians moved by (dy, dx)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    plane = np.full((size, size), 900.0, dtype=np.float32)
    for _ in range(n):
        y = rng.uniform(12.0, size - 12.0) + dy
        x = rng.uniform(12.0, size - 12.0) + dx
        amp = rng.uniform(1500.0, 6000.0)
        plane = plane + (amp * np.exp(
            -((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.3 ** 2))).astype(np.float32)
    return plane + rng.normal(0.0, 6.0, plane.shape).astype(np.float32)


def test_full_resolution_params_keep_the_matching_radius_physical() -> None:
    """tol is stated on the superpixel plane; full-res callers must double it."""
    base = SupportGateParams()
    full = support.full_resolution_params()
    assert full.tol_px == base.tol_px * support.FULL_RES_PER_SUPERPIXEL == 4.0
    assert support.full_resolution_params(tol_px=1.0).tol_px == 1.0


def test_veto_scores_the_good_shift_and_refuses_the_collapse() -> None:
    """AP-1/S24: same formula and thresholds as ``arbitrate``, minus the repair."""
    ref = _star_plane()
    mov = _star_plane(dy=6.0, dx=-9.0)
    ok = support.measure_translation_support(ref, mov, -9.0, 6.0)
    bad = support.measure_translation_support(ref, mov, 0.0, 0.0)

    assert ok.state == "ok" and ok.support >= SupportGateParams().s_min
    assert bad.state == "unreliable" and bad.support < SupportGateParams().s_min
    assert bad.support <= ok.support / 4.0          # the classes stay far apart
    # a veto never invents a replacement: this engine warps with the shift it got
    assert bad.best is None and bad.candidates == {} and bad.shift is None


def test_veto_declares_itself_blind_on_a_star_poor_field() -> None:
    blank = np.full((96, 96), 800.0, np.float32)
    verdict = support.measure_translation_support(blank, blank, 0.0, 0.0)
    assert verdict.state == "unmeasured" and verdict.best_key == "n/a"


def test_veto_honours_warn_and_off_without_blocking(monkeypatch) -> None:
    ref, mov = _star_plane(), _star_plane(dy=6.0, dx=-9.0)
    monkeypatch.setenv(support.MODE_ENV, "warn")
    assert support.measure_translation_support(ref, mov, 0.0, 0.0).state == "ok"
    monkeypatch.setenv(support.MODE_ENV, "off")
    assert support.measure_translation_support(ref, mov, 0.0, 0.0).state == "unmeasured"


def test_autopilot_refuses_a_phase_shift_that_pairs_no_stars(monkeypatch) -> None:
    """The RAM pipeline warps with the shift it is handed, so a last-resort
    phase answer that pairs no stars must cost the **frame**, never the master.

    The star rung is deliberately not exercised here: it carries its own
    inlier/residual consensus gate, while the phase-correlation rung is exactly
    the class card 48 measured collapsing onto the fixed-pattern peak.  The
    veto keys on that *rung* (``metadata["pc"]`` / ``method == "dft"``), not on
    ``transform_matrix is None`` -- the PC rung does return a matrix (a pure
    translation), and keying on None made the veto dead code once already.
    """
    from types import SimpleNamespace

    from astrostack import registration as registration_mod
    from astrostack.integration.pipeline import (
        IntegratedPipeline,
        ProcessingConfig,
        RegistrationMethod,
    )

    ref = _star_plane()
    mov = _star_plane(dy=6.0, dx=-9.0)

    def fake(translation):
        def _register(reference, moving, **kwargs):
            dx, dy = translation
            return SimpleNamespace(
                translation=translation, confidence=0.40,
                # production shape of the PC rung's answer (registration/
                # pipeline.py:760): a pure-translation matrix, NOT None.  An
                # earlier version of this fake returned None and the veto then
                # silently never ran -- the test, not the code, was the lie.
                transform_matrix=np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]]),
                method="dft", correlation_peak=2.0,
                metadata={"pc": True, "reason": "forced"},
                registered_image=moving)
        return _register

    pipe = IntegratedPipeline(ProcessingConfig(
        registration_method=RegistrationMethod.DFT))

    monkeypatch.setattr(registration_mod, "register_images", fake((0.0, 0.0)))
    with pytest.raises(ValueError, match="star support"):
        pipe._estimate_shift(ref, mov, False)

    monkeypatch.setattr(registration_mod, "register_images", fake((-9.0, 6.0)))
    shift, matrix, verdict = pipe._estimate_shift(ref, mov, False)
    assert shift == (-9.0, 6.0)
    assert matrix is not None                      # the PC matrix is kept as-is
    assert verdict.state == "ok" and verdict.support >= 0.9

    # a star-rung answer (matrix present) is NOT re-arbitrated by translation
    def fake_matrix(reference, moving, **kwargs):
        return SimpleNamespace(
            translation=(-9.0, 6.0), confidence=0.9,
            transform_matrix=np.array([[1.0, 0.0, -9.0], [0.0, 1.0, 6.0]]),
            method="star", correlation_peak=5.0, metadata={"n_inliers": 14,
                                                          "median_residual_px": 0.2},
            registered_image=moving)
    monkeypatch.setattr(registration_mod, "register_images", fake_matrix)
    _shift, _matrix, verdict = pipe._estimate_shift(ref, mov, False)
    assert verdict is None


def test_star_poor_autopilot_frame_is_accepted_loudly_not_silently(monkeypatch) -> None:
    """Blind != verified: the pipeline must record the abstention, not hide it."""
    from types import SimpleNamespace

    from astrostack import registration as registration_mod
    from astrostack.integration.pipeline import (
        IntegratedPipeline,
        ProcessingConfig,
        RegistrationMethod,
    )

    blank = np.full((96, 96), 800.0, np.float32)

    def _register(reference, moving, **kwargs):
        return SimpleNamespace(translation=(0.0, 0.0), confidence=0.30,
                               transform_matrix=np.array([[1.0, 0.0, 0.0],
                                                          [0.0, 1.0, 0.0]]),
                               method="dft", correlation_peak=1.0,
                               metadata={"pc": True, "reason": "forced"},
                               registered_image=moving)

    monkeypatch.setattr(registration_mod, "register_images", _register)
    pipe = IntegratedPipeline(ProcessingConfig(
        registration_method=RegistrationMethod.DFT))
    shift, matrix, verdict = pipe._estimate_shift(blank, blank, False)
    assert shift == (0.0, 0.0) and verdict.state == "unmeasured"
    assert any("UNVERIFIED" in note for note in pipe._fallback_reasons)


@pytest.mark.parametrize("scale", [2, 4])
def test_probe_reduction_matches_between_numpy_and_cupy(scale: int) -> None:
    """Card 49 §8.5: the device must produce the plane the host would have."""
    cupy = pytest.importorskip("cupy")
    ref, mov = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    for plane in (ref, mov):
        host = support.blockmean_probe(plane, scale)
        device = support.blockmean_probe(cupy.asarray(plane), scale)
        np.testing.assert_allclose(cupy.asnumpy(device), host, rtol=1e-6, atol=1e-6)


def test_as_host_refuses_to_let_numpy_touch_a_device_array() -> None:
    """S23-class guard, pinned on the CPU path (no CUDA needed to prove it).

    Doctrine #10 puts the CPU reference first, so the fused gate must be
    verifiable without a free GPU -- which only works if its download step cannot
    quietly become "NumPy tries to convert a device array" (the bug that killed
    every tiled-GPU stack in S23).
    """
    from astrostack.stacking.fused_gpu import _as_host

    host = np.zeros((4, 4), np.float32)
    assert _as_host(np, host) is host        # numpy module: already host memory

    calls: list = []

    class Cupyish:
        """A backend module that can download."""

        __name__ = "cupyish"

        @staticmethod
        def asnumpy(array):
            calls.append(array)
            return np.asarray(array)

    payload = np.ones((2, 2), np.float32)
    assert isinstance(_as_host(Cupyish, payload), np.ndarray)
    assert calls == [payload]                # the download hook is what ran

    class OpaqueDeviceArray:
        """Not host memory, and the module offers no way down: must be refused."""

    with pytest.raises(TypeError, match="refusing to hand a device array"):
        _as_host(np, OpaqueDeviceArray())


def test_star_phase_fallback_is_gated_and_culled(tmp_path, monkeypatch) -> None:
    """When model='star' falls back to PHASE_FALLBACK, the fallback MUST go
    through _support_gate_translation + _cull_unsupported_frames — otherwise
    spurious (0,0) or huge off-target shifts (+443,-659) leak into the stack."""
    from astropy.io import fits

    import astrostack.cfa as cfa_mod
    import astrostack.fits_stack as fs_mod
    import astrostack.registration.pipeline as reg_pipe

    ref, mov_good = _planes(*COLLAPSE_TRUTH, pattern=_fpn())
    # Frame 1: real stars at (dy=12, dx=16) on an FPN where phase collapses to (0,0),
    # OR let phase return a bogus far shift; gate must override back to ~(16, 12).
    # Frame 2: shuffled noise / shifted beyond any recovery -> must be culled.
    rng = np.random.default_rng(7)
    mov_bad = np.full_like(ref, 100.0)
    # Give mov_bad >=6 centroids at unrelated coordinates so gate marks it unreliable.
    for sy, sx in ((25, 25), (25, 105), (50, 70), (75, 30), (95, 95), (105, 55), (110, 15)):
        ys = np.arange(max(0, sy - 3), min(ref.shape[0], sy + 4))[:, None]
        xs = np.arange(max(0, sx - 3), min(ref.shape[1], sx + 4))[None, :]
        mov_bad[ys, xs] += 8000.0 * np.exp(-((ys - sy) ** 2 + (xs - sx) ** 2) / 3.0)
    mov_bad += rng.normal(0.0, 2.0, size=mov_bad.shape).astype(np.float32)

    # Expand 2D superpixels back into GRBG Bayer mosaics cleanly (2x2 green sites).
    def _to_cfa(plane):
        out = np.broadcast_to(plane[:, None, :, None],
                              (plane.shape[0], 2, plane.shape[1], 2))
        return out.reshape(plane.shape[0] * 2, plane.shape[1] * 2).astype(np.float32)

    paths = []
    for i, p in enumerate((ref, mov_good, mov_bad)):
        fp = tmp_path / f"f{i}.fit"
        hdu = fits.PrimaryHDU(_to_cfa(p))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(fp, overwrite=True)
        paths.append(fp)

    # Force model='star' to fail and drop to PHASE_FALLBACK with bogus shift (44, -66).
    monkeypatch.setattr(
        reg_pipe, "register_images",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("synthetic star failure")),
    )
    monkeypatch.setattr(
        cfa_mod, "estimate_translation_hierarchical",
        lambda r, m: fs_mod.RegistrationEstimate(
            source_map=((1.0, 0.0, 88.0), (0.0, 1.0, -132.0)),
            response=150.0, method="PHASE_HIER", dx=44.0, dy=-66.0,
        ),
    )

    cfa_patterns = {p: "GRBG" for p in paths}
    telemetry = []
    estimates = fs_mod._estimate_registrations(
        paths, paths and (ref.shape[0] * 2, ref.shape[1] * 2),
        rgb_input=False, model="star",
        saturation_limits={}, cfa_patterns=cfa_patterns,
        workers=1, use_gpu=False, on_telemetry=telemetry.append,
    )
    # mov_bad must be culled cleanly (only ref + mov_good remain); mov_good must be overridden near truth.
    # COLLAPSE_TRUTH is in full-res mosaic px (dy, dx); estimates[1].dx/dy are in superpixel (1/2) units.
    assert len(paths) == 2 and paths[1].name == "f1.fit"
    assert len(estimates) == 2
    assert estimates[1].reg_state == "override"
    assert abs(estimates[1].dx - COLLAPSE_TRUTH[1] / 2.0) <= 1.0
    assert abs(estimates[1].dy - COLLAPSE_TRUTH[0] / 2.0) <= 1.0
    assert telemetry and telemetry[-1]["unreliable"] == 1 and telemetry[-1]["culled"] == 1


def test_star_affine_not_discarded_by_collapsed_zero_lag_phase(tmp_path, monkeypatch) -> None:
    """M87 regression: when raw phase collapses to (0,0), star affine is checked against gated phase."""
    from types import SimpleNamespace
    from astropy.io import fits

    from astrostack import cfa as cfa_mod
    from astrostack import fits_stack as fs_mod
    from astrostack.registration import pipeline as reg_pipe

    ref, mov = _planes(*COLLAPSE_TRUTH)

    def _to_cfa(plane: np.ndarray) -> np.ndarray:
        out = np.broadcast_to(plane[:, None, :, None], (plane.shape[0], 2, plane.shape[1], 2))
        return out.reshape(plane.shape[0] * 2, plane.shape[1] * 2).astype(np.float32)

    paths = []
    for i, p in enumerate((ref, mov)):
        fp = tmp_path / f"f{i}.fit"
        hdu = fits.PrimaryHDU(_to_cfa(p))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(fp, overwrite=True)
        paths.append(fp)

    # Simulate M87 case: 3x3 correction matrix mov->ref inverted by correction_matrix_to_source_map
    # gives source_map shift (COLLAPSE_TRUTH[1], COLLAPSE_TRUTH[0]) in mosaic px,
    # low pair count so it hits the `else:` phase check while raw phase collapsed to (0,0).
    M_corr = np.array(
        [
            [1.0, 0.0, -COLLAPSE_TRUTH[1] / 2.0],
            [0.0, 1.0, -COLLAPSE_TRUTH[0] / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    monkeypatch.setattr(
        reg_pipe, "register_images",
        lambda *a, **k: SimpleNamespace(transform_matrix=M_corr, confidence=0.75),
    )
    monkeypatch.setattr(reg_pipe, "affine_star_support", lambda *a, **k: (3, 0.15))
    monkeypatch.setattr(
        cfa_mod, "estimate_translation_hierarchical",
        lambda r, m: fs_mod.RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=1.0, method="PHASE_HIER", dx=0.0, dy=0.0,
        ),
    )

    cfa_patterns = {p: "GRBG" for p in paths}
    estimates = fs_mod._estimate_registrations(
        paths, (ref.shape[0] * 2, ref.shape[1] * 2),
        rgb_input=False, model="star",
        saturation_limits={}, cfa_patterns=cfa_patterns,
        workers=1, use_gpu=False,
    )
    assert len(paths) == 2 and len(estimates) == 2
    assert estimates[1].method == "STAR"
    assert abs(estimates[1].dx - COLLAPSE_TRUTH[1] / 2.0) <= 1.0
    assert abs(estimates[1].dy - COLLAPSE_TRUTH[0] / 2.0) <= 1.0


