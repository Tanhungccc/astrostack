"""E25 dawn-ramp auto-exclusion gates (card 41 PR3, adjudication ruling 3).

Pins the E25 gate end-to-end on the frozen synthetic fixture
(``tests/synth/frames.py::write_ramp_lights``): 30 canary-truth frames at a
stable 1300 ADU sky, frames 24-29 ramping the background linearly to 35000
ADU with the stars unchanged (digest 16's dawn signature).  Adjudication §3
is non-negotiable and encoded as code: auto-exclusion must PASS E25 and a
warn-only implementation must FAIL (T4).

Gates (card 41 §B.4):
- T1  auto-exclusion fires on EXACTLY the 6 ramp frames; rules + telemetry
       + header cards record it (NEXCL/EXCLPOL/EXCLUDED HISTORY, NSTACK 24).
- T2  gated stack background within +/-2% of the 1300 ADU truth, no
       row/column tilt > 2%, and equal to the 24-stable-frames stack.
- T3  canary star flux preserved within +/-2% (exact-int arm: per-star
       aperture photometry is SNR-limited to aggregates on the noisy arm).
- T4  warn-only (``auto_exclude=False``) stack shows the drift (bg > 2% off)
       — the proof that warn-only fails E25 by design.
- T5  no-ramp series -> 0 exclusions (false-positive guard).
- T6  reference-frame selection excludes gated frames: a ramp frame sorted
       FIRST on disk never becomes the registration reference.
- T7  degenerate all-ramp set -> typed StackError (unit + end-to-end).
- T8  ``--stats-only`` is read-only: full per-frame table, one telemetry
       line, no output FITS, input bytes untouched.

Policy unit tests pin the frozen thresholds, the one-pass clipped-median
formula, rule precedence, the keep-override semantics, and the two parity
contracts that make the B.1 dedup sound: the gate's per-channel stats are
bit-identical to ``_estimate_frame_normalization`` (so normalize consumes
the cache instead of a second full read), and a gate+normalize stack is
byte-identical to a direct normalize stack of the kept frames.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import astrostack.fits_stack as fits_stack_module
from astrostack.errors import StackError
from astrostack.fits_stack import (
    _estimate_frame_normalization,
    stack_fits,
)
from astrostack.quality.auto_exclusion import (
    ExclusionPolicy,
    FrameStat,
    clipped_median,
    collect_ramp_stats,
    decide_exclusions,
    rolling_window_rho,
)
from tests.synth import frames as fx

SHAPE = (512, 512)
N_FRAMES = 30
RAMP_START = 24  # frames 24-29 ramp (card 41 §B.4)
SKY_END = 35000.0  # 1.3k -> 35k ramp (digest 16 tail signature)
SKY_TOL = 0.02  # E25: stacked sky within +/-2%
FLUX_TOL = 0.02  # T3: canary flux within +/-2%
TILT_TOL = 0.02  # T2: no row/column background tilt > 2%
APERTURE_R = 8.0


def run_stack(
    lights: list[Path],
    output: Path,
    *,
    auto_exclude: bool = True,
    keep_ramp_frames: bool = False,
    register_grbg: bool = False,
    normalize: str = "none",
    combine: str = "mean",
    allow_method_fallback: bool = False,
) -> Path:
    """Invoke the out-of-core stack with the deterministic pinned config."""
    stack_fits(
        lights,
        output,
        device="cpu",
        workers=1,
        tile_mb=16,
        bias_path=None,
        dark_path=None,
        flat_path=None,
        dark_bias_subtracted=False,
        register_grbg=register_grbg,
        cfa_pattern=None,
        registration_model="translation",
        combine=combine,
        reject_saturated=False,
        warm_fraction=0.0,
        cfa_split=False,
        normalize=normalize,
        auto_weight=False,
        allow_method_fallback=allow_method_fallback,
        rejection_map=None,
        drizzle=False,
        overwrite=True,
        resume=False,
        virtual_dither=False,
        auto_exclude=auto_exclude,
        keep_ramp_frames=keep_ramp_frames,
    )
    return output


def read_stack(path: Path) -> np.ndarray:
    return np.asarray(fits.getdata(path), dtype=np.float32)


def read_telemetry(output: Path) -> list[dict]:
    log = output.parent / ".astrostack-telemetry.jsonl"
    return [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def gate_events(output: Path, *, stats_only: bool | None = None) -> list[dict]:
    events = [
        event
        for event in read_telemetry(output)
        if event.get("event") == "frames_auto_excluded"
        and (stats_only is None or bool(event.get("stats_only")) is stats_only)
    ]
    return events


def history_lines(header: fits.Header) -> list[str]:
    return list(header.get("HISTORY", []))


def sky_tilts(stack: np.ndarray, truth: dict) -> tuple[float, float]:
    """(row, column) background tilt: (max-min)/median over sky-mask rows."""
    mask = fx.sky_mask(stack.shape[-2:], truth)
    median = float(np.median(stack[mask]))
    rows = [
        float(np.median(stack[row][mask[row]]))
        for row in range(stack.shape[0])
        if mask[row].any()
    ]
    cols = [
        float(np.median(stack[:, col][mask[:, col]]))
        for col in range(stack.shape[1])
        if mask[:, col].any()
    ]
    return (max(rows) - min(rows)) / median, (max(cols) - min(cols)) / median


# ---------------------------------------------------------------------------
# Module fixtures (deterministic; one write per series)
# ---------------------------------------------------------------------------
#
# WHY exact-int (noise-free) as the primary E25 arm: the frozen R2 rule
# evaluates ONE trailing 12-frame window, and the fixture's 6-frame tail
# leaves 6 stable frames inside it.  On noisy frames those 6 hold ranks in
# random order, capping Spearman rho at ~0.888 for the module seed
# (measured: rho=0.8881 < 0.9 -> R2 silent -> only the 4 R1 frames go) —
# the "exactly 6" assertion would be a seed lottery.  On exact-int frames
# the stable medians tie, scipy's average-rank handling gives rho=0.9368
# (p=7.1e-06) and R2 fires deterministically — the same all-ramp-window
# behavior the rule exhibits on the real M45 tail (38 ramp frames fill the
# whole window).  The noisy arm is pinned separately below as MEASURED
# evidence of the frozen rule's boundary (no retuning).

@pytest.fixture(scope="module")
def ramp_truth() -> dict:
    truth = fx.canary_truth()
    return {**truth, "sky_level": 1300.0}


@pytest.fixture(scope="module")
def ramp_paths(tmp_path_factory, ramp_truth: dict) -> list[Path]:
    """Primary E25 fixture (card 41 §B.4): 30 exact-int canary frames,
    frames 24-29 ramping 1.3k -> 35k with the stars unchanged."""
    return fx.write_ramp_lights(
        tmp_path_factory.mktemp("e25_ramp"),
        N_FRAMES,
        SHAPE,
        ramp_truth,
        mode="exact-int",
        ramp_start=RAMP_START,
        sky_end=SKY_END,
    )


@pytest.fixture(scope="module")
def stack_ramp(tmp_path_factory, ramp_paths: list[Path]) -> Path:
    """T1/T2/T3 shared stack: gate ON (default)."""
    return run_stack(
        ramp_paths, tmp_path_factory.mktemp("e25_stack_ramp") / "stack.fits"
    )


@pytest.fixture(scope="module")
def stack_stable(tmp_path_factory, ramp_truth: dict) -> Path:
    """T2 reference + T5 fixture: 30 exact-int frames, no ramp at all."""
    paths = fx.write_lights(
        tmp_path_factory.mktemp("e25_stable"),
        N_FRAMES,
        SHAPE,
        ramp_truth,
        mode="exact-int",
    )
    return run_stack(
        paths, tmp_path_factory.mktemp("e25_stack_stable") / "stack.fits"
    )


@pytest.fixture(scope="module")
def stack_warn_only(tmp_path_factory, ramp_paths: list[Path]) -> Path:
    """T4 fixture: the ramp series stacked with the gate disabled."""
    return run_stack(
        ramp_paths,
        tmp_path_factory.mktemp("e25_stack_warn") / "stack.fits",
        auto_exclude=False,
    )


@pytest.fixture(scope="module")
def ramp_paths_noisy(tmp_path_factory, ramp_truth: dict) -> list[Path]:
    """Noisy 24+6 arm: pins the frozen rule's measured noise boundary."""
    return fx.write_ramp_lights(
        tmp_path_factory.mktemp("e25_noisy"),
        N_FRAMES,
        SHAPE,
        ramp_truth,
        mode="noisy",
        ramp_start=RAMP_START,
        sky_end=SKY_END,
    )


@pytest.fixture(scope="module")
def cfa_ramp_paths(tmp_path_factory, ramp_truth: dict) -> list[Path]:
    """T6 fixture: CFA (GRBG) ramp series with the four R1-excluded ramp
    frames (>10x the series median) renamed so they sort FIRST on disk —
    discovery order would make a 27x-bright ramp frame the registration
    reference (paths[0]) without the gate.  The mild ramp frames (5-9x,
    below the R1 level) legitimately stay in the series: frozen rule v1
    scopes R2 to a trailing window, and the adjudication's hidden-risk #1
    is only about EXCLUDED frames never being the reference."""
    out = tmp_path_factory.mktemp("e25_cfa")
    paths = fx.write_ramp_lights(
        out,
        N_FRAMES,
        SHAPE,
        ramp_truth,
        mode="exact-int",
        ramp_start=RAMP_START,
        sky_end=SKY_END,
        pattern="GRBG",
    )
    for index, path in enumerate(paths):
        if index >= RAMP_START + 2:  # frames 26-29: the >10x R1 frames
            path.rename(path.with_name(f"aaa_ramp_{index:05d}.fits"))
    return sorted(out.glob("*.fits"))


# ---------------------------------------------------------------------------
# T1 — exactly six exclusions, non-destructive audit trail
# ---------------------------------------------------------------------------

def test_e25_ramp_exactly_six_excluded(stack_ramp: Path) -> None:
    header = fits.getheader(stack_ramp)
    # The splice ran before NSTACK was written: only kept frames stacked.
    assert header["NSTACK"] == 24
    assert header["NFRAMES"] == 24
    assert header["NCOMBINE"] == 24
    assert header["NEXCL"] == 6
    assert header["EXCLPOL"] == "ramp-v1"
    excluded_history = [
        line for line in history_lines(header) if line.startswith("EXCLUDED:")
    ]
    flat_names = [n for line in excluded_history for n in line.split(":", 1)[1].split(",")]
    assert sorted(n.strip() for n in flat_names) == sorted(
        f"rp_{i:05d}.fits" for i in range(RAMP_START + 1, N_FRAMES + 1)
    )

    events = gate_events(stack_ramp, stats_only=False)
    assert len(events) == 1
    event = events[0]
    assert event["count"] == 6
    assert event["policy"] == "ramp-v1"
    assert event["keep_ramp_frames"] is False
    reasons = {r["name"]: r for r in event["reasons"]}
    assert set(reasons) == {f"rp_{i:05d}.fits" for i in range(RAMP_START + 1, N_FRAMES + 1)}
    # Rule split: the two sub-10x ramp frames are the R2 monotone tail, the
    # four >10x frames report R1 (the stronger claim, frozen precedence).
    r2 = {name for name, r in reasons.items() if r["rule"] == "R2_RAMP"}
    r1 = {name for name, r in reasons.items() if r["rule"] == "R1_LEVEL"}
    assert r2 == {"rp_00025.fits", "rp_00026.fits"}
    assert r1 == {"rp_00027.fits", "rp_00028.fits", "rp_00029.fits", "rp_00030.fits"}
    assert all(r["ratio_vs_ref"] > 1.5 for r in reasons.values())
    assert event["r2_fired"] is True
    assert event["r2_onset"] == RAMP_START


# ---------------------------------------------------------------------------
# T2 — gated stack: stable background, no gradient, equals stable-only stack
# ---------------------------------------------------------------------------

def test_e25_stack_background_stable_no_gradient(
    stack_ramp: Path, stack_stable: Path, ramp_truth: dict
) -> None:
    gated_sky = fx.stack_sky_level(read_stack(stack_ramp), ramp_truth)
    assert gated_sky == pytest.approx(ramp_truth["sky_level"], rel=SKY_TOL)

    # The fake-gradient check: no row/column background tilt is baked in.
    row_tilt, col_tilt = sky_tilts(read_stack(stack_ramp), ramp_truth)
    assert row_tilt <= TILT_TOL, f"row background tilt {row_tilt:.4f} > {TILT_TOL}"
    assert col_tilt <= TILT_TOL, f"column background tilt {col_tilt:.4f} > {TILT_TOL}"

    # Equal to the stacked sky of the 24 stable frames alone.
    stable_sky = fx.stack_sky_level(read_stack(stack_stable), ramp_truth)
    assert gated_sky == pytest.approx(stable_sky, rel=SKY_TOL)


# ---------------------------------------------------------------------------
# T3 — canary flux preserved (+/-2%; exact-int arm for per-star SNR)
# ---------------------------------------------------------------------------

def test_e25_canary_flux_preserved(
    stack_ramp: Path, ramp_truth: dict
) -> None:
    stack = read_stack(stack_ramp)
    assert stack.shape == SHAPE
    # Ground truth for an exact-int fixture is the integer-quantized scene
    # the generator wrote (the analytic fluxes quantize by up to ~1% through
    # np.round; the quantized scene is what "truth" means on this grid).
    scene = fx._scene_image(SHAPE, ramp_truth, noisy=False, seed=0)
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    sky = float(np.median(stack[fx.sky_mask(SHAPE, ramp_truth)]))
    scene_sky = float(np.median(scene[fx.sky_mask(SHAPE, ramp_truth)]))
    for cx, cy, flux in ramp_truth["stars"]:
        core = (xx - cx) ** 2 + (yy - cy) ** 2 <= APERTURE_R * APERTURE_R
        recovered = float(stack[core].sum()) - sky * float(core.sum())
        expected = float(scene[core].sum()) - scene_sky * float(core.sum())
        assert recovered == pytest.approx(expected, rel=FLUX_TOL), (
            f"canary star ({cx:.0f},{cy:.0f}): recovered {recovered:.1f} "
            f"ADU vs scene truth {expected:.1f} ADU (analytic {flux:.1f})"
        )


# ---------------------------------------------------------------------------
# T4 — warn-only fails E25 by design (adjudication §3, encoded)
# ---------------------------------------------------------------------------

def test_e25_warn_only_mode_fails_gate_by_design(
    stack_warn_only: Path, stack_ramp: Path, ramp_truth: dict
) -> None:
    """With exclusion disabled the ramp tail contaminates the mean stack:
    the background lands far outside the +/-2% E25 band.  This documents
    WHY a warn-only implementation is unacceptable."""
    warn_sky = fx.stack_sky_level(read_stack(stack_warn_only), ramp_truth)
    truth_sky = ramp_truth["sky_level"]
    drift = (warn_sky - truth_sky) / truth_sky
    assert abs(drift) > SKY_TOL, (
        "warn-only stack unexpectedly within tolerance "
        f"({drift:.4f}); the fixture no longer discriminates"
    )
    # And the gated stack of the same frames is back at the truth level.
    gated_sky = fx.stack_sky_level(read_stack(stack_ramp), ramp_truth)
    assert gated_sky == pytest.approx(truth_sky, rel=SKY_TOL)


# ---------------------------------------------------------------------------
# T5 — no-ramp series: zero exclusions (false-positive guard)
# ---------------------------------------------------------------------------

def test_no_ramp_series_zero_exclusions(
    stack_stable: Path, ramp_truth: dict
) -> None:
    header = fits.getheader(stack_stable)
    assert header["NSTACK"] == N_FRAMES
    assert "NEXCL" not in header
    assert "EXCLPOL" not in header
    assert gate_events(stack_stable, stats_only=False) == []
    assert not any(
        line.startswith("EXCLUDED:") for line in history_lines(header)
    )
    # The stack itself is still the clean 1300 ADU scene.
    sky = fx.stack_sky_level(read_stack(stack_stable), ramp_truth)
    assert sky == pytest.approx(ramp_truth["sky_level"], rel=SKY_TOL)


# ---------------------------------------------------------------------------
# Noisy-arm realism pins (measured behavior of the frozen rule)
# ---------------------------------------------------------------------------

def test_noisy_ramp_r1_level_frames_excluded(
    tmp_path: Path, ramp_paths_noisy: list[Path]
) -> None:
    """Measured noise boundary of the frozen rule (no retuning): on the
    noisy 24+6 fixture the trailing 12-frame window holds 6 noisy stable
    medians whose random rank ordering caps rho at 0.8881 for the module
    seed (< 0.9 -> R2 silent), while R1 still removes every frame above
    the 10x level (exactly the 4 brightest ramp frames).  This is evidence
    for the card's threshold discussion, pinned so any threshold drift
    shows up as a test failure."""
    out = run_stack(ramp_paths_noisy, tmp_path / "stack.fits")
    events = gate_events(out, stats_only=False)
    assert len(events) == 1
    event = events[0]
    assert event["r2_fired"] is False
    assert event["window_rho"] == pytest.approx(0.8881, abs=0.005)
    assert {r["name"] for r in event["reasons"]} == {
        "rp_00027.fits", "rp_00028.fits", "rp_00029.fits", "rp_00030.fits"
    }
    assert all(r["rule"] == "R1_LEVEL" for r in event["reasons"])
    assert fits.getheader(out)["NSTACK"] == N_FRAMES - 4


def test_noisy_long_tail_r2_fires_like_m45(
    tmp_path: Path, ramp_truth: dict
) -> None:
    """The M45 configuration: when the ramp tail is long enough to FILL the
    trailing 12-frame window (real data: ~38 ramp frames), R2 fires on
    noisy frames exactly as it did on the M45 series, and the onset anchor
    extends the exclusion back to the last <=1.5x M* frame."""
    n_stable, n_ramp = 18, 12
    paths = fx.write_ramp_lights(
        tmp_path / "longtail",
        n_stable + n_ramp,
        SHAPE,
        ramp_truth,
        mode="noisy",
        ramp_start=n_stable,
        sky_end=SKY_END,
        prefix="lg",
    )
    out = run_stack(paths, tmp_path / "stack.fits")
    events = gate_events(out, stats_only=False)
    assert len(events) == 1
    event = events[0]
    assert event["r2_fired"] is True
    assert event["r2_onset"] == n_stable
    assert event["count"] == n_ramp
    assert fits.getheader(out)["NSTACK"] == n_stable


# ---------------------------------------------------------------------------
# T6 — reference-frame selection sees only kept frames
# ---------------------------------------------------------------------------

def test_exclusion_before_reference_selection(
    tmp_path: Path, cfa_ramp_paths: list[Path], monkeypatch
) -> None:
    excluded_names = {
        f"aaa_ramp_{i:05d}.fits" for i in range(RAMP_START + 2, N_FRAMES)
    }
    assert cfa_ramp_paths[0].name in excluded_names  # fixture precondition:
    # without the gate, discovery order would make a 27x ramp frame paths[0].

    seen: dict[str, list[Path]] = {}
    original = fits_stack_module._estimate_registrations

    def spy(paths, *args, **kwargs):
        seen["paths"] = list(paths)
        return original(paths, *args, **kwargs)

    monkeypatch.setattr(fits_stack_module, "_estimate_registrations", spy)
    run_stack(
        cfa_ramp_paths, tmp_path / "stack.fits", register_grbg=True
    )
    assert "paths" in seen, "registration pre-pass did not run"
    spied = [p.name for p in seen["paths"]]
    assert len(spied) == N_FRAMES - len(excluded_names)
    assert not (set(spied) & excluded_names), (
        "excluded ramp frames reached the registration pre-pass"
    )
    assert seen["paths"][0].name not in excluded_names, (
        "reference selection saw a gated frame as paths[0]"
    )
    assert seen["paths"][0].name == "rp_00001.fits"  # first KEPT frame


# ---------------------------------------------------------------------------
# T7 — degenerate all-ramp set raises the typed empty-stack guard
# ---------------------------------------------------------------------------

def test_all_frames_ramping_raises_stack_error(
    tmp_path: Path, ramp_truth: dict, monkeypatch
) -> None:
    # Unit level: every stat NaN -> M* NaN -> apply-mode decision raises.
    nan_stats = [
        FrameStat(
            name=f"f{i:05d}.fits",
            path=Path(f"f{i:05d}.fits"),
            raw_median=math.nan,
            star_masked_median=math.nan,
            n_samples=0,
            locations=(math.nan,),
            scales=(math.nan,),
        )
        for i in range(N_FRAMES)
    ]
    with pytest.raises(StackError, match="auto-exclusion would reject every frame"):
        decide_exclusions(nan_stats)

    # End to end: frames at/below the black/corrupt check's 32x32 statistics
    # floor are gate-EXEMPT (the 1/4-downsample statistic is undefined for
    # tiny probe frames), so the wiring raise is exercised on gate-eligible
    # frames whose stats all came back NaN (the "measured nothing" case):
    # stack_fits must refuse loudly instead of stacking an unvetted
    # (all-ramp) series.
    from astrostack.quality import auto_exclusion as ae_module

    paths = fx.write_ramp_lights(
        tmp_path / "allramp",
        8,
        (64, 64),
        ramp_truth,
        mode="noisy",
        ramp_start=0,
        sky_end=SKY_END,
        prefix="ar",
    )

    def unmeasurable(path_arg, data, policy):
        # C1b (card 56): the gate's stats seam is the pure
        # frame_stats_from_data — stack_fits no longer calls
        # collect_ramp_stats (that call WAS the redundant whole-frame read the
        # fold removed).  Same "measured nothing" contract, new seam.
        return FrameStat(
            name=path_arg.name,
            path=path_arg,
            raw_median=math.nan,
            star_masked_median=math.nan,
            n_samples=0,
            locations=(math.nan,),
            scales=(math.nan,),
        )

    monkeypatch.setattr(ae_module, "frame_stats_from_data", unmeasurable)
    with pytest.raises(StackError, match="auto-exclusion would reject every frame"):
        run_stack(paths, tmp_path / "stack.fits")
    assert not (tmp_path / "stack.fits").exists()


# ---------------------------------------------------------------------------
# T8 — --stats-only is a read-only report
# ---------------------------------------------------------------------------

def test_stats_only_mode_read_only(
    tmp_path: Path, ramp_paths: list[Path], monkeypatch, capsys
) -> None:
    from astrostack import cli as cli_module

    out = tmp_path / "never_written.fits"
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ramp_paths
    }
    rc = cli_module.main(
        ["stack", str(ramp_paths[0].parent), str(out), "--stats-only"]
    )
    assert rc == 0
    assert not out.exists(), "--stats-only must not write the output FITS"
    after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ramp_paths
    }
    assert before == after, "--stats-only must not touch the input data"

    captured = capsys.readouterr()
    assert "stats-only" in captured.out
    assert captured.out.count("EXCL_R1_LEVEL") == 4
    assert captured.out.count("EXCL_R2_RAMP") == 2
    assert captured.out.count("KEEP") == N_FRAMES - 6

    events = gate_events(out, stats_only=True)
    assert len(events) == 1
    assert events[0]["count"] == 6
    assert {r["name"] for r in events[0]["reasons"]} == {
        f"rp_{i:05d}.fits" for i in range(RAMP_START + 1, N_FRAMES + 1)
    }


# ---------------------------------------------------------------------------
# T6b — keep_ramp_frames override: verdicts logged, nothing excluded
# ---------------------------------------------------------------------------

def test_keep_ramp_frames_override_preserves_all(
    tmp_path: Path, ramp_paths: list[Path], capsys
) -> None:
    out = run_stack(
        ramp_paths,
        tmp_path / "stack.fits",
        keep_ramp_frames=True,
    )
    header = fits.getheader(out)
    assert header["NSTACK"] == N_FRAMES  # every frame stacked
    # Nothing was excluded, so NEXCL must not claim exclusions; the run is
    # audited by EXCLPOL + a RAMPKEPT history line instead.
    assert "NEXCL" not in header
    assert header["EXCLPOL"] == "ramp-v1"
    histories = history_lines(header)
    assert not any(line.startswith("EXCLUDED:") for line in histories)
    assert any(line.startswith("AstroStack: the E25 ramp gate flagged") for line in histories)
    events = gate_events(out, stats_only=False)
    assert len(events) == 1
    assert events[0]["count"] == 6  # would-be exclusions, auditable
    assert events[0]["keep_ramp_frames"] is True
    # One stderr line per flagged frame + the override summary (capsys sees
    # these because this test runs its own stack).
    err = capsys.readouterr().err
    for i in range(RAMP_START + 1, N_FRAMES + 1):
        assert f"rp_{i:05d}.fits" in err
    assert "kept (override) 6 of 30 frame(s)" in err


# ---------------------------------------------------------------------------
# T2b — gate+normalize parity: the cached stats are the normalize stats
# ---------------------------------------------------------------------------

def test_gate_normalize_cache_byte_identical_to_direct_normalize(
    tmp_path: Path, ramp_paths: list[Path]
) -> None:
    """Card 41 §B.1 dedup contract, end to end: a gate+normalize run must
    be byte-identical to a direct normalize run over exactly the kept
    frames — the cached per-channel medians/MADs ARE the IKSS stats."""
    kept = ramp_paths[: N_FRAMES - 6]  # the gate keeps frames 0..23 in order
    via_gate = run_stack(
        ramp_paths,
        tmp_path / "via_gate.fits",
        normalize="addscale",
    )
    direct = run_stack(
        kept,
        tmp_path / "direct.fits",
        auto_exclude=False,
        normalize="addscale",
    )
    a = np.ascontiguousarray(fits.getdata(via_gate))
    b = np.ascontiguousarray(fits.getdata(direct))
    assert a.tobytes() == b.tobytes()
    header = fits.getheader(via_gate)
    assert header["NSTACK"] == N_FRAMES - 6


# ---------------------------------------------------------------------------
# Policy unit tests — frozen thresholds, formula, precedence, purity
# ---------------------------------------------------------------------------

def test_policy_defaults_frozen() -> None:
    policy = ExclusionPolicy()
    assert policy.window == 12
    assert policy.min_window == 8
    assert policy.level_ratio == 10.0
    assert policy.window_ratio == 3.0
    assert policy.onset_ratio == 1.5
    assert policy.rho_min == 0.9
    assert policy.p_max == 0.05
    assert policy.clip_sigma == 3.0
    assert policy.mad_to_sigma == 1.4826
    assert policy.min_samples == 16
    assert policy.policy_id == "ramp-v1"


def test_clipped_median_golden_vectors() -> None:
    # Stars are sparse positive outliers: one bright sample among quiet sky.
    samples = np.array([100.0, 101.0, 99.0, 100.0, 102.0, 98.0, 5000.0])
    # med=100, mad=1 -> keep x < 100 + 3*1.4826 = 104.448 -> median(kept)=100
    assert clipped_median(samples) == 100.0
    # Degenerate clip (mad == 0, exact-integer frames): the plain median IS
    # the star-masked median (documented branch of the frozen formula).
    assert clipped_median(np.array([50.0] * 9 + [5000.0, 9000.0])) == 50.0
    # A whole-frame bright tail survives the clip (the M45 property).
    tail = np.full(64, 28311.0)
    assert clipped_median(tail) == pytest.approx(28311.0)
    # No finite samples at all -> NaN (degenerate-frame contract).
    assert math.isnan(clipped_median(np.array([np.nan, np.inf])))


def _synth_stats(medians: list[float]) -> list[FrameStat]:
    return [
        FrameStat(
            name=f"f{i:05d}.fits",
            path=Path(f"f{i:05d}.fits"),
            raw_median=float(m),
            star_masked_median=float(m),
            n_samples=1024,
            locations=(float(m),),
            scales=(1.0,),
        )
        for i, m in enumerate(medians)
    ]


def test_decide_r1_only_fires_on_isolated_level() -> None:
    medians = [1300.0] * 29
    medians[15] = 20000.0  # 15.4x the series median, isolated (no trend)
    decision = decide_exclusions(_synth_stats(medians))
    assert decision.excluded_indices == (15,)
    assert decision.verdicts[15].verdict == "EXCL_R1_LEVEL"
    assert decision.verdicts[15].rule == "R1_LEVEL"
    assert decision.r2_fired is False  # trailing window constant -> NaN rho


def test_decide_r2_tail_onset_and_precedence() -> None:
    medians = [1300.0] * 24 + [7000.0, 12500.0, 18000.0, 24000.0, 29000.0, 35000.0]
    decision = decide_exclusions(_synth_stats(medians))
    assert decision.r2_fired is True
    assert decision.r2_onset == 24
    assert decision.excluded_indices == tuple(range(24, 30))
    rules = [v.rule for v in decision.verdicts]
    assert rules[24:26] == ["R2_RAMP", "R2_RAMP"]  # below the 10x level
    assert rules[26:] == ["R1_LEVEL"] * 4  # both rules: R1 wins the verdict
    assert all(v.verdict == "KEEP" for v in decision.verdicts[:24])


def test_decide_step_change_is_not_excluded() -> None:
    # A single-step legitimate level change (filter/flat swap): no monotone
    # tail, no >10x frame -> zero exclusions (adjudication: gate on the
    # monotone trend, not the level alone).
    medians = [1300.0] * 15 + [2600.0] * 15
    decision = decide_exclusions(_synth_stats(medians))
    assert decision.excluded_indices == ()
    assert decision.r2_fired is False
    assert all(v.verdict == "KEEP" for v in decision.verdicts)


def test_decide_min_window_r2_requires_eight_frames() -> None:
    medians = [1300.0] * 3 + [7000.0, 12500.0, 18000.0, 24000.0]
    decision = decide_exclusions(_synth_stats(medians))
    assert decision.r2_fired is False  # 7 frames < min_window 8


def test_decide_keep_override_apply_false() -> None:
    medians = [1300.0] * 24 + [7000.0, 12500.0, 18000.0, 24000.0, 29000.0, 35000.0]
    decision = decide_exclusions(_synth_stats(medians), apply=False)
    assert decision.excluded_indices == ()  # nothing excluded
    assert decision.kept_indices == tuple(range(30))
    # ... but the would-be verdicts are still logged, unchanged:
    assert [v.verdict for v in decision.verdicts].count("EXCL_R1_LEVEL") == 4
    assert [v.verdict for v in decision.verdicts].count("EXCL_R2_RAMP") == 2


def test_decide_is_deterministic_and_pure() -> None:
    medians = [1300.0] * 24 + [7000.0, 12500.0, 18000.0, 24000.0, 29000.0, 35000.0]
    stats = _synth_stats(medians)
    first = decide_exclusions(stats)
    second = decide_exclusions(stats)
    assert first == second
    # Rolling diagnostics are pure display values over the same stats.  The
    # trailing window's 6 tied stable medians share average ranks, so rho is
    # the tied-rank value (0.9368), not a perfect 1.0.
    assert rolling_window_rho(stats)[29] == pytest.approx(0.9368, abs=0.001)
    assert rolling_window_rho(stats)[:7] == [None] * 7


def test_all_ramp_unit_raises_stack_error() -> None:
    nan_stats = [
        FrameStat(
            name=f"f{i}.fits",
            path=Path(f"f{i}.fits"),
            raw_median=math.nan,
            star_masked_median=math.nan,
            n_samples=0,
            locations=(math.nan,),
            scales=(math.nan,),
        )
        for i in range(10)
    ]
    with pytest.raises(StackError, match="auto-exclusion would reject every frame"):
        decide_exclusions(nan_stats)
    # The auditable override does not raise (it excludes nothing anyway).
    decision = decide_exclusions(nan_stats, apply=False)
    assert decision.excluded_indices == ()


# ---------------------------------------------------------------------------
# Parity: the gate stats pass IS the normalize stats pass (card 41 §B.1)
# ---------------------------------------------------------------------------

def test_gate_stats_bit_identical_to_normalize_prepass(
    tmp_path: Path, ramp_truth: dict
) -> None:
    paths = fx.write_lights(
        tmp_path, 4, SHAPE, ramp_truth, mode="noisy", seed=777
    )
    norm = _estimate_frame_normalization(paths, SHAPE, workers=1)
    assert norm is not None
    locations, scales = norm
    stats = collect_ramp_stats(paths, SHAPE, workers=1)
    gate_loc = np.stack([np.asarray(s.locations, dtype=np.float64) for s in stats])[:, 0]
    gate_scl = np.stack([np.asarray(s.scales, dtype=np.float64) for s in stats])[:, 0]
    assert np.array_equal(gate_loc, locations)
    assert np.array_equal(gate_scl, scales)


# ---------------------------------------------------------------------------
# R48/A1 (research 47 §2.1) — the E25 splice must re-check the same
# minimum-3-frames contract the black/corrupt splice enforces.
#
# RED-FIRST (2026-11-08): on pre-fix code the E25 splice
# (paths/patterns/frame_weights re-slice after decide_exclusions) cut the
# frame list without any minimum-frames re-check, so a series that reached
# the gate at exactly 3 usable frames and lost one more to R1 stacked
# SILENTLY with n=2: sigma-clip's 2-sample sigma makes |dev|/sigma == 1 for
# every sample, so "rejection" degenerated into a plain 2-frame mean while
# the header still claimed SIGLOW/SIGHIGH/SIGITER (linear-fit/winsorized
# instead crashed LATE, after registration).  These tests failed on the
# pre-fix semantics (loud arm: no StackError raised; fallback arm: no
# demotion notice/telemetry) and pin the post-fix loud contract.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def minframes_paths(tmp_path_factory: Path) -> list[Path]:
    """R48/A1 fixture: the black/corrupt splice passes at exactly 3 usable
    frames, then the E25 gate excludes one more -> kept = 2 < 3.

    5 x 64x64 frames (>= 32x32 so the black/corrupt check applies, >= 1024
    pixels so the gate runs, 16x16 = 256 downsampled samples >= 16 floor):
    two all-black constant frames (rejected by the black/corrupt splice,
    whose own min-3 re-check passes at 3), two stable 1000 ADU frames and
    one 50,000 ADU dawn frame.  Gate stats over the 3 survivors:
    M* = median(1000, 1000, 50000) = 1000 -> R1 (>10x) excludes the dawn
    frame -> kept_indices = 2 frames.
    """
    out = tmp_path_factory.mktemp("e25_minframes")
    paths: list[Path] = []
    for index in range(5):
        path = out / f"mf_{index:05d}.fits"
        if index < 2:
            data = np.zeros((64, 64), dtype=np.float32)
        elif index < 4:
            data = np.full((64, 64), 1000.0, dtype=np.float32)
        else:
            data = np.full((64, 64), 50000.0, dtype=np.float32)
        fits.PrimaryHDU(data=data).writeto(path)
        paths.append(path)
    return paths


def test_minframes_gate_decision_reaches_kept_two(
    minframes_paths: list[Path],
) -> None:
    """Fixture sanity: the frozen rule really leaves 2 kept frames here.

    The pipeline submits the gate AFTER the black/corrupt splice, so the
    gate only ever sees the 3 survivors (indices 2-4 of the fixture)."""
    stats = collect_ramp_stats(minframes_paths[2:], (64, 64), workers=1)
    decision = decide_exclusions(stats)
    assert decision.kept_indices == (0, 1)
    assert decision.excluded_indices == (2,)


def test_e25_splice_below_min_frames_raises_stack_error(
    minframes_paths: list[Path], tmp_path: Path
) -> None:
    """R48/A1 loud arm: sigma-clip after an E25 splice that leaves < 3
    frames must raise StackError BEFORE any I/O-heavy phases, exactly like
    the black/corrupt splice's re-check does (same contract)."""
    with pytest.raises(StackError, match="[Ss]igma clipping requires at least 3"):
        run_stack(
            minframes_paths,
            tmp_path / "stack.fits",
            combine="sigma-clip",
        )


def test_e25_splice_below_min_frames_demotes_loudly_with_fallback(
    minframes_paths: list[Path], tmp_path: Path, capsys
) -> None:
    """R48/A1 fallback arm: with allow_method_fallback the same splice
    demotes to 'median' with the same style notice the black/corrupt splice
    prints, plus the method_fallback telemetry event — never a silent
    n=2 sigma-clip run."""
    out = run_stack(
        minframes_paths,
        tmp_path / "stack.fits",
        combine="sigma-clip",
        allow_method_fallback=True,
    )
    header = fits.getheader(out)
    assert header["NSTACK"] == 2  # the splice still happened (2 kept frames)
    err = capsys.readouterr().err
    assert "needs at least 3" in err
    assert "falling back to 'median'" in err
    fallback_events = [
        event
        for event in read_telemetry(out)
        if event.get("event") == "method_fallback"
    ]
    assert fallback_events, "method_fallback telemetry event missing"
    assert fallback_events[-1]["requested"] == "sigma-clip"
    assert fallback_events[-1]["used"] == "median"
    assert fallback_events[-1]["frames"] == 2


def test_e25_splice_min_frames_guard_does_not_fire_on_normal_gate(
    ramp_paths: list[Path], tmp_path: Path
) -> None:
    """R48/A1 no-false-positive arm: the canonical 30-frame E25 series
    splices 24 kept frames — far above the minimum — so the guard must be
    invisible: sigma-clip completes with NSTACK=24 and no demotion."""
    out = run_stack(
        ramp_paths,
        tmp_path / "stack.fits",
        combine="sigma-clip",
    )
    header = fits.getheader(out)
    assert header["NSTACK"] == N_FRAMES - 6
    fallback_events = [
        event
        for event in read_telemetry(out)
        if event.get("event") == "method_fallback"
    ]
    assert not fallback_events


def test_e25_splice_keep_override_never_trips_min_frames_guard(
    minframes_paths: list[Path], tmp_path: Path
) -> None:
    """R48/A1: --keep-ramp-frames splices nothing (audit mode), so the 3
    pre-splice frames stay and sigma-clip runs legally — the guard must not
    fire on the override path."""
    out = run_stack(
        minframes_paths,
        tmp_path / "stack.fits",
        combine="sigma-clip",
        keep_ramp_frames=True,
    )
    header = fits.getheader(out)
    assert header["NSTACK"] == 3
