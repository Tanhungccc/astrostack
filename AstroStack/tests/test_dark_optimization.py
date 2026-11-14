"""Dark-optimization gates (card 38 PART 1 §5, frozen test plan).

Pins the Siril ``calibrate -opt`` parity core end-to-end:

1. golden vector 1: raw = sky + 1.3*dark + shot noise => k0 ~ 1.3 (<=0.05);
   FP-exact fixture (no noise) => k0 exactly 1.3 within tol.
2. golden vector 2: raw = sky + 0.7*dark => k0 ~ 0.7.
3. parity: k0 from the 1/4-downsample read vs the full-frame read <= 0.05
   (the production pre-pass reads downsampled; the read must not change the
   winner).
4. degenerate: dark all-NaN => StackError; flat raw (no noise) => k0 = 1.0
   (Siril preprocess.c:101 fc == fd — a RESULT, not a fallback).
5. per-frame behavior: 30-frame monotone dark drift => per-frame k0 tracks
   the drift and the stacked background stays flat (drift removed).
6. gate interplay: --dark-optim requires --dark-bias-subtracted (and a
   dark master); wrong combination raises loudly (no silent run).
7. determinism: two runs => identical k0 telemetry + sha256 of the stack.
8. E13 CPU repeatability: the CPU k0 is identical across repeated runs.

Formula references: quality/dark_optimization.py docstring (Siril
preprocess.c:43-128, verified snapshot reports/research_20261107/_src/).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import astrostack.fits_stack as fits_stack_module
from astrostack.errors import StackError
from astrostack.fits_stack import stack_fits
from astrostack.quality.dark_optimization import (
    DarkOptimParams,
    dark_noise_objective,
    golden_section_dark_scale,
    golden_section_dark_scale_traced,
)

SHAPE = (128, 128)
SKY = 500.0
DARK_BASE = 20.0
HOT_FRACTION = 0.02
HOT_AMPLITUDE = 300.0
K_TOL = 0.05  # card §5 golden-vector tolerance
PARAMS = DarkOptimParams()


# ---------------------------------------------------------------------------
# Deterministic synthetic fixtures
# ---------------------------------------------------------------------------

def _dark_layer(shape: tuple[int, int] = SHAPE, seed: int = 7) -> np.ndarray:
    """Bias-subtracted dark-current layer with the hot-pixel FPN that makes
    the noise objective minimizable: base + 2% hot sites (+300) + texture.
    The hot-pixel fixed pattern is the Siril mechanism (its variance
    vanishes exactly at the true k0), so it is part of the fixture, not
    decoration."""
    rng = np.random.default_rng(seed)
    dark = np.full(shape, DARK_BASE, dtype=np.float32)
    dark[rng.random(shape) < HOT_FRACTION] += HOT_AMPLITUDE
    dark += (0.5 * rng.standard_normal(shape)).astype(np.float32)
    return dark


def _bias_pattern(shape: tuple[int, int] = SHAPE) -> np.ndarray:
    h, w = shape
    rows = 100.0 + 0.01 * np.arange(h)[:, None]
    return np.broadcast_to(rows, shape).astype(np.float32).copy()


def _light_pixels(
    dark: np.ndarray, k_true: float, *, seed: int, bias: np.ndarray | None
) -> np.ndarray:
    """raw = bias + sky + k_true*dark + shot noise (sqrt-signal Gaussian)."""
    rng = np.random.default_rng(seed)
    signal = SKY + k_true * dark
    noise = rng.standard_normal(dark.shape).astype(np.float32) * np.sqrt(
        np.maximum(signal, 1.0)
    )
    pixels = signal + noise
    if bias is not None:
        pixels = pixels + bias
    return pixels.astype(np.float32)


def _write_fits(path: Path, data: np.ndarray) -> Path:
    fits.PrimaryHDU(data=data).writeto(path, overwrite=True)
    return path


def _write_light_series(
    directory: Path,
    dark: np.ndarray,
    drift: np.ndarray,
    *,
    bias: np.ndarray | None,
    seed0: int = 11,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, k_true in enumerate(drift):
        pixels = _light_pixels(dark, float(k_true), seed=seed0 + index, bias=bias)
        paths.append(_write_fits(directory / f"light_{index:03d}.fits", pixels))
    return paths


def _read_telemetry(output: Path) -> list[dict]:
    log = output.parent / ".astrostack-telemetry.jsonl"
    if not log.exists():
        return []
    return [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _stack_fingerprint(path: Path) -> str:
    """Deterministic stack fingerprint for the run-twice contract.

    The writer stamps astropy ``CHECKSUM``/``DATASUM`` provenance whose
    card comments embed the wall clock ("HDU checksum updated
    <timestamp>"), so the raw file bytes differ between runs even when the
    stack is bit-identical.  The fingerprint covers everything the stack
    actually is: sha256 of the pixel bytes, the DATASUM data-integrity
    value, and every other header card verbatim.
    """
    with fits.open(path) as hdus:
        data = np.ascontiguousarray(hdus[0].data.astype(np.float32))
        header = hdus[0].header.copy()
    data_sha = hashlib.sha256(data.tobytes()).hexdigest()
    datasum_value = str(header.pop("DATASUM", ""))
    header.remove("CHECKSUM", ignore_missing=True)
    # The writer stamps a HISTORY wall-clock line ("AstroStack elapsed
    # time: ... seconds"); that is timing provenance, not stack content,
    # and differs between two otherwise bit-identical runs.
    stable_cards = [
        str(card)
        for card in header.cards
        if not (
            card.keyword == "HISTORY"
            and "AstroStack elapsed time" in str(card)
        )
    ]
    cards_sha = hashlib.sha256(
        "".join(stable_cards).encode("utf-8")
    ).hexdigest()
    return f"{data_sha}|{datasum_value}|{cards_sha}"


def _run_stack(
    lights: list[Path],
    output: Path,
    dark: Path | None,
    *,
    bias: Path | None = None,
    dark_optim: bool = False,
    dark_bias_subtracted: bool = False,
) -> Path:
    stack_fits(
        lights,
        output,
        device="cpu",
        workers=1,
        tile_mb=16,
        bias_path=bias,
        dark_path=dark,
        flat_path=None,
        dark_bias_subtracted=dark_bias_subtracted,
        dark_optim=dark_optim,
        combine="mean",
        reject_saturated=False,
        normalize="none",
        auto_weight=False,
        allow_method_fallback=False,
        drizzle=False,
        overwrite=True,
        resume=False,
        virtual_dither=False,
        auto_exclude=False,
    )
    return output


# ---------------------------------------------------------------------------
# 1 + 2. Golden vectors (pure core)
# ---------------------------------------------------------------------------

def test_golden_vector_k0_1_3_noisy_and_fp_exact():
    dark = _dark_layer()
    noisy = _light_pixels(dark, 1.3, seed=101, bias=None)
    k0 = golden_section_dark_scale(noisy, dark, params=PARAMS)
    assert abs(k0 - 1.3) <= K_TOL

    # FP-exact fixture (no noise): the minimum is sharp, so the returned
    # midpoint sits within one search tolerance of the truth.
    exact = (SKY + 1.3 * dark).astype(np.float32)
    k0_exact = golden_section_dark_scale(exact, dark, params=PARAMS)
    assert abs(k0_exact - 1.3) <= PARAMS.tol


def test_golden_vector_k0_0_7():
    dark = _dark_layer()
    noisy = _light_pixels(dark, 0.7, seed=202, bias=None)
    k0 = golden_section_dark_scale(noisy, dark, params=PARAMS)
    assert abs(k0 - 0.7) <= K_TOL


# ---------------------------------------------------------------------------
# 3. 1/4-downsample vs full-frame parity (the production read pattern)
# ---------------------------------------------------------------------------

def test_quarter_downsample_parity_within_0_05():
    dark = _dark_layer()
    raw = _light_pixels(dark, 1.3, seed=303, bias=None)
    k0_full = golden_section_dark_scale(raw, dark, params=PARAMS)
    # The exact read pattern the pre-pass uses: one whole-frame read then
    # stride-4 subsample (fits_stack._estimate_dark_optim_scales).
    k0_ds = golden_section_dark_scale(
        raw[::4, ::4], dark[::4, ::4], params=PARAMS
    )
    assert abs(k0_ds - k0_full) <= K_TOL
    # Neither read may change the winner: both track the truth too.
    assert abs(k0_full - 1.3) <= K_TOL
    assert abs(k0_ds - 1.3) <= K_TOL


# ---------------------------------------------------------------------------
# 4. Degenerate contracts
# ---------------------------------------------------------------------------

def test_degenerate_dark_all_nan_raises_stack_error():
    raw = np.full((64, 64), SKY, dtype=np.float32)
    nan_dark = np.full((64, 64), np.nan, dtype=np.float32)
    with pytest.raises(StackError, match="not evaluable"):
        golden_section_dark_scale(raw, nan_dark, params=PARAMS)


def test_flat_raw_returns_exactly_one_result():
    # Siril preprocess.c:101: fc == fd => 1.0.  A noise-free residual makes
    # the objective identically zero on both probes — that is a RESULT (the
    # dark scale is already right for a noise-free frame), never a fallback.
    raw = np.full((64, 64), SKY, dtype=np.float32)
    dark = np.full((64, 64), DARK_BASE, dtype=np.float32)
    assert dark_noise_objective(raw, dark, 0.764) == 0.0
    k0 = golden_section_dark_scale(raw, dark, params=PARAMS)
    assert k0 == 1.0


# ---------------------------------------------------------------------------
# 5. Per-frame drift tracking + flat stacked background (integration)
# ---------------------------------------------------------------------------

def test_per_frame_drift_tracked_and_stack_background_flat(tmp_path):
    dark = _dark_layer()
    bias = _bias_pattern()
    # Monotone dark-current drift (non-cooled camera warming up): the
    # dark level grows 1.0x -> 1.5x across the 30-frame series.
    drift = np.linspace(1.0, 1.5, 30)

    # (a) pure level: per-frame k0 tracks the drift.
    k0s = [
        golden_section_dark_scale(
            _light_pixels(dark, float(k), seed=400 + i, bias=bias), dark
        )
        for i, k in enumerate(drift)
    ]
    assert all(abs(k0 - k) <= K_TOL for k0, k in zip(k0s, drift))
    diffs = np.diff(k0s)
    assert np.all(diffs >= -0.005), "k0 must track the monotone drift"

    # (b) stack level: the optimized stack's background stays flat at the
    # sky truth, and the drift is really in the data (the un-optimized
    # stack carries mean(drift-1)*dark-mean of residual dark).
    dark_path = _write_fits(tmp_path / "dark_master.fits", dark)
    bias_path = _write_fits(tmp_path / "bias_master.fits", bias)
    lights = _write_light_series(tmp_path / "lights", dark, drift, bias=bias)

    out_optim = tmp_path / "stack_optim.fits"
    _run_stack(
        lights,
        out_optim,
        dark_path,
        bias=bias_path,
        dark_optim=True,
        dark_bias_subtracted=True,
    )
    bg_optim = float(np.median(fits.getdata(out_optim)))
    assert abs(bg_optim - SKY) <= 0.005 * SKY

    header = fits.getheader(out_optim)
    assert header["DRKOPT"] == "darkopt-v1"
    assert any("dark-optim" in str(v) for v in header["HISTORY"])

    out_plain = tmp_path / "stack_plain.fits"
    _run_stack(
        lights,
        out_plain,
        dark_path,
        bias=bias_path,
        dark_bias_subtracted=True,
    )
    bg_plain = float(np.median(fits.getdata(out_plain)))
    assert bg_plain > bg_optim + 3.0, (
        "the drift fixture must actually contaminate the un-optimized stack"
    )


# ---------------------------------------------------------------------------
# 6. Gate interplay (frozen policy: --dark-optim needs --dark-bias-subtracted)
# ---------------------------------------------------------------------------

def test_gate_requires_bias_subtracted_dark_master(tmp_path):
    light = _write_fits(
        tmp_path / "light.fits",
        _light_pixels(_dark_layer(), 1.0, seed=505, bias=None),
    )
    dark = _write_fits(tmp_path / "dark_master.fits", _dark_layer())

    with pytest.raises(StackError, match="bias-subtracted"):
        stack_fits(
            [light],
            tmp_path / "out1.fits",
            device="cpu",
            workers=1,
            dark_path=dark,
            dark_bias_subtracted=False,
            dark_optim=True,
            overwrite=True,
        )
    with pytest.raises(StackError, match="requires a dark master"):
        stack_fits(
            [light],
            tmp_path / "out2.fits",
            device="cpu",
            workers=1,
            dark_bias_subtracted=True,
            dark_optim=True,
            overwrite=True,
        )

    # CLI plumbing: the flag parses and is independent of
    # --dark-bias-subtracted (the loud gate lives in stack_fits
    # arg-validation, so the CLI inherits it verbatim).
    from astrostack.cli import _build_parser

    args = _build_parser().parse_args(
        ["stack", "in", "out", "--dark-optim"]
    )
    assert args.dark_optim is True
    assert args.dark_bias_subtracted is False


# ---------------------------------------------------------------------------
# 7. Determinism: identical k0 telemetry + identical stack bytes
# ---------------------------------------------------------------------------

def test_determinism_run_twice_identical_k0_and_sha256(tmp_path):
    dark = _dark_layer()
    drift = np.full(8, 1.3)
    bias = _bias_pattern()
    dark_path = _write_fits(tmp_path / "dark_master.fits", dark)
    bias_path = _write_fits(tmp_path / "bias_master.fits", bias)
    lights = _write_light_series(
        tmp_path / "lights", dark, drift, bias=bias, seed0=600
    )
    output = tmp_path / "stack.fits"

    _run_stack(
        lights, output, dark_path, bias=bias_path,
        dark_optim=True, dark_bias_subtracted=True,
    )
    sha_first = _stack_fingerprint(output)

    _run_stack(
        lights, output, dark_path, bias=bias_path,
        dark_optim=True, dark_bias_subtracted=True,
    )
    sha_second = _stack_fingerprint(output)
    events = [
        e for e in _read_telemetry(output) if e.get("event") == "dark_optim"
    ]
    assert len(events) >= 2
    first, second = events[-2], events[-1]
    for key in (
        "policy",
        "k0_median",
        "k0_min",
        "k0_max",
        "frames",
        "objective_evals",
    ):
        assert first[key] == second[key], key
    assert first["policy"] == "darkopt-v1"
    assert first["frames"] == 8
    assert first["objective_evals"] > 0
    assert sha_first == sha_second


# ---------------------------------------------------------------------------
# 8. E13 CPU repeatability (no GPU path; repeated runs are bit-identical)
# ---------------------------------------------------------------------------

def test_e13_cpu_repeatability():
    dark = _dark_layer()
    raw = _light_pixels(dark, 1.3, seed=707, bias=None)
    runs = [golden_section_dark_scale(raw, dark, params=PARAMS) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]

    # The pipeline pre-pass (the downsampled read path) is repeatable too.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dark_path = _write_fits(tmp_path / "dark.fits", dark)
        light_path = _write_fits(tmp_path / "light.fits", raw)
        first = fits_stack_module._estimate_dark_optim_scales(
            [light_path], dark_path, SHAPE, params=PARAMS, workers=1
        )
        second = fits_stack_module._estimate_dark_optim_scales(
            [light_path], dark_path, SHAPE, params=PARAMS, workers=1
        )
        assert first == second
        assert abs(first[0][0] - 1.3) <= K_TOL
