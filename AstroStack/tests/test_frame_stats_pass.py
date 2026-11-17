"""AP-21 / C1b (card 56): the guard and the E25 stats pass share one read.

The pixel gate for the fold is `max |Δ| = 0` — never median (S27).  The four
golden master DATA hashes below were captured on engine HEAD *before* the
change (`.zzscratch/capture_golden_c1b.py`) and re-verified after it; they pin
every behaviour the merged pass could have moved:

* A — a black frame sorting FIRST + 4 good frames: the guard must reject it
  before normalize picks its reference (the exact hazard of folding the
  verdicts into registration's read, card 56 §2).
* B — a float frame with a NaN block (the finite-fraction branch).
* C — an R1 auto-exclusion firing mid-list (gate + dedup + splice indexing).
* D — the same frames with auto_exclude=False (standalone screening path).

Plus: the two readers of the shared rule agree verdict-for-verdict, the pure
FrameStat extraction is field-identical to the reading wrapper, and the gate's
old reading entry point is provably never called (no-reread tripwire).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from astropy.io import fits

from astrostack import fits_stack as fs
from astrostack.fits_io import read_rgb_channel, read_tile
from astrostack.quality import auto_exclusion as ae

H = W = 128

# Golden master data hashes captured on engine HEAD before the C1b change.
GOLDEN = {
    "A": ("05b7c6cc4d85d59a6a03786e339e3c4e55cb572be86a85f34386060d78455574", 4),
    "B": ("05b7c6cc4d85d59a6a03786e339e3c4e55cb572be86a85f34386060d78455574", 4),
    "C": ("bfd9b514331677ab45b3a347711f90c8e4163aaa01b3add068a303476a7bbdf8", 5),
    "D": ("bbc4cc426e345675bc1d598d00c1dfb48538fc46952ba63e686c8f7b6d43bdc4", 6),
}


def _write(tmp_path, name, array):
    p = tmp_path / name
    fits.PrimaryHDU(data=array).writeto(p, overwrite=True)
    return p


def _sessions(tmp_path):
    """Frame sets identical to the capture script (same RNG stream order)."""
    rng = np.random.default_rng(7)
    good = [
        (1200 + rng.normal(0, 40, (H, W))).clip(0, 65535).astype(np.uint16)
        for _ in range(4)
    ]
    rng2 = np.random.default_rng(11)
    fl = (1200 + rng2.normal(0, 30, (H, W))).astype(np.float32)
    fl[:64] = np.nan

    a = tmp_path / "A"
    a.mkdir()
    files_a = [_write(a, "black.fit", np.zeros((H, W), np.uint16))]
    files_a += [_write(a, f"g_{i}.fit", arr) for i, arr in enumerate(good)]

    b = tmp_path / "B"
    b.mkdir()
    files_b = [_write(b, f"g_{i}.fit", arr) for i, arr in enumerate(good)]
    files_b.append(_write(b, "nan_heavy.fit", fl))

    c = tmp_path / "C"
    c.mkdir()
    meds = [1200, 1200, 1200, 15000, 1200, 1200]
    files_c = []
    for i, m in enumerate(meds):
        arr = (m + rng2.normal(0, 30, (H, W))).clip(0, 65535).astype(np.uint16)
        files_c.append(_write(c, f"r_{i}.fit", arr))

    return {"A": sorted(files_a), "B": sorted(files_b),
            "C": sorted(files_c), "D": sorted(files_c)}


def _master_hash(out, files, *, auto_exclude=True):
    fs.stack_fits([str(f) for f in files], str(out), device="cpu", workers=1,
                  tile_mb=4, combine="median", normalize="addscale",
                  auto_exclude=auto_exclude,
                  overwrite=True)
    with fits.open(out) as hdus:
        arr = np.ascontiguousarray(hdus[0].data)
        n = int(hdus[0].header.get("NFRAMES", -1))
    return hashlib.sha256(arr.tobytes()).hexdigest(), n


def test_golden_masters_are_pixel_identical_to_pre_c1b_engine(tmp_path):
    """The `max |Δ| = 0` gate: no master pixel may move (card 56 §4.1)."""
    sessions = _sessions(tmp_path)
    for key in ("A", "B", "C", "D"):
        got_hash, got_n = _master_hash(
            tmp_path / f"{key}_master.fits", sessions[key],
            auto_exclude=(key != "D"),
        )
        want_hash, want_n = GOLDEN[key]
        assert got_n == want_n, f"{key}: NFRAMES moved ({want_n} -> {got_n})"
        assert got_hash == want_hash, (
            f"{key}: master pixels CHANGED (pre-C1b {want_hash} vs {got_hash}) — "
            "the fold must be invisible to the output"
        )


def test_verdict_from_preread_data_matches_the_reading_rule(tmp_path):
    """One rule, two feeds: the `data=` route must agree on every verdict."""
    rng = np.random.default_rng(3)
    hot = np.zeros((H, W), np.uint16)
    hot[5, 5] = 900
    fl = (1200 + rng.normal(0, 30, (H, W))).astype(np.float32)
    fl[:48] = np.nan
    cases = {
        "black": np.zeros((H, W), np.uint16),
        "sky": (1200 + rng.normal(0, 40, (H, W))).clip(0, 65535).astype(np.uint16),
        "bias": (300 + rng.normal(0, 0.4, (H, W))).astype(np.uint16),
        "constant_nonblack": np.full((H, W), 900, np.uint16),
        "hot_sites": hot,
        "nan_heavy": fl,
    }
    for name, arr in cases.items():
        p = _write(tmp_path, f"{name}.fit", arr)
        data = read_tile(p, 0, H)
        want = fs._frame_rejection_reason(p, (H, W))
        got = fs._frame_rejection_reason(p, (H, W), data=data)
        assert got == want, f"{name}: reader says {want!r}, pre-read says {got!r}"

    rgb = np.stack([
        (1200 + rng.normal(0, 40, (H, W))).clip(0, 65535).astype(np.uint16),
        np.zeros((H, W), np.uint16),
        (1200 + rng.normal(0, 40, (H, W))).clip(0, 65535).astype(np.uint16),
    ])
    p = _write(tmp_path, "rgb_green_black.fit", rgb)
    green = read_rgb_channel(p, 1, 0, H, 0, W)
    want = fs._frame_rejection_reason(p, (H, W), rgb_input=True)
    got = fs._frame_rejection_reason(p, (H, W), rgb_input=True, data=green)
    assert got == want == "constant (all-black) frame"


def test_frame_stats_from_data_is_field_identical_to_the_reader(tmp_path):
    """The pure extraction must reproduce `_frame_stat` exactly (card 56 §3)."""
    policy = ae.ExclusionPolicy()
    rng = np.random.default_rng(5)
    cases = {
        "sky_u16": (1200 + rng.normal(0, 40, (H, W))).clip(0, 65535).astype(np.uint16),
        "sky_f32": (1200 + rng.normal(0, 25, (H, W))).astype(np.float32),
        "rgb": np.stack([(1200 + rng.normal(0, 25, (H, W))) for _ in range(3)])
        .astype(np.float32),
    }
    for name, arr in cases.items():
        p = _write(tmp_path, f"{name}.fit", arr)
        data = read_tile(p, 0, H)
        want = ae._frame_stat(p, (H, W), policy)
        got = ae.frame_stats_from_data(p, data, policy)
        assert got == want, f"{name}: {got} != {want}"


def test_gate_reader_is_never_called_on_the_merged_pass(tmp_path, monkeypatch):
    """No-reread tripwire: the gate's own whole-frame read is gone (C1b).

    `auto_exclusion._frame_stat` is the pre-C1b gate reader; if the merged
    pass ever falls back to it (or anything else calls it during a normal
    run), the frame is being read twice again — fail loudly here.
    """

    def boom(*args, **kwargs):
        raise AssertionError(
            "auto_exclusion._frame_stat re-read a frame — the C1b merged "
            "pass must serve the gate stats from the guard's read"
        )

    monkeypatch.setattr(ae, "_frame_stat", boom)
    rng = np.random.default_rng(7)
    session = tmp_path / "in"
    session.mkdir()
    files = []
    for i, m in enumerate([1200, 1200, 1200, 15000, 1200, 1200]):
        arr = (m + rng.normal(0, 30, (H, W))).clip(0, 65535).astype(np.uint16)
        p = session / f"r_{i}.fit"
        fits.PrimaryHDU(data=arr).writeto(p, overwrite=True)
        files.append(p)
    out = tmp_path / "master.fits"
    fs.stack_fits([str(f) for f in sorted(files)], str(out), device="cpu",
                  workers=1, tile_mb=4, combine="median", normalize="addscale",
                  overwrite=True)
    with fits.open(out) as hdus:
        assert int(hdus[0].header.get("NFRAMES", 0)) == 5, (
            "the R1 exclusion did not fire — the tripwire session changed"
        )
