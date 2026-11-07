"""Production-wiring tests for the WCS bootstrap CLI path (plan item 10).

The wiring under test: ``cli.main`` stack branch calls
``_wcs_bootstrap_seed`` after input discovery and passes the solved
``wcs_to_header`` block into ``stack_fits(wcs_header=...)``.

T1  no RA/DEC seed in the headers — the feature never ENGAGES: exactly one
    ``wcs_bootstrap`` marker event (``no_header_seed``) and the stack is
    byte-identical (data-array sha256, the bench-canary determinism
    convention) to a direct no-wire ``stack_fits`` call.
T2  RA/DEC present + no catalog patch file — ``no_catalog`` event, the
    stack succeeds WCS-less (feature-level opt-out, per the item-10 card).
T3  RA/DEC + an injected test catalog — ``solved`` event with rms/quads,
    the stack header carries WCSAXES/CRPIX/CRVAL + WCSBOOT=1, and two CLI
    runs are sha256-identical.

The builtin synthetic catalog is used ONLY through the injectable
``load_cached_patch`` monkeypatch (never the production default): the CLI
default stays the real offline Gaia DR3 patch cache.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from astrostack.cli import main
from astrostack.fits_stack import stack_fits
from astrostack.perf import microbench, policy, registry
from astrostack.perf.capability import Fingerprint
from astrostack.celestial.catalogs.gaia_patch import builtin_test_catalog

# ---------------------------------------------------------------------------
# Synthetic scene: the builtin test catalog rendered through a TRUE TAN WCS
# (Seestar geometry 3.74"/px, card 34 §1) so the restricted quad-hash solve
# can succeed against the injected catalog.
# ---------------------------------------------------------------------------

SCALE_ARCSEC = 3.74
SHAPE = (400, 400)
CENTER_RADec = (57.15, 24.11)


def _true_wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [200.0, 200.0]
    wcs.wcs.crval = list(CENTER_RADec)
    wcs.wcs.cd = np.array(
        [[-SCALE_ARCSEC / 3600.0, 0.0], [0.0, SCALE_ARCSEC / 3600.0]]
    )
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _render_scene(seed: int) -> np.ndarray:
    """Render the catalog's bright stars through the true WCS + noise."""
    catalog = builtin_test_catalog(
        center=CENTER_RADec, span_deg=0.9, n_stars=1500
    ).stars
    true = _true_wcs()
    sel = catalog[:, 2] <= 13.0
    sra, sdec, sg = catalog[sel, 0], catalog[sel, 1], catalog[sel, 2]
    pos = np.column_stack(true.all_world2pix(sra, sdec, 0))
    inside = (
        (pos[:, 0] > 12)
        & (pos[:, 0] < SHAPE[1] - 12)
        & (pos[:, 1] > 12)
        & (pos[:, 1] < SHAPE[0] - 12)
    )
    pos, sg = pos[inside], sg[inside]
    fluxes = 10 ** ((13.5 - sg) * 0.4) * 3000.0
    yv, xv = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    img = np.full(SHAPE, 800.0)
    sigma = 1.2
    for (x, y), f in zip(pos, fluxes):
        img += f * np.exp(
            -0.5 * ((xv - x) ** 2 + (yv - y) ** 2) / sigma**2
        ) / (2.0 * math.pi * sigma * sigma)
    rng = np.random.default_rng(seed)
    return (img + rng.normal(0.0, 12.0, SHAPE)).astype(np.float32)


def _write_frames(
    directory: Path, *, with_seed: bool, n: int = 3, seed: int = 23
) -> Path:
    """Write the scene frames; returns the directory (CLI discovery input)."""
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(n):
        hdu = fits.PrimaryHDU(data=_render_scene(seed + index))
        if with_seed:
            hdu.header["RA"] = float(CENTER_RADec[0])
            hdu.header["DEC"] = float(CENTER_RADec[1])
        hdu.writeto(directory / f"f{index}.fit", overwrite=True)
    return directory


# ---------------------------------------------------------------------------
# Isolation: hermetic perf dir (the CLI preflight probe) + no real catalog
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "perf_dir", lambda: tmp_path / "perf")
    monkeypatch.setattr(microbench, "_gpu_ready", lambda: False)
    monkeypatch.setattr(microbench, "bench_op", lambda op, size, device: 0.001)
    monkeypatch.setattr(
        "astrostack.perf.capability.collect_fingerprint",
        lambda: Fingerprint(
            cpu_model="test-cpu",
            cores_physical=4,
            cores_logical=8,
            ram_total_mb=2048,
            dimm_count=None,
            dimm_speed_mts=None,
            channel_estimate="unknown",
            gpu=None,
            gpu_unavailable_reason=None,
            libs={},
            env={},
        ),
    )
    monkeypatch.delenv("ASTROSTACK_PERF_AUTO", raising=False)
    registry.clear_overrides()
    policy.reset_auto_collect()
    registry.end_run()
    yield
    registry.end_run()


def _telemetry_events(out_path: Path) -> list[dict]:
    log = Path(out_path).parent / ".astrostack-telemetry.jsonl"
    if not log.is_file():
        return []
    events = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


def _wcs_events(out_path: Path) -> list[dict]:
    return [
        e for e in _telemetry_events(out_path) if e.get("event") == "wcs_bootstrap"
    ]


def _data_sha256(path: Path) -> str:
    """sha256 of the stack's float32 data array (bench-canary convention).

    Byte-identity is asserted at the DATA level on purpose: the stack
    header stamps ``HISTORY elapsed time: ...`` (wall clock), so whole-file
    bytes can never match across runs — the repo's bitwise determinism
    contract (scripts/bench_canary.py) is the data array.
    """
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            data = getattr(hdu, "data", None)
            if data is not None:
                arr = np.ascontiguousarray(data, dtype=np.float32)
                return hashlib.sha256(arr.tobytes()).hexdigest()
    raise AssertionError(f"no data HDU in {path}")


# ---------------------------------------------------------------------------
# T1 — no RA/DEC seed: feature un-engaged, stack byte-identical to no-wire
# ---------------------------------------------------------------------------


def test_t1_no_header_seed_no_wcs_events_byte_identical(tmp_path):
    frames = _write_frames(tmp_path / "frames", with_seed=False)
    out_cli = tmp_path / "cli" / "stack.fits"
    assert main(["stack", str(frames), str(out_cli), "--device", "cpu",
                 "--overwrite"]) == 0

    events = _wcs_events(out_cli)
    assert len(events) == 1
    assert events[0]["status"] == "no_header_seed"

    # No-wire baseline: the pre-wiring behavior (wcs_header defaults None).
    out_plain = tmp_path / "plain" / "stack.fits"
    stack_fits(sorted(frames.glob("*.fit")), out_plain, device="cpu",
               overwrite=True)
    assert _data_sha256(out_cli) == _data_sha256(out_plain)
    header = fits.getheader(out_cli)
    assert "WCSBOOT" not in header
    assert "WCSAXES" not in header


# ---------------------------------------------------------------------------
# T2 — RA/DEC + no catalog patch: no_catalog event, stack succeeds WCS-less
# ---------------------------------------------------------------------------


def test_t2_seed_but_no_catalog_stack_continues(tmp_path, monkeypatch):
    frames = _write_frames(tmp_path / "frames", with_seed=True)
    # Hermetic cache miss: the patch file never exists for this field.
    monkeypatch.setattr(
        "astrostack.celestial.catalogs.gaia_patch.catalog_cache_path",
        lambda ra, dec, cache_root=None: tmp_path / "cats" / "missing.parquet",
    )
    out = tmp_path / "nocat" / "stack.fits"
    assert main(["stack", str(frames), str(out), "--device", "cpu",
                 "--overwrite"]) == 0

    events = _wcs_events(out)
    assert len(events) == 1
    assert events[0]["status"] == "no_catalog"
    assert events[0]["reason"] == "wcs_no_catalog"
    header = fits.getheader(out)
    assert "WCSBOOT" not in header
    data = fits.getdata(out)
    assert np.isfinite(data).mean() > 0.5


# ---------------------------------------------------------------------------
# T3 — RA/DEC + injected test catalog: solved event + WCS keys + determinism
# ---------------------------------------------------------------------------


def test_t3_injected_catalog_solves_and_stamps_header(tmp_path, monkeypatch):
    frames = _write_frames(tmp_path / "frames", with_seed=True)
    catalog = builtin_test_catalog(
        center=CENTER_RADec, span_deg=0.9, n_stars=1500
    )
    monkeypatch.setattr(
        "astrostack.celestial.catalogs.gaia_patch.load_cached_patch",
        lambda ra, dec, **kwargs: catalog,
    )
    out = tmp_path / "solved" / "stack.fits"
    assert main(["stack", str(frames), str(out), "--device", "cpu",
                 "--overwrite"]) == 0

    events = _wcs_events(out)
    solved = [e for e in events if e.get("status") == "solved"]
    assert len(solved) == 1
    assert "rms_arcsec" in solved[0]
    assert "quads_matched" in solved[0]
    assert solved[0]["rms_arcsec"] < 1.0  # card 34 §9.1 gate

    header = fits.getheader(out)
    assert header["WCSBOOT"] is True
    assert header["WCSAXES"] == 2
    assert header["CRVAL1"] == pytest.approx(CENTER_RADec[0], abs=0.1)
    assert header["CRVAL2"] == pytest.approx(CENTER_RADec[1], abs=0.1)
    assert header["CRPIX1"] == pytest.approx(200.0, abs=1.0)
    assert header["CRPIX2"] == pytest.approx(200.0, abs=1.0)

    # Determinism: a second CLI run (re-solve included) is sha256-identical.
    out2 = tmp_path / "solved2" / "stack.fits"
    assert main(["stack", str(frames), str(out2), "--device", "cpu",
                 "--overwrite"]) == 0
    assert _data_sha256(out2) == _data_sha256(out)


def test_t3b_engaged_but_failed_solve_is_typed_and_non_fatal(
    tmp_path, monkeypatch
):
    """An engaged solve that fails emits a typed reason and stacks on."""
    frames = _write_frames(tmp_path / "frames", with_seed=True)
    # A catalog with far too few stars -> typed WCSBootstrapError at solve.
    starved = builtin_test_catalog(
        center=CENTER_RADec, span_deg=0.001, n_stars=2
    )
    monkeypatch.setattr(
        "astrostack.celestial.catalogs.gaia_patch.load_cached_patch",
        lambda ra, dec, **kwargs: starved,
    )
    out = tmp_path / "failed" / "stack.fits"
    assert main(["stack", str(frames), str(out), "--device", "cpu",
                 "--overwrite"]) == 0

    events = _wcs_events(out)
    assert events and events[-1]["status"] == "failed"
    assert events[-1]["reason"]  # typed reason present
    header = fits.getheader(out)
    assert "WCSBOOT" not in header
    data = fits.getdata(out)
    assert np.isfinite(data).mean() > 0.5
