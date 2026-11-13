"""N5 — WCS output for the fused engine (card S3 §18).

Contract: the fused route stamps the same caller-solved WCS key block as
the tiled path (card 34): the CLI solves the seed frame ONCE before the
stack (``_wcs_bootstrap_seed``), and ``stack_fused_gpu(wcs_header=...)``
lands the keys verbatim on the stack header.  No solved block means NO
WCS keys — a failed bootstrap must never emit a stale or partial WCS.

The fused engine is CUDA-only, so the CLI-level tests run through the
``--fused-engine`` route with ``--device auto`` (the default GPU posture)
and skip gracefully on a machine without a usable GPU.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from astrostack.celestial.catalogs.gaia_patch import builtin_test_catalog
from astrostack.cli import main
from astrostack.perf import microbench, policy, registry
from astrostack.perf.capability import Fingerprint
from astrostack.stacking.fused_gpu import stack_fused_gpu

# ---------------------------------------------------------------------------
# Shared scene: the builtin test catalog rendered through a TRUE TAN WCS
# (Seestar geometry 3.74"/px, card 34 §1) — same synthetic scene as
# test_wcs_wire.py, but written as CFA frames for the fused engine.
# ---------------------------------------------------------------------------

SCALE_ARCSEC = 3.74
SHAPE = (400, 400)
CENTER_RADec = (57.15, 24.11)


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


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
    """Write the scene frames as CFA frames; returns the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(n):
        hdu = fits.PrimaryHDU(data=_render_scene(seed + index))
        hdu.header["BAYERPAT"] = "GRBG"
        if with_seed:
            hdu.header["RA"] = float(CENTER_RADec[0])
            hdu.header["DEC"] = float(CENTER_RADec[1])
        hdu.writeto(directory / f"f{index}.fit", overwrite=True)
    return directory


# ---------------------------------------------------------------------------
# Isolation: hermetic perf dir (the CLI preflight probe) — same convention
# as test_wcs_wire.py.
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
    return [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _wcs_events(out_path: Path) -> list[dict]:
    return [
        e
        for e in _telemetry_events(out_path)
        if e.get("event") == "wcs_bootstrap"
    ]


# ---------------------------------------------------------------------------
# Unit: the fused engine stamps the WCS block verbatim
# ---------------------------------------------------------------------------


def test_wcs_header_stamps_verbatim_on_the_fused_stack(tmp_path):
    """A solved block lands verbatim on the stack header (card 34)."""
    _cuda_usable_or_skip()
    frames = _write_frames(tmp_path / "frames", with_seed=False)
    paths = sorted(frames.glob("*.fit"))
    wcs_block = {
        "WCSBOOT": (True, "WCS bootstrapped by restricted quad-hash solve"),
        "WCSAXES": (2, "Number of WCS axes"),
        "CTYPE1": ("RA---TAN", "Axis 1 type (TAN projection)"),
        "CTYPE2": ("DEC--TAN", "Axis 2 type (TAN projection)"),
        "CRPIX1": (200.5, "Reference pixel axis 1"),
        "CRPIX2": (200.5, "Reference pixel axis 2"),
        "CRVAL1": (57.15, "RA at reference pixel (deg)"),
        "CRVAL2": (24.11, "DEC at reference pixel (deg)"),
    }
    out = tmp_path / "out.fits"
    stack_fused_gpu(paths, out, wcs_header=wcs_block, overwrite=True)
    header = fits.getheader(out)
    assert header["WCSBOOT"] is True
    assert header["WCSAXES"] == 2
    assert header["CTYPE1"] == "RA---TAN"
    assert header["CRPIX1"] == pytest.approx(200.5)
    assert header["CRVAL1"] == pytest.approx(57.15)
    assert header["CRVAL2"] == pytest.approx(24.11)
    # The stack's own provenance keys survive the stamping.
    assert header["STACKMTH"] == "MEAN"
    assert header["NSTACK"] == len(paths)


def test_wcs_header_none_leaves_no_wcs_keys(tmp_path):
    """No solved block means NO WCS keys — never stale or partial."""
    _cuda_usable_or_skip()
    frames = _write_frames(tmp_path / "frames", with_seed=False)
    paths = sorted(frames.glob("*.fit"))
    out = tmp_path / "out.fits"
    stack_fused_gpu(paths, out, overwrite=True)
    header = fits.getheader(out)
    assert "WCSBOOT" not in header
    assert "WCSAXES" not in header
    assert "CTYPE1" not in header


# ---------------------------------------------------------------------------
# CLI: --fused-engine routes through the same _wcs_bootstrap_seed contract
# ---------------------------------------------------------------------------


def test_cli_fused_engine_no_header_seed_unengaged(tmp_path):
    """No RA/DEC seed -> the feature never ENGAGES: marker event, WCS-less."""
    _cuda_usable_or_skip()
    frames = _write_frames(tmp_path / "frames", with_seed=False)
    out = tmp_path / "cli" / "stack.fits"
    assert main(["stack", str(frames), str(out), "--fused-engine",
                 "--overwrite"]) == 0
    events = _wcs_events(out)
    assert len(events) == 1
    assert events[0]["status"] == "no_header_seed"
    header = fits.getheader(out)
    assert "WCSBOOT" not in header
    assert "WCSAXES" not in header
    assert header["STACKMTH"] == "MEAN"
    assert header["NSTACK"] == 3


def test_cli_fused_engine_injected_catalog_solves_and_stamps_header(
    tmp_path, monkeypatch
):
    """RA/DEC + injected catalog -> solved event + WCS keys on the header."""
    _cuda_usable_or_skip()
    frames = _write_frames(tmp_path / "frames", with_seed=True)
    catalog = builtin_test_catalog(
        center=CENTER_RADec, span_deg=0.9, n_stars=1500
    )
    monkeypatch.setattr(
        "astrostack.celestial.catalogs.gaia_patch.load_cached_patch",
        lambda ra, dec, **kwargs: catalog,
    )
    out = tmp_path / "solved" / "stack.fits"
    assert main(["stack", str(frames), str(out), "--fused-engine",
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


def test_cli_fused_engine_seed_but_no_catalog_continues(tmp_path, monkeypatch):
    """RA/DEC + missing catalog patch -> no_catalog event, stack succeeds."""
    _cuda_usable_or_skip()
    frames = _write_frames(tmp_path / "frames", with_seed=True)
    monkeypatch.setattr(
        "astrostack.celestial.catalogs.gaia_patch.catalog_cache_path",
        lambda ra, dec, cache_root=None: tmp_path / "cats" / "missing.parquet",
    )
    out = tmp_path / "nocat" / "stack.fits"
    assert main(["stack", str(frames), str(out), "--fused-engine",
                 "--overwrite"]) == 0
    events = _wcs_events(out)
    assert len(events) == 1
    assert events[0]["status"] == "no_catalog"
    header = fits.getheader(out)
    assert "WCSBOOT" not in header
    data = fits.getdata(out)
    assert np.isfinite(data).mean() > 0.5
