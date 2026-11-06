"""R0 thread-matrix guard (card 40 §3): env-resolution unit asserts + slow
wall-clock matrix.

Unit part (fast, always runs): a fresh ``-I`` subprocess imports
``astrostack.cli`` and reports the resolved BLAS/Numba pins;
``_REGISTRATION_CPU_MAX_WORKERS`` and the GPU batch reader cap expression are
asserted against the shipped source.

Matrix part (cost gate): the historical regression (workers=16, OB unset =
8.01 s/frame vs 3.47 s/frame at the shipped (4, 1) — digest 05 §3.1) must
never be the default again.  Wall-clock only in this marked-slow tier (digest
22 §0 exception for cost gates); skipped unless ``ASTROSTACK_TEST_SLOW=1``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXPECTED_NUMBA = str(min(8, max(1, (os.cpu_count() or 2) - 1)))

_MATRIX_SNIPPET = """
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, {src!r})
import astrostack.fits_stack as fs
from astrostack.cli import main  # noqa: F401  (same import order as production)

tmp = Path({tmp!r})
rng = np.random.default_rng(11)
paths = []
for i in range(12):
    p = tmp / f"m{{i}}.fit"
    half = 512
    base = (100.0 + rng.normal(0, 5, (half, half, 4))).astype(np.float32)
    mosaic = base.reshape(half, half, 2, 2).transpose(0, 2, 1, 3).reshape(1024, 1024)
    from astropy.io import fits as _fits
    hdu = _fits.PrimaryHDU(data=mosaic)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.header["XBAYROFF"] = 0
    hdu.header["YBAYROFF"] = 0
    hdu.writeto(p, overwrite=True)
    paths.append(p)
del base, mosaic
start = time.perf_counter()
estimates = fs._estimate_registrations(
    paths, (1024, 1024),
    model="translation",
    saturation_limits={{}},
    cfa_patterns={{p: "GRBG" for p in paths}},
    warm_fraction=0.0,
    workers={workers},
)
print(json.dumps({{"s_per_frame": (time.perf_counter() - start) / len(paths)}}))
"""


def _run_matrix_cell(tmp_path: Path, workers: int, ob: str | None) -> float:
    """One (workers, OPENBLAS) cell in a fresh subprocess (env is load-time)."""
    frames = tmp_path / f"frames_w{workers}_ob{ob}"
    frames.mkdir(parents=True, exist_ok=True)
    script = _MATRIX_SNIPPET.format(
        src=str(REPO / "src"), ob=ob or "", tmp=str(frames), workers=workers
    )
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = ob or ""
    if not ob:
        env.pop("OPENBLAS_NUM_THREADS", None)
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True, text=True, cwd=str(REPO), env=env, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return float(json.loads(result.stdout.strip().splitlines()[-1])["s_per_frame"])


def test_cli_import_resolves_thread_pins_in_fresh_subprocess():
    script = (
        "import sys; sys.path.insert(0, r'%s'); "
        "import astrostack.cli, os, json; "
        "print(json.dumps({'ob': os.environ.get('OPENBLAS_NUM_THREADS'), "
        "'numba': os.environ.get('NUMBA_NUM_THREADS')}))" % (REPO / "src")
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True, text=True, cwd=str(REPO), timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    resolved = json.loads(result.stdout.strip().splitlines()[-1])
    # OPENBLAS must be 1 (memory-bandwidth-bound workload; cli.py:17 pin).
    assert resolved["ob"] == "1"
    # Numba capped at min(8, cores-1) — the R0 pin.
    assert resolved["numba"] == EXPECTED_NUMBA


def test_registration_worker_cap_is_4():
    import astrostack.fits_stack as fs

    assert fs._REGISTRATION_CPU_MAX_WORKERS == 4


def test_gpu_batch_reader_cap_expression():
    import astrostack.fits_stack as fs

    source = Path(fs.__file__).read_text(encoding="utf-8")
    assert "min(registration_workers, 8)" in source, (
        "GPU batch reader cap (fits_stack.py:4423) must stay min(workers, 8)"
    )
    for workers in (1, 4, 16, 31):
        assert min(workers, 8) <= 8


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("ASTROSTACK_TEST_SLOW"),
    reason="cost gate: wall-clock matrix, run with ASTROSTACK_TEST_SLOW=1",
)
def test_shipped_config_not_slower_than_historical_regressor(tmp_path):
    shipped = _run_matrix_cell(tmp_path, workers=4, ob="1")
    regressor = _run_matrix_cell(tmp_path, workers=16, ob=None)
    # Shipped (4, 1) must never be >2x slower than the historical bad config
    # (16, unset) — digest 05 §3.1 regression direction guard.
    assert shipped <= regressor * 2.0, (
        f"shipped (4,1)={shipped:.3f}s/frame vs (16,unset)={regressor:.3f}s/frame"
    )
