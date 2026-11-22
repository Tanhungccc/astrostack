"""Card 85 — startup import hygiene of the CLI fixed cost.

The fused-CLI py-spy profile (5.6 s run) put 3.22 s in the GPU capability
probe chain — of which **2.38 s was `import torch` inside
`_register_cuda_dlls`** just to locate torch's bundled CUDA lib dir,
which the site-packages path glob finds without importing anything — and
0.86 s in the eagerly-imported `registration.wcs_bootstrap` chain
(optional machinery, engaged by only some routes).  Both are now
path-first / lazy.  These pins are CPU-runnable tripwires (S23 family):
they fail if an eager import creeps back in on a machine where the cost
is real.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(code: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": _SRC},
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_registration_package_import_is_lazy_about_wcs_bootstrap():
    out = _run(
        "import sys, astrostack.registration as r; "
        "print('astrostack.registration.wcs_bootstrap' in sys.modules)"
    )
    assert out == "False", (
        "importing astrostack.registration must not pull the "
        "wcs_bootstrap plate-solving chain (card 85: 0.86 s of startup)"
    )


def test_wcs_bootstrap_names_still_resolve_lazily():
    out = _run(
        "from astrostack.registration import WCSBootstrapper, wcs_to_header; "
        "import astrostack.registration as r; "
        "print(WCSBootstrapper.__name__, callable(wcs_to_header), "
        "'wcs_to_header' in dir(r))"
    )
    assert out == "WCSBootstrapper True True"


def test_register_cuda_dlls_does_not_import_torch_when_path_discovery_works():
    """The torch lib dir must be found by PATH discovery; `import torch`
    (2.38 s of CUDA-DLL loading) is only a last resort."""
    out = _run(
        "import sys; "
        "from astrostack.gpu import _register_cuda_dlls; "
        "_register_cuda_dlls(); "
        "print('torch' in sys.modules)"
    )
    assert out == "False", (
        "_register_cuda_dlls must not import torch when a torch/lib "
        "directory is discoverable on the site-packages roots"
    )


def test_quality_scorer_import_does_not_pull_the_gpu_stack():
    """Card 108: importing ``assess_image_quality`` (the brain's
    quality scorer) must not import cupy/cuda/cupyx —
    integration.pipeline used to import the GPU stack at module
    level, dragging ~300 cupy/cuda modules (1.2-1.5 s) into every
    analysis run.  Subprocess tripwire (S23 family)."""
    out = _run(
        "import sys; "
        "from astrostack.integration.pipeline import assess_image_quality; "
        "print([m for m in ('cupy', 'cupyx', 'cuda') if m in sys.modules])"
    )
    assert out == "[]", (
        "importing assess_image_quality must not pull the GPU stack; "
        f"got: {out}"
    )
