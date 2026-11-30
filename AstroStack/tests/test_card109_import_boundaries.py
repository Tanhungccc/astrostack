"""Card 109 — import boundaries: path-probe & lazy, measured in modules.

The directive: cut the NUMBER of modules in ``sys.modules`` (not move
imports around) for the CLI startup, the environment probe and
CPU-only paths, keeping 100 % correctness and the loud fallback
contracts.  Measured on this machine before the card:

- ``import astrostack.cli``: 1492 modules, scipy/cv2/astropy.coordinates
  all loaded;
- ``analyze``'s cold cost carried 3.2 s of first-call imports (scipy 343,
  cupy+cuda 295, astropy.coordinates 169, cv2 94).

Every tripwire here runs in a clean subprocess and cannot skip (S23
family).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")

FAT = ("scipy", "cv2", "cupy", "astropy.coordinates")


def _run(code: str, *, extra_env: dict | None = None) -> str:
    env = {**os.environ, "PYTHONPATH": _SRC}
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def _loaded(code: str, *, extra_env: dict | None = None) -> list[str]:
    tail = "print([m for m in %r if m in sys.modules])" % (FAT,)
    out = _run(code + chr(10) + tail, extra_env=extra_env)
    return eval(out.splitlines()[-1])


def test_cli_entrypoint_does_not_pull_the_fat_families():
    """``astrostack --help`` (the arg parser + the module import) must not
    load scipy / cv2 / cupy / astropy.coordinates: the command modules
    are imported at their USE SITES now (the CLI's own path-probe
    layer)."""
    assert _loaded("import sys; import astrostack.cli; sys.argv=['astrostack','--help']\n"
                   "try:\n    astrostack.cli.main()\nexcept SystemExit:\n    pass") == []


def test_gpu_available_answers_without_importing_cupy():
    """The environment probe must answer from find_spec + the nvcuda
    ctypes probe — ~300 cupy/cuda modules stay out of sys.modules."""
    assert _loaded(
        "import sys; from astrostack.gpu import gpu_available; gpu_available()"
    ) == []
    # and the no-GPU branch (a broken/missing driver) is also cupy-free
    assert _loaded(
        "import sys\n"
        "import astrostack.gpu as g\n"
        "g._probe_result = (False, 'forced by test')\n"
        "assert g.gpu_available() is False\n",
    ) == []


def test_basic_flow_without_the_wcs_check_stays_clean(tmp_path):
    """resolve_frames + plan_for (no WCS trust check) must not touch the
    celestial-coordinates machinery (gate 3).  scipy/cv2 are the brain's
    own detector stack and legitimately load here — this gate is about
    astropy.coordinates only, which entered through quality.analyzer's
    module-level ``from astropy.wcs`` before the card."""
    import numpy as np
    from astropy.io import fits

    frame_dir = tmp_path / "p"
    frame_dir.mkdir()
    fits.PrimaryHDU(np.zeros((16, 16), dtype=np.uint16)).writeto(
        frame_dir / "f0.fit", overwrite=True
    )
    out = _loaded(
        "import sys\n"
        "from pathlib import Path\n"
        "import astrostack.pilot.run as pr\n"
        "frames = pr.resolve_frames(Path(r'%s'))\n"
        "pr.plan_for({'files': [], 'dithered': False})\n"
        % frame_dir
    )
    assert "astropy.coordinates" not in out, out


def test_broken_cupy_import_falls_back_loudly():
    """A package that find_spec sees but that fails at import time (DLL /
    ABI) must surface LOUDLY at the real use — never silently pretend a
    GPU exists, and never crash the availability probe."""
    out = _run(
        "import sys, importlib\n"
        "import astrostack.gpu as g\n"
        "g._probe_result = (True, '')           # the probe says try\n"
        "g._import_tried = False\n"
        "g._cp = None\n"
        "real_import = __import__\n"
        "class Broken:\n"
        "    def find_module(self, name, path=None):\n"
        "        return self if name == 'cupy' else None\n"
        "    def load_module(self, name):\n"
        "        raise ImportError('cupy DLL load failed (simulated)')\n"
        "import importlib.abc\n"
        "class BrokenFinder(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'cupy':\n"
        "            raise ImportError('cupy DLL load failed (simulated)')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BrokenFinder())\n"
        "print('probe:', g.gpu_available())        # the probe itself is clean\n"
        "try:\n"
        "    g.get_cupy()\n"
        "    print('RESULT: silent')\n"
        "except Exception as exc:\n"
        "    print('RESULT: loud', type(exc).__name__, str(exc)[:60])\n"
    )
    assert "probe: True" in out, out
    assert "RESULT: loud RuntimeError" in out, out
    assert "simulated" in out, out


def test_cold_start_is_lighter_than_the_card_108_baseline():
    """The A/B the directive asks for: the CLI entrypoint's module count.
    Baseline (card 108 measurement): 1492 modules.  The budget below is
    the post-card-109 count with a small tolerance — it fails if an
    eager import creeps back in."""
    out = _run("import sys; import astrostack.cli; print(len(sys.modules))")
    count = int(out.splitlines()[-1])
    assert count < 700, f"the CLI entrypoint pulled {count} modules (budget < 700)"

def test_device_probe_is_cupy_free():
    """Card 110: detect_device + the free-VRAM probe answer through NVML
    ctypes — flows must not drag ~290 cupy/cuda modules for a memory
    number."""
    code = chr(10).join([
        "import sys",
        "from astrostack.device import detect_device, _free_vram_mb",
        "detect_device()",
        "_free_vram_mb()",
    ])
    assert _loaded(code) == []
