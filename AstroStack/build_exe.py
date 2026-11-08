"""Build a standalone AstroStack.exe with PyInstaller.

Run after ``pip install pyinstaller``::

    PYTHONUTF8=1 python build_exe.py

Bundles the GUI entry point plus all pure-Python CUDA dependencies (CuPy,
cuFFT, cuRAND, NVRTC, cuDNN DLLs are discovered automatically) into
``dist/AstroStack``. Use ``--onefile`` for a single-file executable (slower
startup, bigger temp extraction) -- the default onedir layout is fastest.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def _site_packages() -> Path:
    import site

    candidates = list(site.getsitepackages())
    if hasattr(site, "getusersitepackages"):
        candidates.append(site.getusersitepackages())
    for c in candidates:
        if (Path(c) / "cupy").exists() or (Path(c) / "PySide6").exists():
            return Path(c)
    return Path(candidates[-1])


def collect_cuda_binaries(site_packages: Path):
    """Find NVIDIA CUDA DLLs that CuPy needs at runtime."""
    binaries = []
    # Collect ALL nvidia package DLLs (cublas, cusolver, cusparse, cufft, curand, etc.)
    patterns = (
        "nvidia/*/bin/*.dll",
        "nvidia/*/lib/x64/*.dll",
        "nvidia/*/lib/*.dll",
        "nvidia/*/*/bin/*.dll",  # nested packages
        "cuda/*/bin/*.dll",
    )
    for pattern in patterns:
        for dll in glob.glob(str(site_packages / pattern)):
            # keep the nvidia/... hierarchy inside the bundle
            rel = Path(dll).relative_to(site_packages)
            dest = str(rel.parent)
            binaries.append((dll, dest))
    # CuPy's _environment detects the CUDA tools by locating the nvidia
    # *packages* (needs each package's __init__.py), not just the DLLs.
    # Copy the init files so a frozen bundle passes that detection.
    for init in glob.glob(str(site_packages / "nvidia" / "*" / "__init__.py")):
        rel = Path(init).relative_to(site_packages)
        binaries.append((init, str(rel.parent)))
    # NVRTC compiles in-source kernels: bundle the CUDA headers
    # (cuda_runtime/include, cuda_nvcc/include) so the frozen app compiles
    # against the same 12.x headers it links against.
    for include_dir in (
        site_packages / "nvidia" / "cuda_runtime" / "include",
        site_packages / "nvidia" / "cuda_nvcc" / "include",
    ):
        for hdr in glob.glob(str(include_dir / "*"), recursive=False):
            if Path(hdr).is_file():
                rel = Path(hdr).relative_to(site_packages)
                binaries.append((hdr, str(rel.parent)))
    return binaries


def main() -> int:
    parser = argparse.ArgumentParser(description="Build AstroStack.exe")
    parser.add_argument("--onefile", action="store_true", help="Build a single-file executable")
    parser.add_argument("--clean", action="store_true", help="Remove previous build artifacts")
    parser.add_argument(
        "--with-cli",
        action="store_true",
        help="Also build a console AstroStackCli.exe (CLI entry point)",
    )
    parser.add_argument(
        "--cli-only",
        action="store_true",
        help="Build only the console CLI target (debug iteration)",
    )
    args = parser.parse_args()

    site_packages = _site_packages()
    binaries = collect_cuda_binaries(site_packages)
    print(f"Site-packages: {site_packages}")
    print(f"Bundled CUDA DLLs: {len(binaries)}")

    hidden_imports = [
        "graphlib",
        "cupy",
        "cupy.cuda",
        "cupyx",
        "cupyx.scipy",
        "cupyx.scipy.ndimage",
        "cupy.fft",
        "cupy._core",
        "cupy_backends",
        "cupy_backends.cuda",
        "cupy_backends.cuda.api",
        "PySide6",
        "PySide6.QtWidgets",
        "PySide6.QtGui",
        "PySide6.QtCore",
        "PySide6.QtOpenGL",
        "astropy",
        "astropy.visualization",
        "cv2",
        "scipy",
        "scipy.ndimage",
        "scipy.signal",
        "skimage",
        "skimage.filters",
        "numpy",
        "astrostack",
        "astrostack.gui.main_window",
        "astrostack.integration.pipeline",
        "astrostack.gpu",
        "astrostack.gpu.quality_gpu",
        "astrostack.gpu.registration_gpu",
        "astrostack.gpu.stacking_gpu",
    ]

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", "AstroStack",
        "--windowed",
        "--paths", str(SRC),
        "--hidden-import", "astrostack.gui.main_window",
        "--collect-all", "cupy",
        "--collect-all", "cupyx",
        "--collect-all", "cupy_backends",
        "--collect-all", "astropy",
        "--collect-all", "cv2",
        "--collect-all", "scipy",
        "--collect-all", "skimage",
        "--collect-all", "numpy",
        "--exclude-module", "torch",
    ]
    # PySide6 is NOT collect-all'd: importing QtWidgets/QtGui/QtCore/
    # QtOpenGL lets PyInstaller's PySide6 hook pull exactly those Qt libs +
    # plugins (~200-250 MB), avoiding the ~1.9 GB Addons/WebEngine bulk
    # (R34).  nvidia is NOT collect-all'd either — only the runtime DLLs
    # found by collect_cuda_binaries() are copied (avoids nvcc/cuDNN data,
    # ~2.3 GB).  torch is excluded: only N2V model *training* imports it
    # (lazy, ai/n2v.py) and CuPy finds its CUDA runtime via the nvidia wheels
    # instead; a bundled exe feature-gap would fail loudly, not silently.
    cmd += ["--hidden-import", "PySide6", "--hidden-import", "PySide6.QtWidgets",
            "--hidden-import", "PySide6.QtGui", "--hidden-import", "PySide6.QtCore",
            "--hidden-import", "PySide6.QtOpenGL"]
    cmd += ["--onedir" if not args.onefile else "--onefile"][0:1]
    for imp in hidden_imports:
        cmd += ["--hidden-import", imp]
    for src, dst in binaries:
        cmd += ["--add-binary", f"{src}{os.pathsep}{dst}"]
    cmd += [str(SRC / "astrostack" / "gui" / "main_window.py")]

    if args.clean:
        for folder in ("build", "dist"):
            target = ROOT / folder
            if target.exists():
                shutil.rmtree(target)
        print("Cleaned build/dist")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")

    cli_cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", "AstroStackCli",
        "--console",
        "--paths", str(SRC),
        "--collect-all", "cupy",
        "--collect-all", "cupyx",
        "--collect-all", "cupy_backends",
        "--collect-all", "astropy",
        "--collect-all", "cv2",
        "--collect-all", "scipy",
        "--collect-all", "skimage",
        "--collect-all", "numpy",
        "--exclude-module", "torch",
        "--hidden-import", "astrostack.cli",
        "--hidden-import", "astrostack.gpu.quality_gpu",
        "--hidden-import", "astrostack.gpu.registration_gpu",
        "--hidden-import", "astrostack.gpu.stacking_gpu",
    ]
    for src, dst in binaries:
        cli_cmd += ["--add-binary", f"{src}{os.pathsep}{dst}"]
    for imp in hidden_imports:
        cli_cmd += ["--hidden-import", imp]
    cli_cmd += [str(SRC / "astrostack" / "cli.py")]

    def _run_cli() -> int:
        print("Running CLI build:", " ".join(cli_cmd[:10]), "...")
        rc = subprocess.call(cli_cmd, cwd=str(ROOT), env=env)
        if rc != 0:
            print("PyInstaller CLI build failed", rc)
            return rc
        cli_out = ROOT / "dist" / "AstroStackCli"
        prune_bundle(cli_out)
        print("CLI ->", cli_out / "AstroStackCli.exe")
        return 0

    if args.cli_only:
        print("CLI-only build (GUI skipped)")
        return _run_cli()

    print("Running:", " ".join(cmd[:12]), "...")
    rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
    if rc != 0:
        print("PyInstaller failed", rc)
        return rc

    # PyInstaller already places nvidia/*/bin DLLs under _internal/nvidia/<pkg>/bin.
    out_dir = ROOT / "dist" / ("AstroStack.exe" if args.onefile else "AstroStack")
    target_dir = out_dir.parent if out_dir.suffix == ".exe" else out_dir / "_internal"
    print(f"CUDA DLLs under {target_dir}: {len(list(target_dir.glob('nvidia/*/bin/*.dll')))}")

    # Copy catalogs (siril-master/data) into the bundle
    data_src = ROOT / "siril-master" / "data"
    data_dst = out_dir / "siril-master" / "data"
    if data_src.exists():
        data_dst.mkdir(parents=True, exist_ok=True)
        for f in data_src.iterdir():
            if f.is_file():
                shutil.copy2(f, data_dst / f.name)
        print(f"Copied catalogs to {data_dst}")

    print("\nDone ->", out_dir)
    print("Run:  ", out_dir if args.onefile else out_dir / "AstroStack.exe")
    prune_bundle(out_dir)

    if args.with_cli:
        return _run_cli()
    return 0


def prune_bundle(bundle: Path) -> None:
    """Post-build pruning: drop torch's leftover runtime dir/duplicates.

    ``--exclude-module torch`` removes the package from analysis, but
    PyInstaller still copies torch's ``lib`` DLL set when other analysed
    modules touch it, including cuBLAS 13.x DLLs at the bundle root.  CuPy
    (cuda12x) loads its own 12.x libs from ``nvidia/<pkg>/bin``, so the
    13.x root copies and the torch lib dir are dead weight (~2.3 GB/bundle)
    and ABI-ambiguous.  Keep them out.
    """
    internal = bundle / "_internal"
    torch_lib = internal / "torch"
    if torch_lib.exists():
        shutil.rmtree(torch_lib)
        print(f"Pruned {torch_lib}")
    for stale in ("cublas64_13.dll", "cublasLt64_13.dll"):
        f = internal / stale
        if f.exists():
            f.unlink()
            print(f"Pruned {f}")


if __name__ == "__main__":
    raise SystemExit(main())
