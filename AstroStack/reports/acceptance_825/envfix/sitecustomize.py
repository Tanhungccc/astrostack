# Agent L acceptance-run environment repair (2026-11-04).
# Machine env: CUDA_PATH -> CUDA toolkit v13.4 (DLL majors 12/13: cufft64_12,
# cudart64_13) but cupy-cuda12x 14.2 needs cufft64_11 / cudart64_12. Python 3.8+
# excludes PATH from ctypes/extension dependent-DLL search, so cupy can only find
# DLLs in dirs registered via os.add_dll_directory (it registers %CUDA_PATH%/bin).
# torch 2.11+cu128 bundles the complete CUDA 12.8 DLL set in torch/lib, which
# satisfies every lib in cupy's _depends.json. Register it before cupy imports.
import os

_TORCH_LIB = os.path.join(
    os.path.dirname(os.__file__), "site-packages", "torch", "lib"
)
if os.path.isdir(_TORCH_LIB):
    try:
        os.add_dll_directory(_TORCH_LIB)
    except OSError:
        pass
