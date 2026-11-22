# Card 110 — the VRAM probe through NVML ctypes (cupy-free)

Date: 2026-11-22 · Status: **landed** · Lane: AP-21 startup (card 109
§5's first named item).

## 1. What it fixes

`device.detect_device()` and `device._free_vram_mb()` imported cupy
(via `gpu.get_device_info` / a direct `import cupy`) for a MEMORY
NUMBER — the last plumbing-level cupy use in the tile-sizing and
device-detection paths (~290 cupy/cuda modules).

Both now answer through an NVML ctypes probe
(`nvmlInit_v2` -> `nvmlDeviceGetHandleByIndex_v2` ->
`nvmlDeviceGetMemoryInfo` + `nvmlDeviceGetName`), measured on this
machine: name "NVIDIA GeForce RTX 5060 Laptop GPU", 8151 MB total /
7894 MB free — and **cupy stays out of `sys.modules`**.  NVML is the
management library the driver ships; no Python package is needed.

The cupy path remains the FALLBACK (absent/broken NVML) under the
existing loud contracts (doctrine #5) — the probe returning `None` is
the named hand-off.

## 2. The honest boundary of the win

The analysis flow still loads cupy — through the quality scorer's own
GPU fast path (`assess_image_quality` -> `gpu_available` -> the GPU
assessment), which is COMPUTE, not plumbing, and is free in a product
run anyway (the engine loads cupy a few seconds later, card 108's
framing).  What this card saves is the class that never needed cupy:
tile sizing, device detection, and any analysis-only/CPU-only caller
that touches them.

Measured: `detect_device()` + `_free_vram_mb()` are cupy-free (the new
gate); the analysis cold stays 3.5 s because the scorer's compute path
is the remaining importer.

## 3. Gate

`tests/test_card109_import_boundaries.py` (+1):
`test_device_probe_is_cupy_free` — detect_device + the free-VRAM probe
in a clean interpreter leave scipy/cv2/cupy/astropy.coordinates out of
`sys.modules`.  Full suite 2056 passed / 0 failed.
