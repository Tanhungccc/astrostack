"""AP-22: Alcyone v10.3c ONNX denoiser production integration & parity tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.ai.alcyone_v10 import (
    AlcyoneV10Denoiser,
    build_6ch_input,
    compute_soft_star_protect_mask,
    resolve_alcyone_v10_model_path,
    try_create_alcyone_v10_denoiser,
)
from astrostack.ai.onnx_denoise import normalisation_from_sidecar
from astrostack.errors import StackError
from astrostack.integration.services import ServiceOptions, apply_services


def _synth_master_hwc(
    h: int = 192,
    w: int = 192,
    *,
    sky: float = 1200.0,
    noise_sigma: float = 4.0,
    sat_star: bool = False,
    seed: int = 22,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgb = (sky + rng.normal(0.0, noise_sigma, size=(h, w, 3))).astype(np.float32)
    yy, xx = np.indices((h, w), dtype=np.float32)
    for cy, cx, amp in ((48.0, 52.0, 2200.0), (132.0, 140.0, 62000.0 if sat_star else 1600.0)):
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        rgb += amp * np.exp(-r2 / (2.0 * 1.8**2))[..., None]
    return rgb.astype(np.float32)


def test_alcyone_v10_bundle_present_and_sidecar_valid() -> None:
    model_path = resolve_alcyone_v10_model_path()
    assert model_path is not None and model_path.is_file()
    norm, value = normalisation_from_sidecar(model_path)
    assert norm == "noise_conditioned_v10"
    assert value == pytest.approx(4.0)


def test_soft_star_protect_mask_smooth_c1_and_no_noise_false_islands() -> None:
    rng = np.random.default_rng(7)
    sky = rng.normal(0.0, 5.0, size=(128, 128)).astype(np.float32)
    assert float(compute_soft_star_protect_mask(sky).max()) == 0.0

    yy, xx = np.indices((128, 128), dtype=np.float32)
    star = sky + 500.0 * np.exp(-((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / (2.0 * 1.8**2))
    alpha = compute_soft_star_protect_mask(star)
    assert float(alpha[64, 64]) > 0.85
    # Verify smooth radial slope without binary step cliffs
    radial = alpha[64, 64:77]
    max_step_drop = float(np.max(radial[:-1] - radial[1:]))
    assert max_step_drop < 0.25, f"excessive mask drop {max_step_drop:.3f}"


def test_alcyone_v10_cpu_contract_bias_saturation_nan_and_seam() -> None:
    pytest.importorskip("onnxruntime")
    denoiser = try_create_alcyone_v10_denoiser(use_gpu=False)
    assert denoiser is not None
    assert denoiser.device == "cpu"

    img = _synth_master_hwc(256, 256, sat_star=True, seed=2026)
    img[:4, :4, :] = np.nan

    out = denoiser.denoise_tiled(img, tile=128, overlap=32, halo=48, batch_size=2, strength=0.85)
    assert np.isnan(out[:4, :4, :]).all(), "NaN state must be preserved"
    assert np.isfinite(out[4:, 4:, :]).all()

    sky_bias = float(np.nanmedian(out[16:40, 160:220] - img[16:40, 160:220]))
    assert abs(sky_bias) < 0.5, f"sky bias drifted: {sky_bias:+.3f}"
    assert float(out[132, 140].mean()) > 55000.0, "saturated star core must pass through"

    # Seam consistency between two tile configurations on an overlap-heavy field
    clean_patch = _synth_master_hwc(192, 192, sat_star=False, seed=99)
    a = denoiser.denoise_tiled(clean_patch, tile=128, overlap=48, halo=48, batch_size=2)
    b = denoiser.denoise_tiled(clean_patch, tile=192, overlap=48, halo=48, batch_size=1)
    interior_diff = float(np.max(np.abs(a[48:-48, 48:-48] - b[48:-48, 48:-48])))
    assert interior_diff < 0.1, f"tile seam diff {interior_diff:.4f}"


def test_alcyone_v10_cuda_cpu_parity_when_cuda_ep_available() -> None:
    ort = pytest.importorskip("onnxruntime")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDAExecutionProvider unavailable on this host")
    try:
        gpu = try_create_alcyone_v10_denoiser(use_gpu=True)
    except StackError as exc:
        pytest.skip(f"CUDA EP unusable on this host: {exc}")
    cpu = try_create_alcyone_v10_denoiser(use_gpu=False)
    assert gpu is not None and cpu is not None
    assert gpu.device == "cuda"

    img = _synth_master_hwc(192, 192, seed=42)
    out_gpu = gpu.denoise_tiled(img, tile=128, overlap=32, halo=48)
    out_cpu = cpu.denoise_tiled(img, tile=128, overlap=32, halo=48)
    max_diff = float(np.max(np.abs(out_gpu - out_cpu)))
    assert max_diff < 0.05, f"CUDA vs CPU ONNX parity exceeded: {max_diff:.4e}"


def test_services_auto_finish_runs_alcyone_and_honors_double_denoise_gate(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    master = tmp_path / "master.fits"
    hwc = _synth_master_hwc(192, 192, seed=12)
    chw = np.moveaxis(hwc, -1, 0)
    fits.PrimaryHDU(data=chw).writeto(master, overwrite=True)

    res = apply_services(
        master,
        ServiceOptions(auto_finish=True, finish_denoiser="alcyone", export_format="none"),
    )
    assert res.finish_path is not None and res.finish_path.is_file()
    hdr = fits.getheader(res.finish_path)
    assert "ALCYONE-V10" in str(hdr.get("FINCHAIN", ""))

    # Card 81: local_bayes already denoised master -> skip cleanly even with alcyone
    master_lb = tmp_path / "master_lb.fits"
    hdu = fits.PrimaryHDU(data=chw)
    hdu.header["SERVICES"] = "local_bayes"
    hdu.writeto(master_lb, overwrite=True)
    res_lb = apply_services(
        master_lb,
        ServiceOptions(auto_finish=True, finish_denoiser="alcyone", export_format="none"),
    )
    assert res_lb.finish_path is not None
    assert "DENOISE-SKIPPED(local_bayes)" in str(fits.getheader(res_lb.finish_path).get("FINCHAIN", ""))


def test_soft_star_protect_mask_rejects_noisy_nebula_knots_while_keeping_real_stars() -> None:
    rng = np.random.default_rng(109)
    h, w = 256, 256
    yy, xx = np.indices((h, w), dtype=np.float32)
    # Dark sky sigma=3.0 + bright noisy nebula band sigma=12.0 on center disk
    img = rng.normal(100.0, 3.0, size=(h, w)).astype(np.float32)
    neb = ((yy - 128.0) ** 2 + (xx - 128.0) ** 2) < 60.0 ** 2
    img[neb] += 30.0 + rng.normal(0.0, 10.0, size=int(neb.sum())).astype(np.float32)
    # Real bright star embedded inside the noisy nebula at (128, 128)
    img += 600.0 * np.exp(-((yy - 128.0) ** 2 + (xx - 128.0) ** 2) / (2.0 * 1.8 ** 2))

    alpha = compute_soft_star_protect_mask(img)
    assert float(alpha[128, 128]) > 0.85, "real star inside nebula must remain protected"
    # Outside the real star core (r > 10 px inside the noisy nebula), leaks must stay near zero
    rr_star = np.hypot(yy - 128.0, xx - 128.0)
    neb_only = neb & (rr_star > 10.0)
    assert float((alpha[neb_only] > 0.15).mean()) < 0.02, "shot-noise peaks on nebula must not leak into alpha"


def test_alcyone_cuda_no_torch_import_and_following_cosmetic_gpu_no_oom(tmp_path: Path) -> None:
    """Bug #2 regression: CUDA ORT init skips `import torch` and releases VRAM for CuPy cosmetic."""
    import os
    import subprocess
    import sys

    ort = pytest.importorskip("onnxruntime")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDAExecutionProvider unavailable")
    try:
        import cupy as cp  # noqa: F401
    except Exception:
        pytest.skip("CuPy CUDA unavailable")

    model_path = resolve_alcyone_v10_model_path()
    assert model_path is not None

    script = (
        "import sys, time, numpy as np\n"
        "from astrostack.ai.alcyone_v10 import AlcyoneV10Denoiser, resolve_alcyone_v10_model_path\n"
        "from astrostack import cosmetic\n"
        "d = AlcyoneV10Denoiser(resolve_alcyone_v10_model_path(), use_gpu=True)\n"
        "assert 'torch' not in sys.modules, 'torch must not be imported during ORT CUDA init'\n"
        "rgb = np.full((1024, 1024, 3), 1200.0, dtype=np.float32)\n"
        "_ = d.denoise_tiled(rgb, tile=1024, overlap=48, halo=48, batch_size=1, strength=0.85)\n"
        "d.close()\n"
        "notices = []\n"
        "orig = cosmetic._cosmetic_fallback_notice\n"
        "cosmetic._cosmetic_fallback_notice = lambda route, exc: (notices.append((route, str(exc))), orig(route, exc))\n"
        "mosaic = np.full((2080, 3724), 1000.0, dtype=np.float32)\n"
        "mosaic[100, 100] = 50000.0\n"
        "corr, mask = cosmetic.cosmetic_correction(mosaic, sigma=5.0, use_gpu=True)\n"
        "assert not notices, f'unexpected GPU->CPU fallback: {notices}'\n"
        "assert bool(mask[100, 100])\n"
        "print('OK_CUDA_CHAIN')\n"
    )
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_dir + (os.pathsep + prev_pp if prev_pp else "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK_CUDA_CHAIN" in proc.stdout

