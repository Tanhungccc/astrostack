"""PHASE 2 probe: GPU cosmetic parity + per-frame timings (Implementation Agent C).

Same real 5-frame set PHASE 1 used (``reports/acceptance_825/frames50``,
first 5).  Measures, on real u16-sourced data:

- bit-exact parity of the GPU median (``_gpu_nanmedian_axis0``) vs the CPU
  numpy sort-based reference and the Numba fast kernel on the actual
  neighbour/cross stacks the cosmetic pass builds (K=8 / K=4 / class
  subgrids);
- bit-exact parity of the registration-path device cosmetic
  (``_cosmetic_mosaic_device``, what ``prepare_registration_luminance``
  runs before phase correlation) vs CPU ``cosmetic_correction(sigma=8)``:
  repaired values AND suspect mask must be bit-identical;
- honest delta report for ``_cosmetic_gpu_batch`` vs CPU (documented to
  differ in rounding);
- per-frame wall times: CPU cosmetic (Numba), GPU batch cosmetic, device
  cosmetic, full GPU green-prep (pattern + cosmetic + superpixel).

Run (repo root):  py -3.13 reports/perf_cpu_gpu/probe_phase2_gpu_cosmetic.py
Writes: ``probe_phase2_gpu_cosmetic.json`` (plus prints).
GPU discipline: strictly sequential, no other GPU processes (caller checks
nvidia-smi first).  ``ASTROSTACK_GPU=auto`` default.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[2]
SRC = REPO / "src"
PROBE_DIR = SCRIPT.parent
FRAMES_DIR = REPO / "reports" / "acceptance_825" / "frames50"
OUT_JSON = PROBE_DIR / "probe_phase2_gpu_cosmetic.json"

sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

import astrostack.cosmetic as _cosmetic  # noqa: E402
from astrostack.cfa import convert_pattern_to_grbg  # noqa: E402
from astrostack.cosmetic import cosmetic_correction  # noqa: E402
from astrostack.fits_stack import _bayer_pattern, _read_image  # noqa: E402

# --------------------------------------------------------------------------
# CPU-only gates (pure Numba numpy path — same as the PHASE 1 "after" run)
# --------------------------------------------------------------------------
_orig_gpu_path_available = _cosmetic._gpu_path_available


def _force_cpu_path():
    _cosmetic._gpu_path_available = lambda: False
    _cosmetic._gpu_nanmedian_axis0 = lambda *a, **k: None
    _cosmetic._cosmetic_gpu = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("CPU-only probe gate")
    )


def _restore_gpu_path():
    _cosmetic._gpu_path_available = _orig_gpu_path_available
    from astrostack.cosmetic import _gpu_nanmedian_axis0, _cosmetic_gpu

    _cosmetic._gpu_nanmedian_axis0 = _gpu_nanmedian_axis0
    _cosmetic._cosmetic_gpu = _cosmetic_gpu


# --------------------------------------------------------------------------
# Reference implementations of _nanmedian_axis0 (numpy sort path)
# --------------------------------------------------------------------------
def _numpy_median_axis0(stack):
    finite = np.isfinite(stack)
    work = np.where(finite, stack, np.inf).astype(np.float32, copy=False)
    work.sort(axis=0)
    counts = finite.sum(axis=0)
    idx_lo = np.maximum((counts - 1) // 2, 0)[None].astype(np.intp)
    idx_hi = (counts // 2)[None].astype(np.intp)
    lo = np.take_along_axis(work, idx_lo, axis=0)[0]
    hi = np.take_along_axis(work, idx_hi, axis=0)[0]
    out = 0.5 * (lo + hi)
    return np.where(counts > 0, out, np.nan).astype(np.float32)


def _neighbour_offsets():
    ys, xs = np.mgrid[-2:3, -2:3]
    keep = ((np.abs(ys) + np.abs(xs)) > 0) & (
        (ys % 2 == 0) & (xs % 2 == 0)
    )
    return list(zip(ys[keep].tolist(), xs[keep].tolist()))


def _build_neighbour_stack(mosaic_f32):
    """Same-colour (8) and cross (4) stacks exactly as cosmetic_correction."""
    height, width = mosaic_f32.shape
    finite = np.isfinite(mosaic_f32)
    padded = np.pad(
        np.where(finite, mosaic_f32, np.nan), 2,
        mode="constant", constant_values=np.nan,
    )
    same = np.stack(
        [
            padded[2 + dy: 2 + dy + height, 2 + dx: 2 + dx + width]
            for dy, dx in _neighbour_offsets()
        ],
        axis=0,
    )
    cross = np.stack(
        [
            padded[1: 1 + height, 2: 2 + width],
            padded[3: 3 + height, 2: 2 + width],
            padded[2: 2 + height, 1: 1 + width],
            padded[2: 2 + height, 3: 3 + width],
        ],
        axis=0,
    )
    return same, cross


def main() -> None:
    paths = sorted(FRAMES_DIR.glob("*.fit"))[:5]
    cfa_patterns = {p: _bayer_pattern(p, None) for p in paths}
    assert all(v is not None for v in cfa_patterns.values()), cfa_patterns

    mosaics_u16 = [_read_image(p, (2160, 3840)) for p in paths]
    shape = mosaics_u16[0].shape
    grbg = [
        convert_pattern_to_grbg(m, cfa_patterns[p])
        for m, p in zip(mosaics_u16, paths)
    ]
    f32 = [np.asarray(m, dtype=np.float32) for m in grbg]

    report = {
        "run_date": "2026-11-06",
        "machine": "Ryzen 9 8940HX, RTX 5060 Laptop 8 GB",
        "frames": f"{len(paths)} real Seestar frames (frames50 first 5), shape {shape}",
        "parity": {},
        "timings_s_per_frame": {},
    }

    # ------------------------------------------------------------------
    # 1. median parity: GPU vs numpy reference vs Numba (bitwise)
    # ------------------------------------------------------------------
    import cupy as cp

    # Standalone probe: mirror the CLI's VRAM-aware pool cap.  NOTE: the
    # first ``gpu_available()``/``get_cupy()`` call (lazily triggered, e.g.
    # inside ``prepare_registration_luminance``) runs astrostack.gpu's
    # import-time cap — min(90% total, tile estimate + headroom) = 512 MiB —
    # which is too tight for these batches.  Force that lazy init FIRST,
    # then raise the cap so it sticks for the rest of the process.
    import astrostack.gpu as _agpu  # noqa: F401
    assert _agpu.gpu_available(), "GPU probe requires a usable CUDA device"
    try:
        cp.get_default_memory_pool().set_limit(size=int(6.5 * 1024 ** 3))
    except Exception:
        pass

    same0, cross0 = _build_neighbour_stack(f32[0])
    parity_stack = {
        "same_8": same0,
        "cross_4": cross0,
    }
    # class subgrid column (N,1) like the colour-class MAD calls
    sub = f32[0][0::2, 0::2].reshape(-1, 1)
    parity_stack["class_subgrid_Nx1"] = sub

    median_summary = {}
    for name, stack in parity_stack.items():
        finite = np.isfinite(stack)
        work = np.where(finite, stack, np.inf).astype(np.float32, copy=False)
        ref = _numpy_median_axis0(stack)
        nu = _cosmetic._fast_nanmedian_axis0(stack) if stack.shape[0] <= 16 else None
        gpu = _cosmetic._gpu_nanmedian_axis0(work, finite)
        assert gpu is not None, f"GPU median returned None for {name}"
        median_summary[name] = {
            "shape": list(stack.shape),
            "gpu_eq_numpy": bool(np.array_equal(gpu, ref, equal_nan=True)),
            "numba_eq_numpy": bool(np.array_equal(nu, ref, equal_nan=True)) if nu is not None else None,
            "gpu_eq_numba": bool(np.array_equal(gpu, nu, equal_nan=True)) if nu is not None else None,
            "finite_frac": round(float(np.mean(finite)), 6),
        }
    report["parity"]["median_axis0_gpu"] = median_summary

    # ------------------------------------------------------------------
    # 2. registration-device cosmetic parity vs CPU cosmetic (sigma=8)
    # ------------------------------------------------------------------
    from astrostack.gpu.registration_gpu import _cosmetic_mosaic_device

    _force_cpu_path()
    cpu_results = []
    for m in f32:
        out, mask = cosmetic_correction(m, sigma=8.0, warm_fraction=0.0)
        cpu_results.append((out, mask))
    _restore_gpu_path()

    dev_parity = {"frames": [], "all_bit_exact": True}
    for i, m in enumerate(f32):
        dev_out = _cosmetic_mosaic_device(cp, cp.asarray(m, dtype=cp.float32), 0.0)
        cp.cuda.Stream.null.synchronize()
        dev_out = cp.asnumpy(dev_out)
        cpu_out, cpu_mask = cpu_results[i]
        # mask parity: replaced set must be identical, repaired values identical
        replaced_ok = bool(np.array_equal(dev_out[cpu_mask], cpu_out[cpu_mask]))
        untouched_ok = bool(np.array_equal(dev_out[~cpu_mask], m[~cpu_mask]))
        n_replaced = int(cpu_mask.sum())
        dev_parity["frames"].append(
            {
                "frame": i,
                "n_replaced_cpu": n_replaced,
                "replaced_values_bit_exact": replaced_ok,
                "untouched_bit_exact": untouched_ok,
            }
        )
        dev_parity["all_bit_exact"] &= replaced_ok and untouched_ok
    report["parity"]["_cosmetic_mosaic_device_vs_cpu"] = dev_parity

    # ------------------------------------------------------------------
    # 3. _cosmetic_gpu_batch delta vs CPU (honest report, documented rounding)
    # ------------------------------------------------------------------
    from astrostack.cosmetic import _cosmetic_gpu_batch

    batch_out, _ = _cosmetic_gpu_batch(np.stack(f32, axis=0), 8.0, 0.0)
    diffs = []
    for i in range(len(f32)):
        d = np.abs(batch_out[i].astype(np.float64) - cpu_results[i][0].astype(np.float64))
        n_diff = int(np.count_nonzero(batch_out[i] != cpu_results[i][0]))
        diffs.append({"frame": i, "pixels_differ": n_diff, "max_abs_diff": float(d.max()) if d.size else 0.0})
    report["parity"]["_cosmetic_gpu_batch_vs_cpu"] = {
        "note": "rounded differently by design (different reduction order); reported for honesty",
        "frames": diffs,
    }

    # ------------------------------------------------------------------
    # 4. timings (per frame, warm, sequential)
    # ------------------------------------------------------------------
    from astrostack.gpu.registration_gpu import prepare_registration_luminance

    def timed(fn, n=len(f32), repeat=3):
        best = 1e30
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            cp.cuda.Stream.null.synchronize()
            dt = time.perf_counter() - t0
            best = min(best, dt)
        return best / n

    # CPU cosmetic (Numba+numpy)
    _force_cpu_path()
    t_cpu = timed(lambda: [cosmetic_correction(m, sigma=8.0, warm_fraction=0.0) for m in f32])
    _restore_gpu_path()

    # GPU batch cosmetic (5 frames, one upload/download)
    t_gpu_batch = timed(lambda: _cosmetic_gpu_batch(np.stack(f32, axis=0), 8.0, 0.0))

    # device cosmetic per frame (registration path step)
    dev_list = [cp.asarray(m, dtype=cp.float32) for m in f32]

    def _dev_cosmetic():
        for d in dev_list:
            _cosmetic_mosaic_device(cp, d, 0.0)

    t_dev_cosmetic = timed(_dev_cosmetic)

    # full green-prep per frame (pattern+cosmetic+superpixel)
    def _prep_frame():
        for i in range(len(f32)):
            prepare_registration_luminance(
                [f32[i]], patterns=[cfa_patterns[paths[i]]],
                saturation_limits=[None], warm_fraction=0.0,
            )

    t_prep = timed(_prep_frame)

    # full green-prep batched (5 frames at once)
    def _prep_batch():
        prepare_registration_luminance(
            f32, patterns=[cfa_patterns[p] for p in paths],
            saturation_limits=[None] * len(f32), warm_fraction=0.0,
        )

    t_prep_batch = timed(_prep_batch)

    report["timings_s_per_frame"] = {
        "cpu_cosmetic_numba": round(t_cpu, 4),
        "gpu_cosmetic_batch": round(t_gpu_batch, 4),
        "gpu_cosmetic_device_reg_path": round(t_dev_cosmetic, 4),
        "gpu_green_prep_per_frame": round(t_prep, 4),
        "gpu_green_prep_batched5": round(t_prep_batch, 4),
        "cpu_cosmetic_phase1_after": 0.7115,
        "cpu_cosmetic_phase1_before_old": 1.9553,
    }

    (PROBE_DIR / "probe_phase2_gpu_cosmetic.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
