"""Optional ONNX Runtime denoising backend for AstroStack.

Wraps a U-Net (Noise2Astro) model exported to ONNX. Falls back gracefully
when onnxruntime is not installed so the rest of the app keeps working.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from astrostack.errors import StackError

try:
    import onnxruntime as ort  # type: ignore
    _ORT_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    ort = None
    _ORT_AVAILABLE = False


def normalisation_from_sidecar(model_path) -> tuple[str, float]:
    """Read the trained normalisation contract next to an ONNX model.

    Returns ``("sigma", sigma_ref)`` or ``("scale", p99.9)``.  A
    missing/corrupt sidecar used to fall through to ``scale=1.0``, which
    silently denoises at the wrong scale (S8 audit 2026-11-11).  Guessing
    is not allowed: callers must provide a readable sidecar.
    """
    sidecar = Path(model_path).with_suffix(".json")
    if not sidecar.exists():
        raise StackError(
            f"Denoise model sidecar missing: {sidecar}. Cannot determine " 
            "normalisation (sigma_ref/scale); refusing to guess scale=1.0."
        )
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - re-raised as typed
        raise StackError(
            f"Denoise model sidecar is unreadable: {sidecar}: {exc}"
        ) from exc
    if not isinstance(meta, dict):
        raise StackError(f"Denoise model sidecar is not an object: {sidecar}")
    declared = str(meta.get("normalisation", "")).lower()
    if declared:
        norm = declared
    elif "sigma_ref" in meta or "sigma" in meta:
        norm = "sigma"
    elif "scale" in meta:
        norm = "scale"
    else:
        raise StackError(
            f"Denoise sidecar {sidecar} declares no normalisation " 
            "(expected sigma_ref/sigma or scale)."
        )
    if norm == "sigma":
        value = meta.get("sigma_ref", meta.get("sigma"))
    elif norm == "scale":
        value = meta.get("scale")
    elif norm == "noise_conditioned_v10":
        value = meta.get("residual_scale", meta.get("scale"))
    else:
        raise StackError(
            f"Denoise sidecar {sidecar} has unknown normalisation {norm!r}."
        )
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise StackError(
            f"Denoise sidecar {sidecar} has non-numeric {norm} value {value!r}."
        ) from exc
    if not np.isfinite(value) or value <= 0.0:
        raise StackError(
            f"Denoise sidecar {sidecar} has invalid {norm}={value}; must be > 0."
        )
    return norm, value


def wavelet_chroma_denoise(
    chroma: np.ndarray, sky_mask: np.ndarray | None = None,
    k1: float = 2.5, k2: float = 2.0,
) -> np.ndarray:
    """A-trous wavelet shrinkage of the chroma planes — the Siril/PixInsight
    chrominance-denoise look.

    Shallow OSC stacks show dense red/blue chroma speckle that pools into
    oil-stain blotches after the display stretch; faint REAL colour is
    masked.  Block-mean/gaussian only repool the noise.  Wavelet shrinkage
    decomposes chroma by scale and SOFT-THRESHOLDS the fine details
    (1-2 px = pure noise; 4 px = mostly noise) while leaving the base
    (>=8 px — nebula colour, star halos) untouched, so weak colour blends
    smoothly instead of speckling.

    B3-spline a-trous filters; per-scale sigma estimated robustly (MAD)
    over the sky mask; thresholds k1/k2 x sigma, soft (continuous).
    """
    from scipy.ndimage import convolve

    k = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    kern = np.outer(k, k)

    def smooth(x, step):
        # x is a single 2-D plane — scipy.ndimage.convolve requires the
        # kernel and the signal to have the SAME ndim
        kk = np.zeros_like(kern)
        kk[::step, ::step] = kern[::step, ::step]
        return convolve(x, kk, mode="nearest")

    c = chroma.astype(np.float64)
    squeeze = c.ndim == 3
    if squeeze:
        planes = [c[..., i] for i in range(c.shape[2])]
    else:
        planes = [c]
    if sky_mask is None:
        lum = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
        lo, hi = np.percentile(lum, [5, 60])
        sky_mask = (lum > lo) & (lum < hi)
    mask = sky_mask

    done = []
    for plane in planes:
        d1 = plane - smooth(plane, 2)
        c1 = plane - d1
        d2 = c1 - smooth(c1, 4)
        base = c1 - d2
        out = base
        for detail, kk in ((d1, k1), (d2, k2)):
            sig = 1.4826 * np.median(
                np.abs(detail[mask] - np.median(detail[mask]))
            )
            t = kk * max(sig, 1e-6)
            a = np.abs(detail)
            shrunk = np.sign(detail) * np.maximum(a - t, 0.0)
            out = out + shrunk
        done.append(out)
    if squeeze:
        return np.stack(done, axis=-1).astype(np.float32)
    return done[0].astype(np.float32)



class OnnxDenoiser:
    def __init__(self, model_path: str, use_gpu: bool = True) -> None:
        # onnxruntime's CUDA EP needs cuBLAS/cuDNN DLLs; the torch wheel
        # bundles them — make its lib dir visible before session creation.
        try:
            import torch as _torch
            import os as _os
            tlib = Path(_torch.__file__).parent / "lib"
            if tlib.exists():
                _os.add_dll_directory(str(tlib))
                _os.environ["PATH"] = str(tlib) + _os.pathsep + _os.environ.get("PATH", "")
        except Exception:
            pass
        self.model_path = model_path
        self.session = None
        self.input_name = None
        self.output_name = None
        if not _ORT_AVAILABLE:
            raise RuntimeError("onnxruntime is not installed")
        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)
        providers = ["CPUExecutionProvider"]
        if use_gpu:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        # No silent GPU->CPU fallback: if the CUDA EP is not actually
        # serving, fail loud (card 55 §10, research wave 2 must-have).
        if use_gpu and "CUDAExecutionProvider" not in self.session.get_providers():
            raise StackError(
                "onnxruntime session fell back to CPU (CUDAExecutionProvider "
                "unavailable — reinstall onnxruntime-gpu matching CUDA 12.x)"
            )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def available() -> bool:
        return _ORT_AVAILABLE

    @staticmethod
    def default_model_path():
        """Standard model location (~/.astrostack/models), if populated."""
        from astrostack.ai.n2v import MODEL_DIR, MODEL_NAME

        p = MODEL_DIR / MODEL_NAME
        return p if p.exists() else None

    def denoise_tiled(
        self, image: np.ndarray, tile: int = 512, overlap: int = 32,
        scale: float | None = None, mode: str = "rgb",
        chroma_sigma: float = 0.6, chroma_subsample: int = 4,
        sigma: float | None = None, sky: float | None = None,
    ) -> np.ndarray:
        """Denoise a large image tile-by-tile with feathered blending.

        A U-Net cannot take an 8 MP frame in one shot; tiles of ``tile`` px
        with ``overlap`` feather are blended linearly so no seams show.
        ``sigma``/``sky`` implement the Alcyone training contract
        ``z = (x - sky) / sigma`` (sky defaults to the image median, exactly
        like the trainer's per-crop median).  ``scale`` is the LEGACY N2V
        divisor (99.9th percentile) and is only used when ``sigma`` is None.
        Mixing the two measured -154 ADU of bias and a x5 noise increase on a
        real master (2026-11-09).
        ``mode="luma"`` denoises luminance only and leaves the chroma
        difference untouched (colour-preserving; ``chroma_sigma`` is a
        gentle full-res Gaussian on the chroma planes, 0 disables).  The
        net runs on 512-px tiles in both modes.
        """
        arr = np.asarray(image, dtype=np.float32)
        sky_level = None
        # ``is not None and > 0`` (not truthiness): sigma=0 is a bug at the
        # caller, and silently falling through to the legacy ``scale`` divisor
        # would reproduce the -154 ADU contract break this patch fixes.
        if sigma is not None and float(sigma) > 0.0:
            sky_level = (float(np.median(arr[..., 0]))
                         if sky is None else float(sky))
            arr = (arr - sky_level) / float(sigma)
        elif scale:
            arr = arr / scale
        h, w = arr.shape[:2]
        luma = chroma = None
        if mode == "luma":
            luma = (
                0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            ).astype(np.float32)
            chroma = arr - luma[..., None]
            if chroma_subsample or chroma_sigma:
                # wavelet chroma denoise (default) — see helper above;
                # both knobs 0 = raw chroma passthrough (exactness tests)
                L = luma
                lo, hi = np.percentile(L, [5, 60])
                sky = (L > lo) & (L < hi)
                chroma = wavelet_chroma_denoise(chroma, sky)
                # Chroma SUBSAMPLING (JPEG-4:2:0 style): the chroma planes
                # carry at most half resolution after debayer interpolation,
                # and on shallow stacks R/B keep raw noise (~1.8 ADU MAD ->
                # red/blue speckle after the display stretch).  Block-mean at
                # `chroma_subsample` averages that noise 1/subsample^2 while
                # nebula/star colour (large-scale) survives the upscale.
                # Measured on a 48-frame Helix stack: speckle 1.78 -> 0.97.
                from scipy.ndimage import gaussian_filter, zoom

                H, W = chroma.shape[:2]
                f = int(chroma_subsample)
                H4, W4 = (H // f) * f, (W // f) * f
                for c in range(3):
                    ch = chroma[:H4, :W4, c]
                    blk = ch.reshape(H4 // f, f, W4 // f, f).mean(axis=(1, 3))
                    blk = gaussian_filter(blk, 1.0, mode="nearest")
                    up = zoom(blk, f, order=1, mode="nearest")
                    up = (up[:H, :W] if up.shape[0] >= H and up.shape[1] >= W
                          else np.pad(up, ((0, H - up.shape[0]),
                                           (0, W - up.shape[1])), mode="edge"))
                    chroma[..., c] = up
            elif chroma_sigma > 0:
                from scipy.ndimage import gaussian_filter, zoom

                for c in range(3):
                    chroma[..., c] = gaussian_filter(
                        chroma[..., c], chroma_sigma, mode="nearest"
                    )
        out = np.zeros_like(arr)
        weight = np.zeros((h, w, 1), dtype=np.float32)
        step = tile - 2 * overlap
        ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
        xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
        if ys[-1] + tile < h:
            ys.append(h - tile)
        if xs[-1] + tile < w:
            xs.append(w - tile)
        feather = np.ones((tile, tile), dtype=np.float32)
        if overlap > 0:
            ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
            # pixels covered by a SINGLE tile must not get zero weight: the
            # ramp hits 0 exactly at the array border, which blanked a soft
            # dark frame around every denoised output (weight 0 -> out 0)
            ramp = np.clip(ramp, 1e-3, None)
            feather[:overlap, :] *= ramp[:, None]
            feather[-overlap:, :] *= ramp[::-1][:, None]
            feather[:, :overlap] *= ramp[None, :]
            feather[:, -overlap:] *= ramp[::-1][None, :]
        # HALO: a conv net pads at its input border, so a tile's border pixels
        # are not the same as those pixels inside a bigger tile.  Feeding a
        # halo and discarding it makes every kept pixel independent of the
        # tiling.  Measured without it (2026-11-10): interior disagreement
        # between "512 tile inside a 1024 run" and "512 run" was 0.862 ADU,
        # enough to bias faint 8-16 ADU photometry along every seam.
        halo = max(int(overlap), 16) if tile < min(h, w) else 0
        for y in ys:
            for x in xs:
                ya, xa = max(0, y - halo), max(0, x - halo)
                yb, xb = min(h, y + tile + halo), min(w, x + tile + halo)
                t = arr[ya:yb, xa:xb]
                if mode == "luma":
                    # luma through the net in all 3 planes, mean of outputs;
                    # chroma is identical across overlapping tiles so the
                    # feathered average of (dl + chroma) is exact, no seams
                    lt = (
                        0.299 * t[..., 0] + 0.587 * t[..., 1]
                        + 0.114 * t[..., 2]
                    )
                    dl = self.denoise(
                        np.repeat(lt[..., None], 3, axis=2)
                    ).mean(axis=2)
                    d = dl[..., None] + chroma[ya:yb, xa:xb]
                else:
                    d = self.denoise(t)
                oy, ox = y - ya, x - xa
                d = d[oy:oy + tile, ox:ox + tile]
                th = min(tile, h - y)
                tw = min(tile, w - x)
                d = d[:th, :tw]
                f = feather[:th, :tw]
                out[y:y + th, x:x + tw] += d * f[..., None]
                weight[y:y + th, x:x + tw, 0] += f
        out /= np.maximum(weight, 1e-6)
        if sigma is not None and float(sigma) > 0.0:
            out = out * float(sigma) + float(sky_level)
        elif scale:
            out = out * scale
        return out.astype(np.float32)

    def denoise(self, image: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError("ONNX session not initialised")
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("Expected (H, W, 3) float32 image")
        h, w, c = arr.shape
        # HWC -> NCHW
        nchw = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32, copy=False)
        out = self.session.run([self.output_name], {self.input_name: nchw})[0]
        # NCHW -> HWC
        out = np.transpose(out[0], (1, 2, 0)).astype(np.float32, copy=False)
        if out.shape != arr.shape:
            out = out.reshape(h, w, c)
        return out


def resolve_model_path(model_path: Optional[str] = None) -> Optional[str]:
    """Which ONNX model WOULD be served — without creating a session.

    Extracted from :func:`try_create_denoiser` (card 80) so callers can
    run cheap policy gates (like the model-identity check) BEFORE paying
    for onnxruntime session initialisation — measured 75.7 s per finish
    run, wasted whenever the gate then rejected the model.
    """
    if model_path is None:
        model_path = os.environ.get("ASTROSTACK_DENOISE_MODEL")
    if not model_path or not os.path.exists(model_path):
        default = OnnxDenoiser.default_model_path()
        model_path = str(default) if default else None
    return model_path


def try_create_denoiser(model_path: Optional[str] = None, use_gpu: bool = True) -> Optional[OnnxDenoiser]:
    model_path = resolve_model_path(model_path)
    if not model_path:
        return None  # no model installed — callers surface their own prompts
    # A model exists: any failure to serve it is LOUD, never a silent
    # no-op (the old `except Exception: return None` hid GPU failures and
    # made the pipeline silently fall back to NL-means).
    if not _ORT_AVAILABLE:
        raise StackError(
            f"Model exists ({model_path}) but onnxruntime is not installed — "
            "pip install onnxruntime-gpu"
        )
    try:
        return OnnxDenoiser(model_path, use_gpu=use_gpu)
    except StackError:
        raise
    except Exception as exc:
        raise StackError(
            f"Failed to load ONNX denoiser {model_path}: {exc}"
        ) from exc
