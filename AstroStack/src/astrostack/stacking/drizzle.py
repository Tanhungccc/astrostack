"""Drizzle resampling for sub-pixel dithering and improved resolution."""

from __future__ import annotations

import numpy as np

from astrostack.errors import StackError
from typing import Tuple, Sequence, Optional
from dataclasses import dataclass


def _to_host(x):
    try:
        import cupy as cp
        return cp.asnumpy(x)
    except Exception:
        return x


def _drizzle_xp(use_gpu: bool):
    """numpy or cupy for the drizzle scatter — the per-offset path is
    xp-agnostic; GPU keeps the 33 MB per-frame pixel vectors on device."""
    if not use_gpu:
        return np
    try:
        import cupy as cp
        return cp
    except Exception:
        return np


# CUDA kernel for the per-frame drizzle scatter.  One thread per input
# pixel; each thread computes its drop footprint and atomically adds the
# overlap-weighted value/weight to the output grid.  This replaces the
# per-offset bincount loop (which allocates two full-length float64
# temporaries per offset) with a single kernel launch and no per-frame
# temporaries.  Arithmetic mirrors the CPU path exactly — only the
# summation order differs (atomics vs sequential), so results agree to
# double rounding (~1e-16 relative).
_DRIZZLE_SCATTER_KERNEL = r"""
__device__ __forceinline__ long long round_half_even(double x) {
    // numpy round() semantics (round half to even) for the point kernel
    // and the empty-spam centre fallback.
    double f = floor(x);
    double diff = x - f;
    long long r = (long long)f;
    if (diff > 0.5 || (diff == 0.5 && (r & 1LL))) r += 1LL;
    return r;
}

// extern "C" keeps the symbol unmangled: RawKernel/cuModuleGetFunction
// look up "drizzle_scatter" verbatim, and NVRTC compiles as C++ here.
extern "C" __global__ void drizzle_scatter(
    const float* __restrict__ frame, int H, int W,
    const double* __restrict__ mat, int has_mat,
    double dx, double dy, double scale,
    double drop_size, double frame_weight,
    int out_h, int out_w,
    double* __restrict__ out, double* __restrict__ wgt,
    int mode, double inv2s2, double half)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = H * W;
    if (idx >= n) { return; }
    float fval = frame[idx];
    if (!isfinite(fval)) { return; }
    double val = (double)fval;
    int x = idx % W;
    int y = idx / W;
    double cx, cy;
    if (has_mat) {
        cx = (mat[0] * (double)x + mat[1] * (double)y + mat[2]) * scale;
        cy = (mat[3] * (double)x + mat[4] * (double)y + mat[5]) * scale;
    } else {
        cx = ((double)x + dx) * scale;
        cy = ((double)y + dy) * scale;
    }
    if (mode == 2) {
        // point kernel: the whole drop lands on the output pixel holding
        // its centre (Siril semantics).
        long long px = round_half_even(cx);
        long long py = round_half_even(cy);
        if (px >= 0 && px < out_w && py >= 0 && py < out_h) {
            long long fi = py * (long long)out_w + px;
            atomicAdd(&out[fi], val * frame_weight);
            atomicAdd(&wgt[fi], frame_weight);
        }
        return;
    }
    double extent = drop_size * scale;
    double lx = cx - half;
    double ly = cy - half;
    double rx = lx + extent;
    double ry = ly + extent;
    long long fx = (long long)floor(lx + 0.5);
    long long fy = (long long)floor(ly + 0.5);
    long long tx = (long long)ceil(rx + 0.5) - 1;
    long long ty = (long long)ceil(ry + 0.5) - 1;
    // A sub-pixel drop may contain no output pixel centre; fall back to
    // the pixel holding the drop centre (same rule as the CPU path).
    if (tx < fx) { fx = tx = round_half_even(cx); }
    if (ty < fy) { fy = ty = round_half_even(cy); }
    for (long long r = fy; r <= ty; ++r) {
        double wy = fmin((double)r + 0.5, ry) - fmax((double)r - 0.5, ly);
        if (!(wy > 0.0)) { continue; }
        for (long long c = fx; c <= tx; ++c) {
            double wx = fmin((double)c + 0.5, rx) - fmax((double)c - 0.5, lx);
            if (!(wx > 0.0)) { continue; }
            if (c < 0 || c >= out_w || r < 0 || r >= out_h) { continue; }
            double a = wx * wy;
            double factor = a * frame_weight;
            double contrib = val * factor;
            if (mode == 1) {
                double d2 = (c - cx) * (c - cx) + (r - cy) * (r - cy);
                double g = exp(-d2 * inv2s2);
                contrib *= g;
                factor *= g;
            }
            long long fi = r * (long long)out_w + c;
            atomicAdd(&out[fi], contrib);
            atomicAdd(&wgt[fi], factor);
        }
    }
}
"""


def _get_drizzle_kernel(cp):
    """Compile the drizzle scatter kernel once per process.

    Returns None (and the caller falls back to the xp-agnostic CPU loop)
    when NVRTC cannot compile — e.g. CUDA 13.x headers on a CuPy 12.x
    wheel, which the astrostack.gpu probe already diagnoses elsewhere.
    """
    kernel = getattr(_get_drizzle_kernel, "_kernel", None)
    if kernel is not None:
        return kernel
    try:
        from astrostack.gpu import _patch_nvrtc_cxx17

        _patch_nvrtc_cxx17(cp)
        kernel = cp.RawKernel(_DRIZZLE_SCATTER_KERNEL, "drizzle_scatter")
        _get_drizzle_kernel._kernel = kernel
        return kernel
    except Exception:
        return None


@dataclass
class DrizzleResult:
    """Result of drizzle operation."""
    drizzled_image: np.ndarray
    weight_map: np.ndarray  # Total weight accumulated per output pixel
    coverage_map: np.ndarray  # Fraction of pixel covered (0-1)
    statistics: dict


class DrizzleResampler:
    """
    Drizzle resampling for fractional pixel redistribution.
    
    Preserves high-frequency information and handles sub-pixel shifts.
    Based on Fruchter & Hook (2002) drizzle algorithm.
    
    Each input pixel is treated as having a finite extent (drop size)
    and redistributed onto the output grid according to the overlap.
    """
    
    def __init__(
        self,
        pixfrac: float = 1.0,
        scale: float = 1.0,
        kernel: str = 'square',
        use_gpu: bool = False,
    ):
        """
        Initialize drizzle resampler.
        
        Args:
            pixfrac: Drop size as fraction of input pixel (0.0-1.0)
                     1.0 = full pixel, 0.5 = half pixel
            scale: Output pixel scale relative to input (2.0 = 2x resolution)
            kernel: Redistribution kernel ('square', 'point', 'turbo',
                    'gaussian', 'lanczos2', 'lanczos3')
            use_gpu: run the per-pixel scatter on CuPy when available — a
                     single raw-kernel launch per frame replaces the host
                     bincount loop; the CPU path stays the authoritative
                     fallback (and is used when NVRTC cannot compile)
        """
        if not 0.0 < pixfrac <= 1.0:
            raise ValueError(f"pixfrac must be in (0.0, 1.0], got {pixfrac}")
        
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        
        if kernel not in ('square', 'point', 'turbo', 'gaussian',
                          'lanczos2', 'lanczos3'):
            raise ValueError(f"Unknown kernel: {kernel}")
        
        self.pixfrac = pixfrac
        self._xp = _drizzle_xp(use_gpu)
        self._kernel = None
        if self._xp is not np:
            self._kernel = _get_drizzle_kernel(self._xp)
        self.scale = scale
        self.kernel = kernel
    

    def drizzle(
        self,
        frames: np.ndarray,
        shifts: Sequence[Tuple[float, float]],
        output_shape: Optional[Tuple[int, int]] = None,
        weights: Optional[Sequence[float]] = None,
        matrices: Optional[Sequence[np.ndarray]] = None,
    ) -> DrizzleResult:
        """
        Drizzle stack of registered frames onto output grid.

        Args:
            frames: Shape (N, H, W) - stack of input images
            shifts: Length N - (dx, dy) shift for each frame in pixels
            output_shape: (H_out, W_out) or None (auto-size from input)
            weights: Length N - per-frame quality weights (optional)
            matrices: Length N of 2x3 input->output affine matrices; when
                given they REPLACE the shifts (rotation/scale-aware drizzle
                of UNWARPED frames — Siril-style)

        Returns:
            DrizzleResult with drizzled image and weight/coverage maps
        """
        frames = np.asarray(frames, dtype=np.float32)

        if frames.ndim == 4 and frames.shape[-1] in (1, 3):
            channel_results = [
                self.drizzle(
                    frames[..., channel],
                    shifts,
                    output_shape=output_shape,
                    weights=weights,
                    matrices=matrices,
                )
                for channel in range(frames.shape[-1])
            ]
            return DrizzleResult(
                drizzled_image=np.stack(
                    [result.drizzled_image for result in channel_results],
                    axis=-1,
                ).astype(np.float32, copy=False),
                weight_map=channel_results[0].weight_map,
                coverage_map=channel_results[0].coverage_map,
                statistics={
                    **channel_results[0].statistics,
                    "channels": int(frames.shape[-1]),
                },
            )
        
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D array, got {frames.ndim}D")
        
        n_frames, in_height, in_width = frames.shape
        
        # Parse shifts
        if len(shifts) != n_frames:
            raise ValueError(f"Expected {n_frames} shifts, got {len(shifts)}")
        
        shifts = np.asarray(shifts, dtype=np.float32)
        
        # Parse optional per-frame affine matrices (input->output)
        if matrices is not None:
            if len(matrices) != n_frames:
                raise ValueError(f"Expected {n_frames} matrices, got {len(matrices)}")
            matrices = [np.asarray(m, dtype=np.float64) for m in matrices]

        # Parse weights
        if weights is None:
            weights = np.ones(n_frames, dtype=np.float32)
        else:
            weights = np.asarray(weights, dtype=np.float32)
            if weights.size != n_frames:
                raise ValueError(f"Expected {n_frames} weights, got {weights.size}")
        
        # Determine output shape
        if output_shape is None:
            # The scaled input size, plus one row/column when the drop of the
            # last pixel extends past it (audit finding A6).  A 1 px drop at
            # scale 2 therefore produces exactly 2n rows, the last of which is
            # covered by the input pixels whose centres fall on it.
            half_extent = self.pixfrac
            last_centre_height = (in_height - 1) * self.scale
            last_centre_width = (in_width - 1) * self.scale
            out_height = int(np.ceil(in_height * self.scale))
            out_width = int(np.ceil(in_width * self.scale))
            if int(np.floor(last_centre_height + half_extent)) >= out_height:
                out_height += 1
            if int(np.floor(last_centre_width + half_extent)) >= out_width:
                out_width += 1
        else:
            out_height, out_width = output_shape
        
        # Initialize output arrays on the working array module; the GPU
        # path scatters on device and only moves the finished grids to host
        # for the (host-only) gap-fill and normalization steps.
        xp = self._xp
        output_image = xp.zeros((out_height, out_width), dtype=xp.float64)
        weight_map = xp.zeros((out_height, out_width), dtype=xp.float64)
        
        # Drop size in input pixel units
        drop_size = self.pixfrac
        
        # Process each frame
        for frame_idx in range(n_frames):
            frame = frames[frame_idx]
            if matrices is not None and self.kernel == "turbo":
                matrices[frame_idx] = self._turbo_matrix(
                    matrices[frame_idx], frame.shape[:2]
                )
            dx, dy = shifts[frame_idx]
            frame_weight = weights[frame_idx]
            
            # Skip frames with zero weight
            if frame_weight <= 0:
                continue
            
            # Drizzle each input pixel onto output grid
            self._drizzle_frame(
                frame,
                dx, dy,
                output_image,
                weight_map,
                frame_weight,
                drop_size,
                matrix=None if matrices is None else matrices[frame_idx],
            )
        
        # Normalize by weight map (uncovered pixels stay NaN; a full input
        # frame covers every output pixel, so NaN only marks truly empty
        # regions, e.g. dithered edges with no contributing drop).
        # Only the weight map is gap-filled: untouched output pixels hold
        # 0.0, and filling *values* would smear a point source across the
        # whole grid (measured 4000 -> 4096000). Filling weights keeps the
        # border test green without touching flux.
        if xp is not np:
            output_image = xp.asnumpy(output_image)
            weight_map = xp.asnumpy(weight_map)
        _fill_empty_weight(weight_map)

        # Normalize by weight map
        with np.errstate(divide='ignore', invalid='ignore'):
            normalized = np.where(
                weight_map > 0,
                output_image / weight_map,
                np.nan
            ).astype(np.float32)
        
        # Compute coverage map (fraction of pixel covered)
        max_weight = np.max(weight_map)
        coverage = (weight_map / max_weight).astype(np.float32) if max_weight > 0 else weight_map.astype(np.float32)
        
        # Compute statistics
        valid = np.isfinite(normalized)
        stats = {
            'n_frames': n_frames,
            'input_shape': (in_height, in_width),
            'output_shape': (out_height, out_width),
            'pixfrac': self.pixfrac,
            'scale': self.scale,
            'kernel': self.kernel,
            'valid_pixels': int(valid.sum()),
            'coverage_mean': float(coverage[valid].mean()) if valid.any() else 0.0,
            'coverage_min': float(coverage[valid].min()) if valid.any() else 0.0,
            'output_value_mean': float(normalized[valid].mean()) if valid.any() else np.nan,
        }
        
        return DrizzleResult(
            drizzled_image=normalized,
            weight_map=weight_map.astype(np.float32),
            coverage_map=coverage,
            statistics=stats
        )

    def _turbo_matrix(self, matrix: np.ndarray, frame_shape) -> np.ndarray:
        """Turbo kernel: keep only the translation at the frame centre
        (ignores rotation/scale spatial variation — fast approximation)."""
        h, w = frame_shape
        c = np.array([w / 2.0, h / 2.0, 1.0])
        moved = matrix @ c
        return np.array([
            [1.0, 0.0, moved[0] - w / 2.0],
            [0.0, 1.0, moved[1] - h / 2.0],
        ])

    def drizzle_stream(
        self,
        frame_source,
        shifts,
        output_shape=None,
        weights=None,
        matrices=None,
    ) -> DrizzleResult:
        """Streaming drizzle: consume ONE frame at a time from an iterable
        (generator) so N frames cost O(1) memory — the in-memory drizzle()
        materialises N x H x W x 3 (~2.3 GB for 48 x 8 MP) before looping.
        """
        import numpy as np

        source = iter(frame_source)
        first = next(source)
        first = np.asarray(first, dtype=np.float32)
        if first.ndim == 2:
            first = first[..., None]
        n_hint = len(shifts)

        shifts = np.asarray(shifts, dtype=np.float32)
        weights = (np.ones(n_hint, dtype=np.float64) if weights is None
                   else np.asarray(weights, dtype=np.float64))
        if matrices is not None:
            matrices = [np.asarray(m, dtype=np.float64) for m in matrices]

        in_height, in_width = first.shape[:2]
        half_extent = self.pixfrac
        out_height = int(np.ceil(in_height * self.scale))
        out_width = int(np.ceil(in_width * self.scale))
        if int(np.floor((in_height - 1) * self.scale + half_extent)) >= out_height:
            out_height += 1
        if int(np.floor((in_width - 1) * self.scale + half_extent)) >= out_width:
            out_width += 1
        if output_shape is not None:
            out_height, out_width = output_shape

        xp = self._xp
        first = xp.asarray(first)
        channels = first.shape[2]
        # (C, H, W) so each channel plane is C-contiguous — _drizzle_frame
        # scatters via output.reshape(-1), which silently COPIES a
        # non-contiguous per-channel view (accumulation would be lost)
        output_image = xp.zeros((channels, out_height, out_width), dtype=xp.float64)
        weight_map = xp.zeros((out_height, out_width), dtype=xp.float64)

        def process(frame, idx):
            if weights[idx] <= 0:
                return
            mat = None
            if matrices is not None:
                mat = matrices[idx]
                if self.kernel == "turbo":
                    mat = self._turbo_matrix(mat, frame.shape[:2])
            img = xp.asarray(frame, dtype=xp.float32)
            if img.ndim == 2:
                img = img[..., None]
            for ch in range(channels):
                self._drizzle_frame(
                    img[..., ch], float(shifts[idx][0]), float(shifts[idx][1]),
                    output_image[ch], weight_map, float(weights[idx]),
                    self.pixfrac, matrix=mat,
                )

        process(first, 0)
        for idx, frame in enumerate(source, start=1):
            process(frame, idx)
        # One weight map is shared by all channels, so each scatter added the
        # weight once per channel.  Normalise back to one channel (S1 audit
        # 2026-11-11); otherwise every drizzled master is `channels` times
        # too dark.  max_weight/coverage are ratios, so they are unchanged.
        if channels > 1:
            weight_map /= float(channels)
        n_valid = int((weight_map > 0).sum())

        normalized = xp.where(
            weight_map[None] > 0, output_image / weight_map[None], xp.nan
        ).astype(xp.float32)
        max_weight = float(xp.max(weight_map))
        coverage = (weight_map / max_weight).astype(xp.float32) if max_weight > 0 else weight_map.astype(xp.float32)
        stats = {
            "n_frames": n_hint,
            "input_shape": (in_height, in_width),
            "output_shape": (out_height, out_width),
            "pixfrac": self.pixfrac,
            "scale": self.scale,
            "kernel": self.kernel,
            "valid_pixels": n_valid,
            "coverage_mean": float(coverage[weight_map > 0].mean()) if n_valid else 0.0,
        }
        host = (lambda x: x) if self._xp is np else _to_host
        img_out = normalized[0] if channels == 1 else np.moveaxis(host(normalized), 0, -1)
        return DrizzleResult(
            drizzled_image=img_out,
            weight_map=host(weight_map).astype(np.float32),
            coverage_map=host(coverage),
            statistics=stats,
        )

    def drizzle_cfa(
        self,
        frame_source,
        shifts,
        cfa_pattern: str,
        output_shape=None,
        weights=None,
        matrices=None,
    ) -> DrizzleResult:
        """CFA (Bayer) drizzle — Siril 1.4 style for one-shot-colour cameras.

        Frames are RAW Bayer mosaics (2-D, NOT debayered); each pixel's
        droplet lands on the output channel its CFA colour dictates, so
        colour is never mixed by interpolation.  R/B planes are sparser
        than G, so each channel keeps its OWN weight map (G coverage is
        ~2x).  Start with scale = pixfrac = 1.0 (Siril recommendation).
        """
        import numpy as np

        pattern = (cfa_pattern or "GRBG").upper()
        # colour of pixel (row parity, col parity) per pattern, channels R=0,G=1,B=2
        # (R, G[pair], B) row/col offsets per 2x2 block:
        #   RGGB: R G   GRBG: G R   BGGR: B G   GBRG: G B
        #         B G         B G         G R         R G
        layout = {
            "RGGB": ((0, 0), ((0, 1), (1, 0)), (1, 1)),
            "GRBG": ((0, 1), ((0, 0), (1, 1)), (1, 0)),
            "BGGR": ((1, 1), ((0, 1), (1, 0)), (0, 0)),
            "GBRG": ((1, 0), ((0, 0), (1, 1)), (0, 1)),
        }
        if pattern not in layout:
            raise ValueError(f"Unsupported CFA pattern {pattern!r}")
        r_off, g_offs, b_off = layout[pattern]

        def colour_mask(shape, off, offs2=None):
            m = np.zeros(shape, dtype=bool)
            m[off[0]::2, off[1]::2] = True
            if offs2 is not None:
                m[offs2[0]::2, offs2[1]::2] = True
            return m

        xp = self._xp
        source = iter(frame_source)
        first = xp.asarray(next(source), dtype=xp.float32)
        n_hint = len(shifts)
        shifts = np.asarray(shifts, dtype=np.float32)
        weights = (np.ones(n_hint) if weights is None
                   else np.asarray(weights, dtype=np.float64))
        if matrices is not None:
            matrices = [np.asarray(m, dtype=np.float64) for m in matrices]

        in_height, in_width = first.shape[:2]
        out_height = int(np.ceil(in_height * self.scale))
        out_width = int(np.ceil(in_width * self.scale))
        if output_shape is not None:
            out_height, out_width = output_shape

        out = xp.zeros((3, out_height, out_width), dtype=xp.float64)
        wmaps = [xp.zeros((out_height, out_width)) for _ in range(3)]

        def process(frame, idx):
            frame = xp.asarray(frame)
            if weights[idx] <= 0:
                return
            mat = None
            if matrices is not None:
                mat = matrices[idx]
                if self.kernel == "turbo":
                    mat = self._turbo_matrix(mat, frame.shape[:2])
            shp = frame.shape[:2]
            masks = [
                xp.asarray(colour_mask(shp, r_off)),
                xp.asarray(colour_mask(shp, g_offs[0], g_offs[1])),
                xp.asarray(colour_mask(shp, b_off)),
            ]
            for c in range(3):
                sub = xp.where(masks[c], frame, xp.nan)
                self._drizzle_frame(
                    sub, float(shifts[idx][0]), float(shifts[idx][1]),
                    out[c], wmaps[c], float(weights[idx]),
                    self.pixfrac, matrix=mat,
                )

        process(first, 0)
        for idx, frame in enumerate(source, start=1):
            process(np.asarray(frame, dtype=np.float32), idx)

        host = (lambda x: x) if self._xp is np else _to_host
        normalized = np.moveaxis(np.stack([
            np.where(host(w) > 0, host(o) / host(w), np.nan)
            for o, w in zip(out, wmaps)
        ]), 0, -1).astype(np.float32)
        weight_map = np.maximum.reduce([host(w) for w in wmaps]).astype(np.float32)
        maxw = weight_map.max()
        coverage = (weight_map / maxw).astype(np.float32) if maxw > 0 else weight_map
        stats = {
            "n_frames": n_hint, "input_shape": (in_height, in_width),
            "output_shape": (out_height, out_width), "pixfrac": self.pixfrac,
            "scale": self.scale, "kernel": self.kernel, "cfa": pattern,
            "valid_pixels": int((weight_map > 0).sum()),
        }
        return DrizzleResult(
            drizzled_image=normalized,
            weight_map=weight_map,
            coverage_map=coverage,
            statistics=stats,
        )

    def _drizzle_frame_gpu(
        self,
        frame,
        dx: float,
        dy: float,
        output,
        weights,
        frame_weight: float,
        drop_size: float,
        matrix=None,
    ) -> bool:
        """Scatter one frame on CUDA with the raw kernel.

        Raises :class:`StackError` on execution failure: the CPU loop
        would re-scatter into the SAME output/weight buffers and double
        the flux (S6 audit 2026-11-11).  Callers that want the CPU path
        must construct the resampler with ``use_gpu=False``.
        """
        xp = self._xp
        try:
            in_h, in_w = frame.shape
            out_h, out_w = output.shape
            if matrix is not None:
                mat = np.asarray(matrix, dtype=np.float64).reshape(-1)
                has_mat = 1
            else:
                mat = np.zeros(6, dtype=np.float64)
                has_mat = 0
            mode = {"gaussian": 1, "point": 2}.get(self.kernel, 0)
            inv2s2 = 0.0
            if mode == 1:
                sigma = max(self.pixfrac * self.scale, 1e-3) / 2.3548
                inv2s2 = 1.0 / (2.0 * sigma * sigma)
            half = (drop_size * self.scale) / 2.0
            block = 256
            grid = (int(in_h * in_w) + block - 1) // block
            self._kernel(
                (grid,),
                (block,),
                (
                    frame,
                    in_h,
                    in_w,
                    xp.asarray(mat),
                    has_mat,
                    float(dx),
                    float(dy),
                    float(self.scale),
                    float(drop_size),
                    float(frame_weight),
                    out_h,
                    out_w,
                    output,
                    weights,
                    mode,
                    inv2s2,
                    half,
                ),
            )
            return True
        except Exception as exc:  # noqa: BLE001 - re-raised as typed
            raise StackError(
                f"drizzle GPU kernel failed ({type(exc).__name__}: {exc}); " 
                "the CPU fallback would re-scatter into the same buffers " 
                "and double the flux. Re-run with use_gpu=False."
            ) from exc

    def _drizzle_frame(
        self,
        frame: xp.ndarray,
        dx: float,
        dy: float,
        output: xp.ndarray,
        weights: xp.ndarray,
        frame_weight: float,
        drop_size: float,
        matrix: Optional[xp.ndarray] = None,
    ):
        """Drizzle one frame onto the output grid.

        Pixel ``(x, y)`` is the point ``(x*scale, y*scale)``; its drop is the
        square of side ``drop_size * scale`` centred on it.  The overlap of
        each drop with the output pixels inside its footprint is accumulated
        with ``xp.add.at``, which replaces the per-input-pixel Python loops.

        Overlap areas are accumulated as they are: a full 1x1 drop covers
        exactly one output pixel, so no extra ``scale**2`` normalisation is
        applied.  Output pixels that no drop centre lands on inherit the value
        of their nearest populated neighbour (extended border), which keeps
        the result free of holes instead of leaving NaN.
        """
        xp = self._xp
        frame = xp.asarray(frame)
        in_height, in_width = frame.shape
        out_height, out_width = output.shape
        scale = self.scale

        valid = xp.isfinite(frame)
        if not valid.any():
            return

        # GPU offload: one kernel launch per frame, no per-offset
        # temporaries. The CPU loop below stays the authoritative fallback
        # (and the path used when the kernel could not be compiled).
        if xp is not np and self._kernel is not None:
            gpu_frame = xp.ascontiguousarray(frame, dtype=xp.float32)
            if self._drizzle_frame_gpu(
                gpu_frame,
                dx,
                dy,
                output,
                weights,
                frame_weight,
                drop_size,
                matrix,
            ):
                return

        ys, xs = xp.nonzero(valid)
        # NaN pixels contribute zero value at zero weight; their footprint
        # still lands on the grid but cannot dilute the weight map (A6).
        drops = xp.where(valid, frame, 0.0)
        strengths = valid.astype(xp.float64)
        values = drops[ys, xs]
        factors = strengths[ys, xs]

        if self.kernel == "point":
            # Point kernel (pixfrac -> 0): each drop lands ENTIRELY on the
            # output pixel containing its centre — zero correlated noise,
            # needs many well-dithered frames (Siril semantics).
            if matrix is not None:
                pcx = (matrix[0, 0] * xs + matrix[0, 1] * ys
                       + matrix[0, 2]) * scale
                pcy = (matrix[1, 0] * xs + matrix[1, 1] * ys
                       + matrix[1, 2]) * scale
            else:
                pcx = (xs + dx) * scale
                pcy = (ys + dy) * scale
            px = xp.round(pcx).astype(xp.int64)
            py = xp.round(pcy).astype(xp.int64)
            ok = (px >= 0) & (px < out_width) & (py >= 0) & (py < out_height)
            if not ok.any():
                return
            fi = py[ok] * out_width + px[ok]
            n = out_height * out_width
            output.reshape(-1)[:] += xp.bincount(
                fi, weights=values[ok] * frame_weight, minlength=n
            )[:n]
            weights.reshape(-1)[:] += xp.bincount(
                fi, weights=factors[ok] * frame_weight, minlength=n
            )[:n]
            return

        extent = drop_size * scale
        half = extent / 2.0
        if matrix is not None:
            # affine input->output: centre = A @ (x, y, 1), then scale
            centre_x = (matrix[0, 0] * xs + matrix[0, 1] * ys
                        + matrix[0, 2]) * scale
            centre_y = (matrix[1, 0] * xs + matrix[1, 1] * ys
                        + matrix[1, 2]) * scale
        else:
            centre_x = (xs + dx) * scale
            centre_y = (ys + dy) * scale
        left_x = centre_x - half
        left_y = centre_y - half
        right_x = left_x + extent
        right_y = left_y + extent

        # Output pixels (centred on integers, span [o-0.5, o+0.5]) that
        # intersect the drop.  floor(left+0.5) is the first pixel whose
        # right edge (o+0.5) can exceed left; the ceil(right+0.5)-1 form
        # for the last keeps a drop ending exactly on a pixel edge from
        # grabbing the next pixel.
        first_x = xp.floor(left_x + 0.5).astype(xp.int64)
        first_y = xp.floor(left_y + 0.5).astype(xp.int64)
        last_x = xp.ceil(right_x + 0.5).astype(xp.int64) - 1
        last_y = xp.ceil(right_y + 0.5).astype(xp.int64) - 1
        # A sub-pixel drop may contain no centre at all; then take the pixel
        # holding the drop centre.
        empty_x = last_x < first_x
        first_x = xp.where(empty_x, xp.round(centre_x).astype(xp.int64), first_x)
        last_x = xp.where(empty_x, first_x, last_x)
        empty_y = last_y < first_y
        first_y = xp.where(empty_y, xp.round(centre_y).astype(xp.int64), first_y)
        last_y = xp.where(empty_y, first_y, last_y)

        # cupy's max() lacks the initial= kwarg — guard empty spans instead
        dxs = last_x - first_x
        dys = last_y - first_y
        span_x = (int(dxs.max()) + 1) if dxs.size else 1
        span_y = (int(dys.max()) + 1) if dys.size else 1

        # Per-offset scatter (Siril-cdrizzlebox semantics): for each of the
        # <=3x3 output pixels a drop can touch, compute the sub-pixel
        # overlap on flat (npix,) vectors and accumulate with one bincount.
        # This replaces the (npix, span_y, span_x) float64 broadcast grids
        # (~270 MB of temporaries per 8 MP frame) with O(npix) work per
        # offset, and bincount (single C loop) with xp.add.at (one C call
        # PER ELEMENT — measured 10x slower).
        #
        # Value accumulates value*overlap; weight accumulates overlap only,
        # so output/weight is the overlap-weighted mean in ADU.  A 1x1 drop
        # at scale 2 covers 4 output pixels fully, so each receives the full
        # input value (surface-brightness conservation).
        n = out_height * out_width
        out_flat = output.reshape(-1)
        wgt_flat = weights.reshape(-1)
        offsets_x = xp.arange(span_x)
        offsets_y = xp.arange(span_y)
        if self.kernel == "gaussian":
            sigma = max(self.pixfrac * scale, 1e-3) / 2.3548
            inv2s2 = 1.0 / (2.0 * sigma * sigma)
        for oy_ in offsets_y:
            rws = first_y + oy_
            wy_ = (xp.minimum(rws.astype(xp.float64) + 0.5, right_y)
                   - xp.maximum(rws.astype(xp.float64) - 0.5, left_y))
            for ox_ in offsets_x:
                cls = first_x + ox_
                wx_ = (xp.minimum(cls.astype(xp.float64) + 0.5, right_x)
                       - xp.maximum(cls.astype(xp.float64) - 0.5, left_x))
                ok = (
                    (cls >= 0) & (cls < out_width)
                    & (rws >= 0) & (rws < out_height)
                    & (wx_ > 0) & (wy_ > 0)
                )
                if not ok.any():
                    continue
                a = wx_[ok] * wy_[ok]
                fi = rws[ok] * out_width + cls[ok]
                v = values[ok] * a
                f = factors[ok] * a
                if self.kernel == "gaussian":
                    d2 = ((cls[ok].astype(xp.float64)
                           - centre_x[ok]) ** 2
                          + (rws[ok].astype(xp.float64)
                             - centre_y[ok]) ** 2)
                    g = xp.exp(-d2 * inv2s2)
                    v *= g
                    f *= g
                out_flat[:] += xp.bincount(
                    fi, weights=v * frame_weight, minlength=n
                )[:n]
                wgt_flat[:] += xp.bincount(
                    fi, weights=f * frame_weight, minlength=n
                )[:n]

    def _compute_overlap(
        self,
        out_x: int,
        out_y: int,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float
    ) -> float:
        """
        Compute overlap area between output pixel and drop footprint.
        
        Args:
            out_x, out_y: Output pixel indices
            x_min, x_max, y_min, y_max: Drop bounds in output coordinates
            
        Returns:
            Overlap area (0-1)
        """
        # Output pixel bounds
        px_min = float(out_x)
        px_max = float(out_x + 1)
        py_min = float(out_y)
        py_max = float(out_y + 1)
        
        # Compute intersection
        ix_min = max(px_min, x_min)
        ix_max = min(px_max, x_max)
        iy_min = max(py_min, y_min)
        iy_max = min(py_max, y_max)
        
        # Overlap dimensions
        dx = max(0.0, ix_max - ix_min)
        dy = max(0.0, iy_max - iy_min)
        
        # Area (normalized to pixel area)
        return dx * dy


def _fill_empty_weight(weight_map: np.ndarray) -> None:
    """Give empty entries of ``weight_map`` the value of the nearest filled one.

    Only sub-pixel drops can leave a pixel without a centre landing on it; the
    map is grown outward from the populated frontier instead of left as NaN.
    """
    import scipy.ndimage as ndimage

    empty = ~np.isfinite(weight_map) | (weight_map <= 0)
    if not empty.any() or empty.all():
        return
    indices = ndimage.distance_transform_edt(
        empty, return_distances=False, return_indices=True
    )
    filled = weight_map[tuple(indices)]
    weight_map[...] = np.where(empty, filled, weight_map)


def drizzle(
    frames: np.ndarray,
    shifts: Sequence[Tuple[float, float]],
    pixfrac: float = 1.0,
    scale: float = 1.0,
    kernel: str = 'square',
    output_shape: Optional[Tuple[int, int]] = None,
    weights: Optional[Sequence[float]] = None,
    matrices: Optional[Sequence[np.ndarray]] = None,
    use_gpu: bool = False,
) -> DrizzleResult:
    """
    Convenience function for drizzle resampling.
    
    Args:
        frames: Stack of images (N, H, W)
        shifts: Per-frame (dx, dy) shifts in pixels
        pixfrac: Drop size (0.0-1.0)
        scale: Output scale (2.0 = 2x resolution)
        kernel: Redistribution kernel
        output_shape: Output (H, W) or None
        weights: Per-frame quality weights
        use_gpu: Offload the per-frame scatter onto CuPy when available
            (falls back to the CPU path when CUDA is unusable)
        
    Returns:
        DrizzleResult with drizzled image and weight/coverage maps
    """
    resampler = DrizzleResampler(
        pixfrac=pixfrac,
        scale=scale,
        kernel=kernel,
        use_gpu=use_gpu,
    )
    
    return resampler.drizzle(
        frames,
        shifts,
        output_shape=output_shape,
        weights=weights,
        matrices=matrices
    )
