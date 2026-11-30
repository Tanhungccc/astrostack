"""Experimental v2 drizzle stack path (raw CFA, counts, Numba gather).

This is the CLI bridge for ``--drizzle-engine v2``.  It is intentionally
in-memory and capped: the out-of-core band driver is still the reference
``drizzle_io.drizzle_fits_reference``.  It refuses rather than silently
falling back to the legacy path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.backends import CpuBackend
from astrostack.cfa import (
    RegistrationEstimate,
    estimate_similarity,
    estimate_translation,
    grbg_green_superpixels,
)
from astrostack.errors import StackError
from astrostack.fits_io import detect_cfa_pattern, discover_fits_files, integer_saturation_limit
from astrostack.registration.support import gate_translation_estimate
from astrostack.stacking.drizzle_core import (
    DrizzleParams,
    forward_affine_from_source_map,
)
from astrostack.stacking.drizzle_core_numba import drizzle_stack_numba
from astrostack.stacking.drizzle_core_gpu import (
    drizzle_stack_gpu,
    gpu_drizzle_available,
)
from astrostack.stacking.drizzle_rgb import cfa_planes_to_rgb

__all__ = ["stack_drizzle_v2"]

_MAX_FRAMES = 100
_MAX_BYTES = 2_500_000_000


def _load_master(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    return np.asarray(fits.getdata(path), dtype=np.float32)


def _estimate_registrations(
    paths: list[Path], *, model: str, min_quality: float
) -> tuple[list[RegistrationEstimate], str]:
    """Register every frame to frame 0 and return (estimates, used model).

    ``translation`` measures the green-superpixel shift with phase
    correlation and converts it to full-resolution sensor pixels (x2).
    ``similarity`` runs phase-initialised ECC on the same superpixels and
    accepts a bounded rotation (<=5 deg) + uniform scale (0.90-1.10), the
    exact model the legacy stack path uses.  The ECC quality guard is
    deliberately loud: when the mean response is below ``min_quality`` the
    whole pre-pass is re-run in translation mode with a stderr notice —
    rotation is never silently dropped inside a frame's estimate.
    """
    if model not in {"translation", "similarity", "homography"}:
        raise StackError(
            f"drizzle v2 registration model must be translation/similarity/"
            f"homography, got {model!r}"
        )
    reference = np.asarray(fits.getdata(paths[0], memmap=False), dtype=np.float32)
    reference_green = grbg_green_superpixels(reference)
    estimates = [
        RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=1.0,
            method="IDENTITY",
            dx=0.0,
            dy=0.0,
            homography=np.eye(3, dtype=np.float64),
        )
    ]
    if len(paths) > 1:
        print("drizzle v2: registration start", file=sys.stderr, flush=True)
    gate_tally: dict[str, int] = {}
    for index, path in enumerate(paths[1:], start=1):
        moving = np.asarray(fits.getdata(path, memmap=False), dtype=np.float32)
        moving_green = grbg_green_superpixels(moving)
        print(
            f"drizzle v2: registration {index}/{len(paths) - 1}",
            file=sys.stderr,
            flush=True,
        )
        if model == "similarity":
            estimate = estimate_similarity(
                reference_green,
                moving_green,
                reference_valid=np.isfinite(reference_green),
                moving_valid=np.isfinite(moving_green),
            )
        elif model == "homography":
            from astrostack.registration.homography import (
                estimate_homography_from_images,
            )

            matrix, confidence, stats = estimate_homography_from_images(
                reference_green,
                moving_green,
                min_separation=8.0,
                max_stars=80,
            )
            if matrix is None:
                raise StackError(
                    "homography registration failed for "
                    f"{path.name}: {stats}; use similarity or translation."
                )
            # Superpixel -> sensor pixels: S H S^-1 with S = diag(2, 2, 1).
            sensor = (
                np.diag([2.0, 2.0, 1.0])
                @ matrix
                @ np.diag([0.5, 0.5, 1.0])
            )
            inverse = np.linalg.inv(sensor)
            inverse /= inverse[2, 2]
            centre = np.array(
                [reference_green.shape[1] - 0.5,
                 reference_green.shape[0] - 0.5, 1.0]
            )
            moved = sensor @ centre
            estimate = RegistrationEstimate(
                source_map=tuple(
                    tuple(float(v) for v in row) for row in inverse[:2]
                ),
                response=float(confidence),
                method="HOMOGRAPHY",
                dx=float(2.0 * (moved[0] / moved[2] - centre[0])),
                dy=float(2.0 * (moved[1] / moved[2] - centre[1])),
                homography=sensor,
            )
        else:
            raw = estimate_translation(reference_green, moving_green)
            # Card 48: the same arbitration the tiled engine applies, from the
            # shared implementation in registration.support.  This pre-pass holds
            # every frame in memory and cannot drop one without desynchronising
            # its caller, so an unplaceable frame stops the run loudly.
            raw, _verdict = gate_translation_estimate(
                reference_green, moving_green, raw, scale=1.0, name=path.name,
                tally=gate_tally, on_unreliable="raise",
            )
            tx, ty = 2.0 * float(raw.dx), 2.0 * float(raw.dy)
            estimate = RegistrationEstimate(
                source_map=((1.0, 0.0, tx), (0.0, 1.0, ty)),
                response=float(raw.response),
                method="PHASE",
                dx=tx,
                dy=ty,
                support=raw.support,
                reg_state=raw.reg_state,
            )
        estimates.append(estimate)

    if gate_tally:
        print(
            "drizzle v2: registration star-support gate (card 48): "
            + ", ".join(f"{key}={value}" for key, value in sorted(gate_tally.items())),
            file=sys.stderr, flush=True,
        )

    if model == "similarity" and min_quality > 0.0 and len(estimates) > 1:
        mean_quality = float(np.mean([e.response for e in estimates[1:]]))
        if not np.isfinite(mean_quality) or mean_quality < float(min_quality):
            print(
                f"drizzle v2: notice: ECC registration quality "
                f"{mean_quality:.3f} below {float(min_quality):.2f}; "
                "falling back to translation registration",
                file=sys.stderr,
                flush=True,
            )
            fallback, _ = _estimate_registrations(
                paths, model="translation", min_quality=0.0
            )
            return fallback, "translation"
    return estimates, model


# CAP-EXCEED(function>80): stack_drizzle_v2 is the CLI bridge for the v2
# engine — registration, calibration, normalization, accumulation, headers
# and both output modes share one in-memory frame set; splitting would
# reload up to 100 frames or thread six optional paths through new objects.
def stack_drizzle_v2(
    input_paths,
    output_path: Path,
    *,
    scale: float = 1.0,
    pixfrac: float = 0.9,
    cfa_pattern: str | None = None,
    normalize: str = "none",
    bias_path: Path | None = None,
    dark_path: Path | None = None,
    flat_path: Path | None = None,
    dark_bias_subtracted: bool = False,
    output_mode: str = "cfa",
    bitpix: int = 32,
    registration_model: str = "translation",
    registration_min_quality: float = 0.25,
    equalize_cfa: bool = False,
    device: str = "auto",
    overwrite: bool = False,
) -> object:
    """Run the v2 raw-CFA drizzle path (counts, Numba gather)."""
    paths = [Path(p) for p in input_paths]
    if not paths:
        raise StackError("drizzle v2 needs at least one input frame")
    out = Path(output_path)
    if out.exists() and not overwrite:
        raise StackError(f"output exists: {out}; use --overwrite")
    first = fits.getheader(paths[0])
    shape = (int(fits.getdata(paths[0], memmap=False).shape[0]),
             int(fits.getdata(paths[0], memmap=False).shape[1]))
    print(f"drizzle v2: {len(paths)} frames, shape={shape}", file=sys.stderr, flush=True)
    pattern = detect_cfa_pattern(first, cfa_pattern, shape)
    print(f"drizzle v2: pattern={pattern}", file=sys.stderr, flush=True)
    if pattern is None:
        raise StackError("drizzle v2 requires a Bayer CFA pattern")
    params = DrizzleParams(
        scale=float(scale),
        pixfrac=float(pixfrac),
        units="counts",
        cfa=pattern,
        model=("homography" if registration_model == "homography" else "affine"),
    )

    # Card 62 / AP-27: per-frame CFA colour-class gains ride the per-frame
    # read (drizzle_io applies them after calibration, before normalize —
    # the tiled path's order).  Same estimator as the tiled route.
    frame_gains_for = None
    if equalize_cfa:
        from astrostack.fits_stack import _estimate_frame_cfa_gains

        _gain_cache: dict = {}

        def frame_gains_for(path):
            if path not in _gain_cache:
                _gain_cache[path] = _estimate_frame_cfa_gains(path, pattern, shape)
            return _gain_cache[path]

    estimates, used_model = _estimate_registrations(
        paths,
        model=registration_model,
        min_quality=float(registration_min_quality),
    )
    if len(paths) > 1:
        print("drizzle v2: registration done", file=sys.stderr, flush=True)
    registration_quality = (
        float(np.mean([e.response for e in estimates[1:]]))
        if used_model in {"similarity", "homography"} and len(estimates) > 1
        else None
    )
    registration_fallback = (
        registration_model == "similarity" and used_model != "similarity"
    )

    bias = _load_master(bias_path)
    dark = _load_master(dark_path)
    flat = _load_master(flat_path)
    for name, master in (("bias", bias), ("dark", dark), ("flat", flat)):
        if master is not None and master.shape != shape:
            raise StackError(f"{name} master shape {master.shape} != frame {shape}")
    flat_mean = None
    if flat is not None:
        corrected = flat if bias is None else flat - bias
        valid = np.isfinite(corrected) & (corrected > 0)
        flat_mean = float(corrected[valid].mean())

    print("drizzle v2: registration done", file=sys.stderr, flush=True)
    norm_locs = norm_scales = None
    if normalize != "none":
        from astrostack.fits_stack import _estimate_frame_normalization

        stats = _estimate_frame_normalization(paths, shape)
        if stats is None:
            raise StackError("global normalization statistics unavailable")
        norm_locs, norm_scales = stats

    backend = CpuBackend()
    sat_limits = {}
    for p in paths:
        try:
            sat_limits[p] = integer_saturation_limit(p)
        except StackError:
            # Float FITS has no integer ceiling; saturation masking is a no-op.
            sat_limits[p] = None
    out = Path(output_path)
    use_band = (
        len(paths) > _MAX_FRAMES
        or len(paths) * shape[0] * shape[1] * 4 > _MAX_BYTES
    )
    if use_band:
        from astrostack.fits_stack import StackResult
        from astrostack.stacking.drizzle_io import drizzle_fits_reference

        band_backend = "numba"
        if device == "cuda":
            if gpu_drizzle_available():
                band_backend = "cuda"
            else:
                print(
                    "astrostack: notice: CUDA is unavailable; the v2 band "
                    "backend will use Numba.",
                    file=sys.stderr,
                    flush=True,
                )
        print(
            f"drizzle v2: band backend ({len(paths)} frames)",
            file=sys.stderr, flush=True,
        )
        cfa_path = (
            out if output_mode == "cfa"
            else out.with_name(out.stem + "_cfa_tmp.fits")
        )
        drizzle_fits_reference(
            paths, estimates, cfa_path, shape, params,
            bias=bias, dark=dark, flat=flat, flat_mean=flat_mean,
            dark_bias_subtracted=dark_bias_subtracted,
            norm_locations=norm_locs, norm_scales=norm_scales,
            normalize_mode=normalize, saturation_limits=sat_limits,
            frame_gains_for=frame_gains_for,
            backend=band_backend, registration_model=used_model,
            registration_quality=registration_quality,
            registration_fallback=registration_fallback,
            overwrite=True,
        )
        if output_mode == "rgb":
            cfa = np.asarray(fits.getdata(cfa_path), dtype=np.float32)
            rgb, _mosaic = cfa_planes_to_rgb(
                cfa, float(scale), pattern, units="counts"
            )
            hh = fits.getheader(cfa_path)
            hh["DRZRGB"] = (True, "debayered exactly once from raw-CFA drizzle")
            hh["REGMODEL"] = (used_model, "registration model actually used")
            if registration_quality is not None:
                hh["REGQUAL"] = (registration_quality, "mean ECC response")
            if registration_fallback:
                hh["REGFALL"] = (
                    True,
                    "ECC quality below threshold; translation used",
                )
            hh["BUNIT"] = ("ADU", "counts per input pixel after CFA block-sum")
            payload = rgb
            if bitpix == 16:
                payload = np.clip(payload, 0, 65535).astype(np.uint16)
                hh["DRZCLIP"] = (True, "16-bit output clipped at 65535")
            fits.PrimaryHDU(data=payload, header=hh).writeto(out, overwrite=True)
            try:
                cfa_path.unlink()
            except OSError:
                pass
        print(f"Stack written to: {out}")
        return StackResult(
            kept_paths=tuple(paths), registrations=tuple(estimates),
            normalize_global=normalize != "none",
        )

    print("drizzle v2: loading frames", file=sys.stderr, flush=True)
    frames = []
    for index, path in enumerate(paths):
        data = np.asarray(fits.getdata(path, memmap=False), dtype=np.float32)
        sat = sat_limits.get(path)
        if sat is not None:
            data[data >= float(sat)] = np.nan
        if bias is not None or dark is not None or flat is not None:
            data = backend.calibrate_frame(
                data, bias=bias, dark=dark,
                dark_bias_subtracted=dark_bias_subtracted,
                flat=flat, flat_mean=flat_mean,
            )
        if frame_gains_for is not None:
            from astrostack.fits_stack import _apply_cfa_gains_inplace

            gains = frame_gains_for(path)
            if gains:
                _apply_cfa_gains_inplace(data, pattern, gains)
        if normalize != "none":
            loc_i = float(norm_locs[index])
            scl_i = float(norm_scales[index])
            ref_loc = float(norm_locs[0])
            ref_scl = float(norm_scales[0])
            if normalize == "add":
                data = data + (ref_loc - loc_i)
            elif normalize == "addscale":
                data = (data - loc_i) * (ref_scl / scl_i) + ref_loc
            else:
                data = data * (ref_scl / scl_i)
        frames.append(data)

    print("drizzle v2: accumulation start", file=sys.stderr, flush=True)
    scale_f = float(scale)
    affines = []
    if params.model == "homography":
        s_mat = np.diag([scale_f, scale_f, 1.0])
        for est in estimates:
            if est.homography is None:
                raise StackError(
                    "homography registration produced no matrix; refusing "
                    "to fall back to affine silently."
                )
            h_mat = np.asarray(est.homography, dtype=np.float64)
            affines.append(s_mat @ h_mat if scale_f != 1.0 else h_mat)
    else:
        affines = [
            forward_affine_from_source_map(est.source_map, scale_f)
            for est in estimates
        ]
    out_h = int(round(shape[0] * scale_f))
    out_w = int(round(shape[1] * scale_f))
    backend_name = "numba-gather"
    result = None
    if device in {"auto", "cuda"} and gpu_drizzle_available():
        try:
            result = drizzle_stack_gpu(frames, affines, params, (out_h, out_w))
            backend_name = "cuda-scatter"
        except StackError as exc:
            if device == "cuda":
                raise
            print(
                "astrostack: notice: CUDA drizzle v2 unavailable "
                f"({exc}); falling back to the Numba backend.",
                file=sys.stderr,
                flush=True,
            )
    if result is None:
        result = drizzle_stack_numba(frames, affines, params, (out_h, out_w))

    header = fits.Header()
    header["BUNIT"] = ("ADU", "counts per output pixel")
    header["DRZUNIT"] = ("counts", "drizzle output unit")
    header["DRZSC"] = (scale_f, "output pixels per input pixel")
    header["DRZPFR"] = (pixfrac, "drop size in input pixels")
    header["DRZKRN"] = ("square", "drizzle kernel")
    header["DRIZZLE"] = (True, "drizzled stack")
    header["STACKMTH"] = ("DRIZZLE", "combination method")
    header["NSTACK"] = (len(paths), "number of input frames")
    header["BAYERPAT"] = (pattern, "CFA pattern routed per pixel")
    header["NORMMODE"] = (normalize, "per-frame normalization")
    header["BIASCOR"] = (bias is not None, "bias master applied")
    header["DARKCOR"] = (dark is not None, "dark master applied")
    header["FLATCOR"] = (flat is not None, "flat master applied")
    header["DRZBACK"] = (backend_name, "drizzle backend")
    header["DRZMODEL"] = (params.model, "projective model")
    header["REGMODEL"] = (used_model, "registration model actually used")
    if registration_quality is not None:
        header["REGQUAL"] = (registration_quality, "mean ECC response")
    if registration_fallback:
        header["REGFALL"] = (
            True,
            "ECC quality below threshold; translation used",
        )
    if output_mode not in {"cfa", "rgb"}:
        raise StackError(f"output_mode must be cfa/rgb, got {output_mode!r}")
    if output_mode == "rgb":
        rgb, _mosaic = cfa_planes_to_rgb(
            result.image, scale_f, pattern, units="counts"
        )
        payload = rgb
        header["DRZRGB"] = (True, "debayered exactly once from raw-CFA drizzle")
    else:
        payload = result.image
    if bitpix == 16:
        payload = np.clip(payload, 0, 65535).astype(np.uint16)
        header["DRZCLIP"] = (True, "16-bit output clipped at 65535")
    elif bitpix != 32:
        raise StackError(f"bitpix must be 16 or 32, got {bitpix!r}")
    for key in ("DATE-OBS", "OBJECT", "EXPTIME", "GAIN", "TELESCOP", "INSTRUME"):
        if key in first:
            header[key] = first[key]
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=payload, header=header).writeto(out, overwrite=True)

    from astrostack.fits_stack import StackResult

    return StackResult(
        kept_paths=tuple(paths),
        registrations=tuple(estimates),
        normalize_global=normalize != "none",
    )
