"""Display-only FITS rendering with bounded, downsampled image reads."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.visualization import ZScaleInterval

from astrostack.errors import StackError
from astrostack.representation import ImageLayout, normalize_image_layout

# Preview-chain defaults (single source; GUI reset + tests read these).
DEFAULT_STRETCH = "ghs"
DEFAULT_ASINH_Q = 8.0
DEFAULT_BLACK_POINT = 0.0
DEFAULT_SCNR = 0.0
DEFAULT_STARLESS = False
DEFAULT_STARLESS_STRENGTH = 1.0
DEFAULT_GHS_D = 5.0


def fits_palette(path) -> "str | None":
    """Return the scientific palette a stacked FITS was mapped with.

    Reads the PALETTE header card (cheap header-only open).  Returns None
    for unmapped (true-colour or mono) images.
    """
    from astrostack.narrowband import SCIENTIFIC_PALETTES

    try:
        with fits.open(Path(path), mode="readonly", memmap=False) as hdus:
            value = str(hdus[0].header.get("PALETTE", "") or "").upper()
    except Exception:
        return None
    return value if value in SCIENTIFIC_PALETTES else None


def _auto_sp(work: np.ndarray) -> float:
    """Symmetry point just above the sky hump of the current work array."""
    lum = (
        work[..., 0]
        if work.shape[2] == 1
        else (
            0.2126 * work[..., 0]
            + 0.7152 * work[..., 1]
            + 0.0722 * work[..., 2]
        )
    )
    finite = lum[np.isfinite(lum)]
    if finite.size == 0:
        return 0.08
    lo = float(np.percentile(finite, 3.0))
    hi = float(np.percentile(finite, 99.9))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(finite))
        hi = float(np.max(finite))
    if hi <= lo:
        return 0.08
    return float(np.clip((float(np.median(finite)) - lo) / (hi - lo), 0.01, 0.5))


def _attenuate_stars(work: np.ndarray, strength: float) -> np.ndarray:
    """Morphological star attenuation for display-only starless preview.

    Stars are compact bright blobs; nebulosity is extended.  A white top-hat
    (image minus morphological opening with an elliptical ~7px kernel) finds
    the compact cores; they are inpainted per channel and blended back by
    ``strength``.  Nebulosity (larger than the kernel) passes through.
    """
    lum = (
        work[..., 0]
        if work.shape[2] == 1
        else (
            0.2126 * work[..., 0]
            + 0.7152 * work[..., 1]
            + 0.0722 * work[..., 2]
        )
    ).astype(np.float32)
    finite = np.isfinite(lum)
    filled = np.where(finite, lum, 0.0).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel)
    tophat = np.clip(filled - opened, 0.0, None)
    finite_top = tophat[np.isfinite(tophat)]
    if finite_top.size == 0:
        return work
    level = float(np.percentile(finite_top, 99.0))
    if not np.isfinite(level) or level <= 0:
        return work
    cores = (tophat >= level) & finite
    # Keep only compact components (real stars); drop large nebular patches.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        cores.astype(np.uint8), connectivity=8
    )
    keep = np.zeros_like(cores)
    for label in range(1, num):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if 2 <= area <= 400:
            keep |= labels == label
    if not keep.any():
        return work
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(keep.astype(np.uint8), dilate_kernel).astype(bool)
    out = work.copy()
    for channel in range(work.shape[2]):
        plane = np.where(np.isfinite(work[..., channel]), work[..., channel], 0.0)
        plane = plane.astype(np.float32)
        filled_plane = cv2.inpaint(
            plane, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA
        )
        out[..., channel] = (
            work[..., channel] * (1.0 - strength) + filled_plane * strength
        )
    return out.astype(np.float32, copy=False)


def prepare_display_image(
    data: np.ndarray,
    *,
    header: fits.Header | None = None,
    cfa_pattern_override: str | None = None,
) -> np.ndarray:
    """Return display data as mono ``(H, W)`` or RGB ``(H, W, 3)`` float32.

    This is display-only: callers must not use the returned array as the
    scientific stack.  FITS plane order and singleton planes are normalized
    before CFA decoding so a ``(1, H, W)`` mono image cannot become a one-column
    preview.
    """
    array = np.asarray(data)
    if header is not None and array.ndim == 2:
        from astrostack.cfa import debayer_any_pattern
        from astrostack.fits_io import detect_cfa_pattern

        pattern = detect_cfa_pattern(
            header,
            override=cfa_pattern_override,
            image_shape=array.shape,
        )
        if pattern is not None:
            array = debayer_any_pattern(array.astype(np.float32), pattern)
    normalized, layout = normalize_image_layout(array)
    if layout == ImageLayout.MONO:
        return normalized
    return normalized


def render_display_uint8(
    data: np.ndarray,
    *,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    calibrate_color: bool = True,
    scnr_amount: float = 0.0,
    black_point: float = 0.0,
    starless: bool = False,
    starless_strength: float = 1.0,
    ghs_d: float = 5.0,
) -> np.ndarray:
    """Apply one shared display stretch to mono or RGB data.

    Display-only knobs (never touch the FITS):

    - ``scnr_amount`` in [0, 1]: green-cast removal.  0 = off, 1 = full
      Siril-style clamp ``G = min(G, R, B)`` per pixel.  Fractional values
      blend, so nebular OIII green is not nuked by accident.
    - ``black_point`` in [0, 1): fraction of the normalised range pinned to
      black — the left histogram slider.  Cuts skyglow/noise floor; push too
      far and the faintest nebulosity clips with it.
    - ``starless``: attenuate star cores (morphological star mask +
      inpaint) so faint nebulosity can be stretched without star bloat.
      ``starless_strength`` blends original/inpainted (0 = off).
    """
    array = np.asarray(data, dtype=np.float32)
    if array.ndim == 2:
        channels = array[..., None]
    elif array.ndim == 3 and array.shape[2] == 3:
        channels = array
    else:
        raise StackError(f"Unsupported display shape {array.shape}.")

    work = channels.astype(np.float32, copy=True)

    # --- RGB channel status (shown in preview corner) ---------------------
    # A dead/missing channel (all-NaN, all-zero) must never be silently
    # dropped or stretched: report it so the user fixes CFA/filter, not the
    # stretch slider.  Computed BEFORE any pedestal subtraction.
    channel_status: list[str] = []
    if work.shape[2] == 3:
        for channel in range(3):
            finite = work[..., channel][np.isfinite(work[..., channel])]
            if finite.size == 0:
                channel_status.append("no-data")
            elif np.max(np.abs(finite)) <= 0:
                channel_status.append("zero")
            else:
                channel_status.append("ok")
    else:
        channel_status = ["ok"]

    for channel in range(work.shape[2]):
        finite = work[..., channel][np.isfinite(work[..., channel])]
        if finite.size == 0:
            continue
        threshold = np.percentile(finite, 25.0)
        sky = finite[finite <= threshold]
        work[..., channel] -= float(np.median(sky)) if sky.size else float(np.median(finite))

    if work.shape[2] == 3 and calibrate_color:
        from astrostack.stretch import background_neutralization

        work, _ = background_neutralization(
            np.where(np.isfinite(work), work, np.nan)
        )
        work = np.where(np.isfinite(work), work, 0.0).astype(np.float32)

    # Black point (left histogram slider): pin the bottom fraction of the
    # normalised range to black.  Applied pre-stretch on linear data so the
    # GHS/asinh curve still sees real contrast above the floor.
    if not 0.0 <= black_point < 1.0:
        raise StackError(f"black_point must be in [0, 1), got {black_point!r}.")
    if black_point > 0:
        for channel in range(work.shape[2]):
            finite = work[..., channel][np.isfinite(work[..., channel])]
            if finite.size == 0:
                continue
            lo = float(np.percentile(finite, 0.5))
            hi = float(np.percentile(finite, 99.9))
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue
            cut = lo + black_point * (hi - lo)
            work[..., channel] = np.where(
                work[..., channel] < cut, 0.0, work[..., channel] - cut
            )

    # SCNR (display-only green-cast removal, Siril semantics): blend
    # G toward min(R, B) by scnr_amount.  Runs on the linear array AFTER
    # neutralisation so the slider visibly desaturates the sky hump without
    # touching R/B photons.  stacking QA reads the pre-SCNR array, so set
    # scnr_amount=0 whenever statistics must stay honest.
    if work.shape[2] == 3 and scnr_amount:
        if not 0.0 <= scnr_amount <= 1.0:
            raise StackError(f"scnr_amount must be in [0, 1], got {scnr_amount!r}.")
        gmin = np.minimum(work[..., 0], work[..., 2])
        work[..., 1] = (
            work[..., 1] * (1.0 - scnr_amount) + np.minimum(work[..., 1], gmin) * scnr_amount
        ).astype(np.float32)

    # Starless preview (morphological star attenuation + inpaint).  Stars are
    # detected as compact bright blobs on the luminance; cores are inpainted
    # per channel and blended by starless_strength so nebulosity survives and
    # star colour/position stay registered.  Pure display aid — FITS untouched.
    if starless and starless_strength > 0:
        work = _attenuate_stars(work, strength=float(starless_strength))

    # stash + auto-SP path (kept in order: status first, then stretch)
    if stretch == "ghs":
        # The GHS path re-derives its limits from the CURRENT work array, so
        # display knobs above (black point / SCNR / starless) must be visible
        # here.  neutralize=False because work is already neutralised.
        from astrostack.stretch import color_preserving_stretch

        stretched = color_preserving_stretch(
            work if work.shape[2] == 3 else work[..., 0],
            method="ghs",
            shadows_percentile=3.0,
            stretch_factor=ghs_d,
            symmetry_point=_auto_sp(work),
            neutralize=False,
        )
        result = np.rint(
            np.nan_to_num(stretched, nan=0.0, posinf=1.0, neginf=0.0) * 255.0
        ).astype(np.uint8)
        if result.ndim == 2:
            result = result[..., None]
        try:
            result = np.ascontiguousarray(result)
            setattr(result, "_astrostack_channel_status", channel_status)
        except Exception:
            pass
        return result[..., 0] if array.ndim == 2 else result

    # Stash the status on the array so the GUI corner readout can show it
    # without recomputing.
    try:
        work = np.ascontiguousarray(work)
        setattr(work, "_astrostack_channel_status", channel_status)
    except Exception:
        pass

    # Auto sky level (legacy stretches): the SP of the GHS curve must sit
    # right above the sky so faint nebulosity gets the steep part of the
    # curve while the sky itself stays dark.
    lum = (
        work[..., 0]
        if work.shape[2] == 1
        else (
            0.2126 * work[..., 0]
            + 0.7152 * work[..., 1]
            + 0.0722 * work[..., 2]
        )
    )
    finite_lum = lum[np.isfinite(lum)]
    if finite_lum.size == 0:
        result = np.zeros(work.shape, dtype=np.uint8)
    elif stretch == "ghs":
        sp = _auto_sp(work)
        from astrostack.stretch import color_preserving_stretch

        stretched = color_preserving_stretch(
            work if work.shape[2] == 3 else work[..., 0],
            method="ghs",
            shadows_percentile=3.0,
            stretch_factor=5.0,
            symmetry_point=sp,
            neutralize=False,  # sky already removed above
        )
        result = np.rint(
            np.nan_to_num(stretched, nan=0.0, posinf=1.0, neginf=0.0) * 255.0
        ).astype(np.uint8)
        if result.ndim == 2:
            result = result[..., None]
    else:
        finite = work[np.isfinite(work)]
    if finite.size == 0:
        result = np.zeros(work.shape, dtype=np.uint8)
    else:
        luminance = work[..., 0] if work.shape[2] == 1 else np.mean(work, axis=2)
        finite_luminance = luminance[np.isfinite(luminance)]
        lower = float(np.percentile(finite_luminance, 5.0))
        upper = float(np.percentile(finite_luminance, 99.5))
        if upper <= lower:
            upper = lower + 1.0
        normalized = np.clip((work - lower) / (upper - lower), 0.0, 1.0)
        if stretch == "asinh":
            lum = (
                0.2126 * normalized[..., 0]
                + 0.7152 * normalized[..., 1]
                + 0.0722 * normalized[..., 2]
            ) if (normalized.ndim == 3 and normalized.shape[2] == 3) else normalized
            s = float(asinh_q)
            denom = s * lum
            factor = np.ones_like(lum, dtype=np.float32)
            mask = denom > 1e-6
            factor[mask] = (np.arcsinh(denom[mask]) / denom[mask]).astype(np.float32)
            if normalized.ndim == 3 and normalized.shape[2] == 3:
                normalized = np.clip(normalized * factor[..., None], 0.0, 1.0)
            else:
                normalized = np.clip(normalized * factor, 0.0, 1.0)
        elif stretch == "mtf":
            mid = 0.12
            numerator = (mid - 1.0) * normalized
            denominator = (2.0 * mid - 1.0) * normalized - mid
            normalized = np.clip(
                numerator / np.where(np.abs(denominator) < 1e-9, 1e-9, denominator),
                0.0,
                1.0,
            )
        result = np.rint(
            np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0) * 255.0
        ).astype(np.uint8)
    try:
        result = np.ascontiguousarray(result)
        setattr(result, "_astrostack_channel_status", channel_status)
    except Exception:
        pass
    return result[..., 0] if array.ndim == 2 else result


def create_preview(
    input_path: Path,
    output_path: Path,
    *,
    max_size: int = 1600,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    scnr: bool = False,
    overwrite: bool = False,
) -> None:
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    if not source.is_file():
        raise StackError(f"Input FITS file does not exist: {source}")
    if source == output:
        raise StackError("The preview output must not overwrite the input FITS.")
    if output.suffix.lower() != ".png":
        raise StackError("Preview output must use the .png extension.")
    if output.exists() and not overwrite:
        raise StackError(
            f"Preview already exists: {output}. Use --overwrite to replace it."
        )
    if max_size < 64:
        raise StackError("--max-size must be at least 64 pixels.")
    if stretch not in {"linear", "asinh", "ghs"}:
        raise StackError("Preview stretch must be 'linear', 'asinh' or 'ghs'.")
    if not math.isfinite(asinh_q) or asinh_q <= 0:
        raise StackError("--asinh-q must be finite and positive.")
    # SCNR (green-cast removal) is a DISPLAY toggle, like Siril's: it never
    # touches the FITS.  Default off — the stacked file keeps every photon.

    try:
        with fits.open(source, mode="readonly", memmap=False) as hdus:
            hdu = None
            for candidate in hdus:
                if getattr(candidate, "data", None) is not None:
                    hdu = candidate
                    break
            if hdu is None:
                raise StackError(f"FITS file has no image data: {source}")
            image_data = prepare_display_image(
                np.asarray(hdu.data),
                header=hdu.header,
            )
            shape = image_data.shape
            if len(shape) == 2:
                height, width = shape
                channels = 1
                axis_order = "gray"
            elif len(shape) == 3 and shape[2] == 3:
                height, width, channels = shape
                axis_order = "last"
            else:
                raise StackError(
                    "Preview supports 2D grayscale FITS and 3-channel RGB FITS; "
                    f"found shape {shape}."
                )
            if height < 1 or width < 1:
                raise StackError(f"FITS image dimensions must be positive: {shape}")

            sample_step = max(1, math.ceil(max(height, width) / 1024))
            if axis_order == "gray":
                sample = np.asarray(
                    image_data[::sample_step, ::sample_step], dtype=np.float32
                )
            else:
                sample = np.asarray(
                    image_data[::sample_step, ::sample_step, :], dtype=np.float32
                ).mean(axis=2)
            finite_sample = sample[np.isfinite(sample)]
            if finite_sample.size < 2:
                raise StackError("FITS image has too few finite pixels to preview.")
            zscale = ZScaleInterval()
            lower, upper = zscale.get_limits(finite_sample)
            if not math.isfinite(float(lower)) or not math.isfinite(float(upper)):
                raise StackError("Could not determine shared display limits.")
            if upper <= lower:
                lower = float(np.min(finite_sample))
                upper = float(np.max(finite_sample))
            if upper <= lower:
                raise StackError("FITS image has no displayable contrast.")
            limits = [(float(lower), float(upper))] * channels

            scale = max(1, math.ceil(max(height, width) / max_size))
            preview_height = math.ceil(height / scale)
            preview_width = math.ceil(width / scale)
            preview = np.empty(
                (preview_height, preview_width, channels), dtype=np.float32
            )
            for output_y, source_y in enumerate(range(0, height, scale)):
                source_y_end = min(height, source_y + scale)
                for channel, (lower, upper) in enumerate(limits):
                    tile = (
                        image_data[source_y:source_y_end, 0:width]
                        if axis_order == "gray"
                        else image_data[source_y:source_y_end, 0:width, channel]
                    )
                    resized = cv2.resize(
                        np.asarray(tile, dtype=np.float32),
                        (preview_width, 1),
                        interpolation=cv2.INTER_AREA,
                    ).reshape(preview_width)
                    normalized = np.clip(
                        (resized - lower) / (upper - lower), 0.0, 1.0
                    )
                    if stretch == "asinh":
                        normalized = (
                            np.arcsinh(asinh_q * normalized)
                            / np.arcsinh(asinh_q)
                        )
                    elif stretch == "ghs":
                        from astrostack.stretch import ghs_curve

                        # GHS preview must share ONE normalisation across
                        # channels (per-channel re-normalisation here is what
                        # bleached colour in the old export path).
                        normalized = ghs_curve(
                            normalized, stretch_factor=5.0, symmetry_point=0.08
                        ).astype(np.float32)
                    preview[output_y, :, channel] = np.nan_to_num(
                        normalized, nan=0.0, posinf=1.0, neginf=0.0
                    )
    except StackError:
        raise
    except (OSError, ValueError, cv2.error) as exc:
        raise StackError(f"Could not create preview from {source}: {exc}") from exc

    image = np.rint(np.clip(preview * 255.0, 0.0, 255.0)).astype(np.uint8)
    if channels == 3 and scnr:
        # Display-only SCNR: clamp green to min(R, B) per pixel.  Siril
        # semantics — removes the OSC green cast from the *preview* while the
        # FITS keeps the measured photons untouched.
        image[..., 1] = np.minimum(image[..., 1], np.minimum(image[..., 0], image[..., 2]))
    encoded_image = (
        cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        if channels == 1
        else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )
    success, encoded = cv2.imencode(".png", encoded_image)
    if not success:
        raise StackError(f"Could not encode preview image for {source}.")

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise StackError(f"Could not write preview image {output}: {exc}") from exc


# ---------------------------------------------------------------------------
# FITS file → display array (Qt-free so tests can run headless)
# ---------------------------------------------------------------------------

def _fits_to_display_array(
    data: np.ndarray,
    stretch: str = "asinh",
    asinh_q: float = 8.0,
    percentile: float = 99.5,
    apply_negative_shift: bool = True,
    mtf_midtones: float = 0.12,
) -> np.ndarray:
    """Normalize a FITS array to uint8 for display."""
    data = np.asarray(data, dtype=np.float64)

    # Background extraction for grayscale: subtract sky pedestal.
    finite = data[np.isfinite(data)]
    if finite.size:
        thresh = np.percentile(finite, 25.0)
        sky = finite[finite <= thresh]
        bg = float(np.median(sky)) if sky.size else float(np.median(finite))
        data = data - bg

    # Handle negative values by shifting (per-image, for grayscale/mono).
    if apply_negative_shift and np.any(data < 0):
        data = data - np.nanmin(data)

    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint8)

    # Use percentile-based scaling for better contrast. A higher black point
    # (5th percentile) keeps the sky background dark so faint nebula/galaxy
    # structure is not washed out by the negative tail.
    try:
        lo = np.percentile(finite, 5.0)
        hi = np.percentile(finite, percentile)
    except Exception:
        lo, hi = float(finite.min()), float(finite.max())

    if hi <= lo:
        hi = lo + 1.0

    normalized = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)

    if stretch == "asinh":
        q = max(asinh_q, 1e-6)
        normalized = np.arcsinh(q * normalized) / np.arcsinh(q)
    elif stretch == "mtf":
        mid = float(np.clip(mtf_midtones, 1e-6, 1.0 - 1e-6))
        num = (mid - 1.0) * normalized
        den = (2.0 * mid - 1.0) * normalized - mid
        normalized = np.clip(num / np.where(np.abs(den) < 1e-9, 1e-9, den), 0.0, 1.0)

    return np.rint(normalized * 255.0).astype(np.uint8)


def _load_fits_preview(
    path: Path,
    max_dim: int = 2048,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    mtf_midtones: float = 0.12,
    cfa_pattern_override: str | None = None,
    ghs_d: float = 5.0,
    black_point: float = 0.0,
    scnr_amount: float = 0.0,
    starless: bool = False,
    starless_strength: float = 1.0,
) -> np.ndarray:
    """Load FITS and return a uint8 display array (H, W) or (H, W, 3)."""
    with fits.open(Path(path), mode="readonly", memmap=False) as hdul:
        data = None
        header = None
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                data = hdu.data
                header = hdu.header
                break
        if data is None:
            raise ValueError("No image data in FITS file")
        palette = fits_palette(path)
        data = prepare_display_image(
            np.asarray(data),
            header=header,
            cfa_pattern_override=cfa_pattern_override,
        )

    # Downsample for very large images
    if max(data.shape[:2]) > max_dim:
        step = int(np.ceil(max(data.shape[:2]) / max_dim))
        if data.ndim == 2:
            data = data[::step, ::step]
        else:
            data = data[::step, ::step, :]

    if palette:
        # A scientifically palette-mapped image must never be colour-corrected:
        # SCNR and background neutralization would un-map the SII/Ha/OIII
        # chemistry the palette exists to show.
        scnr_amount = 0.0
        calibrate_color = False
    else:
        calibrate_color = True

    return render_display_uint8(
        data,
        stretch=stretch,
        asinh_q=asinh_q if asinh_q else DEFAULT_ASINH_Q,
        calibrate_color=calibrate_color,
        scnr_amount=scnr_amount,
        black_point=black_point,
        starless=starless,
        starless_strength=starless_strength,
    )
