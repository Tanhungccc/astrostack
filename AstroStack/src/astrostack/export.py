"""Image export utilities (JPG, PNG previews)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from astrostack.errors import StackError
from astrostack.stretch import _quantize_uint8, color_preserving_stretch


def stretch_to_8bit(
    image: np.ndarray,
    method: str = "ghs",
    shadows_percentile: float = 3.0,
    stretch_factor: float = 5.0,
    symmetry_point: float | None = None,
    midtones: float = 0.18,
    neutralize: bool = True,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
    curve_lut: bool = True,
) -> np.ndarray:
    """Stretch an astro image to 8-bit with colour-ratio preservation.

    Args:
        image: Input (H, W) or (H, W, 3), linear stacked data.
        method: 'ghs' (default), 'asinh', 'mtf', 'sqrt', 'log', 'linear'.
        shadows_percentile: black point of the shared luminance limits.
        stretch_factor: GHS/arcsinh strength ``D``/``a``.
        symmetry_point: GHS bend point in normalised units; when None it is
            estimated from the sky level (median of the luminance).
        midtones: MTF midtone point (legacy 'mtf' path only).
        neutralize: match per-channel sky medians before stretching.
        ghs_b/ghs_lp/ghs_hp/rgb_blend: optional Payne GHS (item 21, card
            37) — when ``ghs_b`` is set the GHS curve is Siril PAYNE_NORMAL
            with shadow/highlight protection; ``rgb_blend`` applies Siril
            RGBBLEND clipping.

    The curve is evaluated once on the luminance; a single per-pixel gain
    rescales R, G and B, so hue/saturation survive (no white-bleached
    stars).  See ``astrostack.stretch`` for the maths.

    ``curve_lut`` (card 135, user decision 2026-11-23): the PREVIEW
    export evaluates the curve through a sampled LUT — the quantised
    8-bit pixels may differ from the exact curve by at most 1/255
    (pinned), which is invisible after quantisation and touches no
    science metric; every FITS output is written from the processed
    arrays and never through this path.  Pass ``curve_lut=False`` for
    the exact element-wise curve.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3):
        raise StackError(f"Unsupported image shape: {img.shape}.")

    if img.ndim == 3 and img.shape[2] == 3 and neutralize:
        from astrostack.stretch import background_neutralization

        img, _ = background_neutralization(img, clip_negative=(method != "auto_ghs"))

    if not np.isfinite(img).any():
        raise StackError(
            "export.stretch_to_8bit: every pixel is non-finite (NaN/Inf); "
            "refusing to write a black image. Check the stack/rejection output."
        )

    # Legacy single-curve paths kept for compatibility; they share the
    # luminance limits (never per-channel) so colour is not neutralised.
    if method in {"sqrt", "log", "linear"}:
        from astrostack.stretch import _shared_normalise

        normed, _, _ = _shared_normalise(img, shadows_percentile)
        if method == "sqrt":
            stretched = np.sqrt(normed)
        elif method == "log":
            stretched = np.log1p(normed * 9) / np.log1p(9)
        else:
            stretched = normed
        return _quantize_uint8(stretched, source="export.stretch_to_8bit")

    if method == "auto_ghs":
        from astrostack.stretch import auto_ghs_stretch

        stretched = auto_ghs_stretch(img)
        return _quantize_uint8(stretched, source="export.stretch_to_8bit")

    if method not in {"ghs", "asinh", "mtf"}:
        raise StackError(f"Unknown stretch method: {method!r}.")

    if method == "ghs" and symmetry_point is None:
        from astrostack.stretch import luminance

        lum = (
            img
            if img.ndim == 2
            else luminance(np.where(np.isfinite(img), img, np.nan))
        )
        finite = lum[np.isfinite(lum)]
        lo = float(np.percentile(finite, shadows_percentile))
        hi = float(np.percentile(finite, 99.9))
        med = float(np.median(finite))
        symmetry_point = (
            float(np.clip((med - lo) / (hi - lo), 0.01, 0.5))
            if hi > lo
            else 0.05
        )

    stretched = color_preserving_stretch(
        img,
        method=method,
        shadows_percentile=shadows_percentile,
        stretch_factor=stretch_factor,
        symmetry_point=0.05 if symmetry_point is None else symmetry_point,
        midtones=midtones,
        # Sky already removed by background_neutralization above; a second
        # neutralisation would only clip the shadows to black (A7).
        neutralize=False,
        ghs_b=ghs_b,
        ghs_lp=ghs_lp,
        ghs_hp=ghs_hp,
        rgb_blend=rgb_blend,
        curve_lut=curve_lut,
    )
    return _quantize_uint8(stretched, source="export.stretch_to_8bit")


def save_jpg_preview(
    image: np.ndarray,
    output_path: Path,
    stretch_method: str = "auto_ghs",
    quality: int = 95,
    midtones: float = 0.12,
    shadows_percentile: float = 3.0,
    saturation_boost: float = 1.0,
    stretch_factor: float = 5.0,
    symmetry_point: float | None = None,
    neutralize: bool = True,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
) -> Path:
    """Save astro image as JPG with histogram stretch.

    Args:
        image: Stacked image (H, W, 3) RGB or (H, W) grayscale
        output_path: Output .jpg path
        stretch_method: 'ghs' (default, Siril-like smooth nebula),
            'mtf', 'arcsinh', 'sqrt', 'log', 'linear'
        quality: JPEG quality (1-100)
        midtones: MTF midtone point (0.1-0.2 typical for DSO)
        shadows_percentile: black point percentile (higher = darker bg)
        saturation_boost: 1.0 = none (default; colour is already
            ratio-preserved, extra HSV boost re-bleaches), 1.1-1.3 = legacy look
        stretch_factor: GHS/arcsinh strength D
        symmetry_point: GHS bend point; None = auto from sky level
        neutralize: match per-channel sky medians before stretching
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if image.ndim == 3 and image.shape[2] == 3:
        img_8bit = stretch_to_8bit(
            image, method=stretch_method,
            midtones=midtones, shadows_percentile=shadows_percentile,
            stretch_factor=stretch_factor, symmetry_point=symmetry_point,
            neutralize=neutralize,
            ghs_b=ghs_b, ghs_lp=ghs_lp, ghs_hp=ghs_hp,
            rgb_blend=rgb_blend,
        ).astype(np.uint8)

        if saturation_boost != 1.0 and stretch_method != "auto_ghs":
            # Boost saturation in HSV space (cheap, like Siril's color sat)
            # NOTE: only for the legacy look — with ratio-preserving GHS the
            # default 1.0 already keeps hue; >1.0 pushes reds toward clipping.
            bgr8 = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2BGR)
            hsv = cv2.cvtColor(bgr8, cv2.COLOR_BGR2HSV)
            hsv = hsv.astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * saturation_boost, 0, 255)
            bgr8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        else:
            bgr8 = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2BGR)
    elif image.ndim == 2:
        bgr8 = stretch_to_8bit(
            image, method=stretch_method,
            midtones=midtones, shadows_percentile=shadows_percentile,
            stretch_factor=stretch_factor, symmetry_point=symmetry_point,
            neutralize=False,
            ghs_b=ghs_b, ghs_lp=ghs_lp, ghs_hp=ghs_hp,
            rgb_blend=rgb_blend,
        )
    else:
        raise StackError(f"Unsupported image shape: {image.shape}")

    if bgr8.dtype != np.uint8:
        bgr8 = np.uint8(np.clip(bgr8, 0, 255) if bgr8.max() > 1.0 else np.clip(bgr8 * 255, 0, 255))

    success = cv2.imwrite(
        str(output_path),
        bgr8,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )

    if not success:
        raise StackError(f"Failed to write JPG: {output_path}")

    return output_path


def save_png_preview(
    image: np.ndarray,
    output_path: Path,
    stretch_method: str = "auto_ghs",
    midtones: float = 0.12,
    shadows_percentile: float = 3.0,
    saturation_boost: float = 1.0,
    stretch_factor: float = 5.0,
    symmetry_point: float | None = None,
    neutralize: bool = True,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
) -> Path:
    """Save a stretched lossless PNG preview using the same RGB path as JPG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 3 and image.shape[2] == 3:
        img_8bit = stretch_to_8bit(
            image,
            method=stretch_method,
            midtones=midtones,
            shadows_percentile=shadows_percentile,
            stretch_factor=stretch_factor,
            symmetry_point=symmetry_point,
            neutralize=neutralize,
            ghs_b=ghs_b, ghs_lp=ghs_lp, ghs_hp=ghs_hp,
            rgb_blend=rgb_blend,
        ).astype(np.uint8)
        if saturation_boost != 1.0 and stretch_method != "auto_ghs":
            hsv = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * saturation_boost, 0, 255)
            img_8bit = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    elif image.ndim == 2:
        img_8bit = stretch_to_8bit(
            image,
            method=stretch_method,
            midtones=midtones,
            shadows_percentile=shadows_percentile,
            stretch_factor=stretch_factor,
            symmetry_point=symmetry_point,
            neutralize=False,
            ghs_b=ghs_b, ghs_lp=ghs_lp, ghs_hp=ghs_hp,
            rgb_blend=rgb_blend,
        )
    else:
        raise StackError(f"Unsupported image shape: {image.shape}")
    if image.ndim == 3 and image.shape[2] == 3:
        ok = cv2.imwrite(
            str(output_path), cv2.cvtColor(img_8bit, cv2.COLOR_RGB2BGR)
        )
    else:
        ok = cv2.imwrite(str(output_path), img_8bit)
    if not ok:
        raise StackError(f"Failed to write PNG: {output_path}")
    return output_path


def save_unit_image(
    image: np.ndarray,
    output_path: Path,
    *,
    bit_depth: int = 16,
    jpeg_quality: int = 95,
    fits_header=None,
) -> Path:
    """Atomically write an already-rendered image to 16-bit PNG/TIFF, JPG, or 32-bit FITS.

    For PNG/TIFF/JPG, expects ``[0, 1]`` range (clamped, NaN/Inf zero-filled).
    For FITS (``.fits``/``.fit``/``.fts``), preserves linear dynamic range, writes
    32-bit float ``(C, H, W)`` / ``(H, W)`` with NaN/Inf sanitized, and carries over
    basic FITS/WCS cards from ``fits_header`` when supplied.
    """
    import os

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image, dtype=np.float32)
    ch_first = arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3)
    hwc = np.moveaxis(arr, 0, -1) if ch_first else arr
    if hwc.ndim == 3 and hwc.shape[2] == 1:
        hwc = hwc[..., 0]
    if hwc.ndim not in (2, 3) or (hwc.ndim == 3 and hwc.shape[2] != 3):
        raise StackError(f"Unsupported image shape for export: {arr.shape}")

    ext = out.suffix.lower()
    if ext in {".fits", ".fit", ".fts"}:
        from astropy.io import fits as _fits

        fin = hwc[np.isfinite(hwc)]
        hi_fill = float(np.max(fin)) if fin.size else 0.0
        clean_hwc = np.nan_to_num(hwc, nan=0.0, posinf=hi_fill, neginf=0.0).astype(np.float32)
        fits_data = np.moveaxis(clean_hwc, -1, 0) if clean_hwc.ndim == 3 else clean_hwc
        hdr = fits_header.copy() if fits_header is not None else _fits.Header()
        for k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "EXTEND", "BZERO", "BSCALE"):
            if k in hdr:
                del hdr[k]
        tmp = out.with_name(f"{out.stem}.tmp{ext}")
        _fits.PrimaryHDU(data=np.ascontiguousarray(fits_data, dtype=np.float32), header=hdr).writeto(
            tmp, overwrite=True
        )
        os.replace(tmp, out)
        return out

    safe01 = np.clip(np.nan_to_num(hwc, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    if ext in {".png", ".tif", ".tiff"} and int(bit_depth) == 16:
        enc_arr = np.round(safe01 * 65535.0).astype(np.uint16)
    elif ext in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
        enc_arr = np.round(safe01 * 255.0).astype(np.uint8)
    else:
        raise StackError(f"Unsupported image export extension: {ext!r}")

    bgr = cv2.cvtColor(enc_arr, cv2.COLOR_RGB2BGR) if enc_arr.ndim == 3 else enc_arr
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise StackError(f"Failed to encode image ({ext}): {out}")
    tmp = out.with_name(f"{out.stem}.tmp{ext}")
    buf.tofile(str(tmp))
    os.replace(tmp, out)
    return out


__all__ = ['stretch_to_8bit', 'save_jpg_preview', 'save_png_preview', 'save_unit_image']


def photo_export(
    rgb: np.ndarray,
    q: float = 8.0,
    saturation: float = 1.8,
    bp_sigma: float = 4.0,
    target_bg: float = 0.05,
    chroma_flatten: bool = True,
    report: bool = False,
):
    """PHOTO export — the "beautiful JPG" render, distinct from the
    analysis preview chain.

    The preview chain (calibrate_color=True star-WB) exists to MEASURE;
    applied twice it desaturates nebulosity to grey.  This module is the
    Siril-style export: background-subtracted linear RGB in, then

    1. medium-scale chroma flatten (16-100 px R-G/B-G field sampled on
       sky tiles — the blue blotches that the saturation boost would
       otherwise amplify),
    2. black point at sky + bp_sigma x noise,
    3. asinh stretch (q),
    4. saturation boost around luminance,
    5. background lifted to `target_bg` (the Siril look: dark brown-grey,
       never pitch black) and clipped.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if chroma_flatten:
        # medium-scale chroma field: block-mean at 32 px, robust-fit-free
        # (unlike flatten_background_chroma this also follows the nebula
        # fringe — it removes noise structure, not absolute colour)
        from scipy.ndimage import zoom as _zoom

        f = 32
        H, W = rgb.shape[:2]
        H4, W4 = (H // f) * f, (W // f) * f
        out = rgb.copy()
        for c in (0, 2):
            ch = rgb[..., c] - rgb[..., 1]
            blk = ch[:H4, :W4].reshape(H4 // f, f, W4 // f, f).mean(axis=(1, 3))
            up = _zoom(blk, f, order=1, mode="nearest")
            up = (up[:H, :W] if up.shape[0] >= H and up.shape[1] >= W
                  else np.pad(up, ((0, H - up.shape[0]), (0, W - up.shape[1])),
                              mode="edge"))
            out[..., c] = rgb[..., 1] + up
        rgb = out
        L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # background statistics on the POSITIVE part of the sky band: after
    # BE + neutralization half the sky pixels are pinned at exactly 0, so
    # naive medians/MADs over the full sky band degenerate (empty masks
    # downstream -> NaN rendered frame)
    # percentiles over FINITE values only — a single NaN pixel in L makes
    # every np.percentile NaN, which empties the band and poisons the
    # whole rendered frame
    Lfin = L[np.isfinite(L)]
    band = L[(L > 0.25) & (L < np.percentile(Lfin, 60))]
    if band.size < 100:
        band = L[np.isfinite(L) & (L < np.percentile(Lfin, 60))]
    sky = float(np.median(band))
    noise = 1.4826 * float(np.median(np.abs(band - sky))) if band.size else 1.0
    bp = sky + bp_sigma * noise
    x = np.clip((rgb - bp) / max(float(np.percentile(Lfin, 99.7)) - bp, 1e-6),
                0, None)
    out = np.arcsinh(q * x) / np.arcsinh(q)
    Ls = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    out = np.clip(Ls[..., None] + saturation * (out - Ls[..., None]), 0, 1)
    # Noise card measured HERE — on the stretched image BEFORE the
    # background lift+clip pins 70 % of pixels to one tie value (a display
    # image's own histogram cannot answer "co nhieu khong" anymore).
    Ls = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    # the black-point clip pins HALF the background at exactly 0 — measure
    # the grain on the pixels ABOVE the floor (what the eye actually sees)
    bmask = (Ls > 1e-4) & (Ls < np.percentile(Ls, 55))
    if bmask.sum() > 100:
        lv = Ls[bmask] - np.median(Ls[bmask])
        lum_sigma = float(1.4826 * np.median(np.abs(lv)))
        cv = (out[..., 0] - out[..., 2])[bmask]
        cv = cv - np.median(cv)
        chroma_sigma = float(1.4826 * np.median(np.abs(cv)))
    else:
        lum_sigma = chroma_sigma = 0.0
    card = dict(
        lum_sigma=lum_sigma,
        chroma_sigma=chroma_sigma,
        verdict="Grain σ=%.2f | Loang màu σ=%.2f (nền đã lift — grain thật "
                "đo trước lift)" % (lum_sigma, chroma_sigma),
    )

    # lift background to target (percentile-based — robust to ties)
    Lf = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    bgm = float(np.percentile(Lf, 30))
    lift = target_bg - min(bgm, target_bg)
    out = np.clip(out + lift, 0, 1)
    out = np.clip(out, 0, 1)
    return (out, card) if report else out


def noise_report(rgb: np.ndarray) -> dict:
    """NOISE REPORT CARD — "tao co nhiễu không?" trả lời bằng số, không bằng
    cảm giác.  In 4 chỉ số trên nền trời (P25-P60 band):
    - lum_sigma:  hạt sáng (grain) — <0.3 = mịn, >0.8 = lốm đốm
    - chroma_sigma: loang màu (red/blue speckle) — <0.3 = sạch
    - star_sharpness: median SNR đỉnh sao detect được (sao thật lấp lánh)
    - star_protection: % sao Gaia còn nổi trên nền sau xử lý
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # LOCAL-DEVIATION method: robust to ANY pedestal state (BE-neutralised
    # stacks pin half the sky at exactly 0 — global medians then measure
    # sky STRUCTURE, not grain).  dev = pixel minus its 51-px neighbourhood
    # median; grain = MAD of dev over near-median pixels.
    from scipy.ndimage import median_filter

    med51 = median_filter(L, size=51, mode="nearest")
    dev = L - med51
    core_dev = dev[np.abs(dev - np.median(dev)) < 1.5]
    lum_sigma = (float(1.4826 * np.median(np.abs(core_dev)))
                 if core_dev.size > 100 else 0.0)
    chroma = rgb[..., 0] - rgb[..., 2]
    medc = median_filter(chroma, size=51, mode="nearest")
    devc = chroma - medc
    core_c = devc[np.abs(devc - np.median(devc)) < 1.5]
    chroma_sigma = (float(1.4826 * np.median(np.abs(core_c)))
                    if core_c.size > 100 else 0.0)
    # star sharpness: peaks measured ABOVE the local background
    from astrostack.quality.star_detection import detect_and_refine_stars

    stars = detect_and_refine_stars(L - med51, max_stars=40)
    # refine_centroid can return NaN brightness for marginal detections
    snrs = sorted((float(s.brightness) / max(lum_sigma, 1e-6)
                   for s in stars
                   if np.isfinite(s.brightness) and s.brightness > 0),
                  reverse=True)
    report = dict(
        lum_sigma=lum_sigma,
        chroma_sigma=chroma_sigma,
        n_stars_detected=len(stars),
        top_star_snr=snrs[0] if snrs else 0.0,
        median_star_snr=snrs[len(snrs) // 2] if snrs else 0.0,
    )
    verdict = []
    verdict.append("Grain (lum σ=%.2f): %s" % (
        lum_sigma, "MỊN" if lum_sigma < 0.3 else "TRUNG BÌNH" if lum_sigma < 0.8 else "ĐỔ MỚI"))
    verdict.append("Loang màu (chroma σ=%.2f): %s" % (
        chroma_sigma, "SẠCH" if chroma_sigma < 0.3 else "NHÌN THẤY" if chroma_sigma < 0.8 else "DÀY"))
    verdict.append("Sao: %d detect, SNR top %.0f" % (
        len(stars), report["top_star_snr"]))
    report["verdict"] = "; ".join(verdict)
    return report
