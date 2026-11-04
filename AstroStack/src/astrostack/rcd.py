"""RCD-style demosaicing for GRBG mosaics.

Green is interpolated directionally from its four orthogonal green
neighbours (Hamilton-Adams style gradient selection without a
second-order correction term, so flat regions stay exact), then red and
blue are interpolated on the colour-difference planes ``R - G`` and
``B - G`` with bilinear weights.  Working on colour differences keeps
brightness gradients from leaking across channels.
"""

from __future__ import annotations

import numpy as np

from astrostack.errors import StackError


def _mean_of(
    samples: tuple[np.ndarray, ...],
    masks: tuple[np.ndarray, ...],
    shape: tuple[int, int],
) -> np.ndarray:
    """Mean of the valid neighbours; NaN where none is valid."""
    total = np.zeros(shape, dtype=np.float32)
    count = np.zeros(shape, dtype=np.float32)
    for sample, mask in zip(samples, masks):
        total += np.where(mask, sample, 0.0)
        count += mask
    result = np.full(shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=result, where=count > 0)
    return result


def debayer_grbg_rcd(
    mosaic: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return RGB float pixels from an even-sized GRBG mosaic."""
    values = np.asarray(mosaic)
    if values.ndim != 2 or values.shape[0] % 2 or values.shape[1] % 2:
        raise StackError("RCD requires an even-sized 2D GRBG mosaic.")

    values = np.asarray(values, dtype=np.float32)
    height, width = values.shape
    valid = np.isfinite(values)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != values.shape:
            raise StackError("The CFA validity mask must match the mosaic dimensions.")
        valid &= mask

    even = np.arange(height)[:, None] % 2 == 0
    odd = ~even
    even_columns = np.arange(width)[None, :] % 2 == 0
    odd_columns = ~even_columns

    green_even_even = even & even_columns
    green_odd_odd = odd & odd_columns
    red_sites = even & odd_columns
    blue_sites = odd & even_columns
    green_sites = green_even_even | green_odd_odd

    # -- green plane ------------------------------------------------------
    # In GRBG every red/blue site has green directly above, below, left and
    # right of it, so green is interpolated from those four neighbours.  The
    # axis with the smaller green gradient is preferred; on a flat axis the
    # mean is exact, which is what keeps smooth gradients artefact-free.
    padded = np.pad(np.where(valid, values, 0.0), 1, mode="reflect")
    padded_valid = np.pad(valid, 1, mode="reflect")
    left, right = padded[1:-1, :-2], padded[1:-1, 2:]
    up, down = padded[:-2, 1:-1], padded[2:, 1:-1]
    left_valid = padded_valid[1:-1, :-2].astype(bool)
    right_valid = padded_valid[1:-1, 2:].astype(bool)
    up_valid = padded_valid[:-2, 1:-1].astype(bool)
    down_valid = padded_valid[2:, 1:-1].astype(bool)

    horiz = _mean_of(
        (left, right),
        (left_valid, right_valid),
        values.shape,
    )
    vert = _mean_of(
        (up, down),
        (up_valid, down_valid),
        values.shape,
    )
    grad_h = np.abs(
        np.where(left_valid, left, 0.0) - np.where(right_valid, right, 0.0)
    )
    grad_h = np.where(left_valid & right_valid, grad_h, np.inf)
    grad_v = np.abs(
        np.where(up_valid, up, 0.0) - np.where(down_valid, down, 0.0)
    )
    grad_v = np.where(up_valid & down_valid, grad_v, np.inf)

    use_h = (grad_h < grad_v) | ~np.isfinite(vert)
    use_v = (grad_v < grad_h) | ~np.isfinite(horiz)
    # On ties / NaN gradients fall back to the plain mean (never NaN-propagate:
    # NaN green would poison red/blue via the G+R-G reconstruction).
    green_interp = np.where(use_h, horiz, vert)
    tie = (~use_h & ~use_v) | ~np.isfinite(green_interp)
    with np.errstate(invalid="ignore"):
        mean_hv = np.nanmean(np.stack([horiz, vert]), axis=0).astype(np.float32)
    green_interp = np.where(tie, mean_hv, green_interp)
    green_interp = np.where(np.isfinite(green_interp), green_interp, 0.0)

    green = np.where(green_sites, values, green_interp).astype(np.float32)
    green = np.where(valid | np.isfinite(green), green, np.nan)
    # Measured green samples must survive bit-exact.
    green = np.where(green_sites & valid, values, green)
    green_valid = np.isfinite(green)
    green = np.where(green_valid, green, np.nan)

    # -- red / blue on the colour-difference planes -----------------------
    def interpolate_colour(
        sites: np.ndarray,
        green_row_is_horizontal: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate one chroma plane; returns (estimate, known)."""
        plane = np.where(sites, values, np.nan).astype(np.float32)
        known = np.isfinite(plane)
        difference = np.where(known, plane - green, np.nan)
        difference = np.where(np.isfinite(difference), difference, 0.0)
        difference_known = known

        pdiff = np.pad(
            np.where(difference_known, difference, 0.0), 1, mode="reflect"
        )
        pknown = np.pad(difference_known, 1, mode="reflect").astype(bool)
        d_left, d_right = pdiff[1:-1, :-2], pdiff[1:-1, 2:]
        d_up, d_down = pdiff[:-2, 1:-1], pdiff[2:, 1:-1]
        k_left, k_right = pknown[1:-1, :-2], pknown[1:-1, 2:]
        k_up, k_down = pknown[:-2, 1:-1], pknown[2:, 1:-1]

        horizontal = _mean_of((d_left, d_right), (k_left, k_right), values.shape)
        vertical = _mean_of((d_up, d_down), (k_up, k_down), values.shape)
        diagonal = _mean_of(
            (
                pdiff[:-2, :-2],
                pdiff[:-2, 2:],
                pdiff[2:, :-2],
                pdiff[2:, 2:],
            ),
            (
                pknown[:-2, :-2],
                pknown[:-2, 2:],
                pknown[2:, :-2],
                pknown[2:, 2:],
            ),
            values.shape,
        )

        if green_row_is_horizontal:
            # Red: green sites sharing a row with red (green_ee) have red
            # left/right; green sites sharing a column (green_oo) have red
            # above/below.
            at_green = np.where(green_even_even, horizontal, vertical)
        else:
            # Blue: mirrored — green_ee shares a column with blue (vertical
            # neighbours are blue), green_oo shares a row (horizontal are
            # blue).  The old code had these swapped, smearing R into B.
            at_green = np.where(green_even_even, vertical, horizontal)
        # At green sites prefer the axis estimate, fall back to diagonal.
        at_green = np.where(np.isfinite(at_green), at_green, diagonal)
        estimate = np.where(green_sites, at_green, diagonal)
        estimate = np.where(np.isfinite(estimate), estimate, vertical)
        estimate = np.where(np.isfinite(estimate), estimate, horizontal)
        estimate = np.where(np.isfinite(estimate), estimate, diagonal)
        estimate = np.where(np.isfinite(estimate), estimate, 0.0)
        return estimate.astype(np.float32), known

    red_estimate, red_known = interpolate_colour(red_sites, True)
    blue_estimate, blue_known = interpolate_colour(blue_sites, False)

    red = np.where(
        red_known, values, (green + red_estimate).astype(np.float32)
    ).astype(np.float32)
    blue = np.where(
        blue_known, values, (green + blue_estimate).astype(np.float32)
    ).astype(np.float32)
    # Measured red/blue samples must survive bit-exact.
    red = np.where(red_sites & valid, values, red)
    blue = np.where(blue_sites & valid, values, blue)
    red = np.where(valid | np.isfinite(red), red, np.nan)
    blue = np.where(valid | np.isfinite(blue), blue, np.nan)

    return np.stack((red, green, blue), axis=-1).astype(np.float32, copy=False)


__all__ = ["debayer_grbg_rcd"]
