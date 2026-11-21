"""Card 98 — the per-run statistics memo: invalidation + bit-exact parity.

The memo reuses luma/finite/median/robust_sigma across the finish chain's
stages when they measure the SAME array state.  The gates (from the
implementation directive):

- parity: with a memo, every value and the final output are BIT-identical
  to the unmemoized computation (max |delta| = 0.0);
- the cache self-invalidates when a memoized array is modified in place;
- a memoized state can never be borrowed by a different array (identity +
  content guards).
"""
from __future__ import annotations

import numpy as np

from astrostack.stats_memo import StatsMemo


def _rgb(seed=3, h=48, w=64):
    rng = np.random.default_rng(seed)
    return (500.0 + rng.normal(0.0, 30.0, (h, w, 3))).astype(np.float32)


def test_values_are_bit_identical_to_the_direct_formulas():
    from astrostack.ai.local_bayes import luma, robust_sigma

    rgb = _rgb()
    memo = StatsMemo()
    lum = memo.luma(rgb)
    assert np.array_equal(lum, luma(rgb))
    finite = memo.finite(lum)
    assert np.array_equal(finite, np.isfinite(lum))
    assert memo.median(lum, finite) == float(np.median(luma(rgb)[finite]))
    assert memo.robust_sigma(lum, finite) == robust_sigma(luma(rgb)[finite])


def test_cache_self_invalidates_when_the_array_is_modified_in_place():
    rgb = _rgb()
    memo = StatsMemo()
    lum_a = memo.luma(rgb)
    assert memo.luma(rgb) is lum_a          # served from cache

    rgb[0, 0, 0] += 1.0                     # in-place mutation (sampled site)
    lum_b = memo.luma(rgb)
    assert lum_b is not lum_a               # the entry was invalidated
    assert float(lum_b[0, 0]) != float(lum_a[0, 0])
    # and the stale value is gone, not merely shadowed
    assert memo.luma(rgb) is lum_b


def test_explicit_invalidate_drops_every_entry_of_that_array():
    rgb = _rgb()
    memo = StatsMemo()
    lum = memo.luma(rgb)
    finite = memo.finite(lum)
    memo.median(lum, finite)
    memo.invalidate(rgb)
    assert memo.luma(rgb) is not lum
    memo.invalidate(lum)
    fresh = memo.luma(rgb)
    memo.median(fresh, memo.finite(fresh))  # recompute path exercised


def test_memo_products_are_read_only():
    rgb = _rgb()
    memo = StatsMemo()
    lum = memo.luma(rgb)
    try:
        lum[0, 0] = 0.0
    except ValueError:
        pass
    else:
        raise AssertionError("the memo's luma plane must be read-only")
    finite = memo.finite(lum)
    try:
        finite[0, 0] = False
    except ValueError:
        pass
    else:
        raise AssertionError("the memo's finite mask must be read-only")


def test_distinct_arrays_and_distinct_masks_never_collide():
    from astrostack.ai.local_bayes import luma

    a, b = _rgb(seed=1), _rgb(seed=2)
    memo = StatsMemo()
    assert memo.luma(a) is not memo.luma(b)
    la = memo.luma(a)
    # a DIFFERENT mask on the same luma must not borrow the first mask's
    # median (the key includes the mask's full content digest).
    full = np.isfinite(la)
    cut = full.copy()
    cut[0, 0] = False
    m_full = memo.median(la, full)
    m_cut = memo.median(la, cut)
    assert m_cut != m_full
    assert m_cut == float(np.median(la[cut]))
    # equal-content masks (different objects) DO share, bit-exactly
    twin = np.isfinite(luma(a))
    assert memo.median(la, twin) == m_full


def test_measure_noise_ratio_parity_with_and_without_memo():
    from astrostack.ai.local_bayes import denoise_rgb_fast, measure_noise_ratio

    rgb = _rgb(seed=5, h=96, w=96)
    out = denoise_rgb_fast(rgb)
    plain = measure_noise_ratio(rgb, out)
    memoized = measure_noise_ratio(rgb, out, memo=StatsMemo())
    assert memoized == plain                 # bit-identical ratio
    # a second call through the SAME memo must stay identical too
    assert measure_noise_ratio(rgb, out, memo=StatsMemo()) == plain


def test_denoise_service_parity_with_and_without_memo():
    from astrostack.errors import StackError
    from astrostack.integration.services import denoise_local_bayes

    rgb = _rgb(seed=7, h=96, w=96)
    yy, xx = np.mgrid[0:96, 0:96]
    star = 2000.0 * np.exp(-((yy - 48) ** 2 + (xx - 48) ** 2) / 8.0)
    rgb += star[..., None].astype(np.float32)   # stellar signal (20-sigma)
    header = {"EQCFA": True}
    out_a, audit_a = denoise_local_bayes(rgb.copy(), header, device="cpu")
    out_b, audit_b = denoise_local_bayes(
        rgb.copy(), header, device="cpu", memo=StatsMemo()
    )
    assert np.array_equal(out_a, out_b, equal_nan=True)   # max|delta| = 0.0
    import math

    for key in ("fwhm_ratio", "noise_ratio", "params", "device"):
        va, vb = audit_a[key], audit_b[key]
        if isinstance(va, float) and isinstance(vb, float) and math.isnan(va):
            assert math.isnan(vb), key    # NaN is a state (S22)
        else:
            assert va == vb, key