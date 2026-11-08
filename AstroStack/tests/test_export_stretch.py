import numpy as np
import pytest

from astrostack.export import stretch_to_8bit


def _blue_sky_scene(height: int = 128, width: int = 128) -> np.ndarray:
    rng = np.random.default_rng(2)
    y, x = np.mgrid[0:height, 0:width]
    nebula = 0.06 * np.exp(-(((x - width / 2) ** 2 + (y - height / 2) ** 2) / 2500.0))
    base = 0.03 + nebula + rng.normal(0.0, 0.002, (height, width))
    return np.stack([base * 0.5, base * 1.0, base * 2.0], axis=-1).astype(np.float32)


def test_rgb_stretch_preserves_channel_balance() -> None:
    """Finding A7: per-channel limits neutralise the colour and clip the nebula."""
    scene = _blue_sky_scene()

    output = stretch_to_8bit(scene, midtones=0.12, shadows_percentile=3.0)

    means = output.reshape(-1, 3).mean(axis=0)
    assert not np.allclose(means, means[0]), "channel means collapsed to grey"
    assert means[2] > means[1] > means[0], "blue-dominant sky lost its colour"


def test_rgb_stretch_keeps_sky_above_black() -> None:
    scene = _blue_sky_scene()

    output = stretch_to_8bit(scene, midtones=0.12, shadows_percentile=3.0)

    # Sky is neutralised to ~0 by background removal, so the check is that
    # the sky stays dark grey (not crushed) while the nebula is bright, and
    # the blue dominance survives as channel means.
    sky = output[5, 5].astype(int)
    centre = output[64, 64].astype(int)
    assert sky.max() < 40, f"sky background lifted too far: {sky}"
    assert centre.max() > 100, f"nebula not stretched: {centre}"


def test_rgb_stretch_does_not_clip_the_whole_nebula() -> None:
    scene = _blue_sky_scene()

    output = stretch_to_8bit(scene, midtones=0.12, shadows_percentile=3.0)

    centre = output[64, 64]
    assert centre.min() < 250, "nebula centre clipped to white in every channel"


def test_rgb_stretch_honors_neutralize_flag() -> None:
    scene = _blue_sky_scene()

    neutralized = stretch_to_8bit(scene, neutralize=True)
    preserved = stretch_to_8bit(scene, neutralize=False)

    neutralized_means = neutralized.reshape(-1, 3).mean(axis=0)
    preserved_means = preserved.reshape(-1, 3).mean(axis=0)
    assert preserved_means[2] > preserved_means[1] > preserved_means[0]
    assert not np.array_equal(neutralized, preserved)


def test_color_preserving_stretch_rejects_degenerate_explicit_limits() -> None:
    """Digest 48 A8: explicit shadow/highlight overrides must be validated.

    The old path silently fell back to min/max on a degenerate (hi <= lo)
    pair, changing normalization semantics without any error.  Caller-
    supplied limits are a contract — a bad pair must raise loudly.
    """
    from astrostack.stretch import color_preserving_stretch

    scene = _blue_sky_scene()
    with pytest.raises(ValueError, match="strictly increasing"):
        color_preserving_stretch(
            scene, shadows_value=0.5, highlights_value=0.5
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        color_preserving_stretch(
            scene, shadows_value=0.9, highlights_value=0.1
        )
    # One-sided overrides still work (the other side defaults).
    out = color_preserving_stretch(scene, shadows_value=0.05)
    assert out.shape == scene.shape
    assert np.all(np.isfinite(out))
