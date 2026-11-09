"""Production normalisation contract for ``OnnxDenoiser.denoise_tiled``.

The shipped inference path and the Alcyone trainer must share ONE contract
(``src/astrostack/ai/onnx_denoise.py``, commit 443028c)::

    z   = (x - sky) / sigma      # sky defaults to median(channel 0)
    out = z_out * sigma + sky

``scale`` is the LEGACY N2V divisor (``out = z * scale``) and is only used
when ``sigma`` is None.  The pre-patch shipped path used ``scale`` and never
subtracted the sky, which measured -1036 ADU of bias and a x4.09
high-frequency noise increase on a real master.

These tests are model-free: an identity/zero stub session replaces the ONNX
Runtime session, so no .onnx file, GPU, network or random source is touched.
Each one is written to FAIL on the old contract, not merely to describe the
new one.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from astrostack.ai.onnx_denoise import OnnxDenoiser


class _StubSession:
    """Minimal ONNX session stand-in: ``run`` applies ``transform`` to the
    NCHW feed and returns one array of the same shape (what the real net
    guarantees)."""

    def __init__(self, transform) -> None:
        self._transform = transform
        self.input_name = "input"
        self.output_name = "output"

    def get_inputs(self):
        return [SimpleNamespace(name=self.input_name)]

    def get_outputs(self):
        return [SimpleNamespace(name=self.output_name)]

    def run(self, output_names, feeds):
        x = np.asarray(feeds[self.input_name], dtype=np.float32)
        out = np.asarray(self._transform(x), dtype=np.float32)
        assert out.shape == x.shape, "stub net must preserve shape"
        assert output_names == [self.output_name]
        return [out]


def _denoiser(transform) -> OnnxDenoiser:
    """``OnnxDenoiser`` with a stub session — no model file is loaded."""
    d = OnnxDenoiser.__new__(OnnxDenoiser)
    d.model_path = "<stub>"
    d.session = _StubSession(transform)
    d.input_name = d.session.input_name
    d.output_name = d.session.output_name
    return d


def _ramp_image(h: int = 96, w: int = 96, sky: float = 812.5,
                span: float = 240.0) -> np.ndarray:
    """Deterministic 3-channel ramp on a sky pedestal (no RNG).

    Rows/cols ramp independently so tile seams show up as steps, and the
    pedestal makes a missing sky subtraction a large, obvious offset.
    """
    y = np.linspace(0.0, span, h, dtype=np.float32)
    x = np.linspace(0.0, span / 2.0, w, dtype=np.float32)
    plane = sky + y[:, None] + x[None, :]
    return np.repeat(plane[..., None], 3, axis=2).astype(np.float32)


def test_identity_roundtrip_under_sigma():
    """(x - sky)/sigma then *sigma + sky must be the identity.

    Fails if normalise/denormalise disagree (e.g. sky subtracted on the way
    in and `scale` applied on the way out, the pre-patch behaviour).
    """
    img = _ramp_image()
    out = _denoiser(lambda x: x).denoise_tiled(img, sigma=2.8)

    assert out.shape == img.shape
    worst = float(np.max(np.abs(out - img)))
    assert worst < 1e-3, f"sigma round-trip is not the identity: {worst:.3e}"


def test_sky_is_subtracted_and_restored():
    """A net that outputs all zeros must land the image on the sky level.

    ``out = z_out * sigma + sky`` with ``z_out == 0`` is exactly the sky, for
    every pixel.  This is THE assertion that fails when the sky subtraction is
    dropped: the old path returns ``0 * scale == 0`` instead of ~sky.
    """
    img = _ramp_image()
    sky = float(np.median(img[..., 0]))
    assert sky > 100.0, "fixture lost its sky pedestal"

    zeros = _denoiser(lambda x: np.zeros_like(x))
    out = zeros.denoise_tiled(img, sigma=2.8)
    np.testing.assert_allclose(
        out, np.float32(sky), atol=1e-3,
        err_msg="zero-output net must reconstruct the sky, not the pedestal offset",
    )

    # Legacy path (sigma is None): out = z * scale, so zeros stay zeros.
    legacy = zeros.denoise_tiled(img, scale=2769.47)
    assert float(np.max(np.abs(legacy))) < 1e-3, "legacy scale path drifted from 0"


def test_sigma_wins_over_scale():
    """Passing both knobs must take the sigma contract, never the N2V divisor.

    The legacy branch would return ``0 * 999 == 0``; the sigma branch returns
    the sky.  Neither 0 nor a 999-scaled value is acceptable.
    """
    img = _ramp_image()
    sky = float(np.median(img[..., 0]))

    out = _denoiser(lambda x: np.zeros_like(x)).denoise_tiled(
        img, sigma=2.8, scale=999.0
    )
    np.testing.assert_allclose(
        out, np.float32(sky), atol=1e-3,
        err_msg="sigma must take precedence over the legacy scale divisor",
    )


def test_tiled_identity_roundtrip_is_seamless():
    """Same identity property with a multi-tile layout (160x96, 8 tiles).

    Catches seam/feather-weight bugs in the sigma branch: a tile that gets
    denormalised with the wrong sky/sigma would step at the overlap.
    """
    img = _ramp_image(h=160, w=96, sky=400.0, span=180.0)
    calls: list[int] = []

    def identity(x):
        calls.append(1)
        return x

    out = _denoiser(identity).denoise_tiled(img, tile=64, overlap=16, sigma=2.8)

    assert len(calls) > 1, f"expected multiple tiles, net ran {len(calls)} time(s)"
    worst = float(np.max(np.abs(out - img)))
    assert worst < 1e-3, f"tiled sigma round-trip is not the identity: {worst:.3e}"