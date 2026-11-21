"""Card 95 — the finish artifact's self-check measures only its subset.

`measure_master_evidence` ran the full star-integrity + beauty pass for
EVERY artifact; the post-processed finish artifact is checked against
the state-robust subset alone (card 70) and the full pass cost **8.4 s**
on a stretched artifact (the detector explodes on the stretched noise).
`state_only=True` measures exactly the three facts the subset reads.

Pinned (CPU):

- the three state fields are bit-identical to the full pass's same
  fields (the state subset must not drift from the full measurement);
- a degenerate (all-zero) artifact still REFUSES under the state subset
  (the card-67 catch that motivated the finish-artifact check).
"""
from __future__ import annotations

import numpy as np

from astrostack.qc.self_check import (
    SelfCheckEvidence,
    measure_master_evidence,
    self_check,
)


def _artifact(seed=5, h=128, w=128, nan_corner=True):
    rng = np.random.default_rng(seed)
    img = (1000.0 + rng.normal(0.0, 30.0, (h, w, 3))).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    img += (300.0 * np.exp(
        -((xx - 60) ** 2 + (yy - 64) ** 2) / (2 * 3.0 ** 2)))[:, :, None]
    img[2, 2] = 65535.0          # one saturated pixel
    if nan_corner:
        img[:4, :4] = np.nan      # a NaN patch
    return img


def test_state_subset_fields_match_the_full_pass_exactly():
    img = _artifact()
    full = measure_master_evidence(img)
    state = measure_master_evidence(img, state_only=True)
    assert state.nan_fraction == full.nan_fraction
    assert state.sat_fraction == full.sat_fraction
    assert state.content_range == full.content_range
    # the subset leaves the expensive fields unmeasured
    assert state.n_stars is None and state.fwhm_px is None
    assert state.sky_level is None and state.delta_e_sky is None


def test_degenerate_artifact_still_refuses_under_the_state_subset():
    zero = np.zeros((64, 64, 3), dtype=np.float32)
    state = measure_master_evidence(zero, state_only=True)
    verdict = self_check(state, state_only=True)
    assert not verdict.ok
    assert any("degenerate" in r for r in verdict.reasons)


def test_state_evidence_is_default_safe():
    # an evidence built from nothing must skip, not refuse
    verdict = self_check(SelfCheckEvidence(), state_only=True)
    assert verdict.ok