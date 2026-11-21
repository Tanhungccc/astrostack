"""Per-run image-statistics memo (card 98).

One ``StatsMemo`` lives for a single post-stack services run (one
``run_auto_finish`` chain).  It caches the statistics the chain computes
more than once on the SAME image state — ``luma``, the finite mask,
``median(lum[finite])``, ``robust_sigma(lum[finite])`` — so the denoise
preconditions and ``measure_noise_ratio``'s original side stop
recomputing identical values (Chronos ``Đ4`` at the image level: one
state is measured once).

**Invalidation contract (the gate of this module).**  A cache key is
bound to the array's identity AND to a content guard, never to a name:

- ``luma``/``finite`` are keyed by ``(id(arr), tripwire(arr))`` where the
  tripwire is a sampled digest over a fixed ``[::7]`` grid plus
  shape/dtype.  Any mutation that touches a sampled site invalidates the
  entry automatically (``tests/test_stats_memo.py`` locks this).  An
  in-place mutation confined to UNSAMPLED sites is undetectable by
  construction — the chain's contract is that a memoized array is never
  mutated in place (every stage returns a fresh array), and this guard
  is the same class of tripwire as the ``(path, size, mtime)`` key of the
  file-metadata caches.  ``invalidate(arr)`` is the explicit escape.
- the finite MASK is keyed by a FULL digest of its bytes (bool masks are
  cheap to hash exactly), so two different-but-equal masks — the denoise
  uses ``isfinite(lum)`` while ``measure_noise_ratio`` intersects both
  planes — share the same statistics bit-exactly, and a differing mask
  can never borrow them.
- every cached product the memo hands out (the luma plane, the finite
  mask) is marked READ-ONLY: mutating one raises loudly instead of
  silently poisoning the cache.

Formulas are the callers' own — the memo only skips recomputation of an
identical computation on an identical state; there is no decimation and
no redefinition (card 97's line).
"""
from __future__ import annotations

import hashlib

import numpy as np


def _tripwire(arr: np.ndarray) -> bytes:
    """Sampled content digest: shape + dtype + the ``[::7]`` grid.

    Cheap (a few ms on a 25 Mpx plane) and honest about its scope: see
    the module docstring — sampled sites are a tripwire, not a proof.
    """
    view = arr[::7, ::7, ...] if arr.ndim >= 2 else arr[::7]
    h = hashlib.blake2b(digest_size=8)
    h.update(repr((arr.shape, arr.dtype.str, arr.ndim)).encode("ascii"))
    h.update(np.ascontiguousarray(view).tobytes())
    return h.digest()


def _full_digest(arr: np.ndarray) -> bytes:
    """Exact content digest (used for finite masks — bool is cheap)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(repr((arr.shape, arr.dtype.str)).encode("ascii"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.digest()


class StatsMemo:
    """Per-run statistics cache.  Create one per services run; thread it
    through the chain's stages; drop it with the run."""

    def __init__(self) -> None:
        # (kind, key...) -> (strong refs..., value); strong refs make an
        # id() reuse impossible while the entry is live.
        self._luma: dict[tuple, tuple] = {}
        self._finite: dict[tuple, tuple] = {}
        self._stats: dict[tuple, tuple] = {}

    # -- invalidation -------------------------------------------------
    def invalidate(self, arr: np.ndarray) -> None:
        """Drop every entry bound to this array object."""
        arr_id = id(arr)
        for store in (self._luma, self._finite, self._stats):
            for key in [k for k in store if arr_id in k]:
                del store[key]

    # -- products -----------------------------------------------------
    def luma(self, rgb: np.ndarray) -> np.ndarray:
        """``0.299*R + 0.587*G + 0.114*B`` — the shared formula of
        :func:`astrostack.ai.local_bayes.luma` and
        :func:`astrostack.stretch.flatten_background_chroma` (bit-identical
        expression text, so sharing is exact)."""
        key = ("luma", id(rgb), _tripwire(rgb))
        hit = self._luma.get(key)
        if hit is not None and hit[0] is rgb:
            return hit[1]
        from astrostack.ai.local_bayes import luma as _luma_formula

        lum = _luma_formula(rgb)
        lum.flags.writeable = False
        self._luma[key] = (rgb, lum)
        return lum

    def finite(self, lum: np.ndarray) -> np.ndarray:
        """``np.isfinite(lum)`` — read-only, keyed by the luma's identity
        and the mask's exact content (see the module docstring)."""
        lum_key = (id(lum), _tripwire(lum))
        for key, (ref_lum, mask) in self._finite.items():
            if key[0] == "finite" and key[1] == lum_key and ref_lum is lum:
                return mask
        mask = np.isfinite(lum)
        mask.flags.writeable = False
        self._finite[("finite", lum_key)] = (lum, mask)
        return mask

    def median(self, lum: np.ndarray, finite: np.ndarray) -> float:
        """``float(np.median(lum[finite]))`` — exact formula, cached."""
        hit = self._stats.get(self._stats_key("median", lum, finite))
        return float(hit[0]) if hit is not None else float(
            self._set("median", lum, finite, float(np.median(lum[finite])))
        )

    def robust_sigma(self, lum: np.ndarray, finite: np.ndarray) -> float:
        """``local_bayes.robust_sigma(lum[finite])`` — exact formula."""
        hit = self._stats.get(self._stats_key("robust_sigma", lum, finite))
        if hit is not None:
            return float(hit[0])
        from astrostack.ai.local_bayes import robust_sigma as _sigma

        return float(
            self._set(
                "robust_sigma", lum, finite, float(_sigma(lum[finite]))
            )
        )

    # -- internals ----------------------------------------------------
    @staticmethod
    def _stats_key(kind: str, lum: np.ndarray, finite: np.ndarray) -> tuple:
        return (kind, id(lum), _tripwire(lum), _full_digest(finite))

    def _set(self, kind: str, lum: np.ndarray, finite: np.ndarray,
             value: float) -> float:
        self._stats[self._stats_key(kind, lum, finite)] = (value, lum, finite)
        return value