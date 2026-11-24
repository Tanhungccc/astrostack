"""Frame-major fused GPU stack: one read per frame, calibrate, register, warp.

Pipeline per frame: read once, calibrate (bias/dark/flat) + cosmetic + CFA
convert in one device pass, phase-correlate against frame 0, Keys-cubic warp,
and accumulate into a full-frame device accumulator (no tile loop).  This is
the S3/P5-P8 line from `reports/research_20261111/02_research_card_s3_fused_gpu.md`.

Combination
-----------
``combine="mean"`` (default, P8 behaviour) is a single streaming pass: sum and
sum-of-squares per pixel, result ``sum / count``.  O(1) memory in the frame
count, so the 120-frame prototype cap is gone.

``combine="sigma"`` adds rejection.  A median/1.4826*MAD mask (the tile
combiner's ``weighted_sigma_clip``) needs every sample of a pixel at once, so it
cannot be streamed; instead this path runs **two passes** over the stack:

1. accumulate ``sum``, ``sum of squares``, ``count`` per pixel → ``mean``, ``sigma``;
2. re-warp each frame and accumulate only samples with
   ``|x - mean| <= sigma_low * sigma`` / ``x - mean <= sigma_high * sigma``.

Registrations are computed in pass 1 and replayed in pass 2, so phase
correlation never runs twice.  The estimator is ordinary kappa-sigma, NOT the
winsorized estimator of ``fits_stack``; the measured difference is recorded in
the card (§12) rather than papered over.

Normalization: ``normalize`` mirrors the tiled path's Siril ``-norm``
contract — per-frame IKSS coefficients (median / 1.4826·MAD on
1/4-downsampled raw reads, reference = frame 0) from
``fits_stack._estimate_frame_normalization``, applied to every warped frame
in both passes.  A degenerate reference aborts the run loudly; fused never
stacks unnormalized by accident (that was the measured 2.9 ADU gap to the
tiled path, card §12).

Parity target: same dither/warp kernels as the tiled path, so the output must
match the tiled GPU mean within the measured 0.1 ADU envelope.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.backends import BackendError, CudaBackend
from astrostack.errors import StackError
from astrostack.fits_io import detect_cfa_pattern, discover_fits_files

__all__ = ["stack_fused_gpu"]

_MIN_REJECT_SAMPLES = 3
_FUSED_CHECKPOINT_VERSION = 1
_FUSED_CHECKPOINT_MIN_INTERVAL_S = 5.0
_FUSED_META_FIELDS = 8


def _align8(n: int) -> int:
    return (n + 7) & ~7


def _fused_work_path(output_path: Path) -> Path:
    """Same sidecar namespace as the tiled checkpoint (one output, one token)."""
    from astrostack.fits_stack import _checkpoint_paths

    return _checkpoint_paths(output_path)[0]


def _fused_work_size(height: int, width: int, combine: str, n_frames: int) -> int:
    """Byte layout: [total f64][count f32][sq f64]?[clip_total f64]?
    [clip_count f32]?[affines f32 ×N×8][meta 8×i64], each section
    8-byte aligned.  Deterministic in (shape, combine, N) so a resume can
    validate the file size like the tiled checkpoint does."""
    px = height * width * 3
    size = _align8(px * 8) + _align8(px * 4)  # total, count
    if combine in ("sigma", "hybrid"):
        size += _align8(px * 8) + _align8(px * 8) + _align8(px * 4)
    size += _align8(n_frames * 8 * 4)  # affine rows
    size += _FUSED_META_FIELDS * 8
    return size


def _fused_config_hash(
    paths,
    *,
    shape,
    combine: str,
    sigma_low: float,
    sigma_high: float,
    normalize: str,
    virtual_dither: bool,
    cfa: str,
    warm_fraction: float,
    batch: int,
    dark_bias_subtracted: bool,
    bias_path,
    dark_path,
    flat_path,
    weight_source: str = "none",
    weight_auto_clip: float = 5.0,
    quality_scores_path=None,
    filters=None,
    affine_digest: str | None = None,
) -> str:
    from astrostack.fits_stack import _file_fingerprint

    def _fp(p):
        return _file_fingerprint(Path(p)) if p is not None else None

    config = {
        "version": _FUSED_CHECKPOINT_VERSION,
        "engine": "fused",
        "shape": [shape[0], shape[1]],
        "combine": combine,
        "sigma_low": sigma_low,
        "sigma_high": sigma_high,
        "normalize": normalize,
        "virtual_dither": bool(virtual_dither),
        "cfa": cfa,
        "warm_fraction": warm_fraction,
        "batch": int(batch),
        "dark_bias_subtracted": bool(dark_bias_subtracted),
        "bias": _fp(bias_path),
        "dark": _fp(dark_path),
        "flat": _fp(flat_path),
        "weight_source": weight_source,
        "weight_auto_clip": weight_auto_clip,
        "quality_scores": _fp(quality_scores_path),
        "filters": (
            None
            if filters is None
            else [
                filters.fwhm_min, filters.fwhm_max, filters.round_min,
                filters.round_max, filters.bkg_min, filters.bkg_max,
            ]
        ),
        "frames": [_file_fingerprint(p) for p in paths],
    }
    if affine_digest is not None:
        # Only similarity-map runs add the key: None would change every
        # existing phase-translation checkpoint hash.
        config["affine_digest"] = affine_digest
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _save_fused_checkpoint(
    work_path: Path,
    *,
    work_size: int,
    offsets: dict[str, int],
    height: int,
    width: int,
    combine: str,
    n_frames: int,
    config_hash: str,
    stage: str,
    completed: int,
    n_used: int,
    rejected_samples: int,
    affine_rows: np.ndarray,
    accumulators: dict[str, np.ndarray],
) -> None:
    """Persist accumulators + progress as ONE file, meta written last.

    Crash before the meta lands leaves a file whose meta is incomplete or
    whose hash does not match — resume then refuses loudly instead of
    half-trusting it (the same contract as the tiled checkpoint, minus the
    separate JSON: one fsync, no two-file window).
    """
    px = height * width * 3
    try:
        mm = np.memmap(
            work_path,
            dtype=np.uint8,
            mode="r+" if work_path.exists() else "w+",
            shape=(work_size,),
        )

        def _put(name: str, array: np.ndarray, dtype) -> None:
            host = np.asarray(array, dtype=dtype)
            mm[offsets[name] : offsets[name] + host.nbytes] = host.view(
                np.uint8
            ).reshape(-1)

        _put("total", accumulators["total"], np.float64)
        _put("count", accumulators["count"], np.float32)
        if combine in ("sigma", "hybrid"):
            _put("sq", accumulators["sq"], np.float64)
            _put("clip_total", accumulators["clip_total"], np.float64)
            _put("clip_count", accumulators["clip_count"], np.float32)
        rows = np.asarray(affine_rows, dtype=np.float32).reshape(-1)
        mm[offsets["affine"] : offsets["affine"] + rows.nbytes] = rows.view(
            np.uint8
        ).reshape(-1)
        meta = np.array(
            [
                _FUSED_CHECKPOINT_VERSION,
                {"stats": 0, "clip": 1, "winsor": 2}[stage],
                completed,
                n_used,
                rejected_samples,
                len(affine_rows),
                int.from_bytes(bytes.fromhex(config_hash)[:8], "little")
                & 0x7FFFFFFFFFFFFFFF,
                0,
            ],
            dtype=np.int64,
        )
        mm[offsets["meta"] : offsets["meta"] + meta.nbytes] = meta.view(
            np.uint8
        ).reshape(-1)
        mm.flush()
        del mm
        fd = os.open(work_path, os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        raise StackError(
            f"Could not persist fused checkpoint {work_path}: {exc}"
        ) from exc


def _load_fused_checkpoint(
    work_path: Path,
    *,
    work_size: int,
    offsets: dict[str, int],
    height: int,
    width: int,
    combine: str,
    n_frames: int,
    config_hash: str,
    total_batches: int,
) -> dict:
    if not work_path.is_file():
        raise StackError(
            "No resumable fused checkpoint was found. Start a new run without "
            "--resume."
        )
    try:
        actual = work_path.stat().st_size
        mm = np.memmap(work_path, dtype=np.uint8, mode="r", shape=(work_size,))
    except OSError as exc:
        raise StackError(
            f"Could not read fused checkpoint {work_path}: {exc}"
        ) from exc
    if actual != work_size:
        raise StackError(
            f"Fused checkpoint work file has {actual} bytes; expected "
            f"{work_size}. Use --overwrite to start a fresh stack."
        )
    meta = (
        mm[offsets["meta"] : offsets["meta"] + _FUSED_META_FIELDS * 8]
        .view(np.int64)
        .copy()
    )
    version, stage_id, completed, n_used, rejected, affine_count, hash_lo, _ = (
        (int(v) for v in meta)
    )
    if version != _FUSED_CHECKPOINT_VERSION:
        raise StackError(
            f"Unsupported fused checkpoint version {version} in {work_path}; "
            "use --overwrite to start a fresh stack."
        )
    if hash_lo != (
            int.from_bytes(bytes.fromhex(config_hash)[:8], "little")
            & 0x7FFFFFFFFFFFFFFF
        ):
        raise StackError(
            "Fused checkpoint inputs or processing settings differ from this "
            "run; use --overwrite to start a fresh stack."
        )
    stage = {0: "stats", 1: "clip", 2: "winsor"}[stage_id]
    if stage in ("clip", "winsor") and combine not in ("sigma", "hybrid"):
        raise StackError(
            f"Fused checkpoint stage {stage!r} is invalid for "
            f"combine={combine!r}; use --overwrite to start a fresh stack."
        )
    if stage == "winsor" and combine != "hybrid":
        raise StackError(
            f"Fused checkpoint stage 'winsor' requires combine='hybrid'; "
            f"got {combine!r}; use --overwrite to start a fresh stack."
        )
    if not 0 <= completed <= total_batches or completed == total_batches:
        raise StackError(
            f"Fused checkpoint progress {completed}/{total_batches} batches "
            f"is not resumable in {work_path}; use --overwrite."
        )

    def _get(name: str, dtype, shape) -> np.ndarray:
        raw = mm[offsets[name] : offsets[name] + int(np.prod(shape)) * np.dtype(dtype).itemsize]
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()

    px = (height, width, 3)
    state = {
        "stage": stage,
        "completed": completed,
        "n_used": n_used,
        "rejected": rejected,
        "affine_count": affine_count,
        "total": _get("total", np.float64, px),
        "count": _get("count", np.float32, px),
    }
    if combine in ("sigma", "hybrid"):
        state["sq"] = _get("sq", np.float64, px)
        state["clip_total"] = _get("clip_total", np.float64, px)
        state["clip_count"] = _get("clip_count", np.float32, px)
    rows = _get("affine", np.float32, (affine_count, 8))
    span = max(1, (n_frames + total_batches - 1) // total_batches)
    state["affine_batches"] = [
        rows[i : i + span] for i in range(0, affine_count, span)
    ]
    return state


def _dither(index: int) -> tuple[float, float]:
    """Same deterministic FPN-mixing offset as fits_stack._virtual_dither_offset."""
    return (0.75 * ((index % 4) - 1.5), 0.75 * (((index // 4) % 4) - 1.5))


def _read(path: Path) -> np.ndarray:
    """Raw frame as stored (uint16 for this camera); cast on the device.

    Casting to float32 on the host cost 0.42 s per 50 frames and doubled
    the ``np.stack`` traffic.  ``cp.asarray(..., float32)`` is exact for
    integer inputs, so the conversion belongs on the GPU.
    """
    return np.asarray(fits.getdata(path, memmap=False))


def _read_batch(paths) -> list[np.ndarray]:
    """Read one batch of raw CFA frames (worker-thread side of P5)."""
    return [_read(p) for p in paths]


def _prefetched_batches(paths, span: int, start: int = 0):
    """Yield ``(start, chunk_paths, raw)`` with the next batch read ahead.

    P5 stream overlap: one reader thread stays exactly one batch ahead, so
    the FITS read of batch ``k+1`` runs while the caller preps, registers
    and warps batch ``k`` on the GPU.  Bound is one outstanding batch
    (~133 MB at 4 x 4K float32), so RAM does not grow with frame count.
    ``start`` resumes the stream at an absolute frame index (checkpoint)."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="as-read")
    pending = pool.submit(_read_batch, paths[start : start + span])
    try:
        for first in range(start, len(paths), span):
            raw = pending.result()
            nxt = first + span
            if nxt < len(paths):
                pending = pool.submit(_read_batch, paths[nxt : nxt + span])
            yield first, paths[first : first + span], raw
    finally:
        pool.shutdown(wait=False)


def _load_master(path) -> np.ndarray | None:
    """Master frame as float32 host memory (bias/dark/flat are single images)."""
    if path is None:
        return None
    data = np.asarray(fits.getdata(path, memmap=False), dtype=np.float32)
    if data.ndim != 2:
        raise StackError(f"master {path} must be 2-D, got {data.shape}")
    return data


def _master_flat_mean(backend, flat: np.ndarray | None, bias: np.ndarray | None):
    """Mean of the bias-corrected positive flat pixels (fits_stack contract)."""
    if flat is None:
        return None
    total, count = backend.flat_statistics(flat, bias)
    if count == 0 or not np.isfinite(total) or total <= 0:
        raise StackError(
            "Flat master has no finite positive pixels after bias correction."
        )
    return total / count


def _affine_rows(shifts, first_index: int, virtual_dither: bool) -> np.ndarray:
    """``(N, 8)`` backward affine rows for one batch, plus the dither rule.

    Same rule as ``_is_identity_map(source_map, 0.25)``: only near-identity
    frames get the FPN-mixing virtual dither; a measured shift already
    resamples neighbours.
    """
    coeffs = np.zeros((len(shifts), 8), dtype=np.float32)
    for i, (dx, dy) in enumerate(shifts):
        coeffs[i, :6] = (1.0, 0.0, 2.0 * dx, 0.0, 1.0, 2.0 * dy)
        if virtual_dither and max(abs(dx), abs(dy)) < 0.125:
            fdx, fdy = _dither(first_index + i)
            coeffs[i, 6] = np.float32(fdx)
            coeffs[i, 7] = np.float32(fdy)
    return coeffs


def _source_map_is_identity(source_map, tol: float = 0.25) -> bool:
    """Same near-identity rule as ``fits_stack._is_identity_map``."""
    m = np.asarray(source_map, dtype=np.float64)
    return bool(
        abs(m[0, 0] - 1.0) < 1e-9
        and abs(m[0, 1]) < 1e-9
        and abs(m[1, 0]) < 1e-9
        and abs(m[1, 1] - 1.0) < 1e-9
        and max(abs(m[0, 2]), abs(m[1, 2])) < tol
    )


def _affine_rows_from_maps(
    maps, first_index: int, virtual_dither: bool
) -> np.ndarray:
    """``(N, 8)`` rows from full-resolution output->source similarity maps.

    ``source_map`` is exactly the backward affine the fused warp kernel
    consumes (``acoeffs = [a0..a5, fdx, fdy]`` maps output -> source), so
    the 2x3 matrix is copied verbatim; no inversion and no superpixel
    scaling (these maps are full-resolution sensor coordinates).
    """
    coeffs = np.zeros((len(maps), 8), dtype=np.float32)
    for i, source_map in enumerate(maps):
        m = np.asarray(source_map, dtype=np.float64)
        if m.shape != (2, 3):
            raise StackError(
                f"fused affine map {i} must be 2x3, got {m.shape}"
            )
        coeffs[i, :6] = np.asarray(m, dtype=np.float32).reshape(6)
        if virtual_dither and _source_map_is_identity(m):
            fdx, fdy = _dither(first_index + i)
            coeffs[i, 6] = np.float32(fdx)
            coeffs[i, 7] = np.float32(fdy)
    return coeffs


def _affine_digest(maps) -> str | None:
    if maps is None:
        return None
    stacked = np.stack(
        [np.asarray(m, dtype=np.float64).reshape(6) for m in maps]
    )
    return hashlib.sha256(stacked.tobytes()).hexdigest()


def load_affine_cache(path: Path, n_frames: int) -> list[np.ndarray]:
    """Load ``source_map`` rows from a tiled registration-cache JSON.

    The cache is the ``.astrostack-<token>.registration.json`` sidecar
    written by the tiled similarity pre-pass; this reader deliberately
    ignores its config hash because the fused caller points at it
    explicitly, but it does enforce the frame count and 2x3 shape.
    """
    try:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise StackError(
            f"Could not read fused affine cache {path}: {exc}"
        ) from exc
    estimates = state.get("estimates") if isinstance(state, dict) else None
    if not isinstance(estimates, list) or len(estimates) != n_frames:
        raise StackError(
            f"Fused affine cache {path} must hold {n_frames} estimates; "
            f"found {0 if not isinstance(estimates, list) else len(estimates)}."
        )
    maps: list[np.ndarray] = []
    for index, item in enumerate(estimates):
        try:
            source_map = np.asarray(item["source_map"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise StackError(
                f"Fused affine cache {path} entry {index} has no valid "
                "source_map."
            ) from exc
        if source_map.shape != (2, 3):
            raise StackError(
                f"Fused affine cache {path} entry {index} source_map must "
                f"be 2x3, got {source_map.shape}."
            )
        maps.append(source_map)
    return maps


def fused_gate_notice(registration_model: str, *, replayed: bool) -> str:
    """Announce how the fused route arbitrates; return its effective mode.

    Card 49 replaced the old "gate not applied" notice with a two-stage gate.
    Every ``translation`` frame pays one device-side block-mean probe of the
    green-superpixel plane (measured 2.1 MB and ~15 ms on a healthy field);
    only frames the probe cannot pass pay the native arbitration -- the same
    :func:`astrostack.registration.support.gate_translation_estimate` call the
    tiled route makes, which is what keeps the two engines in agreement.

    A replayed run (``--fused-affine-cache``) inherits shifts a gated tiled
    pre-pass already arbitrated, so it is exempt.  A non-``translation`` model is
    out of the gate's scope (card 48b covers translation only).
    """
    from astrostack.registration.support import MODE_ENV, gate_mode

    if registration_model != "translation":
        return "skipped"
    if replayed:
        return "replayed"
    mode = gate_mode()
    if mode == "off":
        print(
            f"astrostack: notice: fused route with {MODE_ENV}=off: the device "
            "phase answer is stacked UNARBITRATED - card 48 measured this "
            "erasing every star on fixed-pattern fields.",
            file=sys.stderr, flush=True,
        )
    elif mode == "warn":
        print(
            "astrostack: notice: fused registration gate in warn mode (card 49): "
            "probe verdicts are counted, nothing is replaced or culled.",
            file=sys.stderr, flush=True,
        )
    return mode


def fused_gate_stamp(mode: str, *, replayed: bool, tally: dict) -> str:
    """``REGGATE`` value: what the fused header can honestly claim about card 49.

    ``PROBE``     every frame cleared stage 1 (no full plane was ever downloaded)
    ``PROBE+SUPPORT``  at least one frame escalated to native arbitration
    ``REPLAYED``  shifts came from a gated tiled cache
    ``OFF``       :data:`astrostack.registration.support.MODE_ENV` disabled it
    ``NOT_APPLIED``  out of scope (model != translation, or nothing scored)
    """
    if replayed:
        return "REPLAYED"
    if mode == "skipped":
        return "NOT_APPLIED"
    if mode == "off":
        return "OFF"
    if not tally.get("scored"):
        return "NOT_APPLIED"
    return "PROBE+SUPPORT" if tally.get("escalated") else "PROBE"


def summarize_fused_gate(tally: dict, *, mode: str) -> None:
    """One loud line per run: what the probe saw and what it cost."""
    if mode not in ("enforce", "warn") or not tally.get("scored"):
        return
    print(
        "astrostack: fused registration gate (card 49): "
        f"scored={tally['scored']} probe_ok={tally.get('probe_ok', 0)} "
        f"escalated={tally.get('escalated', 0)} "
        f"override={tally.get('override', 0)} "
        f"unreliable={tally.get('unreliable', 0)} "
        f"unmeasured={tally.get('unmeasured', 0)} "
        f"downloaded={tally.get('bytes', 0) / 1e6:.1f} MB "
        f"gate={tally.get('ms', 0) / 1000.0:.2f} s",
        file=sys.stderr, flush=True,
    )


def _as_host(cp, array) -> np.ndarray:
    """Download a device plane; a no-op when the caller is already on the host.

    ``cp.asnumpy`` is the only correct conversion for a CuPy array -- ``np.asarray``
    raises ``TypeError: Implicit conversion to a NumPy array is not allowed`` on
    it, the very bug S23 pinned for :func:`astrostack.gpu.staging.staged_upload`.
    Tests drive the same code with plain NumPy, where the module has no
    ``asnumpy`` and the array is already host memory.

    The fallback is deliberately narrow: without ``asnumpy`` we accept only
    memory that is genuinely host-resident.  Letting NumPy try on anything else
    would either raise the S23 TypeError from a random depth or -- worse, on some
    backends -- succeed through an implicit ``__cuda_array_interface__`` copy with
    no provenance, so the refusal is stated instead.
    """
    asnumpy = getattr(cp, "asnumpy", None)
    if asnumpy is not None:
        return asnumpy(array)
    if isinstance(array, np.ndarray):
        return array
    raise TypeError(
        f"fused registration gate: {type(array).__name__} is not host memory and "
        f"the backend module {getattr(cp, '__name__', cp)!r} exposes no asnumpy(); "
        "refusing to hand a device array to NumPy (S23)."
    )


def prime_fused_gate(gate: dict, reference_plane, cp) -> None:
    """Stage-1 reference: download only the *probe* of frame 0 (card 49 §5).

    The full reference plane is fetched lazily by ``gate["prime_full"]`` on the
    first escalation, so a healthy session never pays the 8.3 MB download the
    native gate needs.  ``reference_plane`` is the device plane of the frame the
    phase reference was built from, which is what the shifts are relative to.
    """
    from astrostack.registration.support import PROBE_SCALE, blockmean_probe

    gate["scale"] = int(PROBE_SCALE)
    gate["ref_probe"] = _as_host(cp, blockmean_probe(reference_plane, PROBE_SCALE))
    gate["ready"] = True


def _gate_fused_shifts(cp, lum, shifts, *, gate: dict, tally: dict, start: int,
                       names: list[str]) -> list[tuple[float, float]]:
    """Two-stage card-49 arbitration of device-computed translation shifts.

    ``lum`` is the device green-superpixel batch, ``shifts[i]`` its phase answer
    in superpixel units.  Stage 1 (:func:`probe_gate`) decides; a non-``ok``
    verdict triggers stage 2, which runs the native arbiter and therefore can
    replace the shift (``override``) or stop the run (``unreliable`` -- fused
    cannot drop a frame without desynchronising its own path list, the same
    reason drizzle v2 raises).  The probe never supplies a shift: card 49 §4 Q2
    measured its winner to differ from the native winner by up to 2.8 px.
    """
    import time

    from astrostack.cfa import RegistrationEstimate
    from astrostack.registration.support import (
        FULL_RES_PER_SUPERPIXEL,
        blockmean_probe,
        gate_translation_estimate,
        probe_gate,
    )

    scale = int(gate["scale"])
    out = list(shifts)
    for i, (dx, dy) in enumerate(shifts):
        if start + i == 0:
            continue  # the reference frame: identity by construction, nothing to check
        began = time.perf_counter()
        probe = _as_host(cp, blockmean_probe(lum[i], scale))
        tally["bytes"] = tally.get("bytes", 0) + probe.size * probe.itemsize
        verdict = probe_gate(gate["ref_probe"], probe, dx, dy, probe_scale=scale,
                             mode=gate["mode"])
        tally["scored"] = tally.get("scored", 0) + 1
        key = "probe_" + verdict.state
        tally[key] = tally.get(key, 0) + 1
        if verdict.state == "ok":
            tally["ms"] = tally.get("ms", 0) + int((time.perf_counter() - began) * 1e3)
            continue
        # Stage 2 -- the identical call the tiled route makes, on native planes.
        if gate["ref_plane"] is None:
            gate["ref_plane"] = gate["prime_full"]()
        moving = _as_host(cp, lum[i])
        tally["bytes"] += moving.size * moving.itemsize
        tally["escalated"] = tally.get("escalated", 0) + 1
        estimate = RegistrationEstimate(
            ((1.0, 0.0, dx * FULL_RES_PER_SUPERPIXEL),
             (0.0, 1.0, dy * FULL_RES_PER_SUPERPIXEL)),
            float("nan"), "PHASE", float(dx), float(dy))
        gated, _native = gate_translation_estimate(
            gate["ref_plane"], moving, estimate,
            scale=FULL_RES_PER_SUPERPIXEL, name=names[i], tally=tally,
            on_unreliable="raise", mode=gate["mode"])
        out[i] = (float(gated.dx), float(gated.dy))
        if gated.reg_state != "ok":
            tally.setdefault("frames", []).append(
                (start + i, float(gated.support), str(gated.reg_state)))
        tally["ms"] = tally.get("ms", 0) + int((time.perf_counter() - began) * 1e3)
    return out


def _registration_shifts(cp, lum, prepared_reference, batch_size: int):
    """Shifts for one prepared batch against the fixed frame-0 reference."""
    from astrostack.gpu.registration_gpu import phase_translation_batch_device

    if lum.shape[0] != batch_size:
        raise StackError("fused registration returned a wrong batch size")
    return [
        (float(dx), float(dy))
        for dx, dy, _resp in phase_translation_batch_device(
            lum, prepared_reference=prepared_reference
        )
    ]


def accept_mask(frame, mean, spread, usable, sigma_low: float, sigma_high: float):
    """Kappa-sigma acceptance mask (xp-agnostic, pure).

    ``|x - mean| <= sigma_low * spread`` below and ``<= sigma_high * spread``
    above, with non-finite samples always rejected and pixels holding fewer
    than ``_MIN_REJECT_SAMPLES`` usable samples left untouched (there is no
    spread estimate worth trusting there).

    Formula: per-pixel mean and standard deviation from the streaming first
    pass (sum, sum of squares, count), then a symmetric-in-form but
    separately-tunable kappa gate, the same shape as the tile combiner's
    ``weighted_sigma_clip`` thresholds.  Note the known breakdown property:
    with few samples one extreme value inflates the spread enough to survive
    its own threshold, which is why the fused path needs >= 3 samples and why
    the tiled path uses a winsorized estimator instead.
    """
    finite = frame == frame  # cheap isfinite that also works on numpy
    return (
        finite
        & (
            ~usable
            | (
                (frame - mean >= -sigma_low * spread)
                & (frame - mean <= sigma_high * spread)
            )
        )
    )


def frame_norm_scale_offset(
    mode: str, loc_i: float, scl_i: float, loc0: float, scl0: float
) -> tuple[float, float]:
    """Per-frame ``(k, b)`` for one normalization mode (pure, xp-agnostic).

    Same contract as ``fits_stack._apply_frame_normalization``: the
    coefficients are IKSS statistics measured on the raw frames with the
    reference at index 0 — ``add`` → ``x + (loc0 - loc_i)``;
    ``mul``/``mulscale`` → ``x * (scl0 / scl_i)``; ``addscale`` →
    ``(x - loc_i) * (scl0 / scl_i) + loc0``, folded into a single
    multiply-add ``x * k + b`` for the device accumulate loop.
    Non-finite coefficients are left to propagate exactly like the tiled
    path (the estimate step is what refuses a degenerate reference).
    """
    if mode == "add":
        return 1.0, loc0 - loc_i
    if mode in ("mul", "mulscale"):
        return scl0 / scl_i, 0.0
    if mode == "addscale":
        k = scl0 / scl_i
        return k, loc0 - loc_i * k
    raise StackError(
        "normalize must be one of: none, add, mul, addscale, mulscale."
    )


def _norm_coefficients(paths, shape, mode: str):
    """IKSS per-frame ``(k, b)`` pairs, identical to the tiled pre-pass.

    Reads the same 1/4-downsampled raw statistics as
    ``fits_stack._estimate_frame_normalization`` so both engines consume
    byte-identical coefficients.  A missing estimate is a loud error, not
    a silent unnormalized stack (doctrine 26 rule 5).

    ``-rgb`` modes (R5 fix) use the Bayer-site per-channel estimator
    (``_estimate_frame_normalization_cfa``) and return per-frame
    ``(k, b)`` float32 arrays of shape ``(3,)`` in R, G, B order —
    applied channel-wise post-warp, where the frames are channels-last.
    Scalar modes return per-frame scalar pairs as before.
    """
    from astrostack.fits_stack import (
        _estimate_frame_normalization,
        _estimate_frame_normalization_cfa,
    )

    if mode.endswith("-rgb"):
        stats = _estimate_frame_normalization_cfa(paths, shape)
        if stats is None:
            raise StackError(
                "fused: per-channel normalization statistics are not "
                "computable (reference frame degenerate); refusing to "
                "stack unnormalized"
            )
        locations, scales = stats
        # Population-median anchor per channel (see
        # fits_stack._apply_frame_normalization): frame 0's color can be
        # an AWB-drift outlier — the consensus color is the median.
        loc0 = np.median(locations, axis=0)
        scl0 = np.median(scales, axis=0)
        coeffs = []
        for loc_i, scl_i in zip(locations, scales):
            k = np.empty(3, dtype=np.float32)
            b = np.empty(3, dtype=np.float32)
            for c in range(3):
                kc, bc = frame_norm_scale_offset(
                    mode[: -len("-rgb")], float(loc_i[c]), float(scl_i[c]),
                    float(loc0[c]), float(scl0[c]),
                )
                k[c], b[c] = np.float32(kc), np.float32(bc)
            coeffs.append((k, b))
        return coeffs
    stats = _estimate_frame_normalization(paths, shape)
    if stats is None:
        raise StackError(
            "fused: normalization statistics are not computable (reference "
            "frame degenerate); refusing to stack unnormalized"
        )
    locations, scales = stats
    if locations.ndim == 2:
        raise StackError(
            "fused: per-channel normalization coefficients are not "
            "supported for raw CFA frames"
        )
    loc0, scl0 = float(locations[0]), float(scales[0])
    return [
        frame_norm_scale_offset(mode, float(l), float(s), loc0, scl0)
        for l, s in zip(locations, scales)
    ]


def _finalize_mean(cp, total, count):
    """Per-pixel ``sum / count`` with uncovered pixels -> NaN."""
    covered = count > 0
    return cp.where(
        covered, total / cp.maximum(count, 1.0), cp.nan
    ).astype(cp.float32)

@dataclass(frozen=True)
class QualityFilters:
    """Siril ``-filter-*`` frame-culling thresholds (N7).

    A frame is kept only when every set threshold passes; unset thresholds
    (``None``) are ignored.  Measured per frame by
    ``quality.analyzer.analyze_fits_quality`` — the same core the tiled
    path consumes (one-algorithm-one-implementation; the comparison logic
    here mirrors ``fits_stack``'s filter block).
    """

    fwhm_min: float | None = None
    fwhm_max: float | None = None
    round_min: float | None = None
    round_max: float | None = None
    bkg_min: float | None = None
    bkg_max: float | None = None

    def any_set(self) -> bool:
        return any(
            value is not None
            for value in (
                self.fwhm_min, self.fwhm_max, self.round_min,
                self.round_max, self.bkg_min, self.bkg_max,
            )
        )


def _apply_quality_filters(
    paths,
    frame_weights: np.ndarray | None,
    filters: QualityFilters,
):
    """Drop frames outside the ``-filter-*`` ranges (tiled-parity culling).

    A frame whose quality read fails is KEPT (same lenient contract as the
    tiled filter block — a measurement failure must never silently drop a
    good frame).  Returns ``(kept_paths, kept_weights)``.
    """
    from astrostack.quality.analyzer import analyze_fits_quality

    kept_indices: list[int] = []
    for index, path in enumerate(paths):
        try:
            report = analyze_fits_quality(path)
        except Exception:
            kept_indices.append(index)
            continue
        fwhm = report.median_fwhm_px
        rnd = report.median_ellipticity
        bkg = report.background_median
        ok = True
        if filters.fwhm_min is not None and (fwhm is None or fwhm < filters.fwhm_min):
            ok = False
        if filters.fwhm_max is not None and (fwhm is None or fwhm > filters.fwhm_max):
            ok = False
        if filters.round_min is not None and (rnd is None or rnd < filters.round_min):
            ok = False
        if filters.round_max is not None and (rnd is None or rnd > filters.round_max):
            ok = False
        if filters.bkg_min is not None and (bkg is None or bkg < filters.bkg_min):
            ok = False
        if filters.bkg_max is not None and (bkg is None or bkg > filters.bkg_max):
            ok = False
        if ok:
            kept_indices.append(index)
    if not kept_indices:
        raise StackError("All frames were removed by --filter-* thresholds.")
    if len(kept_indices) == len(paths):
        return paths, frame_weights
    kept_paths = [paths[i] for i in kept_indices]
    kept_weights = (
        frame_weights[kept_indices] if frame_weights is not None else None
    )
    print(
        f"astrostack: frame filters kept {len(kept_paths)} of "
        f"{len(paths)} frames.",
        file=sys.stderr,
        flush=True,
    )
    return kept_paths, kept_weights


def _resolve_frame_weights(
    weight_source: str,
    paths,
    shape,
    *,
    quality_scores_path: Path | None,
    weight_auto_clip: float,
    output_path: Path,
) -> np.ndarray | None:
    """Per-frame weights aligned to the PRE-gate discovery-order list.

    ``auto`` reuses the tiled auto-weight pre-pass (``_compute_auto_weights``
    — star count x FWHM x SNR over a center crop, median-normalized + MAD
    clamp + percentile clip); ``file`` loads a JSON score list
    (``_load_quality_scores``, one score per frame in discovery order)
    sanitized through ``guards.outlier_safe_weights``.  The caller splices
    the weights through the ramp-gate and filter kept-index lists so they
    always align with the stacked frame list.
    """
    from astrostack.fits_stack import (
        _compute_auto_weights,
        _load_quality_scores,
    )
    from astrostack.guards import outlier_safe_weights

    if weight_source == "auto":
        weights, _scores = _compute_auto_weights(
            paths, shape, clip_percentile=weight_auto_clip,
            telemetry_path=output_path,
        )
        if not (weights > 0).any():
            # Every frame failed scoring: uniform weights + loud notice —
            # a weighted stack must never silently degrade to garbage
            # weights (guards contract).
            print(
                "astrostack: notice: auto-weight scoring failed for every "
                "frame; falling back to uniform weights.",
                file=sys.stderr,
                flush=True,
            )
            return np.ones(len(paths), dtype=np.float64)
        return weights
    if weight_source == "file":
        if quality_scores_path is None:
            raise StackError(
                "weight_source 'file' requires quality_scores_path."
            )
        scores = _load_quality_scores(quality_scores_path, len(paths))
        return outlier_safe_weights(scores)
    return None


def _run_ramp_gate(
paths, shape, *, keep_ramp_frames: bool, output_path: Path):
    """E25 dawn-ramp gate (card 41 §B), the SAME core the tiled path runs.

    One bounded 1/4-downsample read per frame, frozen rule v1, decide +
    splice BEFORE the checkpoint hash and the normalize pre-pass consume
    the frame list (so the IKSS reference is the first KEPT frame, matching
    the tiled contract).  The splice is deterministic, so a resumed run
    re-derives the same kept list and the checkpoint hash stays valid.

    Returns ``(kept_paths, excluded, policy_id)`` where ``excluded`` holds
    ``(name, rule, median, ratio_vs_ref)`` for every flagged frame.
    """
    from astrostack.fits_stack import (
        _FRAME_REJECTION_MIN_PIXELS,
        _telemetry,
    )

    policy_id = "ramp-v1"
    if shape[0] * shape[1] < _FRAME_REJECTION_MIN_PIXELS:
        return paths, list(range(len(paths))), [], policy_id
    from astrostack.quality.auto_exclusion import (
        ExclusionPolicy,
        collect_ramp_stats,
        decide_exclusions,
    )

    policy = ExclusionPolicy()
    gate_kept_indices = list(range(len(paths)))
    policy_id = policy.policy_id
    gate_stats = collect_ramp_stats(paths, shape, policy=policy)
    decision = decide_exclusions(
        stats=gate_stats, policy=policy, apply=not keep_ramp_frames
    )
    gated = [v for v in decision.verdicts if v.verdict != "KEEP"]
    for v in gated:
        print(
            f"astrostack: auto-exclude [{v.rule}] {v.name}: "
            f"median {v.median:.6g} = {v.ratio_vs_ref:.2f}x series "
            f"median M*={decision.m_star:.6g}",
            file=sys.stderr,
            flush=True,
        )
    if not gated:
        return paths, list(range(len(paths))), [], policy_id
    applied = "kept (override)" if keep_ramp_frames else "excluded"
    print(
        f"astrostack: auto-exclusion [{decision.policy_id}] "
        f"{applied} {len(gated)} of {len(paths)} frame(s) "
        f"(M*={decision.m_star:.6g}, "
        f"r2={'fired' if decision.r2_fired else 'silent'}).",
        file=sys.stderr,
        flush=True,
    )
    excluded = [
        (v.name, v.rule, float(v.median), float(v.ratio_vs_ref)) for v in gated
    ]
    try:
        _telemetry(
            {
                "event": "frames_auto_excluded",
                "count": len(gated),
                "policy": decision.policy_id,
                "m_star": round(float(decision.m_star), 6),
                "keep_ramp_frames": bool(keep_ramp_frames),
                "r2_fired": decision.r2_fired,
                "r2_onset": decision.r2_onset,
                "window_rho": (
                    None
                    if decision.window_rho is None
                    else round(float(decision.window_rho), 6)
                ),
                "reasons": [
                    {
                        "name": v.name,
                        "median": round(float(v.median), 6),
                        "ratio_vs_ref": (
                            round(float(v.ratio_vs_ref), 6)
                            if math.isfinite(v.ratio_vs_ref)
                            else None
                        ),
                        "rule": v.rule,
                    }
                    for v in gated
                ],
            },
            output_path,
        )
    except Exception as exc:  # pragma: no cover - telemetry must never fail a stack
        print(
            f"astrostack: notice: exclusion telemetry failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
    if keep_ramp_frames:
        return paths, gate_kept_indices, excluded, policy_id
    keep = [v.verdict == "KEEP" for v in decision.verdicts]
    kept_indices = [i for i, k in enumerate(keep) if k]
    kept_paths = [paths[i] for i in kept_indices]
    return kept_paths, kept_indices, excluded, policy_id


def prep_frames_with_gains(
    raw_frames: list[np.ndarray],
    chunk_paths: list | None,
    *,
    backend,
    bias,
    dark,
    dark_bias_subtracted,
    flat,
    flat_mean,
    cfa: str | None,
    warm_fraction: float,
    gains_for=None,
):
    """calibrate → CFA gains → device prep — the tiled path's order (card 62).

    With ``gains_for`` the host calibrates each raw frame (one algorithm:
    ``backend.calibrate_frame``), applies that frame's site-class gains, and
    hands the ALREADY-CALIBRATED frames to ``backend.prep_rgb_lum`` with the
    calibration arguments neutralised — so the device pass still owns
    cosmetic + CFA convert and the stage order is unchanged.  With
    ``gains_for=None`` this is exactly the historical call (byte-untouched
    route).  Module-level so the composition is unit-testable without a GPU.
    """
    if gains_for is not None and cfa is not None:
        from astrostack.fits_stack import _apply_cfa_gains_inplace

        calibrated = []
        for i, raw in enumerate(raw_frames):
            frame = backend.calibrate_frame(
                np.asarray(raw, dtype=np.float32),
                bias=bias,
                dark=dark,
                dark_bias_subtracted=dark_bias_subtracted,
                flat=flat,
                flat_mean=flat_mean,
            )
            gains = gains_for(chunk_paths[i]) if chunk_paths else None
            if gains:
                _apply_cfa_gains_inplace(frame, cfa, gains)
            calibrated.append(frame)
        return backend.prep_rgb_lum(
            np.stack(calibrated, axis=0),
            bias=None,
            dark=None,
            dark_bias_subtracted=False,
            flat=None,
            flat_mean=None,
            pattern=cfa,
            warm_fraction=warm_fraction,
            saturation_limit=None,
        )
    return backend.prep_rgb_lum(
        np.stack(raw_frames, axis=0),
        bias=bias,
        dark=dark,
        dark_bias_subtracted=dark_bias_subtracted,
        flat=flat,
        flat_mean=flat_mean,
        pattern=cfa,
        warm_fraction=warm_fraction,
        saturation_limit=None,
    )


def stack_fused_gpu(
    input_paths,
    output_path: Path,
    *,
    pattern: str | None = None,
    warm_fraction: float = 0.0,
    virtual_dither: bool = True,
    affine_maps=None,
    batch: int = 4,
    overwrite: bool = False,
    resume: bool = False,
    bias_path=None,
    dark_path=None,
    flat_path=None,
    dark_bias_subtracted: bool = False,
    combine: str = "mean",
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    normalize: str = "none",
    auto_exclude: bool = True,
    keep_ramp_frames: bool = False,
    wcs_header: dict | None = None,
    filters: QualityFilters | None = None,
    weight_source: str = "none",
    quality_scores_path: Path | None = None,
    weight_auto_clip: float = 5.0,
    registration_model: str = "translation",
    equalize_cfa: bool = False,
) -> Path:
    """Stack raw CFA frames frame-major and write a channels-first float32 FITS.

    ``combine`` is ``"mean"`` (one pass) or ``"sigma"`` (two passes with
    kappa-sigma rejection, see the module docstring).  ``normalize`` mirrors
    the tiled path's Siril ``-norm`` modes (see the module docstring).

    ``resume=True`` continues an interrupted run from the sidecar checkpoint
    (``.astrostack-<token>.work.dat`` — a single file whose meta footer is
    written last, so a crash either leaves a fully consistent checkpoint or
    one that is refused loudly, never half-trusted).  Accumulators, cached
    affine rows and the batch cursor are restored bit-exactly, so the frame
    accumulation order — and therefore the output — matches an uninterrupted
    run.  Any input/settings mismatch is a loud ``StackError``;
    ``--overwrite`` discards the checkpoint and starts fresh.

    ``wcs_header`` is the caller-solved WCS key block (card 34: the seed is
    bootstrapped from the FIRST frame — the same frame the fused phase
    reference is built from — and solved once before the stack).  Keys land
    verbatim on the stack header; ``None`` means NO WCS keys — a failed
    bootstrap must never emit a stale or partial WCS.

    ``filters`` (Siril ``-filter-*``) culls frames whose measured
    FWHM/roundness/background fall outside the ranges — same core
    (``analyze_fits_quality``) and lenient read-failure contract as the
    tiled filter block; runs after the ramp gate so both splices compose.

    ``weight_source`` activates the weighted accumulators: ``auto``
    (``--weight auto`` — tiled's ``_compute_auto_weights`` pre-pass, run on
    the pre-gate discovery list then spliced through every kept-index list)
    or ``file`` (``--quality-from`` JSON scores through
    ``guards.outlier_safe_weights``).  With weights active, ``mean``
    becomes a per-frame weighted mean and ``sigma`` a weighted
    kappa-sigma: per-pixel ``Σw·x / Σw`` from float64 accumulators, spread
    from ``Σw·x²/Σw − µ²``, acceptance ``|x−µ| ≤ κ·σ`` exactly as the
    unweighted gate.  All-zero weights fall back to uniform with a loud
    notice — a weighted stack must never silently degrade.
    """
    if combine not in {"mean", "sigma", "hybrid"}:
        raise StackError(
            f"combine must be 'mean', 'sigma' or 'hybrid', got {combine!r}"
        )
    if sigma_low <= 0 or sigma_high <= 0:
        raise StackError("sigma_low and sigma_high must be positive")
    if normalize not in {
        "none", "add", "mul", "addscale", "mulscale",
        "addscale-rgb", "mulscale-rgb",
    }:
        raise StackError(
            "normalize must be one of: none, add, mul, addscale, mulscale, "
            "addscale-rgb, mulscale-rgb."
        )
    if weight_source not in {"none", "auto", "file"}:
        raise StackError(
            f"weight_source must be 'none', 'auto' or 'file', got {weight_source!r}"
        )
    if weight_source == "file" and quality_scores_path is None:
        raise StackError(
            "weight_source 'file' requires quality_scores_path."
        )
    if affine_maps is not None:
        # P0.2b: external similarity maps are aligned to the discovery-order
        # list.  Gates that splice frames (ramp/filters/weights) would need
        # their own kept-index splice; refuse loudly until that is wired.
        filters_active = filters is not None and any(
            value is not None
            for value in (
                filters.fwhm_min,
                filters.fwhm_max,
                filters.round_min,
                filters.round_max,
                filters.bkg_min,
                filters.bkg_max,
            )
        )
        if auto_exclude or filters_active or weight_source != "none":
            raise StackError(
                "affine_maps require --no-auto-exclude, no --filter-*, and "
                "no --weight/--quality-from (P0.2b splice contract)."
            )
    paths = (
        [Path(p) for p in input_paths]
        if not isinstance(input_paths, (str, Path))
        else discover_fits_files(Path(input_paths))
    )
    if not paths:
        raise StackError("fused GPU stack needs at least one frame")
    # R4 parity: the tiled path loud-refuses mixed light exposures before
    # any heavy work; the fused engine must refuse the same inputs with
    # the same core (one-algorithm-one-implementation).  Live evidence:
    # the M33 dir mixed 30s (2026-11-08) with 10s (2026-07-25) frames and
    # the fused stack silently accepted all 987.
    from astrostack.fits_stack import _calibration_metadata

    light_exposures = [_calibration_metadata(path)[2] for path in paths]
    known_exposures = [value for value in light_exposures if value is not None]
    if known_exposures and len(known_exposures) != len(paths):
        raise StackError(
            "fused: light-frame exposure metadata is missing from some "
            "inputs; cannot verify matched exposures."
        )
    for path, exposure in zip(paths[1:], light_exposures[1:]):
        if exposure is not None and not math.isclose(
            known_exposures[0], exposure, rel_tol=1e-3, abs_tol=1e-6
        ):
            raise StackError(
                f"fused: light exposure mismatch for {path}: {exposure:g}s "
                f"does not match {known_exposures[0]:g}s. Exposure "
                "normalization is not implemented."
            )
    if affine_maps is not None and len(affine_maps) != len(paths):
        raise StackError(
            f"fused affine maps must cover {len(paths)} frames; "
            f"got {len(affine_maps)}"
        )
    out = Path(output_path)
    if out.exists() and not overwrite and not resume:
        raise StackError(f"output exists: {out}; use --overwrite")
    if resume and out.exists():
        raise StackError(
            f"output exists: {out}; --resume continues an interrupted stack "
            "— use --overwrite to discard its checkpoint and start fresh"
        )
    header = fits.getheader(paths[0])
    shape = _read(paths[0]).shape
    if len(shape) != 2:
        raise StackError("fused GPU stack expects 2-D raw CFA frames")
    cfa = detect_cfa_pattern(header, pattern, shape)
    if cfa is None:
        raise StackError("fused GPU stack requires a Bayer CFA pattern")

    if keep_ramp_frames and not auto_exclude:
        raise StackError(
            "--keep-ramp-frames requires the auto-exclusion gate "
            "(--auto-exclude): there is no gate verdict to keep frames "
            "against when the gate is disabled."
        )

    # E25 dawn-ramp gate (card 41 §B) — see _run_ramp_gate for the shared
    # core and the splice/hash ordering rationale.
    # Weights are computed/loaded on the PRE-gate discovery-order list
    # (tiled contract: --quality-from scores align to discovery order),
    # then spliced through every kept-index list below so they always
    # align with the stacked frames.
    frame_weights = _resolve_frame_weights(
        weight_source,
        paths,
        shape,
        quality_scores_path=quality_scores_path,
        weight_auto_clip=weight_auto_clip,
        output_path=out,
    )

    ramp_policy_id = "ramp-v1"
    ramp_excluded: list[tuple[str, str, float, float]] = []
    if auto_exclude:
        paths, ramp_kept_indices, ramp_excluded, ramp_policy_id = (
            _run_ramp_gate(
                paths, shape, keep_ramp_frames=keep_ramp_frames,
                output_path=out,
            )
        )
        if frame_weights is not None:
            frame_weights = frame_weights[ramp_kept_indices]

    if filters is not None and filters.any_set():
        paths, frame_weights = _apply_quality_filters(
            paths, frame_weights, filters
        )

    bias = _load_master(bias_path)
    dark = _load_master(dark_path)
    flat = _load_master(flat_path)
    for name, master in (("bias", bias), ("dark", dark), ("flat", flat)):
        if master is not None and master.shape != tuple(shape):
            raise StackError(
                f"{name} master is {master.shape}, frames are {tuple(shape)}"
            )

    span = max(1, int(batch))
    total_batches = -(-len(paths) // span)
    height, width = shape
    px = height * width * 3
    work_path = _fused_work_path(out)
    work_size = _fused_work_size(height, width, combine, len(paths))
    offsets = {"total": 0}
    off = _align8(px * 8)
    offsets["count"] = off
    off += _align8(px * 4)
    if combine in ("sigma", "hybrid"):
        offsets["sq"] = off
        off += _align8(px * 8)
        offsets["clip_total"] = off
        off += _align8(px * 8)
        offsets["clip_count"] = off
        off += _align8(px * 4)
    offsets["affine"] = off
    off += _align8(len(paths) * 8 * 4)
    offsets["meta"] = off
    config_hash = _fused_config_hash(
        paths,
        shape=shape,
        combine=combine,
        sigma_low=sigma_low,
        sigma_high=sigma_high,
        normalize=normalize,
        virtual_dither=virtual_dither,
        cfa=cfa,
        warm_fraction=warm_fraction,
        batch=span,
        dark_bias_subtracted=dark_bias_subtracted,
        bias_path=bias_path,
        dark_path=dark_path,
        flat_path=flat_path,
        weight_source=weight_source,
        weight_auto_clip=weight_auto_clip,
        quality_scores_path=quality_scores_path,
        filters=filters,
        affine_digest=_affine_digest(affine_maps),
    )

    def _discard_checkpoint() -> None:
        try:
            work_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(
                f"astrostack: notice: could not remove stale fused checkpoint "
                f"{work_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    if overwrite or not resume:
        _discard_checkpoint()

    state = None
    if resume:
        state = _load_fused_checkpoint(
            work_path,
            work_size=work_size,
            offsets=offsets,
            height=height,
            width=width,
            combine=combine,
            n_frames=len(paths),
            config_hash=config_hash,
            total_batches=total_batches,
        )

    backend = CudaBackend()
    cp = backend._cp
    flat_mean = _master_flat_mean(backend, flat, bias)
    norm_kb = (
        None if normalize == "none" else _norm_coefficients(paths, shape, normalize)
    )

    sigma = combine in ("sigma", "hybrid")
    hybrid = combine == "hybrid"
    if hybrid and frame_weights is not None:
        raise StackError(
            "combine='hybrid' does not support quality weights yet "
            "(the winsorized third pass would need weighted bounds); "
            "use --combine sigma-clip with weights."
        )
    stage = state["stage"] if state else "stats"
    completed_batches = state["completed"] if state else 0
    n_used = state["n_used"] if state else 0
    affine_batches: list[np.ndarray] = (
        list(state["affine_batches"]) if state else []
    )

    total = cp.zeros((height, width, 3), dtype=cp.float64)
    count = cp.zeros((height, width, 3), dtype=cp.float32)
    sq_total = (
        cp.zeros((height, width, 3), dtype=cp.float64) if sigma else None
    )
    clipped_total = (
        cp.zeros((height, width, 3), dtype=cp.float64) if sigma else None
    )
    clipped_count = (
        cp.zeros((height, width, 3), dtype=cp.float32) if sigma else None
    )
    rejected_samples = cp.zeros(1, dtype=cp.int64) if sigma else None
    if state:
        total = cp.asarray(state["total"])
        count = cp.asarray(state["count"])
        if sigma:
            sq_total = cp.asarray(state["sq"])
            clipped_total = cp.asarray(state["clip_total"])
            clipped_count = cp.asarray(state["clip_count"])
            rejected_samples = cp.array([state["rejected"]], dtype=cp.int64)
    prepared_reference = None

    _gain_cache: dict = {}

    def _gains_for(path):
        """Per-frame CFA colour-class gains (card 62 / AP-27), cached per
        path — same estimator and formula the tiled path uses."""
        if not equalize_cfa or cfa is None:
            return None
        if path not in _gain_cache:
            from astrostack.fits_stack import _estimate_frame_cfa_gains

            _gain_cache[path] = _estimate_frame_cfa_gains(path, cfa, shape)
        return _gain_cache[path]

    def prep(raw_frames: list[np.ndarray], chunk_paths: list | None = None):
        # Card 62 / AP-27: equalise composes calibrate -> gains -> device
        # prep (see prep_frames_with_gains).  Recorded deviation: the
        # registration luminance is gained here, while the tiled path
        # registers on ungained green — estimates can differ slightly (the
        # fused route has its own acceptance envelope).
        return prep_frames_with_gains(
            raw_frames, chunk_paths,
            backend=backend, bias=bias, dark=dark,
            dark_bias_subtracted=dark_bias_subtracted,
            flat=flat, flat_mean=flat_mean,
            cfa=cfa, warm_fraction=warm_fraction,
            gains_for=(_gains_for if equalize_cfa else None),
        )

    span = max(1, int(batch))
    print(
        f"fused: {len(paths)} frames, shape={shape}, combine={combine}, "
        f"normalize={normalize}"
        + (f", resume stage={stage} batch={completed_batches}" if state else ""),
        file=sys.stderr,
        flush=True,
    )
    # Card 49: two-stage gate on the device route -- probe every frame, escalate
    # only what the probe cannot pass.  ``replayed`` runs inherit gated shifts.
    gate_mode_used = fused_gate_notice(registration_model,
                                       replayed=affine_maps is not None)
    gate: dict = {"ready": False, "scale": 0, "ref_probe": None, "ref_plane": None,
                  "mode": gate_mode_used,
                  # lazily fetched only when some frame escalates (card 49 §5)
                  "prime_full": lambda: _as_host(
                cp, prep([_read(paths[0])], [paths[0]])[1][0])}
    gate_tally: dict = {}

    def _snapshot(stage_name: str, completed: int, *, force: bool, last_save: float) -> float:
        """Persist accumulators (time-throttled; force at stage boundaries)."""
        if not force and (
            time.perf_counter() - last_save < _FUSED_CHECKPOINT_MIN_INTERVAL_S
        ):
            return last_save
        acc = {"total": cp.asnumpy(total), "count": cp.asnumpy(count)}
        if sigma:
            acc["sq"] = cp.asnumpy(sq_total)
            acc["clip_total"] = cp.asnumpy(clipped_total)
            acc["clip_count"] = cp.asnumpy(clipped_count)
        rows = (
            np.concatenate(affine_batches, axis=0)
            if affine_batches
            else np.zeros((0, 8), dtype=np.float32)
        )
        _save_fused_checkpoint(
            work_path,
            work_size=work_size,
            offsets=offsets,
            height=height,
            width=width,
            combine=combine,
            n_frames=len(paths),
            config_hash=config_hash,
            stage=stage_name,
            completed=completed,
            n_used=n_used,
            rejected_samples=(
                int(cp.asnumpy(rejected_samples)[0]) if sigma else 0
            ),
            affine_rows=rows,
            accumulators=acc,
        )
        return time.perf_counter()

    def warp_all(
        *, replay: bool, consume, start_batch: int, stage_name: str, last_save: float
    ) -> float:
        """Stream warped frames; ``consume(index, warped)`` accumulates them.

        ``replay=False`` runs registration and records the affine rows;
        ``replay=True`` reuses them so phase correlation never runs twice.
        ``start_batch`` is the checkpoint cursor: batches before it are
        already folded into the restored accumulators.
        """
        nonlocal prepared_reference, n_used
        from astrostack.gpu.registration_gpu import prepare_phase_reference

        start_index = min(start_batch * span, len(paths))
        if start_index >= len(paths):
            return last_save
        if (
            start_index > 0
            and prepared_reference is None
            and affine_maps is None
        ):
            # Resume: rebuild the phase reference from frame 0 — prep is
            # deterministic, so it matches the original run bit-for-bit.
            rgb0, lum0 = prep([_read(paths[0])], [paths[0]])
            prepared_reference = prepare_phase_reference(cp, lum0[0])
            if gate_mode_used in ("enforce", "warn") and affine_maps is None:
                prime_fused_gate(gate, lum0[0], cp)
            del rgb0, lum0
        seq = start_batch
        for start, chunk_paths, raw in _prefetched_batches(paths, span, start_index):
            rgb, lum = prep(raw, chunk_paths)
            del raw
            if replay:
                coeffs = affine_batches[seq]
            elif affine_maps is not None:
                coeffs = _affine_rows_from_maps(
                    affine_maps[start : start + len(chunk_paths)],
                    start,
                    virtual_dither,
                )
                affine_batches.append(coeffs)
                n_used += len(chunk_paths)
            else:
                if prepared_reference is None:
                    prepared_reference = prepare_phase_reference(cp, lum[0])
                    if gate_mode_used in ("enforce", "warn") and affine_maps is None:
                        prime_fused_gate(gate, lum[0], cp)
                    if len(chunk_paths) > 1:
                        shifts = [(0.0, 0.0)] + _registration_shifts(
                            cp, lum[1:], prepared_reference, len(chunk_paths) - 1
                        )
                    else:
                        shifts = [(0.0, 0.0)]
                else:
                    shifts = _registration_shifts(
                        cp, lum, prepared_reference, len(chunk_paths)
                    )
                if gate["ready"]:
                    shifts = _gate_fused_shifts(
                        cp, lum, shifts, gate=gate, tally=gate_tally, start=start,
                        names=[path.name for path in chunk_paths])
                coeffs = _affine_rows(shifts, start, virtual_dither)
                affine_batches.append(coeffs)
                n_used += len(chunk_paths)
            for i in range(len(chunk_paths)):
                warped = backend.warp_device_batch(
                    rgb[i : i + 1],
                    cp.asarray(coeffs[i : i + 1]),
                    out_shape=(height, width),
                    x_start=0,
                    y_start=0,
                    off_x=0,
                    off_y=0,
                    clamp_bounds=(
                        np.float32(0.0),
                        np.float32(width - 1),
                        np.float32(0.0),
                        np.float32(height - 1),
                    ),
                )
                consume(start + i, warped)
                del warped
            del rgb, lum
            pool = cp.get_default_memory_pool()
            limit = pool.get_limit() or 0
            if limit and pool.free_bytes() > 0.6 * limit:
                pool.free_all_blocks()
            seq += 1
            passed = min(start + len(chunk_paths), len(paths))
            print(f"fused: {stage_name} {passed}/{len(paths)}", file=sys.stderr,
                  flush=True)
            last_save = _snapshot(
                stage_name, seq, force=False, last_save=last_save
            )
        return last_save

    def consume_stats(index, warped):
        frame = warped[0]
        if norm_kb is not None:
            k, b = norm_kb[index]
            if np.ndim(k):
                # Per-channel (R5): (3,) host vectors must cross to the
                # device — CuPy refuses numpy-array operands otherwise.
                frame = frame * cp.asarray(np.asarray(k, np.float32)) + (
                    cp.asarray(np.asarray(b, np.float32))
                )
            else:
                frame = frame * np.float32(k) + np.float32(b)
        finite = cp.isfinite(frame)
        if frame_weights is not None:
            # Weighted accumulation: ``total`` holds per-pixel Σw·x,
            # ``count`` holds per-pixel Σw over finite samples, ``sq``
            # holds Σw·x² — the weighted variance is then
            # Σw·x²/Σw − µ² (one pass, no whole-frame temp; the same
            # single-pass discipline as the unweighted Σx, Σx²).
            w32 = np.float32(frame_weights[index])
            total.__iadd__(
                cp.where(finite, frame * w32, 0.0).astype(cp.float64)
            )
            count.__iadd__(cp.where(finite, w32, 0.0).astype(cp.float32))
            if sq_total is not None:
                sq_total.__iadd__(
                    cp.where(finite, frame * frame * w32, 0.0).astype(cp.float64)
                )
            return
        clean = cp.where(finite, frame, 0.0).astype(cp.float64)
        total.__iadd__(clean)
        if sq_total is not None:
            sq_total.__iadd__(clean * clean)
        count.__iadd__(finite.astype(cp.float32))

    last_save = time.perf_counter()
    if stage == "stats":
        last_save = warp_all(
            replay=False,
            consume=consume_stats,
            start_batch=completed_batches,
            stage_name="stats",
            last_save=last_save,
        )

    used_sum, used_count = total, count
    if sigma and stage != "winsor":
        safe_count = cp.maximum(count, 1.0)
        mean = total / safe_count
        variance = sq_total / safe_count - mean * mean
        spread = cp.sqrt(cp.maximum(variance, 0.0))
        mean32 = mean.astype(cp.float32)
        spread32 = spread.astype(cp.float32)
        del mean, spread, variance, safe_count
        usable = count >= _MIN_REJECT_SAMPLES
        if stage == "stats":
            # Fresh entry into the clip stage: publish the stage boundary so
            # a crash during pass 2 resumes here instead of re-running pass 1.
            # (Only from the stats stage — a 'winsor' resume restores real
            # accepted moments here and must not zero them.)
            clipped_total.fill(0.0)
            clipped_count.fill(0.0)
            rejected_samples.fill(0)
            if hybrid:
                # sq_total is repurposed during pass 2 as Σx'² over the
                # accepted samples — the pass-1 Σx² is no longer needed
                # once µ₁/σ₁ exist (no extra buffer for hybrid).
                sq_total.fill(0.0)
            last_save = _snapshot("clip", 0, force=True, last_save=last_save)

        def consume_clip(index, warped):
            frame = warped[0]
            if norm_kb is not None:
                k, b = norm_kb[index]
                if np.ndim(k):
                    frame = frame * cp.asarray(
                        np.asarray(k, np.float32)
                    ) + cp.asarray(np.asarray(b, np.float32))
                else:
                    frame = frame * np.float32(k) + np.float32(b)
            accepted = accept_mask(
                frame, mean32, spread32, usable, sigma_low, sigma_high
            )
            finite = cp.isfinite(frame)
            rejected_samples.__iadd__(
                cp.count_nonzero(finite & usable & ~accepted).astype(cp.int64)
            )
            if frame_weights is not None:
                w32 = np.float32(frame_weights[index])
                clipped_total.__iadd__(
                    cp.where(accepted, frame * w32, 0.0).astype(cp.float64)
                )
                clipped_count.__iadd__(
                    cp.where(accepted, w32, 0.0).astype(cp.float32)
                )
            else:
                clipped_total.__iadd__(
                    cp.where(accepted, frame, 0.0).astype(cp.float64)
                )
                clipped_count.__iadd__(accepted.astype(cp.float32))
            if hybrid:
                sq_total.__iadd__(
                    cp.where(accepted, frame * frame, 0.0).astype(cp.float64)
                )
            del finite, accepted

        last_save = warp_all(
            replay=True,
            consume=consume_clip,
            start_batch=completed_batches if stage == "clip" else 0,
            stage_name="clip",
            last_save=last_save,
        )
        if not hybrid:
            used_sum, used_count = clipped_total, clipped_count
            del total, count, mean32, spread32

    if hybrid:
        # Pass 3 (card S4 §2): analytic-bounds winsorization.  The bounds
        # come from the ACCEPTED moments of pass 2 — Σx', Σx'², c' — so
        # σ₁ is outlier-clean, unlike the pass-1 σ₀ the kappa gate used.
        # On a 'winsor' resume these buffers come restored from the
        # checkpoint and the bounds derive identically (bit-exact F34).
        safe_c = cp.maximum(clipped_count, 1.0)
        mu1 = clipped_total / safe_c
        var1 = cp.maximum(sq_total / safe_c - mu1 * mu1, 0.0)
        lo = mu1 - np.float32(sigma_low) * cp.sqrt(var1)
        hi = mu1 + np.float32(sigma_high) * cp.sqrt(var1)
        few = clipped_count < _MIN_REJECT_SAMPLES
        lo = cp.where(few, -1e30, lo)
        hi = cp.where(few, 1e30, hi)
        del mu1, var1, safe_c, few
        if stage != "winsor":
            # Fresh entry: publish the winsor stage boundary BEFORE
            # zeroing total (the snapshot must carry the pass-1 Σx for a
            # crash-free restart), then repurpose total as the Σy
            # accumulator of the clamped samples.
            del mean32, spread32
            last_save = _snapshot("winsor", 0, force=True, last_save=last_save)
            total.fill(0.0)

        def consume_winsor(index, warped):
            frame = warped[0]
            if norm_kb is not None:
                k, b = norm_kb[index]
                if np.ndim(k):
                    frame = frame * cp.asarray(
                        np.asarray(k, np.float32)
                    ) + cp.asarray(np.asarray(b, np.float32))
                else:
                    frame = frame * np.float32(k) + np.float32(b)
            # Winsorize: every finite sample is CLAMPED into the bounds —
            # nothing is discarded, which preserves bright-star flux (the
            # measured kappa-vs-winsorized peak gap, Canon F32/F35).
            y = cp.minimum(cp.maximum(frame, lo), hi)
            finite = cp.isfinite(frame)
            rejected_samples.__iadd__(
                cp.count_nonzero(finite & ((frame < lo) | (frame > hi))).astype(
                    cp.int64
                )
            )
            total.__iadd__(y.astype(cp.float64))
            del finite, y

        last_save = warp_all(
            replay=True,
            consume=consume_winsor,
            start_batch=completed_batches if stage == "winsor" else 0,
            stage_name="winsor",
            last_save=last_save,
        )
        used_sum, used_count = total, count
        del clipped_total, clipped_count, sq_total, lo, hi

    image = _finalize_mean(cp, used_sum, used_count)
    data = cp.asnumpy(image)  # (H, W, 3)
    payload = np.moveaxis(data, -1, 0)  # channels-first for CLI parity

    out_header = fits.Header()
    out_header["BUNIT"] = ("ADU", "stacked per-pixel mean")
    out_header["ENGINE"] = ("FUSED", "frame-major fused GPU engine")
    # S38 / card 83: a device-route wall claim must prove the route engaged,
    # and the proof belongs on the master (the tiled route stamps STACKDEV at
    # fits_stack.py:7295 — without this the fused wall number was unstamped).
    out_header["STACKDEV"] = ("CUDA", "Processing backend (fused = GPU engine)")
    out_header["STACKMTH"] = (
        (
            "WEIGHTED-MEAN" if combine == "mean" else "WEIGHTED-SIGMA"
        )
        if frame_weights is not None
        else (
            "MEAN" if combine == "mean"
            else ("HYBRID" if combine == "hybrid" else "SIGMA")
        ),
        "combination method",
    )
    if frame_weights is not None:
        # Same provenance cards as the tiled weighted combiners (card 41
        # §P1.2): source, optional file, auto clip percentile.
        out_header["WHTSRC"] = (
            weight_source.upper(),
            "Per-frame weight source (FILE, UNIFORM or AUTO)",
        )
        if weight_source == "file" and quality_scores_path is not None:
            out_header["WHTFILE"] = (
                Path(quality_scores_path).name,
                "Quality scores JSON file",
            )
        if weight_source == "auto":
            out_header["WHCLIP"] = (
                weight_auto_clip,
                "Auto-weight percentile clip (0 disables)",
            )
        if len(paths) <= 32:
            out_header.add_history(
                "AstroStack weighted mean used per-frame weights: "
                + ", ".join(f"{weight:.6g}" for weight in frame_weights)
                + "."
            )
    out_header["NSTACK"] = (n_used, "number of input frames")
    out_header["REGMETH"] = (
        "PHASE+SUPPORT" if gate_tally.get("override") else "PHASE",
        "registration method",
    )
    out_header["REGGATE"] = (
        fused_gate_stamp(gate_mode_used, replayed=affine_maps is not None,
                         tally=gate_tally),
        "card49 gate: PROBE | PROBE+SUPPORT | REPLAYED | OFF | NOT_APPLIED",
    )
    for _index, _support, _state in gate_tally.get("frames", []):
        out_header.add_history(
            f"REG {_index:04d} support={_support:.3f} state={_state} "
            "(fused probe escalated to native arbitration, card 49)")
    summarize_fused_gate(gate_tally, mode=gate_mode_used)
    if gate_tally.get("scored"):
        try:
            from astrostack.fits_stack import _telemetry

            _telemetry({
                "event": "registration_support",
                "route": "fused",
                "probe_scale": gate.get("scale"),
                **{k: v for k, v in gate_tally.items() if k != "frames"},
            }, output_path)
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail a stack
            print(f"astrostack: notice: gate telemetry failed: {exc}",
                  file=sys.stderr, flush=True)
    # R6 provenance: stamp the model actually used — similarity/star runs
    # must not masquerade as TRANSLATION (the affine maps differ).
    out_header["REGMODEL"] = (
        registration_model.upper(),
        "registration model",
    )
    # Debayered-output provenance, same contract as tiled --register-grbg
    # (fits_stack: BAYERPAT removed, COLORORD + DEBAYER + REGMAP stamped).
    out_header.remove("BAYERPAT", ignore_missing=True, remove_all=True)
    out_header["COLORORD"] = ("RGB", "Debayered channel order")
    out_header["DEBAYER"] = (
        "BILINEAR",
        "Bayer handling before registration/stacking",
    )
    out_header["REGMAP"] = (
        "OUTPUT-TO-SOURCE",
        "Pixel-coordinate mapping recorded in HISTORY",
    )
    if virtual_dither:
        out_header["VDITHER"] = (
            True,
            "Sub-pixel dither mixes FPN on identity frames",
        )
    if normalize != "none":
        out_header["NORM"] = (normalize, "per-frame IKSS normalization mode")
    if combine in ("sigma", "hybrid"):
        out_header["KAPPALO"] = (float(sigma_low), "low rejection threshold")
        out_header["KAPPAHI"] = (float(sigma_high), "high rejection threshold")
        out_header["NREJPIX"] = (
            int(cp.asnumpy(rejected_samples)[0]),
            "finite samples rejected by kappa-sigma"
            if combine == "sigma"
            else "finite samples clamped by winsorized bounds",
        )
    if flat is not None:
        out_header["FLATMEN"] = (float(flat_mean), "flat normalisation mean")
    if ramp_excluded:
        # E25 provenance (card 41 §B.3), same convention as the tiled path:
        # --keep-ramp-frames audits via EXCLPOL + RAMPKEPT and must not claim
        # exclusions through NEXCL.
        excluded_names = [name for name, _rule, _m, _r in ramp_excluded]
        out_header["EXCLPOL"] = (ramp_policy_id, "Auto-exclusion policy id")
        if keep_ramp_frames:
            out_header.add_history(
                "AstroStack: the E25 ramp gate flagged "
                f"{len(excluded_names)} frame(s) but --keep-ramp-frames "
                "kept every frame in the stack."
            )
        else:
            out_header["NEXCL"] = (
                len(excluded_names),
                "Frames auto-excluded (E25 ramp gate)",
            )
            from astrostack.fits_stack import _wrap_name_history

            for line in _wrap_name_history("EXCLUDED:", excluded_names):
                out_header.add_history(line)
    if state:
        out_header.add_history(
            f"FUSED resumed from checkpoint at batch {completed_batches} "
            f"(stage {stage})"
        )
    # Per-frame registration provenance, same convention as the tiled path:
    # REGFILE <name> (wrapped at 72) + REG method/dx/dy + REG map0/map1.
    # Rows come from the cached affine batches, so fresh and resumed runs
    # stamp identical provenance.  dx/dy stay in the phase-correlation
    # (green-superpixel) units the estimator measured — same convention as
    # the tiled REG lines; map0/map1 are the actual backward rows the warp
    # consumed, dither translation folded in.
    affine_all = (
        np.concatenate(affine_batches, axis=0)
        if affine_batches
        else np.zeros((0, 8), dtype=np.float32)
    )
    for index, path in enumerate(paths):
        if index >= len(affine_all):
            break
        row = affine_all[index]
        source_name = path.name.encode("ascii", errors="backslashreplace").decode(
            "ascii"
        )
        first_prefix = f"REGFILE {index:04d} "
        continuation_prefix = f"REGFILE {index:04d}+ "
        out_header.add_history(
            first_prefix + source_name[: 72 - len(first_prefix)]
        )
        source_name = source_name[72 - len(first_prefix) :]
        while source_name:
            out_header.add_history(
                continuation_prefix
                + source_name[: 72 - len(continuation_prefix)]
            )
            source_name = source_name[72 - len(continuation_prefix) :]
        out_header.add_history(
            f"REG {index:04d} method=PHASE "
            f"dx={row[2] / 2.0:.4f} dy={row[5] / 2.0:.4f}"
        )
        out_header.add_history(
            f"REG {index:04d} map0="
            f"{row[0]:.7f},{row[1]:.7f},{row[2] + row[6]:.4f}"
        )
        out_header.add_history(
            f"REG {index:04d} map1="
            f"{row[3]:.7f},{row[4]:.7f},{row[5] + row[7]:.4f}"
        )
    for key in ("DATE-OBS", "OBJECT", "EXPTIME", "GAIN", "TELESCOP", "INSTRUME"):
        if key in header:
            out_header[key] = header[key]
    if wcs_header:
        # Card 34 WCS bootstrap (same convention as tiled stack_fits): the
        # caller solves the reference frame and passes the WCSBOOT/WCS key
        # block from wcs_to_header; keys land verbatim on the stack header.
        for key, value in wcs_header.items():
            out_header[key.upper()] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=payload, header=out_header).writeto(out, overwrite=True)
    try:
        work_path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(
            f"astrostack: notice: could not remove fused checkpoint "
            f"{work_path}: {exc}",
            file=sys.stderr,
            flush=True,
        )
    return out
