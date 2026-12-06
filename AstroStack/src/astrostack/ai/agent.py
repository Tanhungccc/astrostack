"""
AstroStack AI Agent — local, offline workflow automation.

The agent analyses a FITS dataset (frame types, quality scores via the real
quality module), plans a processing workflow (calibration → quality filter →
registration → stacking), and executes it through the integrated pipeline.
No network calls, no cloud APIs — everything runs locally.
"""

from __future__ import annotations

import json
import logging
import time
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from queue import Queue
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Workflow model
# ---------------------------------------------------------------------------

class ProcessingStep(Enum):
    """Pipeline steps the agent can schedule."""
    CALIBRATION = "calibration"
    QUALITY_ASSESSMENT = "quality_assessment"
    FRAME_SELECTION = "frame_selection"
    DEBAYER = "debayer"
    REGISTRATION = "registration"
    STACKING = "stacking"
    DRIZZLE = "drizzle"
    DENOISE = "denoise"
    DECONVOLUTION = "deconvolution"
    BACKGROUND_REMOVAL = "background_removal"
    SOURCE_EXTRACTION = "source_extraction"
    QUALITY_MASKING = "quality_masking"


@dataclass
class StepConfig:
    """Configuration for one pipeline step."""
    step_type: ProcessingStep
    enabled: bool = True
    parameters: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""


@dataclass
class Workflow:
    """Ordered plan of pipeline steps."""
    steps: List[StepConfig]
    name: str = "auto"
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "created_at": self.created_at,
            "steps": [
                {
                    "type": s.step_type.value,
                    "enabled": s.enabled,
                    "parameters": s.parameters,
                    "reason": s.reason,
                }
                for s in self.steps
            ],
        }


# ---------------------------------------------------------------------------
# Dataset analysis
# ---------------------------------------------------------------------------

_FRAME_KEYWORDS = {
    "bias": ("bias",),
    "dark": ("dark",),
    "flat": ("flat", "flatfield"),
    "light": ("light", "object", "target"),
}


def _dtype_from_header(header) -> str:
    """Numpy dtype name from BITPIX/BZERO/BSCALE — header only (card 93).

    Matches astropy's ``hdu.data.dtype`` for the standard FITS cases
    (including the pseudo-unsigned BZERO convention that the Seestar
    frames use); non-trivial BSCALE makes astropy return the scaled
    float64 view, which this mirrors.  Derived from the header because
    touching ``hdu.data`` either loads the full frame (the old loop paid
    that read per file) or raises for memmap=True on scaled data.
    """
    try:
        bitpix = int(header.get("BITPIX", 0) or 0)
        bzero = float(header.get("BZERO", 0.0) or 0.0)
        bscale = float(header.get("BSCALE", 1.0) or 1.0)
    except (TypeError, ValueError):
        return ""
    if bscale != 1.0:
        return "float64"
    unsigned = {
        8: (128.0, "uint8"),
        16: (32768.0, "uint16"),
        32: (2147483648.0, "uint32"),
        64: (9223372036854775808.0, "uint64"),
    }
    if bitpix in unsigned and bzero == unsigned[bitpix][0]:
        return unsigned[bitpix][1]
    return {
        8: "int8", 16: "int16", 32: "int32", 64: "int64",
        -32: "float32", -64: "float64",
    }.get(bitpix, "")


def _classify_header(header) -> str:
    """Guess frame type from FITS header keywords."""
    candidates = [
        str(header.get(k, "")).strip().lower()
        for k in ("IMAGETYP", "OBSTYPE", "OBJECT", "FRAMTYPE")
    ]
    for value in candidates:
        if not value:
            continue
        for kind, keys in _FRAME_KEYWORDS.items():
            if any(k in value for k in keys):
                return kind
    return "light"


class ImageAnalyzer:
    """
    Analyse a directory of FITS files.

    Uses the real quality module (FWHM, SNR, saturation, star count) on a
    bounded sample of frames — never loads the entire dataset.
    """

    def __init__(self, max_quality_files: int = 10):
        self.max_quality_files = max_quality_files
        self.logger = logging.getLogger(f"{__name__}.ImageAnalyzer")

    def analyze_dataset(
        self,
        input_dir: Path,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """
        Scan a directory, classify frames, and measure quality on a sample.

        Returns a dict with per-frame and aggregate statistics.
        """
        from astrostack.fits_io import find_fits_files

        fits_files = find_fits_files(Path(input_dir))
        return self.analyze_files(fits_files, progress_callback=progress_callback)

    def analyze_files(
        self,
        fits_files: List[Path],
        progress_callback=None,
    ) -> Dict[str, Any]:
        """
        Analyze an explicit list of FITS files (same output as
        ``analyze_dataset``). Used by the pipeline's pre-stack auto-config,
        which already has the resolved file list.
        """
        from astropy.io import fits

        fits_files = [Path(f) for f in fits_files]

        analysis: Dict[str, Any] = {
            "input_dir": str(fits_files[0].parent) if fits_files else "",
            "n_files": len(fits_files),
            "files": [],
            "has_lights": False,
            "has_bias": False,
            "has_dark": False,
            "has_flat": False,
            "shape": None,
            "dtype": None,
            "exposures": [],
            "quality_scores": [],
            "mean_quality": 0.0,
            "median_fwhm": 0.0,
            "median_snr": 0.0,
            "mean_star_count": 0,
            "high_noise": False,
            "dithered": False,
            "trusted_wcs": False,
        }

        if not fits_files:
            self.logger.warning("No FITS files to analyze")
            return analysis

        quality_scores: List[float] = []
        fwhms: List[float] = []
        snrs: List[float] = []
        star_counts: List[int] = []

        # Card 93: two parallel phases replace the per-file sequential loop
        # (measured 2.6 s for 20 frames — fits.open(memmap=False) loading
        # every 33 MB frame plus assess_image_quality on the sample).
        # Phase 1 inspects headers in parallel (memmap=True: shape/dtype
        # come from the mapped header without loading data); phase 2 runs
        # the bounded quality sample in parallel.  The sample stays the
        # first ``max_quality_files`` LIGHTS in file order and the
        # aggregation order is unchanged, so every derived statistic is
        # identical — pinned by tests/test_agent_analysis_parallel.py.
        from concurrent.futures import ThreadPoolExecutor

        def _inspect(path: Path):
            entry: Dict[str, Any] = {"path": str(path), "name": path.name}
            flags: Dict[str, Any] = {
                "trusted_wcs": False,
                "dithered": False,
                "has_bias": False,
                "has_dark": False,
                "has_flat": False,
                "has_lights": False,
                "exposure": 0.0,
                "type": None,
                "shape": None,
                "dtype": None,
                "error": None,
            }
            try:
                with fits.open(path, mode="readonly", memmap=True) as hdul:
                    hdu = hdul[0]
                    header = hdu.header
                    has_wcs = all(
                        key in header
                        for key in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2")
                    )
                    flags["trusted_wcs"] = has_wcs

                    entry["type"] = _classify_header(header)
                    entry["exposure"] = float(header.get("EXPTIME", 0.0))
                    entry["gain"] = float(header.get("EGAIN", header.get("GAIN", 0.0)))
                    entry["filter"] = str(header.get("FILTER", "")).strip()
                    dither_value = header.get("DITHERED", header.get("DITHER", False))
                    if isinstance(dither_value, str):
                        dithered = dither_value.strip().lower() in {
                            "1", "true", "yes", "on"
                        }
                    else:
                        dithered = bool(dither_value)
                    flags["dithered"] = dithered
                    flags["type"] = entry["type"]
                    flags["exposure"] = entry["exposure"]

                    shape = hdu.shape
                    if shape is not None:
                        flags["shape"] = list(shape)
                        # Header-only: astropy refuses to memmap scaled
                        # data (BZERO/BSCALE pseudo-unsigned frames raise)
                        # and loading hdu.data would cost the full frame
                        # read per file (the sequential loop paid it).
                        flags["dtype"] = _dtype_from_header(header)

                    if entry["type"] == "bias":
                        flags["has_bias"] = True
                    elif entry["type"] == "dark":
                        flags["has_dark"] = True
                    elif entry["type"] == "flat":
                        flags["has_flat"] = True
                    else:
                        flags["has_lights"] = True
            except Exception as exc:
                entry["error"] = str(exc)
                flags["error"] = str(exc)
                self.logger.warning(f"Failed to inspect {path.name}: {exc}")
            return entry, flags

        workers = max(1, min(len(fits_files), 16))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            inspected = list(pool.map(_inspect, fits_files))

        # The quality sample is the first ``max_quality_files`` LIGHTS in
        # file order — chosen from phase 1 so the parallel dispatch is
        # deterministic.  Failures do not consume a slot (the sequential
        # loop advanced to the next light on a failed assessment), so the
        # dispatch runs in waves until the sample is filled — the same
        # successful set as the sequential order.
        light_indices = [
            idx for idx, (_entry, flags) in enumerate(inspected)
            if flags["type"] == "light" and not flags["error"]
        ]

        def _quality(path: Path):
            try:
                import inspect as _inspect
                from astrostack.integration.pipeline import assess_image_quality
                from astrostack.fits_io import detect_cfa_pattern

                with fits.open(path, mode="readonly", memmap=False) as hdul:
                    hdr = hdul[0].header
                    data = np.asarray(hdul[0].data, dtype=np.float32)
                if data is None or data.size == 0:
                    return None
                if "cfa_pattern" in _inspect.signature(assess_image_quality).parameters:
                    pat = detect_cfa_pattern(hdr) if data.ndim == 2 else None
                    return assess_image_quality(data, cfa_pattern=pat)
                return assess_image_quality(data)
            except Exception as exc:  # returned, never raised (pool.map)
                return exc

        quality_by_index: Dict[int, Dict[str, Any]] = {}
        quality_errors: Dict[int, str] = {}
        filled = 0
        cursor = 0
        while filled < self.max_quality_files and cursor < len(light_indices):
            wave = light_indices[
                cursor:cursor + (self.max_quality_files - filled)]
            cursor += len(wave)
            # 2 workers is the measured optimum (card 93: 1 -> 3.66 s,
            # 2 -> 1.83 s, 8 -> 1.89 s for 10 assessments; beyond that the
            # GIL/GPU-detect ceiling and the cold init races make it worse).
            with ThreadPoolExecutor(max_workers=max(1, min(len(wave), 2))) as pool:
                outcomes = list(
                    pool.map(_quality, [fits_files[i] for i in wave]))
            for idx, outcome in zip(wave, outcomes):
                if isinstance(outcome, BaseException):
                    quality_errors[idx] = str(outcome)
                elif outcome is not None:
                    quality_by_index[idx] = outcome
                    filled += 1

        for i, ((entry, flags)) in enumerate(inspected):
            if progress_callback:
                progress_callback(
                    f"Analyzing {i+1}/{len(fits_files)}", i / len(fits_files))
            analysis["trusted_wcs"] = analysis["trusted_wcs"] or flags["trusted_wcs"]
            analysis["dithered"] = analysis["dithered"] or flags["dithered"]
            for key in ("has_bias", "has_dark", "has_flat", "has_lights"):
                if flags[key]:
                    analysis[key] = True
            if flags["shape"] is not None:
                analysis["shape"] = flags["shape"]
                analysis["dtype"] = flags["dtype"]
            if flags["type"] == "light" and flags["exposure"] > 0:
                analysis["exposures"].append(flags["exposure"])

            # Real quality assessment on the bounded sample (card 93:
            # computed in the parallel waves above).
            if flags["type"] == "light" and not flags["error"]:
                if i in quality_by_index:
                    q = quality_by_index[i]
                    entry["quality"] = q["score"]
                    entry["fwhm"] = q["fwhm"]
                    entry["snr"] = q["snr"]
                    entry["star_count"] = q["star_count"]
                    entry["saturation"] = q["saturation"]
                    for _k in ("median_ab", "ellipticity", "theta_coh", "central_ab", "roundness_score", "shape_n_stars"):
                        if _k in q:
                            entry[_k] = q[_k]
                    if "has_satellite_trail" in q:
                        entry["has_satellite_trail"] = bool(q["has_satellite_trail"])
                        entry["trail_score"] = float(q.get("trail_score", 0.0))
                    quality_scores.append(q["score"])
                    fwhms.append(q["fwhm"])
                    snrs.append(q["snr"])
                    star_counts.append(q["star_count"])
                elif i in quality_errors:
                    entry["quality_error"] = quality_errors[i]

            analysis["files"].append(entry)

        if quality_scores:
            analysis["quality_scores"] = quality_scores
            analysis["mean_quality"] = float(np.mean(quality_scores))
            analysis["median_fwhm"] = float(np.median(fwhms))
            analysis["median_snr"] = float(np.median(snrs))
            analysis["mean_star_count"] = int(np.mean(star_counts))
            # Heuristic: high noise when median SNR is low
            analysis["high_noise"] = analysis["median_snr"] < 15.0

        n_lights = sum(1 for f in analysis["files"] if f.get("type") == "light")
        analysis["n_lights"] = n_lights
        analysis["satellite_trail_files"] = [
            f["name"] for f in analysis["files"] if f.get("has_satellite_trail")
        ]
        self.logger.info(
            f"Analysis: {analysis['n_files']} files, {n_lights} lights, "
            f"mean quality {analysis['mean_quality']:.1f}"
        )
        return analysis


# ---------------------------------------------------------------------------
# Workflow planning
# ---------------------------------------------------------------------------

class WorkflowPlanner:
    """
    Decide the optimal processing workflow from dataset analysis.

    Pure rules-based local agent — no LLM, no network.
    """

    def generate_workflow(self, analysis: Dict[str, Any]) -> Workflow:
        steps: List[StepConfig] = []
        n_lights = analysis.get("n_lights", analysis.get("n_files", 0))

        # Calibration
        if analysis.get("has_bias") or analysis.get("has_dark") or analysis.get("has_flat"):
            steps.append(StepConfig(
                step_type=ProcessingStep.CALIBRATION,
                enabled=True,
                parameters={
                    "bias": analysis.get("has_bias", False),
                    "dark": analysis.get("has_dark", False),
                    "flat": analysis.get("has_flat", False),
                },
                reason="Calibration masters detected in dataset",
            ))

        # Quality assessment + selection
        mean_q = analysis.get("mean_quality", 50.0)
        if n_lights >= 5:
            # Set threshold to keep ~70% of frames when quality is uniform,
            # or the configured floor when quality varies
            q_std = float(np.std(analysis.get("quality_scores", [mean_q])))
            if q_std > 5:
                threshold = max(30.0, mean_q - 1.0 * q_std)
            else:
                threshold = max(30.0, mean_q * 0.8)
            steps.append(StepConfig(
                step_type=ProcessingStep.QUALITY_ASSESSMENT,
                enabled=True,
                parameters={"num_stars": 50},
                reason=f"Quality-scored {len(analysis.get('quality_scores', []))} sampled frames",
            ))
            steps.append(StepConfig(
                step_type=ProcessingStep.FRAME_SELECTION,
                enabled=True,
                parameters={"quality_threshold": round(threshold, 1)},
                reason=f"Reject frames below quality {threshold:.0f} (mean={mean_q:.0f})",
            ))
        else:
            steps.append(StepConfig(
                step_type=ProcessingStep.FRAME_SELECTION,
                enabled=False,
                parameters={"quality_threshold": 0.0},
                reason="Too few frames — skipping quality filter",
            ))

        # Debayer (VNG for Bayer mosaics)
        shape = analysis.get("shape", [])
        is_bayer = bool(shape and len(shape) == 2)
        if is_bayer:
            steps.append(StepConfig(
                step_type=ProcessingStep.DEBAYER,
                enabled=True,
                parameters={"method": "vng"},
                reason="Bayer mosaic detected → VNG demosaic",
            ))

        # Registration
        if n_lights > 1:
            star_count = analysis.get("mean_star_count", 0)
            # Star-based (triangle + RANSAC) is the primary registration rung;
            # the auto ladder behind it already falls to hierarchical phase
            # correlation (translation-only, peak/secondary >= 1.5) as the
            # last resort when the star path fails — no agent override needed.
            reg_method = "star"
            reg_reason = f"Star field ({star_count} stars avg) → triangle matching + RANSAC"
            steps.append(StepConfig(
                step_type=ProcessingStep.REGISTRATION,
                enabled=True,
                parameters={"method": reg_method},
                reason=reg_reason,
            ))

        # Stacking — sigma clipping needs >=10 samples for stable
        # per-pixel statistics (user audit: with N<10 it chews faint
        # nebulosity into holes); median/average below that.
        if n_lights >= 3:
            if n_lights >= 10:
                method = "sigma_clip"
                reason = f"{n_lights} frames — sigma-clip rejects outliers efficiently"
            else:
                method = "median"
                reason = f"Only {n_lights} frames — median is most robust (sigma-clip needs >=10)"
            steps.append(StepConfig(
                step_type=ProcessingStep.STACKING,
                enabled=True,
                parameters={"method": method, "sigma": 4.0},
                reason=reason,
            ))

        # Drizzle (only for well-registered, high-quality sets)
        if (
            n_lights >= 10
            and analysis.get("mean_star_count", 0) >= 30
            and analysis.get("mean_quality", 0) > 60
        ):
            steps.append(StepConfig(
                step_type=ProcessingStep.DRIZZLE,
                enabled=True,
                parameters={"scale": 2.0, "pixfrac": 0.9},
                reason="Good quality + enough frames — 2× drizzle super-resolution",
            ))

        # Denoise (opt-in, only if model available)
        try:
            from astrostack.ai.onnx_denoise import OnnxDenoiser
            if OnnxDenoiser.available():
                steps.append(StepConfig(
                    step_type=ProcessingStep.DENOISE,
                    enabled=False,
                    parameters={"method": "noise2astro"},
                    reason="ONNX Runtime available → Noise2Astro (opt-in)",
                ))
        except Exception:
            pass

        # Deconvolution (only for poor seeing)
        fwhm = analysis.get("median_fwhm", 0.0)
        if isinstance(fwhm, (int, float)) and fwhm and fwhm > 4.0:
            steps.append(StepConfig(
                step_type=ProcessingStep.DECONVOLUTION,
                enabled=True,
                parameters={"method": "richardson_lucy", "iterations": 15},
                reason=f"FWHM {fwhm:.1f}px > 4 → Richardson-Lucy",
            ))

        # Source extraction
        quality = analysis.get("mean_quality", 50.0)
        method = "sextractor"
        steps.append(StepConfig(
            step_type=ProcessingStep.SOURCE_EXTRACTION,
            enabled=True,
            parameters={"method": method},
            reason=f"Quality {quality:.0f} → {method}",
        ))

        # Quality masking
        steps.append(StepConfig(
            step_type=ProcessingStep.QUALITY_MASKING,
            enabled=True,
            parameters={"method": "patch_mae", "threshold": 3.0},
            reason="Patch-MAE quality masking",
        ))

        # Background removal (always useful for light-polluted fields)
        if analysis.get("has_lights"):
            steps.append(StepConfig(
                step_type=ProcessingStep.BACKGROUND_REMOVAL,
                enabled=True,
                parameters={"order": 2},
                reason="Low-order background surface subtraction",
            ))

        return Workflow(steps=steps, name="auto_agent")


# ---------------------------------------------------------------------------
# Concrete configuration recommendation (AI auto-config)
# ---------------------------------------------------------------------------

NARROWBAND_FILTER_KEYS = (
    "ha", "h-alpha", "halpha", "oiii", "o-iii", "sii", "s-ii",
    "l-extreme", "lextreme", "l-extreme", "lenhance", "l-enhance",
    "dual", "narrowband", " nb",
)


def recommend_config(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a dataset analysis into concrete Processing-panel values.

    Same rules-based local agent as the workflow planner, but returns the
    actual numbers a user would otherwise have to pick by hand:
    mode / stacking / registration / quality threshold / warm repair /
    CFA split / drizzle — each with a one-line reason.
    """
    n_lights = analysis.get("n_lights", analysis.get("n_files", 0))
    star_count = analysis.get("mean_star_count", 0)
    snr = analysis.get("median_snr", 0.0)
    quality = analysis.get("mean_quality", 50.0)
    q_scores = analysis.get("quality_scores", [])
    q_std = float(np.std(q_scores)) if len(q_scores) > 1 else 0.0

    # Stacking: sigma-clip needs samples; tiny sets do best with median.
    if n_lights < 3:
        stacking = "average"
    elif n_lights >= 10:
        stacking = "sigma_clip"
    else:
        stacking = "median"

    # Registration: no constant is right, so the brain no longer picks one.
    # Measured (card 52, 16 + 8 wide-baseline pairs on 4 real Seestar sessions):
    #   * field rotation is real and monotone in dt -- NGC 7293 -0.0755 deg at
    #     28 min, -0.1237 at 55, -0.1746 at 93, i.e. 1.24/2.03/2.86 px of corner
    #     displacement, past the 1.5 px the star-support gate enforces;
    #   * M45 stayed at 0.48/0.77 px for its ~40-minute session, inside it;
    #   * and the star model is not a safe superset: at a 13-min baseline the raw
    #     triangle fit returned rot -7.22 deg / tx 2980 px / confidence 0.029 with
    #     star support 0.000, stopped only by pipeline.py:624-636.
    # So `auto` routes to the phase path the gate arbitrates (cards 48b/49), and
    # registration/plan.py resolves translation vs star from measured corners.
    # The previous `registration = "star"` here also blocked drizzle v2 by
    # construction (cli.py:1727 clause `registration_model != "star"`) -- the
    # self-lock card 51 §1 recorded.
    registration = "auto"

    # Quality threshold: keep ~80% of frames, drop outliers only.  The
    # threshold is RELATIVE to the measured scores — an absolute floor like
    # 20 would reject every frame of a low-scoring (but usable) dataset
    # whose scores hover around 10-12.
    if n_lights >= 5 and q_std > 5:
        threshold = round(max(0.0, quality - 1.0 * q_std), 1)
    elif n_lights >= 5:
        threshold = round(max(0.0, quality * 0.8), 1)
    else:
        threshold = 0.0

    # Warm repair is OFF by default (card 53 / lesson S28).  The rule here used
    # to be "noisier data needs the warmer gate" (0.5 / 0.4 / 0.3 by median SNR)
    # — measured backwards.  On 4 Helix LP frames that knob alone cost
    # fwhm +14.6 %, detections -50 %, peak/sky -39 %, because the relative
    # threshold it computed (2.4 local MADs) is simply the upper tail of sky
    # noise: it repaired 1.78 % of the frame.  The gate now floors the excess at
    # WARM_MIN_EXCESS_SIGMA and requires spike shape, which makes any value
    # harmless — and also makes it do almost nothing, because the genuine warm
    # sites on this camera measure ~4 MADs, inside that same tail.  No per-frame
    # statistic can separate them (measured 4:1 false:true); a master dark does
    # it physically, and the multi-frame repeat-site map will do it statistically
    # (roadmap AP-24).  Until then the autopilot does not guess.
    warm = 0.0


    # CFA split only for narrowband data on a raw Bayer mosaic (2D shape).
    filters = [
        str(f.get("filter", "")).lower()
        for f in analysis.get("files", [])
    ]
    narrow = any(
        any(key in f for key in NARROWBAND_FILTER_KEYS) for f in filters
    )
    cfa_split = bool(narrow and analysis.get("shape") and len(analysis["shape"]) == 2)

    # CFA class equalisation = Siril ``calibrate -equalize_cfa`` parity, and it
    # is the cure for AP-18 (card 54).  Measured on the card-50 harness, same
    # frames, both sides at defaults: our sky sits 0.94 % low in R and 0.73 %
    # high in B while Siril's sits 0.10 %/0.24 % off neutral, and that alone is
    # the whole delta_e_sky loss.  Turning this knob moves
    # delta_e_sky 1.243 -> 0.0795 (Helix LP) and 1.739 -> 0.2551 (M45): our worst
    # axis becomes a 2.6-4.2x WIN, with fwhm unchanged (3.4734 -> 3.4720),
    # n_stars unchanged/+1 % and snr_per_sqrt_s +1..+3 %.
    #
    # OFF when a flat is available: a flat already carries the channel-dependent
    # response and is the physically measured version of the same correction, so
    # applying both would double-correct.
    #
    # The cost is real and gets named, not hidden: --equalize-cfa is refused by
    # the fused engine (cli.py:1223) and is one of the drizzle-v2 eligibility
    # clauses (cli.py:1717) because the v2 path does not apply CFA gains yet.
    # AP-25 removes that conflict; until then a session that needs drizzle picks
    # one of the two, and the plan says which.
    equalize_cfa = not bool(analysis.get("has_flat", False)) and not cfa_split
    equalize_reason = (
        "ON — per-Bayer-class gains (Siril -equalize_cfa parity); measured cure for "
        "AP-18: delta_e_sky 1.243 -> 0.0795 on Helix LP, 1.739 -> 0.2551 on M45, fwhm "
        "unchanged. Cost: refuses the fused engine and blocks drizzle v2 until AP-25"
        if equalize_cfa else
        ("OFF — cfa_split is on: each Bayer class IS a different filter there, so "
         "forcing them to one level would delete the colour signal it is measuring" if cfa_split
         else "OFF — a master flat already carries the channel-dependent response; "
              "applying both would double-correct (card 54)")
    )

    # Palette recommendation for narrowband imaging.  A single Bayer mosaic
    # split carries at most TWO distinct bands (R sites vs G/B sites), so
    # the honest default is HOO (Ha→R, OIII→G/B).  SHO requires real SII
    # data — mapping a Ha/OIII mosaic through SHO would paint hydrogen
    # green, which misrepresents the chemistry.
    if narrow:
        has_sii = any("sii" in f or "s-ii" in f for f in filters)
        has_oiii = any("oiii" in f or "o-iii" in f for f in filters)
        has_ha = any("ha" in f or "h-alpha" in f or "halpha" in f for f in filters)
        if has_sii and has_ha and has_oiii:
            palette = "SHO"
        elif has_ha or has_oiii:
            palette = "HOO"
        else:
            # Unknown narrowband filter: dual-band Ha/OIII is by far the
            # most common (L-Extreme/L-Ultimate/NBZ class).
            palette = "HOO"
    else:
        palette = "RGB"

    # Mode: huge sets prioritise throughput, small sets quality.
    if n_lights >= 150:
        mode = "fast"
    elif n_lights < 40:
        mode = "best"
    else:
        mode = "balanced"

    # Device-aware recommendations.
    try:
        from astrostack.device import adaptive_config
        dev = adaptive_config()
        device = dev["device"]
        tile_mb = dev["tile_mb"]
    except Exception:
        device = "cpu"
        tile_mb = 64
        dev = {}

    # Drizzle needs sub-pixel diversity.  Frame count and star count only
    # establish that the dataset can be registered; they do not prove that
    # drizzle is safe.  Missing dither metadata is treated conservatively
    # and the pipeline performs a second runtime offset-span guard.
    dithered = bool(analysis.get("dithered", False))
    drizzle = n_lights >= 10 and star_count >= 20 and dithered
    catalog_assisted = bool(
        analysis.get("trusted_wcs", False)
        and n_lights >= 3
        and star_count >= 4
    )

    # CFA drizzle (Siril-1.4 OSC path): drizzle the RAW Bayer mosaic at
    # scale 1, pixfrac 1 — cleaner colour than debayer-then-drizzle; the
    # sensor type is known from the 2-D mosaic shape.
    shape = analysis.get("shape", [])
    is_bayer = bool(shape and len(shape) == 2)
    cfa_drizzle = bool(drizzle and is_bayer and not cfa_split)

    reasons = [
        f"Stacking: {stacking} ({n_lights} frame)",
        f"Registration: {registration} ({star_count} sao/frame trung bình)",
        f"Quality ≥: {threshold} (trung bình {quality:.0f}, lệch chuẩn {q_std:.1f})",
        f"Warm repair: {warm} (off — a per-frame statistic cannot separate warm "
        f"sites from the sky-noise tail, card 53; measured median SNR {snr:.1f})",
        f"CFA equalisation: {equalize_reason}",
        f"CFA split: {'ON — phát hiện filter narrowband' if cfa_split else 'OFF — broadband hoặc mono'}",
        f"Palette: {palette}" + (
            " (Hubble SHO: SII→R, Ha→G, OIII→B)" if palette == "SHO" and cfa_split
            else " (HOO: Ha→R, OIII→G/B)" if palette == "HOO" and cfa_split
            else ""
        ),
        f"Drizzle: " + (
            "CFA 1× (raw Bayer — màu sạch cho OSC)"
            if cfa_drizzle else "2× RGB" if drizzle else "OFF"
        ) + (" — thiếu bằng chứng dither" if not dithered else ""),
        f"Mode: {mode} ({n_lights} light)",
        f"Device: {device} ({dev.get('gpu_name') if device == 'cuda' else 'CPU'})",
        f"Tile size: {tile_mb} MB (adaptive)",
        f"Gaia registration: {'ON — trusted WCS' if catalog_assisted else 'OFF — no trusted WCS/cache evidence'}",
    ]

    # Debayer: VNG for Bayer mosaics (Seestar/RGGB), bilinear fallback otherwise.
    debayer_method = "vng" if is_bayer else "bilinear"

    # Denoise: prefer bundled Alcyone v10.3c ONNX, else Noise2Astro N2V, else none.
    try:
        from astrostack.ai.alcyone_v10 import resolve_alcyone_v10_model_path
        from astrostack.ai.onnx_denoise import OnnxDenoiser

        if OnnxDenoiser.available() and resolve_alcyone_v10_model_path() is not None:
            denoise_method = "alcyone_v10"
        elif OnnxDenoiser.available():
            denoise_method = "noise2astro"
        else:
            denoise_method = "none"
    except Exception:
        denoise_method = "none"

    # Deconvolution: OFF by default in Autopilot (Pha 3 measured RL swelling
    # FWHM 3.31-4.57 -> 3.74-5.28 px with -18..-158 sigma dark ringing moats
    # on real masters; keep RL explicit opt-in via --deconv-mode).
    fwhm = analysis.get("median_fwhm", 0.0)
    deconv_method = "none"

    # Source extraction: MTObjects for faint/LSB, SExtractor otherwise.
    quality = analysis.get("mean_quality", 50.0)
    source_extraction = "sextractor"

    # Quality masking: autoencoder if available, else patch-MAE fallback.
    try:
        from astrostack.quality_eval.patch_mae import make_quality_mask
        quality_mask = "patch_mae"
    except Exception:
        quality_mask = "none"

    reasons = reasons + [
        f"Debayer: {debayer_method}",
        f"Denoise: {denoise_method}",
        f"Deconvolution: {deconv_method}",
        f"Source extraction: {source_extraction}",
        f"Quality mask: {quality_mask}",
    ]

    return {
        "mode": mode,
        "stacking": stacking,
        "registration": registration,
        "quality_threshold": threshold,
        "warm_fraction": warm,
        "equalize_cfa": equalize_cfa,
        "cfa_split": cfa_split,
        "palette": palette,
        "drizzle": bool(drizzle),
        "drizzle_cfa": cfa_drizzle,
        "catalog_assisted_registration": catalog_assisted,
        "device": device,
        "tile_mb": tile_mb,
        "debayer_method": debayer_method,
        "denoise_method": denoise_method,
        "deconv_method": deconv_method,
        "source_extraction": source_extraction,
        "quality_mask": quality_mask,
        # card 68 / AP-16: measurements the post-process policy reasons over
        "mean_star_count": float(analysis.get("mean_star_count") or 0.0),
        "median_fwhm": (float(fwhm)
                        if isinstance(fwhm, (int, float)) and fwhm else None),
        "reasons": reasons,
    }


def _registration_method_for_ram(rec_value: str, current):
    """Route the recommendation's registration token onto the RAM pipeline.

    ``auto`` maps to ``STAR_BASED`` here, not to ``RegistrationMethod.AUTO``, and
    that is a measurement rather than a preference.  Card 52's A/B on this engine
    (4 Helix LP frames, gate on, identical source rectangle from the CLIP* keys):

        STAR_BASED  fwhm 4.017  peak/sky 9.64  snr/root(s) 5.33
        AUTO        fwhm 3.988  peak/sky 7.88  snr/root(s) 4.82   (-18 % / -10 %)

    The mechanism is the engine, not the estimator: this pipeline registers with
    ``registration.register_images`` (star primary, phase correlation last resort
    behind the 1.5 ratio gate, card 41) and warps with whatever it is handed -- it
    can *veto* an unsupported shift (AP-1) but cannot repair one.  So AUTO's extra
    phase rung adds translation-only frames this engine cannot fix.  The gated
    tiled/fused route is the opposite case (cards 48b/49 repair there), which is
    why ``pilot.plan`` resolves ``auto`` through ``registration.model`` instead of
    through this table.  AP-4 replaces this engine as the production path; until
    then the recommendation must not silently change pixels (canon F48).
    """
    from astrostack.integration.pipeline import RegistrationMethod

    return {
        "auto": RegistrationMethod.STAR_BASED,
        "dft": RegistrationMethod.DFT,
        "star": RegistrationMethod.STAR_BASED,
        "translation": RegistrationMethod.DFT,
        "similarity": RegistrationMethod.STAR_BASED,
    }.get(str(rec_value), current)


def auto_configure(
    config,
    input_files: List[Path],
    progress_callback=None,
    max_quality_files: int = 10,
):
    """
    Pre-stack hook: analyze the input frames and apply the agent's
    recommended parameters to ``config``.

    Only fields NOT in ``config.pinned`` are updated, so anything the user
    explicitly chose always wins. Returns ``(config, reasons)``.
    """
    from astrostack.integration.pipeline import (
        ProcessingMode,
        StackingMethod,
        RegistrationMethod,
    )

    files = [Path(p) for p in input_files]
    analysis = ImageAnalyzer(max_quality_files=max_quality_files).analyze_files(
        files, progress_callback=progress_callback
    )
    rec = recommend_config(analysis)

    mode_map = {
        "fast": ProcessingMode.FAST,
        "balanced": ProcessingMode.BALANCED,
        "best": ProcessingMode.BEST,
    }
    stack_map = {
        "average": StackingMethod.AVERAGE,
        "median": StackingMethod.MEDIAN,
        "sigma_clip": StackingMethod.SIGMA_CLIP,
        "weighted": StackingMethod.WEIGHTED,
    }
    reg_map = {
        "auto": RegistrationMethod.AUTO,
        "dft": RegistrationMethod.DFT,
        "star": RegistrationMethod.STAR_BASED,
    }  # kept for user-pinned values; the recommendation route is
       # _registration_method_for_ram (card 52 A/B), below.

    pinned = set(getattr(config, "pinned", None) or ())
    if "mode" not in pinned:
        config.mode = mode_map.get(rec["mode"], config.mode)
    if "stacking_method" not in pinned:
        config.stacking_method = stack_map.get(
            rec["stacking"], config.stacking_method
        )
    if "registration_method" not in pinned:
        config.registration_method = _registration_method_for_ram(
            rec["registration"], config.registration_method)
    if "quality_threshold" not in pinned:
        config.quality_threshold = float(rec["quality_threshold"])
    if "warm_fraction" not in pinned:
        config.warm_fraction = float(rec["warm_fraction"])
    if "cfa_split" not in pinned:
        config.cfa_split = bool(rec["cfa_split"])
    if "narrowband_palette" not in pinned:
        # Scientific palette only makes sense on split narrowband planes;
        # rec palette values are "SHO"/"HOO"/"RGB".
        rec_palette = str(rec.get("palette", "RGB")).upper()
        config.narrowband_palette = (
            rec_palette if (rec_palette in ("SHO", "HOO") and config.cfa_split) else None
        )
    if "use_drizzle" not in pinned:
        config.use_drizzle = bool(rec["drizzle"])
    if "catalog_assisted_registration" not in pinned:
        config.catalog_assisted_registration = bool(
            rec.get("catalog_assisted_registration", False)
        )
    if "drizzle_cfa" not in pinned:
        config.drizzle_cfa = bool(rec.get("drizzle_cfa"))
        if config.drizzle_cfa:
            # Siril OSC recommendation: scale = pixfrac = 1.0 on raw Bayer
            config.drizzle_scale = 1.0
            config.drizzle_pixfrac = 1.0
            config.drizzle_kernel = "square"

    config.auto_config = False  # consumed — do not re-run inside process()
    return config, rec.get("reasons", [])


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class AstroStackAgent:
    """
    Local AI agent: analyze → plan → execute → report.

    Usage:
        agent = AstroStackAgent()
        result = agent.auto_process(Path("lights/"), Path("output/"))
    """

    _semaphore = threading.Semaphore(2)

    def __init__(self, max_quality_files: int = 10, max_concurrent: int = 2):
        self.analyzer = ImageAnalyzer(max_quality_files=max_quality_files)
        self.planner = WorkflowPlanner()
        self.progress_queue: "Queue[Dict]" = Queue()
        self.is_running = False
        self.logger = logging.getLogger(f"{__name__}.AstroStackAgent")
        self._max_concurrent = max_concurrent

    def acquire(self, timeout: float = 300.0) -> bool:
        return AstroStackAgent._semaphore.acquire(timeout=timeout)

    def release(self):
        AstroStackAgent._semaphore.release()

    # ------------------------------------------------------------------
    def analyze(self, input_dir: Path, progress_callback=None) -> Dict[str, Any]:
        """Analyze dataset only (no execution)."""
        return self.analyzer.analyze_dataset(input_dir, progress_callback)

    def plan(self, analysis: Dict[str, Any]) -> Workflow:
        """Generate workflow from analysis."""
        return self.planner.generate_workflow(analysis)

    # ------------------------------------------------------------------
    def auto_process(
        self,
        input_dir: Path,
        output_dir: Path,
        progress_callback=None,
        on_self_check: str = "raise",
    ) -> Dict[str, Any]:
        """
        Full autonomous run: analyze → plan → execute.

        progress_callback(stage: str, fraction: float, detail: str)
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.is_running = True

        def report(stage: str, frac: float, detail: str = ""):
            msg = {"stage": stage, "fraction": frac, "detail": detail}
            self.progress_queue.put(msg)
            if progress_callback:
                try:
                    progress_callback(stage, frac, detail)
                except Exception:
                    pass
            self.logger.info(f"[{stage}] {detail} ({frac:.0%})")

        try:
            # 1. Analyze
            report("analyze", 0.0, f"Scanning {input_dir}")
            analysis = self.analyzer.analyze_dataset(
                input_dir,
                progress_callback=lambda msg, f: report("analyze", f * 0.15, msg),
            )
            if not analysis["has_lights"]:
                return {"status": "error", "error": "No light frames found", "analysis": analysis}
            report("analyze", 0.15, f"Found {analysis['n_lights']} light frames")

            # 2. Select one concrete configuration.  Keep the CLI agent on
            # the same recommendation contract as the GUI and pipeline hook.
            report("plan", 0.15, "Selecting compatible processing methods")
            recommendation = recommend_config(analysis)
            report(
                "plan",
                0.18,
                "; ".join(recommendation.get("reasons", [])[:4]),
            )

            # 3. Execute through the pilot — one brain, one pipe (card 51 M3a).
            light_files = [
                Path(f["path"]) for f in analysis["files"]
                if f.get("type") == "light" and "error" not in f
            ]
            if not light_files:
                return {"status": "error", "error": "No usable light frames",
                        "analysis": analysis}
            #    IntegratedPipeline is deliberately NOT reachable from here:
            #    until this commit the autonomous door drove the in-memory RAM
            #    engine (lesson S24), i.e. the brain was wiring the weaker of the
            #    two pipes while the gated engine held the registration gate
            #    (cards 48b/49), sentinel repair and drizzle.  A pilot failure
            #    returns status=error below; it never re-runs the RAM path.
            from astrostack.pilot.run import (
                resolve_calibration_groups,
                run as pilot_run,
            )
            from astrostack.integration.services import ServiceOptions
            from astrostack.pilot.plan import recommend_postprocess

            cal_groups: Dict[str, List[Path]] = {}
            for _f in analysis["files"]:
                _tp = _f.get("type")
                if _tp in ("bias", "dark", "flat") and "error" not in _f:
                    cal_groups.setdefault(_tp, []).append(Path(_f["path"]))
            agent_calib: Optional[Dict[str, Any]] = None
            if cal_groups:
                _built_cal, _cal_skipped = resolve_calibration_groups(
                    cal_groups, output_dir
                )
                if _built_cal or _cal_skipped:
                    agent_calib = dict(_built_cal)
                    if _cal_skipped:
                        agent_calib["calib_skipped"] = _cal_skipped

            output_path = output_dir / "stacked_result.fits"
            report("execute", 0.18, "plan -> stack_fits (gated engine)")
            # Card 57 / M3b + card 68 / AP-16: the post-stack services are
            # file-level and chosen by ONE policy — recommend_postprocess —
            # the same one that feeds the plan's colour/finish decisions,
            # so the audit and the pixels cannot drift apart (S31).  Every
            # choice carries its reason and is reported in the summary.
            _palette = str(recommendation.get("palette", "RGB")).upper()
            post = recommend_postprocess(recommendation)
            services = ServiceOptions(
                palette=(
                    _palette
                    if (recommendation.get("cfa_split")
                        and _palette in ("SHO", "HOO", "FORAXX"))
                    else None
                ),
                color_calibrate=(post["colour"][0] == "star_wb"),
                rl_iters=post["rl"][0],
                auto_finish=(post["finish"][0] == "noise2astro"),
                finish_denoiser="alcyone",
                # 2026-11-27 4-arm ablation (NGC7293_benchmark20): keep
                # local_bayes OFF by default so the linear master is never
                # overwritten with 6-px un-denoised RGB confetti halos around
                # stars/nebula or 15-30 px independent R/G/B sky blotches.
                local_bayes=False,
                local_bayes_device="auto",
                local_bayes_strict=False,
                export_format="jpg",
                scene_regime_auto=True,
                spatial_deconv=False,
                spatial_deconv_pinned=False,
            )
            result = pilot_run(
                light_files,
                output_path,
                analysis=analysis,        # Chronos D4: do not read the frames twice
                recommendation=recommendation,
                calib=agent_calib,
                services=services,
                overwrite=True,
                on_self_check=on_self_check,
                progress_callback=lambda msg, frac: report(
                    "execute", 0.18 + float(frac) * 0.75, str(msg)),
            )
            plan_view = result.as_dict()["plan"]
            report("execute", 0.95, result.summary())

            summary = {
                "status": "ok",
                "output": str(result.master),
                "audit": str(result.audit),
                "engine": "stack_fits",
                # Counts come from the master header (NSTACK/NFRAMES), not from a
                # caller-side tally: F50 wants every dropped frame accounted for
                # by the thing that dropped it.
                "processed_count": result.frames_kept,
                # rejected = everything not in the master: engine-side
                # drops PLUS the quality gate's (card 64 / M4a) — a frame the
                # gate dropped is rejected as far as the user is concerned.
                "rejected_count": max(0, result.n_frames - result.frames_kept)
                + (len(result.quality_gate["dropped"]) if result.quality_gate else 0),
                "frames_excluded": result.frames_excluded,
                "mean_quality": analysis.get("mean_quality"),
                "median_fwhm": analysis.get("median_fwhm"),
                "processing_time_s": round(result.seconds, 1),
                "decisions": {label: entry["value"]
                              for label, entry in plan_view.items()
                              if isinstance(entry, dict)},
                # AP-16 / card 68: every post-process choice and WHY.
                "postprocess": {
                    name: {"value": value, "reason": reason}
                    for name, (value, reason) in post.items()
                },
                # Decided != done.  The fused/drizzle-v2 route selection still
                # lives in other doors; the post-stack services ran HERE on the
                # master (card 57) and shrink not_applied accordingly.  Say
                # which choices never touched the pixels instead of letting a
                # reader assume they did.
                "services": (result.services.as_dict()
                             if result.services is not None else None),
                "not_applied": result.not_applied,
                "calib_skipped": list(
                    (result.engine_facts or {}).get("calib_skipped") or []
                ),
                "deferred": list(plan_view.get("deferred", [])),
                "pinned": list(plan_view.get("pinned", [])),
                "recommendation": recommendation,
                "analysis": {k: v for k, v in analysis.items() if k != "files"},
            }
            report("done", 1.0, f"Saved to {result.master.name}")
            return summary

        except Exception as exc:
            self.logger.exception("auto_process failed")
            return {"status": "error", "error": str(exc)}
        finally:
            self.is_running = False

    # ------------------------------------------------------------------
    def get_progress(self) -> Optional[Dict]:
        """Non-blocking progress poll."""
        try:
            return self.progress_queue.get_nowait()
        except Exception:
            return None
