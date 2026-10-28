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
    REGISTRATION = "registration"
    STACKING = "stacking"
    DRIZZLE = "drizzle"
    BACKGROUND_REMOVAL = "background_removal"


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
        from astropy.io import fits

        input_dir = Path(input_dir)
        from astrostack.fits_io import find_fits_files

        fits_files = find_fits_files(input_dir)

        analysis: Dict[str, Any] = {
            "input_dir": str(input_dir),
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
        }

        if not fits_files:
            self.logger.warning(f"No FITS files in {input_dir}")
            return analysis

        quality_scores: List[float] = []
        fwhms: List[float] = []
        snrs: List[float] = []
        star_counts: List[int] = []
        quality_sampled = 0

        for i, path in enumerate(fits_files):
            if progress_callback:
                progress_callback(f"Analyzing {i+1}/{len(fits_files)}", i / len(fits_files))

            entry: Dict[str, Any] = {"path": str(path), "name": path.name}
            try:
                with fits.open(path, mode="readonly", memmap=False) as hdul:
                    hdu = hdul[0]
                    header = hdu.header

                    entry["type"] = _classify_header(header)
                    entry["exposure"] = float(header.get("EXPTIME", 0.0))
                    entry["gain"] = float(header.get("EGAIN", header.get("GAIN", 0.0)))
                    entry["filter"] = str(header.get("FILTER", "")).strip()

                    shape = hdu.shape
                    if shape is not None:
                        analysis["shape"] = list(shape)
                        analysis["dtype"] = str(hdu.data.dtype if hdu.data is not None else "")

                    if entry["type"] == "bias":
                        analysis["has_bias"] = True
                    elif entry["type"] == "dark":
                        analysis["has_dark"] = True
                    elif entry["type"] == "flat":
                        analysis["has_flat"] = True
                    else:
                        analysis["has_lights"] = True
                        if entry["exposure"] > 0:
                            analysis["exposures"].append(entry["exposure"])

                    # Real quality assessment on a bounded sample
                    if (
                        entry["type"] == "light"
                        and quality_sampled < self.max_quality_files
                    ):
                        try:
                            data = np.asarray(hdu.data, dtype=np.float32)
                            if data is not None and data.size > 0:
                                from astrostack.integration.pipeline import assess_image_quality
                                q = assess_image_quality(data)
                                entry["quality"] = q["score"]
                                entry["fwhm"] = q["fwhm"]
                                entry["snr"] = q["snr"]
                                entry["star_count"] = q["star_count"]
                                entry["saturation"] = q["saturation"]
                                quality_scores.append(q["score"])
                                fwhms.append(q["fwhm"])
                                snrs.append(q["snr"])
                                star_counts.append(q["star_count"])
                                quality_sampled += 1
                        except Exception as qexc:
                            entry["quality_error"] = str(qexc)

            except Exception as exc:
                entry["error"] = str(exc)
                self.logger.warning(f"Failed to inspect {path.name}: {exc}")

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

        # Registration
        if n_lights > 1:
            star_count = analysis.get("mean_star_count", 0)
            if star_count >= 20:
                reg_method = "star"
                reg_reason = f"Rich star field ({star_count} stars avg) → triangle matching"
            else:
                reg_method = "dft"
                reg_reason = "Sparse star field → phase correlation (DFT)"
            steps.append(StepConfig(
                step_type=ProcessingStep.REGISTRATION,
                enabled=True,
                parameters={"method": reg_method},
                reason=reg_reason,
            ))

        # Stacking
        if n_lights >= 3:
            if n_lights >= 20:
                method = "sigma_clip"
                reason = f"{n_lights} frames — sigma-clip rejects outliers efficiently"
            elif n_lights >= 5:
                method = "sigma_clip"
                reason = f"{n_lights} frames — sigma-clip with quality weights"
            else:
                method = "median"
                reason = "Few frames — median stacking is most robust"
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
# Agent
# ---------------------------------------------------------------------------

class AstroStackAgent:
    """
    Local AI agent: analyze → plan → execute → report.

    Usage:
        agent = AstroStackAgent()
        result = agent.auto_process(Path("lights/"), Path("output/"))
    """

    def __init__(self, max_quality_files: int = 10):
        self.analyzer = ImageAnalyzer(max_quality_files=max_quality_files)
        self.planner = WorkflowPlanner()
        self.progress_queue: "Queue[Dict]" = Queue()
        self.is_running = False
        self.logger = logging.getLogger(f"{__name__}.AstroStackAgent")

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

            # 2. Plan
            report("plan", 0.15, "Generating workflow")
            workflow = self.planner.generate_workflow(analysis)
            enabled = [s.step_type.value for s in workflow.steps if s.enabled]
            report("plan", 0.18, f"Workflow: {' → '.join(enabled)}")

            # 3. Execute via integrated pipeline
            report("execute", 0.18, "Loading frames")
            light_files = [
                Path(f["path"]) for f in analysis["files"]
                if f.get("type") == "light" and "error" not in f
            ]
            if not light_files:
                return {"status": "error", "error": "No usable light frames", "analysis": analysis}

            # Extract pipeline parameters from workflow
            reg_step = next(
                (s for s in workflow.steps if s.step_type == ProcessingStep.REGISTRATION), None
            )
            stack_step = next(
                (s for s in workflow.steps if s.step_type == ProcessingStep.STACKING), None
            )
            select_step = next(
                (s for s in workflow.steps if s.step_type == ProcessingStep.FRAME_SELECTION), None
            )
            drizzle_step = next(
                (s for s in workflow.steps if s.step_type == ProcessingStep.DRIZZLE), None
            )

            from astrostack.integration.pipeline import (
                IntegratedPipeline,
                ProcessingConfig,
                ProcessingMode,
                StackingMethod,
                RegistrationMethod,
            )

            reg_method_str = (reg_step.parameters.get("method", "auto") if reg_step else "auto")
            stack_method_str = (stack_step.parameters.get("method", "sigma_clip") if stack_step else "sigma_clip")
            q_thresh = (select_step.parameters.get("quality_threshold", 30.0) if select_step else 30.0)

            reg_method_map = {"auto": RegistrationMethod.AUTO, "dft": RegistrationMethod.DFT,
                              "star": RegistrationMethod.STAR_BASED, "star_matching": RegistrationMethod.STAR_BASED}
            stack_method_map = {"average": StackingMethod.AVERAGE, "median": StackingMethod.MEDIAN,
                                "sigma_clip": StackingMethod.SIGMA_CLIP, "weighted": StackingMethod.WEIGHTED,
                                "percentile_clip": StackingMethod.SIGMA_CLIP}

            config = ProcessingConfig(
                mode=ProcessingMode.BALANCED,
                stacking_method=stack_method_map.get(stack_method_str, StackingMethod.SIGMA_CLIP),
                registration_method=reg_method_map.get(reg_method_str, RegistrationMethod.AUTO),
                quality_threshold=q_thresh,
                use_drizzle=bool(drizzle_step and drizzle_step.enabled),
            )
            pipeline = IntegratedPipeline(config)

            output_path = output_dir / "stacked_result.fits"

            def pipeline_progress(msg, frac):
                report("execute", 0.18 + frac * 0.75, str(msg))

            result = pipeline.process(
                light_files,
                output_path=output_path,
                progress_callback=pipeline_progress,
            )
            report("execute", 0.95, f"Stacked {result.processed_count} frames")

            summary = {
                "status": "ok",
                "output": str(output_path),
                "processed_count": result.processed_count,
                "rejected_count": result.rejected_count,
                "mean_quality": analysis.get("mean_quality"),
                "median_fwhm": analysis.get("median_fwhm"),
                "processing_time_s": round(result.processing_time, 1),
                "workflow": workflow.to_dict(),
                "analysis": {k: v for k, v in analysis.items() if k != "files"},
            }
            report("done", 1.0, f"Saved to {output_path.name}")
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
