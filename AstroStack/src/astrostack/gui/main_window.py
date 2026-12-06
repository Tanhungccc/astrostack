"""
AstroStack Main GUI Application

PySide6-based GUI for astronomical image processing.
Wired to the real AstroStack processing backend:

- File panel: load a directory of FITS frames
- Quality panel: per-frame quality scores (FWHM, SNR, stars)
- Preview: FITS rendering with linear/asinh stretch + zoom/pan
- Processing: quality filter → registration → stacking in a worker thread
- AI mode: dataset analysis + workflow suggestion via AstroStackAgent
"""

from __future__ import annotations

# Fix CUDA compilation issues with non-ASCII paths (e.g., Vietnamese characters)
# Set temp/cache directories to ASCII-only paths BEFORE any imports
import os
import tempfile
from pathlib import Path

# Pin OpenBLAS to a single thread before any numpy load (registration and
# stacking here are memory-bandwidth-bound; see cli.py).  The stack frame
# runs on a worker thread inside this process, so the pin must happen at
# import time to take effect.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Cap Numba prange oversubscription (4 registration workers x N threads) —
# same min(8, cores-1) cap as cli.py, before any astrostack import.
os.environ.setdefault(
    "NUMBA_NUM_THREADS", str(min(8, max(1, (os.cpu_count() or 2) - 1)))
)

# Force CUDA/CuPy to use ASCII-only temp paths
_cache_dir = Path(os.environ.get('LOCALAPPDATA', tempfile.gettempdir())) / 'AstroStack_cuda_cache'
_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ['CUPY_CACHE_DIR'] = str(_cache_dir / 'cupy')
os.environ['CUDA_CACHE_PATH'] = str(_cache_dir / 'cuda')

# Set nvcc temp files to ASCII path
nvcc_tmp = _cache_dir / 'nvcc_tmp'
nvcc_tmp.mkdir(exist_ok=True)
os.environ['TMP'] = str(nvcc_tmp)
os.environ['TEMP'] = str(nvcc_tmp)
os.environ['TMPDIR'] = str(nvcc_tmp)

import logging
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, List, Tuple

import numpy as np
from astropy.io import fits
from astropy.visualization import ZScaleInterval

from PySide6.QtCore import (
    QObject, Qt, QThread, Signal, Slot, QSize, QPointF, QRectF, QTimer,
)
from PySide6.QtGui import (
    QAction, QImage, QKeySequence, QPainter, QPixmap, QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDockWidget, QFileDialog,
    QFormLayout, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSplitter, QStatusBar,
    QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget,
    QTabWidget,
    QDoubleSpinBox, QSpinBox, QGroupBox, QSizePolicy,
)

try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    logger.warning("Matplotlib not available - histogram disabled")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FITS → QImage helpers
# ---------------------------------------------------------------------------

# The Qt-free FITS-to-display helpers live in astrostack.preview so they are
# unit-testable headless (no PySide6); re-exported here for the GUI call sites
# (and gui/post_worker.py) that import them from this module.
from astrostack.preview import _fits_to_display_array, _load_fits_preview  # noqa: E402,F401



def _array_to_qimage(array: np.ndarray) -> QImage:
    """Convert uint8 array to QImage."""
    array = np.ascontiguousarray(array)
    if array.ndim == 2:
        h, w = array.shape
        img = QImage(array.data, w, h, w, QImage.Format.Format_Grayscale8)
        return img.copy()
    h, w, c = array.shape
    img = QImage(array.data, w, h, w * c, QImage.Format.Format_RGB888)
    return img.copy()


# ---------------------------------------------------------------------------
# Image viewer with zoom & pan
# ---------------------------------------------------------------------------

class ImageView(QGraphicsView):
    """Graphics view for FITS preview with wheel zoom and drag pan."""

    annotationRequested = Signal(float, float)  # scene (x, y) of a click
    starSizeRequested = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._overlay_items: list = []
        self._annotation_enabled = False
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self._zoom = 1.0
        self._wallpaper = self._load_wallpaper()

    @staticmethod
    def _load_wallpaper() -> Optional["QPixmap"]:
        """App wallpaper shown in the empty preview canvas (user's choice)."""
        from pathlib import Path as _Path

        wp = _Path(__file__).parent / "assets" / "wallpaper.jpg"
        if not wp.exists():
            return None
        pm = QPixmap(str(wp))
        if pm.isNull():
            return None
        return pm

    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        # Empty state: show the wallpaper in the preview canvas.  Once a
        # FITS is loaded the image takes over and the background stays black.
        if self._pixmap_item is None and self._wallpaper is not None:
            vw = min(rect.width(), self.viewport().width())
            vh = min(rect.height(), self.viewport().height())
            scaled = self._wallpaper.scaled(
                int(vw * 0.92), int(vh * 0.92),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setOpacity(0.9)
            painter.drawPixmap(
                int(rect.center().x() - scaled.width() / 2),
                int(rect.center().y() - scaled.height() / 2),
                scaled,
            )

    def setAnnotationEnabled(self, enabled: bool):
        self._annotation_enabled = bool(enabled)

    def setStarSizeEnabled(self, enabled: bool):
        self._star_size_enabled = bool(enabled)

    def set_array(self, array: np.ndarray):
        """Display a uint8 array."""
        qimg = _array_to_qimage(array)
        pixmap = QPixmap.fromImage(qimg)
        self._scene.clear()
        self._overlay_items = []
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom = 1.0

    def clear_annotations(self):
        for item in self._overlay_items:
            try:
                self._scene.removeItem(item)
            except Exception:
                pass
        self._overlay_items = []

    def draw_annotations(self, entries: list, img_w: int, img_h: int):
        """Draw catalog circles + labels.

        entries: [{x, y, radius_px|None, label, kind}] in *image pixels*.
        Small objects (stars) get circle + name; large objects (galaxies)
        get name text only, astronomy.net style.
        """
        from PySide6.QtGui import QColor as _QColor, QFont as _QFont, QPen as _QPen

        self.clear_annotations()
        if not self._pixmap_item or not entries:
            return
        pm = self._pixmap_item.pixmap()
        sx = pm.width() / max(img_w, 1)
        sy = pm.height() / max(img_h, 1)
        for entry in entries:
            try:
                x = float(entry["x"]) * sx
                y = float(entry["y"]) * sy
                label = str(entry.get("label", ""))
                kind = str(entry.get("kind", ""))
                radius = entry.get("radius_px")
            except Exception:
                continue
            if radius is not None:
                try:
                    r = float(radius) * (sx + sy) / 2.0
                except Exception:
                    r = 8.0
                r = max(4.0, min(r, 120.0))
                colour = _QColor("#7dd3a8") if kind != "star" else _QColor("#8ab8ff")
                ellipse = self._scene.addEllipse(
                    x - r, y - r, 2 * r, 2 * r,
                    _QPen(colour, 1.2),
                )
                self._overlay_items.append(ellipse)
            text = self._scene.addText(label, _QFont("Segoe UI", 8))
            text.setDefaultTextColor(_QColor("#e8eef4"))
            text.setPos(x + 6, y - 18)
            text.setZValue(10)
            self._overlay_items.append(text)

    def mousePressEvent(self, event):
        if getattr(self, "_star_size_enabled", False) and event.button() == Qt.MouseButton.LeftButton:
            pos = self.mapToScene(event.position().toPoint())
            self.starSizeRequested.emit(float(pos.x()), float(pos.y()))
            return
        if self._annotation_enabled and event.button() == Qt.MouseButton.LeftButton:
            pos = self.mapToScene(event.position().toPoint())
            self.annotationRequested.emit(float(pos.x()), float(pos.y()))
            return
        super().mousePressEvent(event)

    def clear(self):
        self._scene.clear()
        self._pixmap_item = None

    def wheelEvent(self, event: QWheelEvent):
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)
        self._zoom *= factor

    def reset_zoom(self):
        if self._pixmap_item is not None:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._zoom = 1.0


# ---------------------------------------------------------------------------
# Worker threads
# ---------------------------------------------------------------------------

class QualityWorker(QThread):
    """Background thread: compute quality score for each FITS file."""

    progress = Signal(int, int, str)          # current, total, filename
    row_ready = Signal(int, dict)             # row index, quality dict
    finished_ok = Signal()
    failed = Signal(str)

    def __init__(self, files: List[Path], use_gpu: bool = True, parent=None):
        super().__init__(parent)
        self._files = files
        self._use_gpu = use_gpu

    def run(self):
        try:
            from astrostack.integration.pipeline import iter_assess_files

            def on_progress(done, total, name):
                self.progress.emit(done, total, name)

            count_ok = 0
            count_err = 0
            for i, path, q in iter_assess_files(
                self._files, use_gpu=self._use_gpu, progress_callback=on_progress
            ):
                if self.isInterruptionRequested():
                    break
                q = dict(q)
                q["filename"] = path.name
                if "error" in q:
                    count_err += 1
                else:
                    count_ok += 1
                self.row_ready.emit(i, q)
            logger.info(f"Quality done: {count_ok} ok, {count_err} errors")
            self.finished_ok.emit()
        except Exception:
            self.failed.emit(traceback.format_exc())


class ProcessWorker(QThread):
    """Background thread: stack through the pilot (card 60 / AP-4 M3c).

    One brain, one pipe: plan → gated engine (``pilot.run``) → file-level
    post-stack services.  ``IntegratedPipeline`` is NOT reachable from here —
    a pilot failure emits ``failed`` and never re-runs the RAM path (card 51
    §5 risk "two sources of truth").  Panel controls the pilot cannot
    express are refused loudly (card 51's rule), never silently dropped.
    """

    progress = Signal(str, float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        files: List[Path],
        output: Path,
        mode: str,
        quality_threshold: float,
        stacking_method: str,
        registration_method: str,
        cfa_pattern: Optional[str] = None,
        export_format: str = "jpg",
        use_drizzle: bool = False,
        use_gpu: bool = True,
        warm_fraction: float = 0.4,
        cfa_split: bool = False,
        narrowband_palette: Optional[str] = None,
        catalog_assisted_registration: bool = False,
        auto_finish: bool = True,
        finish_denoiser: str = "auto",
        nafnet_starless: bool = False,
        export_starless: bool = False,
        spatial_deconv: bool = False,
        pinned: Optional[set] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._files = files
        self._output = output
        self._mode = mode
        self._quality_threshold = quality_threshold
        self._stacking_method = stacking_method
        self._registration_method = registration_method
        self._cfa_pattern = cfa_pattern
        self._export_format = export_format
        self._use_drizzle = use_drizzle
        self._use_gpu = use_gpu
        self._warm_fraction = warm_fraction
        self._cfa_split = cfa_split
        self._narrowband_palette = narrowband_palette
        self._catalog_assisted_registration = catalog_assisted_registration
        self._auto_finish = auto_finish
        self._finish_denoiser = finish_denoiser
        self._nafnet_starless = bool(nafnet_starless)
        self._export_starless = bool(export_starless)
        self._spatial_deconv = bool(spatial_deconv)
        self._pinned = set(pinned or ())

    def run(self):
        try:
            from astrostack.ai.agent import recommend_config
            from astrostack.integration.services import ServiceOptions
            from astrostack.pilot.plan import PANEL_PINS, route_user_choices
            from astrostack.pilot.run import (
                analyze as pilot_analyze,
                resolve_calibration_groups,
                run as pilot_run,
            )

            # Card 51's rule at the GUI door (card 60 §3): anything the
            # pilot/services path cannot express is refused loudly here —
            # never silently served by the old RAM path.
            if self._cfa_pattern:
                raise RuntimeError(
                    "CFA pattern override is not routable through the pilot "
                    "door yet (the Plan has no cfa-pattern decision field, "
                    "card 60 §3). Set BAYERPAT in the FITS headers, or use "
                    "'astrostack stack --cfa-pattern' on the manual CLI."
                )
            if self._catalog_assisted_registration:
                raise RuntimeError(
                    "Catalog-assisted registration is a RAM-path feature "
                    "with no pilot form yet (card 60 §3). Disable the "
                    "checkbox to stack through the pilot."
                )

            def cb(msg, frac):
                if self.isInterruptionRequested():
                    raise InterruptedError("Processing stopped by user")
                try:
                    self.progress.emit(str(msg), float(frac))
                    logger.debug(f"Progress: {msg} ({frac*100:.1f}%)")
                except Exception as e:
                    logger.warning(f"Progress callback error: {e}")

            logger.info(f"Starting pilot run with {len(self._files)} files")
            calibration = self._discover_calibration(self._files)
            if calibration:
                summary = ", ".join(
                    f"{kind}: {len(paths)} frame(s)"
                    for kind, paths in calibration.items()
                )
                logger.info(f"Calibration frames found — {summary}")
                self.progress.emit(f"Calibration: {summary}", 0.01)
                calib, calib_skipped = resolve_calibration_groups(
                    calibration, Path(self._output).parent
                )
                if calib_skipped:
                    calib = dict(calib)
                    calib["calib_skipped"] = calib_skipped
                    for _sk in calib_skipped:
                        if _sk.get("kind") == "dark":
                            logger.warning(
                                "Raw dark group has %s (< 3 minimum) — proceeding stack-without-dark",
                                _sk.get("path"),
                            )
                            self.progress.emit(
                                "Dark group < 3 frames — stack-without-dark", 0.01
                            )
            else:
                logger.info(
                    "No bias/dark/flat frames found — stacking WITHOUT "
                    "calibration (expect hot pixels and gradient)."
                )
                self.progress.emit(
                    "No bias/dark/flat found — stacking uncalibrated", 0.01
                )
                calib = {}

            # User-chosen controls ride the single panel→plan map
            # (pilot.plan.PANEL_PINS / route_user_choices, card 60 §2).
            choices = {
                "stacking": self._stacking_method,
                "registration": self._registration_method,
                "quality_threshold": float(self._quality_threshold),
                "drizzle": bool(self._use_drizzle),
                "warm_fraction": float(self._warm_fraction),
                "cfa_split": bool(self._cfa_split),
            }
            if not self._use_gpu:
                choices["device"] = "cpu"
            pinned_keys = {
                key for key in self._pinned
                if key in PANEL_PINS or key == "mode"
            }
            analysis = pilot_analyze(self._files)
            # Only apply _MODE_DEFAULTS when the user explicitly pinned "mode";
            # an AI-suggested mode label ("best"/"fast") must not clobber
            # recommend_config's dataset-calibrated quality_threshold with 70/30.
            explicit_mode = self._mode if "mode" in pinned_keys else None
            recommendation, plan_pins = route_user_choices(
                recommend_config(analysis), choices, pinned_keys,
                mode=explicit_mode,
            )
            palette = (
                self._narrowband_palette
                if self._narrowband_palette in ("SHO", "HOO", "FORAXX")
                else None
            )
            _naf_pin = ("nafnet_starless" in self._pinned) or bool(self._nafnet_starless)
            _sp_pin = ("spatial_deconv" in self._pinned) or bool(self._spatial_deconv)
            services = ServiceOptions(
                palette=palette,
                auto_finish=bool(self._auto_finish),
                finish_denoiser=str(self._finish_denoiser or "auto"),
                export_format=str(self._export_format or "jpg"),
                nafnet_starless=bool(self._nafnet_starless),
                export_starless=bool(self._export_starless),
                nafnet_use_gpu=bool(self._use_gpu),
                scene_regime_auto=not _naf_pin,
                nafnet_starless_pinned=_naf_pin,
                spatial_deconv=bool(self._spatial_deconv),
                spatial_deconv_pinned=_sp_pin,
                spatial_deconv_use_gpu=bool(self._use_gpu),
            )
            result = pilot_run(
                self._files, self._output,
                analysis=analysis,
                recommendation=recommendation,
                pinned=plan_pins,
                calib=calib,
                services=services,
                overwrite=True,
                progress_callback=cb,
            )
            logger.info(f"Pilot run complete: {result.frames_kept} kept")
            self.finished_ok.emit(SimpleNamespace(
                processed_count=result.frames_kept,
                rejected_count=max(0, result.n_frames - result.frames_kept)
                + (len(result.quality_gate["dropped"])
                   if result.quality_gate else 0),
                processing_time=result.seconds,
                warnings=[],
                run_result=result,
                plan_path=result.audit,
                summary=result.summary(),
            ))
        except Exception as e:
            logger.exception("Pipeline failed")
            self.failed.emit(traceback.format_exc())

    @staticmethod
    def _discover_calibration(files) -> dict:
        """Find bias/dark/flat frames the Siril way: sibling subfolders whose
        name says bias/offset, dark, or flat (e.g. ``<dir>/darks/*.fit``).

        Returns ``{"bias": [...], "dark": [...], "flat": [...]}`` with only
        the non-empty kinds; empty dict when nothing is found.
        """
        kinds = {
            "bias": ("bias", "offset"),
            "dark": ("dark",),
            "flat": ("flat",),
        }
        result: dict = {"bias": [], "dark": [], "flat": []}
        seen = set()
        parents = {f.parent for f in files}
        for parent in parents:
            try:
                subs = [p for p in parent.iterdir() if p.is_dir()]
            except OSError:
                continue
            for sub in subs:
                name = sub.name.lower()
                for kind, keys in kinds.items():
                    if any(key in name for key in keys):
                        frames = sorted(
                            list(sub.glob("*.fit")) + list(sub.glob("*.fits"))
                        )
                        for path in frames:
                            key = (kind, str(path).lower())
                            if key not in seen:
                                seen.add(key)
                                result[kind].append(path)
        return {kind: paths for kind, paths in result.items() if paths}


class AIEnhanceWorker(QThread):
    """Background thread: run the 1-Click AI Auto-Optimize macro pipeline
    on the stacked linear master (crop → ABE → photometric calibration →
    smart stretch → optional RL deconv).  Non-destructive: writes
    ``<stem>_AI_optimized.fits`` next to the input."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, input_path: Path, params: Optional[dict] = None, parent=None):
        super().__init__(parent)
        self._input_path = Path(input_path)
        # Keyword overrides for auto_optimize (empty = module defaults).
        # Kept as ``self.params`` so the main window can read back exactly
        # what was used for this run.
        self.params = dict(params or {})

    def run(self):
        try:
            from astrostack.auto_optimize import auto_optimize

            result = auto_optimize(
                self._input_path, self._input_path.parent, **self.params
            )
            self.finished_ok.emit(Path(result["output_path"]))
        except Exception as exc:
            self.failed.emit(str(exc))


class OnnxDenoiseWorker(QThread):
    """Background thread: run the ONNX Noise2Astro denoiser on a stacked
    FITS — the same backend as the pipeline finish chain (luma-only N2V
    keeps chroma intact).  Writes ``<stem>_denoised.fits`` next to the
    input; the input file is never modified."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, input_path: Path, parent=None):
        super().__init__(parent)
        self._input_path = Path(input_path)

    def run(self):
        try:
            from astropy.io import fits as _fits
            from astrostack.ai.onnx_denoise import try_create_denoiser

            denoiser = try_create_denoiser()
            if denoiser is None:
                raise RuntimeError(
                    "Không tìm thấy model ONNX (N2V). Đặt model trong "
                    "~/.astrostack/models hoặc biến ASTROSTACK_DENOISE_MODEL."
                )
            with _fits.open(self._input_path, mode="readonly", memmap=False) as hdul:
                data = np.asarray(hdul[0].data, dtype=np.float32)
                header = hdul[0].header.copy()
            channels_first = (
                data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3
            )
            work = np.moveaxis(data, 0, -1) if channels_first else data
            if work.ndim != 3 or work.shape[2] != 3:
                raise ValueError("AI denoise needs an RGB image (H, W, 3)")
            # Mirror the finish chain: sidecar contract + luma-only N2V.
            from astrostack.ai.onnx_denoise import normalisation_from_sidecar

            norm, value = normalisation_from_sidecar(denoiser.model_path)
            if norm == "sigma":
                out = denoiser.denoise_tiled(
                    work, tile=512, overlap=32, sigma=value, mode="luma",
                )
            else:
                out = denoiser.denoise_tiled(
                    work, tile=512, overlap=32, scale=value, mode="luma",
                )
            out = np.asarray(out, dtype=np.float32)
            if channels_first:
                out = np.moveaxis(out, -1, 0)
            out_path = self._input_path.with_name(
                f"{self._input_path.stem}_denoised.fits"
            )
            hdu = _fits.PrimaryHDU(data=out, header=header)
            hdu.header["AIDENOISE"] = ("ONNX-N2V", "AI denoise (ONNX)")
            hdu.writeto(out_path, overwrite=True)
            self.finished_ok.emit(out_path)
        except Exception as exc:
            self.failed.emit(str(exc))


class AutoConfigWorker(QThread):
    """Run the local AI analyzer + recommend_config off the UI thread."""

    done = Signal(dict)

    def __init__(self, directory: Path, parent=None):
        super().__init__(parent)
        self._directory = Path(directory)

    def run(self):
        try:
            from astrostack.ai.agent import ImageAnalyzer, recommend_config

            analysis = ImageAnalyzer().analyze_dataset(self._directory)
            rec = recommend_config(analysis)
            rec["analysis"] = {
                key: analysis.get(key)
                for key in (
                    "n_files", "n_lights", "has_bias", "has_dark", "has_flat",
                    "mean_quality", "median_snr", "median_fwhm",
                    "mean_star_count",
                )
            }
            self.done.emit(rec)
        except Exception:
            logger.exception("AI auto-config failed")
            self.done.emit({"error": "AI auto-config failed — xem Log."})


# ---------------------------------------------------------------------------
# Dock panels
# ---------------------------------------------------------------------------

class FilePanel(QWidget):
    """File browser panel listing FITS files with quality score column."""

    directory_loaded = Signal(list)
    file_selected = Signal(Path)
    quality_requested = Signal()

    COLUMNS = ["Filename", "Type", "Score", "FWHM", "SNR", "Stars", "Status"]

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        btn_row = QHBoxLayout()
        self.browse_btn = QPushButton("Open folder…")
        self.browse_btn.clicked.connect(self._browse)
        btn_row.addWidget(self.browse_btn)

        self.quality_btn = QPushButton("Assess quality")
        self.quality_btn.clicked.connect(self.quality_requested)
        btn_row.addWidget(self.quality_btn)
        layout.addLayout(btn_row)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_selection)
        layout.addWidget(self.table)

        self.files: List[Path] = []
        self.current_dir: Optional[Path] = None

    def _browse(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select FITS Directory")
        if dir_path:
            self.load_directory(Path(dir_path))

    def load_directory(self, path: Path):
        self.current_dir = path
        from astrostack.fits_io import find_fits_files

        self.files = find_fits_files(path)
        self.table.setRowCount(len(self.files))
        for i, f in enumerate(self.files):
            self.table.setItem(i, 0, QTableWidgetItem(f.name))
            self.table.setItem(i, 1, QTableWidgetItem("light"))
            self.table.setItem(i, 6, QTableWidgetItem("pending"))
        self.directory_loaded.emit(self.files)

    def load_files(self, files: List[Path]):
        """Load an explicit list of files (e.g. only lights)."""
        self.files = list(files)
        self.table.setRowCount(len(self.files))
        for i, f in enumerate(self.files):
            self.table.setItem(i, 0, QTableWidgetItem(f.name))
            self.table.setItem(i, 1, QTableWidgetItem("light"))
            self.table.setItem(i, 6, QTableWidgetItem("pending"))
        self.directory_loaded.emit(self.files)

    def set_quality(self, row: int, q: dict):
        if row >= self.table.rowCount():
            logger.warning(f"Row {row} out of range (table has {self.table.rowCount()} rows)")
            return

        if "error" in q:
            # Extract short error message for display
            err_full = str(q["error"])
            # Get last line if multiline error (usually most specific)
            err_lines = err_full.strip().split('\n')
            err_short = err_lines[-1][:50] if err_lines else "Error"

            item = QTableWidgetItem(f"⚠ {err_short}")
            item.setToolTip(err_full)  # Full error on hover
            item.setForeground(Qt.GlobalColor.red)
            self.table.setItem(row, 6, item)
            # Clear other columns for error rows
            for col in [2, 3, 4, 5]:
                self.table.setItem(row, col, QTableWidgetItem("—"))
            logger.error(f"Row {row} ({q.get('filename', '?')}): {err_full}")
            return

        # Set quality metrics
        score_item = QTableWidgetItem(f"{q.get('score', 0):.1f}")
        fwhm_item = QTableWidgetItem(f"{q.get('fwhm', 0):.2f}")
        snr_item = QTableWidgetItem(f"{q.get('snr', 0):.1f}")
        stars_item = QTableWidgetItem(str(q.get('star_count', 0)))
        status_item = QTableWidgetItem("✓")
        status_item.setForeground(Qt.GlobalColor.green)

        self.table.setItem(row, 2, score_item)
        self.table.setItem(row, 3, fwhm_item)
        self.table.setItem(row, 4, snr_item)
        self.table.setItem(row, 5, stars_item)
        self.table.setItem(row, 6, status_item)

    def selected_file(self) -> Optional[Path]:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            idx = rows[0].row()
            if 0 <= idx < len(self.files):
                return self.files[idx]
        return None

    def _on_selection(self):
        f = self.selected_file()
        if f:
            self.file_selected.emit(f)


class OpticsQAWorker(QThread):
    """ASIFitView-style optics QA off the UI thread (star detection on an
    8 MP plane takes seconds)."""

    done = Signal(dict, str)  # result dict, aberration-map png path
    failed = Signal(str)

    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self._path = Path(path)

    def run(self):
        try:
            from astropy.io import fits as _fits

            d = np.asarray(_fits.getdata(self._path), dtype=np.float32)
            if d.ndim == 3 and d.shape[0] == 3:
                rgb = np.moveaxis(d, 0, -1)
            elif d.ndim == 3 and d.shape[-1] == 3:
                rgb = d
            elif d.ndim == 2:
                rgb = d[..., None]
            else:
                raise ValueError(f"Unexpected shape {d.shape}")
            green = np.nan_to_num(rgb[..., min(1, rgb.shape[2] - 1)])
            from astrostack.quality.optics_qa import (
                analyze_optics_qa, render_aberration_map,
            )

            res = analyze_optics_qa(green, include_rows=True)
            rows = res.pop("rows", [])
            png = str(self._path.with_name(
                self._path.stem + "_aberration_map.png"))
            if rows:
                render_aberration_map(green, rows, png)
            else:
                png = ""
            self.done.emit(res, png)
        except Exception as exc:
            self.failed.emit(str(exc))


class OpticsQAPanel(QWidget):
    """Tilt / aberration / star-shape QA of the current stack
    (ASIFitView-style: 3x3 zones, tilt plane fit, coma, streaks)."""

    analyze_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.info = QLabel(
            "Phân tích quang học của stack đang mở: tilt (mặt phẳng FWHM), "
            "coma, độ tròn sao, streak. Chọn file FITS trong File panel rồi "
            "bấm Analyze."
        )
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        self.run_btn = QPushButton("🔍  Analyze optics")
        self.run_btn.clicked.connect(self.analyze_requested.emit)
        layout.addWidget(self.run_btn)

        self.verdict = QLabel("Chưa phân tích.")
        self.verdict.setWordWrap(True)
        self.verdict.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.verdict.setStyleSheet("font-family: Consolas, monospace;")
        layout.addWidget(self.verdict)

        self.map_label = QLabel()
        self.map_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.map_label)
        layout.addStretch(1)

        self._worker = None

    @Slot(Path)
    def run(self, path: Path):
        if self._worker is not None and self._worker.isRunning():
            return
        self.run_btn.setEnabled(False)
        self.verdict.setText("Đang phân tích (detect + fit ellipse)...")
        self._worker = OpticsQAWorker(path)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    @Slot(dict, str)
    def _on_done(self, res: dict, png: str):
        self.run_btn.setEnabled(True)
        self.verdict.setText(res.get("verdict", "(no verdict)"))
        if png and Path(png).exists():
            pm = QPixmap(png)
            pm = pm.scaled(
                340, 460, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self.map_label.setPixmap(pm)
        self._worker = None

    @Slot(str)
    def _on_failed(self, msg: str):
        self.run_btn.setEnabled(True)
        self.verdict.setText(f"Lỗi: {msg}")
        self._worker = None


class PostProcessPanel(QWidget):
    """Post-stack workspace: gradient removal / denoise / export preview.

    Operates ONLY on the stacked result file.  Sliders re-render the preview
    (FITS never touched); the Run button writes the final processed FITS.
    """

    post_requested = Signal(dict)
    preview_requested = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        info = QLabel(
            "Applies to the <b>stacked result</b> only. "
            "Sliders re-render the preview live; Run writes the FITS."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #a0a0a0;")
        layout.addWidget(info)

        form = QFormLayout()

        self.model_combo = QComboBox()
        self.model_combo.addItems(["plane", "quadratic", "auto"])
        self.model_combo.setCurrentText("auto")
        self.model_combo.setToolTip("Background surface: plane (gradient), quadratic (curvature), auto (rank check).")
        form.addRow("BG model:", self.model_combo)

        self.denoise_check = QCheckBox("Denoise (star-masked soft-threshold)")
        self.denoise_check.setToolTip(
            "Opt-in. Default OFF — changes noise statistics downstream stacking assumes."
        )
        form.addRow("Denoise:", self.denoise_check)

        self.denoise_spin = QDoubleSpinBox()
        self.denoise_spin.setRange(0.0, 2.0)
        self.denoise_spin.setValue(0.5)
        self.denoise_spin.setSingleStep(0.1)
        self.denoise_spin.setToolTip("Soft-threshold in units of robust noise sigma.")
        form.addRow("Denoise σ:", self.denoise_spin)

        self.clahe_check = QCheckBox("CLAHE local contrast (preview only)")
        self.clahe_check.setToolTip("Contrast Limited Adaptive Histogram Equalization for inspecting faint dust lanes. Preview only.")
        form.addRow("CLAHE:", self.clahe_check)

        self.clahe_spin = QDoubleSpinBox()
        self.clahe_spin.setRange(1.0, 8.0)
        self.clahe_spin.setValue(2.5)
        self.clahe_spin.setSingleStep(0.5)
        self.clahe_spin.setToolTip("CLAHE clip limit.")
        form.addRow("CLAHE clip:", self.clahe_spin)

        self.colour_combo = QComboBox()
        self.colour_combo.addItems(["none", "star-wb", "PCC (Gaia)"])
        self.colour_combo.setToolTip(
            "Hiệu chuẩn màu sau BE (bước ColorCalibration của Siril): "
            "star-wb = cân bằng trắng theo sao (offline); PCC (Gaia) = "
            "photometric calibration theo danh mục Gaia (tự plate-solve + "
            "WCS offline; internet chỉ cần lần đầu cho mỗi field — sau đó "
            "dùng cache Gaia dày G<18 offline, lỗi thì fallback star-wb)."
        )
        form.addRow("Colour cal:", self.colour_combo)

        layout.addLayout(form)

        self.status_label = QLabel("No stacked result yet — run the pipeline first.")
        self.status_label.setStyleSheet("color: #a0a0a0;")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.setToolTip("Re-render the stacked result with these settings (FITS untouched)")
        self.preview_btn.clicked.connect(self._emit_preview)
        btn_row.addWidget(self.preview_btn)
        self.run_btn = QPushButton("▶  Run post-process")
        self.run_btn.setStyleSheet("font-weight: bold")
        self.run_btn.clicked.connect(self._emit_run)
        btn_row.addWidget(self.run_btn)
        layout.addLayout(btn_row)
        layout.addStretch()

    def set_result(self, path: Path):
        self.status_label.setText(f"Result: {path.name}\nTune sliders, then Run post-process.")

    def current_config(self) -> dict:
        colour = self.colour_combo.currentText()
        return {
            "model": self.model_combo.currentText(),
            "denoise": bool(self.denoise_check.isChecked()),
            "denoise_sigma": float(self.denoise_spin.value()),
            "clahe": bool(self.clahe_check.isChecked()),
            "clahe_clip": float(self.clahe_spin.value()),
            "color_method": (
                "pcc" if colour.startswith("PCC")
                else ("star-wb" if colour == "star-wb" else "none")
            ),
        }

    def _emit_preview(self):
        self.preview_requested.emit(self.current_config())

    def _emit_run(self):
        self.post_requested.emit(self.current_config())


class ProcessingPanel(QWidget):
    """Processing configuration + start/stop controls."""

    process_requested = Signal(dict)
    auto_process_requested = Signal()
    stop_requested = Signal()
    autocfg_requested = Signal()

    def __init__(self, session_doc=None, parent=None):
        super().__init__(parent)
        from astrostack.gui.session_state import (
            DEFAULT_PANEL_CHOICES,
            SessionDocument,
        )

        self.session_doc = (
            session_doc if session_doc is not None else SessionDocument()
        )
        self._syncing_from_doc = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        guide = QLabel(
            "<b>Easy Mode:</b> ① Mở thư mục FITS → ② Bấm "
            "<b>✨ AI Auto Process</b> (mọi tham số tự động tối ưu). "
            "Mở <i>Advanced / Expert</i> bên dưới nếu muốn chỉnh tay."
        )
        guide.setWordWrap(True)
        guide.setStyleSheet("color: #a0a0a0; margin-bottom: 4px;")
        layout.addWidget(guide)

        easy_btn_row = QHBoxLayout()
        self.auto_process_btn = QPushButton("✨ AI Auto Process")
        self.auto_process_btn.setToolTip(
            "Một nút: AI phân tích dataset, chọn cấu hình tương thích, "
            "chạy pipeline và hiển thị kết quả."
        )
        self.auto_process_btn.setStyleSheet("font-weight: bold;")
        self.auto_process_btn.clicked.connect(self.auto_process_requested)
        easy_btn_row.addWidget(self.auto_process_btn, stretch=1)
        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested)
        easy_btn_row.addWidget(self.stop_btn)
        layout.addLayout(easy_btn_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        layout.addWidget(self.progress_bar)
        self.stage_label = QLabel("Idle")
        layout.addWidget(self.stage_label)

        self.estimate_label = QLabel("")
        self.estimate_label.setWordWrap(True)
        self.estimate_label.setStyleSheet("color: #9dc3e6; font-size: 11px;")
        self.estimate_label.setVisible(False)
        layout.addWidget(self.estimate_label)

        self.workflow_text = QTextEdit()
        self.workflow_text.setReadOnly(True)
        self.workflow_text.setPlaceholderText("Suggested workflow & summary appear here…")
        self.workflow_text.setMaximumHeight(160)
        layout.addWidget(self.workflow_text)

        self.expert_toggle_btn = QPushButton("▶ Advanced / Expert")
        self.expert_toggle_btn.setCheckable(True)
        self.expert_toggle_btn.setChecked(self.session_doc.view_mode == "expert")
        self.expert_toggle_btn.setStyleSheet("text-align: left; padding: 4px 6px;")
        self.expert_toggle_btn.toggled.connect(self._on_expert_toggled)
        layout.addWidget(self.expert_toggle_btn)

        self.advanced_box = QWidget()
        adv_layout = QVBoxLayout(self.advanced_box)
        adv_layout.setContentsMargins(4, 4, 4, 4)

        form = QFormLayout()

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["balanced", "fast", "best"])
        form.addRow("Mode:", self.mode_combo)

        self.stack_combo = QComboBox()
        self.stack_combo.addItems(["sigma_clip", "average", "median", "weighted"])
        form.addRow("Stacking:", self.stack_combo)

        self.reg_combo = QComboBox()
        # DFT/phase registration was removed from the backend; only auto and
        # star-based (RANSAC) are offered. Default is "auto" (AP-6/autopilot).
        self.reg_combo.addItems(["auto", "star"])
        self.reg_combo.setCurrentText(str(DEFAULT_PANEL_CHOICES["registration"]))
        form.addRow("Registration:", self.reg_combo)

        self.cfa_combo = QComboBox()
        self.cfa_combo.addItems(["auto", "RGGB", "GRBG", "BGGR", "GBRG"])
        form.addRow("CFA override:", self.cfa_combo)

        self.export_combo = QComboBox()
        self.export_combo.addItems(["jpg", "png", "tiff", "both", "none"])
        form.addRow("Preview export:", self.export_combo)

        self.qthresh_spin = QDoubleSpinBox()
        self.qthresh_spin.setRange(0.0, 100.0)
        self.qthresh_spin.setValue(float(DEFAULT_PANEL_CHOICES["quality_threshold"]))
        self.qthresh_spin.setSingleStep(5.0)
        form.addRow("Quality ≥:", self.qthresh_spin)

        self.warm_spin = QDoubleSpinBox()
        self.warm_spin.setRange(0.0, 1.0)
        self.warm_spin.setValue(float(DEFAULT_PANEL_CHOICES["warm_fraction"]))
        self.warm_spin.setSingleStep(0.05)
        self.warm_spin.setToolTip(
            "Repair hot/warm pixels BEFORE debayer (0 = off, AP-23 default)."
        )
        form.addRow("Warm repair:", self.warm_spin)

        adv_layout.addLayout(form)

        self.gpu_check = QCheckBox("Use NVIDIA GPU (CUDA)")
        self.gpu_check.setChecked(True)
        adv_layout.addWidget(self.gpu_check)

        self.cfa_split_check = QCheckBox("CFA split (narrowband, half-res)")
        self.cfa_split_check.setToolTip(
            "Stack independent R/G/B super-pixel planes instead of debayering: "
            "a hot pixel can never smear into the other two colours. Half "
            "resolution output."
        )
        adv_layout.addWidget(self.cfa_split_check)

        self.catalog_registration_check = QCheckBox(
            "Use Gaia catalog to refine registration"
        )
        self.catalog_registration_check.setToolTip(
            "Chỉ dùng Gaia khi có WCS/cache và đủ sao khớp; nếu không đủ tin cậy "
            "AstroStack tự động quay về star registration trên ảnh."
        )
        adv_layout.addWidget(self.catalog_registration_check)

        self.autofinish_check = QCheckBox("✨ Auto-finish (BE + SCNR + denoise)")
        self.autofinish_check.setChecked(True)
        self.autofinish_check.setToolTip(
            "Tự động hoàn thiện sau khi stack: Background Extraction + cân bằng "
            "nền + SCNR + khử nhiễu, ghi ra <tên>_finish.fits (file gốc giữ "
            "nguyên). Bỏ chọn nếu muốn xử lý tay."
        )
        adv_layout.addWidget(self.autofinish_check)

        self.denoiser_combo = QComboBox()
        self.denoiser_combo.addItems(["Alcyone v10", "Auto (N2V)", "NL-means"])
        self.denoiser_combo.setToolTip(
            "Bộ khử nhiễu của Auto-finish: Alcyone v10 dùng model Alcyone v10.3c "
            "ONNX (đạt 30/30 gate); Auto (N2V) dùng model Noise2Astro tự học; "
            "NL-means chậm hơn nhưng không cần model."
        )
        form.addRow("Denoiser:", self.denoiser_combo)

        self.palette_combo = QComboBox()
        self.palette_combo.addItems(["auto", "SHO", "HOO", "FORAXX", "none"])
        self.palette_combo.setToolTip(
            "Quy ước màu khoa học cho ảnh narrowband (Hubble Palette): "
            "SHO = SII→Đỏ, Ha→Xanh lá, OIII→Xanh dương. auto = AI agent "
            "tự chọn khi CFA split bật; none = không map."
        )
        form.addRow("Palette:", self.palette_combo)

        self.drizzle_check = QCheckBox("Optional 2x Drizzle")
        adv_layout.addWidget(self.drizzle_check)

        self.nafnet_starless_check = QCheckBox("✨ Tách sao NAFNet (Starless AI v3c)")
        self.nafnet_starless_check.setChecked(False)
        self.nafnet_starless_check.setToolTip(
            "Chạy mô hình NAFNet Starless v3c + hoàn nguyên sao (giữ mặc định 1-click khi tắt)."
        )
        adv_layout.addWidget(self.nafnet_starless_check)

        self.export_starless_check = QCheckBox("Xuất kèm ảnh Starless")
        self.export_starless_check.setChecked(False)
        self.export_starless_check.setStyleSheet("margin-left: 18px;")
        adv_layout.addWidget(self.export_starless_check)
        self._sync_starless_export_enabled()

        self.spatial_deconv_check = QCheckBox("Khử chập PSF 4 góc (AP-41)")
        self.spatial_deconv_check.setChecked(False)
        self.spatial_deconv_check.setToolTip(
            "Gọt tròn sao 4 góc và phục hồi chi tiết theo bản đồ PSF không gian Poly2+Ridge "
            "(khi không tích pin tay, AP-40 Autopilot sẽ tự định tuyến theo chế độ cảnh)."
        )
        adv_layout.addWidget(self.spatial_deconv_check)

        self.ai_check = QCheckBox("AI workflow suggestion")
        self.ai_check.setToolTip(
            "Before Process: run the local AI agent and show the suggested workflow."
        )
        adv_layout.addWidget(self.ai_check)

        exp_btn_row = QHBoxLayout()
        self.autocfg_btn = QPushButton("⚡ AI Auto-config")
        self.autocfg_btn.setToolTip(
            "Phân tích dataset (frame types, SNR, số sao, filter narrowband) "
            "và điền tham số gợi ý vào panel."
        )
        self.autocfg_btn.clicked.connect(self.autocfg_requested)
        exp_btn_row.addWidget(self.autocfg_btn)

        self.run_btn = QPushButton("▶  Process (Expert)")
        self.run_btn.setStyleSheet("font-weight: bold")
        self.run_btn.clicked.connect(self._emit_run)
        exp_btn_row.addWidget(self.run_btn)
        adv_layout.addLayout(exp_btn_row)

        self.advanced_box.setVisible(self.session_doc.view_mode == "expert")
        layout.addWidget(self.advanced_box)
        layout.addStretch()

        self._panel_defaults = dict(DEFAULT_PANEL_CHOICES)
        self._apply_session_doc()
        self._wire_session_doc_signals()

    def _collect(self) -> dict:
        """Current processing-panel values."""
        return {
            "mode": self.mode_combo.currentText(),
            "stacking": self.stack_combo.currentText(),
            "registration": self.reg_combo.currentText(),
            "cfa_pattern": (
                None if self.cfa_combo.currentText() == "auto"
                else self.cfa_combo.currentText()
            ),
            "export": self.export_combo.currentText(),
            "drizzle": self.drizzle_check.isChecked(),
            "quality_threshold": self.qthresh_spin.value(),
            "warm_fraction": self.warm_spin.value(),
            "cfa_split": self.cfa_split_check.isChecked(),
            "catalog_assisted_registration": (
                self.catalog_registration_check.isChecked()
            ),
            "auto_finish": self.autofinish_check.isChecked(),
            "finish_denoiser": (
                "alcyone" if self.denoiser_combo.currentText().startswith("Alcyone")
                else ("auto" if self.denoiser_combo.currentText().startswith("Auto") else "nlmeans")
            ),
            "palette": self.palette_combo.currentText(),
            "use_gpu": self.gpu_check.isChecked(),
            "nafnet_starless": self.nafnet_starless_check.isChecked(),
            "export_starless": self.export_starless_check.isChecked(),
            "spatial_deconv": self.spatial_deconv_check.isChecked(),
        }

    def _on_expert_toggled(self, checked: bool):
        mode = "expert" if checked else "easy"
        self.session_doc.set_view_mode(mode)
        self.advanced_box.setVisible(checked)
        self.expert_toggle_btn.setText(
            "▼ Advanced / Expert (hide)" if checked else "▶ Advanced / Expert"
        )

    def set_view_mode(self, mode: str):
        self.session_doc.set_view_mode(mode)
        is_expert = mode == "expert"
        with _signals_blocked(self.expert_toggle_btn):
            self.expert_toggle_btn.setChecked(is_expert)
        self.advanced_box.setVisible(is_expert)
        self.expert_toggle_btn.setText(
            "▼ Advanced / Expert (hide)" if is_expert else "▶ Advanced / Expert"
        )

    def _apply_session_doc(self):
        c = self.session_doc.choices
        self._syncing_from_doc = True
        try:
            self.mode_combo.setCurrentText(str(c["mode"]))
            self.stack_combo.setCurrentText(str(c["stacking"]))
            self.reg_combo.setCurrentText(str(c["registration"]))
            self.cfa_combo.setCurrentText(
                "auto" if c["cfa_pattern"] is None else str(c["cfa_pattern"])
            )
            self.export_combo.setCurrentText(str(c["export"]))
            self.qthresh_spin.setValue(float(c["quality_threshold"]))
            self.warm_spin.setValue(float(c["warm_fraction"]))
            self.gpu_check.setChecked(bool(c["use_gpu"]))
            self.cfa_split_check.setChecked(bool(c["cfa_split"]))
            self.catalog_registration_check.setChecked(
                bool(c["catalog_assisted_registration"])
            )
            self.autofinish_check.setChecked(bool(c["auto_finish"]))
            self.denoiser_combo.setCurrentText(
                "Alcyone v10" if c["finish_denoiser"] == "alcyone"
                else ("Auto (N2V)" if c["finish_denoiser"] == "auto" else "NL-means")
            )
            self.palette_combo.setCurrentText(str(c["palette"]))
            self.drizzle_check.setChecked(bool(c["drizzle"]))
            self.nafnet_starless_check.setChecked(bool(c.get("nafnet_starless", False)))
            self.export_starless_check.setChecked(bool(c.get("export_starless", False)))
            self.spatial_deconv_check.setChecked(bool(c.get("spatial_deconv", False)))
            self._sync_starless_export_enabled()
        finally:
            self._syncing_from_doc = False

    def _sync_starless_export_enabled(self) -> None:
        enabled = bool(self.nafnet_starless_check.isChecked())
        self.export_starless_check.setEnabled(enabled)
        if enabled:
            self.export_starless_check.setToolTip(
                "Lưu thêm file *_starless theo đúng định dạng xuất đã chọn."
            )
        else:
            self.export_starless_check.setToolTip(
                "Cần bật chế độ Tách sao NAFNet (Starless AI v3c) để xuất kèm lớp Starless."
            )

    def _on_nafnet_starless_toggled(self, checked: bool) -> None:
        self._sync_starless_export_enabled()
        self._on_control_changed("nafnet_starless", bool(checked))

    def _on_control_changed(self, key: str, value):
        if self._syncing_from_doc:
            return
        from astrostack.gui.session_state import DEFAULT_PANEL_CHOICES

        is_pin = value != DEFAULT_PANEL_CHOICES.get(key)
        self.session_doc.set_choice(key, value, pin=is_pin)

    def _wire_session_doc_signals(self):
        self.mode_combo.currentTextChanged.connect(
            lambda v: self._on_control_changed("mode", v)
        )
        self.stack_combo.currentTextChanged.connect(
            lambda v: self._on_control_changed("stacking", v)
        )
        self.reg_combo.currentTextChanged.connect(
            lambda v: self._on_control_changed("registration", v)
        )
        self.cfa_combo.currentTextChanged.connect(
            lambda v: self._on_control_changed(
                "cfa_pattern", None if v == "auto" else v
            )
        )
        self.export_combo.currentTextChanged.connect(
            lambda v: self._on_control_changed("export", v)
        )
        self.qthresh_spin.valueChanged.connect(
            lambda v: self._on_control_changed("quality_threshold", float(v))
        )
        self.warm_spin.valueChanged.connect(
            lambda v: self._on_control_changed("warm_fraction", float(v))
        )
        self.gpu_check.toggled.connect(
            lambda v: self._on_control_changed("use_gpu", bool(v))
        )
        self.cfa_split_check.toggled.connect(
            lambda v: self._on_control_changed("cfa_split", bool(v))
        )
        self.catalog_registration_check.toggled.connect(
            lambda v: self._on_control_changed(
                "catalog_assisted_registration", bool(v)
            )
        )
        self.autofinish_check.toggled.connect(
            lambda v: self._on_control_changed("auto_finish", bool(v))
        )
        self.denoiser_combo.currentTextChanged.connect(
            lambda v: self._on_control_changed(
                "finish_denoiser",
                "alcyone" if v.startswith("Alcyone") else ("auto" if v.startswith("Auto") else "nlmeans"),
            )
        )
        self.palette_combo.currentTextChanged.connect(
            lambda v: self._on_control_changed("palette", v)
        )
        self.drizzle_check.toggled.connect(
            lambda v: self._on_control_changed("drizzle", bool(v))
        )
        self.nafnet_starless_check.toggled.connect(self._on_nafnet_starless_toggled)
        self.export_starless_check.toggled.connect(
            lambda v: self._on_control_changed("export_starless", bool(v))
        )
        self.spatial_deconv_check.toggled.connect(
            lambda v: self._on_control_changed("spatial_deconv", bool(v))
        )

    def _emit_run(self):
        # Controls the user changed from their defaults are pinned in
        # SessionDocument: the AI agent will never override them.
        current = self._collect()
        self.session_doc.sync_choices(current, baseline=self._panel_defaults)
        self.process_requested.emit({
            **current,
            "use_ai": self.ai_check.isChecked(),
            "pinned": sorted(self.session_doc.pinned),
        })

    def set_running(self, running: bool):
        self.run_btn.setEnabled(not running)
        self.auto_process_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

    def set_progress(self, stage: str, fraction: float):
        self.stage_label.setText(stage)
        self.progress_bar.setValue(int(fraction * 100))


from contextlib import contextmanager


@contextmanager
def _signals_blocked(*widgets):
    """Block Qt signals for a batch widget update (reset button)."""
    for widget in widgets:
        try:
            widget.blockSignals(True)
        except Exception:
            pass
    try:
        yield
    finally:
        for widget in widgets:
            try:
                widget.blockSignals(False)
            except Exception:
                pass


class PreviewPanel(QWidget):
    """Preview panel: FITS display + stretch controls."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.view = ImageView()
        layout.addWidget(self.view, stretch=1)

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(180)
        self._render_timer.timeout.connect(self._debounced_render)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Stretch:"))
        self.stretch_combo = QComboBox()
        from astrostack.preview import (
            DEFAULT_MANUAL_HI_PCT,
            DEFAULT_MANUAL_LO_PCT,
            DEFAULT_STRETCH,
        )

        self.stretch_combo.addItems(["auto", "auto_ghs", "native", "manual", "linear", "ghs"])
        self.stretch_combo.setCurrentText(DEFAULT_STRETCH)
        self.stretch_combo.setToolTip(
            "auto: ASIFitsView quick stretch; auto_ghs: AutoGHS3 (matches exported JPG/PNG 1:1)"
        )
        self.stretch_combo.currentTextChanged.connect(self._stretch_changed)
        controls.addWidget(self.stretch_combo)
        self.mono_check = QCheckBox("Mono")
        self.mono_check.setToolTip(
            "Grayscale display: run the same chain on the luminance plane "
            "(ASIFitsView Mono branch semantics). Display only."
        )
        self.mono_check.toggled.connect(self._stretch_changed)
        controls.addWidget(self.mono_check)
        self.awb_check = QCheckBox("Auto-WB")
        from astrostack.preview import DEFAULT_AWB

        self.awb_check.setChecked(DEFAULT_AWB)
        self.awb_check.setToolTip(
            "Gray-world auto white balance applied before the auto stretch — "
            "part of ASIFitsView's on-open look (REA: StretchConfig bytes "
            "{01,01,01,01}). Display only, FITS untouched."
        )
        self.awb_check.toggled.connect(self._stretch_changed)
        controls.addWidget(self.awb_check)
        self.manual_lo_spin = QDoubleSpinBox()
        self.manual_lo_spin.setRange(0.0, 100.0)
        self.manual_lo_spin.setDecimals(1)
        self.manual_lo_spin.setSuffix(" %lo")
        self.manual_lo_spin.setValue(DEFAULT_MANUAL_LO_PCT)
        self.manual_lo_spin.setToolTip(
            "Manual window: low percentile mapped to black (linear)."
        )
        self.manual_lo_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.manual_lo_spin)
        self.manual_hi_spin = QDoubleSpinBox()
        self.manual_hi_spin.setRange(0.0, 100.0)
        self.manual_hi_spin.setDecimals(1)
        self.manual_hi_spin.setSuffix(" %hi")
        self.manual_hi_spin.setValue(DEFAULT_MANUAL_HI_PCT)
        self.manual_hi_spin.setToolTip(
            "Manual window: high percentile mapped to white (linear)."
        )
        self.manual_hi_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.manual_hi_spin)

        controls.addWidget(QLabel("q:"))
        self.q_spin = QDoubleSpinBox()
        self.q_spin.setRange(1.0, 20.0)
        self.q_spin.setValue(8.0)
        self.q_spin.setSingleStep(1.0)
        self.q_spin.setToolTip(
            "Softening of the asinh stretch: smaller q = bright cores keep "
            "colour, larger q = faint nebulosity pushed harder."
        )
        self.q_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.q_spin)

        from PySide6.QtWidgets import QSlider
        from PySide6.QtCore import Qt as _Qt

        controls.addWidget(QLabel("GHS D:"))
        from astrostack.preview import DEFAULT_GHS_D

        self.ghs_d_spin = QDoubleSpinBox()
        self.ghs_d_spin.setRange(1.0, 20.0)
        self.ghs_d_spin.setValue(DEFAULT_GHS_D)
        self.ghs_d_spin.setSingleStep(0.5)
        self.ghs_d_spin.setToolTip("GHS stretch strength (higher = harder push on faint nebulosity)")
        self.ghs_d_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.ghs_d_spin)

        self.payne_check = QCheckBox("Payne GHS")
        self.payne_check.setToolTip(
            "Siril PAYNE_NORMAL GHS (b/LP/HP) instead of the legacy "
            "modified-asinh curve.  HP<1 preserves star cores."
        )
        self.payne_check.stateChanged.connect(self._stretch_changed)
        controls.addWidget(self.payne_check)
        self.ghs_b_spin = QDoubleSpinBox()
        self.ghs_b_spin.setRange(0.0, 15.0)
        self.ghs_b_spin.setValue(0.5)
        self.ghs_b_spin.setSingleStep(0.1)
        self.ghs_b_spin.setToolTip("Payne GHS bias b (concentration of contrast around SP)")
        self.ghs_b_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.ghs_b_spin)
        self.ghs_lp_spin = QDoubleSpinBox()
        self.ghs_lp_spin.setRange(0.0, 1.0)
        self.ghs_lp_spin.setValue(0.0)
        self.ghs_lp_spin.setSingleStep(0.01)
        self.ghs_lp_spin.setToolTip("Payne GHS shadow protection LP (linear ramp below it)")
        self.ghs_lp_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.ghs_lp_spin)
        self.ghs_hp_spin = QDoubleSpinBox()
        self.ghs_hp_spin.setRange(0.0, 1.0)
        self.ghs_hp_spin.setValue(1.0)
        self.ghs_hp_spin.setSingleStep(0.01)
        self.ghs_hp_spin.setToolTip(
            "Payne GHS highlight protection HP (linear ramp above it); "
            "<1 prevents star bloat"
        )
        self.ghs_hp_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.ghs_hp_spin)

        controls.addWidget(QLabel("Black:"))
        self.black_slider = QSlider(_Qt.Orientation.Horizontal)
        self.black_slider.setRange(0, 200)  # 0.000 - 0.200
        self.black_slider.setValue(0)
        self.black_slider.setFixedWidth(90)
        self.black_slider.setToolTip("Black point: pin the bottom fraction to black (cuts skyglow floor)")
        self.black_slider.valueChanged.connect(self._black_changed)
        controls.addWidget(self.black_slider)
        self.black_val = QLabel("0.00")
        self.black_val.setMinimumWidth(30)
        controls.addWidget(self.black_val)

        controls.addWidget(QLabel("SCNR:"))
        self.scnr_slider = QSlider(_Qt.Orientation.Horizontal)
        self.scnr_slider.setRange(0, 100)
        self.scnr_slider.setValue(0)
        self.scnr_slider.setFixedWidth(90)
        self.scnr_slider.setToolTip("Green-cast removal: blend G toward min(R,B). Display only, FITS untouched.")
        self.scnr_slider.valueChanged.connect(self._scnr_changed)
        controls.addWidget(self.scnr_slider)
        self.scnr_val = QLabel("0%")
        self.scnr_val.setMinimumWidth(30)
        controls.addWidget(self.scnr_val)

        from PySide6.QtWidgets import QCheckBox as _QCheckBox

        self.starless_check = _QCheckBox("Starless")
        self.starless_check.setToolTip("Attenuate star cores (morphological + inpaint) to inspect faint nebulosity. Display only.")
        self.starless_check.stateChanged.connect(self._stretch_changed)
        controls.addWidget(self.starless_check)
        self.starless_spin = QDoubleSpinBox()
        self.starless_spin.setRange(0.0, 1.0)
        self.starless_spin.setValue(1.0)
        self.starless_spin.setSingleStep(0.1)
        self.starless_spin.setToolTip("Starless blend: 1.0 = full removal, 0 = original stars")
        self.starless_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.starless_spin)

        self.annotate_check = _QCheckBox("Annotate")
        self.annotate_check.setToolTip("Overlay catalog objects (circles + names for small, names only for large). Toggle on/off anytime.")
        self.annotate_check.stateChanged.connect(self._annotation_toggled)
        controls.addWidget(self.annotate_check)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Reset all display sliders to defaults (FITS untouched)")
        self.reset_btn.clicked.connect(self._reset_display)
        controls.addWidget(self.reset_btn)

        controls.addWidget(QLabel("Preview CFA:"))
        self.cfa_combo = QComboBox()
        self.cfa_combo.addItems(["auto", "RGGB", "GRBG", "BGGR", "GBRG"])
        self.cfa_combo.currentTextChanged.connect(self._stretch_changed)
        self.cfa_combo.setToolTip(
            "Bayer pattern for DISPLAYING a raw mosaic FITS only (auto = read "
            "FITS metadata). The pattern used when STACKING is set in the "
            "Processing tab (CFA override)."
        )
        controls.addWidget(self.cfa_combo)

        self.chan_label = QLabel("R:— G:— B:—")
        self.chan_label.setStyleSheet("color: #7dd3a8; padding-left: 8px;")
        self.chan_label.setToolTip(
            "Per-channel data status BEFORE stretch.\n"
            "ok = channel carries signal; zero/no-data = CFA or filter problem.\n"
            "A missing red (dual-band) or blue (LP filter) channel shows here, "
            "it is never guessed or synthesised."
        )
        controls.addWidget(self.chan_label)

        self.fit_btn = QPushButton("Fit")
        self.fit_btn.clicked.connect(lambda: self.view.reset_zoom())
        controls.addWidget(self.fit_btn)
        controls.addStretch()
        # Wrap the toolbar in its own horizontal scroll: without this the
        # row's ~1000px minimum width pins the central widget and stops the
        # side docks from being dragged wider than half the screen.
        controls_widget = QWidget()
        controls_widget.setLayout(controls)
        controls_scroll = QScrollArea()
        controls_scroll.setWidget(controls_widget)
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setFixedHeight(64)
        controls_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        controls_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(controls_scroll)

        self._current_path: Optional[Path] = None
        self._current_array: Optional[np.ndarray] = None

    @staticmethod
    def _is_master_fits(path: Path) -> bool:
        """True for stacked/finished masters so GUI matches JPG/PNG via AutoGHS3."""
        name = Path(path).name.lower()
        if any(tag in name for tag in ("_finish", "_post", "_denoise", "_ai")) or name == "stack.fits":
            return True
        try:
            with fits.open(Path(path), mode="readonly", memmap=False) as hdus:
                hdr = hdus[0].header
                return any(k in hdr for k in ("FINCHAIN", "PREFLAT", "WBMETH", "STACKED", "NFRAMES", "STACKCNT", "DRZSC"))
        except Exception:
            return False

    def show_fits(self, path: Path):
        prev = self._current_path
        self._current_path = path
        if prev != path and self.stretch_combo.currentText() in {"auto", "ghs"} and self._is_master_fits(path):
            with _signals_blocked(self.stretch_combo):
                self.stretch_combo.setCurrentText("auto_ghs")
        self._load_linear_meta()
        self._render()

    def refresh_post_view(self):
        """Re-render the stacked result with the post-process panel settings.

        Display-only: FITS untouched.  Runs background-model subtraction +
        denoise preview on the stacked result, then the normal display
        stretch chain (black point / SCNR / starless / GHS).
        """
        self._render()

    def _display_knobs(self) -> dict:
        """Current preview-chain knob values (reset reads these)."""
        return {
            "stretch": self.stretch_combo.currentText(),
            "asinh_q": float(self.q_spin.value()),
            "ghs_d": float(self.ghs_d_spin.value()),
            "ghs_b": (
                float(self.ghs_b_spin.value())
                if self.payne_check.isChecked() else None
            ),
            "ghs_lp": float(self.ghs_lp_spin.value()),
            "ghs_hp": float(self.ghs_hp_spin.value()),
            "black": float(self.black_slider.value()) / 1000.0,
            "scnr": float(self.scnr_slider.value()) / 100.0,
            "starless": bool(self.starless_check.isChecked()),
            "starless_strength": float(self.starless_spin.value()),
            "mono": bool(self.mono_check.isChecked()),
            "awb": bool(self.awb_check.isChecked()),
            "manual_lo": float(self.manual_lo_spin.value()),
            "manual_hi": float(self.manual_hi_spin.value()),
        }

    def _sync_knob_labels(self):
        self.black_val.setText(f"{self.black_slider.value() / 1000.0:.2f}")
        self.scnr_val.setText(f"{self.scnr_slider.value()}%")

    def _reset_display(self):
        """Reset every display knob to defaults. FITS untouched."""
        from astrostack.preview import (
            DEFAULT_ASINH_Q,
            DEFAULT_BLACK_POINT,
            DEFAULT_GHS_D,
            DEFAULT_MANUAL_HI_PCT,
            DEFAULT_MANUAL_LO_PCT,
            DEFAULT_SCNR,
            DEFAULT_STARLESS,
            DEFAULT_STARLESS_STRENGTH,
            DEFAULT_STRETCH,
        )

        with _signals_blocked(self.stretch_combo, self.q_spin, self.ghs_d_spin,
                              self.black_slider, self.scnr_slider,
                              self.starless_check, self.starless_spin,
                              self.cfa_combo, self.annotate_check,
                              self.payne_check, self.ghs_b_spin,
                              self.ghs_lp_spin, self.ghs_hp_spin):
            self.stretch_combo.setCurrentText(DEFAULT_STRETCH)
            self.q_spin.setValue(DEFAULT_ASINH_Q)
            self.ghs_d_spin.setValue(DEFAULT_GHS_D)
            self.payne_check.setChecked(False)
            self.ghs_b_spin.setValue(0.5)
            self.ghs_lp_spin.setValue(0.0)
            self.ghs_hp_spin.setValue(1.0)
            self.black_slider.setValue(int(DEFAULT_BLACK_POINT * 1000))
            self.scnr_slider.setValue(int(DEFAULT_SCNR * 100))
            self.starless_check.setChecked(DEFAULT_STARLESS)
            self.starless_spin.setValue(DEFAULT_STARLESS_STRENGTH)
            self.mono_check.setChecked(False)
            self.awb_check.setChecked(DEFAULT_AWB)
            self.manual_lo_spin.setValue(DEFAULT_MANUAL_LO_PCT)
            self.manual_hi_spin.setValue(DEFAULT_MANUAL_HI_PCT)
            self.cfa_combo.setCurrentText("auto")
            self.annotate_check.setChecked(False)
        self.view.clear_annotations()
        self._sync_knob_labels()
        if self._current_path:
            self.show_fits(self._current_path)

    def get_linear_array(self) -> Optional[np.ndarray]:
        """Return the pre-stretch linear float array for the histogram.

        The preview renders a stretched uint8 for the screen; histogramming
        that uint8 shows the display curve, not the data.  This reloads the
        raw FITS section (debayered, downsampled like the preview) WITHOUT
        any stretch so the histogram reflects photons, not pixels.
        """
        if self._current_path is None:
            return None
        try:
            from astrostack.preview import prepare_display_image

            with fits.open(self._current_path, mode="readonly", memmap=False) as hdul:
                data = None
                header = None
                for hdu in hdul:
                    if getattr(hdu, "data", None) is not None:
                        data = hdu.data
                        header = hdu.header
                        break
                if data is None:
                    return None
                arr = prepare_display_image(
                    np.asarray(data),
                    header=header,
                    cfa_pattern_override=(
                        None if self.cfa_combo.currentText() == "auto"
                        else self.cfa_combo.currentText()
                    ),
                )
            arr = np.asarray(arr, dtype=np.float32)
            if max(arr.shape[:2]) > 2048:
                step = int(np.ceil(max(arr.shape[:2]) / 2048))
                arr = arr[::step, ::step] if arr.ndim == 2 else arr[::step, ::step, :]
            return arr
        except Exception:
            logger.error("Linear histogram reload failed", exc_info=True)
            return None

    def _load_linear_meta(self) -> None:
        """Cache per-file linear data metadata for the histogram panel.

        One ``get_linear_array()`` reload per FILE, not per render: channel
        status and min/max/avg/std describe the data, which display knobs do
        not change.  Plain ndarrays carry no attributes (no ``__dict__``),
        so stashing metadata on the preview array silently never worked and
        the old fallback re-read the FITS on every slider tick.

        The recompute is keyed on ``(path, cfa_override)`` — the only two
        things that change what the linear array IS.  Display knobs must not
        retrigger a full FITS reload + whole-array stats on every debounce
        tick (digest 48 A6).
        """
        cfa_override = (
            None if self.cfa_combo.currentText() == "auto"
            else self.cfa_combo.currentText()
        )
        key = (self._current_path, cfa_override)
        if getattr(self, "_linear_meta_key", None) == key:
            return
        self._linear_meta_key = key
        self._linear_stats = None
        self._linear_status = None
        try:
            from astrostack.preview import channel_stats

            raw = self.get_linear_array()
            if raw is None:
                return
            self._linear_stats = channel_stats(raw)
            if getattr(raw, "ndim", 0) == 3:
                status = []
                for c in range(3):
                    f = np.asarray(raw[..., c]).ravel()
                    f = f[np.isfinite(f)]
                    status.append(
                        "no-data"
                        if f.size == 0
                        else ("zero" if np.max(np.abs(f)) <= 0 else "ok")
                    )
                self._linear_status = status
        except Exception:
            logger.error("Linear metadata computation failed", exc_info=True)

    def _render(self):
        if self._current_path is None:
            return
        try:
            knobs = self._display_knobs()
            # Palette-mapped FITS: SCNR would un-map the chemistry — disable
            # the slider so the convention stays intact on screen.
            from astrostack.preview import fits_palette

            is_palette = bool(fits_palette(self._current_path))
            self.scnr_slider.setEnabled(not is_palette)
            self.scnr_slider.setToolTip(
                "SCNR unavailable: this image uses a scientific narrowband "
                "palette (SHO/HOO/FORAXX) — colour correction would destroy "
                "the channel mapping."
                if is_palette
                else "Green-cast removal: blend G toward min(R,B). Display only, FITS untouched."
            )
            cfa_override = (
                None if self.cfa_combo.currentText() == "auto"
                else self.cfa_combo.currentText()
            )
            from astrostack.gui.post_worker import preview_postprocessed

            array = preview_postprocessed(
                self._current_path,
                stretch=knobs["stretch"],
                asinh_q=knobs["asinh_q"],
                mtf_midtones=0.12,
                cfa_pattern_override=cfa_override,
                ghs_d=knobs["ghs_d"],
                ghs_b=knobs["ghs_b"],
                ghs_lp=knobs["ghs_lp"],
                ghs_hp=knobs["ghs_hp"],
                black_point=knobs["black"],
                scnr_amount=knobs["scnr"],
                starless=knobs["starless"],
                starless_strength=knobs["starless_strength"],
                mono=knobs["mono"],
                awb=knobs["awb"],
                manual_lo_pct=knobs["manual_lo"],
                manual_hi_pct=knobs["manual_hi"],
                postprocess=self._post_cfg if getattr(self, "_post_cfg", None) else None,
                clahe=self._clahe if getattr(self, "_clahe", None) else None,
            )
            self._current_array = array
            self.view.set_array(array)
            if self.annotate_check.isChecked():
                self._refresh_annotations()
            # Per-file linear metadata (channel status + stats) is cached in
            # show_fits: plain ndarrays carry no attributes, so stashing on
            # the preview array never worked, and the old fallback re-read
            # the FITS on every render.
            status = getattr(self, "_linear_status", None)
            names = ("R", "G", "B")
            if status is not None and len(status) == 3:
                self.chan_label.setText(
                    "  ".join(f"{n}:{s}" for n, s in zip(names, status))
                )
                bad = [n for n, s in zip(names, status) if s != "ok"]
                if bad:
                    self.chan_label.setStyleSheet("color: #ff9d5c; padding-left: 8px;")
                    self.chan_label.setToolTip(
                        f"Channel(s) {', '.join(bad)} carry no signal. "
                        "Check CFA pattern / filter wheel — AstroStack will not "
                        "invent the missing colour."
                    )
                else:
                    self.chan_label.setStyleSheet("color: #7dd3a8; padding-left: 8px;")
            else:
                self.chan_label.setText("mono")
                self.chan_label.setStyleSheet("color: #7dd3a8; padding-left: 8px;")
            if hasattr(self, "histogram"):
                self.histogram.set_stats(getattr(self, "_linear_stats", None))
        except Exception as exc:
            logger.error(f"Preview failed: {exc}", exc_info=True)
            self._current_array = None
            # Drop sticky post-process config so a failed preview does not
            # poison every subsequent render.
            self._post_cfg = None
            self._clahe = None
            self.chan_label.setText("R:— G:— B:—")

    def _stretch_changed(self, *_):
        # Debounce: sliders/spinboxes fire per pixel; coalesce to one render
        # 180 ms after the last change so dragging stays smooth.
        self._render_timer.start()

    def _debounced_render(self):
        # Knob ticks change the display curve, not the data — render in
        # place; the per-file linear metadata was already computed when the
        # file was opened (show_fits).  Re-entering show_fits here would
        # reload the full FITS + channel stats on every tick (digest 48 A6).
        self._render()

    def _annotation_toggled(self, *_):
        enabled = bool(self.annotate_check.isChecked())
        self.view.setAnnotationEnabled(enabled)
        if enabled:
            self._refresh_annotations()
        else:
            self.view.clear_annotations()

    def _wcs_for_current(self):
        """WCS of the current file, or None (no guessing, no network).

        Cached on first access so the FITS file is not reopened on every
        annotation refresh.
        """
        if self._current_path is None:
            return None
        cache = getattr(self, "_wcs_cache_single", None)
        if cache is not None and cache[0] == str(self._current_path):
            return cache[1]
        result = None
        try:
            from astropy.wcs import WCS

            with fits.open(self._current_path, mode="readonly", memmap=False) as hdul:
                for hdu in hdul:
                    if getattr(hdu, "data", None) is not None and getattr(hdu, "header", None) is not None:
                        try:
                            wcs = WCS(hdu.header)
                        except Exception:
                            return None
                        if getattr(wcs, "is_celestial", False) and wcs.pixel_n_dim == 2:
                            return wcs
                        return None
        except Exception:
            logger.debug("WCS read failed", exc_info=True)
        return None

    def _solve_wcs(self):
        """Offline plate solve of the current view against the vendored
        bright-star catalog (no network).  Returns WCS or None."""
        if self._current_path is None:
            return None
        try:
            import pandas as pd
            from astrostack.celestial.plate_solving import solve_plate

            arr = self.get_linear_array()
            if arr is None:
                return None
            img = np.asarray(arr, dtype=np.float32)
            if img.ndim == 3:
                img = (
                    0.2126 * img[..., 0]
                    + 0.7152 * img[..., 1]
                    + 0.0722 * img[..., 2]
                )
            catalog_path = (
                Path(__file__).resolve().parent.parent.parent
                / "siril-master" / "data" / "stars.csv"
            )
            df = pd.read_csv(catalog_path)
            cols = {c.lower(): c for c in df.columns}
            ra_c = cols.get("ra") or cols.get("raj2000") or cols.get("ra_deg")
            dec_c = cols.get("dec") or cols.get("dej2000") or cols.get("dec_deg")
            mag_c = cols.get("mag") or cols.get("magnitude") or cols.get("vmag")
            if not (ra_c and dec_c):
                return None
            if mag_c:
                df = df.sort_values(mag_c).head(40)
            catalog = df[[ra_c, dec_c]].dropna().to_numpy(dtype=float)
            solution = solve_plate(img, catalog)
            logger.info(
                "Local plate solve ok: rms=%.2f\" confidence=%.2f (%d matches)",
                solution.rms_arcsec, solution.confidence, len(solution.matches),
            )
            return solution.wcs
        except Exception:
            logger.debug("Local plate solve failed", exc_info=True)
            return None

    def _refresh_annotations(self):
        """Recompute catalog overlay entries for the current view."""
        if not self.annotate_check.isChecked():
            return
        status = []
        try:
            from astrostack.annotation import entries_for_view

            # Header WCS first; otherwise solve once per file against the
            # local star catalog (cached — never re-solved per slider move).
            cache = getattr(self, "_wcs_cache", None)
            if cache is None:
                cache = {}
                self._wcs_cache = cache
            key = str(self._current_path)
            if key not in cache:
                wcs = self._wcs_for_current()
                if wcs is None:
                    self.statusBar().showMessage(
                        "Annotate: đang plate-solve bằng catalog sao cục bộ…"
                    )
                    QApplication.processEvents()
                    wcs = self._solve_wcs()
                    if wcs is None:
                        self.statusBar().showMessage(
                            "Annotate: không có WCS trong header và "
                            "plate-solve cục bộ thất bại. Hãy chạy "
                            "'Plate Solve (Online)' trước.", 8000
                        )
                cache[key] = wcs
            status = entries_for_view(
                cache[key],
                self._current_array,
                solve_if_missing=False,
            )
            self._annotation_entries = list(status)
        except Exception:
            logger.debug("Annotation refresh failed", exc_info=True)
            status = []
        arr = self._current_array
        shape = getattr(arr, "shape", None)
        if shape is None or len(shape) < 2:
            return
        h, w = (int(shape[0]), int(shape[1])) if len(shape) == 2 else (int(shape[0]), int(shape[1]))
        # channels-last display array is (H, W[, 3]); channels-first FITS
        # sections arrive as (C, H, W) — normalise both.
        if len(shape) == 3 and shape[0] == 3 and shape[2] != 3:
            _, h, w = (int(v) for v in shape)
        self.view.draw_annotations(status, w, h)
        n = len(status)
        self.chan_label.setToolTip(
            ("Annotation: %d object(s) in view. " % n)
            + "Circles + names for small objects, names only for galaxies. "
            + "Toggle Annotate to hide."
        )

    def _on_annotation_click(self, scene_x: float, scene_y: float):
        """Identify the nearest annotated object to a click.

        Local catalog first; offer online query (Astrometry.net) if nothing
        is found nearby.
        """
        from PySide6.QtWidgets import QMenu, QMessageBox
        entries = getattr(self, "_annotation_entries", []) or []
        best = None
        best_d = 1e9
        for e in entries:
            try:
                dx = float(e["x"]) - scene_x
                dy = float(e["y"]) - scene_y
            except Exception:
                continue
            d = (dx * dx + dy * dy) ** 0.5
            if d < best_d:
                best_d = d
                best = e

        menu = QMenu(self)
        if best is not None and best_d <= 40:
            label = best.get("label", "?")
            kind = best.get("kind", "")
            act_info = menu.addAction(f"Local: {label} ({kind})")
            act_info.setEnabled(False)
        else:
            menu.addAction("No local object nearby").setEnabled(False)

        act_online = menu.addAction("Query online (Astrometry.net)…")
        chosen = menu.exec(self.view.mapToGlobal(self.view.mapFromScene(scene_x, scene_y)))

        if chosen is act_online:
            self._plate_solve_online()

    def _run_optics_map(self, mode: str):
        """Analyze star shapes and draw an interactive field-quality map."""
        arr = self.preview.get_linear_array()
        if arr is None:
            self.statusBar().showMessage("Hãy mở một ảnh FITS trước.", 5000)
            return
        image = np.asarray(arr, dtype=np.float32)
        if image.ndim == 3:
            image = (
                0.2126 * image[..., 0]
                + 0.7152 * image[..., 1]
                + 0.0722 * image[..., 2]
            )
        try:
            from astrostack.quality.optics_qa import analyze_optics_qa

            report = analyze_optics_qa(image, include_rows=True)
            rows = report.get("rows", [])
            entries = [
                {
                    "x": row["x"],
                    "y": row["y"],
                    "radius_px": max(row["fx"], row["fy"]) * 1.4,
                    "label": "",
                    "kind": "star",
                    "star_row": row,
                }
                for row in rows
            ]
            self._star_size_entries = entries
            self._star_size_labels = set()
            self.preview.view.setStarSizeEnabled(mode == "star_size")
            self.preview.view.draw_annotations(
                entries, int(image.shape[1]), int(image.shape[0])
            )
            verdict = report.get("verdict", "Không đủ sao để phân tích.")
            if mode == "aberration":
                verdict = (
                    f"ABERRATION: coma={report.get('coma_trend_per_radius', 0):+.3f}, "
                    f"ecc p90={report.get('ecc_p90', 0):.2f}\n{verdict}"
                )
            self.processing.workflow_text.setPlainText(verdict)
            self.log.append(
                f"Optics QA: {len(rows)} stars; mode={mode}; {verdict.splitlines()[0]}"
            )
            self.statusBar().showMessage(
                f"Đã đo {len(rows)} sao. Bấm vào vòng tròn để hiện/ẩn tên sao.",
                7000,
            )
        except Exception as exc:
            logger.exception("Optics QA failed")
            QMessageBox.warning(self, "Optics QA", str(exc))

    def _on_star_size_click(self, scene_x: float, scene_y: float):
        entries = getattr(self, "_star_size_entries", []) or []
        best = None
        best_d = float("inf")
        for entry in entries:
            d = float(np.hypot(float(entry["x"]) - scene_x, float(entry["y"]) - scene_y))
            if d < best_d:
                best, best_d = entry, d
        if best is None or best_d > max(float(best.get("radius_px", 8.0)) * 2.0, 14.0):
            return
        key = id(best)
        if key in self._star_size_labels:
            self._star_size_labels.remove(key)
            best["label"] = ""
        else:
            self._star_size_labels.add(key)
            best["label"] = self._gaia_label_for_pixel(best["x"], best["y"])
        arr = self.preview.get_linear_array()
        if arr is not None:
            self.preview.view.draw_annotations(
                self._star_size_entries, int(arr.shape[1]), int(arr.shape[0])
            )

    def _gaia_label_for_pixel(self, x: float, y: float) -> str:
        """Return a Gaia DR3 name for a clicked pixel when WCS/cache exists."""
        try:
            from astrostack.finish_guided import _gaia_cache_files
            wcs = self.preview._wcs_for_current()
            if wcs is None:
                return "Star (WCS needed for Gaia name)"
            ra, dec = wcs.all_pix2world([x], [y], 0)
            import pandas as pd
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            best = None
            for path in _gaia_cache_files():
                df = pd.read_csv(path)
                if df.empty:
                    continue
                sep = SkyCoord(ra[0] * u.deg, dec[0] * u.deg).separation(
                    SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg)
                ).arcsec
                index = int(np.argmin(sep))
                if best is None or float(sep[index]) < best[0]:
                    best = (float(sep[index]), int(df.iloc[index]["source_id"]))
            if best is not None and best[0] <= 8.0:
                return f"Gaia DR3 {best[1]} ({best[0]:.1f}\")"
        except Exception:
            logger.debug("Gaia label lookup failed", exc_info=True)
        return "Star (Gaia cache unavailable)"

    def _download_gaia_field(self):
        """Fetch and cache Gaia DR3 stars for the current WCS field."""
        wcs = self.preview._wcs_for_current()
        arr = self.preview.get_linear_array()
        if wcs is None or arr is None:
            self.statusBar().showMessage(
                "Gaia cần WCS trong FITS; hãy Plate Solve trước.", 7000
            )
            return
        try:
            from astrostack.photometric_calib import query_gaia_field
            h, w = arr.shape[:2]
            ra, dec = wcs.all_pix2world([w / 2], [h / 2], 0)
            corners = wcs.all_pix2world(
                [0, w, 0, w], [0, 0, h, h], 0
            )
            radius = max(
                float(np.max(np.hypot(
                    (corners[0] - ra[0]) * np.cos(np.deg2rad(dec[0])),
                    corners[1] - dec[0],
                ))),
                0.05,
            )
            self.statusBar().showMessage("Đang tải Gaia DR3 và lưu cache…")
            QApplication.processEvents()
            # P1.4: preflight — loud guidance instead of a fake "cached 0 stars".
            from astrostack.celestial.catalog_provider import (
                GaiaCatalogProvider,
                assess_catalog_readiness,
                is_gaia_offline,
            )
            pre = assess_catalog_readiness(
                GaiaCatalogProvider(), float(ra[0]), float(dec[0]), radius, mag_limit=18.0
            )
            if not pre.covered and is_gaia_offline():
                self.statusBar().showMessage(
                    "Offline + không có coverage cục bộ cho trường này — "
                    "tắt ASTROSTACK_GAIA_OFFLINE hoặc tải patch Gaia trước.", 10000
                )
                return
            if pre.covered:
                self.statusBar().showMessage(
                    f"Đã có coverage cục bộ ({pre.source}, {pre.n_stars} sao) — làm mới cache…"
                )
                QApplication.processEvents()
            stars = query_gaia_field(
                float(ra[0]), float(dec[0]), radius,
                mag_limit=18.0, min_bp_rp=-0.5, max_bp_rp=3.5,
            )
            self.statusBar().showMessage(
                f"Gaia DR3: đã cache {len(stars)} sao trong trường ảnh.", 8000
            )
        except Exception as exc:
            logger.exception("Gaia field download failed")
            QMessageBox.warning(self, "Gaia DR3", str(exc))

        if best is not None and best_d <= 40:
            self.statusBar().showMessage(
                f"{best.get('label','?')} ({best.get('kind','')}) — {best_d:.0f}px", 5000
            )
        else:
            self.statusBar().showMessage("No object near click.", 3000)

    def _black_changed(self, value: int):
        self.black_val.setText(f"{value / 1000.0:.2f}")
        self._stretch_changed()

    def _scnr_changed(self, value: int):
        self.scnr_val.setText(f"{value}%")
        self._stretch_changed()

    def get_current_array(self) -> Optional[np.ndarray]:
        """Get the currently displayed array for histogram."""
        return self._current_array



class LogPanel(QWidget):
    """Log console."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumHeight(120)
        layout.addWidget(self.text)

    def append(self, msg: str):
        self.text.append(msg)
        sb = self.text.verticalScrollBar()
        sb.setValue(sb.maximum())


class HistogramPanel(QWidget):
    """Histogram display panel for FITS images."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        if not HAS_MATPLOTLIB:
            label = QLabel("Histogram unavailable\n(matplotlib not installed)")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
            self._canvas = None
            return

        self._figure = Figure(figsize=(5, 3), facecolor='#0A0D12')
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._canvas)

        self._ax = self._figure.add_subplot(111)
        self._coord_label = QLabel("x: —  y: —", self)
        self._coord_label.setStyleSheet("color: #a0a0a0; padding: 2px;")
        layout.addWidget(self._coord_label)
        self._stats_label = QLabel("", self)
        self._stats_label.setStyleSheet(
            "color: #9fb6cc; padding: 2px; font-size: 11px;"
        )
        layout.addWidget(self._stats_label)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._ax.set_facecolor('#0F131C')
        self._ax.tick_params(colors='#a0a0a0', labelsize=8)
        for spine in self._ax.spines.values():
            spine.set_color('#1E2636')
        self._figure.tight_layout()

    def _on_motion(self, event):
        if self._canvas is None or event.inaxes is not self._ax:
            return
        if event.xdata is None or event.ydata is None:
            self._coord_label.setText("x: —  y: —")
            return
        self._coord_label.setText(
            f"x: {event.xdata:.2f}  y: {event.ydata:.0f}"
        )

    def set_stats(self, stats: dict | None):
        """Show per-channel data stats (ASIFitsView-style min/max/avg/std).

        ``stats`` maps ``R``/``G``/``B`` (or ``L`` for mono) to
        ``(min, max, mean, std)`` of the pre-stretch data; ``None``/empty
        clears the readout.
        """
        if not stats:
            self._stats_label.setText("")
            return
        rows = []
        for name in [key for key in ("R", "G", "B", "L") if key in stats]:
            lo, hi, avg, std = stats[name]
            rows.append(
                f"{name}  min {lo:.0f}  max {hi:.0f}  avg {avg:.1f}  std {std:.1f}"
            )
        self._stats_label.setText("\n".join(rows))

    def update_histogram(self, data: np.ndarray):
        """Update histogram from image data.

        Astro images are linear: one huge sky spike plus a flat tail of
        stars.  A linear y-axis buries the tail (the reported "tiny plot"
        bug), so the axis is logarithmic with a floor of 1, and the x-range
        follows the data (linear preview is 0-255 uint8, but FITS/stack data
        can be ADU float) instead of a hardcoded 0-255 window.

        The histogram is computed on the LINEAR display input, not on the
        stretched uint8: stretching (asinh/GHS/MTF) is a display mapping,
        and histogramming its output would show the curve, not the data.
        Pass the pre-stretch float array (or FITS section) here; the panel
        title records which one it is.
        """
        if not HAS_MATPLOTLIB or self._canvas is None:
            return

        self._ax.clear()

        arr = np.asarray(data)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            lo = float(np.min(finite))
            hi = float(np.max(finite))
        else:
            lo, hi = 0.0, 1.0
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = 0.0, 1.0
        pad = (hi - lo) * 0.02 or 1.0
        lo -= pad
        hi += pad

        if arr.ndim == 2:
            # Grayscale
            hist, bins = np.histogram(finite, bins=256, range=(lo, hi))
            self._ax.fill_between(bins[:-1], hist, color='#6EE7B7', alpha=0.7, step='mid')
            self._ax.plot(bins[:-1], hist, color='#38BDF8', linewidth=1.5, drawstyle='steps-mid')
        elif arr.ndim == 3 and arr.shape[2] == 3:
            # RGB
            colors = [('#EF4444', '#FF6B6B'), ('#10B981', '#6EE7B7'), ('#3B82F6', '#60A5FA')]
            labels = ['R', 'G', 'B']
            for i, (fill_c, line_c) in enumerate(colors):
                ch = arr[..., i]
                chf = ch[np.isfinite(ch)]
                if chf.size == 0:
                    continue
                hist, bins = np.histogram(chf, bins=256, range=(lo, hi))
                self._ax.fill_between(bins[:-1], hist, color=fill_c, alpha=0.3, step='mid')
                self._ax.plot(bins[:-1], hist, color=line_c, linewidth=1.5,
                             drawstyle='steps-mid', label=labels[i])
            self._ax.legend(loc='upper right', fontsize=8, framealpha=0.8)
        else:
            self._ax.text(0.5, 0.5, f"Unsupported shape {arr.shape}",
                          transform=self._ax.transAxes, color='#a0a0a0',
                          ha='center', va='center')
            self._canvas.draw()
            return

        self._ax.set_xlim(lo, hi)
        self._ax.set_yscale('log')
        # Log scale needs a positive floor: empty bins read as the axis
        # bottom instead of collapsing the visible curve.
        self._ax.set_ylim(bottom=1.0)
        self._ax.set_xlabel('Pixel Value', color='#d0d0d0', fontsize=9)
        self._ax.set_ylabel('Frequency (log)', color='#d0d0d0', fontsize=9)
        self._ax.grid(True, alpha=0.2, color='#404040', linestyle='-', linewidth=0.5,
                      which='both')
        self._ax.set_facecolor('#0F131C')

        self._figure.tight_layout()
        self._canvas.draw()

    def clear(self):
        """Clear the histogram."""
        if HAS_MATPLOTLIB and self._canvas is not None:
            self._ax.clear()
            self._canvas.draw()



# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class AstroStackMainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("AstroStack — AI-Powered Astrophotography Stacking")
        self.resize(1500, 950)

        self._files: List[Path] = []
        self._quality_worker: Optional[QualityWorker] = None
        self._process_worker: Optional[ProcessWorker] = None
        self._output_path: Optional[Path] = None
        from astrostack.gui.session_state import SessionDocument

        self.session_doc = SessionDocument()
        # Last auto_optimize kwargs used by the AI Auto-Enhance run (empty =
        # module defaults); pre-fills the Manual Tweaks dialog.
        self._ai_last_params: dict = {}

        # Central area: preview + docked panels (left: frames/histogram,
        # right: tabbed tools, bottom: log)
        self.preview = PreviewPanel()

        from astrostack.gui.workflow_panel import WorkflowPanel
        self.workflow = WorkflowPanel()

        self.file_panel = FilePanel()
        self.histogram = HistogramPanel()
        left_split = QSplitter(Qt.Orientation.Vertical)
        # Each half gets its own scrollbars (natural size, real range) so a
        # narrow dock scrolls instead of clipping the controls.
        for panel in (self.file_panel, self.histogram):
            scroll = QScrollArea()
            scroll.setWidget(panel)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            left_split.addWidget(scroll)
        left_split.setStretchFactor(0, 3)
        left_split.setStretchFactor(1, 2)
        workflow_dock = QDockWidget("Workflow", self)
        workflow_dock.setWidget(self.workflow)
        workflow_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, workflow_dock)

        left_dock = QDockWidget("Frames & Histogram", self)
        left_dock.setWidget(left_split)
        left_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left_dock)

        from astrostack.gui.rules_panel import RulesPanel

        self.processing = ProcessingPanel(session_doc=self.session_doc)
        self.post_panel = PostProcessPanel()
        self.optics_panel = OpticsQAPanel()
        self.rules_panel = RulesPanel(session_doc=self.session_doc)
        tools_tabs = QTabWidget()
        tools_tabs.setDocumentMode(True)
        for tab_label, panel in (
            ("Processing", self.processing),
            ("Post-process", self.post_panel),
            ("Optics QA", self.optics_panel),
            ("Rules & Provenance", self.rules_panel),
        ):
            scroll = QScrollArea()
            scroll.setWidget(panel)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            tools_tabs.addTab(scroll, tab_label)
        tools_dock = QDockWidget("Tools", self)
        tools_dock.setWidget(tools_tabs)
        tools_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, tools_dock)

        self.log = LogPanel()
        log_dock = QDockWidget("Log", self)
        log_dock.setWidget(self.log)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, log_dock)

        self.setCentralWidget(self.preview)
        self.resizeDocks([left_dock], [330], Qt.Orientation.Horizontal)
        self.resizeDocks([tools_dock], [360], Qt.Orientation.Horizontal)
        self.resizeDocks([log_dock], [160], Qt.Orientation.Vertical)

        self._make_menus()
        self._connect_signals()
        self.post_panel.post_requested.connect(self._start_postprocess)
        self.post_panel.preview_requested.connect(self._preview_postprocess)
        self.optics_panel.analyze_requested.connect(self._run_optics_qa)

        self._gpu_label = QLabel(self._device_status_text())
        self._gpu_label.setStyleSheet("color: #4c9be8; padding-right: 8px;")
        self.statusBar().addPermanentWidget(self._gpu_label)
        self.statusBar().showMessage("Ready — open a folder of FITS frames to begin")

    @staticmethod
    def _device_status_text() -> str:
        """Hardware line for the status bar: device summary + adaptive sizing.

        Composed once at startup (no timers/polling). Each probe is wrapped
        so a hardware-detection failure degrades to a placeholder instead of
        blocking window construction.
        """
        try:
            from astrostack.gpu import device_summary

            text = str(device_summary())
        except Exception:
            return "device: unknown"
        try:
            from astrostack.device import adaptive_config

            cfg = adaptive_config()
            tile_mb = int(cfg.get("tile_mb", 0) or 0)
            workers = int(cfg.get("threads", 0) or 0)
            if cfg.get("device") == "cuda":
                text += f" · tile {tile_mb} MB · workers {workers}"
            else:
                text += f" · {workers} threads · tile {tile_mb} MB"
        except Exception:
            pass
        return text

    # ---- menus ------------------------------------------------------------
    def _make_menus(self):
        mb = self.menuBar()
        m_file = mb.addMenu("&File")

        open_act = QAction("&Open folder…", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self._open_dir)
        m_file.addAction(open_act)

        open_result = QAction("Open &result FITS…", self)
        open_result.triggered.connect(self._open_result_file)
        m_file.addAction(open_result)

        m_file.addSeparator()
        settings_act = QAction("S&ettings…", self)
        settings_act.triggered.connect(self._open_settings)
        m_file.addAction(settings_act)

        m_file.addSeparator()
        quit_act = QAction("E&xit", self)
        quit_act.setShortcut(QKeySequence.StandardKey.Quit)
        quit_act.triggered.connect(self.close)
        m_file.addAction(quit_act)

        m_proc = mb.addMenu("&Processing")
        q_act = QAction("Assess &quality", self)
        q_act.triggered.connect(self._start_quality)
        m_proc.addAction(q_act)
        run_act = QAction("▶  &Run pipeline", self)
        run_act.setShortcut("Ctrl+R")
        run_act.triggered.connect(self.processing._emit_run)
        m_proc.addAction(run_act)

        m_proc.addSeparator()
        solve_act = QAction("Plate Solve (Online, Astrometry.net)…", self)
        solve_act.triggered.connect(self._plate_solve_online)
        m_proc.addAction(solve_act)

        m_help = mb.addMenu("&Help")
        about = QAction("&About", self)
        about.triggered.connect(self._about)
        m_help.addAction(about)

        test_cat = QAction("Test &Catalog", self)
        test_cat.triggered.connect(self._test_catalog)
        m_help.addAction(test_cat)

    # ---- signals ----------------------------------------------------------
    def _connect_signals(self):
        self.file_panel.directory_loaded.connect(self._on_files_loaded)
        self.file_panel.file_selected.connect(self._on_file_selected)
        self.file_panel.quality_requested.connect(self._start_quality)
        self.processing.process_requested.connect(self._start_processing)
        self.processing.auto_process_requested.connect(self._start_auto_process)
        self.processing.stop_requested.connect(self._stop_processing)
        self.processing.autocfg_requested.connect(self._start_autocfg)

        # Annotation click -> identify nearest object
        try:
            self.preview.view.annotationRequested.connect(self._on_annotation_click)
        except Exception:
            pass

        # Workflow buttons
        self.workflow.buttons["open"].clicked.connect(self._open_dir)
        self.workflow.buttons["stack"].clicked.connect(self.processing._emit_run)
        self.workflow.buttons["solve"].clicked.connect(self._plate_solve_online)
        self.workflow.buttons["tilt"].clicked.connect(
            lambda: self._run_optics_map("tilt")
        )
        self.workflow.buttons["star_size"].clicked.connect(
            lambda: self._run_optics_map("star_size")
        )
        self.workflow.buttons["aberration"].clicked.connect(
            lambda: self._run_optics_map("aberration")
        )
        self.workflow.buttons["gaia"].clicked.connect(self._download_gaia_field)
        self.workflow.buttons["ai"].clicked.connect(self._start_ai_enhance)
        self.workflow.buttons["ai_tweaks"].clicked.connect(self._show_ai_tweaks)
        # Color Calibrate → post-stack colour calibration backend (same as the
        # Post-process panel); AI Denoise → ONNX N2V worker.  The remaining
        # steps (debayer/align/deconv) have no backend in this version and are
        # disabled in the workflow panel itself.
        self.workflow.buttons["color"].clicked.connect(self._run_workflow_color)
        self.workflow.buttons["denoise"].clicked.connect(self._run_workflow_denoise)
        self.preview.view.starSizeRequested.connect(self._on_star_size_click)

    # ---- AI auto-config ---------------------------------------------------
    def _start_autocfg(self):
        if not self._files and not self.file_panel.current_dir:
            self.statusBar().showMessage(
                "AI Auto-config: hãy mở thư mục FITS trước", 5000
            )
            return
        directory = self.file_panel.current_dir
        self.processing.autocfg_btn.setEnabled(False)
        self.processing.workflow_text.setPlainText(
            "⚡ Đang phân tích dataset (lấy mẫu 10 frame)…"
        )
        self._autocfg_worker = AutoConfigWorker(directory, parent=self)
        self._autocfg_worker.done.connect(self._apply_ai_config)
        self._autocfg_worker.start()

    def _start_auto_process(self):
        """Analyze the dataset, apply the recommendation, then run the pipeline."""
        if not self._files or not self.file_panel.current_dir:
            self.statusBar().showMessage(
                "AI Auto Process: hãy mở thư mục FITS trước", 5000
            )
            return
        if self._process_worker and self._process_worker.isRunning():
            return
        self._run_after_autocfg = True
        self.processing.auto_process_btn.setEnabled(False)
        self.processing.autocfg_btn.setEnabled(False)
        self.processing.workflow_text.setPlainText(
            "✨ AI đang phân tích dataset và chuẩn bị pipeline…"
        )
        self._autocfg_worker = AutoConfigWorker(
            self.file_panel.current_dir, parent=self
        )
        self._autocfg_worker.done.connect(self._apply_ai_config)
        self._autocfg_worker.start()

    def _apply_ai_config(self, rec: dict):
        self.processing.autocfg_btn.setEnabled(True)
        if "error" in rec:
            self.processing.workflow_text.setPlainText(rec["error"])
            if getattr(self, "_run_after_autocfg", False):
                self._run_after_autocfg = False
                self.processing.auto_process_btn.setEnabled(True)
            return
        p = self.processing
        pins = self.session_doc.pinned
        ai_updates: dict[str, object] = {}
        with _signals_blocked(
            p.mode_combo, p.stack_combo, p.reg_combo, p.qthresh_spin,
            p.warm_spin, p.cfa_split_check, p.palette_combo, p.drizzle_check,
        ):
            if "mode" not in pins:
                val = str(rec["mode"])
                p.mode_combo.setCurrentText(val)
                ai_updates["mode"] = val
            if "stacking" not in pins:
                val = str(rec["stacking"])
                p.stack_combo.setCurrentText(val)
                ai_updates["stacking"] = val
            if "registration" not in pins:
                val = str(rec["registration"])
                p.reg_combo.setCurrentText(val)
                ai_updates["registration"] = val
            if "quality_threshold" not in pins:
                val = float(rec["quality_threshold"])
                p.qthresh_spin.setValue(val)
                ai_updates["quality_threshold"] = val
            if "warm_fraction" not in pins:
                val = float(rec["warm_fraction"])
                p.warm_spin.setValue(val)
                ai_updates["warm_fraction"] = val
            if "cfa_split" not in pins:
                val = bool(rec["cfa_split"])
                p.cfa_split_check.setChecked(val)
                ai_updates["cfa_split"] = val
            palette = str(rec.get("palette", "RGB")).upper()
            # combo choices: auto/SHO/HOO/FORAXX/none — RGB → auto (agent decides)
            if "palette" not in pins:
                val = palette if palette in ("SHO", "HOO", "FORAXX") else "auto"
                p.palette_combo.setCurrentText(val)
                ai_updates["palette"] = val
            if "drizzle" not in pins:
                val = bool(rec["drizzle"])
                p.drizzle_check.setChecked(val)
                ai_updates["drizzle"] = val
        # Record AI-suggested values in both SessionDocument (unpinned) and the
        # panel's baseline so _emit_run() never promotes them to "user pin".
        for key, val in ai_updates.items():
            p._panel_defaults[key] = val
            self.session_doc.set_choice(key, val, pin=False)
        a = rec.get("analysis", {})
        header = (
            f"⚡ AI Auto-config — {a.get('n_files', '?')} file "
            f"(light={a.get('n_lights', '?')}, bias={a.get('has_bias')}, "
            f"dark={a.get('has_dark')}, flat={a.get('has_flat')})\n"
            f"Quality trung bình {a.get('mean_quality', 0):.0f} · "
            f"SNR trung vị {a.get('median_snr', 0):.1f} · "
            f"FWHM {a.get('median_fwhm', 0):.2f}\" · "
            f"{a.get('mean_star_count', 0)} sao/frame\n\n"
        )
        p.workflow_text.setPlainText(
            header + "\n".join(f"• {r}" for r in rec.get("reasons", []))
        )
        self.log.append("AI Auto-config applied: " + ", ".join(rec.get("reasons", [])))
        if getattr(self, "_run_after_autocfg", False):
            self._run_after_autocfg = False
            self.processing.auto_process_btn.setEnabled(True)
            self.processing._emit_run()

    # ---- post-process panel ----------------------------------------------
    def _preview_postprocess(self, cfg: dict):
        """Display-only: re-render the stacked result with panel settings."""
        self._post_cfg = dict(cfg)
        self._clahe = {
            "enabled": bool(cfg.get("clahe", False)),
            "clip": float(cfg.get("clahe_clip", 2.5) or 2.5),
        }
        self.preview.refresh_post_view()
        self.statusBar().showMessage(
            "Post preview rendered (FITS on disk untouched)", 4000
        )

    def _start_postprocess(self, cfg: dict):
        """Write the processed FITS with the same fitter the preview shows."""
        source = self.preview._current_path
        if source is None:
            QMessageBox.warning(
                self,
                "Post-process",
                "No stacked result loaded. Run the stack pipeline first.",
            )
            return
        output = source.with_name(f"{source.stem}_post.fits")
        model = "rbf" if cfg.get("model") == "rbf" else "low-order"
        self.statusBar().showMessage("Running post-process ...")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from astrostack.postprocess import process_background_and_noise

            process_background_and_noise(
                source,
                output,
                overwrite=True,
                denoise=bool(cfg.get("denoise", False)),
                background_model=model,
            )
        except Exception as exc:
            logger.error("Post-process failed", exc_info=True)
            QMessageBox.critical(self, "Post-process", str(exc))
            self.statusBar().showMessage("Post-process failed", 4000)
            return
        finally:
            QApplication.restoreOverrideCursor()

        # Siril ColorCalibration step: star WB (offline) or Gaia PCC.
        method = cfg.get("color_method", "none")
        if method != "none":
            self.statusBar().showMessage(f"Colour calibration ({method}) ...")
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                from astrostack.color_calib import apply_post_colour

                wcs, plate_rms = self._current_wcs_with_rms(output) if method == "pcc" else (None, None)
                output, used = apply_post_colour(
                    output, output, method=method, wcs=wcs,
                    plate_rms_arcsec=plate_rms, overwrite=True,
                )
                self.log.append(f"Colour calibration: {used}")
            except Exception as exc:
                logger.error("Colour calibration failed", exc_info=True)
                QMessageBox.critical(self, "Colour calibration", str(exc))
            finally:
                QApplication.restoreOverrideCursor()

        self.post_panel.set_result(output)
        self.preview.show_fits(output)
        self.log.append(
            f"Post-process written: {output} "
            f"(model={model}, denoise={bool(cfg.get('denoise', False))})"
        )
        self.statusBar().showMessage(f"Post-process written: {output.name}", 6000)

    def _current_wcs_with_rms(self, path):
        """(WCS, plate_rms) for PCC: FITS header first, else offline plate
        solve against the vendored + Gaia-cached catalogs."""
        from astropy.io import fits as _fits
        from astropy.wcs import WCS

        try:
            h = _fits.getheader(path)
            if any(k in h for k in ("CTYPE1", "CRVAL1")):
                return WCS(h), None
        except Exception:
            pass
        try:
            if self.preview._current_path == Path(path):
                arr = self.preview.get_linear_array()
                if arr is None:
                    return None, None
                import pandas as pd
                from astrostack.celestial.plate_solving import solve_plate

                img = np.nan_to_num(arr)

                # 1st try: vendored bright-star catalog (150 rows, fast) —
                # works when the field holds named stars.
                cat_path = (
                    Path(__file__).resolve().parent.parent.parent
                    / "siril-master" / "data" / "stars.csv"
                )
                try:
                    df = pd.read_csv(cat_path).sort_values("mag").head(150)
                    sol = solve_plate(img, df[["ra", "dec"]].to_numpy(), max_stars=60)
                    return sol.wcs, float(sol.rms_arcsec)
                except Exception:
                    logger.debug("bright-catalog solve failed — trying Gaia cache")

                # 2nd try: the dense local Gaia cache (offline PCC fields).
                # G<12 keeps triangle matching cheap; deep enough for
                # star-poor fields the bright catalog cannot solve.
                cache_dir = Path.home() / ".astrostack" / "gaia_cache"
                for cf in sorted(cache_dir.glob("gaia_*.csv")):
                    try:
                        df = pd.read_csv(cf)
                        df = df[df["phot_g_mean_mag"] < 12.0]
                        if len(df) < 10:
                            continue
                        sol = solve_plate(
                            img, df[["ra", "dec"]].to_numpy(), max_stars=60
                        )
                        return sol.wcs, float(sol.rms_arcsec)
                    except Exception:
                        continue
        except Exception:
            logger.debug("offline plate solve failed", exc_info=True)
        return None, None

    def _run_workflow_color(self):
        """Workflow step 5: colour-calibrate the stacked result (star WB or
        Gaia PCC — the same backend the Post-process panel uses)."""
        source = self.preview._current_path
        if source is None or not Path(source).exists():
            QMessageBox.information(
                self,
                "Colour Calibration",
                "No stacked result loaded. Run the stack pipeline first.",
            )
            return
        method = self.post_panel.current_config().get("color_method", "none")
        if method == "none":
            method = "star-wb"  # workflow step always calibrates (offline default)
        self.statusBar().showMessage(f"Colour calibration ({method}) ...")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from astrostack.color_calib import apply_post_colour

            wcs, plate_rms = (
                self._current_wcs_with_rms(source)
                if method == "pcc"
                else (None, None)
            )
            output, used = apply_post_colour(
                source, source, method=method, wcs=wcs,
                plate_rms_arcsec=plate_rms, overwrite=True,
            )
            self.log.append(f"Colour calibration: {used}")
            self.statusBar().showMessage(
                f"Colour calibration ({used}) written: {Path(output).name}", 6000
            )
            self.preview.show_fits(output)
        except Exception as exc:
            logger.error("Colour calibration failed", exc_info=True)
            QMessageBox.critical(self, "Colour calibration", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def _run_workflow_denoise(self):
        """Workflow step 6: AI denoise (ONNX N2V) on the stacked result."""
        source = self.preview._current_path
        if source is None or not Path(source).exists():
            QMessageBox.information(
                self,
                "AI Denoise",
                "No stacked result loaded. Run the stack pipeline first.",
            )
            return
        worker = getattr(self, "_denoise_worker", None)
        if worker is not None and worker.isRunning():
            return
        self.workflow.buttons["denoise"].setEnabled(False)
        self.statusBar().showMessage("AI denoise (ONNX) running …")
        worker = OnnxDenoiseWorker(source, self)
        self._denoise_worker = worker
        worker.finished_ok.connect(self._on_denoise_done)
        worker.failed.connect(self._on_denoise_failed)
        worker.start()

    @Slot(object)
    def _on_denoise_done(self, result_path: Path):
        self.workflow.buttons["denoise"].setEnabled(True)
        self.log.append(f"AI denoise (ONNX) → {result_path}")
        self.preview.show_fits(result_path)
        QApplication.processEvents()
        array = self.preview.get_linear_array()
        if array is not None:
            self.histogram.update_histogram(array)
        self.statusBar().showMessage(
            f"AI denoise written: {result_path.name}", 6000
        )

    @Slot(str)
    def _on_denoise_failed(self, message: str):
        self.workflow.buttons["denoise"].setEnabled(True)
        self.statusBar().showMessage("AI denoise failed", 6000)
        self.log.append(f"AI denoise error:\n{message}")
        QMessageBox.critical(self, "AI denoise", message)

    @Slot()
    def _run_optics_qa(self):
        """Analyze the currently previewed FITS (tilt/aberration/stars)."""
        path = getattr(self.preview, "_current_path", None)
        if path is None or not Path(path).exists():
            self.statusBar().showMessage(
                "Optics QA: mở một file FITS (stack) trước", 5000)
            return
        self.log.append(f"Optics QA: analyzing {Path(path).name}")
        self.optics_panel.run(Path(path))

    # ---- actions ----------------------------------------------------------
    def _open_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select FITS Directory")
        if dir_path:
            self.file_panel.load_directory(Path(dir_path))

    def _open_result_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open FITS result", "", "FITS files (*.fits *.fit);;All files (*)"
        )
        if path:
            p = Path(path)
            self.preview.show_fits(p)
            QApplication.processEvents()
            array = self.preview.get_linear_array()
            if array is not None:
                self.histogram.update_histogram(array)

    @Slot(list)
    def _on_files_loaded(self, files: list):
        self._files = files
        self.log.append(f"Loaded {len(files)} FITS files")
        try:
            from astrostack.pilot.run import estimate_for_files

            est, est_dict = estimate_for_files(files, with_services=True)
            self.session_doc.pre_run_estimate = est_dict
            if est is not None:
                line = est.status_line()
                self.processing.estimate_label.setText(line)
                self.processing.estimate_label.setVisible(True)
                self.statusBar().showMessage(f"{len(files)} frames loaded — {line}")
            else:
                self.processing.estimate_label.setVisible(False)
                self.statusBar().showMessage(f"{len(files)} frames loaded — assess quality or run pipeline")
        except Exception as exc:
            self.processing.estimate_label.setVisible(False)
            self.statusBar().showMessage(f"{len(files)} frames loaded ({exc})")
        if hasattr(self, "rules_panel"):
            self.rules_panel.refresh()

    @Slot(Path)
    def _on_file_selected(self, path: Path):
        """Handle file selection - update preview and histogram."""
        try:
            self.preview.show_fits(path)
            # Histogram the LINEAR data, not the stretched preview: the
            # stretch is a display mapping, histogramming it would show the
            # curve instead of the photons.
            QApplication.processEvents()
            array = self.preview.get_linear_array()
            if array is not None:
                self.histogram.update_histogram(array)
        except Exception as exc:
            logger.error(f"Failed to update preview/histogram: {exc}", exc_info=True)

    @Slot()
    def _start_quality(self):
        try:
            logger.info(f"_start_quality called, files={len(self._files)}")
            if not self._files:
                self.statusBar().showMessage("No files loaded")
                logger.warning("No files loaded")
                return
            if self._quality_worker and self._quality_worker.isRunning():
                logger.warning("Quality worker already running")
                return
            use_gpu = self.processing.gpu_check.isChecked()
            logger.info(f"Starting quality assessment: {len(self._files)} files, GPU={use_gpu}")
            self.log.append(f"Starting quality assessment on {len(self._files)} frames…")
            self._quality_worker = QualityWorker(self._files, use_gpu=use_gpu, parent=self)
            self._quality_worker.progress.connect(
                lambda i, n, name: self.statusBar().showMessage(f"Quality {i+1}/{n}: {name}")
            )
            self._quality_worker.row_ready.connect(self.file_panel.set_quality)
            self._quality_worker.finished_ok.connect(
                lambda: self.statusBar().showMessage("Quality assessment complete")
            )
            self._quality_worker.failed.connect(self._on_error)
            self._quality_worker.start()
            logger.info("Quality worker started")
        except Exception as exc:
            logger.exception("Failed to start quality assessment")
            self.log.append(f"ERROR: {exc}")
            QMessageBox.critical(self, "Error", f"Failed to start quality assessment:\n{exc}")

    @staticmethod
    def _palette_value(text: str) -> Optional[str]:
        # "auto" -> None (AI agent decides), "none" -> "NONE" (explicitly
        # disabled), otherwise the palette name itself.
        if text == "auto":
            return None
        if text == "none":
            return "NONE"
        return text.upper()

    @Slot(dict)
    def _start_processing(self, cfg: dict):
        if not self._files:
            self.statusBar().showMessage("No files loaded")
            return
        if self._process_worker and self._process_worker.isRunning():
            return

        # AI suggestion: display workflow before running
        if cfg.get("use_ai"):
            self._show_ai_workflow()

        out_dir = self.file_panel.current_dir or Path.home()
        astrostack_dir = out_dir / "astrostack_output"
        astrostack_dir.mkdir(exist_ok=True)
        default_out = astrostack_dir / "stacked.fits"

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save stacked output", str(default_out), "FITS (*.fits);;All files (*)"
        )
        if not out_path:
            return
        self._output_path = Path(out_path)

        self.log.append(
            f"Starting pipeline: {len(self._files)} frames, "
            f"mode={cfg['mode']}, stack={cfg['stacking']}, reg={cfg['registration']}, "
            f"q≥{cfg['quality_threshold']}"
        )
        self.processing.set_running(True)

        self._process_worker = ProcessWorker(
            files=self._files,
            output=self._output_path,
            mode=cfg["mode"],
            quality_threshold=cfg["quality_threshold"],
            stacking_method=cfg["stacking"],
            registration_method=cfg["registration"],
            cfa_pattern=cfg.get("cfa_pattern"),
            export_format=cfg.get("export", "jpg"),
            use_drizzle=bool(cfg.get("drizzle", False)),
            use_gpu=bool(cfg.get("use_gpu", True)),
            warm_fraction=float(cfg.get("warm_fraction", 0.4)),
            cfa_split=bool(cfg.get("cfa_split", False)),
            narrowband_palette=self._palette_value(cfg.get("palette", "auto")),
            catalog_assisted_registration=bool(
                cfg.get("catalog_assisted_registration", False)
            ),
            auto_finish=bool(cfg.get("auto_finish", True)),
            finish_denoiser=str(cfg.get("finish_denoiser", "auto")),
            nafnet_starless=bool(cfg.get("nafnet_starless", False)),
            export_starless=bool(cfg.get("export_starless", False)),
            spatial_deconv=bool(cfg.get("spatial_deconv", False)),
            pinned=set(cfg.get("pinned", ())),
            parent=self,
        )
        self._process_worker.progress.connect(self.processing.set_progress)
        self._process_worker.finished_ok.connect(self._on_process_done)
        self._process_worker.failed.connect(self._on_process_error)
        self._process_worker.start()

    @Slot()
    def _stop_processing(self):
        for worker in (self._process_worker, self._quality_worker):
            if worker and worker.isRunning():
                worker.requestInterruption()
                worker.wait(5000)
        self.processing.set_running(False)
        self.log.append("Processing stopped by user")

    @Slot(object)
    def _on_process_done(self, result):
        if hasattr(self, "session_doc") and getattr(result, "run_result", None) is not None:
            self.session_doc.record_run(result.run_result)
        if hasattr(self, "rules_panel"):
            self.rules_panel.refresh()
        self.processing.set_running(False)
        self.processing.set_progress("Done", 1.0)
        services = getattr(getattr(result, "run_result", None), "services", None)
        finish_path = getattr(services, "finish_path", None) if services is not None else None
        display_path = self._output_path
        if finish_path is not None and Path(finish_path).exists():
            display_path = Path(finish_path)
        self.log.append(
            f"Stack complete: {result.processed_count} used, "
            f"{result.rejected_count} rejected, "
            f"{result.processing_time:.1f}s → {self._output_path}"
            + (f" (preview: {display_path.name})"
               if display_path and display_path != self._output_path else "")
        )
        starless_paths = getattr(services, "starless_export_paths", ()) if services is not None else ()
        if starless_paths:
            self.log.append(
                "Starless export: " + ", ".join(Path(p).name for p in starless_paths)
            )
        if display_path and display_path.exists():
            self.preview.show_fits(display_path)
            QApplication.processEvents()
            array = self.preview.get_linear_array()
            if array is not None:
                self.histogram.update_histogram(array)
        self.statusBar().showMessage("Pipeline complete — result shown in preview")

    # ---- 1-Click AI Auto-Enhance (non-destructive macro pipeline) ---------
    def _show_ai_tweaks(self):
        """Open the Manual Tweaks dialog pre-filled with the last used params.

        On "Run with tweaks" the AI pipeline is re-run with the tweaked
        kwargs via ``_start_ai_enhance(tweaks=...)``.
        """
        output_path = getattr(self, "_output_path", None)
        source = Path(output_path) if output_path else None
        if source is None or not source.exists():
            QMessageBox.information(
                self,
                "AI Auto-Enhance",
                "No stacked result yet — run the pipeline first.",
            )
            return
        from astrostack.gui.ai_tweaks import AiTweaksDialog

        dialog = AiTweaksDialog(dict(getattr(self, "_ai_last_params", {})), self)
        if dialog.exec() == AiTweaksDialog.DialogCode.Accepted:
            self._start_ai_enhance(tweaks=dialog.values())

    def _start_ai_enhance(self, tweaks: Optional[dict] = None):
        output_path = getattr(self, "_output_path", None)
        source = Path(output_path) if output_path else None
        if source is None or not source.exists():
            QMessageBox.information(
                self,
                "AI Auto-Enhance",
                "No stacked result yet — run the pipeline first.",
            )
            return
        for key in ("ai", "ai_tweaks"):
            button = self.workflow.buttons.get(key)
            if button is not None:
                button.setEnabled(False)
        self.statusBar().showMessage("AI Auto-Enhance running …")
        worker = AIEnhanceWorker(source, tweaks or {}, self)
        self._ai_worker = worker
        worker.finished_ok.connect(self._on_ai_done)
        worker.failed.connect(self._on_ai_failed)
        worker.start()

    @Slot(object)
    def _on_ai_done(self, result_path: Path):
        self._set_ai_buttons_enabled(True)
        # Remember the exact params this run used (worker carries them back).
        worker = getattr(self, "_ai_worker", None)
        if worker is not None:
            self._ai_last_params = dict(getattr(worker, "params", {}))
        self.log.append(f"AI Auto-Enhance → {result_path}")
        self.preview.show_fits(result_path)
        QApplication.processEvents()
        array = self.preview.get_linear_array()
        if array is not None:
            self.histogram.update_histogram(array)
        self.statusBar().showMessage(f"AI Auto-Enhance written: {result_path.name}", 6000)

    @Slot(str)
    def _on_ai_failed(self, message: str):
        self._set_ai_buttons_enabled(True)
        self.statusBar().showMessage("AI Auto-Enhance failed", 6000)
        self.log.append(f"AI Auto-Enhance error:\n{message}")
        QMessageBox.critical(self, "AI Auto-Enhance", message)

    def _set_ai_buttons_enabled(self, enabled: bool):
        for key in ("ai", "ai_tweaks"):
            button = self.workflow.buttons.get(key)
            if button is not None:
                button.setEnabled(enabled)

    @Slot(str)
    def _on_process_error(self, tb: str):
        self.processing.set_running(False)
        self.processing.set_progress("Failed", 0.0)
        self.log.append(f"Pipeline error:\n{tb}")
        QMessageBox.critical(self, "Processing error", tb.splitlines()[-1] if tb else "Unknown error")

    @Slot(str)
    def _on_error(self, tb: str):
        self.log.append(f"Error:\n{tb}")

    # These actions operate on the preview image but must run on the main
    # window because they update workflow/log/status widgets.
    def _run_optics_map(self, mode: str):
        return PreviewPanel._run_optics_map(self, mode)

    def _on_star_size_click(self, scene_x: float, scene_y: float):
        return PreviewPanel._on_star_size_click(self, scene_x, scene_y)

    def _gaia_label_for_pixel(self, x: float, y: float) -> str:
        return PreviewPanel._gaia_label_for_pixel(self, x, y)

    def _download_gaia_field(self):
        return PreviewPanel._download_gaia_field(self)

    def _show_ai_workflow(self):
        """Display the concrete recommendation used by automatic processing."""
        if not self.file_panel.current_dir:
            self.processing.workflow_text.setPlainText("Please select a folder first")
            return

        self.processing.workflow_text.setPlainText("Analyzing dataset...")
        QApplication.processEvents()

        try:
            from astrostack.ai.agent import ImageAnalyzer, recommend_config

            analyzer = ImageAnalyzer()
            analysis = analyzer.analyze_dataset(self.file_panel.current_dir)
            recommendation = recommend_config(analysis)

            lines = [
                f"Dataset: {analysis['n_files']} files "
                f"(lights={analysis['has_lights']}, bias={analysis['has_bias']}, "
                f"dark={analysis['has_dark']}, flat={analysis['has_flat']})",
                "",
                "Selected automatic configuration:",
            ]
            lines.extend(
                f"  • {reason}" for reason in recommendation.get("reasons", [])
            )
            self.processing.workflow_text.setPlainText("\n".join(lines))
        except Exception as exc:
            logger.exception("AI workflow analysis failed")
            self.processing.workflow_text.setPlainText(f"AI analysis failed: {exc}\n\nCheck logs for details")

    def _about(self):
        QMessageBox.about(
            self,
            "About AstroStack",
            "AstroStack v0.1.0\n\n"
            "AI-Powered Astronomical Image Processor\n\n"
            "Quality scoring (FWHM · SNR · saturation)\n"
            "Star-based registration (RANSAC)\n"
            "Sigma-clip / median / weighted stacking\n\n"
            "Built with PySide6, NumPy, Astropy, SciPy, OpenCV",
        )

    def _test_catalog(self):
        from PySide6.QtWidgets import QMessageBox
        from astrostack.celestial.catalogs.loader import CatalogLoader
        try:
            loader = CatalogLoader()
            stars = loader.load_stars(mag_limit=8.0)
            messier = loader.load_messier()
            ngc = loader.load_ngc(mag_limit=12.0)
            msg = (
                f"Catalog OK\\n"
                f"Stars (mag<=8): {len(stars)}\\n"
                f"Messier: {len(messier)}\\n"
                f"NGC (mag<=12): {len(ngc)}\\n"
                f"Data dir: {loader.data_dir}"
            )
            QMessageBox.information(self, "Catalog Test", msg)
        except Exception as exc:
            QMessageBox.critical(self, "Catalog Test Failed", str(exc))

    def _open_settings(self):
        from astrostack.gui.settings_dialog import SettingsDialog
        dlg = SettingsDialog(self)
        dlg.exec()

    def _plate_solve_online(self):
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        from astrostack.gui.settings_dialog import load_config
        from astrostack.celestial.astrometry_net import solve_image_online, RequestError

        config = load_config()
        api_key = config.get("an_api_key", "")
        if not api_key:
            QMessageBox.critical(self, "Error", "No API key configured. Open Settings first.")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select image to solve", "", "Images (*.fits *.png *.jpg *.jpeg)"
        )
        if not file_path:
            return
        self.statusBar().showMessage("Uploading to Astrometry.net…", 0)
        try:
            result = solve_image_online(file_path, api_key)
            QMessageBox.information(self, "Plate Solve", f"Job {result['job_id']}: {result['status'].get('status')}")
            self.statusBar().showMessage("Plate solve done", 5000)
        except Exception as exc:
            QMessageBox.critical(self, "Plate Solve Failed", str(exc))
            self.statusBar().showMessage("Plate solve failed", 5000)

    def _check_tilt_aberration(self):
        from PySide6.QtWidgets import QMessageBox
        from astrostack.quality.tilt import detect_tilt
        from astrostack.quality.aberration import detect_aberration
        arr = self.preview.get_linear_array()
        if arr is None:
            QMessageBox.warning(self, "Tilt/Aberration", "No image loaded.")
            return
        img = np.asarray(arr, dtype=np.float32)
        if img.ndim == 3:
            img = img.mean(axis=2) if img.shape[2] == 3 else img[..., 0]
        t = detect_tilt(img)
        a = detect_aberration(img)
        msg = (
            f"Tilt: angle={t['tilt_angle_deg']:.2f}°, R²={t['r_squared']:.2f}, "
            f"{'TILTED' if t['tilted'] else 'OK'} ({t['n_stars']} stars)\n"
            f"Aberration: mean ecc={a['mean_eccentricity']:.3f}, "
            f"coma={a['coma_score']:.2f}, astig={a['astigmatism_score']:.3f}, "
            f"{'ABERRATED' if a['aberrated'] else 'OK'} ({a['n_stars']} stars)"
        )
        QMessageBox.information(self, "Tilt & Aberration", msg)
        self.statusBar().showMessage(msg.split(chr(10))[0], 5000)

    def closeEvent(self, event):
        for worker in (self._process_worker, self._quality_worker):
            if worker and worker.isRunning():
                worker.requestInterruption()
                if not worker.wait(5000):
                    logger.warning("GUI worker did not stop within 5s; leaving it running")
        event.accept()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Launch the AstroStack GUI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    app = QApplication(sys.argv)
    app.setApplicationName("AstroStack")
    app.setOrganizationName("AstroStack")
    window = AstroStackMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
