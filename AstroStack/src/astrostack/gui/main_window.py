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
from typing import Optional, List, Tuple

import numpy as np
from astropy.io import fits
from astropy.visualization import ZScaleInterval

from PySide6.QtCore import (
    QObject, Qt, QThread, Signal, Slot, QSize, QPointF, QRectF,
)
from PySide6.QtGui import (
    QAction, QImage, QKeySequence, QPainter, QPixmap, QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDockWidget, QFileDialog,
    QFormLayout, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSplitter, QStatusBar, QTableWidget,
    QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget, QTabWidget,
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

def _fits_to_display_array(
    data: np.ndarray,
    stretch: str = "asinh",
    asinh_q: float = 8.0,
    percentile: float = 99.5,
    apply_negative_shift: bool = True,
    mtf_midtones: float = 0.12,
) -> np.ndarray:
    """Normalize a FITS array to uint8 for display."""
    data = np.asarray(data, dtype=np.float64)

    # Background extraction for grayscale: subtract sky pedestal.
    finite = data[np.isfinite(data)]
    if finite.size:
        thresh = np.percentile(finite, 25.0)
        sky = finite[finite <= thresh]
        bg = float(np.median(sky)) if sky.size else float(np.median(finite))
        data = data - bg

    # Handle negative values by shifting (per-image, for grayscale/mono).
    if apply_negative_shift and np.any(data < 0):
        data = data - np.nanmin(data)

    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint8)

    # Use percentile-based scaling for better contrast. A higher black point
    # (5th percentile) keeps the sky background dark so faint nebula/galaxy
    # structure is not washed out by the negative tail.
    try:
        lo = np.percentile(finite, 5.0)
        hi = np.percentile(finite, percentile)
    except Exception:
        lo, hi = float(finite.min()), float(finite.max())

    if hi <= lo:
        hi = lo + 1.0

    normalized = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)

    if stretch == "asinh":
        q = max(asinh_q, 1e-6)
        normalized = np.arcsinh(q * normalized) / np.arcsinh(q)
    elif stretch == "mtf":
        mid = float(np.clip(mtf_midtones, 1e-6, 1.0 - 1e-6))
        num = (mid - 1.0) * normalized
        den = (2.0 * mid - 1.0) * normalized - mid
        normalized = np.clip(num / np.where(np.abs(den) < 1e-9, 1e-9, den), 0.0, 1.0)

    return np.rint(normalized * 255.0).astype(np.uint8)


def _load_fits_preview(
    path: Path,
    max_dim: int = 2048,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    mtf_midtones: float = 0.12,
    cfa_pattern_override: str | None = None,
) -> np.ndarray:
    """Load FITS and return a uint8 display array (H, W) or (H, W, 3)."""
    from astrostack.fits_io import detect_cfa_pattern
    from astrostack.cfa import debayer_any_pattern

    with fits.open(path, mode="readonly", memmap=False) as hdul:
        data = None
        header = None
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                data = hdu.data
                header = hdu.header
                break
        if data is None:
            raise ValueError("No image data in FITS file")

        # Detect CFA pattern and debayer if needed
        pattern = (
            detect_cfa_pattern(header, override=cfa_pattern_override)
            if header is not None else None
        )
        if pattern and np.asarray(data).ndim == 2:
            try:
                logger.info(f"Debayering {pattern} pattern")
                data = debayer_any_pattern(np.asarray(data).astype(np.float32), pattern)
            except Exception as e:
                logger.warning(f"Debayer failed ({e}), using grayscale")
                # Fallback to grayscale if debayer fails
                pass

    data = np.asarray(data, dtype=np.float32)

    # Downsample for very large images
    if data.ndim >= 2 and max(data.shape[:2]) > max_dim:
        step = int(np.ceil(max(data.shape[:2]) / max_dim))
        if data.ndim == 2:
            data = data[::step, ::step]
        else:
            data = data[::step, ::step, :] if data.shape[2] <= 4 else data[:, ::step, ::step]

    # Handle different array shapes
    if data.ndim == 2:
        # Grayscale
        return _fits_to_display_array(data, stretch, asinh_q, mtf_midtones=mtf_midtones)
    elif data.ndim == 3:
        # Color image - use a SHARED (luminance-based) stretch so the
        # relative channel balance (colors) is preserved instead of each
        # channel being stretched independently (which causes color casts).
        if data.shape[2] == 1:
            # (H, W, 1) - squeeze to 2D
            return _fits_to_display_array(data[..., 0], stretch, asinh_q)
        if data.shape[0] == 3:
            arr = np.transpose(np.asarray(data, dtype=np.float64), (1, 2, 0))  # (H, W, 3)
        elif data.shape[2] == 3:
            arr = np.asarray(data, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported FITS shape {data.shape}")

        # Background extraction: subtract per-channel sky pedestal so the
        # faint nebula/galaxy structure is not buried in the sky level.
        for c in range(3):
            ch = arr[..., c]
            finite = ch[np.isfinite(ch)]
            if finite.size:
                thresh = np.percentile(finite, 25.0)
                sky = finite[finite <= thresh]
                bg = float(np.median(sky)) if sky.size else float(np.median(finite))
                arr[..., c] = arr[..., c] - bg

        gmin = np.nanmin(arr)
        if gmin < 0:
            arr = arr - gmin

        # Common black/white points from luminance
        lum = arr.mean(axis=2)
        finite = lum[np.isfinite(lum)]
        if finite.size == 0:
            return np.zeros(arr.shape[:2] + (3,), dtype=np.uint8)
        try:
            lo = float(np.percentile(finite, 5.0))
            hi = float(np.percentile(finite, 99.5))
        except Exception:
            lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            hi = lo + 1.0

        normalized = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
        if stretch == "asinh":
            q = max(asinh_q, 1e-6)
            normalized = np.arcsinh(q * normalized) / np.arcsinh(q)
        elif stretch == "mtf":
            mid = float(np.clip(mtf_midtones, 1e-6, 1.0 - 1e-6))
            num = (mid - 1.0) * normalized
            den = (2.0 * mid - 1.0) * normalized - mid
            normalized = np.clip(num / np.where(np.abs(den) < 1e-9, 1e-9, den), 0.0, 1.0)
        out = np.rint(normalized * 255.0).astype(np.uint8)
        return out

    raise ValueError(f"Unsupported FITS shape {data.shape}")


def _array_to_qimage(array: np.ndarray) -> QImage:
    """Convert uint8 array to QImage."""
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

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self._zoom = 1.0

    def set_array(self, array: np.ndarray):
        """Display a uint8 array."""
        qimg = _array_to_qimage(array)
        pixmap = QPixmap.fromImage(qimg)
        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom = 1.0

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
    """Background thread: run the integrated pipeline."""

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

    def run(self):
        try:
            from astrostack.integration.pipeline import (
                IntegratedPipeline, ProcessingConfig, ProcessingMode,
                StackingMethod, RegistrationMethod,
            )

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
            }

            config = ProcessingConfig(
                mode=mode_map.get(self._mode, ProcessingMode.BALANCED),
                stacking_method=stack_map.get(self._stacking_method, StackingMethod.SIGMA_CLIP),
                registration_method=reg_map.get(self._registration_method, RegistrationMethod.AUTO),
                quality_threshold=self._quality_threshold,
                cfa_pattern_override=self._cfa_pattern,
                export_format=self._export_format,
                use_drizzle=self._use_drizzle,
                use_cuda=self._use_gpu,
            )
            pipeline = IntegratedPipeline(config)

            def cb(msg, frac):
                try:
                    self.progress.emit(str(msg), float(frac))
                    logger.debug(f"Progress: {msg} ({frac*100:.1f}%)")
                except Exception as e:
                    logger.warning(f"Progress callback error: {e}")

            logger.info(f"Starting pipeline with {len(self._files)} files")
            result = pipeline.process(self._files, output_path=self._output, progress_callback=cb)
            logger.info(f"Pipeline complete: {result.processed_count} processed")
            self.finished_ok.emit(result)
        except Exception as e:
            logger.exception("Pipeline failed")
            self.failed.emit(traceback.format_exc())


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


class ProcessingPanel(QWidget):
    """Processing configuration + start/stop controls."""

    process_requested = Signal(dict)
    stop_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        form = QFormLayout()

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["balanced", "fast", "best"])
        form.addRow("Mode:", self.mode_combo)

        self.stack_combo = QComboBox()
        self.stack_combo.addItems(["sigma_clip", "average", "median", "weighted"])
        form.addRow("Stacking:", self.stack_combo)

        self.reg_combo = QComboBox()
        self.reg_combo.addItems(["auto", "dft", "star"])
        self.reg_combo.setCurrentText("star")
        form.addRow("Registration:", self.reg_combo)

        self.cfa_combo = QComboBox()
        self.cfa_combo.addItems(["auto", "RGGB", "GRBG", "BGGR", "GBRG"])
        form.addRow("CFA override:", self.cfa_combo)

        self.export_combo = QComboBox()
        self.export_combo.addItems(["jpg", "png", "both", "none"])
        form.addRow("Preview export:", self.export_combo)

        self.qthresh_spin = QDoubleSpinBox()
        self.qthresh_spin.setRange(0.0, 100.0)
        self.qthresh_spin.setValue(0.0)
        self.qthresh_spin.setSingleStep(5.0)
        form.addRow("Quality ≥:", self.qthresh_spin)

        layout.addLayout(form)

        self.gpu_check = QCheckBox("Use NVIDIA GPU (CUDA)")
        self.gpu_check.setChecked(True)
        layout.addWidget(self.gpu_check)

        self.drizzle_check = QCheckBox("Optional 2x Drizzle")
        layout.addWidget(self.drizzle_check)

        self.ai_check = QCheckBox("AI workflow suggestion")
        layout.addWidget(self.ai_check)

        self.workflow_text = QTextEdit()
        self.workflow_text.setReadOnly(True)
        self.workflow_text.setPlaceholderText("Suggested workflow appears here…")
        self.workflow_text.setMaximumHeight(160)
        layout.addWidget(self.workflow_text)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        layout.addWidget(self.progress_bar)
        self.stage_label = QLabel("Idle")
        layout.addWidget(self.stage_label)

        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("▶  Process")
        self.run_btn.setStyleSheet("font-weight: bold")
        self.run_btn.clicked.connect(self._emit_run)
        btn_row.addWidget(self.run_btn)
        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested)
        btn_row.addWidget(self.stop_btn)
        layout.addLayout(btn_row)
        layout.addStretch()

    def _emit_run(self):
        self.process_requested.emit({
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
            "use_ai": self.ai_check.isChecked(),
            "use_gpu": self.gpu_check.isChecked(),
        })

    def set_running(self, running: bool):
        self.run_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

    def set_progress(self, stage: str, fraction: float):
        self.stage_label.setText(stage)
        self.progress_bar.setValue(int(fraction * 100))


class PreviewPanel(QWidget):
    """Preview panel: FITS display + stretch controls."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.view = ImageView()
        layout.addWidget(self.view, stretch=1)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Stretch:"))
        self.stretch_combo = QComboBox()
        self.stretch_combo.addItems(["linear", "asinh", "mtf"])
        self.stretch_combo.setCurrentText("linear")
        self.stretch_combo.currentTextChanged.connect(self._stretch_changed)
        controls.addWidget(self.stretch_combo)

        controls.addWidget(QLabel("q:"))
        self.q_spin = QDoubleSpinBox()
        self.q_spin.setRange(1.0, 20.0)
        self.q_spin.setValue(8.0)
        self.q_spin.setSingleStep(1.0)
        self.q_spin.valueChanged.connect(self._stretch_changed)
        controls.addWidget(self.q_spin)

        controls.addWidget(QLabel("CFA:"))
        self.cfa_combo = QComboBox()
        self.cfa_combo.addItems(["auto", "RGGB", "GRBG", "BGGR", "GBRG"])
        self.cfa_combo.currentTextChanged.connect(self._stretch_changed)
        controls.addWidget(self.cfa_combo)

        self.fit_btn = QPushButton("Fit")
        self.fit_btn.clicked.connect(lambda: self.view.reset_zoom())
        controls.addWidget(self.fit_btn)
        controls.addStretch()
        layout.addLayout(controls)

        self._current_path: Optional[Path] = None
        self._current_array: Optional[np.ndarray] = None

    def show_fits(self, path: Path):
        self._current_path = path
        self._render()

    def _render(self):
        if self._current_path is None:
            return
        try:
            stretch = self.stretch_combo.currentText()
            q_val = self.q_spin.value()
            cfa_override = (
                None if self.cfa_combo.currentText() == "auto"
                else self.cfa_combo.currentText()
            )
            array = _load_fits_preview(
                self._current_path,
                stretch=stretch,
                asinh_q=q_val,
                mtf_midtones=0.12,
                cfa_pattern_override=cfa_override,
            )
            self._current_array = array
            self.view.set_array(array)
        except Exception as exc:
            logger.error(f"Preview failed: {exc}", exc_info=True)
            self._current_array = None

    def _stretch_changed(self, *_):
        if self._current_path:
            self.show_fits(self._current_path)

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

    def update_histogram(self, data: np.ndarray):
        """Update histogram from image data."""
        if not HAS_MATPLOTLIB or self._canvas is None:
            return

        self._ax.clear()

        if data.ndim == 2:
            # Grayscale
            hist, bins = np.histogram(data.flatten(), bins=256, range=(0, 255))
            self._ax.fill_between(bins[:-1], hist, color='#6EE7B7', alpha=0.7, step='mid')
            self._ax.plot(bins[:-1], hist, color='#38BDF8', linewidth=1.5, drawstyle='steps-mid')
        elif data.ndim == 3 and data.shape[2] == 3:
            # RGB
            colors = [('#EF4444', '#FF6B6B'), ('#10B981', '#6EE7B7'), ('#3B82F6', '#60A5FA')]
            labels = ['R', 'G', 'B']
            for i, (fill_c, line_c) in enumerate(colors):
                hist, bins = np.histogram(data[..., i].flatten(), bins=256, range=(0, 255))
                self._ax.fill_between(bins[:-1], hist, color=fill_c, alpha=0.3, step='mid')
                self._ax.plot(bins[:-1], hist, color=line_c, linewidth=1.5,
                             drawstyle='steps-mid', label=labels[i])
            self._ax.legend(loc='upper right', fontsize=8, framealpha=0.8)

        self._ax.set_xlim(0, 255)
        self._ax.set_xlabel('Pixel Value', color='#d0d0d0', fontsize=9)
        self._ax.set_ylabel('Frequency', color='#d0d0d0', fontsize=9)
        self._ax.grid(True, alpha=0.2, color='#404040', linestyle='-', linewidth=0.5)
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

        # Central area: preview + right-side processing panel
        self.preview = PreviewPanel()

        self.processing = ProcessingPanel()
        proc_dock = QDockWidget("Processing", self)
        proc_dock.setWidget(self.processing)
        proc_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, proc_dock)

        self.file_panel = FilePanel()
        file_dock = QDockWidget("Frames", self)
        file_dock.setWidget(self.file_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, file_dock)

        self.log = LogPanel()
        log_dock = QDockWidget("Log", self)
        log_dock.setWidget(self.log)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, log_dock)

        self.histogram = HistogramPanel()
        hist_dock = QDockWidget("Histogram", self)
        hist_dock.setWidget(self.histogram)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, hist_dock)

        self.setCentralWidget(self.preview)

        self._make_menus()
        self._connect_signals()

        from astrostack.gpu import device_summary

        self._gpu_label = QLabel(device_summary())
        self._gpu_label.setStyleSheet("color: #4c9be8; padding-right: 8px;")
        self.statusBar().addPermanentWidget(self._gpu_label)
        self.statusBar().showMessage("Ready — open a folder of FITS frames to begin")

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

        m_help = mb.addMenu("&Help")
        about = QAction("&About", self)
        about.triggered.connect(self._about)
        m_help.addAction(about)

    # ---- signals ----------------------------------------------------------
    def _connect_signals(self):
        self.file_panel.directory_loaded.connect(self._on_files_loaded)
        self.file_panel.file_selected.connect(self._on_file_selected)
        self.file_panel.quality_requested.connect(self._start_quality)
        self.processing.process_requested.connect(self._start_processing)
        self.processing.stop_requested.connect(self._stop_processing)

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
            array = self.preview.get_current_array()
            if array is not None:
                self.histogram.update_histogram(array)

    @Slot(list)
    def _on_files_loaded(self, files: list):
        self._files = files
        self.log.append(f"Loaded {len(files)} FITS files")
        self.statusBar().showMessage(f"{len(files)} frames loaded — assess quality or run pipeline")

    @Slot(Path)
    def _on_file_selected(self, path: Path):
        """Handle file selection - update preview and histogram."""
        try:
            self.preview.show_fits(path)
            # Update histogram after a short delay to ensure preview is rendered
            QApplication.processEvents()
            array = self.preview.get_current_array()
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
                worker.terminate()
                worker.wait(2000)
        self.processing.set_running(False)
        self.log.append("Processing stopped by user")

    @Slot(object)
    def _on_process_done(self, result):
        self.processing.set_running(False)
        self.processing.set_progress("Done", 1.0)
        self.log.append(
            f"Stack complete: {result.processed_count} used, "
            f"{result.rejected_count} rejected, "
            f"{result.processing_time:.1f}s → {self._output_path}"
        )
        if self._output_path and self._output_path.exists():
            self.preview.show_fits(self._output_path)
            QApplication.processEvents()
            array = self.preview.get_current_array()
            if array is not None:
                self.histogram.update_histogram(array)
        self.statusBar().showMessage("Pipeline complete — result shown in preview")

    @Slot(str)
    def _on_process_error(self, tb: str):
        self.processing.set_running(False)
        self.processing.set_progress("Failed", 0.0)
        self.log.append(f"Pipeline error:\n{tb}")
        QMessageBox.critical(self, "Processing error", tb.splitlines()[-1] if tb else "Unknown error")

    @Slot(str)
    def _on_error(self, tb: str):
        self.log.append(f"Error:\n{tb}")

    def _show_ai_workflow(self):
        """Run the AI agent analyzer + planner and display the suggested workflow."""
        if not self.file_panel.current_dir:
            self.processing.workflow_text.setPlainText("Please select a folder first")
            return

        self.processing.workflow_text.setPlainText("Analyzing dataset...")
        QApplication.processEvents()

        try:
            from astrostack.ai.agent import ImageAnalyzer, WorkflowPlanner

            analyzer = ImageAnalyzer()
            analysis = analyzer.analyze_dataset(self.file_panel.current_dir)
            planner = WorkflowPlanner()
            workflow = planner.generate_workflow(analysis)

            lines = [
                f"Dataset: {analysis['n_files']} files "
                f"(lights={analysis['has_lights']}, bias={analysis['has_bias']}, "
                f"dark={analysis['has_dark']}, flat={analysis['has_flat']})",
                "",
                "Suggested workflow:",
            ]
            for step in workflow.steps:
                mark = "✓" if step.enabled else "○"
                lines.append(f"  {mark} {step.step_type.value}: {step.reason}")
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
            "DFT & star-based registration\n"
            "Sigma-clip / median / weighted stacking\n\n"
            "Built with PySide6, NumPy, Astropy, SciPy, OpenCV",
        )

    def closeEvent(self, event):
        for worker in (self._process_worker, self._quality_worker):
            if worker and worker.isRunning():
                worker.terminate()
                worker.wait(1000)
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
