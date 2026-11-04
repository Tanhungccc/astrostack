"""Workflow panel: numbered pipeline steps for AstroStack GUI."""
from __future__ import annotations

from pathlib import Path
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QLabel, QProgressBar, QFrame,
)
from PySide6.QtCore import Qt


class WorkflowPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        title = QLabel("<b>Workflow</b>")
        layout.addWidget(title)

        steps = [
            ("1. Load Images", "open"),
            ("2. Debayer (VNG)", "debayer"),
            ("3. Align (RANSAC)", "align"),
            ("4. Stack (Sigma Clip)", "stack"),
            ("5. Color Calibrate", "color"),
            ("6. AI Denoise (ONNX)", "denoise"),
            ("7. Deconvolution (MFBD)", "deconv"),
            ("8. Plate Solve & Annotate", "solve"),
            ("9. Star Size Map", "star_size"),
            ("10. Tilt Check", "tilt"),
            ("11. Aberration Check", "aberration"),
            ("12. Download Gaia DR3 Field", "gaia"),
            ("13. AI Auto-Enhance", "ai"),
        ]
        self.buttons = {}
        for label, key in steps:
            btn = QPushButton(label)
            btn.setStyleSheet("text-align: left; padding: 6px;")
            self.buttons[key] = btn
            layout.addWidget(btn)

        # Steps with no backend feature in this version are visibly disabled —
        # never leave an enabled button that does nothing.
        for key in ("debayer", "align", "deconv"):
            btn = self.buttons[key]
            btn.setEnabled(False)
            btn.setToolTip("Chưa có trong phiên bản này")

        # Secondary action for the AI step: manual tuning of the parameters
        # the AI chose (opens AiTweaksDialog from the main window).
        tweaks_btn = QPushButton("🛠 Manual Tweaks…")
        tweaks_btn.setStyleSheet("text-align: left; padding: 6px;")
        self.buttons["ai_tweaks"] = tweaks_btn
        layout.addWidget(tweaks_btn)

        layout.addStretch()

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #a0a0a0;")
        layout.addWidget(self.status)

    def set_status(self, text: str, frac: float = 0.0):
        self.status.setText(text)
        self.progress.setValue(int(frac * 100))
