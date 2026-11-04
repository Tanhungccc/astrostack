"""Manual tweaks dialog for the 1-Click AI Auto-Enhance pipeline.

Lets the user review and adjust the keyword parameters that
``astrostack.auto_optimize.auto_optimize`` used on the last run, then
re-run with the tweaked values.  ``values()`` returns a kwargs dict that
can be passed straight to ``auto_optimize(**values)``.
"""
from __future__ import annotations

import inspect
from typing import Optional

from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)


def _auto_optimize_defaults() -> dict:
    """Read-only snapshot of ``auto_optimize``'s keyword defaults."""
    from astrostack.auto_optimize import auto_optimize

    return {
        name: p.default
        for name, p in inspect.signature(auto_optimize).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


# Per-parameter control spec: (kind, min, max[, step]).
_PARAM_SPECS: dict[str, tuple] = {
    "crop_margin": ("int", 0, 64),
    "sigma": ("float", 0.5, 8.0, 0.1),
    "stretch_factor": ("float", 1.0, 20.0, 0.5),
    "midtones": ("float", 0.05, 0.8, 0.01),
    "star_percentile": ("float", 90.0, 99.99, 0.01),
    "deconv_iterations": ("int", 0, 50),
}

_LABELS: dict[str, str] = {
    "crop_margin": "Crop margin (px)",
    "sigma": "ABE sigma clip",
    "stretch_factor": "Stretch factor",
    "midtones": "Midtones",
    "star_percentile": "Star percentile (%)",
    "deconv_iterations": "Deconv iterations (0 = off)",
}

_FLOAT_DECIMALS: dict[str, int] = {
    "sigma": 1,
    "stretch_factor": 1,
    "midtones": 2,
    "star_percentile": 2,
}


class AiTweaksDialog(QDialog):
    """Small form to review/adjust the ``auto_optimize`` parameters.

    Pre-filled with ``values`` (the last used parameters); when ``values``
    is None — or a key is missing — the module defaults of
    ``auto_optimize`` are shown.  ``values()`` returns the current form
    state as an ``auto_optimize`` kwargs dict, with ``enable_deconv``
    derived from ``deconv_iterations`` (0 disables deconvolution).
    """

    def __init__(self, values: Optional[dict] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI Auto-Enhance — Manual Tweaks")
        self.setModal(True)
        self.resize(380, 280)

        defaults = _auto_optimize_defaults()
        used = dict(values or {})
        self._baseline: dict[str, float] = {}
        for name in _PARAM_SPECS:
            if name in used:
                self._baseline[name] = float(used[name])
            else:
                self._baseline[name] = float(defaults.get(name, 0.0))

        self.spins: dict[str, object] = {}

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for name, spec in _PARAM_SPECS.items():
            spin = self._make_spin(name, spec, self._baseline[name])
            self.spins[name] = spin
            form.addRow(QLabel(_LABELS[name]), spin)

        run_btn = QPushButton("Run with tweaks")
        run_btn.setDefault(True)
        run_btn.clicked.connect(self.accept)
        reset_btn = QPushButton("Reset to last AI defaults")
        reset_btn.clicked.connect(self.reset_to_defaults)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addWidget(run_btn)
        buttons.addWidget(reset_btn)
        buttons.addWidget(cancel_btn)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addStretch(1)
        layout.addLayout(buttons)

    @staticmethod
    def _make_spin(name: str, spec: tuple, value: float):
        if spec[0] == "int":
            spin = QSpinBox()
            spin.setRange(int(spec[1]), int(spec[2]))
            spin.setValue(int(value))
        else:
            spin = QDoubleSpinBox()
            spin.setRange(float(spec[1]), float(spec[2]))
            spin.setSingleStep(float(spec[3]))
            spin.setDecimals(_FLOAT_DECIMALS.get(name, 2))
            spin.setValue(float(value))
        return spin

    def reset_to_defaults(self) -> None:
        """Restore the values the dialog was opened with (last used)."""
        for name, spin in self.spins.items():
            if isinstance(spin, QSpinBox):
                spin.setValue(int(self._baseline[name]))
            else:
                spin.setValue(self._baseline[name])

    def values(self) -> dict:
        """Current form state as ``auto_optimize`` kwargs."""
        deconv = int(self.spins["deconv_iterations"].value())  # type: ignore[union-attr]
        return {
            "crop_margin": int(self.spins["crop_margin"].value()),  # type: ignore[union-attr]
            "sigma": float(self.spins["sigma"].value()),  # type: ignore[union-attr]
            "stretch_factor": float(self.spins["stretch_factor"].value()),  # type: ignore[union-attr]
            "midtones": float(self.spins["midtones"].value()),  # type: ignore[union-attr]
            "star_percentile": float(self.spins["star_percentile"].value()),  # type: ignore[union-attr]
            "deconv_iterations": deconv,
            "enable_deconv": bool(deconv > 0),
        }
