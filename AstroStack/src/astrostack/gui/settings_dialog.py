"""Settings dialog for AstroStack GUI (API keys, etc.)."""
from __future__ import annotations

import json
import os
from typing import Dict

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QMessageBox,
)

CONFIG_FILE = os.path.join(os.path.expanduser("~"), ".astrostack_config.json")


def load_config() -> Dict:
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_config(config_data: Dict) -> None:
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=4)


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AstroStack Settings")
        self.setMinimumWidth(420)
        self.config = load_config()

        layout = QVBoxLayout(self)
        api_layout = QHBoxLayout()
        api_label = QLabel("Astrometry.net API Key:")
        self.api_input = QLineEdit()
        self.api_input.setText(self.config.get("an_api_key", ""))
        self.api_input.setPlaceholderText("16-char API key")
        api_layout.addWidget(api_label)
        api_layout.addWidget(self.api_input)
        layout.addLayout(api_layout)

        btn_layout = QHBoxLayout()
        self.btn_save = QPushButton("Save")
        self.btn_cancel = QPushButton("Cancel")
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_save)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)

        self.btn_save.clicked.connect(self.save_and_close)
        self.btn_cancel.clicked.connect(self.reject)

    def save_and_close(self):
        new_key = self.api_input.text().strip()
        if new_key and len(new_key) < 10:
            QMessageBox.warning(self, "Error", "API key looks too short.")
            return
        self.config["an_api_key"] = new_key
        save_config(self.config)
        self.accept()
