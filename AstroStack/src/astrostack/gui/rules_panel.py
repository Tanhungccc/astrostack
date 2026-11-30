"""Rules & Provenance panel for AstroStack GUI (AP-14 Step 3)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from astrostack.gui.session_state import SessionDocument

_STATUS_LABEL = {
    "applied": "APPLIED",
    "not_applied": "NOT_APPLIED",
    "skipped": "SKIPPED",
    "not_reached": "Not reached",
    "failed": "FAILED",
}


class RulesPanel(QWidget):
    """Displays the actual execution flowchart, decided_by provenance,
    NOT_APPLIED flags, and Not reached stages from ``SessionDocument``."""

    def __init__(self, session_doc: SessionDocument, parent=None):
        super().__init__(parent)
        self.session_doc = session_doc

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.summary_label = QLabel("Chưa có lượt chạy nào — mọi bước đang ở trạng thái Not reached.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color: #c8c8c8;")
        layout.addWidget(self.summary_label)

        self.estimate_label = QLabel("")
        self.estimate_label.setWordWrap(True)
        self.estimate_label.setStyleSheet("color: #9dc3e6;")
        layout.addWidget(self.estimate_label)

        self.not_applied_label = QLabel("")
        self.not_applied_label.setWordWrap(True)
        self.not_applied_label.setStyleSheet("color: #f0b429; font-weight: bold;")
        self.not_applied_label.setVisible(False)
        layout.addWidget(self.not_applied_label)

        flow_title = QLabel("<b>Pipeline Flowchart</b>")
        layout.addWidget(flow_title)

        self.flow_table = QTableWidget(0, 3)
        self.flow_table.setHorizontalHeaderLabels(["Stage", "Status", "Detail"])
        self.flow_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.flow_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.flow_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.flow_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.flow_table.verticalHeader().setVisible(False)
        layout.addWidget(self.flow_table)

        dec_title = QLabel("<b>Plan Decisions &amp; Provenance</b>")
        layout.addWidget(dec_title)

        self.decisions_table = QTableWidget(0, 5)
        self.decisions_table.setHorizontalHeaderLabels(
            ["Field", "Value", "Decided by", "Applied", "Reason"]
        )
        self.decisions_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.decisions_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.decisions_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.decisions_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.decisions_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.decisions_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.decisions_table.verticalHeader().setVisible(False)
        layout.addWidget(self.decisions_table)

        left_title = QLabel("<b>Excluded / Left-Out Frames (left_out_by)</b>")
        layout.addWidget(left_title)

        self.left_out_table = QTableWidget(0, 3)
        self.left_out_table.setHorizontalHeaderLabels(["Frame", "By", "Reason"])
        self.left_out_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.left_out_table.setColumnWidth(0, 150)
        self.left_out_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.left_out_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.left_out_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.left_out_table.verticalHeader().setVisible(False)
        self.left_out_table.setMaximumHeight(140)
        layout.addWidget(self.left_out_table)

        self.refresh()

    def refresh(self) -> None:
        self.estimate_label.setText(self.session_doc.build_estimate_summary())
        flow = self.session_doc.build_rules_flow()
        self.flow_table.setRowCount(len(flow))
        for row_idx, node in enumerate(flow):
            status_text = _STATUS_LABEL.get(node["status"], str(node["status"]))
            self.flow_table.setItem(row_idx, 0, QTableWidgetItem(node["stage"]))
            self.flow_table.setItem(row_idx, 1, QTableWidgetItem(status_text))
            self.flow_table.setItem(row_idx, 2, QTableWidgetItem(node["detail"]))

        decisions = self.session_doc.build_decision_rows()
        self.decisions_table.setRowCount(len(decisions))
        not_applied_fields: list[str] = []
        for row_idx, dec in enumerate(decisions):
            applied_str = "YES" if dec["applied"] else "NOT_APPLIED"
            if not dec["applied"]:
                not_applied_fields.append(dec["field"])
            self.decisions_table.setItem(row_idx, 0, QTableWidgetItem(dec["field"]))
            self.decisions_table.setItem(row_idx, 1, QTableWidgetItem(str(dec["value"])))
            self.decisions_table.setItem(row_idx, 2, QTableWidgetItem(dec["decided_by"]))
            self.decisions_table.setItem(row_idx, 3, QTableWidgetItem(applied_str))
            self.decisions_table.setItem(row_idx, 4, QTableWidgetItem(dec["reason"]))

        left_rows = self.session_doc.build_left_out_rows()
        self.left_out_table.setRowCount(len(left_rows))
        for row_idx, lr in enumerate(left_rows):
            f_it = QTableWidgetItem(lr["frame"])
            f_it.setToolTip(lr["frame"])
            b_it = QTableWidgetItem(lr["by"])
            r_it = QTableWidgetItem(lr["reason"])
            r_it.setToolTip(lr["reason"])
            self.left_out_table.setItem(row_idx, 0, f_it)
            self.left_out_table.setItem(row_idx, 1, b_it)
            self.left_out_table.setItem(row_idx, 2, r_it)

        if self.session_doc.last_run_result is None:
            self.summary_label.setText(
                f"Mode: {self.session_doc.view_mode} · Chưa có lượt chạy nào (Not reached)."
            )
            self.not_applied_label.setVisible(False)
        else:
            pins = ", ".join(sorted(self.session_doc.pinned)) or "none"
            self.summary_label.setText(
                f"Mode: {self.session_doc.view_mode} · User pins: [{pins}]"
            )
            if not_applied_fields:
                self.not_applied_label.setText(
                    "NOT_APPLIED: " + ", ".join(not_applied_fields)
                )
                self.not_applied_label.setVisible(True)
            else:
                self.not_applied_label.setVisible(False)
