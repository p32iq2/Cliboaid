"""Warning dialog: dismiss, request explanation, or request redaction."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from ..controller import WarningInfo
from ..dev import DEV_BANNER


class WarningDialog(QDialog):
    dismiss_requested = Signal()
    explain_requested = Signal()
    redact_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cliboaid Guard — Sensitive clipboard content")
        self.setModal(False)
        self.setMinimumWidth(500)
        self._info: WarningInfo | None = None
        self._busy: str | None = None
        self._closing_programmatically = False

        layout = QVBoxLayout(self)
        self._dev_banner = QLabel(DEV_BANNER, self)
        self._dev_banner.setWordWrap(True)
        self._dev_banner.setStyleSheet(
            "background-color: #7c2d12; color: white; padding: 6px; border-radius: 4px; font-weight: bold;"
        )
        self._dev_banner.setVisible(False)
        layout.addWidget(self._dev_banner)

        title = QLabel("<h3>Sensitive clipboard content detected</h3>", self)
        layout.addWidget(title)

        self._score_label = QLabel("", self)
        self._score_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self._score_label)

        body = QLabel(
            "Cliboaid flagged the current clipboard content as potentially sensitive. "
            "The clipboard content is intentionally not shown here. Pasting still uses "
            "the original content unless you replace it.",
            self,
        )
        body.setWordWrap(True)
        layout.addWidget(body)

        self._provider_label = QLabel("", self)
        self._provider_label.setWordWrap(True)
        self._provider_label.setStyleSheet("color: palette(mid);")
        layout.addWidget(self._provider_label)

        self._status_label = QLabel("", self)
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self._explanation_heading = QLabel("<b>Explanation</b>", self)
        self._explanation_edit = QPlainTextEdit(self)
        self._explanation_edit.setReadOnly(True)
        self._explanation_edit.setMinimumHeight(90)
        self._explanation_heading.setVisible(False)
        self._explanation_edit.setVisible(False)
        layout.addWidget(self._explanation_heading)
        layout.addWidget(self._explanation_edit)

        self._error_label = QLabel("", self)
        self._error_label.setWordWrap(True)
        self._error_label.setStyleSheet("color: #b91c1c;")
        self._error_label.setVisible(False)
        layout.addWidget(self._error_label)

        buttons = QHBoxLayout()
        self._dismiss_button = QPushButton("Dismiss", self)
        self._dismiss_button.setToolTip("Close this warning and leave the clipboard unchanged")
        self._dismiss_button.clicked.connect(self.dismiss_requested.emit)
        buttons.addWidget(self._dismiss_button)
        buttons.addStretch(1)
        self._explain_button = QPushButton("Explain…", self)
        self._explain_button.clicked.connect(self.explain_requested.emit)
        buttons.addWidget(self._explain_button)
        self._redact_button = QPushButton("Redact…", self)
        self._redact_button.clicked.connect(self.redact_requested.emit)
        buttons.addWidget(self._redact_button)
        layout.addLayout(buttons)

    @property
    def info(self) -> WarningInfo | None:
        return self._info

    def show_warning(self, info: WarningInfo, *, activate: bool = True) -> None:
        token_changed = self._info is None or self._info.token != info.token
        self._info = info
        self._busy = None
        if token_changed:
            self._explanation_edit.clear()
            self._explanation_heading.setVisible(False)
            self._explanation_edit.setVisible(False)
            self._error_label.setVisible(False)
            self._status_label.clear()
            self.setWindowTitle("Cliboaid Guard — Sensitive clipboard content")
        self._apply_info()
        if not self.isVisible():
            self.show()
        if activate:
            self.raise_()
            self.activateWindow()

    def update_warning(self, info: WarningInfo) -> None:
        if self._info is None or self._info.token != info.token:
            return
        self._info = info
        self._apply_info()

    def _apply_info(self) -> None:
        info = self._info
        if info is None:
            return
        state = info.ai_state
        self._dev_banner.setVisible(state.is_dev_mode)
        self._score_label.setText(
            f"Sensitivity score: {round(info.score * 100)}% "
            f"(warn above {round(info.threshold * 100)}%)"
        )
        if state.is_dev_mode:
            provider = "Simulated AI components (development mode)."
        else:
            remote_parts = []
            if state.remote_detection and state.remote_detection_host:
                remote_parts.append(
                    f"Remote detection endpoint: {state.remote_detection_host}"
                )
            if state.remote_action_hosts and (state.remote_explain or state.remote_redact):
                hosts = ", ".join(state.remote_action_hosts)
                remote_parts.append(f"Remote endpoint for optional actions: {hosts}")
            if remote_parts:
                provider = "; ".join(remote_parts)
            else:
                provider = "AI processing: local / configured Cliboaid provider"
        self._provider_label.setText(provider)
        self._provider_label.setVisible(bool(provider))
        self._explain_button.setVisible(state.explain_available)
        self._redact_button.setVisible(state.redact_available)
        self._apply_busy_state()

    def _apply_busy_state(self) -> None:
        busy = self._busy
        self._explain_button.setEnabled(busy is None)
        self._redact_button.setEnabled(busy is None)
        self._explain_button.setText("Explaining…" if busy == "explain" else "Explain…")
        self._redact_button.setText("Redacting…" if busy == "redact" else "Redact…")

    def set_busy(self, kind: str | None) -> None:
        self._busy = kind
        if kind == "explain":
            self._status_label.setText("Asking the configured AI provider for an explanation…")
            self._error_label.setVisible(False)
        elif kind == "redact":
            self._status_label.setText("Asking the configured AI provider for a redacted version…")
            self._error_label.setVisible(False)
        else:
            self._status_label.clear()
        self._apply_busy_state()

    def show_explanation(self, text: str) -> None:
        self._busy = None
        self._status_label.clear()
        self._error_label.setVisible(False)
        self._explanation_edit.setPlainText(text)
        self._explanation_heading.setVisible(True)
        self._explanation_edit.setVisible(True)
        self._apply_busy_state()
        self.adjustSize()

    def show_action_error(self, kind: str, message: str) -> None:
        self._busy = None
        self._status_label.clear()
        label = "Explanation failed" if kind == "explain" else "Redaction failed"
        self._error_label.setText(f"{label}: {message}")
        self._error_label.setVisible(True)
        self._apply_busy_state()

    def set_error(self, message: str) -> None:
        self._error_label.setText(message)
        self._error_label.setVisible(True)

    def force_close(self) -> None:
        self._closing_programmatically = True
        try:
            self.done(0)
        finally:
            self._closing_programmatically = False
        self._info = None
        self._busy = None

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._closing_programmatically:
            event.accept()
            return
        # Closing the window with the titlebar X is a dismissal.
        self.dismiss_requested.emit()
        event.ignore()
