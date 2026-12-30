"""Editable redaction preview and explicit clipboard replacement."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from ..dev import DEV_BANNER


class RedactionDialog(QDialog):
    replace_requested = Signal(int, str)

    def __init__(
        self,
        token: int,
        redacted_text: str,
        *,
        dev_mode: bool,
        unchanged: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cliboaid Guard — Redacted preview")
        self.setModal(False)
        self.setMinimumSize(540, 360)
        self._token = token
        self._busy = False

        layout = QVBoxLayout(self)
        self._dev_banner = QLabel(DEV_BANNER, self)
        self._dev_banner.setWordWrap(True)
        self._dev_banner.setStyleSheet(
            "background-color: #7c2d12; color: white; padding: 6px; border-radius: 4px; font-weight: bold;"
        )
        self._dev_banner.setVisible(dev_mode)
        layout.addWidget(self._dev_banner)

        instructions = QLabel(
            "Review the redacted content below. You can edit it before replacing the "
            "clipboard. The original clipboard content is intentionally not shown.",
            self,
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        self._unchanged_label = QLabel(
            "The redaction result is identical to the original content. "
            "Edit it below if you want to make changes before replacing the clipboard.",
            self,
        )
        self._unchanged_label.setWordWrap(True)
        self._unchanged_label.setStyleSheet(
            "background-color: #7c2d12; color: white; padding: 6px; border-radius: 4px;"
        )
        self._unchanged_label.setVisible(unchanged)
        layout.addWidget(self._unchanged_label)

        self._text_edit = QPlainTextEdit(self)
        self._text_edit.setPlainText(redacted_text)
        self._text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(self._text_edit)

        self._error_label = QLabel("", self)
        self._error_label.setWordWrap(True)
        self._error_label.setStyleSheet("color: #b91c1c;")
        self._error_label.setVisible(False)
        layout.addWidget(self._error_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._cancel_button = QPushButton("Cancel", self)
        self._cancel_button.clicked.connect(self._on_cancel)
        buttons.addWidget(self._cancel_button)
        self._replace_button = QPushButton("Replace clipboard with redacted version", self)
        self._replace_button.setDefault(False)
        self._replace_button.setAutoDefault(False)
        self._replace_button.clicked.connect(self._on_replace)
        buttons.addWidget(self._replace_button)
        layout.addLayout(buttons)

    @property
    def token(self) -> int:
        return self._token

    def redacted_text(self) -> str:
        return self._text_edit.toPlainText()

    def set_error(self, message: str) -> None:
        self._busy = False
        self._replace_button.setEnabled(True)
        self._cancel_button.setEnabled(True)
        self._replace_button.setText("Replace clipboard with redacted version")
        self._error_label.setText(message)
        self._error_label.setVisible(True)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._replace_button.setEnabled(not busy)
        self._cancel_button.setEnabled(not busy)
        self._replace_button.setText(
            "Replacing clipboard…" if busy else "Replace clipboard with redacted version"
        )

    def _on_replace(self) -> None:
        self._error_label.setVisible(False)
        self.set_busy(True)
        self.replace_requested.emit(self._token, self.redacted_text())

    def _on_cancel(self) -> None:
        self.reject()

    def reject(self) -> None:
        if self._busy:
            return
        super().reject()

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._busy:
            event.ignore()
            return
        super().closeEvent(event)

    def force_close(self) -> None:
        self._busy = False
        self.done(0)
