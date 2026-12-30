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
from .style import (
    apply_error_banner,
    apply_warning_banner,
    make_selectable_label,
)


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
        self.setModal(True)
        self.setMinimumSize(540, 360)
        self._token = token
        self._busy = False
        self._unchanged = unchanged
        self._initial_text = redacted_text

        layout = QVBoxLayout(self)
        self._dev_banner = QLabel(DEV_BANNER, self)
        self._dev_banner.setWordWrap(True)
        apply_warning_banner(self._dev_banner, bold=True)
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
            "The redaction result is identical to the original clipboard content "
            "(unchanged). Replacing the clipboard would paste the same content back; "
            "edit the preview below if you want changes before replacing.",
            self,
        )
        self._unchanged_label.setWordWrap(True)
        self._unchanged_label.setAccessibleName("Unchanged redaction warning")
        apply_warning_banner(self._unchanged_label)
        make_selectable_label(self._unchanged_label)
        self._unchanged_label.setVisible(unchanged)
        layout.addWidget(self._unchanged_label)

        self._text_edit = QPlainTextEdit(self)
        self._text_edit.setPlainText(redacted_text)
        self._text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._text_edit.setAccessibleName("Redacted clipboard preview")
        self._text_edit.setAccessibleDescription(
            "Editable redacted text that will replace the clipboard only after you "
            "confirm. It is read-only while replacement is in progress."
        )
        instructions.setBuddy(self._text_edit)
        layout.addWidget(self._text_edit)

        self._error_label = QLabel("", self)
        self._error_label.setWordWrap(True)
        self._error_label.setAccessibleName("Redaction dialog error")
        apply_error_banner(self._error_label)
        make_selectable_label(self._error_label)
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
        self._text_edit.textChanged.connect(self._on_preview_text_changed)
        self._update_replace_controls()

    @property
    def token(self) -> int:
        return self._token

    def redacted_text(self) -> str:
        return self._text_edit.toPlainText()

    def _on_preview_text_changed(self) -> None:
        self._update_replace_controls()

    def _update_replace_controls(self) -> None:
        unchanged_content = (
            self._unchanged and self.redacted_text() == self._initial_text
        )
        self._unchanged_label.setVisible(unchanged_content)
        if self._busy:
            self._replace_button.setText("Replacing clipboard…")
        elif unchanged_content:
            self._replace_button.setText("Replace clipboard (unchanged content)")
        else:
            self._replace_button.setText("Replace clipboard with redacted version")
        if unchanged_content:
            self._replace_button.setToolTip(
                "The redaction result is unchanged from the original clipboard content; "
                "confirm you still want to replace the clipboard."
            )
        elif self._unchanged:
            self._replace_button.setToolTip(
                "The preview has been edited and differs from the original redaction "
                "result."
            )
        else:
            self._replace_button.setToolTip(
                "Replace the clipboard with the text currently shown in the preview."
            )

    def set_error(self, message: str) -> None:
        self._busy = False
        self._text_edit.setReadOnly(False)
        self._replace_button.setEnabled(True)
        self._cancel_button.setEnabled(True)
        self._update_replace_controls()
        self._error_label.setText(message)
        self._error_label.setVisible(True)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._text_edit.setReadOnly(self._busy)
        self._replace_button.setEnabled(not busy)
        self._cancel_button.setEnabled(not busy)
        self._update_replace_controls()

    def _on_replace(self) -> None:
        if self._busy:
            return
        self._error_label.setVisible(False)
        self.set_busy(True)
        self.replace_requested.emit(self._token, self.redacted_text())

    def _on_cancel(self) -> None:
        self.reject()

    def _clear_preview(self) -> None:
        self._text_edit.clear()

    def reject(self) -> None:  # type: ignore[override]
        if self._busy:
            return
        super().reject()

    def done(self, result: int) -> None:  # type: ignore[override]
        self._busy = False
        self._text_edit.setReadOnly(False)
        self._clear_preview()
        super().done(result)

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._busy:
            event.ignore()
            return
        self._clear_preview()
        super().closeEvent(event)

    def force_close(self) -> None:
        self._busy = False
        self._text_edit.setReadOnly(False)
        self._clear_preview()
        self.done(0)
