"""Editable combo box with case-insensitive substring model search."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QCompleter


class SearchableComboBox(QComboBox):
    """Editable combo whose popup filters items by substring as you type.

    Arbitrary text is still accepted (useful for model IDs not returned by the
    provider's model catalog).
    """

    def __init__(
        self,
        parent=None,
        *,
        placeholder: str = "Type to search or enter a value…",
    ) -> None:
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setMaxVisibleItems(20)
        line_edit = self.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText(placeholder)
            line_edit.setClearButtonEnabled(True)
        completer = QCompleter(self.model(), self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setMaxVisibleItems(20)
        self.setCompleter(completer)
        self._search_completer = completer

    @property
    def search_completer(self) -> QCompleter:
        return self._search_completer
