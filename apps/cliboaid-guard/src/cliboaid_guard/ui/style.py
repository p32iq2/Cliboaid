"""Theme-aware palette helpers for Guard dialogs.

Hard-coded banner colours and ``palette(mid)`` can be unreadable under light or
dark desktop themes. These helpers only use ``QPalette`` roles so backgrounds
and foregrounds stay contrasted by the active theme.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QLabel


def _apply_banner(
    label: QLabel,
    *,
    background_role: QPalette.ColorRole,
    foreground_role: QPalette.ColorRole,
    bold: bool = False,
) -> None:
    palette = label.palette()
    palette.setColor(
        QPalette.ColorRole.Window, palette.color(background_role)
    )
    palette.setColor(
        QPalette.ColorRole.WindowText, palette.color(foreground_role)
    )
    label.setPalette(palette)
    label.setAutoFillBackground(True)
    weight = " font-weight: bold;" if bold else ""
    label.setStyleSheet(f"padding: 6px; border-radius: 4px;{weight}")


def apply_error_banner(label: QLabel) -> None:
    """Style a label as a high-contrast error banner using theme roles."""
    _apply_banner(
        label,
        background_role=QPalette.ColorRole.Highlight,
        foreground_role=QPalette.ColorRole.HighlightedText,
        bold=True,
    )


def apply_warning_banner(label: QLabel, *, bold: bool = False) -> None:
    """Style a label as a high-contrast notice/warning banner."""
    _apply_banner(
        label,
        background_role=QPalette.ColorRole.ToolTipBase,
        foreground_role=QPalette.ColorRole.ToolTipText,
        bold=bold,
    )


def apply_readable_note(label: QLabel) -> None:
    """Remove low-contrast muted styles and inherit the readable text role."""
    label.setStyleSheet("")
    label.setForegroundRole(QPalette.ColorRole.WindowText)


def make_selectable_label(label: QLabel, *, accessible_name: str | None = None) -> None:
    """Allow a status/notice label to be selected with mouse or keyboard."""
    label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse
        | Qt.TextInteractionFlag.TextSelectableByKeyboard
    )
    label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    if accessible_name:
        label.setAccessibleName(accessible_name)
