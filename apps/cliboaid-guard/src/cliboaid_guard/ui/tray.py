"""System tray icon, status menu, and pause/resume controls."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from .. import APP_NAME
from ..controller import StatusSnapshot
from .icons import app_icon, select_icon_state, state_icon


class TrayIcon(QObject):
    show_warning_requested = Signal()
    settings_requested = Signal()
    quit_requested = Signal()
    pause_requested = Signal(object)  # int minutes or None (until resumed)
    resume_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._snapshot: StatusSnapshot | None = None
        self._tray = QSystemTrayIcon(parent=self)
        self._tray.setIcon(app_icon())
        self._tray.setToolTip(APP_NAME)

        self._menu = QMenu()
        self._status_action = QAction("Status", self._menu)
        self._status_action.setEnabled(False)
        self._menu.addAction(self._status_action)

        self._review_action = QAction("Review warning…", self._menu)
        self._review_action.triggered.connect(self.show_warning_requested.emit)
        self._menu.addAction(self._review_action)

        self._menu.addSeparator()

        self._resume_action = QAction("Resume protection", self._menu)
        self._resume_action.triggered.connect(self.resume_requested.emit)
        self._menu.addAction(self._resume_action)

        self._pause_menu = QMenu("Pause protection", self._menu)
        pause_15 = QAction("For 15 minutes", self._pause_menu)
        pause_15.triggered.connect(lambda: self.pause_requested.emit(15))
        pause_60 = QAction("For 1 hour", self._pause_menu)
        pause_60.triggered.connect(lambda: self.pause_requested.emit(60))
        pause_forever = QAction("Until resumed", self._pause_menu)
        pause_forever.triggered.connect(lambda: self.pause_requested.emit(None))
        self._pause_menu.addAction(pause_15)
        self._pause_menu.addAction(pause_60)
        self._pause_menu.addAction(pause_forever)
        self._menu.addMenu(self._pause_menu)

        self._menu.addSeparator()

        self._settings_action = QAction("Settings…", self._menu)
        self._settings_action.triggered.connect(self.settings_requested.emit)
        self._menu.addAction(self._settings_action)

        self._quit_action = QAction("Quit", self._menu)
        self._quit_action.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(self._quit_action)

        self._tray.setContextMenu(self._menu)
        self._tray.activated.connect(self._on_activated)

    def show(self) -> None:
        self._tray.show()

    def hide(self) -> None:
        self._tray.hide()

    def tray_icon(self) -> QSystemTrayIcon:
        return self._tray

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in {
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        }:
            snapshot = self._snapshot
            if snapshot is not None and snapshot.has_warning:
                self.show_warning_requested.emit()
            else:
                self.settings_requested.emit()

    def update_state(self, snapshot: StatusSnapshot) -> None:
        self._snapshot = snapshot
        state_key = select_icon_state(snapshot)
        self._tray.setIcon(state_icon(state_key))
        self._tray.setToolTip(self._tooltip(snapshot))
        self._status_action.setText(self._status_text(snapshot))
        self._review_action.setVisible(snapshot.has_warning)
        paused = snapshot.paused
        self._resume_action.setVisible(paused)
        self._pause_menu.menuAction().setVisible(not paused)
        self._pause_menu.menuAction().setEnabled(
            snapshot.protection_enabled and not snapshot.clipboard_error
        )

    def _tooltip(self, snapshot: StatusSnapshot) -> str:
        lines = [APP_NAME]
        if snapshot.ai_state.is_dev_mode:
            lines.append("DEVELOPMENT MODE — simulated AI, not real protection")
        if snapshot.clipboard_error:
            lines.append(f"Clipboard monitoring error: {snapshot.clipboard_error}")
        elif not snapshot.protection_enabled:
            lines.append("Protection disabled")
        elif snapshot.paused:
            lines.append("Protection paused")
        elif snapshot.has_warning:
            lines.append("Sensitive clipboard content detected")
        elif snapshot.ai_state.status == "loading":
            lines.append("Loading AI configuration…")
        elif snapshot.ai_state.status == "ok":
            lines.append("Protection active")
        elif snapshot.ai_state.status == "dev":
            lines.append("Development mode active")
        elif snapshot.ai_state.status == "blocked_remote":
            lines.append("Remote AI detection blocked — review settings")
        else:
            lines.append("AI protection unavailable — open settings")
        return "\n".join(lines)

    def _status_text(self, snapshot: StatusSnapshot) -> str:
        if snapshot.clipboard_error:
            return "Clipboard monitoring error"
        if not snapshot.protection_enabled:
            return "Protection disabled"
        if snapshot.paused:
            if snapshot.paused_forever:
                return "Paused until resumed"
            remaining = snapshot.pause_remaining_seconds or 0
            minutes = max(1, int((remaining + 59) // 60))
            return f"Paused for {minutes} min"
        if snapshot.has_warning:
            return "Warning active"
        if snapshot.analyzing:
            return "Analyzing clipboard…"
        if snapshot.ai_state.status == "loading":
            return "Loading AI configuration…"
        if snapshot.ai_state.status == "ok":
            return "Protected"
        if snapshot.ai_state.status == "dev":
            return "DEVELOPMENT MODE — simulated AI"
        if snapshot.ai_state.status == "blocked_remote":
            return "Remote AI detection blocked"
        return "AI protection unavailable"

    def show_notice(self, title: str, message: str, warning: bool = False) -> None:
        if not self._tray.isVisible():
            return
        icon = (
            QSystemTrayIcon.MessageIcon.Warning
            if warning
            else QSystemTrayIcon.MessageIcon.Information
        )
        self._tray.showMessage(title, message, icon, 4000)
