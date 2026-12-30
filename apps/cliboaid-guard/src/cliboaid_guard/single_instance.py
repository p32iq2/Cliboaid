"""Single-instance D-Bus registration."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtDBus import QDBus, QDBusConnection, QDBusMessage

from . import APP_ID

logger = logging.getLogger(__name__)

OBJECT_PATH = "/Guard"


class _GuardDBusObject(QObject):
    show_settings_requested = Signal()

    @Slot()
    def show_settings(self) -> None:
        self.show_settings_requested.emit()


class SingleInstance(QObject):
    """Register the primary instance or ask an existing one to show settings."""

    show_settings_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bus = QDBusConnection.sessionBus()
        self._object: _GuardDBusObject | None = None
        self._registered = False

    def acquire(self) -> bool:
        """Return True if this process is the primary instance."""
        if not self._bus.isConnected():
            logger.info("D-Bus session bus unavailable; single-instance guard disabled")
            return True
        if self._bus.registerService(APP_ID):
            self._object = _GuardDBusObject(self)
            self._object.show_settings_requested.connect(self.show_settings_requested.emit)
            self._registered = self._bus.registerObject(
                OBJECT_PATH,
                APP_ID,
                self._object,
                QDBusConnection.RegisterOption.ExportAllSlots,
            )
            if not self._registered:
                logger.warning(
                    "Could not register single-instance D-Bus object; "
                    "continuing without single-instance forwarding"
                )
                try:
                    self._bus.unregisterService(APP_ID)
                except Exception:
                    pass
                self._object = None
            return True
        # Another instance owns the name: ask it to show settings.
        message = QDBusMessage.createMethodCall(
            APP_ID, OBJECT_PATH, APP_ID, "show_settings"
        )
        try:
            self._bus.call(message, QDBus.CallMode.Block, 2000)
        except Exception:
            pass
        return False

    def release(self) -> None:
        if not self._bus.isConnected():
            return
        if self._registered:
            try:
                self._bus.unregisterObject(OBJECT_PATH)
            except Exception:
                pass
            self._registered = False
        try:
            self._bus.unregisterService(APP_ID)
        except Exception:
            pass
