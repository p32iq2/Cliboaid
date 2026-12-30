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

    def __init__(self, parent: QObject | None = None, *, bus: object | None = None) -> None:
        super().__init__(parent)
        self._bus = bus if bus is not None else QDBusConnection.sessionBus()
        self._object: _GuardDBusObject | None = None
        self._registered = False
        self._service_claimed = False
        self._owns_name = False

    def _service_owner(self) -> str | None:
        """Return the unique owner of APP_ID if another connection owns it."""
        try:
            interface = self._bus.interface()
        except Exception:
            return None
        if interface is None:
            return None
        owner = None
        try:
            if hasattr(interface, "serviceOwner"):
                owner = interface.serviceOwner(APP_ID)
            elif hasattr(interface, "isServiceRegistered"):
                registered = interface.isServiceRegistered(APP_ID)
                if hasattr(registered, "value"):
                    registered = registered.value
                owner = "" if registered else None
        except Exception:
            return None
        if owner is not None and hasattr(owner, "value"):
            owner = owner.value
        text = str(owner).strip() if owner is not None else ""
        return text or None

    def _unregister_object(self) -> None:
        if self._registered:
            try:
                self._bus.unregisterObject(OBJECT_PATH)
            except Exception as exc:
                logger.warning(
                    "Could not unregister single-instance D-Bus object (%s)",
                    type(exc).__name__,
                )
            self._registered = False
        obj, self._object = self._object, None
        if obj is not None:
            try:
                obj.deleteLater()
            except Exception:
                pass

    def _send_show_settings(self) -> None:
        message = QDBusMessage.createMethodCall(
            APP_ID, OBJECT_PATH, APP_ID, "show_settings"
        )
        try:
            reply = self._bus.call(message, QDBus.CallMode.Block, 2000)
        except Exception as exc:
            logger.warning(
                "Could not ask existing instance to show settings (%s)",
                type(exc).__name__,
            )
            return
        error_type = getattr(QDBusMessage, "MessageType", None)
        is_error = False
        if reply is not None and error_type is not None:
            try:
                is_error = reply.type() == error_type.ErrorMessage
            except Exception:
                is_error = False
        if is_error:
            detail = ""
            if hasattr(reply, "errorMessage"):
                try:
                    detail = str(reply.errorMessage())
                except Exception:
                    detail = ""
            logger.warning(
                "Existing instance did not handle show_settings request%s",
                f": {detail}" if detail else "",
            )

    def acquire(self) -> bool:
        """Return True if this process is the primary instance."""
        if not self._bus.isConnected():
            logger.info("D-Bus session bus unavailable; single-instance guard disabled")
            return True
        if self._service_claimed or self._owns_name:
            return True

        # Register the object before claiming the name so a secondary cannot
        # observe the service name before the object is ready.
        obj = _GuardDBusObject(self)
        obj.show_settings_requested.connect(self.show_settings_requested.emit)
        try:
            registered = bool(
                self._bus.registerObject(
                    OBJECT_PATH,
                    APP_ID,
                    obj,
                    QDBusConnection.RegisterOption.ExportAllSlots,
                )
            )
        except Exception as exc:
            logger.warning(
                "Could not register single-instance D-Bus object (%s); "
                "continuing without single-instance forwarding",
                type(exc).__name__,
            )
            try:
                obj.deleteLater()
            except Exception:
                pass
            return True
        if not registered:
            logger.warning(
                "Could not register single-instance D-Bus object; "
                "continuing without single-instance forwarding"
            )
            try:
                obj.deleteLater()
            except Exception:
                pass
            return True
        self._object = obj
        self._registered = True

        try:
            service_registered = bool(self._bus.registerService(APP_ID))
        except Exception as exc:
            logger.warning(
                "Could not register single-instance D-Bus service (%s)",
                type(exc).__name__,
            )
            service_registered = False
        if service_registered:
            self._service_claimed = True
            self._owns_name = True
            return True

        owner = self._service_owner()
        if owner is not None:
            # Another connection owns the name: verify by asking it to show
            # settings, then exit as the secondary instance.
            self._send_show_settings()
            self._unregister_object()
            return False

        # No owner could be verified and registerService failed (bus error or
        # access denial). Do not silently exit; continue as a degraded primary.
        logger.warning(
            "Could not claim single-instance D-Bus name %s; "
            "continuing as primary without single-instance forwarding",
            APP_ID,
        )
        self._unregister_object()
        return True

    def release(self) -> None:
        # Release the name first so a relaunch during the remaining shutdown
        # work can claim it, then remove the local object.
        if self._bus.isConnected():
            if self._service_claimed:
                try:
                    self._bus.unregisterService(APP_ID)
                except Exception as exc:
                    logger.warning(
                        "Could not release single-instance D-Bus name (%s)",
                        type(exc).__name__,
                    )
            self._unregister_object()
        else:
            self._registered = False
            self._object = None
        self._service_claimed = False
        self._owns_name = False
