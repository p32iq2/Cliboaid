"""Desktop notifications over org.freedesktop.Notifications (QtDBus).

Notification bodies are generic and registered by the application; clipboard
content is never passed to the notification daemon.

All D-Bus calls are asynchronous so an unresponsive or slow notification
daemon can never freeze the GUI thread.
"""

from __future__ import annotations

import logging
from typing import Callable

from PySide6.QtCore import QObject, Slot
from PySide6.QtDBus import (
    QDBus,
    QDBusConnection,
    QDBusMessage,
    QDBusPendingCallWatcher,
    QDBusServiceWatcher,
)

from .. import APP_NAME

logger = logging.getLogger(__name__)

NOTIFY_SERVICE = "org.freedesktop.Notifications"
NOTIFY_PATH = "/org/freedesktop/Notifications"
NOTIFY_INTERFACE = "org.freedesktop.Notifications"


class NotificationManager(QObject):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bus = QDBusConnection.sessionBus()
        self._callbacks: dict[int, dict[str, Callable[[], None]]] = {}
        self._tag_states: dict[
            str, dict[str, object]
        ] = {}  # tag -> {"id": int|None, "cancelled": bool, "callbacks": dict}
        self._service_available = False
        self._connected = False
        self._service_watcher: QDBusServiceWatcher | None = None
        if self._bus.isConnected():
            self._bus.connect(
                NOTIFY_SERVICE,
                NOTIFY_PATH,
                NOTIFY_INTERFACE,
                "ActionInvoked",
                self,
                "1on_action_invoked(QDBusMessage)",
            )
            self._bus.connect(
                NOTIFY_SERVICE,
                NOTIFY_PATH,
                NOTIFY_INTERFACE,
                "NotificationClosed",
                self,
                "1on_notification_closed(QDBusMessage)",
            )
            self._service_watcher = QDBusServiceWatcher(
                NOTIFY_SERVICE,
                self._bus,
                QDBusServiceWatcher.WatchModeFlag.WatchForRegistration
                | QDBusServiceWatcher.WatchModeFlag.WatchForUnregistration,
                self,
            )
            self._service_watcher.serviceRegistered.connect(self._on_service_registered)
            self._service_watcher.serviceUnregistered.connect(
                self._on_service_unregistered
            )
            self._connected = True
            interface = self._bus.interface()
            if interface is not None:
                try:
                    reply = interface.isServiceRegistered(NOTIFY_SERVICE)
                    self._service_available = bool(reply.isValid() and reply.value())
                except Exception:
                    self._service_available = False
        else:
            logger.info("D-Bus session bus unavailable; desktop notifications disabled")

    def is_available(self) -> bool:
        return self._connected

    @Slot(str)
    def _on_service_registered(self, _service: str) -> None:
        self._service_available = True

    @Slot(str)
    def _on_service_unregistered(self, _service: str) -> None:
        self._service_available = False
        self._callbacks.clear()
        self._tag_states.clear()

    def _service_present(self) -> bool:
        return self._connected and self._service_available

    def notify(
        self,
        summary: str,
        body: str,
        *,
        actions: list[tuple[str, str]] | None = None,
        callbacks: dict[str, Callable[[], None]] | None = None,
        timeout_ms: int = 5000,
        tag: str | None = None,
    ) -> bool:
        """Queue a desktop notification without blocking the GUI thread.

        Returns False only when no notification service is available
        synchronously; True means the asynchronous request was sent.
        """
        if not self._connected or not self._service_present():
            return False
        if tag is not None:
            previous = self._tag_states.pop(tag, None)
            if previous is not None:
                previous["cancelled"] = True
                previous_id = previous.get("id")
                if isinstance(previous_id, int):
                    self._close_async(previous_id)
        flat_actions: list[str] = []
        for key, label in actions or []:
            flat_actions.extend([key, label])
        message = QDBusMessage.createMethodCall(
            NOTIFY_SERVICE, NOTIFY_PATH, NOTIFY_INTERFACE, "Notify"
        )
        message.setAutoStartService(False)
        message.setArguments(
            [
                APP_NAME,
                0,
                "cliboaid-guard",
                summary,
                body,
                flat_actions,
                {},
                int(timeout_ms),
            ]
        )
        state: dict[str, object] | None = None
        if tag is not None:
            state = {"id": None, "cancelled": False, "callbacks": dict(callbacks or {})}
            self._tag_states[tag] = state
        try:
            pending = self._bus.asyncCall(message, 2500)
        except Exception:
            if tag is not None:
                self._tag_states.pop(tag, None)
            return False
        watcher = QDBusPendingCallWatcher(pending, self)
        watcher.finished.connect(
            lambda finished_watcher, state=state, callbacks=callbacks: self._on_notify_finished(
                finished_watcher, state, callbacks
            )
        )
        return True

    def _on_notify_finished(
        self,
        watcher: QDBusPendingCallWatcher,
        state: dict[str, object] | None,
        callbacks: dict[str, Callable[[], None]] | None,
    ) -> None:
        try:
            try:
                if watcher.isError():
                    return
                reply = watcher.reply()
                if reply.type() == QDBusMessage.MessageType.ErrorMessage:
                    return
                args = reply.arguments()
                if not args:
                    return
                notification_id = int(args[0])
            except Exception:
                return
            if state is not None:
                if state.get("cancelled"):
                    self._close_async(notification_id)
                    return
                state["id"] = notification_id
            if callbacks:
                self._callbacks[notification_id] = dict(callbacks)
        finally:
            watcher.deleteLater()

    def _close_async(self, notification_id: int) -> None:
        self._callbacks.pop(notification_id, None)
        for tag, state in list(self._tag_states.items()):
            if state.get("id") == notification_id:
                self._tag_states.pop(tag, None)
        if not self._connected:
            return
        message = QDBusMessage.createMethodCall(
            NOTIFY_SERVICE, NOTIFY_PATH, NOTIFY_INTERFACE, "CloseNotification"
        )
        message.setArguments([int(notification_id)])
        try:
            self._bus.asyncCall(message, 1000)
        except Exception:
            pass

    def close(self, notification_id: int | None) -> None:
        if notification_id is None:
            return
        self._close_async(int(notification_id))

    def close_tag(self, tag: str) -> None:
        state = self._tag_states.pop(tag, None)
        if state is None:
            return
        state["cancelled"] = True
        notification_id = state.get("id")
        if isinstance(notification_id, int):
            self._close_async(notification_id)

    def close_all(self) -> None:
        for tag in list(self._tag_states):
            self.close_tag(tag)
        for notification_id in list(self._callbacks):
            self._close_async(notification_id)
        self._callbacks.clear()

    @Slot(QDBusMessage)
    def on_action_invoked(self, message: QDBusMessage) -> None:
        args = message.arguments()
        if len(args) < 2:
            return
        try:
            notification_id = int(args[0])
            action_key = str(args[1])
        except (TypeError, ValueError):
            return
        callbacks = self._callbacks.get(notification_id)
        if not callbacks:
            return
        callback = callbacks.get(action_key)
        if callback is None and action_key == "default":
            callback = callbacks.get("default")
        if callback is not None:
            try:
                callback()
            except Exception:
                logger.warning("Notification action callback failed")

    @Slot(QDBusMessage)
    def on_notification_closed(self, message: QDBusMessage) -> None:
        args = message.arguments()
        if not args:
            return
        try:
            notification_id = int(args[0])
        except (TypeError, ValueError):
            return
        self._callbacks.pop(notification_id, None)
        for tag, state in list(self._tag_states.items()):
            if state.get("id") == notification_id:
                self._tag_states.pop(tag, None)
