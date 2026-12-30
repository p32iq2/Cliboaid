"""Desktop notifications over org.freedesktop.Notifications.

Notification bodies are generic and registered by the application; clipboard
content is never passed to the notification daemon.

Method calls use jeepney so the wire signature is exact
(``susssasa{sv}i`` / ``u``); PySide6's QtDBus marshals Python ints/lists as
``i``/``av``, which strict notification daemons reject. A dedicated blocking
jeepney connection reads ActionInvoked/NotificationClosed signals in a worker
thread and dispatches them onto the Qt thread via queued signals. All calls
are asynchronous from the GUI's perspective.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtDBus import QDBusConnection, QDBusMessage, QDBusServiceWatcher
from jeepney import (
    DBusAddress,
    HeaderFields,
    MatchRule,
    MessageFlag,
    MessageType,
    new_method_call,
)
from jeepney.bus_messages import message_bus
from jeepney.io.blocking import open_dbus_connection

from .. import APP_NAME

logger = logging.getLogger(__name__)

NOTIFY_SERVICE = "org.freedesktop.Notifications"
NOTIFY_PATH = "/org/freedesktop/Notifications"
NOTIFY_INTERFACE = "org.freedesktop.Notifications"
NOTIFY_ADDRESS = DBusAddress(
    NOTIFY_PATH, bus_name=NOTIFY_SERVICE, interface=NOTIFY_INTERFACE
)
NOTIFY_SIGNATURE = "susssasa{sv}i"


def _coerce_notification_id(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if hasattr(value, "value"):
        return _coerce_notification_id(value.value)
    if isinstance(value, (tuple, list)) and len(value) == 1:
        return _coerce_notification_id(value[0])
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and isinstance(value[0], str)
    ):
        return _coerce_notification_id(value[1])
    return None


def build_notify_message(
    summary: str,
    body: str,
    *,
    actions: list[tuple[str, str]] | None = None,
    timeout_ms: int = 5000,
) -> Any:
    flat_actions: list[str] = []
    for key, label in actions or []:
        flat_actions.extend([key, label])
    message = new_method_call(
        NOTIFY_ADDRESS,
        "Notify",
        NOTIFY_SIGNATURE,
        (
            APP_NAME,
            0,
            "cliboaid-guard",
            summary,
            body,
            flat_actions,
            {},
            int(timeout_ms),
        ),
    )
    message.header.flags |= MessageFlag.no_auto_start
    return message


def build_close_message(notification_id: int) -> Any:
    message = new_method_call(
        NOTIFY_ADDRESS, "CloseNotification", "u", (int(notification_id),)
    )
    message.header.flags |= MessageFlag.no_auto_start
    return message


@dataclass
class _PendingNotify:
    request_id: int
    tag: str | None
    state: dict[str, Any] | None
    callbacks: dict[str, Callable[[], None]]
    failure_callback: Callable[[], None] | None
    message: Any


@dataclass
class _QueuedCall:
    kind: str  # notify | close
    message: Any
    request_id: int = -1


class NotificationManager(QObject):
    _notify_finished_signal = Signal(int, int, bool, str)
    _action_signal = Signal(int, str)
    _closed_signal = Signal(int, int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bus = QDBusConnection.sessionBus()
        self._callbacks: dict[int, dict[str, Callable[[], None]]] = {}
        self._tag_states: dict[str, dict[str, object]] = {}
        self._pending: dict[int, _PendingNotify] = {}
        self._request_seq = 0
        self._service_available = False
        self._connected = False
        self._service_watcher: QDBusServiceWatcher | None = None

        self._queue: queue.Queue[_QueuedCall | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._signal_thread: threading.Thread | None = None
        self._signal_stop = threading.Event()
        self._signal_conn: Any = None

        self._notify_finished_signal.connect(
            self._on_notify_finished, Qt.ConnectionType.QueuedConnection
        )
        self._action_signal.connect(
            self._handle_action_invoked, Qt.ConnectionType.QueuedConnection
        )
        self._closed_signal.connect(
            self._handle_notification_closed, Qt.ConnectionType.QueuedConnection
        )

        if self._bus.isConnected():
            self._connected = True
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
            interface = self._bus.interface()
            if interface is not None:
                try:
                    reply = interface.isServiceRegistered(NOTIFY_SERVICE)
                    self._service_available = bool(reply.isValid() and reply.value())
                except Exception:
                    self._service_available = False
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="cliboaid-guard-notify-calls",
                daemon=True,
            )
            self._worker_thread.start()
            self._signal_thread = threading.Thread(
                target=self._signal_loop,
                name="cliboaid-guard-notify-signals",
                daemon=True,
            )
            self._signal_thread.start()
        else:
            logger.info("D-Bus session bus unavailable; desktop notifications disabled")

    # --------------------------------------------------------------- lifecycle
    def shutdown(self) -> None:
        self._signal_stop.set()
        conn, self._signal_conn = self._signal_conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass

    def is_available(self) -> bool:
        return self._connected

    @Slot(str)
    def _on_service_registered(self, _service: str) -> None:
        self._service_available = True

    @Slot(str)
    def _on_service_unregistered(self, _service: str) -> None:
        self._service_available = False
        pending = list(self._pending.values())
        self._pending.clear()
        self._tag_states.clear()
        self._callbacks.clear()
        for rec in pending:
            if rec.state is not None and rec.state.get("cancelled"):
                continue
            callback = rec.failure_callback
            if callback is not None:
                try:
                    callback()
                except Exception:
                    logger.warning("Notification failure callback failed")

    def _service_present(self) -> bool:
        return self._connected and self._service_available

    # ----------------------------------------------------------------- workers
    def _worker_loop(self) -> None:
        conn = None
        while True:
            item = self._queue.get()
            if item is None:
                break
            try:
                if conn is None:
                    conn = open_dbus_connection(bus="SESSION")
                if item.kind == "notify":
                    try:
                        reply = conn.send_and_get_reply(item.message, timeout=2.5)
                        if reply.header.message_type == MessageType.error:
                            detail = str(reply.body[0]) if reply.body else "Notification error"
                            self._notify_finished_signal.emit(
                                item.request_id, -1, False, detail[:200]
                            )
                        else:
                            raw_id = reply.body[0] if reply.body else None
                            notification_id = _coerce_notification_id(raw_id)
                            if notification_id is None:
                                self._notify_finished_signal.emit(
                                    item.request_id,
                                    -1,
                                    False,
                                    "Invalid notification reply",
                                )
                            else:
                                self._notify_finished_signal.emit(
                                    item.request_id, notification_id, True, ""
                                )
                    except Exception as exc:
                        self._notify_finished_signal.emit(
                            item.request_id, -1, False, type(exc).__name__
                        )
                        try:
                            conn.close()
                        except Exception:
                            pass
                        conn = None
                elif item.kind == "close":
                    try:
                        conn.send_and_get_reply(item.message, timeout=1.0)
                    except Exception:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        conn = None
            except Exception:
                try:
                    if conn is not None:
                        conn.close()
                except Exception:
                    pass
                conn = None
            finally:
                try:
                    self._queue.task_done()
                except Exception:
                    pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _signal_loop(self) -> None:
        conn = None
        try:
            conn = open_dbus_connection(bus="SESSION")
            for member in ("ActionInvoked", "NotificationClosed"):
                rule = MatchRule(
                    type="signal",
                    interface=NOTIFY_INTERFACE,
                    member=member,
                    path=NOTIFY_PATH,
                )
                conn.send_and_get_reply(message_bus.AddMatch(rule), timeout=2.5)
            self._signal_conn = conn
            while not self._signal_stop.is_set():
                try:
                    msg = conn.receive(timeout=1.0)
                except TimeoutError:
                    continue
                except Exception:
                    if self._signal_stop.is_set():
                        break
                    logger.info("Desktop notification signal reader stopped")
                    break
                if msg.header.message_type != MessageType.signal:
                    continue
                fields = msg.header.fields
                if fields.get(HeaderFields.interface) != NOTIFY_INTERFACE:
                    continue
                member = fields.get(HeaderFields.member)
                body = msg.body
                if member == "ActionInvoked" and len(body) >= 2:
                    try:
                        notification_id = int(body[0])
                        action_key = str(body[1])
                    except (TypeError, ValueError):
                        continue
                    self._action_signal.emit(notification_id, action_key)
                elif member == "NotificationClosed" and len(body) >= 1:
                    try:
                        notification_id = int(body[0])
                        reason = int(body[1]) if len(body) >= 2 else 0
                    except (TypeError, ValueError):
                        continue
                    self._closed_signal.emit(notification_id, reason)
        except Exception:
            logger.info("Desktop notification signal reader unavailable")
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    # -------------------------------------------------------------------- send
    def notify(
        self,
        summary: str,
        body: str,
        *,
        actions: list[tuple[str, str]] | None = None,
        callbacks: dict[str, Callable[[], None]] | None = None,
        timeout_ms: int = 5000,
        tag: str | None = None,
        failure_callback: Callable[[], None] | None = None,
    ) -> bool:
        """Queue a desktop notification without blocking the GUI thread.

        Returns False only when no notification service is available
        synchronously; True means the asynchronous request was queued.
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
        try:
            message = build_notify_message(
                summary, body, actions=actions, timeout_ms=timeout_ms
            )
        except Exception:
            return False
        state: dict[str, Any] | None = None
        if tag is not None:
            state = {"id": None, "cancelled": False, "callbacks": dict(callbacks or {})}
            self._tag_states[tag] = state
        self._request_seq += 1
        request_id = self._request_seq
        self._pending[request_id] = _PendingNotify(
            request_id=request_id,
            tag=tag,
            state=state,
            callbacks=dict(callbacks or {}),
            failure_callback=failure_callback,
            message=message,
        )
        try:
            self._queue.put_nowait(
                _QueuedCall(kind="notify", message=message, request_id=request_id)
            )
        except Exception:
            self._pending.pop(request_id, None)
            if tag is not None and self._tag_states.get(tag) is state:
                self._tag_states.pop(tag, None)
            return False
        return True

    @Slot(int, int, bool, str)
    def _on_notify_finished(
        self, request_id: int, notification_id: int, ok: bool, error: str
    ) -> None:
        rec = self._pending.pop(request_id, None)
        if rec is None:
            return
        if not ok or notification_id < 0:
            logger.warning("Desktop notification failed (%s)", error or "error")
            cancelled = bool(rec.state is not None and rec.state.get("cancelled"))
            if (
                rec.tag is not None
                and rec.state is not None
                and self._tag_states.get(rec.tag) is rec.state
            ):
                self._tag_states.pop(rec.tag, None)
            if not cancelled and rec.failure_callback is not None:
                try:
                    rec.failure_callback()
                except Exception:
                    logger.warning("Notification failure callback failed")
            return
        if rec.state is not None:
            if rec.state.get("cancelled"):
                self._close_async(notification_id)
                return
            rec.state["id"] = notification_id
        if rec.callbacks:
            self._callbacks[notification_id] = dict(rec.callbacks)

    def _close_async(self, notification_id: int) -> None:
        self._callbacks.pop(notification_id, None)
        for tag, state in list(self._tag_states.items()):
            if state.get("id") == notification_id:
                self._tag_states.pop(tag, None)
        if not self._connected:
            return
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        try:
            message = build_close_message(notification_id)
            self._queue.put_nowait(_QueuedCall(kind="close", message=message))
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
        for rec in list(self._pending.values()):
            if rec.state is not None:
                rec.state["cancelled"] = True
            rec.failure_callback = None

    # ---------------------------------------------------------------- signals
    def _handle_action_invoked(self, notification_id: int, action_key: str) -> None:
        callbacks = self._callbacks.pop(notification_id, None)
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

    def _handle_notification_closed(self, notification_id: int, _reason: int = 0) -> None:
        self._callbacks.pop(notification_id, None)
        for tag, state in list(self._tag_states.items()):
            if state.get("id") == notification_id:
                self._tag_states.pop(tag, None)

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
        self._handle_action_invoked(notification_id, action_key)

    @Slot(QDBusMessage)
    def on_notification_closed(self, message: QDBusMessage) -> None:
        args = message.arguments()
        if not args:
            return
        try:
            notification_id = int(args[0])
        except (TypeError, ValueError):
            return
        self._handle_notification_closed(notification_id)
