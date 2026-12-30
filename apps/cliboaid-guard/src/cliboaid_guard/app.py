"""Application entry point and Qt wiring."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Slot
from PySide6.QtWidgets import QApplication

from . import APP_ID, APP_NAME, __version__
from .ai import AiService, AiState
from .autostart import is_autostart_enabled, set_autostart_enabled
from .clipboard import ClipboardBackend, ClipboardService, create_clipboard_backend
from .config import (
    AppConfig,
    AppConfigError,
    ProtectionConfig,
    backup_config_file,
    default_app_config_path,
    default_log_path,
    load_app_config,
    normalize_app_config,
    resolve_app_config_path,
    save_app_config,
    validate_app_config,
)
from .controller import (
    ActionFailure,
    Controller,
    Notice,
    RedactionResult,
    WarningInfo,
)
from .single_instance import SingleInstance
from .ui.icons import app_icon
from .ui.notifications import NotificationManager
from .ui.redaction_dialog import RedactionDialog
from .ui.settings_dialog import SettingsDialog
from .ui.tray import TrayIcon
from .ui.warning_dialog import WarningDialog

logger = logging.getLogger(__name__)

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_LOG_MAX_BYTES = 1_000_000
_LOG_BACKUP_COUNT = 3
REPLACEMENT_TIMEOUT_MS = 20_000


def configure_logging(environ: dict[str, str] | None = None) -> Path | None:
    """Configure stderr plus a private rotating log file.

    The log contains only safe lifecycle metadata and generic error messages;
    clipboard content and API keys are never logged.
    """
    logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT)
    logging.getLogger().setLevel(logging.INFO)
    try:
        path = default_log_path(environ)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(path, flags, 0o600)
        os.close(fd)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        root = logging.getLogger()
        for existing in list(root.handlers):
            if getattr(existing, "_cliboaid_guard_log_handler", False):
                root.removeHandler(existing)
                existing.close()
        handler = logging.handlers.RotatingFileHandler(
            path,
            maxBytes=_LOG_MAX_BYTES,
            backupCount=_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        handler.setLevel(logging.INFO)
        handler._cliboaid_guard_log_handler = True  # type: ignore[attr-defined]
        root.addHandler(handler)
        logger.info("Application logging to %s", path)
        return path
    except Exception as exc:
        logger.warning(
            "Could not initialize persistent log file (%s)", type(exc).__name__
        )
        return None


class GuardApplication(QObject):
    def __init__(
        self,
        qt_app: QApplication,
        *,
        config_path: Path,
        dev_mode: bool,
        start_hidden: bool,
        open_settings: bool,
        config_explicit: bool = False,
        single_instance: SingleInstance | None = None,
        clipboard_backend: ClipboardBackend | None = None,
    ) -> None:
        super().__init__()
        self._qt_app = qt_app
        self._dev_mode = dev_mode
        self._start_hidden = start_hidden
        self._open_settings_on_start = open_settings
        self._single_instance = single_instance
        self._closing = False
        self._clipboard_started = False

        self._config = AppConfig()
        self._config_load_error: str | None = None
        try:
            self._config_path = resolve_app_config_path(
                config_path, field="app config path"
            )
        except AppConfigError as exc:
            self._config_path = Path(str(config_path))
            self._config_load_error = str(exc)
        if self._config_load_error is None:
            try:
                if config_explicit and not self._config_path.is_file():
                    self._config_load_error = (
                        f"Application config file not found: {self._config_path}"
                    )
                else:
                    self._config = load_app_config(self._config_path)
            except AppConfigError as exc:
                self._config_load_error = str(exc)
        if self._config_load_error is not None:
            # Fail closed: never start clipboard monitoring or enable
            # protection with defaults when the user's config is invalid.
            self._config = AppConfig(protection=ProtectionConfig(enabled=False))
            logger.error(
                "Application config error (protection disabled): %s",
                self._config_load_error,
            )

        self._warning_dialog: WarningDialog | None = None
        self._redaction_dialog: RedactionDialog | None = None
        self._settings_dialog: SettingsDialog | None = None
        self._last_ai_notice_key: tuple[str, str] | None = None
        self._last_clipboard_notice: str | None = None
        self._replace_started_at: float | None = None
        self._replace_token: int | None = None
        try:
            self._log_path: Path | None = default_log_path()
        except AppConfigError:
            self._log_path = None
        self._replace_timeout_timer = QTimer(self)
        self._replace_timeout_timer.setSingleShot(True)
        self._replace_timeout_timer.setInterval(REPLACEMENT_TIMEOUT_MS)
        self._replace_timeout_timer.timeout.connect(self._on_replace_timeout)

        self._notifications = NotificationManager(self)
        self._ai = AiService(dev_mode=dev_mode, parent=self)
        backend = clipboard_backend or create_clipboard_backend(qt_app.platformName())
        self._clipboard = ClipboardService(backend, parent=self)
        self._controller = Controller(
            self._config,
            self._ai,
            self._clipboard.write_text,
            listener=self._on_controller_event,
        )
        self._tray = TrayIcon(self)
        self._tray.show_warning_requested.connect(
            lambda: self._open_warning_dialog(activate=True)
        )
        self._tray.settings_requested.connect(self.show_settings)
        self._tray.quit_requested.connect(self.shutdown)
        self._tray.pause_requested.connect(self._controller.pause_for)
        self._tray.resume_requested.connect(self._controller.resume)

        # Cross-thread signals are explicitly queued onto the GUI thread.
        self._ai.state_changed.connect(
            self._on_ai_state_changed, Qt.ConnectionType.QueuedConnection
        )
        self._ai.score_ready.connect(
            self._controller.on_score_ready, Qt.ConnectionType.QueuedConnection
        )
        self._ai.score_failed.connect(
            self._controller.on_score_failed, Qt.ConnectionType.QueuedConnection
        )
        self._ai.explain_ready.connect(
            self._controller.on_explain_ready, Qt.ConnectionType.QueuedConnection
        )
        self._ai.explain_failed.connect(
            self._controller.on_explain_failed, Qt.ConnectionType.QueuedConnection
        )
        self._ai.redact_ready.connect(
            self._controller.on_redact_ready, Qt.ConnectionType.QueuedConnection
        )
        self._ai.redact_failed.connect(
            self._controller.on_redact_failed, Qt.ConnectionType.QueuedConnection
        )
        self._clipboard.event_received.connect(
            self._controller.handle_clipboard_event, Qt.ConnectionType.QueuedConnection
        )
        self._clipboard.error_occurred.connect(
            self._on_clipboard_error, Qt.ConnectionType.QueuedConnection
        )
        self._clipboard.write_finished.connect(
            self._on_clipboard_write_finished, Qt.ConnectionType.QueuedConnection
        )

        self._pause_timer = QTimer(self)
        self._pause_timer.setInterval(1000)
        self._pause_timer.timeout.connect(self._controller.poll_pause)

        self._qt_app.aboutToQuit.connect(self._cleanup)

    # ------------------------------------------------------------------ start
    def start(self) -> None:
        logger.info(
            "Starting %s %s (dev_mode=%s, platform=%s, clipboard_backend=%s)",
            APP_NAME,
            __version__,
            self._dev_mode,
            self._qt_app.platformName(),
            self._clipboard.backend_name,
        )
        self._tray.show()
        self._refresh_tray()
        self._pause_timer.start()
        if self._config_load_error is not None:
            if self._open_settings_on_start or not self._start_hidden:
                self.show_settings()
            else:
                self._show_generic_notice(
                    f"Application config error: {self._config_load_error}",
                    warning=True,
                )
            return
        self._ai.configure(self._config)
        self._clipboard.start()
        self._clipboard_started = True
        if self._open_settings_on_start or not self._start_hidden:
            self.show_settings()

    # --------------------------------------------------------------- AI events
    @Slot(object)
    def _on_ai_state_changed(self, state: AiState) -> None:
        self._controller.on_ai_state_changed(state)
        if self._settings_dialog is not None:
            self._settings_dialog.update_ai_state(state)
        self._maybe_notify_ai_state(state)

    def _maybe_notify_ai_state(self, state: AiState) -> None:
        if state.status in {"ok", "dev"}:
            self._close_ai_notification()
            self._last_ai_notice_key = None
            return
        if state.status == "loading":
            # Clear any stale unavailable notification while a reload runs.
            self._close_ai_notification()
            self._last_ai_notice_key = None
            return
        key = (state.status, state.detail)
        if key == self._last_ai_notice_key:
            return
        if state.status == "unavailable":
            body = "AI protection is unavailable. Open settings to configure Cliboaid and retry."
        elif state.status == "blocked_remote":
            body = (
                "A remote AI detection endpoint is configured and blocked until you allow "
                "remote detection in Settings."
            )
        else:
            body = "AI protection needs attention. Open settings to review the configuration."
        if self._config.ui.notifications:
            self._close_ai_notification()
            queued = self._notifications.notify(
                APP_NAME,
                body,
                actions=[("settings", "Open settings")],
                callbacks={
                    "default": self.show_settings,
                    "settings": self.show_settings,
                },
                timeout_ms=6000,
                tag="ai_status",
                failure_callback=lambda: self._tray.show_notice(
                    APP_NAME, body, warning=True
                ),
            )
            if queued:
                self._last_ai_notice_key = key
                return
        logger.warning("AI protection status: %s (%s)", state.status, state.detail)
        self._tray.show_notice(APP_NAME, body, warning=True)
        # Only commit the dedup key when desktop notifications are enabled so
        # enabling them later can surface the current unavailable state.
        if self._config.ui.notifications:
            self._last_ai_notice_key = key

    def _close_ai_notification(self) -> None:
        self._notifications.close_tag("ai_status")

    @Slot(str)
    def _on_clipboard_error(self, message: str) -> None:
        self._controller.set_clipboard_error(message)
        if message == self._last_clipboard_notice:
            return
        body = f"Clipboard monitoring error: {message}"
        logger.error("%s", body)
        if self._config.ui.notifications:
            queued = self._notifications.notify(
                APP_NAME,
                body,
                actions=[("settings", "Open settings")],
                callbacks={
                    "default": self.show_settings,
                    "settings": self.show_settings,
                },
                timeout_ms=6000,
                failure_callback=lambda: self._tray.show_notice(
                    APP_NAME, body, warning=True
                ),
            )
            if queued:
                self._last_clipboard_notice = message
                return
        self._tray.show_notice(APP_NAME, body, warning=True)
        self._last_clipboard_notice = message

    # ---------------------------------------------------------- controller events
    def _on_controller_event(self, event: str, payload: object = None) -> None:
        if event == "state":
            snapshot = self._controller.snapshot()
            if snapshot.clipboard_error is None:
                self._last_clipboard_notice = None
            self._refresh_tray()
        elif event == "warning":
            self._handle_warning(payload)
        elif event == "warning_updated":
            self._handle_warning_updated(payload)
        elif event == "warning_closed":
            self._handle_warning_closed()
        elif event == "action_started":
            if self._warning_dialog is not None and self._warning_dialog.isVisible():
                self._warning_dialog.set_busy(str(payload))
        elif event == "explanation":
            self._handle_explanation(str(payload))
        elif event == "explanation_failed":
            self._handle_action_failed(payload)
        elif event == "redaction":
            self._handle_redaction(payload)
        elif event == "redaction_failed":
            self._handle_action_failed(payload)
        elif event == "notice":
            self._handle_notice(payload)

    def _refresh_tray(self) -> None:
        if self._closing:
            return
        self._tray.update_state(self._controller.snapshot())

    def _close_warning_notification(self) -> None:
        self._notifications.close_tag("warning")

    def _handle_warning(self, info: WarningInfo) -> None:
        self._close_warning_notification()
        notifications_enabled = self._config.ui.notifications
        open_auto = self._config.ui.open_dialog_automatically or not notifications_enabled
        if notifications_enabled and not open_auto:
            summary = (
                "Sensitivity warning (development mode)"
                if info.ai_state.is_dev_mode
                else "Sensitive clipboard content detected"
            )
            body = "Clipboard content may be sensitive. Click Review to decide what to do."
            queued = self._notifications.notify(
                summary,
                body,
                actions=[("review", "Review"), ("dismiss", "Dismiss")],
                callbacks={
                    "default": self._on_notification_review,
                    "review": self._on_notification_review,
                    "dismiss": self._on_notification_dismiss,
                },
                timeout_ms=8000,
                tag="warning",
                failure_callback=self._on_warning_notification_failed,
            )
            if not queued:
                open_auto = True
        if open_auto:
            self._open_warning_dialog(activate=True)
        elif (
            self._warning_dialog is not None
            and self._warning_dialog.isVisible()
        ):
            self._warning_dialog.show_warning(info, activate=False)

    def _on_warning_notification_failed(self) -> None:
        if self._controller.warning_info() is not None:
            self._open_warning_dialog(activate=True)

    def _on_notification_review(self) -> None:
        if self._controller.warning_info() is not None:
            self._open_warning_dialog(activate=True)

    def _on_notification_dismiss(self) -> None:
        self._controller.dismiss_warning()

    def _handle_warning_updated(self, info: WarningInfo) -> None:
        if self._warning_dialog is not None and self._warning_dialog.isVisible():
            self._warning_dialog.update_warning(info)
            if self._controller.pending_action is not None:
                self._warning_dialog.set_busy(self._controller.pending_action)
            else:
                self._warning_dialog.set_busy(None)

    def _handle_warning_closed(self) -> None:
        self._clear_replace_tracking()
        self._close_warning_notification()
        if self._warning_dialog is not None:
            self._warning_dialog.force_close()
        if self._redaction_dialog is not None:
            self._redaction_dialog.force_close()

    def _open_warning_dialog(self, *, activate: bool = True) -> None:
        if self._redaction_dialog is not None and self._redaction_dialog.isVisible():
            if activate:
                self._redaction_dialog.raise_()
                self._redaction_dialog.activateWindow()
            return
        info = self._controller.warning_info()
        if info is None:
            return
        if self._warning_dialog is None:
            dialog = WarningDialog()
            dialog.dismiss_requested.connect(self._controller.dismiss_warning)
            dialog.explain_requested.connect(self._on_explain_requested)
            dialog.redact_requested.connect(self._on_redact_requested)
            dialog.finished.connect(self._on_warning_dialog_finished)
            self._warning_dialog = dialog
        self._warning_dialog.show_warning(info, activate=activate)
        pending = self._controller.pending_action
        if pending is not None:
            self._warning_dialog.set_busy(pending)

    def _on_warning_dialog_finished(self, _result: int) -> None:
        dialog, self._warning_dialog = self._warning_dialog, None
        if dialog is not None:
            dialog.deleteLater()
        # Escape or programmatic reject without a controller dismissal still
        # means the user dismissed the warning; clean up notification/tray.
        if self._controller.warning_info() is not None:
            self._controller.dismiss_warning()

    def _on_explain_requested(self) -> None:
        if not self._controller.request_explanation():
            if self._warning_dialog is not None:
                self._warning_dialog.show_action_error(
                    "explain", "Explanation is not available with the current configuration."
                )

    def _on_redact_requested(self) -> None:
        if self._redaction_dialog is not None and self._redaction_dialog.isVisible():
            self._redaction_dialog.raise_()
            self._redaction_dialog.activateWindow()
            return
        if not self._controller.request_redaction():
            if self._warning_dialog is not None:
                self._warning_dialog.show_action_error(
                    "redact", "Redaction is not available with the current configuration."
                )

    def _ensure_warning_dialog(self) -> None:
        if self._warning_dialog is None or not self._warning_dialog.isVisible():
            self._open_warning_dialog(activate=True)

    def _handle_explanation(self, text: str) -> None:
        self._ensure_warning_dialog()
        if self._warning_dialog is not None:
            self._warning_dialog.set_busy(None)
            self._warning_dialog.show_explanation(text)

    def _handle_action_failed(self, failure: object) -> None:
        if not isinstance(failure, ActionFailure):
            return
        self._ensure_warning_dialog()
        if self._warning_dialog is not None:
            self._warning_dialog.show_action_error(failure.kind, failure.message)

    def _handle_redaction(self, result: object) -> None:
        if not isinstance(result, RedactionResult):
            return
        if self._warning_dialog is not None:
            self._warning_dialog.set_busy(None)
        if self._redaction_dialog is not None:
            self._redaction_dialog.force_close()
        dialog = RedactionDialog(
            result.token,
            result.text,
            dev_mode=self._ai.state.is_dev_mode,
            unchanged=not result.changed,
        )
        dialog.replace_requested.connect(self._on_replace_requested)
        dialog.finished.connect(self._on_redaction_dialog_finished)
        self._redaction_dialog = dialog
        if self._warning_dialog is not None and self._warning_dialog.isVisible():
            self._warning_dialog.hide()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_redaction_dialog_finished(self, _result: int) -> None:
        dialog, self._redaction_dialog = self._redaction_dialog, None
        if dialog is not None:
            dialog.deleteLater()
        if self._controller.warning_info() is not None:
            self._open_warning_dialog(activate=True)

    def _clear_replace_tracking(self) -> None:
        self._replace_timeout_timer.stop()
        self._replace_started_at = None
        self._replace_token = None

    def _on_replace_timeout(self) -> None:
        token = self._replace_token
        if token is None:
            return
        started = self._replace_started_at
        elapsed = time.monotonic() - started if started is not None else 0.0
        self._clear_replace_tracking()
        logger.error(
            "Clipboard replacement timed out after %.1fs (token=%s, backend=%s)",
            elapsed,
            token,
            self._clipboard.backend_name,
        )
        if not self._controller.fail_clipboard_replacement(
            token,
            "Timed out while replacing the clipboard. Check the clipboard and try again.",
        ):
            logger.warning(
                "Clipboard replacement timeout ignored because the warning was superseded (token=%s)",
                token,
            )

    def _on_replace_requested(self, token: int, text: str) -> None:
        logger.info(
            "Clipboard replacement requested (token=%s, backend=%s, chars=%d)",
            token,
            self._clipboard.backend_name,
            len(text),
        )
        # Defer one event-loop turn so queued clipboard-change signals are
        # delivered before we validate the expected clipboard baseline.
        QTimer.singleShot(0, lambda: self._begin_replace(token, text))

    def _begin_replace(self, token: int, text: str) -> None:
        if self._closing:
            return
        if not self._controller.begin_clipboard_replacement(token, text):
            logger.warning(
                "Clipboard replacement rejected before write (token=%s, backend=%s)",
                token,
                self._clipboard.backend_name,
            )
            if self._redaction_dialog is not None:
                self._redaction_dialog.set_busy(False)
            return
        self._replace_started_at = time.monotonic()
        self._replace_token = token
        logger.info(
            "Clipboard replacement started (token=%s, backend=%s, chars=%d)",
            token,
            self._clipboard.backend_name,
            len(text),
        )
        try:
            self._clipboard.write_text_async(token, text)
        except Exception as exc:
            logger.error(
                "Clipboard replacement dispatch failed (token=%s, backend=%s, %s)",
                token,
                self._clipboard.backend_name,
                type(exc).__name__,
            )
            self._clear_replace_tracking()
            self._controller.fail_clipboard_replacement(
                token,
                "Could not start clipboard replacement. The clipboard was not changed.",
            )
            return
        self._replace_timeout_timer.start()

    @Slot(int, bool, str)
    def _on_clipboard_write_finished(self, token: int, ok: bool, message: str) -> None:
        if self._replace_token == token:
            elapsed = (
                time.monotonic() - self._replace_started_at
                if self._replace_started_at is not None
                else 0.0
            )
            self._clear_replace_tracking()
        else:
            elapsed = 0.0
        logger.info(
            "Clipboard replacement via %s finished in %.3fs (token=%s, ok=%s)",
            self._clipboard.backend_name,
            elapsed,
            token,
            ok,
        )
        if ok:
            if not self._controller.complete_clipboard_replacement(token):
                logger.warning(
                    "Clipboard replacement finished after the warning was superseded "
                    "(token=%s)",
                    token,
                )
        else:
            if message:
                logger.warning(
                    "Clipboard replacement failed (token=%s, backend=%s): %s",
                    token,
                    self._clipboard.backend_name,
                    message,
                )
            if not self._controller.fail_clipboard_replacement(token, message or None):
                logger.warning(
                    "Clipboard replacement failure ignored because the warning was superseded (token=%s)",
                    token,
                )

    def _handle_notice(self, notice: object) -> None:
        if not isinstance(notice, Notice):
            return
        if (
            notice.level in {"warning", "error"}
            and self._redaction_dialog is not None
            and self._redaction_dialog.isVisible()
        ):
            logger.warning("Redaction dialog error: %s", notice.message)
            self._redaction_dialog.set_error(notice.message)
            return
        self._show_generic_notice(notice.message, warning=notice.level != "info")

    def _show_generic_notice(self, message: str, *, warning: bool = False) -> None:
        if warning:
            logger.warning("Notice: %s", message)
        else:
            logger.info("Notice: %s", message)
        if self._config.ui.notifications and self._notifications.is_available():
            if self._notifications.notify(
                APP_NAME,
                message,
                timeout_ms=3500,
                failure_callback=lambda: self._tray.show_notice(
                    APP_NAME, message, warning=warning
                ),
            ):
                return
        # Desktop notifications disabled/unavailable: never drop notices
        # silently; fall back to tray and log/status state.
        self._tray.show_notice(APP_NAME, message, warning=warning)

    # --------------------------------------------------------------- settings
    def show_settings(self) -> None:
        if self._closing:
            return
        if self._settings_dialog is None:
            dialog = SettingsDialog(
                self._config,
                self._ai.state,
                autostart_enabled=is_autostart_enabled(),
                config_load_error=self._config_load_error,
                log_path=self._log_path,
            )
            dialog.save_requested.connect(self._on_save_settings)
            dialog.retry_requested.connect(self._on_retry_ai)
            dialog.finished.connect(self._on_settings_dialog_finished)
            self._settings_dialog = dialog
        else:
            self._settings_dialog.update_ai_state(self._ai.state)
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    def _on_settings_dialog_finished(self, _result: int) -> None:
        dialog, self._settings_dialog = self._settings_dialog, None
        if dialog is not None:
            dialog.deleteLater()

    def _on_save_settings(self, new_config: object, autostart_enabled: bool) -> None:
        if not isinstance(new_config, AppConfig):
            return
        dialog = self._settings_dialog
        if dialog is None:
            return
        try:
            normalized_new_config = normalize_app_config(
                new_config, base_dir=self._config_path.parent
            )
            validate_app_config(normalized_new_config)
        except AppConfigError as exc:
            dialog.set_error(f"Could not save settings: {exc}")
            return
        new_config = normalized_new_config
        old_config = self._config
        if self._config_load_error is not None and self._config_path.is_file():
            try:
                backup_path = backup_config_file(self._config_path)
                if backup_path is not None:
                    logger.warning(
                        "Backed up invalid app config to %s before saving",
                        backup_path,
                    )
            except Exception as exc:
                logger.warning(
                    "Could not back up invalid app config (%s)",
                    type(exc).__name__,
                )
                dialog.set_error(
                    f"Could not back up the invalid config file: {exc}"
                )
                return
        was_autostart = is_autostart_enabled()
        update_autostart = bool(autostart_enabled) != was_autostart
        if update_autostart:
            try:
                set_autostart_enabled(
                    bool(autostart_enabled), config_path=self._config_path
                )
            except Exception as exc:
                logger.warning("Could not update autostart (%s)", type(exc).__name__)
                dialog.set_error(f"Could not update autostart: {exc}")
                return
        try:
            save_app_config(new_config, self._config_path)
        except Exception as exc:
            logger.warning("Could not save app config (%s)", type(exc).__name__)
            if update_autostart:
                try:
                    set_autostart_enabled(was_autostart, config_path=self._config_path)
                except Exception:
                    pass
            dialog.set_error(f"Could not save settings: {exc}")
            return
        self._config = new_config
        self._config_load_error = None
        notifications_enabled_now = (
            new_config.ui.notifications and not old_config.ui.notifications
        )
        if notifications_enabled_now:
            # Reset dedup state so currently-active errors are shown now that
            # the user explicitly enabled notifications again.
            self._last_ai_notice_key = None
            self._last_clipboard_notice = None
        self._controller.apply_config(new_config)
        self._ai.configure(new_config)
        if not self._clipboard_started:
            self._clipboard.start()
            self._clipboard_started = True
        if notifications_enabled_now:
            self._maybe_notify_ai_state(self._ai.state)
        self._refresh_tray()
        dialog.accept_saved()

    def _on_retry_ai(self) -> None:
        self._ai.retry()
        if self._settings_dialog is not None:
            self._settings_dialog.update_ai_state(self._ai.state)

    # ---------------------------------------------------------------- shutdown
    def shutdown(self) -> None:
        if self._closing:
            return
        self._cleanup()
        self._qt_app.quit()

    def _cleanup(self) -> None:
        if self._closing:
            return
        self._closing = True
        # Release the single-instance name before potentially slow joins so a
        # relaunch during shutdown can acquire it immediately.
        if self._single_instance is not None:
            self._single_instance.release()
        self._clear_replace_tracking()
        self._pause_timer.stop()
        self._notifications.close_all()
        if self._settings_dialog is not None:
            self._settings_dialog.reject()
        if self._warning_dialog is not None:
            self._warning_dialog.force_close()
        if self._redaction_dialog is not None:
            self._redaction_dialog.force_close()
        if self._clipboard_started:
            self._clipboard.stop()
            self._clipboard_started = False
        self._ai.shutdown()
        self._notifications.shutdown()
        self._tray.hide()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cliboaid-guard",
        description="Privacy-first clipboard sensitivity assistant powered by Cliboaid.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to the app config TOML (default: $XDG_CONFIG_HOME/cliboaid-guard/config.toml)",
    )
    parser.add_argument(
        "--hidden",
        action="store_true",
        help="Start minimized to the system tray (used for autostart).",
    )
    parser.add_argument(
        "--settings",
        action="store_true",
        help="Open the settings window on start.",
    )
    parser.add_argument(
        "--dev-mode",
        action="store_true",
        help=(
            "DEVELOPMENT ONLY: use deterministic mock AI components instead of real "
            "Cliboaid inference (never real protection)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    configure_logging()
    if args.dev_mode:
        logger.warning(
            "DEVELOPMENT MODE enabled: simulated AI components in use; not real protection"
        )

    try:
        if args.config is not None:
            config_path = resolve_app_config_path(args.config, field="--config path")
        else:
            config_path = default_app_config_path()
    except AppConfigError as exc:
        logger.error("Invalid configuration path: %s", exc)
        return 2
    config_explicit = args.config is not None
    if config_explicit and not config_path.is_file():
        logger.warning("Configured app config file does not exist: %s", config_path)

    qt_app = QApplication([sys.argv[0]])
    qt_app.setApplicationName(APP_NAME)
    qt_app.setOrganizationName("Cliboaid")
    # Must match the installed desktop file name (cliboaid-guard.desktop);
    # the D-Bus single-instance service name remains APP_ID.
    qt_app.setDesktopFileName("cliboaid-guard")
    qt_app.setQuitOnLastWindowClosed(False)
    qt_app.setWindowIcon(app_icon())

    single_instance = SingleInstance()
    try:
        if not single_instance.acquire():
            return 0
    except Exception as exc:
        logger.warning(
            "Single-instance registration failed (%s); continuing as primary",
            type(exc).__name__,
        )

    guard = GuardApplication(
        qt_app,
        config_path=config_path,
        dev_mode=bool(args.dev_mode),
        start_hidden=bool(args.hidden),
        open_settings=bool(args.settings),
        config_explicit=config_explicit,
        single_instance=single_instance,
    )
    single_instance.show_settings_requested.connect(
        guard.show_settings, Qt.ConnectionType.QueuedConnection
    )
    guard.start()
    return int(qt_app.exec())
