"""Application entry point and Qt wiring."""

from __future__ import annotations

import argparse
import logging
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
    default_app_config_path,
    load_app_config,
    save_app_config,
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


class GuardApplication(QObject):
    def __init__(
        self,
        qt_app: QApplication,
        *,
        config_path: Path,
        dev_mode: bool,
        start_hidden: bool,
        open_settings: bool,
        single_instance: SingleInstance | None = None,
        clipboard_backend: ClipboardBackend | None = None,
    ) -> None:
        super().__init__()
        self._qt_app = qt_app
        self._config_path = Path(config_path).expanduser()
        self._dev_mode = dev_mode
        self._start_hidden = start_hidden
        self._open_settings_on_start = open_settings
        self._single_instance = single_instance
        self._closing = False

        self._config = AppConfig()
        self._config_load_error: str | None = None
        try:
            self._config = load_app_config(self._config_path)
        except AppConfigError as exc:
            self._config_load_error = str(exc)
            self._config = AppConfig()

        self._warning_dialog: WarningDialog | None = None
        self._redaction_dialog: RedactionDialog | None = None
        self._settings_dialog: SettingsDialog | None = None
        self._last_ai_notice_key: tuple[str, str] | None = None
        self._last_clipboard_notice: str | None = None
        self._replace_started_at: float | None = None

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
        self._ai.configure(self._config)
        self._clipboard.start()
        if self._open_settings_on_start or not self._start_hidden:
            self.show_settings()
        elif self._config_load_error:
            self._show_generic_notice(
                f"Application config error: {self._config_load_error}", warning=True
            )

    # --------------------------------------------------------------- AI events
    @Slot(object)
    def _on_ai_state_changed(self, state: AiState) -> None:
        self._controller.on_ai_state_changed(state)
        if self._settings_dialog is not None:
            self._settings_dialog.update_ai_state(state)
        self._maybe_notify_ai_state(state)

    def _maybe_notify_ai_state(self, state: AiState) -> None:
        if state.status in {"ok", "dev", "loading"}:
            if state.status != "loading":
                self._last_ai_notice_key = None
            return
        key = (state.status, state.detail)
        if key == self._last_ai_notice_key:
            return
        self._last_ai_notice_key = key
        if not self._config.ui.notifications:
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
        self._close_ai_notification()
        queued = self._notifications.notify(
            APP_NAME,
            body,
            actions=[("settings", "Open settings")],
            callbacks={"default": self.show_settings, "settings": self.show_settings},
            timeout_ms=6000,
            tag="ai_status",
            failure_callback=lambda: self._tray.show_notice(APP_NAME, body, warning=True),
        )
        if not queued:
            self._tray.show_notice(APP_NAME, body, warning=True)

    def _close_ai_notification(self) -> None:
        self._notifications.close_tag("ai_status")

    @Slot(str)
    def _on_clipboard_error(self, message: str) -> None:
        self._controller.set_clipboard_error(message)
        if not self._config.ui.notifications:
            return
        if message == self._last_clipboard_notice:
            return
        self._last_clipboard_notice = message
        queued = self._notifications.notify(
            APP_NAME,
            f"Clipboard monitoring error: {message}",
            actions=[("settings", "Open settings")],
            callbacks={"default": self.show_settings, "settings": self.show_settings},
            timeout_ms=6000,
            failure_callback=lambda: self._tray.show_notice(
                APP_NAME, f"Clipboard monitoring error: {message}", warning=True
            ),
        )
        if not queued:
            self._tray.show_notice(
                APP_NAME, f"Clipboard monitoring error: {message}", warning=True
            )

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

    def _on_replace_requested(self, token: int, text: str) -> None:
        # Defer one event-loop turn so queued clipboard-change signals are
        # delivered before we validate the expected clipboard baseline.
        QTimer.singleShot(0, lambda: self._begin_replace(token, text))

    def _begin_replace(self, token: int, text: str) -> None:
        if self._closing:
            return
        if not self._controller.begin_clipboard_replacement(token, text):
            if self._redaction_dialog is not None:
                self._redaction_dialog.set_busy(False)
            return
        self._replace_started_at = time.monotonic()
        self._clipboard.write_text_async(token, text)

    @Slot(int, bool, str)
    def _on_clipboard_write_finished(self, token: int, ok: bool, message: str) -> None:
        elapsed = 0.0
        if self._replace_started_at is not None:
            elapsed = time.monotonic() - self._replace_started_at
            self._replace_started_at = None
        logger.info(
            "Clipboard replacement via %s finished in %.3fs (ok=%s)",
            self._clipboard.backend_name,
            elapsed,
            ok,
        )
        if ok:
            if not self._controller.complete_clipboard_replacement(token):
                logger.warning(
                    "Clipboard replacement finished after the warning was superseded"
                )
        else:
            self._controller.fail_clipboard_replacement(token, message or None)

    def _handle_notice(self, notice: object) -> None:
        if not isinstance(notice, Notice):
            return
        if (
            notice.level in {"warning", "error"}
            and self._redaction_dialog is not None
            and self._redaction_dialog.isVisible()
        ):
            self._redaction_dialog.set_error(notice.message)
            return
        self._show_generic_notice(notice.message, warning=notice.level != "info")

    def _show_generic_notice(self, message: str, *, warning: bool = False) -> None:
        if not self._config.ui.notifications:
            return
        if self._notifications.is_available():
            if self._notifications.notify(
                APP_NAME,
                message,
                timeout_ms=3500,
                failure_callback=lambda: self._tray.show_notice(
                    APP_NAME, message, warning=warning
                ),
            ):
                return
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
        self._controller.apply_config(new_config)
        self._ai.configure(new_config)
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
        self._pause_timer.stop()
        self._notifications.close_all()
        if self._settings_dialog is not None:
            self._settings_dialog.reject()
        if self._warning_dialog is not None:
            self._warning_dialog.force_close()
        if self._redaction_dialog is not None:
            self._redaction_dialog.force_close()
        self._clipboard.stop()
        self._ai.shutdown()
        self._notifications.shutdown()
        if self._single_instance is not None:
            self._single_instance.release()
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

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.dev_mode:
        logger.warning(
            "DEVELOPMENT MODE enabled: simulated AI components in use; not real protection"
        )

    qt_app = QApplication([sys.argv[0]])
    qt_app.setApplicationName(APP_NAME)
    qt_app.setOrganizationName("Cliboaid")
    qt_app.setDesktopFileName(APP_ID)
    qt_app.setQuitOnLastWindowClosed(False)
    qt_app.setWindowIcon(app_icon())

    single_instance = SingleInstance()
    if not single_instance.acquire():
        return 0

    config_path = args.config.expanduser() if args.config is not None else default_app_config_path()
    guard = GuardApplication(
        qt_app,
        config_path=config_path,
        dev_mode=bool(args.dev_mode),
        start_hidden=bool(args.hidden),
        open_settings=bool(args.settings),
        single_instance=single_instance,
    )
    single_instance.show_settings_requested.connect(
        guard.show_settings, Qt.ConnectionType.QueuedConnection
    )
    guard.start()
    return int(qt_app.exec())
