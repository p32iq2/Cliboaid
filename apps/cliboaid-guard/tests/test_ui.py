from __future__ import annotations

import logging
import threading

import pytest
from PySide6.QtCore import QMimeData
from PySide6.QtDBus import QDBusMessage
from PySide6.QtWidgets import QApplication

from cliboaid_guard.ai import AiState
from cliboaid_guard.app import GuardApplication
from cliboaid_guard.clipboard import ClipboardEvent, content_digest
from cliboaid_guard.config import (
    AiConfig,
    AppConfig,
    CliboaidConfig,
    PrivacyConfig,
    ProtectionConfig,
    UiConfig,
    save_app_config,
)
from cliboaid_guard.controller import StatusSnapshot, WarningInfo
from cliboaid_guard.ui import notifications as notifications_module
from cliboaid_guard.ui.icons import select_icon_state, state_icon
from cliboaid_guard.ui.notifications import (
    NOTIFY_SIGNATURE,
    NotificationManager,
    _PendingNotify,
    build_close_message,
    build_notify_message,
)
from cliboaid_guard.ui.redaction_dialog import RedactionDialog
from cliboaid_guard.ui.settings_dialog import SettingsDialog
from cliboaid_guard.ui.tray import TrayIcon
from cliboaid_guard.ui.warning_dialog import WarningDialog


@pytest.fixture(autouse=True)
def _force_no_session_bus(monkeypatch):
    class _UnavailableBus:
        def isConnected(self):
            return False

    class _FakeQDBusConnection:
        @staticmethod
        def sessionBus():
            return _UnavailableBus()

    monkeypatch.setattr(
        notifications_module, "QDBusConnection", _FakeQDBusConnection
    )


def ok_state(**updates) -> AiState:
    base = dict(
        status="ok",
        detail="AI protection active.",
        detection_available=True,
        explain_available=True,
        redact_available=True,
    )
    base.update(updates)
    return AiState(**base)


def test_warning_dialog_actions_and_explanation(qtbot):
    dialog = WarningDialog()
    qtbot.addWidget(dialog)
    shown = []
    dialog.dismiss_requested.connect(lambda: shown.append("dismiss"))
    dialog.explain_requested.connect(lambda: shown.append("explain"))
    dialog.redact_requested.connect(lambda: shown.append("redact"))

    info = WarningInfo(token=3, score=0.74, threshold=0.60, ai_state=ok_state())
    dialog.show_warning(info)
    assert dialog.isVisible()
    assert "74%" in dialog._score_label.text()
    assert "60%" in dialog._score_label.text()
    assert not dialog._dev_banner.isVisible()

    dialog._dismiss_button.click()
    dialog._explain_button.click()
    dialog._redact_button.click()
    assert shown == ["dismiss", "explain", "redact"]

    dialog.set_busy("explain")
    assert not dialog._explain_button.isEnabled()
    assert not dialog._redact_button.isEnabled()
    assert dialog._dismiss_button.isEnabled()
    dialog.show_explanation("Looks like a credential.")
    assert dialog._explanation_edit.toPlainText() == "Looks like a credential."
    assert dialog._explanation_edit.isVisible()
    assert dialog._explain_button.isEnabled()

    dialog.show_action_error("explain", "Explanation is disabled")
    assert "Explanation failed" in dialog._error_label.text()
    assert dialog._error_label.isVisible()

    updated = WarningInfo(
        token=3,
        score=0.74,
        threshold=0.60,
        ai_state=ok_state(explain_available=False, redact_available=True),
    )
    dialog.update_warning(updated)
    assert not dialog._explain_button.isVisible()
    assert dialog._redact_button.isVisible()

    dev_info = WarningInfo(
        token=4,
        score=0.9,
        threshold=0.60,
        ai_state=AiState(
            status="dev",
            detail="dev",
            is_dev_mode=True,
            detection_available=True,
            explain_available=True,
            redact_available=True,
        ),
    )
    dialog.show_warning(dev_info)
    assert dialog._dev_banner.isVisible()
    assert dialog._explanation_edit.toPlainText() == ""


def test_settings_dialog_remote_provider_configuration(qtbot):
    config = AppConfig()
    dialog = SettingsDialog(
        config,
        ok_state(),
        autostart_enabled=False,
        config_load_error=None,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    saved = []
    dialog.save_requested.connect(lambda cfg, auto: saved.append((cfg, auto)))

    assert not dialog._remote_enabled_check.isChecked()
    assert not dialog._remote_base_url_edit.isEnabled()
    dialog._remote_enabled_check.setChecked(True)
    assert dialog._remote_base_url_edit.isEnabled()
    assert dialog._remote_base_url_edit.text() == "https://openrouter.ai/api/v1"
    assert dialog._remote_model_combo.currentText() == "deepseek/deepseek-v4.1-flash"
    assert dialog._remote_decision_model_combo.currentText() == "typesafe/jev-1.14"
    assert dialog._remote_decision_check.isEnabled()
    assert not dialog._remote_decision_model_combo.isEnabled()
    assert dialog._remote_llm_check.isChecked() is True
    assert dialog._remote_reasoning_combo.isEnabled()
    # Privacy opt-ins are never auto-enabled.
    assert dialog._allow_remote_actions.isChecked() is False
    assert dialog._allow_remote_detection.isChecked() is False

    # Missing API key is rejected with a visible error.
    dialog._on_save()
    assert saved == []
    assert dialog._error_label.isVisible()
    assert "API key" in dialog._error_label.text()

    # With a key but no privacy opt-in, Save is blocked with an explicit
    # explanation of what would leave the machine.
    dialog._remote_api_key_edit.setText("sk-or-test")
    dialog._on_save()
    assert saved == []
    assert dialog._error_label.isVisible()
    assert "privacy opt-in" in dialog._error_label.text()
    assert "Clipboard content would be sent to openrouter.ai" in dialog._error_label.text()
    assert dialog._allow_remote_actions.isChecked() is False

    # User must explicitly check the privacy box for LLM actions.
    dialog._allow_remote_actions.setChecked(True)
    dialog._on_save()
    assert len(saved) == 1
    cfg_llm_only = saved[0][0]
    assert cfg_llm_only.remote.use_for_llm is True
    assert cfg_llm_only.remote.use_for_decision is False
    assert cfg_llm_only.privacy.allow_remote_actions is True
    assert cfg_llm_only.privacy.allow_remote_detection is False

    # Enable OpenRouter decision model selection (Decisions API). The
    # detection privacy opt-in still must be checked manually.
    saved.clear()
    dialog._remote_decision_check.setChecked(True)
    assert dialog._allow_remote_detection.isChecked() is False
    assert dialog._remote_decision_model_combo.isEnabled()
    dialog._remote_decision_model_combo.setCurrentText("cloudflare/clef-flash")
    effort_index = dialog._remote_reasoning_combo.findData("high")
    assert effort_index >= 0
    dialog._remote_reasoning_combo.setCurrentIndex(effort_index)
    dialog._on_save()
    assert saved == []
    assert "Clipboard content would be sent to openrouter.ai for detection" in (
        dialog._error_label.text()
    )
    dialog._allow_remote_detection.setChecked(True)
    dialog._on_save()
    assert len(saved) == 1
    cfg_one = saved[0][0]
    assert cfg_one.remote.enabled is True
    assert cfg_one.remote.provider == "openrouter"
    assert cfg_one.remote.model == "deepseek/deepseek-v4.1-flash"
    assert cfg_one.remote.decision_model == "cloudflare/clef-flash"
    assert cfg_one.remote.reasoning_effort == "high"
    assert cfg_one.remote.api_key == "sk-or-test"
    assert cfg_one.remote.use_for_llm is True
    assert cfg_one.remote.use_for_decision is True
    assert cfg_one.privacy.allow_remote_detection is True
    assert cfg_one.privacy.allow_remote_actions is True

    # Switching providers clears the previous API key, its visibility state,
    # and the old base URL before any auto-fetch can reuse the old credential.
    dialog._remote_show_key_check.setChecked(True)
    assert dialog._remote_api_key_edit.echoMode() == dialog._remote_api_key_edit.EchoMode.Normal
    go_index = dialog._remote_provider_combo.findData("opencode_go")
    dialog._remote_provider_combo.setCurrentIndex(go_index)
    assert (
        dialog._remote_base_url_edit.text()
        == "https://opencode.ai/inference/go/openai/v1"
    )
    assert dialog._remote_api_key_edit.text() == ""
    assert not dialog._remote_show_key_check.isChecked()
    assert dialog._remote_api_key_edit.echoMode() == dialog._remote_api_key_edit.EchoMode.Password
    assert dialog._remote_model_combo.currentText() == "deepseek-v4.1-flash"
    assert dialog._remote_decision_check.isEnabled()
    assert dialog._remote_decision_check.isChecked()
    assert dialog._remote_decision_model_combo.currentText() == "deepseek-v4.1-flash"
    dialog._remote_api_key_edit.setText("oc_sk_test")
    saved.clear()
    dialog._on_save()
    assert len(saved) == 1
    cfg_go = saved[0][0]
    assert cfg_go.remote.provider == "opencode_go"
    assert cfg_go.remote.model == "deepseek-v4.1-flash"
    assert cfg_go.remote.decision_model == "deepseek-v4.1-flash"
    assert cfg_go.remote.api_key == "oc_sk_test"
    assert cfg_go.remote.use_for_decision is True
    assert cfg_go.remote.use_for_llm is True

    # Switching to custom clears the old key and old base URL, uses the chat
    # Yes/No fallback (not OpenRouter Decisions models), and accepts a loopback
    # HTTP URL only with explicit consent.
    custom_index = dialog._remote_provider_combo.findData("custom")
    dialog._remote_provider_combo.setCurrentIndex(custom_index)
    assert dialog._remote_base_url_edit.text() == ""
    assert dialog._remote_api_key_edit.text() == ""
    assert not dialog._remote_show_key_check.isChecked()
    assert dialog._remote_decision_model_combo.currentText() == ""
    assert (
        "chat-completions Yes/No fallback"
        in dialog._remote_decision_model_label.text()
    )
    assert "Custom OpenAI-compatible and OpenCode presets use chat-completions" in (
        dialog._remote_note_label.text()
    )
    dialog._remote_base_url_edit.setText("http://127.0.0.1:8000/v1")
    assert dialog._remote_http_loopback_warning.isVisible()
    assert dialog._remote_http_loopback_consent.isVisible()
    assert not dialog._remote_http_loopback_consent.isChecked()
    dialog._remote_model_combo.setCurrentText("my-model")
    dialog._remote_decision_check.setChecked(True)
    dialog._remote_decision_model_combo.setCurrentText("my-decision-model")
    saved.clear()
    dialog._on_save()
    assert saved == []
    assert "plain http://" in dialog._error_label.text()
    assert "unencrypted" in dialog._error_label.text()
    dialog._remote_http_loopback_consent.setChecked(True)
    dialog._on_save()
    assert len(saved) == 1
    new_config, _auto = saved[0]
    assert new_config.remote.provider == "custom"
    assert new_config.remote.base_url == "http://127.0.0.1:8000/v1"
    assert new_config.remote.model == "my-model"
    assert new_config.remote.decision_model == "my-decision-model"
    assert new_config.remote.api_key == ""
    assert new_config.remote.use_for_llm is True
    assert new_config.remote.use_for_decision is True
    assert new_config.privacy.allow_remote_actions is True
    assert new_config.privacy.allow_remote_detection is True


def test_warning_dialog_close_button_emits_dismiss(qtbot):
    dialog = WarningDialog()
    qtbot.addWidget(dialog)
    dismissed = []
    dialog.dismiss_requested.connect(lambda: dismissed.append(True))
    dialog.show_warning(WarningInfo(token=1, score=0.9, threshold=0.6, ai_state=ok_state()))
    # Simulate user closing the window (ignored; controller drives closing).
    from PySide6.QtGui import QCloseEvent

    event = QCloseEvent()
    dialog.closeEvent(event)
    assert dismissed == [True]
    assert not event.isAccepted()
    dialog.force_close()


def test_redaction_dialog_preview_and_edit(qtbot):
    dialog = RedactionDialog(9, "My password is [REDACTED]", dev_mode=True)
    qtbot.addWidget(dialog)
    requests = []
    dialog.replace_requested.connect(lambda token, text: requests.append((token, text)))
    dialog.show()
    assert dialog._dev_banner.isVisible()
    assert dialog.redacted_text() == "My password is [REDACTED]"
    dialog._text_edit.setPlainText("My password is [EDITED]")
    dialog._replace_button.click()
    assert requests == [(9, "My password is [EDITED]")]
    assert not dialog._replace_button.isEnabled()
    # Closing/Escape is ignored while a replacement is in flight.
    dialog.reject()
    assert dialog.isVisible()
    dialog.set_error("Clipboard changed")
    assert dialog._error_label.isVisible()
    assert dialog._replace_button.isEnabled()
    assert dialog._replace_button.text() == "Replace clipboard with redacted version"
    dialog.force_close()

    unchanged = RedactionDialog(10, "same text", dev_mode=False, unchanged=True)
    qtbot.addWidget(unchanged)
    unchanged.show()
    assert unchanged._unchanged_label.isVisible()


def test_settings_dialog_values_and_signals(qtbot):
    config = AppConfig(
        protection=ProtectionConfig(enabled=True, threshold=0.605),
        cliboaid=CliboaidConfig(config_path="/tmp/cliboaid.toml"),
    )
    dialog = SettingsDialog(
        config,
        ok_state(),
        autostart_enabled=False,
        config_load_error=None,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    saved = []
    retried = []
    dialog.save_requested.connect(lambda cfg, auto: saved.append((cfg, auto)))
    dialog.retry_requested.connect(lambda: retried.append(True))

    assert dialog._threshold_spin.value() == pytest.approx(60.5)
    dialog._threshold_spin.setValue(72)
    dialog._enabled_check.setChecked(False)
    dialog._notifications_check.setChecked(False)
    dialog._auto_open_check.setChecked(True)
    dialog._preload_check.setChecked(False)
    dialog._autostart_check.setChecked(True)
    dialog._path_edit.setText("/tmp/other.toml")
    dialog._allow_remote_detection.setChecked(True)
    dialog._allow_remote_actions.setChecked(True)
    dialog._on_save()
    assert len(saved) == 1
    new_config, autostart = saved[0]
    assert new_config.protection.enabled is False
    assert new_config.protection.threshold == 0.72
    assert new_config.cliboaid.config_path == "/tmp/other.toml"
    assert new_config.ui.notifications is False
    assert new_config.ui.open_dialog_automatically is True
    assert new_config.ai.preload is False
    assert new_config.privacy.allow_remote_detection is True
    assert new_config.privacy.allow_remote_actions is True
    assert autostart is True

    dialog.clear_error()
    # Unavailable state shows detail and allows retry.
    unavailable = AiState(
        status="unavailable",
        detail="Cliboaid configuration not found.",
        config_path="/tmp/cliboaid.toml",
    )
    dialog.update_ai_state(unavailable)
    assert "unavailable" in dialog._ai_status_label.text().lower()
    assert "/tmp/cliboaid.toml" in dialog._ai_status_label.text()
    assert dialog._retry_button.isEnabled()
    dialog._retry_button.click()
    assert retried == [True]

    # Remote endpoints are called out in settings.
    remote = ok_state(
        remote_detection=True,
        remote_detection_host="192.0.2.10",
        remote_explain=True,
        remote_redact=True,
        remote_action_hosts=("192.0.2.10",),
        explain_available=False,
        redact_available=False,
    )
    dialog.update_ai_state(remote)
    assert "192.0.2.10" in dialog._remote_info_label.text()
    assert dialog._remote_info_label.isVisible()

    dev = AiState(
        status="dev",
        detail="dev",
        is_dev_mode=True,
        detection_available=True,
        explain_available=True,
        redact_available=True,
    )
    dialog.update_ai_state(dev)
    assert dialog._dev_banner.isVisible()
    assert not dialog._path_edit.isEnabled()
    assert not dialog._browse_button.isEnabled()
    assert not dialog._retry_button.isEnabled()


def test_icons_and_tray_states(qtbot):
    for state in ("protected", "dev", "warning", "paused", "unavailable", "disabled"):
        assert not state_icon(state).isNull()
    state = ok_state()
    snapshot = StatusSnapshot(
        protection_enabled=True,
        paused=False,
        paused_forever=False,
        pause_deadline=None,
        pause_remaining_seconds=None,
        ai_state=state,
        has_warning=False,
        pending_action=None,
        analyzing=False,
        clipboard_error=None,
    )
    assert select_icon_state(snapshot) == "protected"
    tray = TrayIcon()
    tray.update_state(snapshot)
    assert "Protection active" in tray.tray_icon().toolTip()
    assert not tray._review_action.isVisible()
    assert tray._pause_menu.menuAction().isVisible()
    assert tray._pause_menu.menuAction().isEnabled()
    assert not tray._resume_action.isVisible()

    warning_snapshot = StatusSnapshot(
        **{**snapshot.__dict__, "has_warning": True, "paused": True}
    )
    assert select_icon_state(warning_snapshot) == "warning"
    tray.update_state(warning_snapshot)
    assert tray._review_action.isVisible()
    assert tray._resume_action.isVisible()
    assert not tray._pause_menu.menuAction().isVisible()

    disabled_snapshot = StatusSnapshot(
        **{**snapshot.__dict__, "protection_enabled": False}
    )
    tray.update_state(disabled_snapshot)
    assert tray._pause_menu.menuAction().isVisible()
    assert not tray._pause_menu.menuAction().isEnabled()

    tray.update_state(snapshot)
    paused = []
    tray.pause_requested.connect(lambda minutes: paused.append(minutes))
    tray._pause_menu.actions()[0].trigger()
    assert paused == [15]


def test_notification_manager_callback_dispatch(qtbot):
    manager = NotificationManager()
    calls = []
    try:
        manager._callbacks[7] = {"default": lambda: calls.append("default")}
        message = QDBusMessage.createSignal("/org/freedesktop/Notifications", "org.freedesktop.Notifications", "ActionInvoked")
        message.setArguments([7, "default"])
        manager.on_action_invoked(message)
        assert calls == ["default"]
        # Action callbacks are consumed on invocation.
        manager.on_action_invoked(message)
        assert calls == ["default"]
        closed = QDBusMessage.createSignal("/org/freedesktop/Notifications", "org.freedesktop.Notifications", "NotificationClosed")
        closed.setArguments([7, 2])
        manager.on_notification_closed(closed)
        assert 7 not in manager._callbacks
    finally:
        manager.shutdown()


def test_notification_wire_signatures_use_uint32_and_string_arrays():
    from jeepney import HeaderFields

    notify = build_notify_message("Summary", "Body", actions=[("review", "Review")])
    assert notify.header.fields[HeaderFields.signature] == NOTIFY_SIGNATURE
    assert NOTIFY_SIGNATURE == "susssasa{sv}i"
    assert notify.header.flags & 2  # no_auto_start
    assert notify.body[1] == 0
    assert notify.body[5] == ["review", "Review"]

    close = build_close_message(42)
    assert close.header.fields[HeaderFields.signature] == "u"
    assert close.body == (42,)


def test_notification_async_failure_cleans_tag_and_calls_fallback(qtbot):
    manager = NotificationManager()
    try:
        failures = []
        state = {"id": None, "cancelled": False, "callbacks": {}}
        manager._tag_states["warning"] = state
        manager._pending[5] = _PendingNotify(
            request_id=5,
            tag="warning",
            state=state,
            callbacks={},
            failure_callback=lambda: failures.append(True),
            message=None,
        )
        manager._on_notify_finished(5, -1, False, "InvalidArgs")
        assert failures == [True]
        assert "warning" not in manager._tag_states
        assert 5 not in manager._pending
    finally:
        manager.shutdown()


class FakeClipboardBackend:
    name = "fake"

    def __init__(self):
        self.on_event = None
        self.on_error = None
        self.writes: list[str] = []
        self.started = False
        self.stopped = False

    def start(self, on_event, on_error):
        self.on_event = on_event
        self.on_error = on_error
        self.started = True

    def stop(self):
        self.stopped = True

    def write_text(self, text: str):
        self.writes.append(text)

    def emit(self, event: ClipboardEvent):
        assert self.on_event is not None
        self.on_event(event)

    def emit_text(self, text: str):
        self.emit(
            ClipboardEvent(
                kind="text", text=text, mime_type="text/plain", digest=content_digest(text)
            )
        )


def test_application_end_to_end_dev_workflow(qapp, qtbot, tmp_path):
    config_path = tmp_path / "config.toml"
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=False, open_dialog_automatically=False),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    backend = FakeClipboardBackend()
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=True,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=backend,
    )
    guard.start()
    try:
        qtbot.waitUntil(lambda: guard._ai.state.status == "dev", timeout=30000)
        assert backend.started is True
        assert guard._ai.state.is_dev_mode is True

        secret = "My password is hunter2"
        backend.emit_text(secret)
        qtbot.waitUntil(
            lambda: guard._warning_dialog is not None and guard._warning_dialog.isVisible(),
            timeout=10000,
        )
        dialog = guard._warning_dialog
        assert dialog is not None
        assert dialog._dev_banner.isVisible()
        assert "hunter2" not in dialog._score_label.text()
        assert not dialog._explanation_edit.isVisible()

        dialog._explain_button.click()
        qtbot.waitUntil(lambda: dialog._explanation_edit.isVisible(), timeout=10000)
        explanation = dialog._explanation_edit.toPlainText()
        assert "Development mode" in explanation
        assert "hunter2" not in explanation

        dialog._redact_button.click()
        qtbot.waitUntil(
            lambda: guard._redaction_dialog is not None
            and guard._redaction_dialog.isVisible(),
            timeout=10000,
        )
        redaction_dialog = guard._redaction_dialog
        assert redaction_dialog is not None
        assert redaction_dialog._dev_banner.isVisible()
        preview = redaction_dialog.redacted_text()
        assert "hunter2" not in preview
        assert "[REDACTED]" in preview
        redaction_dialog._text_edit.setPlainText(preview + " (edited)")
        redaction_dialog._replace_button.click()
        qtbot.waitUntil(lambda: len(backend.writes) == 1, timeout=5000)
        assert backend.writes[0] == preview + " (edited)"
        assert "hunter2" not in backend.writes[0]
        qtbot.waitUntil(lambda: guard._controller.current_item is None, timeout=5000)
        qtbot.waitUntil(lambda: guard._warning_dialog is None, timeout=5000)
        qtbot.waitUntil(lambda: guard._redaction_dialog is None, timeout=5000)

        # Dismiss workflow leaves clipboard untouched.
        backend.emit_text("My API key is abc123")
        qtbot.waitUntil(
            lambda: guard._warning_dialog is not None and guard._warning_dialog.isVisible(),
            timeout=10000,
        )
        assert guard._warning_dialog is not None
        guard._warning_dialog._dismiss_button.click()
        qtbot.waitUntil(lambda: guard._controller.current_item is None, timeout=5000)
        qtbot.waitUntil(lambda: guard._warning_dialog is None, timeout=5000)
        assert len(backend.writes) == 1
        # No clipboard content was persisted anywhere on disk.
        for path in tmp_path.rglob("*"):
            if path.is_file():
                content = path.read_bytes()
                assert secret.encode() not in content
                assert b"abc123" not in content
    finally:
        guard.shutdown()
    assert backend.stopped is True


def test_application_consecutive_redaction_replacements_complete(
    qapp, qtbot, tmp_path
):
    class ThreadedFakeClipboardBackend(FakeClipboardBackend):
        can_write_in_thread = True

    config_path = tmp_path / "config.toml"
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=False, open_dialog_automatically=False),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    backend = ThreadedFakeClipboardBackend()
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=True,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=backend,
    )
    guard.start()
    try:
        qtbot.waitUntil(lambda: guard._ai.state.status == "dev", timeout=30000)
        for index, secret in enumerate(
            ("My password is hunter2", "My API key is abc123"), start=1
        ):
            backend.emit_text(secret)
            qtbot.waitUntil(
                lambda: guard._warning_dialog is not None
                and guard._warning_dialog.isVisible(),
                timeout=10000,
            )
            assert guard._warning_dialog is not None
            guard._warning_dialog._redact_button.click()
            qtbot.waitUntil(
                lambda: guard._redaction_dialog is not None
                and guard._redaction_dialog.isVisible(),
                timeout=10000,
            )
            redaction_dialog = guard._redaction_dialog
            assert redaction_dialog is not None
            redaction_dialog._replace_button.click()
            qtbot.waitUntil(lambda: len(backend.writes) == index, timeout=5000)
            qtbot.waitUntil(lambda: guard._redaction_dialog is None, timeout=5000)
            qtbot.waitUntil(
                lambda: guard._controller.current_item is None, timeout=5000
            )
    finally:
        guard.shutdown()


def test_application_replace_timeout_shows_error_and_logs(
    qapp, qtbot, tmp_path, caplog
):
    class BlockingThreadedBackend(FakeClipboardBackend):
        can_write_in_thread = True

        def __init__(self):
            super().__init__()
            self.write_started = threading.Event()
            self.release = threading.Event()

        def write_text(self, text: str):
            self.write_started.set()
            self.release.wait(timeout=5)
            super().write_text(text)

    config_path = tmp_path / "config.toml"
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=False, open_dialog_automatically=False),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    backend = BlockingThreadedBackend()
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=True,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=backend,
    )
    guard.start()
    try:
        qtbot.waitUntil(lambda: guard._ai.state.status == "dev", timeout=30000)
        backend.emit_text("My password is hunter2")
        qtbot.waitUntil(
            lambda: guard._warning_dialog is not None
            and guard._warning_dialog.isVisible(),
            timeout=10000,
        )
        assert guard._warning_dialog is not None
        guard._warning_dialog._redact_button.click()
        qtbot.waitUntil(
            lambda: guard._redaction_dialog is not None
            and guard._redaction_dialog.isVisible(),
            timeout=10000,
        )
        dialog = guard._redaction_dialog
        assert dialog is not None
        dialog._replace_button.click()
        qtbot.waitUntil(lambda: backend.write_started.is_set(), timeout=3000)
        with caplog.at_level(logging.INFO):
            guard._on_replace_timeout()
        assert dialog._busy is False
        assert dialog._error_label.isVisible()
        assert "Timed out" in dialog._error_label.text()
        assert dialog._replace_button.isEnabled()
        assert "timed out" in caplog.text.lower()
        assert "hunter2" not in caplog.text
        backend.release.set()
        qtbot.waitUntil(lambda: len(backend.writes) == 1, timeout=5000)
    finally:
        backend.release.set()
        guard.shutdown()


def test_redaction_cancel_returns_to_warning_dialog(qapp, qtbot, tmp_path):
    config_path = tmp_path / "config.toml"
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=False, open_dialog_automatically=False),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    backend = FakeClipboardBackend()
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=True,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=backend,
    )
    guard.start()
    try:
        qtbot.waitUntil(lambda: guard._ai.state.status == "dev", timeout=30000)
        backend.emit_text("My password is hunter2")
        qtbot.waitUntil(
            lambda: guard._warning_dialog is not None and guard._warning_dialog.isVisible(),
            timeout=10000,
        )
        assert guard._warning_dialog is not None
        guard._warning_dialog._redact_button.click()
        qtbot.waitUntil(
            lambda: guard._redaction_dialog is not None
            and guard._redaction_dialog.isVisible(),
            timeout=10000,
        )
        assert guard._warning_dialog is not None
        assert not guard._warning_dialog.isVisible()
        guard._redaction_dialog.reject()
        qtbot.waitUntil(lambda: guard._redaction_dialog is None, timeout=5000)
        qtbot.waitUntil(
            lambda: guard._warning_dialog is not None and guard._warning_dialog.isVisible(),
            timeout=5000,
        )
        assert guard._controller.warning_info() is not None
        guard._warning_dialog._dismiss_button.click()
        qtbot.waitUntil(lambda: guard._controller.current_item is None, timeout=5000)
    finally:
        guard.shutdown()


def test_application_notification_review_and_dismiss_flow(qapp, qtbot, tmp_path):
    config_path = tmp_path / "config.toml"
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=True, open_dialog_automatically=False),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    backend = FakeClipboardBackend()
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=True,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=backend,
    )
    captured = []

    closed_tags = []

    def fake_notify(
        summary,
        body,
        *,
        actions=None,
        callbacks=None,
        timeout_ms=5000,
        tag=None,
        failure_callback=None,
    ):
        captured.append(
            (summary, body, actions or [], callbacks or {}, tag, failure_callback)
        )
        return True

    guard._notifications.notify = fake_notify
    guard._notifications.close = lambda _id=None: None
    guard._notifications.close_tag = lambda tag: closed_tags.append(tag)
    guard._notifications.is_available = lambda: True
    guard.start()
    try:
        qtbot.waitUntil(lambda: guard._ai.state.status == "dev", timeout=30000)
        secret = "My password is hunter2"
        backend.emit_text(secret)
        qtbot.waitUntil(lambda: len(captured) >= 1, timeout=10000)
        summary, body, actions, callbacks, tag, failure_callback = captured[0]
        assert tag == "warning"
        assert secret not in summary
        assert secret not in body
        assert ("review", "Review") in actions
        assert ("dismiss", "Dismiss") in actions
        # Default notification UX does not auto-open a focus-stealing dialog.
        assert guard._warning_dialog is None
        assert guard._controller.current_item is not None

        # If the async D-Bus notification later fails, fall back to the dialog.
        assert callable(failure_callback)
        failure_callback()
        qtbot.waitUntil(
            lambda: guard._warning_dialog is not None and guard._warning_dialog.isVisible(),
            timeout=5000,
        )
        callbacks["dismiss"]()
        qtbot.waitUntil(lambda: guard._controller.current_item is None, timeout=5000)
        qtbot.waitUntil(lambda: guard._warning_dialog is None, timeout=5000)

        backend.emit_text("My API key is abc123")
        qtbot.waitUntil(lambda: len(captured) >= 2, timeout=10000)
        _summary2, _body2, _actions2, callbacks2, _tag2, _failure2 = captured[1]
        assert guard._warning_dialog is None
        callbacks2["review"]()
        qtbot.waitUntil(
            lambda: guard._warning_dialog is not None and guard._warning_dialog.isVisible(),
            timeout=5000,
        )
        callbacks2["dismiss"]()
        qtbot.waitUntil(lambda: guard._controller.current_item is None, timeout=5000)
        qtbot.waitUntil(lambda: guard._warning_dialog is None, timeout=5000)
    finally:
        guard.shutdown()


def test_application_settings_save_persists_and_applies(qapp, qtbot, tmp_path, isolated_xdg):
    from cliboaid_guard.autostart import autostart_path
    from cliboaid_guard.config import default_app_config_path, load_app_config

    config_path = default_app_config_path()
    backend = FakeClipboardBackend()
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=False,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=backend,
    )
    guard.start()
    try:
        qtbot.waitUntil(lambda: guard._ai.state.status == "unavailable", timeout=10000)
        guard.show_settings()
        dialog = guard._settings_dialog
        assert dialog is not None
        dialog._threshold_spin.setValue(75)
        dialog._notifications_check.setChecked(False)
        dialog._preload_check.setChecked(False)
        dialog._autostart_check.setChecked(True)
        dialog._on_save()
        qtbot.waitUntil(lambda: config_path.is_file(), timeout=5000)
        saved = load_app_config(config_path)
        assert saved.protection.threshold == 0.75
        assert saved.ui.notifications is False
        assert saved.ai.preload is False
        assert guard._config.protection.threshold == 0.75
        assert guard._controller._config.protection.threshold == 0.75
        assert autostart_path().is_file()
        assert "Cliboaid Guard" in autostart_path().read_text(encoding="utf-8")
    finally:
        guard.shutdown()


def test_application_normal_mode_missing_config_never_simulates(qapp, qtbot, tmp_path, isolated_xdg):
    config_path = tmp_path / "config.toml"
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=False),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    backend = FakeClipboardBackend()
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=False,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=backend,
    )
    guard.start()
    try:
        qtbot.waitUntil(lambda: guard._ai.state.status == "unavailable", timeout=10000)
        assert guard._ai.state.is_dev_mode is False
        assert guard._ai.state.detection_available is False
        backend.emit_text("My password is hunter2")
        qtbot.wait(300)
        assert guard._controller.current_item is None
        assert guard._warning_dialog is None
        assert backend.writes == []
        snapshot = guard._controller.snapshot()
        assert snapshot.ai_state.status == "unavailable"
        assert "not found" in snapshot.ai_state.detail.lower()
    finally:
        guard.shutdown()
