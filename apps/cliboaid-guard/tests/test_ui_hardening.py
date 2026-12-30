from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtDBus import QDBusMessage
from PySide6.QtGui import QCloseEvent, QKeyEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel

from cliboaid_guard.ai import AiState
from cliboaid_guard.autostart import (
    autostart_path,
    is_autostart_enabled,
    launch_command,
    set_autostart_enabled,
)
from cliboaid_guard.config import AppConfig, default_cliboaid_config_path
from cliboaid_guard.controller import WarningInfo
from cliboaid_guard.model_catalog import ProviderCatalog, ReasoningInfo
from cliboaid_guard.ui import notifications as notifications_module
from cliboaid_guard.ui.notifications import (
    NotificationManager,
    _PendingNotify,
    _QueuedCall,
)
from cliboaid_guard.ui.redaction_dialog import RedactionDialog
from cliboaid_guard.ui.settings_dialog import SettingsDialog
from cliboaid_guard.ui.warning_dialog import WarningDialog
from jeepney import HeaderFields, MessageType


@pytest.fixture(autouse=True)
def _force_no_session_bus(monkeypatch):
    """Keep notification tests deterministic and free of real D-Bus threads."""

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


# --------------------------------------------------------------------- settings
def test_settings_provider_switch_clears_credentials_without_auto_fetch(qtbot):
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    dialog._remote_enabled_check.setChecked(True)
    dialog._remote_api_key_edit.setText("sk-old-provider")
    dialog._remote_show_key_check.setChecked(True)

    go_index = dialog._remote_provider_combo.findData("opencode_go")
    dialog._remote_provider_combo.setCurrentIndex(go_index)
    assert dialog._remote_base_url_edit.text() == (
        "https://opencode.ai/inference/go/openai/v1"
    )
    assert dialog._remote_api_key_edit.text() == ""
    assert dialog._remote_api_key_edit.echoMode() == (
        dialog._remote_api_key_edit.EchoMode.Password
    )
    assert not dialog._remote_show_key_check.isChecked()

    dialog._remote_api_key_edit.setText("oc-secret")
    dialog._remote_show_key_check.setChecked(True)
    custom_index = dialog._remote_provider_combo.findData("custom")
    dialog._remote_provider_combo.setCurrentIndex(custom_index)
    assert dialog._remote_base_url_edit.text() == ""
    assert dialog._remote_api_key_edit.text() == ""
    assert not dialog._remote_show_key_check.isChecked()
    assert dialog._remote_api_key_edit.echoMode() == (
        dialog._remote_api_key_edit.EchoMode.Password
    )
    assert dialog._remote_decision_model_combo.count() == 0

    # Switching back does not resurrect the previous key either.
    dialog._remote_api_key_edit.setText("custom-secret")
    openrouter_index = dialog._remote_provider_combo.findData("openrouter")
    dialog._remote_provider_combo.setCurrentIndex(openrouter_index)
    assert dialog._remote_base_url_edit.text() == "https://openrouter.ai/api/v1"
    assert dialog._remote_api_key_edit.text() == ""


def test_settings_provider_switch_fetches_without_old_key_before_save(
    qapp, qtbot, monkeypatch
):
    calls: list[tuple[str, str | None, bool]] = []

    def fake_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        calls.append((base_url, api_key, decisions_api))
        return ProviderCatalog(chat_models=("model-x",), reasoning={})

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog", fake_fetch
    )
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=True,
    )
    qtbot.addWidget(dialog)
    dialog._remote_enabled_check.setChecked(True)
    qtbot.waitUntil(lambda: len(calls) >= 1, timeout=5000)
    calls.clear()

    dialog._remote_api_key_edit.setText("sk-old-provider")
    go_index = dialog._remote_provider_combo.findData("opencode_go")
    dialog._remote_provider_combo.setCurrentIndex(go_index)
    qtbot.waitUntil(lambda: len(calls) >= 1, timeout=5000)
    base_url, api_key, decisions_api = calls[-1]
    assert base_url == "https://opencode.ai/inference/go/openai/v1"
    assert api_key is None
    assert decisions_api is False


def test_settings_focus_out_fetch_is_debounced_and_cancelled_on_reject(
    qapp, qtbot, monkeypatch
):
    calls: list[tuple[str, str | None, bool]] = []

    def fake_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        calls.append((base_url, api_key, decisions_api))
        return ProviderCatalog(chat_models=("model-x",), reasoning={})

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog", fake_fetch
    )
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=True,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    dialog._remote_enabled_check.setChecked(True)
    qtbot.waitUntil(lambda: len(calls) >= 1, timeout=5000)
    calls.clear()
    dialog._remote_base_url_edit.setText("https://example.com/api/v1")
    dialog._on_remote_base_url_edited()
    assert dialog._base_url_fetch_timer.isActive()
    dialog.reject()
    assert not dialog._base_url_fetch_timer.isActive()
    qtbot.wait(450)
    assert calls == []


def test_settings_catalog_cache_tracks_api_key_fingerprint(qapp, qtbot, monkeypatch):
    calls: list[str | None] = []

    def fake_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        calls.append(api_key)
        return ProviderCatalog(chat_models=("model-a",), reasoning={})

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog", fake_fetch
    )
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    dialog._remote_enabled_check.setChecked(True)
    dialog._remote_api_key_edit.setText("key-one")
    dialog._start_catalog_fetch(force=False)
    qtbot.waitUntil(lambda: len(calls) == 1, timeout=5000)
    qtbot.waitUntil(lambda: bool(dialog._catalog_cache), timeout=5000)
    assert calls == ["key-one"]

    # Same key/base URL uses the cached catalog (no second request).
    dialog._start_catalog_fetch(force=False)
    assert calls == ["key-one"]
    first_key = dialog._catalog_key("https://openrouter.ai/api/v1")

    # Changing the key clears the cache and fingerprints differently.
    dialog._remote_api_key_edit.setText("key-two")
    assert dialog._catalog_cache == {}
    second_key = dialog._catalog_key("https://openrouter.ai/api/v1")
    assert first_key != second_key
    dialog._start_catalog_fetch(force=False)
    qtbot.waitUntil(lambda: len(calls) == 2, timeout=5000)
    assert calls == ["key-one", "key-two"]


def test_settings_validation_errors_are_visible_and_focus_invalid_field(
    qapp, qtbot
):
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    qapp.processEvents()
    saved = []
    dialog.save_requested.connect(lambda cfg, auto: saved.append(cfg))
    dialog._remote_enabled_check.setChecked(True)
    dialog._remote_llm_check.setChecked(True)
    dialog._remote_base_url_edit.setText("http://example.com/v1")
    dialog._remote_api_key_edit.setText("sk-http")
    dialog._allow_remote_actions.setChecked(True)
    dialog._on_save()
    assert saved == []
    assert dialog._error_label.isVisible()
    assert "https://" in dialog._error_label.text()
    assert "non-loopback" in dialog._error_label.text()
    content = dialog._scroll_area.widget()
    assert content is not None
    assert not content.isAncestorOf(dialog._error_label)
    # Error banner is outside the scroll area and remains visible when the
    # scroll area is scrolled.
    scrollbar = dialog._scroll_area.verticalScrollBar()
    scrollbar.setValue(scrollbar.maximum())
    assert dialog._error_label.isVisible()

    # Malformed IPv6 URL is converted to a validation error, no exception.
    dialog._remote_base_url_edit.setText("http://[::1")
    dialog._on_save()
    assert saved == []
    assert "not a valid URL" in dialog._error_label.text()
    dialog._start_catalog_fetch()
    assert "not a valid URL" in dialog._remote_models_status_label.text()

    # Missing API key focuses the API key field.
    dialog._remote_base_url_edit.setText("https://example.com/api/v1")
    dialog._remote_api_key_edit.clear()
    dialog._on_save()
    assert saved == []
    assert "API key" in dialog._error_label.text()
    assert dialog._remote_api_key_edit.hasFocus()

    # Normalizes query/fragment/endpoint suffixes on Save.
    dialog._remote_base_url_edit.setText(
        "https://example.com/api/v1/models/?x=1#fragment"
    )
    dialog._remote_api_key_edit.setText("sk-normalized")
    dialog._on_save()
    assert len(saved) == 1
    assert saved[0].remote.base_url == "https://example.com/api/v1"

    # Plain HTTP loopback requires explicit consent and focuses its checkbox.
    dialog._remote_provider_combo.setCurrentIndex(
        dialog._remote_provider_combo.findData("custom")
    )
    dialog._remote_base_url_edit.setText(
        "http://127.0.0.1:8000/v1/models?foo=1#bar"
    )
    assert dialog._remote_http_loopback_warning.isVisible()
    assert dialog._remote_http_loopback_consent.isVisible()
    dialog._remote_model_combo.setCurrentText("my-local-model")
    dialog._remote_decision_check.setChecked(False)
    saved.clear()
    dialog._on_save()
    assert saved == []
    assert "plain http://" in dialog._error_label.text()
    assert "loopback" in dialog._error_label.text()
    assert "unencrypted" in dialog._error_label.text()
    assert "consent" in dialog._error_label.text()
    assert dialog._remote_http_loopback_consent.hasFocus()
    dialog._remote_http_loopback_consent.setChecked(True)
    dialog._on_save()
    assert len(saved) == 1
    assert saved[0].remote.base_url == "http://127.0.0.1:8000/v1"


def test_settings_blocked_remote_capability_label_uses_state_booleans(qtbot):
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    state = AiState(
        status="blocked_remote",
        detail=(
            "Remote AI detection endpoint (192.0.2.10) is configured. Allow remote "
            "detection in Settings or use a local configuration."
        ),
        detection_available=False,
        explain_available=True,
        redact_available=True,
        remote_detection=True,
        remote_detection_host="192.0.2.10",
    )
    dialog.update_ai_state(state)
    text = dialog._capabilities_label.text()
    assert "Detection: blocked" in text
    assert "Explanation: available" in text
    assert "Redaction: available" in text
    assert "192.0.2.10" in dialog._ai_status_label.text()


def test_settings_browse_blank_path_uses_default_dir_or_home_(
    qtbot, monkeypatch, isolated_xdg
):
    starts: list[str] = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (starts.append(args[2]) or "", ""),
    )
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    dialog._path_edit.clear()
    dialog._browse_config()
    assert starts[-1] == str(Path.home())
    default_dir = default_cliboaid_config_path().parent
    default_dir.mkdir(parents=True, exist_ok=True)
    dialog._browse_config()
    assert starts[-1] == str(default_dir)


def test_settings_reasoning_combo_unknown_metadata_and_defaults(qtbot):
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    dialog._remote_enabled_check.setChecked(True)
    dialog._remote_model_metadata = {
        "unknown/model": ReasoningInfo(),
        "no-reasoning": ReasoningInfo(supported=False),
        "defaulted": ReasoningInfo(
            efforts=("none", "low", "medium", "high"),
            supported=True,
            default_effort="high",
            default_enabled=True,
        ),
        "disabled-default": ReasoningInfo(
            efforts=("none", "low", "high"),
            supported=True,
            default_effort="high",
            default_enabled=False,
        ),
    }
    dialog._remote_model_combo.setCurrentText("unknown/model")
    dialog._populate_reasoning_combo(selected="")
    data = [
        dialog._remote_reasoning_combo.itemData(i)
        for i in range(dialog._remote_reasoning_combo.count())
    ]
    assert data == ["", "none", "low", "medium", "high"]
    assert "minimal" not in data and "xhigh" not in data and "max" not in data

    dialog._remote_model_combo.setCurrentText("no-reasoning")
    dialog._populate_reasoning_combo(selected="")
    assert dialog._remote_reasoning_combo.count() == 1
    assert dialog._remote_reasoning_combo.currentData() == ""

    dialog._remote_model_combo.setCurrentText("defaulted")
    dialog._populate_reasoning_combo(selected="")
    assert dialog._remote_reasoning_combo.currentData() == "high"
    assert "default effort: high" in dialog._remote_reasoning_combo.toolTip()

    dialog._remote_model_combo.setCurrentText("disabled-default")
    dialog._populate_reasoning_combo(selected="")
    assert dialog._remote_reasoning_combo.currentData() == "none"

    # An explicit saved/selected effort wins over metadata defaults.
    dialog._remote_model_combo.setCurrentText("defaulted")
    dialog._populate_reasoning_combo(selected="low")
    assert dialog._remote_reasoning_combo.currentData() == "low"


def test_settings_preserves_saved_reasoning_effort_and_metadata_load(qtbot):
    from cliboaid_guard.config import RemoteConfig

    for saved in ("minimal", "xhigh", "max"):
        dialog = SettingsDialog(
            AppConfig(remote=RemoteConfig(reasoning_effort=saved)),
            ok_state(),
            autostart_enabled=False,
            auto_fetch_models=False,
        )
        qtbot.addWidget(dialog)
        assert dialog._remote_reasoning_combo.currentData() == saved
        saved_configs = []
        dialog.save_requested.connect(
            lambda cfg, auto: saved_configs.append(cfg)
        )
        dialog._on_save()
        assert len(saved_configs) == 1
        assert saved_configs[0].remote.reasoning_effort == saved

    dialog = SettingsDialog(
        AppConfig(remote=RemoteConfig(reasoning_effort="xhigh")),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    dialog._remote_enabled_check.setChecked(True)
    dialog._remote_model_combo.setCurrentText("m")
    dialog._apply_catalog(
        ProviderCatalog(
            chat_models=("m",),
            reasoning={
                "m": ReasoningInfo(efforts=("low", "high"), supported=True)
            },
        )
    )
    data = [
        dialog._remote_reasoning_combo.itemData(i)
        for i in range(dialog._remote_reasoning_combo.count())
    ]
    assert "xhigh" in data
    assert dialog._remote_reasoning_combo.currentData() == "xhigh"

    # When the provider explicitly says reasoning is unsupported, do not keep
    # an unsupported saved effort selectable.
    dialog._apply_catalog(
        ProviderCatalog(
            chat_models=("m",),
            reasoning={"m": ReasoningInfo(supported=False)},
        )
    )
    assert dialog._remote_reasoning_combo.count() == 1
    assert dialog._remote_reasoning_combo.currentData() == ""


def test_settings_browse_and_save_handle_bad_and_relative_config_paths(
    qapp, qtbot, monkeypatch, isolated_xdg
):
    starts: list[str] = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (starts.append(args[2]) or "", ""),
    )
    original_expanduser = Path.expanduser

    def guarded_expanduser(self):
        if str(self).startswith("~baduser"):
            raise RuntimeError("Could not find user baduser")
        return original_expanduser(self)

    monkeypatch.setattr(Path, "expanduser", guarded_expanduser)
    dialog = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    qapp.processEvents()
    dialog._path_edit.setText("~baduser/cfg.toml")
    dialog._browse_config()
    assert starts[-1] == str(Path.home())

    saved = []
    dialog.save_requested.connect(lambda cfg, auto: saved.append(cfg))
    dialog._on_save()
    assert saved == []
    assert "invalid home-relative path" in dialog._error_label.text()
    assert dialog._path_edit.hasFocus()

    dialog._path_edit.setText("relative-cliboaid.toml")
    dialog._on_save()
    assert len(saved) == 1
    normalized = Path(saved[0].cliboaid.config_path)
    assert normalized.is_absolute()
    assert normalized == (Path.cwd() / "relative-cliboaid.toml").resolve()


# ---------------------------------------------------------------- dialogs/a11y
def test_warning_dialog_escape_reject_emits_dismiss_once_and_force_close_silent(qtbot):
    dialog = WarningDialog()
    qtbot.addWidget(dialog)
    assert dialog.isModal()
    dismissed: list[str] = []
    dialog.dismiss_requested.connect(lambda: dismissed.append("dismiss"))
    info = WarningInfo(token=1, score=0.8, threshold=0.6, ai_state=ok_state())
    dialog.show_warning(info)
    QApplication.sendEvent(
        dialog,
        QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    assert dismissed == ["dismiss"]
    dialog.force_close()
    assert dismissed == ["dismiss"]
    dialog.reject()
    assert dismissed == ["dismiss"]

    dialog2 = WarningDialog()
    qtbot.addWidget(dialog2)
    dismissed2: list[str] = []
    dialog2.dismiss_requested.connect(lambda: dismissed2.append("dismiss"))
    dialog2.show_warning(
        WarningInfo(token=2, score=0.8, threshold=0.6, ai_state=ok_state())
    )
    dialog2._dismiss_button.click()
    dialog2._dismiss_button.click()
    assert dismissed2 == ["dismiss"]
    dialog2.force_close()
    assert dismissed2 == ["dismiss"]

    dialog3 = WarningDialog()
    qtbot.addWidget(dialog3)
    dismissed3: list[str] = []
    dialog3.dismiss_requested.connect(lambda: dismissed3.append("dismiss"))
    dialog3.show_warning(
        WarningInfo(token=3, score=0.8, threshold=0.6, ai_state=ok_state())
    )
    dialog3.force_close()
    assert dismissed3 == []


def test_redaction_dialog_busy_readonly_reentrancy_unchanged_and_clear(qtbot):
    dialog = RedactionDialog(9, "My password is [REDACTED]", dev_mode=False)
    qtbot.addWidget(dialog)
    assert dialog.isModal()
    requests = []
    dialog.replace_requested.connect(lambda token, text: requests.append((token, text)))
    dialog.show()
    dialog._replace_button.click()
    assert requests == [(9, "My password is [REDACTED]")]
    assert dialog._text_edit.isReadOnly() is True
    assert not dialog._replace_button.isEnabled()
    # Reentrant replace attempts and Escape/close are ignored while busy.
    dialog._on_replace()
    assert len(requests) == 1
    dialog.reject()
    assert dialog.isVisible()
    close_event = QCloseEvent()
    dialog.closeEvent(close_event)
    assert not close_event.isAccepted()
    dialog.set_error("Clipboard changed")
    assert dialog._text_edit.isReadOnly() is False
    assert dialog._replace_button.isEnabled()
    assert dialog._error_label.isVisible()
    dialog._text_edit.setPlainText("edited secret")
    dialog.reject()
    assert not dialog.isVisible()
    assert dialog.redacted_text() == ""

    close_dialog = RedactionDialog(10, "preview", dev_mode=False)
    qtbot.addWidget(close_dialog)
    close_dialog.show()
    close_event2 = QCloseEvent()
    close_dialog.closeEvent(close_event2)
    assert close_event2.isAccepted()
    assert close_dialog.redacted_text() == ""

    unchanged = RedactionDialog(11, "same text", dev_mode=False, unchanged=True)
    qtbot.addWidget(unchanged)
    assert unchanged._replace_button.toolTip()
    assert "unchanged content" in unchanged._replace_button.text()
    unchanged.show()
    assert unchanged._unchanged_label.isVisible()
    assert "identical" in unchanged._unchanged_label.text()
    assert "unchanged" in unchanged._unchanged_label.text()
    assert "unchanged content" in unchanged._replace_button.text()
    unchanged._text_edit.setPlainText("edited text")
    assert not unchanged._unchanged_label.isVisible()
    assert unchanged._replace_button.text() == "Replace clipboard with redacted version"
    assert "edited" in unchanged._replace_button.toolTip()
    unchanged._text_edit.setPlainText("same text")
    assert unchanged._unchanged_label.isVisible()
    assert "unchanged content" in unchanged._replace_button.text()
    unchanged.force_close()
    assert unchanged.redacted_text() == ""


def test_text_areas_accessibility_theme_roles_and_selectable_status(qtbot):
    settings = SettingsDialog(
        AppConfig(),
        ok_state(),
        autostart_enabled=False,
        auto_fetch_models=False,
    )
    qtbot.addWidget(settings)
    assert settings._path_edit.accessibleName()
    assert "TOML" in settings._path_edit.accessibleDescription()
    assert any(
        label.buddy() is settings._path_edit
        for label in settings.findChildren(QLabel)
    )
    selectable = (
        Qt.TextInteractionFlag.TextSelectableByMouse
        | Qt.TextInteractionFlag.TextSelectableByKeyboard
    )
    assert (settings._ai_status_label.textInteractionFlags() & selectable) == selectable
    assert (settings._capabilities_label.textInteractionFlags() & selectable) == selectable
    assert (settings._error_label.textInteractionFlags() & selectable) == selectable

    warning = WarningDialog()
    qtbot.addWidget(warning)
    assert warning._explanation_edit.accessibleName() == "Explanation"
    assert warning._explanation_edit.accessibleDescription()
    assert warning._error_label.accessibleName() == "Warning dialog error"
    assert (warning._status_label.textInteractionFlags() & selectable) == selectable

    redaction = RedactionDialog(5, "preview", dev_mode=False)
    qtbot.addWidget(redaction)
    assert redaction._text_edit.accessibleName()
    assert redaction._text_edit.accessibleDescription()
    assert redaction._error_label.accessibleName() == "Redaction dialog error"

    for widget in (settings, warning, redaction):
        for label in widget.findChildren(QLabel):
            style = label.styleSheet()
            assert "palette(mid)" not in style
            assert "#" not in style


# ------------------------------------------------------------------ notification
def test_notification_worker_open_failure_emits_failure_callback_signal(
    qapp, qtbot, monkeypatch
):
    # Bus is forced unavailable by the autouse fixture, so no background
    # worker races on the queue. This test drives the only worker directly.
    manager = NotificationManager()
    assert manager._worker_thread is None
    manager._connected = True
    manager._service_available = True
    failures: list[str] = []
    monkeypatch.setattr(
        notifications_module,
        "open_dbus_connection",
        lambda **_kwargs: (_ for _ in ()).throw(OSError("bus down")),
    )
    try:
        assert (
            manager.notify(
                "Summary",
                "Body",
                failure_callback=lambda: failures.append("failed"),
                tag="warning",
            )
            is True
        )
        # Sentinel is queued before running the worker so the loop is bounded.
        manager._queue.put_nowait(None)
        manager._worker_loop()
        qapp.processEvents()
        assert failures == ["failed"]
        assert manager._pending == {}
        assert "warning" not in manager._tag_states
    finally:
        manager.shutdown()


def test_notification_service_unregistered_skips_queued_notify(
    qapp, qtbot, monkeypatch
):
    manager = NotificationManager()
    monkeypatch.setattr(
        notifications_module,
        "open_dbus_connection",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("must not connect")),
    )
    failures: list[str] = []
    events: list[tuple[int, int, bool, str]] = []
    manager._notify_finished_signal.connect(
        lambda *args: events.append(args),
        Qt.ConnectionType.DirectConnection,
    )
    state = {"id": None, "cancelled": False, "callbacks": {}}
    manager._pending[11] = _PendingNotify(
        request_id=11,
        tag="warning",
        state=state,
        callbacks={},
        failure_callback=lambda: failures.append("failed"),
        message=None,
    )
    manager._tag_states["warning"] = state
    manager._queue.put_nowait(
        _QueuedCall(kind="notify", message=None, request_id=11)
    )
    try:
        manager._on_service_unregistered("org.freedesktop.Notifications")
        assert failures == ["failed"]
        assert manager._pending == {}
        manager._queue.put_nowait(None)
        manager._worker_loop()
        assert events == [(11, -1, False, "Cancelled")]
        assert failures == ["failed"]
    finally:
        manager.shutdown()


class _FakeThread:
    def __init__(self) -> None:
        self.joins: list[float | None] = []

    def is_alive(self) -> bool:
        return True

    def join(self, timeout: float | None = None) -> None:
        self.joins.append(timeout)


def test_notification_close_tag_cancels_queued_notify_without_connecting(
    qapp, qtbot, monkeypatch
):
    manager = NotificationManager()
    manager._connected = True
    manager._service_available = True
    open_calls: list[bool] = []

    def must_not_connect(**_kwargs):
        open_calls.append(True)
        raise AssertionError("must not connect")

    monkeypatch.setattr(
        notifications_module, "open_dbus_connection", must_not_connect
    )
    events: list[tuple[int, int, bool, str]] = []
    manager._notify_finished_signal.connect(
        lambda *args: events.append(args),
        Qt.ConnectionType.DirectConnection,
    )
    failures: list[str] = []
    try:
        assert (
            manager.notify(
                "Summary",
                "Body",
                tag="warning",
                failure_callback=lambda: failures.append("failed"),
            )
            is True
        )
        record = manager._pending[1]
        assert record.state is not None
        manager.close_tag("warning")
        assert record.cancelled is True
        assert record.state["cancelled"] is True
        manager._queue.put_nowait(None)
        manager._worker_loop()
        qapp.processEvents()
        assert open_calls == []
        assert events == [(1, -1, False, "Cancelled")]
        assert manager._pending == {}
        assert failures == []
    finally:
        manager.shutdown()


def test_notification_tag_replacement_cancels_queued_old_notify(
    qapp, qtbot, monkeypatch
):
    manager = NotificationManager()
    manager._connected = True
    manager._service_available = True
    open_count = 0

    def fail_open(**_kwargs):
        nonlocal open_count
        open_count += 1
        raise OSError("open failed")

    monkeypatch.setattr(
        notifications_module, "open_dbus_connection", fail_open
    )
    events: list[tuple[int, int, bool, str]] = []
    manager._notify_finished_signal.connect(
        lambda *args: events.append(args),
        Qt.ConnectionType.DirectConnection,
    )
    old_failures: list[str] = []
    new_failures: list[str] = []
    try:
        assert (
            manager.notify(
                "Old",
                "Body",
                tag="warning",
                failure_callback=lambda: old_failures.append("old"),
            )
            is True
        )
        old_record = manager._pending[1]
        assert (
            manager.notify(
                "New",
                "Body",
                tag="warning",
                failure_callback=lambda: new_failures.append("new"),
            )
            is True
        )
        new_record = manager._pending[2]
        assert old_record.cancelled is True
        assert new_record.cancelled is False
        manager._queue.put_nowait(None)
        manager._worker_loop()
        qapp.processEvents()
        assert open_count == 1
        assert events[0] == (1, -1, False, "Cancelled")
        assert events[1] == (2, -1, False, "OSError")
        assert old_failures == []
        assert new_failures == ["new"]
    finally:
        manager.shutdown()


def test_notification_shutdown_sets_closed_cleans_pending_and_joins_bounded(qtbot):
    manager = NotificationManager()
    failures: list[str] = []
    state = {"id": None, "cancelled": False, "callbacks": {}}
    manager._pending[3] = _PendingNotify(
        request_id=3,
        tag="warning",
        state=state,
        callbacks={},
        failure_callback=lambda: failures.append("failed"),
        message=None,
    )
    manager._tag_states["warning"] = state
    signal_thread = _FakeThread()
    worker_thread = _FakeThread()
    manager._signal_thread = signal_thread
    manager._worker_thread = worker_thread
    manager.shutdown()
    assert manager._closed is True
    assert manager._pending == {}
    assert manager._tag_states == {}
    assert failures == ["failed"]
    assert manager.notify("Summary", "Body") is False
    all_joins = signal_thread.joins + worker_thread.joins
    assert len(all_joins) == 2
    assert all(timeout is not None and 0 < timeout <= 2.0 for timeout in all_joins)
    manager.shutdown()
    assert len(signal_thread.joins) == 1
    assert len(worker_thread.joins) == 1


def test_notification_close_all_cancels_untagged_pending(qtbot):
    manager = NotificationManager()
    manager._connected = True
    worker = _FakeThread()
    manager._worker_thread = worker  # type: ignore[assignment]
    callbacks_called: list[str] = []
    failures: list[str] = []
    manager._pending[9] = _PendingNotify(
        request_id=9,
        tag=None,
        state=None,
        callbacks={"default": lambda: callbacks_called.append("called")},
        failure_callback=lambda: failures.append("failed"),
        message=None,
    )
    try:
        manager.close_all()
        record = manager._pending[9]
        assert record.cancelled is True
        assert record.failure_callback is None
        manager._on_notify_finished(9, 55, True, "")
        assert 55 not in manager._callbacks
        assert 55 not in manager._active_ids
        queued = manager._queue.get_nowait()
        assert queued.kind == "close"
        assert queued.message.body == (55,)
        assert callbacks_called == []
        assert failures == []
    finally:
        manager._connected = False
        manager._worker_thread = None
        manager.shutdown()


def test_notification_action_lookup_before_pop_and_unknown_ids_rejected(qtbot):
    manager = NotificationManager()
    calls: list[str] = []
    try:
        manager._callbacks[7] = {
            "review": lambda: calls.append("review"),
            "default": lambda: calls.append("default"),
        }
        manager._handle_action_invoked(7, "bogus")
        assert 7 in manager._callbacks
        assert calls == []
        manager._handle_action_invoked(99, "review")
        unknown_message = QDBusMessage.createSignal(
            "/org/freedesktop/Notifications",
            "org.freedesktop.Notifications",
            "ActionInvoked",
        )
        unknown_message.setArguments([99, "review"])
        manager.on_action_invoked(unknown_message)
        assert 99 not in manager._callbacks
        assert len(manager._early_signals) == 0
        manager._handle_action_invoked(7, "review")
        assert calls == ["review"]
        assert 7 not in manager._callbacks
        manager._callbacks[8] = {"review": lambda: calls.append("late")}
        manager._handle_notification_closed(99, 2)
        assert 8 in manager._callbacks
        manager._handle_notification_closed(8, 2)
        assert 8 not in manager._callbacks
    finally:
        manager.shutdown()


def test_notification_buffers_and_replays_early_action_and_closed_signals(qtbot):
    manager = NotificationManager()
    try:
        calls: list[str] = []
        manager._pending[1] = _PendingNotify(
            request_id=1,
            tag=None,
            state=None,
            callbacks={"review": lambda: calls.append("early-action")},
            failure_callback=None,
            message=None,
        )
        manager._handle_action_invoked(42, "review")
        assert calls == []
        assert len(manager._early_signals) == 1
        manager._on_notify_finished(1, 42, True, "")
        assert calls == ["early-action"]
        assert 42 in manager._active_ids
        assert 42 not in manager._callbacks
        assert len(manager._early_signals) == 0

        manager._pending[2] = _PendingNotify(
            request_id=2,
            tag=None,
            state=None,
            callbacks={"review": lambda: calls.append("should-not-run")},
            failure_callback=None,
            message=None,
        )
        manager._handle_notification_closed(43, 2)
        assert len(manager._early_signals) == 1
        manager._on_notify_finished(2, 43, True, "")
        assert 43 not in manager._active_ids
        assert 43 not in manager._callbacks
        assert calls == ["early-action"]
        assert len(manager._early_signals) == 0

        # Unknown IDs are rejected when nothing is in flight.
        manager._pending.clear()
        manager._handle_action_invoked(88, "review")
        assert len(manager._early_signals) == 0
    finally:
        manager.shutdown()


class _FakeReply:
    def __init__(
        self, body=(), message_type=MessageType.method_return
    ) -> None:
        self.body = body
        self.header = SimpleNamespace(message_type=message_type)


class _FakeDBusConn:
    def __init__(self, owner: str, on_receive, rules: list[str] | None = None) -> None:
        self.owner = owner
        self.on_receive = on_receive
        self.rules = rules if rules is not None else []
        self.closed = False

    def send_and_get_reply(self, msg, timeout=None):
        member = msg.header.fields.get(HeaderFields.member)
        if member == "GetNameOwner":
            return _FakeReply((self.owner,))
        if member == "AddMatch":
            self.rules.append(msg.body[0])
            return _FakeReply(())
        return _FakeReply(())

    def receive(self, timeout=0.0):
        return self.on_receive(self)

    def close(self):
        self.closed = True


def test_notification_signal_reader_reconnects_authenticates_sender_and_restarts(
    qapp, monkeypatch
):
    rules: list[str] = []
    manager = NotificationManager()
    calls: list[str] = []
    manager._callbacks[5] = {"review": lambda: calls.append("valid")}
    manager._callbacks[7] = {"review": lambda: calls.append("foreign")}

    open_count = 0

    def on_receive_conn2(_conn):
        manager._signal_refresh.set()
        raise TimeoutError

    conn3_state = {"step": 0}

    def make_msg(sender: str, notification_id: int, action: str):
        return SimpleNamespace(
            header=SimpleNamespace(
                message_type=MessageType.signal,
                fields={
                    HeaderFields.interface: "org.freedesktop.Notifications",
                    HeaderFields.path: "/org/freedesktop/Notifications",
                    HeaderFields.sender: sender,
                    HeaderFields.member: "ActionInvoked",
                },
            ),
            body=(notification_id, action),
        )

    def on_receive_conn3(_conn):
        step = conn3_state["step"]
        conn3_state["step"] += 1
        if step == 0:
            return make_msg(":1.99", 7, "review")
        if step == 1:
            return make_msg(":1.43", 5, "review")
        manager._signal_stop.set()
        raise TimeoutError

    def fake_open(**_kwargs):
        nonlocal open_count
        open_count += 1
        if open_count == 1:
            raise OSError("session bus temporarily unavailable")
        if open_count == 2:
            return _FakeDBusConn(":1.42", on_receive_conn2, rules)
        return _FakeDBusConn(":1.43", on_receive_conn3, rules)

    monkeypatch.setattr(notifications_module, "open_dbus_connection", fake_open)
    monkeypatch.setattr(notifications_module, "_SIGNAL_RECONNECT_INITIAL", 0.01)
    monkeypatch.setattr(notifications_module, "_SIGNAL_RECONNECT_MAX", 0.02)
    monkeypatch.setattr(notifications_module, "_SIGNAL_REFRESH_DELAY", 0.001)
    try:
        manager._signal_loop()
        qapp.processEvents()
        assert open_count >= 3
        assert any("sender=':1.42'" in rule for rule in rules)
        assert any("sender=':1.43'" in rule for rule in rules)
        assert all("sender='org.freedesktop.Notifications'" not in rule for rule in rules)
        assert calls == ["valid"]
        assert 7 in manager._callbacks
    finally:
        manager.shutdown()


# -------------------------------------------------------------------- autostart
def test_autostart_parses_disabled_flags_and_overwrites_invalid_utf8(
    isolated_xdg, monkeypatch
):
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/local/bin/cliboaid-guard")
    path = autostart_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "[Desktop Entry]\nType=Application\nExec=old --hidden\nHidden=true\n",
        encoding="utf-8",
    )
    assert not is_autostart_enabled()
    path.write_text(
        "[Desktop Entry]\nType=Application\nExec=old --hidden\n"
        "X-GNOME-Autostart-enabled=false\n",
        encoding="utf-8",
    )
    assert not is_autostart_enabled()
    path.write_text(
        "[Desktop Entry]\nType=Application\nExec=old --hidden\nHidden=false\n"
        "X-GNOME-Autostart-enabled=true\n",
        encoding="utf-8",
    )
    assert is_autostart_enabled()

    # Invalid UTF-8 existing file must not block overwriting/regeneration.
    path.write_bytes(b"\xff\xfe\x00not utf8")
    assert not is_autostart_enabled()
    set_autostart_enabled(True)
    text = path.read_text(encoding="utf-8")
    assert "Name=Cliboaid Guard" in text
    assert "Hidden=true" not in text
    assert is_autostart_enabled()

    # Stale disabled entry is regenerated when explicitly enabled.
    path.write_text(
        "[Desktop Entry]\nType=Application\nName=Cliboaid Guard\n"
        "Exec=/old/cliboaid-guard --hidden\nHidden=true\n",
        encoding="utf-8",
    )
    assert not is_autostart_enabled()
    set_autostart_enabled(True)
    regenerated = path.read_text(encoding="utf-8")
    assert "Hidden=true" not in regenerated
    assert "/old/cliboaid-guard" not in regenerated
    assert is_autostart_enabled()


def test_autostart_launcher_prefers_absolute_which_or_adjacent_script(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/local/bin/cliboaid-guard")
    assert launch_command() == "/usr/local/bin/cliboaid-guard --hidden"

    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    python_path = venv_bin / "python"
    python_path.write_text("", encoding="utf-8")
    adjacent = venv_bin / "cliboaid-guard"
    adjacent.write_text("#!/bin/sh\n", encoding="utf-8")
    adjacent.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(python_path))
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert launch_command() == f"{adjacent} --hidden"

    # A relative which result is not written verbatim; the adjacent script is
    # preferred and made absolute.
    monkeypatch.setattr("shutil.which", lambda _name: "bin/cliboaid-guard")
    assert launch_command() == f"{adjacent} --hidden"

    # Without an adjacent script, a relative which result is still made absolute.
    adjacent.unlink()
    monkeypatch.setattr("shutil.which", lambda _name: "bin/cliboaid-guard")
    cmd = launch_command()
    assert cmd.startswith(os.path.abspath("bin/cliboaid-guard"))
    assert "--config" not in cmd
    relative_cfg = launch_command("relative-config.toml")
    assert os.path.abspath("relative-config.toml") in relative_cfg


def test_autostart_ignores_relative_xdg_config_home(tmp_path, isolated_xdg):
    home = tmp_path / "home"
    expected = home / ".config" / "autostart" / "cliboaid-guard.desktop"
    for invalid in ("relative/config", "~", "~/cfg"):
        env = {"HOME": str(home), "XDG_CONFIG_HOME": invalid}
        assert autostart_path(env) == expected
        assert autostart_path(env).is_absolute()
    abs_env = {"HOME": str(home), "XDG_CONFIG_HOME": str(tmp_path / "xdg")}
    assert autostart_path(abs_env) == (
        tmp_path / "xdg" / "autostart" / "cliboaid-guard.desktop"
    )
