from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PySide6.QtCore import Qt

from cliboaid_guard.ai import AiState
from cliboaid_guard.config import AppConfig, RemoteConfig
from cliboaid_guard.model_catalog import (
    CatalogError,
    ProviderCatalog,
    ReasoningInfo,
    _reasoning_info,
    fetch_provider_catalog,
    normalize_provider_base_url,
)
from cliboaid_guard.ui.searchable_combo import SearchableComboBox
from cliboaid_guard.ui.settings_dialog import SettingsDialog


def test_searchable_combo_filters_with_case_insensitive_substring(qtbot):
    combo = SearchableComboBox()
    qtbot.addWidget(combo)
    combo.addItems(
        [
            "deepseek/deepseek-v4.1-flash",
            "cloudflare/clef-flash",
            "cloudflare/clef",
            "typesafe/jev-1.14",
        ]
    )
    assert combo.isEditable()
    completer = combo.search_completer
    assert completer.filterMode() == Qt.MatchFlag.MatchContains
    assert completer.caseSensitivity() == Qt.CaseSensitivity.CaseInsensitive
    completer.setCompletionPrefix("CLEF")
    matches = [
        completer.completionModel().index(i, 0).data()
        for i in range(completer.completionCount())
    ]
    assert "cloudflare/clef-flash" in matches
    assert "cloudflare/clef" in matches
    assert not any("deepseek" in item for item in matches)
    # Arbitrary IDs not in the list can still be entered.
    combo.setCurrentText("custom/unlisted-model")
    assert combo.currentText() == "custom/unlisted-model"


class CatalogServer:
    def __init__(
        self,
        *,
        reject_decision_query: bool = False,
        ignore_decision_filter: bool = False,
        redirect_url: str | None = None,
        oversized: bool = False,
        bad_status: bool = False,
        invalid_json: bool = False,
        include_typed_decision: bool = False,
        only_decision_general: bool = False,
    ) -> None:
        self.requests: list[tuple[str, str | None]] = []
        self.reject_decision_query = reject_decision_query
        self.ignore_decision_filter = ignore_decision_filter
        self.redirect_url = redirect_url
        self.oversized = oversized
        self.bad_status = bad_status
        self.invalid_json = invalid_json
        self.include_typed_decision = include_typed_decision
        self.only_decision_general = only_decision_general
        state = self

        def general_payload():
            if state.only_decision_general:
                return {
                    "data": [
                        {
                            "id": "typesafe/jev-1.14",
                            "architecture": {
                                "output_modalities": ["decisions"]
                            },
                        },
                        {
                            "id": "cloudflare/clef-flash",
                            "type": "decisions",
                        },
                    ]
                }
            items = [
                {
                    "id": "zeta/chat",
                    "architecture": {"output_modalities": ["text"]},
                    "reasoning": {
                        "supported_efforts": ["max", "high", "low", "none"],
                        "mandatory": False,
                    },
                },
                {
                    "id": "alpha/chat",
                    "architecture": {"output_modalities": ["text"]},
                    "capabilities": {
                        "reasoning": {
                            "supported": True,
                            "effort": ["low", "high"],
                        }
                    },
                },
                {
                    "id": "typesafe/jev-1.14",
                    "architecture": {"output_modalities": ["decisions"]},
                    "endpoints": ["/api/v1/decisions"],
                },
                {
                    "id": "cloudflare/clef-flash",
                    "architecture": {"output_modalities": ["decisions"]},
                    "endpoints": ["/api/v1/decisions"],
                },
                {
                    "id": "image/only",
                    "architecture": {"output_modalities": ["image"]},
                },
            ]
            if state.include_typed_decision:
                items.append({"id": "typed/decisions-only", "type": "decisions"})
            return {"data": items}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):  # noqa: N802
                state.requests.append(
                    (self.path, self.headers.get("Authorization"))
                )
                if state.bad_status:
                    self.wfile.write(b"HTTP/1.1 NOT-A-STATUS\r\n\r\n")
                    self.close_connection = True
                    return
                if state.redirect_url is not None:
                    self.send_response(302)
                    self.send_header("Location", state.redirect_url)
                    self.end_headers()
                    return
                if state.oversized:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(8 * 1024 * 1024 + 4096))
                    self.end_headers()
                    return
                if "output_modalities=decisions" in self.path:
                    if state.reject_decision_query:
                        self.send_response(404)
                        self.end_headers()
                        return
                    if state.ignore_decision_filter:
                        payload = general_payload()
                    else:
                        payload = {
                            "data": [
                                {"id": "typesafe/jev-1.14"},
                                {"id": "cloudflare/clef-flash"},
                            ]
                        }
                else:
                    payload = general_payload()
                if state.invalid_json:
                    data = b"{not valid json"
                else:
                    data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def test_fetch_provider_catalog_filters_chat_and_decisions_and_reasoning():
    server = CatalogServer()
    try:
        catalog = fetch_provider_catalog(
            server.base_url, api_key="secret-key", decisions_api=True
        )
        assert catalog.chat_models == ("alpha/chat", "zeta/chat")
        assert catalog.decision_models == (
            "typesafe/jev-1.14",
            "cloudflare/clef-flash",
        )
        zeta = catalog.reasoning["zeta/chat"]
        assert zeta.efforts == ("none", "low", "high", "max")
        assert zeta.mandatory is False
        alpha = catalog.reasoning["alpha/chat"]
        assert alpha.efforts == ("low", "high")
        assert alpha.supported is True
        auth_headers = {auth for _path, auth in server.requests}
        assert auth_headers == {"Bearer secret-key"}
    finally:
        server.close()


def test_fetch_provider_catalog_skips_decisions_query_when_unsupported():
    server = CatalogServer()
    try:
        catalog = fetch_provider_catalog(server.base_url)
        assert catalog.chat_models == ("alpha/chat", "zeta/chat")
        assert catalog.decision_models == (
            "typesafe/jev-1.14",
            "cloudflare/clef-flash",
        )
        assert len(server.requests) == 1
        assert server.requests[0][0] == "/v1/models"
        assert not any(
            "output_modalities=decisions" in path for path, _auth in server.requests
        )
    finally:
        server.close()


def test_fetch_provider_catalog_falls_back_to_general_catalog_for_decisions():
    server = CatalogServer(reject_decision_query=True)
    try:
        catalog = fetch_provider_catalog(server.base_url, decisions_api=True)
        assert catalog.chat_models == ("alpha/chat", "zeta/chat")
        assert catalog.decision_models == (
            "typesafe/jev-1.14",
            "cloudflare/clef-flash",
        )
    finally:
        server.close()


def test_fetch_provider_catalog_rejects_unfiltered_decisions_response():
    server = CatalogServer(ignore_decision_filter=True)
    try:
        catalog = fetch_provider_catalog(server.base_url, decisions_api=True)
        # The filtered response was the unfiltered catalog (including chat
        # models), so metadata fallback wins and chat models are not
        # advertised as decisions models.
        assert catalog.chat_models == ("alpha/chat", "zeta/chat")
        assert catalog.decision_models == (
            "typesafe/jev-1.14",
            "cloudflare/clef-flash",
        )
        assert "alpha/chat" not in catalog.decision_models
        assert any(
            path == "/v1/models?output_modalities=decisions"
            for path, _auth in server.requests
        )
    finally:
        server.close()


def test_decision_metadata_recognizes_type_decisions_without_architecture():
    server = CatalogServer(include_typed_decision=True)
    try:
        catalog = fetch_provider_catalog(server.base_url)
        assert "typed/decisions-only" in catalog.decision_models
        assert "typed/decisions-only" not in catalog.chat_models
    finally:
        server.close()


def test_filtered_decisions_accepted_when_general_catalog_is_decisions_only():
    server = CatalogServer(only_decision_general=True)
    try:
        catalog = fetch_provider_catalog(server.base_url, decisions_api=True)
        assert catalog.chat_models == ()
        assert catalog.decision_models == (
            "typesafe/jev-1.14",
            "cloudflare/clef-flash",
        )
    finally:
        server.close()


def test_fetch_provider_catalog_normalizes_base_url_components():
    server = CatalogServer()
    try:
        catalog = fetch_provider_catalog(
            server.base_url + "/models/?x=1#fragment",
            api_key="secret-key",
            decisions_api=True,
        )
        assert catalog.chat_models == ("alpha/chat", "zeta/chat")
        paths = [path for path, _auth in server.requests]
        assert paths[0] == "/v1/models"
        assert paths[1] == "/v1/models?output_modalities=decisions"
    finally:
        server.close()


def test_normalize_provider_base_url_rules():
    assert (
        normalize_provider_base_url("https://example.com/api/v1/")
        == "https://example.com/api/v1"
    )
    assert (
        normalize_provider_base_url(
            "https://example.com/api/v1/chat/completions?x=1#frag"
        )
        == "https://example.com/api/v1"
    )
    assert (
        normalize_provider_base_url("http://127.0.0.1:8000/v1/models")
        == "http://127.0.0.1:8000/v1"
    )
    assert (
        normalize_provider_base_url("http://[::1]:8000/v1/decisions?x=1")
        == "http://[::1]:8000/v1"
    )
    assert normalize_provider_base_url("http://localhost:1234/v1") == (
        "http://localhost:1234/v1"
    )
    with pytest.raises(CatalogError, match="https"):
        normalize_provider_base_url("http://example.com/v1")
    with pytest.raises(CatalogError, match="not a valid URL"):
        normalize_provider_base_url("http://[::1")
    with pytest.raises(CatalogError, match="invalid host or port"):
        normalize_provider_base_url("https://example.com:notaport/v1")
    with pytest.raises(CatalogError, match="credentials"):
        normalize_provider_base_url("https://user:secret@example.com/v1")
    with pytest.raises(CatalogError, match="http"):
        normalize_provider_base_url("not-a-url")


def test_fetch_provider_catalog_rejects_redirect_without_forwarding_auth():
    target = CatalogServer()
    source = CatalogServer(redirect_url=target.base_url + "/models")
    try:
        with pytest.raises(CatalogError, match="redirect"):
            fetch_provider_catalog(
                source.base_url, api_key="super-secret-key", timeout=2.0
            )
        assert target.requests == []
    finally:
        source.close()
        target.close()


def test_fetch_provider_catalog_bounds_body_and_handles_protocol_errors():
    oversized = CatalogServer(oversized=True)
    bad_status = CatalogServer(bad_status=True)
    invalid_json = CatalogServer(invalid_json=True)
    try:
        with pytest.raises(CatalogError, match="too large"):
            fetch_provider_catalog(oversized.base_url, timeout=2.0)
        with pytest.raises(CatalogError, match="Could not reach"):
            fetch_provider_catalog(bad_status.base_url, timeout=2.0)
        with pytest.raises(CatalogError, match="invalid JSON"):
            fetch_provider_catalog(invalid_json.base_url, timeout=2.0)
    finally:
        oversized.close()
        bad_status.close()
        invalid_json.close()


def test_fetch_provider_catalog_errors_are_safe():
    with pytest.raises(CatalogError, match="http"):
        fetch_provider_catalog("not-a-url")
    with pytest.raises(CatalogError):
        fetch_provider_catalog("http://127.0.0.1:1/v1", timeout=1.0)


def test_reasoning_metadata_parser_handles_empty_false_scalar_and_merged_fields():
    empty = _reasoning_info({"reasoning": {}})
    assert empty.supported is None
    assert empty.efforts == ()

    false_flag = _reasoning_info({"reasoning": {"supported": False}})
    assert false_flag.supported is False

    coerced = _reasoning_info(
        {
            "reasoning": {
                "supported": "yes",
                "mandatory": "yes",
                "default_enabled": "false",
                "default_effort": "TURBO",
            }
        }
    )
    assert coerced.supported is None
    assert coerced.mandatory is False
    assert coerced.default_enabled is None
    assert coerced.default_effort is None

    scalar = _reasoning_info({"reasoning": {"effort": "high"}})
    assert scalar.supported is True
    assert scalar.efforts == ("high",)

    merged = _reasoning_info(
        {
            "reasoning": {
                "supported_efforts": ["low"],
                "mandatory": False,
            },
            "capabilities": {
                "reasoning": {
                    "supported": True,
                    "efforts": ["medium"],
                    "effort": "high",
                    "mandatory": True,
                    "default_effort": "HIGH",
                    "default_enabled": True,
                }
            },
        }
    )
    assert merged.efforts == ("low", "medium", "high")
    assert merged.mandatory is True
    assert merged.supported is True
    assert merged.default_effort == "high"
    assert merged.default_enabled is True

    params_only = _reasoning_info(
        {"supported_parameters": ["reasoning", "temperature"]}
    )
    assert params_only.supported is True
    assert params_only.efforts == ()

    unrelated_params = _reasoning_info({"supported_parameters": ["temperature"]})
    assert unrelated_params.supported is None

    false_wins = _reasoning_info(
        {
            "reasoning": {"supported": False},
            "capabilities": {"reasoning": {"supported": True, "effort": "low"}},
        }
    )
    assert false_wins.supported is False
    assert false_wins.efforts == ("low",)


def _ok_state() -> AiState:
    return AiState(
        status="ok",
        detail="AI protection active.",
        detection_available=True,
        explain_available=True,
        redact_available=True,
    )


def test_settings_dialog_fetches_model_catalog_and_updates_reasoning(
    qapp, qtbot, monkeypatch
):
    catalog = ProviderCatalog(
        chat_models=("api/model-a", "api/model-b"),
        decision_models=("typesafe/jev-1.14", "cloudflare/clef-flash"),
        reasoning={
            "api/model-a": ReasoningInfo(
                efforts=("low", "high", "max"), mandatory=True
            ),
            "api/model-b": ReasoningInfo(
                efforts=("none", "low", "medium", "high"), mandatory=False
            ),
        },
    )
    calls = []

    def fake_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        calls.append((base_url, api_key, decisions_api))
        return catalog

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog", fake_fetch
    )
    dialog = SettingsDialog(
        AppConfig(),
        _ok_state(),
        autostart_enabled=False,
        auto_fetch_models=True,
    )
    qtbot.addWidget(dialog)
    assert isinstance(dialog._remote_model_combo, SearchableComboBox)
    assert isinstance(dialog._remote_decision_model_combo, SearchableComboBox)
    dialog._remote_enabled_check.setChecked(True)
    qtbot.waitUntil(
        lambda: dialog._remote_model_combo.findText("api/model-a") >= 0, timeout=5000
    )
    assert calls and calls[0][0] == "https://openrouter.ai/api/v1"
    assert calls[0][2] is True
    assert "Loaded 2 LLM models" in dialog._remote_models_status_label.text()
    assert dialog._remote_decision_model_combo.findText("cloudflare/clef-flash") >= 0

    # Reasoning options follow selected model metadata; mandatory models do
    # not offer reasoning "none".
    dialog._remote_model_combo.setCurrentText("api/model-a")
    efforts_a = [
        dialog._remote_reasoning_combo.itemData(i)
        for i in range(dialog._remote_reasoning_combo.count())
    ]
    assert efforts_a == ["", "low", "high", "max"]
    dialog._remote_model_combo.setCurrentText("api/model-b")
    efforts_b = [
        dialog._remote_reasoning_combo.itemData(i)
        for i in range(dialog._remote_reasoning_combo.count())
    ]
    assert "none" in efforts_b
    assert "medium" in efforts_b

    # Save uses the API-provided model IDs and selected reasoning effort. The
    # privacy opt-in must be checked explicitly.
    dialog._remote_api_key_edit.setText("sk-or-test")
    dialog._remote_decision_check.setChecked(True)
    dialog._allow_remote_actions.setChecked(True)
    dialog._allow_remote_detection.setChecked(True)
    dialog._remote_decision_model_combo.setCurrentText("cloudflare/clef-flash")
    index = dialog._remote_reasoning_combo.findData("high")
    dialog._remote_reasoning_combo.setCurrentIndex(index)
    saved = []
    dialog.save_requested.connect(lambda cfg, auto: saved.append(cfg))
    dialog._on_save()
    assert len(saved) == 1
    assert saved[0].remote.model == "api/model-b"
    assert saved[0].remote.decision_model == "cloudflare/clef-flash"
    assert saved[0].remote.reasoning_effort == "high"


def test_settings_dialog_custom_catalog_uses_chat_fallback_and_no_decisions_query(
    qapp, qtbot, monkeypatch
):
    catalog = ProviderCatalog(
        chat_models=("local/chat-a", "local/chat-b"),
        decision_models=("typesafe/should-not-be-used",),
        reasoning={},
    )
    calls = []

    def fake_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        calls.append((base_url, api_key, decisions_api))
        return catalog

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog", fake_fetch
    )
    dialog = SettingsDialog(
        AppConfig(),
        _ok_state(),
        autostart_enabled=False,
        auto_fetch_models=True,
    )
    qtbot.addWidget(dialog)
    dialog._remote_enabled_check.setChecked(True)
    qtbot.waitUntil(lambda: bool(calls), timeout=5000)
    calls.clear()
    custom_index = dialog._remote_provider_combo.findData("custom")
    dialog._remote_provider_combo.setCurrentIndex(custom_index)
    assert dialog._remote_base_url_edit.text() == ""
    assert dialog._remote_decision_model_combo.count() == 0
    dialog._remote_base_url_edit.setText("http://127.0.0.1:8000/v1")
    dialog._start_catalog_fetch(force=True)
    assert calls == []
    assert "requires explicit consent" in dialog._remote_models_status_label.text()
    assert not dialog._remote_http_loopback_consent.isChecked()
    dialog._remote_http_loopback_consent.setChecked(True)
    qtbot.waitUntil(
        lambda: dialog._remote_model_combo.findText("local/chat-a") >= 0,
        timeout=5000,
    )
    assert calls and calls[-1][0] == "http://127.0.0.1:8000/v1"
    assert calls[-1][2] is False
    assert dialog._remote_decision_model_combo.findText("local/chat-a") >= 0
    assert dialog._remote_decision_model_combo.findText("typesafe/should-not-be-used") < 0
    assert "decision fallback uses the same chat-completions Yes/No model list" in (
        dialog._remote_models_status_label.text()
    )


def test_settings_dialog_loopback_fetch_waits_for_consent_with_key(
    qapp, qtbot, monkeypatch
):
    calls = []

    def fake_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        calls.append((base_url, api_key, decisions_api))
        return ProviderCatalog(chat_models=("local/chat-a",), reasoning={})

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog", fake_fetch
    )
    config = AppConfig(
        remote=RemoteConfig(
            enabled=True,
            provider="custom",
            base_url="http://127.0.0.1:8000/v1",
            model="local-model",
            api_key="sk-loop-secret",
            use_for_llm=True,
            use_for_decision=False,
        )
    )
    dialog = SettingsDialog(
        config,
        _ok_state(),
        autostart_enabled=False,
        auto_fetch_models=True,
    )
    qtbot.addWidget(dialog)
    assert calls == []
    assert not dialog._remote_http_loopback_warning.isHidden()
    assert not dialog._remote_http_loopback_consent.isChecked()
    assert "requires explicit consent" in dialog._remote_models_status_label.text()
    dialog._remote_http_loopback_consent.setChecked(True)
    qtbot.waitUntil(lambda: len(calls) == 1, timeout=5000)
    assert calls[0] == ("http://127.0.0.1:8000/v1", "sk-loop-secret", False)


def test_settings_loopback_consent_uncheck_resets_status_and_ignores_late_result(
    qapp, qtbot, monkeypatch
):
    started = threading.Event()
    release = threading.Event()

    def blocking_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        started.set()
        release.wait(timeout=5.0)
        return ProviderCatalog(chat_models=("late/model",), reasoning={})

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog",
        blocking_fetch,
    )
    config = AppConfig(
        remote=RemoteConfig(
            enabled=True,
            provider="custom",
            base_url="http://127.0.0.1:8000/v1",
            model="initial-model",
            use_for_llm=True,
            use_for_decision=False,
        )
    )
    dialog = SettingsDialog(
        config,
        _ok_state(),
        autostart_enabled=False,
        auto_fetch_models=True,
    )
    qtbot.addWidget(dialog)
    signals = []
    dialog.catalog_loaded.connect(lambda *args: signals.append(args))
    try:
        dialog._remote_http_loopback_consent.setChecked(True)
        qtbot.waitUntil(started.is_set, timeout=3000)
        assert dialog._catalog_loading is True
        assert "Loading models from API" in dialog._remote_models_status_label.text()
        request_before = dialog._catalog_request_id
        dialog._remote_http_loopback_consent.setChecked(False)
        assert dialog._catalog_loading is False
        assert dialog._catalog_request_id > request_before
        assert not dialog._base_url_fetch_timer.isActive()
        status = dialog._remote_models_status_label.text()
        assert "Loading models from API" not in status
        assert "consent was unchecked" in status
        assert "fetching stopped" in status

        release.set()
        qtbot.waitUntil(lambda: bool(signals), timeout=3000)
        qapp.processEvents()
        assert "Loading models from API" not in (
            dialog._remote_models_status_label.text()
        )
        assert dialog._catalog_cache == {}
        assert dialog._remote_model_combo.findText("late/model") < 0
    finally:
        release.set()
        dialog.reject()


def test_settings_url_change_resets_loopback_consent_and_stale_loading(
    qapp, qtbot, monkeypatch
):
    started = threading.Event()
    release = threading.Event()
    call_count = 0

    def blocking_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            started.set()
            release.wait(timeout=5.0)
            return ProviderCatalog(chat_models=("late/model",), reasoning={})
        return ProviderCatalog(chat_models=("new/model",), reasoning={})

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog",
        blocking_fetch,
    )
    config = AppConfig(
        remote=RemoteConfig(
            enabled=True,
            provider="custom",
            base_url="http://127.0.0.1:8000/v1",
            model="initial-model",
            use_for_llm=True,
            use_for_decision=False,
        )
    )
    dialog = SettingsDialog(
        config,
        _ok_state(),
        autostart_enabled=False,
        auto_fetch_models=True,
    )
    qtbot.addWidget(dialog)
    signals = []
    dialog.catalog_loaded.connect(lambda *args: signals.append(args))
    try:
        dialog._remote_http_loopback_consent.setChecked(True)
        qtbot.waitUntil(started.is_set, timeout=3000)
        assert dialog._catalog_loading is True
        assert "Loading models from API" in dialog._remote_models_status_label.text()
        assert dialog._loopback_consent_url == "http://127.0.0.1:8000/v1"
        request_before = dialog._catalog_request_id

        # Changing to a different loopback origin via the URL edit flow resets
        # consent and cancels the in-flight fetch without leaving a stale
        # loading status.
        dialog._remote_base_url_edit.setText("http://127.0.0.1:9000/v1")
        assert not dialog._remote_http_loopback_consent.isChecked()
        assert dialog._loopback_consent_url is None
        assert dialog._catalog_loading is False
        assert dialog._catalog_request_id > request_before
        assert not dialog._base_url_fetch_timer.isActive()
        status = dialog._remote_models_status_label.text()
        assert "Loading models from API" not in status
        assert "consent was reset" in status

        release.set()
        qtbot.waitUntil(lambda: bool(signals), timeout=3000)
        qapp.processEvents()
        assert "Loading models from API" not in (
            dialog._remote_models_status_label.text()
        )
        assert dialog._catalog_cache == {}
        assert dialog._remote_model_combo.findText("late/model") < 0

        # New loopback URL still requires an explicit reconfirmation.
        dialog._start_catalog_fetch(force=True)
        assert "requires explicit consent" in dialog._remote_models_status_label.text()
        assert call_count == 1
        dialog._remote_http_loopback_consent.setChecked(True)
        assert dialog._loopback_consent_url == "http://127.0.0.1:9000/v1"
        qtbot.waitUntil(
            lambda: dialog._remote_model_combo.findText("new/model") >= 0,
            timeout=3000,
        )

        # Switching to a non-loopback URL also clears consent and loading UI.
        dialog._remote_base_url_edit.setText("https://example.com/v1")
        assert not dialog._remote_http_loopback_consent.isChecked()
        assert dialog._loopback_consent_url is None
        assert dialog._catalog_loading is False
        assert "Loading models from API" not in (
            dialog._remote_models_status_label.text()
        )

        # Changing back to the previous loopback URL requires reconfirming.
        dialog._remote_base_url_edit.setText("http://127.0.0.1:9000/v1")
        assert not dialog._remote_http_loopback_consent.isChecked()
        assert dialog._loopback_consent_url is None
        calls_before = call_count
        dialog._start_catalog_fetch(force=True)
        assert "requires explicit consent" in dialog._remote_models_status_label.text()
        assert call_count == calls_before
    finally:
        release.set()
        dialog.reject()


def test_settings_dialog_catalog_fetch_error_keeps_fallback_models(
    qapp, qtbot, monkeypatch
):
    def fail_fetch(
        base_url, *, api_key=None, timeout=15.0, decisions_api=False
    ):
        raise CatalogError("Provider returned HTTP 401 for /models")

    monkeypatch.setattr(
        "cliboaid_guard.ui.settings_dialog.fetch_provider_catalog", fail_fetch
    )
    dialog = SettingsDialog(
        AppConfig(),
        _ok_state(),
        autostart_enabled=False,
        auto_fetch_models=True,
    )
    qtbot.addWidget(dialog)
    dialog._remote_enabled_check.setChecked(True)
    qtbot.waitUntil(
        lambda: "Could not load models" in dialog._remote_models_status_label.text(),
        timeout=5000,
    )
    assert dialog._remote_model_combo.currentText() == "deepseek/deepseek-v4.1-flash"
    assert dialog._remote_decision_model_combo.currentText() == "typesafe/jev-1.14"
