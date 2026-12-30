from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest
from PySide6.QtCore import Qt

from cliboaid_guard.ai import AiState
from cliboaid_guard.config import AppConfig
from cliboaid_guard.model_catalog import (
    CatalogError,
    ProviderCatalog,
    ReasoningInfo,
    fetch_provider_catalog,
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
    def __init__(self, *, reject_decision_query: bool = False) -> None:
        self.requests: list[tuple[str, str | None]] = []
        self.reject_decision_query = reject_decision_query
        state = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):  # noqa: N802
                state.requests.append(
                    (self.path, self.headers.get("Authorization"))
                )
                if "output_modalities=decisions" in self.path:
                    if state.reject_decision_query:
                        self.send_response(404)
                        self.end_headers()
                        return
                    payload = {
                        "data": [
                            {"id": "typesafe/jev-1.14"},
                            {"id": "cloudflare/clef-flash"},
                        ]
                    }
                else:
                    payload = {
                        "data": [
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
                    }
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
        catalog = fetch_provider_catalog(server.base_url, api_key="secret-key")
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


def test_fetch_provider_catalog_falls_back_to_general_catalog_for_decisions():
    server = CatalogServer(reject_decision_query=True)
    try:
        catalog = fetch_provider_catalog(server.base_url)
        assert catalog.chat_models == ("alpha/chat", "zeta/chat")
        assert catalog.decision_models == (
            "typesafe/jev-1.14",
            "cloudflare/clef-flash",
        )
    finally:
        server.close()


def test_fetch_provider_catalog_errors_are_safe():
    with pytest.raises(CatalogError, match="http"):
        fetch_provider_catalog("not-a-url")
    with pytest.raises(CatalogError):
        fetch_provider_catalog("http://127.0.0.1:1/v1", timeout=1.0)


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

    def fake_fetch(base_url, *, api_key=None, timeout=15.0):
        calls.append((base_url, api_key))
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

    # Save uses the API-provided model IDs and selected reasoning effort.
    dialog._remote_api_key_edit.setText("sk-or-test")
    dialog._remote_decision_check.setChecked(True)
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


def test_settings_dialog_catalog_fetch_error_keeps_fallback_models(
    qapp, qtbot, monkeypatch
):
    def fail_fetch(base_url, *, api_key=None, timeout=15.0):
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
