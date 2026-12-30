"""Settings dialog: protection, AI config, privacy, and desktop options."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME
from ..ai import AiState
from ..config import (
    OPENROUTER_DECISION_MODELS,
    REASONING_EFFORTS,
    REMOTE_PROVIDERS,
    AppConfig,
    RemoteConfig,
)
from ..dev import DEV_BANNER
from ..model_catalog import (
    CatalogError,
    ProviderCatalog,
    ReasoningInfo,
    fetch_provider_catalog,
)
from .searchable_combo import SearchableComboBox


class SettingsDialog(QDialog):
    save_requested = Signal(object, bool)  # AppConfig, autostart_enabled
    retry_requested = Signal()
    catalog_loaded = Signal(int, object)

    def __init__(
        self,
        config: AppConfig,
        ai_state: AiState,
        *,
        autostart_enabled: bool,
        config_load_error: str | None = None,
        parent=None,
        auto_fetch_models: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Settings")
        self.setModal(False)
        self.setMinimumWidth(560)
        self._config = config
        self._ai_state = ai_state
        self._auto_fetch_models = auto_fetch_models
        self._catalog_cache: dict[tuple[str, str], ProviderCatalog] = {}
        self._catalog_request_id = 0
        self._catalog_active_key: tuple[str, str] | None = None
        self._catalog_loading = False
        self._remote_model_metadata: dict[str, ReasoningInfo] = {}
        self.catalog_loaded.connect(
            self._on_catalog_loaded, Qt.ConnectionType.QueuedConnection
        )

        outer_layout = QVBoxLayout(self)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget(scroll)
        layout = QVBoxLayout(content)
        scroll.setWidget(content)
        outer_layout.addWidget(scroll, 1)

        self._error_label = QLabel("", self)
        self._error_label.setWordWrap(True)
        self._error_label.setStyleSheet(
            "background-color: #7f1d1d; color: white; padding: 6px; border-radius: 4px;"
        )
        self._error_label.setVisible(False)
        layout.addWidget(self._error_label)
        if config_load_error:
            self.set_error(f"Application config error: {config_load_error}")

        self._dev_banner = QLabel(
            f"{DEV_BANNER}. The Cliboaid config path is ignored while --dev-mode is active.",
            self,
        )
        self._dev_banner.setWordWrap(True)
        self._dev_banner.setStyleSheet(
            "background-color: #7c2d12; color: white; padding: 6px; border-radius: 4px; font-weight: bold;"
        )
        self._dev_banner.setVisible(ai_state.is_dev_mode)
        layout.addWidget(self._dev_banner)

        # Protection
        protection_group = QGroupBox("Protection", self)
        protection_form = QFormLayout(protection_group)
        self._enabled_check = QCheckBox("Enable clipboard protection", protection_group)
        self._enabled_check.setChecked(config.protection.enabled)
        protection_form.addRow(self._enabled_check)
        self._threshold_spin = QDoubleSpinBox(protection_group)
        self._threshold_spin.setRange(0, 100)
        self._threshold_spin.setDecimals(2)
        self._threshold_spin.setSingleStep(1)
        self._threshold_spin.setSuffix(" %")
        self._threshold_spin.setValue(config.protection.threshold * 100)
        protection_form.addRow("Warn above sensitivity score:", self._threshold_spin)
        threshold_note = QLabel(
            "A warning is shown only when the score is strictly greater than this threshold. "
            "This app-owned threshold is separate from Cliboaid's [policy] threshold.",
            protection_group,
        )
        threshold_note.setWordWrap(True)
        threshold_note.setStyleSheet("color: palette(mid);")
        protection_form.addRow(threshold_note)
        layout.addWidget(protection_group)

        # AI / Cliboaid
        ai_group = QGroupBox("Cliboaid AI engine", self)
        ai_form = QFormLayout(ai_group)
        path_row = QHBoxLayout()
        self._path_edit = QLineEdit(config.cliboaid.config_path, ai_group)
        self._path_edit.setPlaceholderText(
            "Default: $XDG_CONFIG_HOME/cliboaid/cliboaid.toml"
        )
        path_row.addWidget(self._path_edit, 1)
        self._browse_button = QPushButton("Browse…", ai_group)
        self._browse_button.clicked.connect(self._browse_config)
        path_row.addWidget(self._browse_button)
        ai_form.addRow("Cliboaid config:", path_row)

        self._ai_status_label = QLabel("", ai_group)
        self._ai_status_label.setWordWrap(True)
        self._ai_status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        ai_form.addRow("Status:", self._ai_status_label)

        self._capabilities_label = QLabel("", ai_group)
        self._capabilities_label.setWordWrap(True)
        ai_form.addRow("Features:", self._capabilities_label)

        self._remote_info_label = QLabel("", ai_group)
        self._remote_info_label.setWordWrap(True)
        self._remote_info_label.setStyleSheet("color: #b45309;")
        ai_form.addRow(self._remote_info_label)

        retry_row = QHBoxLayout()
        self._retry_button = QPushButton("Retry / reload Cliboaid", ai_group)
        self._retry_button.clicked.connect(self._on_retry)
        retry_row.addWidget(self._retry_button)
        retry_row.addStretch(1)
        ai_form.addRow(retry_row)
        layout.addWidget(ai_group)

        # Remote OpenAI-compatible provider override (Guard-managed)
        remote_group = QGroupBox("Remote AI provider (optional)", self)
        remote_form = QFormLayout(remote_group)
        self._remote_enabled_check = QCheckBox(
            "Use a remote OpenAI-compatible provider (overrides Cliboaid backend)",
            remote_group,
        )
        self._remote_enabled_check.setChecked(config.remote.enabled)
        remote_form.addRow(self._remote_enabled_check)

        self._remote_provider_combo = QComboBox(remote_group)
        for key, info in REMOTE_PROVIDERS.items():
            self._remote_provider_combo.addItem(str(info["label"]), key)
        provider_index = self._remote_provider_combo.findData(config.remote.provider)
        self._remote_provider_combo.setCurrentIndex(max(0, provider_index))
        remote_form.addRow("Provider:", self._remote_provider_combo)

        self._remote_base_url_edit = QLineEdit(config.remote.base_url, remote_group)
        self._remote_base_url_edit.setPlaceholderText(
            "Base URL, e.g. https://openrouter.ai/api/v1"
        )
        remote_form.addRow("Base URL:", self._remote_base_url_edit)

        self._remote_model_combo = SearchableComboBox(
            remote_group, placeholder="Search or type model ID…"
        )
        provider_info = REMOTE_PROVIDERS[config.remote.provider]
        self._remote_model_combo.addItems(list(provider_info["models"]))
        if config.remote.model:
            self._remote_model_combo.setCurrentText(config.remote.model)
        elif self._remote_model_combo.count():
            self._remote_model_combo.setCurrentIndex(0)
        remote_form.addRow("LLM model (explanation/redaction):", self._remote_model_combo)

        self._remote_reasoning_combo = QComboBox(remote_group)
        remote_form.addRow("Reasoning effort (LLM):", self._remote_reasoning_combo)

        self._remote_decision_model_combo = SearchableComboBox(
            remote_group, placeholder="Search or type decision model ID…"
        )
        decision_fallback = (
            list(OPENROUTER_DECISION_MODELS)
            if provider_info.get("decisions_api")
            else list(provider_info["models"])
        )
        self._remote_decision_model_combo.addItems(decision_fallback)
        if config.remote.decision_model:
            self._remote_decision_model_combo.setCurrentText(
                config.remote.decision_model
            )
        elif self._remote_decision_model_combo.count():
            self._remote_decision_model_combo.setCurrentIndex(0)
        remote_form.addRow(
            "Decision model (OpenRouter Decisions API / chat fallback):",
            self._remote_decision_model_combo,
        )

        models_row = QHBoxLayout()
        self._remote_refresh_models_button = QPushButton(
            "Refresh models from API", remote_group
        )
        self._remote_refresh_models_button.clicked.connect(
            lambda: self._start_catalog_fetch(force=True)
        )
        models_row.addWidget(self._remote_refresh_models_button)
        self._remote_models_status_label = QLabel(
            "Models are fetched from the provider API (editable fields still accept any model ID).",
            remote_group,
        )
        self._remote_models_status_label.setWordWrap(True)
        self._remote_models_status_label.setStyleSheet("color: palette(mid);")
        models_row.addWidget(self._remote_models_status_label, 1)
        remote_form.addRow(models_row)

        self._remote_api_key_edit = QLineEdit(config.remote.api_key, remote_group)
        self._remote_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._remote_api_key_edit.setPlaceholderText(
            "API key (stored in app config mode 0600; or use Cliboaid api_key_env)"
        )
        remote_form.addRow("API key:", self._remote_api_key_edit)
        self._remote_show_key_check = QCheckBox("Show API key", remote_group)
        self._remote_show_key_check.toggled.connect(
            lambda shown: self._remote_api_key_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if shown else QLineEdit.EchoMode.Password
            )
        )
        remote_form.addRow(self._remote_show_key_check)

        self._remote_llm_check = QCheckBox(
            "Use for explanation / redaction (LLM)", remote_group
        )
        self._remote_llm_check.setChecked(config.remote.use_for_llm)
        remote_form.addRow(self._remote_llm_check)
        self._remote_decision_check = QCheckBox(
            "Use for sensitivity detection (decision)", remote_group
        )
        self._remote_decision_check.setChecked(config.remote.use_for_decision)
        remote_form.addRow(self._remote_decision_check)

        self._remote_note_label = QLabel(
            "When enabled, Guard applies this provider in memory to the loaded "
            "Cliboaid config (the TOML file and its prompts are not modified). "
            "Explanation/redaction uses OpenAI-compatible Chat Completions with "
            "optional reasoning effort (OpenRouter uses its reasoning.effort "
            "control; other providers use reasoning_effort). Detection uses the "
            "OpenRouter Decisions API (POST <base URL>/decisions, noul question) "
            "with the selected decision model (e.g. typesafe/jev-1.14 or "
            "cloudflare/clef-flash) on OpenRouter/Custom; OpenCode presets use "
            "chat-completions Yes/No fallback scoring instead. The matching "
            "Privacy opt-in(s) are enabled automatically. Keeping detection "
            "local and using remote only for explanation/redaction is "
            "recommended. The API key is stored in this app's config (0600).",
            remote_group,
        )
        self._remote_note_label.setWordWrap(True)
        self._remote_note_label.setStyleSheet("color: palette(mid);")
        remote_form.addRow(self._remote_note_label)
        layout.addWidget(remote_group)

        self._remote_enabled_check.toggled.connect(self._on_remote_toggled)
        self._remote_provider_combo.currentIndexChanged.connect(
            self._on_remote_provider_changed
        )
        self._remote_model_combo.currentTextChanged.connect(
            self._on_remote_model_changed
        )
        self._remote_base_url_edit.editingFinished.connect(
            self._on_remote_base_url_edited
        )
        self._remote_llm_check.toggled.connect(self._on_remote_use_toggled)
        self._remote_decision_check.toggled.connect(self._on_remote_use_toggled)
        self._populate_reasoning_combo(selected=config.remote.reasoning_effort)

        # Privacy
        privacy_group = QGroupBox("Privacy", self)
        privacy_form = QFormLayout(privacy_group)
        self._allow_remote_detection = QCheckBox(
            "Allow sending clipboard content to a remote detection endpoint",
            privacy_group,
        )
        self._allow_remote_detection.setChecked(config.privacy.allow_remote_detection)
        privacy_form.addRow(self._allow_remote_detection)
        self._allow_remote_actions = QCheckBox(
            "Allow sending clipboard content to a remote endpoint for explanation/redaction",
            privacy_group,
        )
        self._allow_remote_actions.setChecked(config.privacy.allow_remote_actions)
        privacy_form.addRow(self._allow_remote_actions)
        privacy_note = QLabel(
            "Remote endpoints are only used when Cliboaid is configured with a non-loopback "
            "server_url and the corresponding option above is explicitly enabled. Clipboard "
            "content is never stored, logged, or included in notifications.",
            privacy_group,
        )
        privacy_note.setWordWrap(True)
        privacy_note.setStyleSheet("color: palette(mid);")
        privacy_form.addRow(privacy_note)
        layout.addWidget(privacy_group)

        # Desktop / behavior
        general_group = QGroupBox("Desktop and behavior", self)
        general_form = QFormLayout(general_group)
        self._notifications_check = QCheckBox("Show desktop notifications", general_group)
        self._notifications_check.setChecked(config.ui.notifications)
        general_form.addRow(self._notifications_check)
        self._auto_open_check = QCheckBox(
            "Open warning dialog automatically instead of only notifying", general_group
        )
        self._auto_open_check.setChecked(config.ui.open_dialog_automatically)
        general_form.addRow(self._auto_open_check)
        self._preload_check = QCheckBox(
            "Preload AI model on startup when Cliboaid keep_alive is enabled", general_group
        )
        self._preload_check.setChecked(config.ai.preload)
        general_form.addRow(self._preload_check)
        self._autostart_check = QCheckBox("Start automatically at login", general_group)
        self._autostart_check.setChecked(autostart_enabled)
        general_form.addRow(self._autostart_check)
        layout.addWidget(general_group)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        button_box.accepted.connect(self._on_save)
        button_box.rejected.connect(self.reject)
        outer_layout.addWidget(button_box)

        self.update_ai_state(ai_state)
        if config.remote.enabled and auto_fetch_models:
            self._start_catalog_fetch()

    def set_error(self, message: str) -> None:
        self._error_label.setText(message)
        self._error_label.setVisible(True)

    def clear_error(self) -> None:
        self._error_label.clear()
        self._error_label.setVisible(False)

    def _browse_config(self) -> None:
        current = Path(self._path_edit.text().strip()).expanduser()
        start = str(current.parent if current.parent.exists() else Path.home())
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select Cliboaid configuration",
            start,
            "TOML files (*.toml);;All files (*)",
        )
        if filename:
            self._path_edit.setText(filename)

    def _on_retry(self) -> None:
        self._retry_button.setEnabled(False)
        self._ai_status_label.setText("Reloading Cliboaid…")
        self.retry_requested.emit()

    def _remote_provider_key(self) -> str:
        key = self._remote_provider_combo.currentData()
        return str(key) if key in REMOTE_PROVIDERS else "custom"

    def _remote_decisions_api(self) -> bool:
        return bool(REMOTE_PROVIDERS[self._remote_provider_key()].get("decisions_api"))

    def _update_remote_fields_enabled(self) -> None:
        interactive = (
            not self._ai_state.is_dev_mode and self._remote_enabled_check.isChecked()
        )
        self._remote_enabled_check.setEnabled(not self._ai_state.is_dev_mode)
        for widget in (
            self._remote_provider_combo,
            self._remote_base_url_edit,
            self._remote_api_key_edit,
            self._remote_show_key_check,
            self._remote_llm_check,
            self._remote_decision_check,
        ):
            widget.setEnabled(interactive)
        self._remote_model_combo.setEnabled(
            interactive and self._remote_llm_check.isChecked()
        )
        self._remote_reasoning_combo.setEnabled(
            interactive and self._remote_llm_check.isChecked()
        )
        self._remote_decision_model_combo.setEnabled(
            interactive and self._remote_decision_check.isChecked()
        )
        self._remote_refresh_models_button.setEnabled(
            interactive and not self._catalog_loading
        )

    @staticmethod
    def _replace_combo_items(
        combo: QComboBox, items: list[str], current: str
    ) -> None:
        combo.blockSignals(True)
        combo.clear()
        if items:
            combo.addItems(items)
        if current:
            combo.setCurrentText(current)
        elif items:
            combo.setCurrentIndex(0)
        else:
            combo.setCurrentText("")
        combo.blockSignals(False)

    def _fallback_chat_models(self) -> list[str]:
        info = REMOTE_PROVIDERS[self._remote_provider_key()]
        return [str(item) for item in info.get("models", ())]

    def _fallback_decision_models(self) -> list[str]:
        if self._remote_decisions_api():
            return list(OPENROUTER_DECISION_MODELS)
        return self._fallback_chat_models()

    def _reasoning_choices(self) -> list[str]:
        model_id = self._remote_model_combo.currentText().strip()
        info = self._remote_model_metadata.get(model_id)
        if info is not None:
            if info.supported is False:
                return []
            if info.efforts:
                efforts = [e for e in REASONING_EFFORTS if e in info.efforts]
            else:
                efforts = list(REASONING_EFFORTS)
            if info.mandatory:
                efforts = [e for e in efforts if e != "none"]
            return efforts
        return list(REASONING_EFFORTS)

    def _populate_reasoning_combo(self, selected: str = "") -> None:
        if not hasattr(self, "_remote_reasoning_combo"):
            return
        if selected:
            current = selected.strip().lower()
        else:
            current = str(self._remote_reasoning_combo.currentData() or "")
        choices = self._reasoning_choices()
        combo = self._remote_reasoning_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Model default", "")
        for effort in choices:
            label = "none (disable reasoning)" if effort == "none" else effort
            combo.addItem(label, effort)
        index = combo.findData(current) if current else 0
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.blockSignals(False)

    def _on_remote_model_changed(self, _text: str) -> None:
        self._populate_reasoning_combo()

    def _on_remote_toggled(self, checked: bool) -> None:
        if checked and not self._remote_llm_check.isChecked() and not self._remote_decision_check.isChecked():
            self._remote_llm_check.setChecked(True)
        if checked:
            info = REMOTE_PROVIDERS[self._remote_provider_key()]
            if not self._remote_base_url_edit.text().strip():
                base_url = str(info.get("base_url", ""))
                if base_url:
                    self._remote_base_url_edit.setText(base_url)
            models = self._fallback_chat_models()
            if not self._remote_model_combo.currentText().strip():
                self._replace_combo_items(self._remote_model_combo, models, "")
            decision_models = self._fallback_decision_models()
            if (
                not self._remote_decision_model_combo.currentText().strip()
                and decision_models
            ):
                self._replace_combo_items(
                    self._remote_decision_model_combo, decision_models, ""
                )
        self._update_remote_fields_enabled()
        if checked:
            self._sync_remote_privacy()
            if self._auto_fetch_models:
                self._start_catalog_fetch()

    def _on_remote_provider_changed(self, _index: int) -> None:
        key = self._remote_provider_key()
        info = REMOTE_PROVIDERS[key]
        base_url = str(info.get("base_url", ""))
        if base_url:
            self._remote_base_url_edit.setText(base_url)
        models = self._fallback_chat_models()
        first_chat = models[0] if models else ""
        self._replace_combo_items(self._remote_model_combo, models, first_chat)
        decision_models = self._fallback_decision_models()
        first_decision = decision_models[0] if decision_models else ""
        self._replace_combo_items(
            self._remote_decision_model_combo, decision_models, first_decision
        )
        self._remote_model_metadata = {}
        self._populate_reasoning_combo()
        self._update_remote_fields_enabled()
        if self._remote_enabled_check.isChecked() and self._auto_fetch_models:
            self._start_catalog_fetch(force=True)

    def _on_remote_base_url_edited(self) -> None:
        if self._remote_enabled_check.isChecked() and self._auto_fetch_models:
            self._start_catalog_fetch(force=True)

    def _set_models_status(self, message: str) -> None:
        self._remote_models_status_label.setText(message)

    def _start_catalog_fetch(self, force: bool = False) -> None:
        if self._ai_state.is_dev_mode or not self._remote_enabled_check.isChecked():
            return
        base_url = self._remote_base_url_edit.text().strip().rstrip("/")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            self._set_models_status(
                "Enter a valid http(s) base URL, then refresh models."
            )
            return
        key = (self._remote_provider_key(), base_url)
        if not force and key in self._catalog_cache:
            self._apply_catalog(self._catalog_cache[key])
            return
        self._catalog_request_id += 1
        request_id = self._catalog_request_id
        self._catalog_active_key = key
        self._catalog_loading = True
        self._set_models_status("Loading models from API…")
        self._update_remote_fields_enabled()
        api_key = self._remote_api_key_edit.text().strip() or None
        thread = threading.Thread(
            target=self._catalog_worker,
            args=(request_id, key, base_url, api_key),
            name="cliboaid-guard-model-catalog",
            daemon=True,
        )
        thread.start()

    def _catalog_worker(
        self,
        request_id: int,
        key: tuple[str, str],
        base_url: str,
        api_key: str | None,
    ) -> None:
        try:
            catalog = fetch_provider_catalog(
                base_url, api_key=api_key, timeout=15.0
            )
        except CatalogError as exc:
            payload: tuple[object, ProviderCatalog | None, str | None] = (
                key,
                None,
                str(exc),
            )
        except Exception as exc:  # pragma: no cover - defensive network guard
            payload = (key, None, type(exc).__name__)
        else:
            payload = (key, catalog, None)
        try:
            self.catalog_loaded.emit(request_id, payload)
        except Exception:
            pass

    @Slot(int, object)
    def _on_catalog_loaded(self, request_id: int, payload: object) -> None:
        if request_id != self._catalog_request_id:
            return
        self._catalog_loading = False
        if not isinstance(payload, tuple) or len(payload) != 3:
            self._update_remote_fields_enabled()
            return
        key, catalog, error = payload
        current_key = (
            self._remote_provider_key(),
            self._remote_base_url_edit.text().strip().rstrip("/"),
        )
        if key != current_key:
            self._update_remote_fields_enabled()
            return
        if error is not None or not isinstance(catalog, ProviderCatalog):
            self._set_models_status(
                f"Could not load models from API ({error or 'error'}); "
                "built-in suggestions remain and editable fields still accept any model ID."
            )
            self._update_remote_fields_enabled()
            return
        self._catalog_cache[key] = catalog  # type: ignore[index]
        self._apply_catalog(catalog)
        if self._remote_decisions_api():
            self._set_models_status(
                f"Loaded {len(catalog.chat_models)} LLM models and "
                f"{len(catalog.decision_models)} decision models from the API."
            )
        else:
            self._set_models_status(
                f"Loaded {len(catalog.chat_models)} LLM models from the API "
                "(decision fallback uses the same chat model list)."
            )

    def _apply_catalog(self, catalog: ProviderCatalog) -> None:
        self._remote_model_metadata = dict(catalog.reasoning)
        info = REMOTE_PROVIDERS[self._remote_provider_key()]
        chat_models = list(catalog.chat_models) or [
            str(item) for item in info.get("models", ())
        ]
        if self._remote_decisions_api():
            decision_models = list(catalog.decision_models) or list(
                OPENROUTER_DECISION_MODELS
            )
        else:
            decision_models = list(catalog.chat_models) or [
                str(item) for item in info.get("models", ())
            ]
        current_chat = self._remote_model_combo.currentText().strip()
        self._replace_combo_items(self._remote_model_combo, chat_models, current_chat)
        current_decision = self._remote_decision_model_combo.currentText().strip()
        self._replace_combo_items(
            self._remote_decision_model_combo, decision_models, current_decision
        )
        self._populate_reasoning_combo()
        self._update_remote_fields_enabled()

    def _on_remote_use_toggled(self, *_args: object) -> None:
        self._update_remote_fields_enabled()
        self._sync_remote_privacy()

    def _sync_remote_privacy(self, *_args: object) -> None:
        if self._ai_state.is_dev_mode or not self._remote_enabled_check.isChecked():
            return
        if self._remote_llm_check.isChecked():
            self._allow_remote_actions.setChecked(True)
        if self._remote_decision_check.isChecked():
            self._allow_remote_detection.setChecked(True)

    def _on_save(self) -> None:
        self.clear_error()
        threshold = round(self._threshold_spin.value(), 4) / 100.0
        base = self._config

        provider = self._remote_provider_key()
        remote_enabled = self._remote_enabled_check.isChecked()
        base_url = self._remote_base_url_edit.text().strip()
        model = self._remote_model_combo.currentText().strip()
        decision_model = self._remote_decision_model_combo.currentText().strip()
        reasoning_effort = str(self._remote_reasoning_combo.currentData() or "")
        api_key = self._remote_api_key_edit.text().strip()
        use_for_llm = self._remote_llm_check.isChecked()
        use_for_decision = self._remote_decision_check.isChecked()
        if remote_enabled:
            parsed = urlparse(base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                self.set_error(
                    "Remote provider base URL must be an http:// or https:// URL."
                )
                return
            if not use_for_llm and not use_for_decision:
                self.set_error(
                    "Choose where to use the remote provider: explanation/redaction, detection, or both."
                )
                return
            if use_for_llm and not model:
                self.set_error(
                    "Select or enter a remote model for LLM explanation/redaction."
                )
                return
            if use_for_decision and not decision_model:
                self.set_error(
                    "Select or enter a decision model (for example "
                    "typesafe/jev-1.14 or cloudflare/clef-flash; for OpenCode "
                    "providers pick a chat model for Yes/No fallback scoring)."
                )
                return
            if REMOTE_PROVIDERS[provider].get("requires_key") and not api_key:
                self.set_error(
                    "Enter an API key for the selected remote provider."
                )
                return

        allow_remote_detection = self._allow_remote_detection.isChecked()
        allow_remote_actions = self._allow_remote_actions.isChecked()
        if remote_enabled and use_for_decision:
            allow_remote_detection = True
        if remote_enabled and use_for_llm:
            allow_remote_actions = True

        new_config = replace(
            base,
            protection=replace(
                base.protection,
                enabled=self._enabled_check.isChecked(),
                threshold=threshold,
            ),
            cliboaid=replace(
                base.cliboaid,
                config_path=self._path_edit.text().strip(),
            ),
            ui=replace(
                base.ui,
                notifications=self._notifications_check.isChecked(),
                open_dialog_automatically=self._auto_open_check.isChecked(),
            ),
            ai=replace(base.ai, preload=self._preload_check.isChecked()),
            privacy=replace(
                base.privacy,
                allow_remote_detection=allow_remote_detection,
                allow_remote_actions=allow_remote_actions,
            ),
            remote=RemoteConfig(
                enabled=remote_enabled,
                provider=provider,
                base_url=base_url,
                model=model,
                decision_model=decision_model,
                reasoning_effort=reasoning_effort,
                api_key=api_key,
                use_for_llm=use_for_llm,
                use_for_decision=use_for_decision,
            ),
        )
        self.save_requested.emit(new_config, self._autostart_check.isChecked())

    def accept_saved(self) -> None:
        self.accept()

    def update_ai_state(self, state: AiState) -> None:
        self._ai_state = state
        self._dev_banner.setVisible(state.is_dev_mode)
        self._path_edit.setEnabled(not state.is_dev_mode)
        self._browse_button.setEnabled(not state.is_dev_mode)
        self._retry_button.setEnabled(not state.is_dev_mode and state.status != "loading")
        self._allow_remote_detection.setEnabled(not state.is_dev_mode)
        self._allow_remote_actions.setEnabled(not state.is_dev_mode)
        self._update_remote_fields_enabled()

        if state.status == "loading":
            status_text = "Loading Cliboaid configuration…"
        elif state.status == "ok":
            status_text = "AI protection active."
        elif state.status == "dev":
            status_text = DEV_BANNER
        elif state.status == "blocked_remote":
            status_text = state.detail
        else:
            status_text = f"AI protection unavailable: {state.detail}"
            if state.config_path:
                status_text += f"\nCliboaid config: {state.config_path}"
        self._ai_status_label.setText(status_text)

        if state.status in {"ok", "dev"}:
            self._capabilities_label.setText(
                f"Explanation: {'available' if state.explain_available else 'disabled or not permitted'} · "
                f"Redaction: {'available' if state.redact_available else 'disabled or not permitted'}"
            )
        else:
            self._capabilities_label.setText("No detection or optional AI features available.")

        remote_parts = []
        if state.remote_detection:
            remote_parts.append(
                f"detection → {state.remote_detection_host or 'remote endpoint'}"
            )
        if state.remote_explain or state.remote_redact:
            actions = []
            if state.remote_explain:
                actions.append("explanation")
            if state.remote_redact:
                actions.append("redaction")
            hosts = ", ".join(state.remote_action_hosts) or "remote endpoint"
            remote_parts.append(f"{'/'.join(actions)} → {hosts}")
        if remote_parts:
            self._remote_info_label.setText(
                "Remote endpoints configured in Cliboaid: "
                + "; ".join(remote_parts)
                + ". Content is sent there only if you opt in above."
            )
            self._remote_info_label.setVisible(True)
        else:
            self._remote_info_label.setText("")
            self._remote_info_label.setVisible(False)
