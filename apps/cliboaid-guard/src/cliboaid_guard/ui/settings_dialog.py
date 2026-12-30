"""Settings dialog: protection, AI config, privacy, and desktop options."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import Qt, QTimer, Signal, Slot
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
    AppConfigError,
    RemoteConfig,
    default_cliboaid_config_path,
    is_loopback_host,
    resolve_app_config_path,
)
from ..dev import DEV_BANNER
from ..model_catalog import (
    CatalogError,
    ProviderCatalog,
    ReasoningInfo,
    fetch_provider_catalog,
    normalize_provider_base_url,
)
from .searchable_combo import SearchableComboBox
from .style import (
    apply_error_banner,
    apply_readable_note,
    apply_warning_banner,
    make_selectable_label,
)

_CONSERVATIVE_REASONING_EFFORTS: tuple[str, ...] = (
    "none",
    "low",
    "medium",
    "high",
)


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
        log_path: Path | None = None,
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
        self._catalog_cache: dict[tuple[str, str, str], ProviderCatalog] = {}
        self._catalog_request_id = 0
        self._catalog_active_key: tuple[str, str, str] | None = None
        self._catalog_loading = False
        self._remote_model_metadata: dict[str, ReasoningInfo] = {}
        self._closing = False
        self._loopback_consent_url: str | None = None
        self._remote_key_origin: tuple[str, str, int | None] | None = None
        self.catalog_loaded.connect(
            self._on_catalog_loaded, Qt.ConnectionType.QueuedConnection
        )

        outer_layout = QVBoxLayout(self)
        self._error_label = QLabel("", self)
        self._error_label.setWordWrap(True)
        self._error_label.setAccessibleName("Settings validation error")
        apply_error_banner(self._error_label)
        make_selectable_label(self._error_label)
        self._error_label.setVisible(False)
        outer_layout.addWidget(self._error_label)
        if config_load_error:
            self.set_error(f"Application config error: {config_load_error}")

        self._scroll_area = QScrollArea(self)
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget(self._scroll_area)
        layout = QVBoxLayout(content)
        self._scroll_area.setWidget(content)
        outer_layout.addWidget(self._scroll_area, 1)

        self._dev_banner = QLabel(
            f"{DEV_BANNER}. The Cliboaid config path is ignored while --dev-mode is active.",
            content,
        )
        self._dev_banner.setWordWrap(True)
        apply_warning_banner(self._dev_banner, bold=True)
        self._dev_banner.setVisible(ai_state.is_dev_mode)
        layout.addWidget(self._dev_banner)

        # Protection
        protection_group = QGroupBox("Protection", content)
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
        apply_readable_note(threshold_note)
        protection_form.addRow(threshold_note)
        layout.addWidget(protection_group)

        # AI / Cliboaid
        ai_group = QGroupBox("Cliboaid AI engine", content)
        ai_form = QFormLayout(ai_group)
        path_row = QHBoxLayout()
        self._path_edit = QLineEdit(config.cliboaid.config_path, ai_group)
        self._path_edit.setPlaceholderText(
            "Default: $XDG_CONFIG_HOME/cliboaid/cliboaid.toml"
        )
        self._path_edit.setAccessibleName("Cliboaid config path")
        self._path_edit.setAccessibleDescription(
            "Path to the Cliboaid TOML configuration file. Leave blank to use the "
            "default $XDG_CONFIG_HOME/cliboaid/cliboaid.toml location."
        )
        path_row.addWidget(self._path_edit, 1)
        self._browse_button = QPushButton("Browse…", ai_group)
        self._browse_button.clicked.connect(self._browse_config)
        path_row.addWidget(self._browse_button)
        path_label = QLabel("Cliboaid config:", ai_group)
        path_label.setBuddy(self._path_edit)
        ai_form.addRow(path_label, path_row)

        self._ai_status_label = QLabel("", ai_group)
        self._ai_status_label.setWordWrap(True)
        make_selectable_label(self._ai_status_label, accessible_name="AI status")
        ai_form.addRow("Status:", self._ai_status_label)

        self._capabilities_label = QLabel("", ai_group)
        self._capabilities_label.setWordWrap(True)
        make_selectable_label(
            self._capabilities_label, accessible_name="AI feature availability"
        )
        ai_form.addRow("Features:", self._capabilities_label)

        self._remote_info_label = QLabel("", ai_group)
        self._remote_info_label.setWordWrap(True)
        apply_warning_banner(self._remote_info_label)
        make_selectable_label(self._remote_info_label)
        ai_form.addRow(self._remote_info_label)

        retry_row = QHBoxLayout()
        self._retry_button = QPushButton("Retry / reload Cliboaid", ai_group)
        self._retry_button.clicked.connect(self._on_retry)
        retry_row.addWidget(self._retry_button)
        retry_row.addStretch(1)
        ai_form.addRow(retry_row)
        layout.addWidget(ai_group)

        # Remote OpenAI-compatible provider override (Guard-managed)
        remote_group = QGroupBox("Remote AI provider (optional)", content)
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
        self._remote_base_url_edit.setAccessibleName("Remote provider base URL")
        base_url_label = QLabel("Base URL:", remote_group)
        base_url_label.setBuddy(self._remote_base_url_edit)
        remote_form.addRow(base_url_label, self._remote_base_url_edit)

        self._remote_http_loopback_warning = QLabel("", remote_group)
        self._remote_http_loopback_warning.setWordWrap(True)
        apply_warning_banner(self._remote_http_loopback_warning)
        self._remote_http_loopback_warning.setVisible(False)
        make_selectable_label(self._remote_http_loopback_warning)
        remote_form.addRow(self._remote_http_loopback_warning)
        self._remote_http_loopback_consent = QCheckBox(
            "I understand plain HTTP to this loopback endpoint is unencrypted and consent to use it",
            remote_group,
        )
        self._remote_http_loopback_consent.setVisible(False)
        remote_form.addRow(self._remote_http_loopback_consent)

        self._remote_model_combo = SearchableComboBox(
            remote_group, placeholder="Search or type model ID…"
        )
        self._remote_model_combo.setAccessibleName(
            "Remote LLM model for explanation and redaction"
        )
        provider_info = REMOTE_PROVIDERS[self._remote_provider_key()]
        self._remote_model_combo.addItems(list(provider_info["models"]))
        if config.remote.model:
            self._remote_model_combo.setCurrentText(config.remote.model)
        elif self._remote_model_combo.count():
            self._remote_model_combo.setCurrentIndex(0)
        model_label = QLabel("LLM model (explanation/redaction):", remote_group)
        model_label.setBuddy(self._remote_model_combo)
        remote_form.addRow(model_label, self._remote_model_combo)

        self._remote_reasoning_combo = QComboBox(remote_group)
        self._remote_reasoning_combo.setAccessibleName("Reasoning effort for LLM")
        reasoning_label = QLabel("Reasoning effort (LLM):", remote_group)
        reasoning_label.setBuddy(self._remote_reasoning_combo)
        remote_form.addRow(reasoning_label, self._remote_reasoning_combo)

        self._remote_decision_model_combo = SearchableComboBox(
            remote_group, placeholder="Search or type decision model ID…"
        )
        self._remote_decision_model_combo.setAccessibleName(
            "Remote decision model for sensitivity detection"
        )
        decision_fallback = self._fallback_decision_models()
        self._remote_decision_model_combo.addItems(decision_fallback)
        if config.remote.decision_model:
            self._remote_decision_model_combo.setCurrentText(
                config.remote.decision_model
            )
        elif self._remote_decision_model_combo.count():
            self._remote_decision_model_combo.setCurrentIndex(0)
        self._remote_decision_model_label = QLabel(
            "Decision model (OpenRouter Decisions API):", remote_group
        )
        self._remote_decision_model_label.setBuddy(self._remote_decision_model_combo)
        remote_form.addRow(
            self._remote_decision_model_label,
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
            "Models are fetched automatically from the provider API when remote "
            "use is enabled or the provider/base URL changes (and can be refreshed "
            "manually); editable fields still accept any model ID.",
            remote_group,
        )
        self._remote_models_status_label.setWordWrap(True)
        apply_readable_note(self._remote_models_status_label)
        make_selectable_label(self._remote_models_status_label)
        models_row.addWidget(self._remote_models_status_label, 1)
        remote_form.addRow(models_row)

        self._remote_api_key_edit = QLineEdit(config.remote.api_key, remote_group)
        self._remote_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._remote_api_key_edit.setPlaceholderText(
            "API key (stored in app config mode 0600; or use Cliboaid api_key_env)"
        )
        self._remote_api_key_edit.setAccessibleName("Remote provider API key")
        key_label = QLabel("API key:", remote_group)
        key_label.setBuddy(self._remote_api_key_edit)
        remote_form.addRow(key_label, self._remote_api_key_edit)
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
            "only when the OpenRouter provider is selected; Custom OpenAI-compatible "
            "and OpenCode presets use chat-completions Yes/No fallback scoring "
            "instead. Privacy opt-ins must be checked manually below; Save is "
            "blocked until the matching opt-in is checked. Keeping detection local "
            "and using remote only for explanation/redaction is recommended. The "
            "API key is stored in this app's config (0600).",
            remote_group,
        )
        self._remote_note_label.setWordWrap(True)
        apply_readable_note(self._remote_note_label)
        remote_form.addRow(self._remote_note_label)
        layout.addWidget(remote_group)

        self._base_url_fetch_timer = QTimer(self)
        self._base_url_fetch_timer.setSingleShot(True)
        self._base_url_fetch_timer.setInterval(350)
        self._base_url_fetch_timer.timeout.connect(self._on_base_url_fetch_timeout)

        self._remote_key_origin = self._url_origin(self._remote_base_url_edit.text())
        self._remote_enabled_check.toggled.connect(self._on_remote_toggled)
        self._remote_provider_combo.currentIndexChanged.connect(
            self._on_remote_provider_changed
        )
        self._remote_model_combo.currentTextChanged.connect(
            self._on_remote_model_changed
        )
        self._remote_base_url_edit.textChanged.connect(
            self._on_remote_url_text_changed
        )
        self._remote_base_url_edit.editingFinished.connect(
            self._on_remote_base_url_edited
        )
        self._remote_api_key_edit.textChanged.connect(
            self._on_remote_api_key_changed
        )
        self._remote_http_loopback_consent.toggled.connect(
            self._on_http_loopback_consent_toggled
        )
        self._remote_llm_check.toggled.connect(self._on_remote_use_toggled)
        self._remote_decision_check.toggled.connect(self._on_remote_use_toggled)
        self._update_provider_labels()
        self._update_http_loopback_warning()
        self._populate_reasoning_combo(selected=config.remote.reasoning_effort)

        # Privacy
        privacy_group = QGroupBox("Privacy", content)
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
            "server_url and the corresponding option above is explicitly enabled, or when the "
            "remote provider override above is enabled and its matching privacy opt-in is "
            "checked. These opt-ins are never enabled automatically. Clipboard content is never "
            "stored, logged, or included in notifications.",
            privacy_group,
        )
        privacy_note.setWordWrap(True)
        apply_readable_note(privacy_note)
        privacy_form.addRow(privacy_note)
        layout.addWidget(privacy_group)

        # Desktop / behavior
        general_group = QGroupBox("Desktop and behavior", content)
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
        if log_path is not None:
            log_path_label = QLabel(str(log_path), general_group)
            make_selectable_label(
                log_path_label, accessible_name="Application log file path"
            )
            log_path_label.setToolTip(
                "Application lifecycle metadata and safe error messages are written "
                "here (never clipboard content or API keys)."
            )
            general_form.addRow("Log file:", log_path_label)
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

    def _show_validation_error(self, message: str, widget: QWidget | None = None) -> None:
        self.set_error(message)
        if widget is not None:
            try:
                self._scroll_area.ensureWidgetVisible(widget)
            except Exception:
                pass
            widget.setFocus()

    def reject(self) -> None:  # type: ignore[override]
        self._begin_closing()
        super().reject()

    def done(self, result: int) -> None:  # type: ignore[override]
        self._begin_closing()
        super().done(result)

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self._begin_closing()
        super().closeEvent(event)

    def _begin_closing(self) -> None:
        self._closing = True
        if hasattr(self, "_base_url_fetch_timer"):
            self._base_url_fetch_timer.stop()
        self._catalog_request_id += 1
        self._catalog_loading = False

    def _browse_config(self) -> None:
        try:
            home = Path.home()
        except (RuntimeError, KeyError, OSError):
            home = Path("/")
        start_path = home
        raw = self._path_edit.text().strip()
        if raw:
            try:
                current = resolve_app_config_path(
                    raw, field="cliboaid.config_path"
                )
            except AppConfigError:
                start_path = home
            else:
                start_path = current.parent if current.parent.exists() else home
        else:
            try:
                default_dir = default_cliboaid_config_path().parent
            except AppConfigError:
                default_dir = None
            if default_dir is not None and default_dir.exists():
                start_path = default_dir
        try:
            filename, _ = QFileDialog.getOpenFileName(
                self,
                "Select Cliboaid configuration",
                str(start_path),
                "TOML files (*.toml);;All files (*)",
            )
        except Exception as exc:
            self.set_error(f"Could not open file dialog: {exc}")
            return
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
        key = self._remote_provider_key()
        # Custom endpoints use the generic chat-completions Yes/No fallback,
        # never the OpenRouter Decisions API.
        if key == "custom":
            return False
        return bool(REMOTE_PROVIDERS.get(key, {}).get("decisions_api"))

    def _update_provider_labels(self) -> None:
        if self._remote_decisions_api():
            self._remote_decision_model_label.setText(
                "Decision model (OpenRouter Decisions API):"
            )
        else:
            self._remote_decision_model_label.setText(
                "Decision model (chat-completions Yes/No fallback):"
            )

    def _url_origin(self, raw: str) -> tuple[str, str, int | None] | None:
        try:
            parsed = urlparse(raw.strip())
        except ValueError:
            return None
        if not parsed.scheme or not parsed.netloc:
            return None
        try:
            host = parsed.hostname
            port = parsed.port
        except ValueError:
            return None
        if not host:
            return None
        return (parsed.scheme.lower(), host.lower(), port)

    def _is_http_loopback_url(self, raw: str) -> bool:
        try:
            parsed = urlparse(raw.strip())
        except ValueError:
            return False
        if parsed.scheme.lower() != "http":
            return False
        try:
            host = parsed.hostname
        except ValueError:
            return False
        return is_loopback_host(host)

    def _http_loopback_host(self, raw: str) -> str:
        try:
            parsed = urlparse(raw.strip())
            return parsed.hostname or "loopback"
        except ValueError:
            return "loopback"

    def _reset_remote_key_ui(self) -> None:
        if hasattr(self, "_remote_show_key_check"):
            self._remote_show_key_check.blockSignals(True)
            self._remote_show_key_check.setChecked(False)
            self._remote_show_key_check.blockSignals(False)
        if hasattr(self, "_remote_api_key_edit"):
            self._remote_api_key_edit.clear()
            self._remote_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)

    def _on_remote_url_text_changed(self, _text: str) -> None:
        new_origin = self._url_origin(self._remote_base_url_edit.text())
        if new_origin != self._remote_key_origin:
            if self._remote_api_key_edit.text():
                self._reset_remote_key_ui()
            self._remote_key_origin = new_origin
        self._update_http_loopback_warning(text_changed=True)

    def _on_remote_api_key_changed(self, _text: str) -> None:
        # Any credential change invalidates cached catalogs (key fingerprint is
        # part of the cache key as well).
        self._catalog_cache.clear()

    def _on_http_loopback_consent_toggled(self, checked: bool) -> None:
        if checked and self._is_http_loopback_url(
            self._remote_base_url_edit.text()
        ):
            raw = self._remote_base_url_edit.text().strip()
            try:
                self._loopback_consent_url = normalize_provider_base_url(raw)
            except CatalogError:
                self._loopback_consent_url = raw
            self._update_remote_fields_enabled()
            if (
                not self._closing
                and self._remote_enabled_check.isChecked()
                and self._auto_fetch_models
            ):
                self._base_url_fetch_timer.stop()
                self._start_catalog_fetch()
        else:
            self._loopback_consent_url = None
            if not checked:
                self._base_url_fetch_timer.stop()
                self._invalidate_catalog_request()
                if self._is_http_loopback_url(self._remote_base_url_edit.text()):
                    self._set_models_status(
                        "Plain HTTP loopback consent was unchecked; model "
                        "fetching stopped. Check consent below to fetch models."
                    )
            self._update_remote_fields_enabled()

    def _update_http_loopback_warning(self, *, text_changed: bool = False) -> None:
        if not hasattr(self, "_remote_http_loopback_warning"):
            return
        raw = self._remote_base_url_edit.text().strip()
        consent_reset = False
        if self._is_http_loopback_url(raw):
            try:
                normalized = normalize_provider_base_url(raw)
            except CatalogError:
                normalized = raw
            if (
                text_changed
                and self._loopback_consent_url is not None
                and self._loopback_consent_url != normalized
            ):
                self._remote_http_loopback_consent.blockSignals(True)
                self._remote_http_loopback_consent.setChecked(False)
                self._remote_http_loopback_consent.blockSignals(False)
                self._loopback_consent_url = None
                consent_reset = True
            host = self._http_loopback_host(raw)
            self._remote_http_loopback_warning.setText(
                f"Plain HTTP loopback endpoint ({host}): clipboard content and API "
                "keys would be sent unencrypted over the local connection. Use only "
                "a trusted local service and confirm consent below."
            )
            self._remote_http_loopback_warning.setVisible(True)
            self._remote_http_loopback_consent.setVisible(True)
        else:
            if self._remote_http_loopback_consent.isChecked():
                self._remote_http_loopback_consent.blockSignals(True)
                self._remote_http_loopback_consent.setChecked(False)
                self._remote_http_loopback_consent.blockSignals(False)
                consent_reset = True
            self._loopback_consent_url = None
            self._remote_http_loopback_consent.setVisible(False)
            self._remote_http_loopback_warning.setVisible(False)
            self._remote_http_loopback_warning.setText("")
        if consent_reset and text_changed:
            # Resetting consent via the URL edit bypasses the checkbox signal,
            # so explicitly cancel any in-flight fetch and clear loading UI.
            self._base_url_fetch_timer.stop()
            self._invalidate_catalog_request()
            if self._is_http_loopback_url(raw):
                self._set_models_status(
                    "Provider URL changed; plain HTTP loopback consent was reset. "
                    "Check consent below to fetch models."
                )
            else:
                self._set_models_status(
                    "Provider URL changed; plain HTTP loopback consent was reset."
                )
        self._update_remote_fields_enabled()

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
        self._remote_http_loopback_consent.setEnabled(
            interactive
            and self._is_http_loopback_url(self._remote_base_url_edit.text())
        )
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

    def _reasoning_choices(self, extra: str | None = None) -> list[str]:
        model_id = self._remote_model_combo.currentText().strip()
        info = self._remote_model_metadata.get(model_id)
        if info is not None and info.supported is False:
            return []
        if info is not None and info.efforts:
            efforts = [e for e in REASONING_EFFORTS if e in info.efforts]
        else:
            # Conservative fallback when metadata is absent or does not
            # describe reasoning efforts: do not advertise every exotic
            # effort blindly.
            efforts = list(_CONSERVATIVE_REASONING_EFFORTS)
        if info is not None and info.mandatory:
            efforts = [e for e in efforts if e != "none"]
        # Preserve an explicit saved/selected effort (e.g. minimal/xhigh/max)
        # that config accepts even if the conservative fallback or provider
        # metadata does not list it, as long as reasoning is not unsupported.
        if (
            extra
            and extra in REASONING_EFFORTS
            and extra not in efforts
            and not (info is not None and info.mandatory and extra == "none")
        ):
            selected_set = set(efforts)
            selected_set.add(extra)
            efforts = [e for e in REASONING_EFFORTS if e in selected_set]
        return efforts

    def _populate_reasoning_combo(self, selected: str | None = None) -> None:
        if not hasattr(self, "_remote_reasoning_combo"):
            return
        if selected is not None:
            current = selected.strip().lower()
        else:
            current = str(self._remote_reasoning_combo.currentData() or "")
        choices = self._reasoning_choices(extra=current or None)
        model_id = self._remote_model_combo.currentText().strip()
        info = self._remote_model_metadata.get(model_id)
        if not current and info is not None:
            if info.default_enabled is False and "none" in choices:
                current = "none"
            elif info.default_effort and info.default_effort in choices:
                current = info.default_effort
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
        tooltip_parts: list[str] = []
        if info is not None:
            if info.default_effort:
                tooltip_parts.append(f"default effort: {info.default_effort}")
            if info.default_enabled is not None:
                tooltip_parts.append(
                    f"reasoning {'enabled' if info.default_enabled else 'disabled'} by default"
                )
        combo.setToolTip(
            "Provider metadata " + "; ".join(tooltip_parts)
            if tooltip_parts
            else ""
        )

    def _on_remote_model_changed(self, _text: str) -> None:
        self._populate_reasoning_combo()

    def _on_remote_toggled(self, checked: bool) -> None:
        if not checked:
            self._base_url_fetch_timer.stop()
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
        self._update_http_loopback_warning()
        self._update_remote_fields_enabled()
        if checked and self._auto_fetch_models:
            self._start_catalog_fetch()

    def _on_remote_provider_changed(self, _index: int) -> None:
        key = self._remote_provider_key()
        info = REMOTE_PROVIDERS[key]
        self._base_url_fetch_timer.stop()
        self._invalidate_catalog_request()
        self._reset_remote_key_ui()
        base_url = str(info.get("base_url", ""))
        self._remote_base_url_edit.setText(base_url)
        self._remote_key_origin = self._url_origin(base_url)
        models = self._fallback_chat_models()
        first_chat = models[0] if models else ""
        self._replace_combo_items(self._remote_model_combo, models, first_chat)
        decision_models = self._fallback_decision_models()
        first_decision = decision_models[0] if decision_models else ""
        self._replace_combo_items(
            self._remote_decision_model_combo, decision_models, first_decision
        )
        self._remote_model_metadata = {}
        self._propagate_reasoning_metadata({})
        self._update_provider_labels()
        self._populate_reasoning_combo()
        self._update_http_loopback_warning()
        self._update_remote_fields_enabled()
        if self._remote_enabled_check.isChecked() and self._auto_fetch_models:
            self._start_catalog_fetch(force=True)

    def _propagate_reasoning_metadata(
        self, reasoning: dict[str, ReasoningInfo]
    ) -> None:
        self._remote_model_metadata = dict(reasoning)

    def _on_remote_base_url_edited(self) -> None:
        self._update_http_loopback_warning()
        if self._closing:
            return
        if self._remote_enabled_check.isChecked() and self._auto_fetch_models:
            self._base_url_fetch_timer.start()

    def _on_base_url_fetch_timeout(self) -> None:
        if self._closing:
            return
        if self._remote_enabled_check.isChecked() and self._auto_fetch_models:
            self._start_catalog_fetch(force=True)

    def _set_models_status(self, message: str) -> None:
        self._remote_models_status_label.setText(message)

    def _catalog_key(self, normalized_base: str) -> tuple[str, str, str]:
        api_key = self._remote_api_key_edit.text().strip()
        fingerprint = (
            hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
            if api_key
            else ""
        )
        return (self._remote_provider_key(), normalized_base, fingerprint)

    def _invalidate_catalog_request(self) -> None:
        self._catalog_request_id += 1
        self._catalog_active_key = None
        self._catalog_loading = False

    def _start_catalog_fetch(self, force: bool = False) -> None:
        if (
            self._closing
            or self._ai_state.is_dev_mode
            or not self._remote_enabled_check.isChecked()
        ):
            return
        raw_base = self._remote_base_url_edit.text().strip()
        try:
            normalized_base = normalize_provider_base_url(raw_base)
        except CatalogError as exc:
            self._set_models_status(f"{exc}. Enter a valid base URL, then refresh models.")
            self._update_remote_fields_enabled()
            return
        if (
            self._is_http_loopback_url(normalized_base)
            and not self._remote_http_loopback_consent.isChecked()
        ):
            self._set_models_status(
                "Plain HTTP loopback endpoint requires explicit consent below "
                "before models can be fetched or the API key sent."
            )
            self._update_remote_fields_enabled()
            return
        key = self._catalog_key(normalized_base)
        if not force and key in self._catalog_cache:
            self._apply_catalog(self._catalog_cache[key])
            return
        api_key = self._remote_api_key_edit.text().strip() or None
        if api_key and self._remote_key_origin != self._url_origin(raw_base):
            # Never send a credential left over from a different provider/host.
            self._reset_remote_key_ui()
            api_key = None
            key = self._catalog_key(normalized_base)
        decisions_api = self._remote_decisions_api()
        self._catalog_request_id += 1
        request_id = self._catalog_request_id
        self._catalog_active_key = key
        self._catalog_loading = True
        self._set_models_status("Loading models from API…")
        self._update_remote_fields_enabled()
        thread = threading.Thread(
            target=self._catalog_worker,
            args=(request_id, key, normalized_base, api_key, decisions_api),
            name="cliboaid-guard-model-catalog",
            daemon=True,
        )
        thread.start()

    def _catalog_worker(
        self,
        request_id: int,
        key: tuple[str, str, str],
        base_url: str,
        api_key: str | None,
        decisions_api: bool,
    ) -> None:
        try:
            catalog = fetch_provider_catalog(
                base_url,
                api_key=api_key,
                timeout=15.0,
                decisions_api=decisions_api,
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
        if (
            self._closing
            or request_id != self._catalog_request_id
        ):
            return
        self._catalog_loading = False
        if not isinstance(payload, tuple) or len(payload) != 3:
            self._update_remote_fields_enabled()
            return
        key, catalog, error = payload
        raw_base = self._remote_base_url_edit.text().strip()
        try:
            normalized_base = normalize_provider_base_url(raw_base)
        except CatalogError:
            normalized_base = raw_base.rstrip("/")
        current_key = self._catalog_key(normalized_base)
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
                "(decision fallback uses the same chat-completions Yes/No model list)."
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

    def _on_save(self) -> None:
        self.clear_error()
        threshold = round(self._threshold_spin.value(), 4) / 100.0
        base = self._config
        raw_config_path = self._path_edit.text().strip()
        config_path = ""
        if raw_config_path:
            try:
                config_path = str(
                    resolve_app_config_path(
                        raw_config_path, field="cliboaid.config_path"
                    )
                )
            except AppConfigError as exc:
                self._show_validation_error(str(exc), self._path_edit)
                return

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
            try:
                base_url = normalize_provider_base_url(base_url)
            except CatalogError as exc:
                self._show_validation_error(str(exc), self._remote_base_url_edit)
                return
            if self._is_http_loopback_url(base_url):
                if not self._remote_http_loopback_consent.isChecked():
                    host = self._http_loopback_host(base_url)
                    self._show_validation_error(
                        f"Base URL uses plain http:// to loopback endpoint {host}. "
                        "Clipboard content and API keys would be sent unencrypted over "
                        "the local connection. Check the explicit loopback HTTP consent "
                        "box to allow this.",
                        self._remote_http_loopback_consent,
                    )
                    return
            if not use_for_llm and not use_for_decision:
                self._show_validation_error(
                    "Choose where to use the remote provider: explanation/redaction, "
                    "detection, or both.",
                    self._remote_llm_check,
                )
                return
            if use_for_llm and not model:
                self._show_validation_error(
                    "Select or enter a remote model for LLM explanation/redaction.",
                    self._remote_model_combo,
                )
                return
            if use_for_decision and not decision_model:
                self._show_validation_error(
                    "Select or enter a decision model (for OpenRouter use a Decisions "
                    "API model such as typesafe/jev-1.14 or cloudflare/clef-flash; for "
                    "Custom and OpenCode providers pick a chat model for Yes/No fallback "
                    "scoring).",
                    self._remote_decision_model_combo,
                )
                return
            if REMOTE_PROVIDERS[provider].get("requires_key") and not api_key:
                self._show_validation_error(
                    "Enter an API key for the selected remote provider.",
                    self._remote_api_key_edit,
                )
                return

        allow_remote_detection = self._allow_remote_detection.isChecked()
        allow_remote_actions = self._allow_remote_actions.isChecked()
        host = self._http_loopback_host(base_url) if base_url else "remote endpoint"
        try:
            parsed = urlparse(base_url)
            if parsed.hostname:
                host = parsed.hostname
        except ValueError:
            pass
        if remote_enabled and use_for_llm and not allow_remote_actions:
            self._show_validation_error(
                "Remote explanation/redaction is enabled, but the privacy opt-in is "
                "not checked. Clipboard content would be sent to "
                f"{host} for explanation/redaction. Check 'Allow sending clipboard "
                "content to a remote endpoint for explanation/redaction' to allow this; "
                "Guard will not enable privacy opt-ins automatically.",
                self._allow_remote_actions,
            )
            return
        if remote_enabled and use_for_decision and not allow_remote_detection:
            self._show_validation_error(
                "Remote sensitivity detection is enabled, but the privacy opt-in is "
                "not checked. Clipboard content would be sent to "
                f"{host} for detection. Check 'Allow sending clipboard content to a "
                "remote detection endpoint' to allow this; Guard will not enable "
                "privacy opt-ins automatically.",
                self._allow_remote_detection,
            )
            return

        new_config = replace(
            base,
            protection=replace(
                base.protection,
                enabled=self._enabled_check.isChecked(),
                threshold=threshold,
            ),
            cliboaid=replace(
                base.cliboaid,
                config_path=config_path,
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

        detection_text = (
            "available"
            if state.detection_available
            else (
                "blocked — remote detection not permitted"
                if state.status == "blocked_remote"
                else "unavailable"
            )
        )
        self._capabilities_label.setText(
            f"Detection: {detection_text} · "
            f"Explanation: {'available' if state.explain_available else 'disabled or not permitted'} · "
            f"Redaction: {'available' if state.redact_available else 'disabled or not permitted'}"
        )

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
