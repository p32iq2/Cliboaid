"""Settings dialog: protection, AI config, privacy, and desktop options."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from .. import APP_NAME
from ..ai import AiState
from ..config import AppConfig
from ..dev import DEV_BANNER


class SettingsDialog(QDialog):
    save_requested = Signal(object, bool)  # AppConfig, autostart_enabled
    retry_requested = Signal()

    def __init__(
        self,
        config: AppConfig,
        ai_state: AiState,
        *,
        autostart_enabled: bool,
        config_load_error: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Settings")
        self.setModal(False)
        self.setMinimumWidth(560)
        self._config = config
        self._ai_state = ai_state

        layout = QVBoxLayout(self)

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
        self._threshold_spin.setDecimals(0)
        self._threshold_spin.setSingleStep(1)
        self._threshold_spin.setSuffix(" %")
        self._threshold_spin.setValue(round(config.protection.threshold * 100))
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
        layout.addWidget(button_box)

        self.update_ai_state(ai_state)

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

    def _on_save(self) -> None:
        self.clear_error()
        threshold = round(self._threshold_spin.value()) / 100.0
        base = self._config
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
                allow_remote_detection=self._allow_remote_detection.isChecked(),
                allow_remote_actions=self._allow_remote_actions.isChecked(),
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
