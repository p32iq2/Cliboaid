from __future__ import annotations

import os
import stat

import pytest

from cliboaid_guard.autostart import (
    autostart_path,
    desktop_entry,
    is_autostart_enabled,
    set_autostart_enabled,
)
from cliboaid_guard.config import (
    AppConfig,
    AppConfigError,
    ProtectionConfig,
    RemoteConfig,
    default_app_config_path,
    default_cliboaid_config_path,
    load_app_config,
    parse_app_config,
    resolve_cliboaid_config_path,
    save_app_config,
    with_threshold,
)


def test_defaults():
    config = AppConfig()
    assert config.protection.enabled is True
    assert config.protection.threshold == 0.60
    assert config.cliboaid.config_path == ""
    assert config.ui.notifications is True
    assert config.ui.open_dialog_automatically is False
    assert config.ai.preload is True
    assert config.privacy.allow_remote_detection is False
    assert config.privacy.allow_remote_actions is False
    assert config.remote.enabled is False
    assert config.remote.provider == "openrouter"
    assert config.remote.use_for_llm is True
    assert config.remote.use_for_decision is False


def test_parse_full_config():
    config = parse_app_config(
        {
            "protection": {"enabled": False, "threshold": 0.75},
            "cliboaid": {"config_path": "/tmp/cliboaid.toml"},
            "ui": {"notifications": False, "open_dialog_automatically": True},
            "ai": {"preload": False},
            "privacy": {"allow_remote_detection": True, "allow_remote_actions": True},
            "remote": {
                "enabled": True,
                "provider": "openrouter",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "deepseek/deepseek-v4.1-flash",
                "decision_model": "typesafe/jev-1.14",
                "reasoning_effort": "high",
                "api_key": "sk-test",
                "use_for_llm": True,
                "use_for_decision": True,
            },
        }
    )
    assert config.protection == ProtectionConfig(enabled=False, threshold=0.75)
    assert config.cliboaid.config_path == "/tmp/cliboaid.toml"
    assert config.ui.notifications is False
    assert config.ui.open_dialog_automatically is True
    assert config.ai.preload is False
    assert config.privacy.allow_remote_detection is True
    assert config.privacy.allow_remote_actions is True
    assert config.remote == RemoteConfig(
        enabled=True,
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="deepseek/deepseek-v4.1-flash",
        decision_model="typesafe/jev-1.14",
        reasoning_effort="high",
        api_key="sk-test",
        use_for_llm=True,
        use_for_decision=True,
    )


@pytest.mark.parametrize(
    "data",
    [
        {"unknown": 1},
        {"protection": {"threshold": 1.2}},
        {"protection": {"threshold": -0.1}},
        {"protection": {"threshold": "0.6"}},
        {"protection": {"threshold": True}},
        {"protection": {"enabled": "yes"}},
        {"cliobaid": {}},
        {"ui": {"notifications": 1}},
        {"cliboaid": {"config_path": 3}},
        {"remote": {"provider": "unknown-provider"}},
        {
            "remote": {
                "enabled": True,
                "provider": "openrouter",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "m",
                "api_key": "k",
                "reasoning_effort": "turbo",
            }
        },
        {
            "remote": {
                "enabled": True,
                "provider": "openrouter",
                "base_url": "",
                "model": "m",
                "api_key": "k",
            }
        },
        {
            "remote": {
                "enabled": True,
                "provider": "openrouter",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "",
                "api_key": "k",
            }
        },
        {
            "remote": {
                "enabled": True,
                "provider": "openrouter",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "m",
                "api_key": "",
            }
        },
        {
            "remote": {
                "enabled": True,
                "provider": "custom",
                "base_url": "http://127.0.0.1:8000/v1",
                "model": "m",
                "use_for_llm": False,
                "use_for_decision": False,
            }
        },
    ],
)


def test_invalid_config_rejected(data):
    with pytest.raises(AppConfigError):
        parse_app_config(data)


def test_old_remote_config_without_decision_model_still_loads():
    # Configs saved by the previous GUI version have no decision_model key.
    config = parse_app_config(
        {
            "remote": {
                "enabled": True,
                "provider": "openrouter",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "deepseek/deepseek-v4.1-flash",
                "api_key": "sk-test",
                "use_for_llm": True,
                "use_for_decision": True,
            }
        }
    )
    assert config.remote.decision_model == ""
    assert config.remote.use_for_decision is True


def test_load_missing_returns_defaults(tmp_path):
    assert load_app_config(tmp_path / "missing.toml") == AppConfig()


def test_load_invalid_toml_raises(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("not = [valid", encoding="utf-8")
    with pytest.raises(AppConfigError):
        load_app_config(path)


def test_custom_remote_provider_without_api_key_is_valid():
    config = parse_app_config(
        {
            "remote": {
                "enabled": True,
                "provider": "custom",
                "base_url": "http://127.0.0.1:8000/v1",
                "model": "local-model",
                "decision_model": "local-decision",
                "use_for_llm": True,
                "use_for_decision": True,
            }
        }
    )
    assert config.remote.enabled is True
    assert config.remote.provider == "custom"
    assert config.remote.api_key == ""
    assert config.remote.use_for_decision is True
    assert config.remote.decision_model == "local-decision"


def test_remote_config_save_roundtrip(tmp_path):
    config = parse_app_config(
        {
            "remote": {
                "enabled": True,
                "provider": "openrouter",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "deepseek/deepseek-v4.1-flash",
                "decision_model": "typesafe/jev-1.14",
                "reasoning_effort": "low",
                "api_key": "sk_test",
                "use_for_llm": True,
                "use_for_decision": True,
            }
        }
    )
    path = tmp_path / "config.toml"
    save_app_config(config, path)
    loaded = load_app_config(path)
    assert loaded.remote == config.remote
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_save_and_load_roundtrip_permissions(tmp_path):
    config = AppConfig(
        protection=ProtectionConfig(enabled=True, threshold=0.7),
        cliboaid=parse_app_config({}).cliboaid,
    )
    path = tmp_path / "nested" / "config.toml"
    save_app_config(config, path)
    assert load_app_config(path).protection.threshold == 0.7
    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == 0o600
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700


def test_resolve_cliboaid_path_explicit_and_default(isolated_xdg):
    config = AppConfig()
    assert resolve_cliboaid_config_path(config) is None
    default = default_cliboaid_config_path()
    default.parent.mkdir(parents=True)
    default.write_text("", encoding="utf-8")
    assert resolve_cliboaid_config_path(config) == default

    explicit = isolated_xdg / "explicit.toml"
    cfg = parse_app_config({"cliboaid": {"config_path": str(explicit)}})
    assert resolve_cliboaid_config_path(cfg) == explicit  # even if not created yet


def test_with_threshold():
    config = with_threshold(AppConfig(), 0.8)
    assert config.protection.threshold == 0.8
    assert AppConfig().protection.threshold == 0.60


def test_default_app_config_path_uses_xdg(isolated_xdg):
    assert default_app_config_path() == isolated_xdg / "cliboaid-guard" / "config.toml"


def test_autostart_toggle(isolated_xdg, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/local/bin/cliboaid-guard")
    assert not is_autostart_enabled()
    set_autostart_enabled(True)
    path = autostart_path()
    assert path.is_file()
    assert is_autostart_enabled()
    text = path.read_text(encoding="utf-8")
    assert "Name=Cliboaid Guard" in text
    assert "Exec=/usr/local/bin/cliboaid-guard --hidden" in text
    set_autostart_enabled(False)
    assert not path.exists()
    assert not is_autostart_enabled()


def test_autostart_entry_quotes_spaces(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _name: "/opt/My Apps/cliboaid-guard")
    entry = desktop_entry()
    assert 'Exec="/opt/My Apps/cliboaid-guard" --hidden' in entry


def test_autostart_entry_includes_config_and_escapes_special_paths(
    tmp_path, monkeypatch
):
    import shutil
    import subprocess

    launcher = "/opt/My Apps/a\\b/cliboaid-guard"
    original_which = shutil.which
    monkeypatch.setattr("shutil.which", lambda _name: launcher)
    config_path = tmp_path / "my config" / "config.toml"
    entry = desktop_entry(config_path=config_path)
    assert "--config" in entry
    assert str(config_path) in entry
    # A literal backslash needs four backslashes in the desktop file.
    assert "a\\\\\\\\b" in entry
    desktop = tmp_path / "cliboaid-guard.desktop"
    desktop.write_text(entry, encoding="utf-8")
    validator = original_which("desktop-file-validate")
    if validator:
        result = subprocess.run(
            [validator, str(desktop)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr + result.stdout


def test_autostart_set_with_custom_config_path(isolated_xdg, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/local/bin/cliboaid-guard")
    config_path = isolated_xdg / "custom" / "app.toml"
    set_autostart_enabled(True, config_path=config_path)
    text = autostart_path().read_text(encoding="utf-8")
    assert "--config" in text
    assert str(config_path) in text
