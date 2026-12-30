from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from cliboaid_guard.autostart import (
    autostart_path,
    desktop_entry,
    is_autostart_enabled,
    set_autostart_enabled,
)
from cliboaid_guard.config import (
    REMOTE_PROVIDERS,
    AppConfig,
    AppConfigError,
    CliboaidConfig,
    ProtectionConfig,
    RemoteConfig,
    backup_config_file,
    default_app_config_path,
    default_cliboaid_config_path,
    default_log_path,
    load_app_config,
    parse_app_config,
    resolve_app_config_path,
    resolve_cliboaid_config_path,
    save_app_config,
    validate_app_config,
    validate_remote_base_url,
    with_threshold,
    xdg_config_home,
    xdg_state_home,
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


def test_load_invalid_utf8_raises_app_config_error(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_bytes(b"\xff\xfe\x00invalid = true\n")
    with pytest.raises(AppConfigError):
        load_app_config(path)


@pytest.mark.parametrize("value", ["relative/config", "~/relative-config"])
def test_relative_xdg_config_home_is_ignored(monkeypatch, tmp_path, value):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", value)
    monkeypatch.setenv("HOME", str(home))
    assert default_app_config_path() == (
        home / ".config" / "cliboaid-guard" / "config.toml"
    )
    assert default_cliboaid_config_path() == (
        home / ".config" / "cliboaid" / "cliboaid.toml"
    )


def test_invalid_home_relative_paths_raise_app_config_error(tmp_path):
    bad = "~cliboaid_no_such_user_987654/config.toml"
    with pytest.raises(AppConfigError):
        parse_app_config({"cliboaid": {"config_path": bad}})
    with pytest.raises(AppConfigError):
        load_app_config(bad)
    cfg = AppConfig(cliboaid=CliboaidConfig(config_path=bad))
    with pytest.raises(AppConfigError):
        save_app_config(cfg, tmp_path / "config.toml")
    with pytest.raises(AppConfigError):
        resolve_cliboaid_config_path(cfg)


def test_relative_config_paths_resolved_to_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parsed = parse_app_config({"cliboaid": {"config_path": "relative/cliboaid.toml"}})
    expected = (tmp_path / "relative" / "cliboaid.toml").resolve()
    assert Path(parsed.cliboaid.config_path).is_absolute()
    assert Path(parsed.cliboaid.config_path) == expected
    cfg = AppConfig(cliboaid=CliboaidConfig(config_path="relative/cliboaid.toml"))
    assert resolve_cliboaid_config_path(cfg) == expected
    assert resolve_app_config_path("app.toml") == (tmp_path / "app.toml").resolve()


def test_xdg_config_home_relative_home_fallback_raises(monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative")
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("relative-home")))
    with pytest.raises(AppConfigError):
        xdg_config_home()


def test_load_relative_cliboaid_path_resolves_against_config_file_parent(
    tmp_path, isolated_xdg
):
    config_dir = tmp_path / "custom-app"
    config_dir.mkdir()
    app_config = config_dir / "config.toml"
    app_config.write_text(
        '[cliboaid]\nconfig_path = "nested/cliboaid.toml"\n',
        encoding="utf-8",
    )
    loaded = load_app_config(app_config)
    expected = (config_dir / "nested" / "cliboaid.toml").resolve()
    assert Path(loaded.cliboaid.config_path) == expected


def test_save_normalizes_relative_cliboaid_config_path(tmp_path):
    app_config = tmp_path / "custom-parent" / "config.toml"
    config = AppConfig(
        cliboaid=CliboaidConfig(config_path="sub/cliboaid.toml")
    )
    save_app_config(config, app_config)
    expected = (app_config.parent / "sub" / "cliboaid.toml").resolve()
    loaded = load_app_config(app_config)
    assert Path(loaded.cliboaid.config_path) == expected


def test_save_preserves_unrelated_parent_mode_and_fsyncs_parent(
    tmp_path, monkeypatch
):
    config_dir = tmp_path / "project"
    config_dir.mkdir()
    os.chmod(config_dir, 0o755)
    path = config_dir / "config.toml"
    path.write_text("", encoding="utf-8")
    os.chmod(path, 0o644)
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def tracking_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", tracking_fsync)
    save_app_config(AppConfig(), path)
    # Custom parent directories keep their permissions; the file is private.
    assert stat.S_IMODE(os.stat(config_dir).st_mode) == 0o755
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    # One fsync for the temp file contents and one for the parent directory.
    assert len(fsync_calls) >= 2


def test_save_tightens_app_owned_preexisting_config_dir(isolated_xdg):
    path = default_app_config_path()
    config_dir = path.parent
    config_dir.mkdir(parents=True)
    os.chmod(config_dir, 0o755)
    path.write_text("", encoding="utf-8")
    os.chmod(path, 0o644)
    save_app_config(AppConfig(), path)
    assert stat.S_IMODE(os.stat(config_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_load_tightens_app_owned_config_file_and_dir_permissions(isolated_xdg):
    path = default_app_config_path()
    config_dir = path.parent
    config_dir.mkdir(parents=True)
    os.chmod(config_dir, 0o755)
    path.write_text("[protection]\nthreshold = 0.7\n", encoding="utf-8")
    os.chmod(path, 0o644)
    config = load_app_config(path)
    assert config.protection.threshold == 0.7
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(config_dir).st_mode) == 0o700


def test_load_does_not_tighten_unrelated_parent_mode(tmp_path):
    config_dir = tmp_path / "project"
    config_dir.mkdir()
    os.chmod(config_dir, 0o755)
    path = config_dir / "config.toml"
    path.write_text("", encoding="utf-8")
    os.chmod(path, 0o644)
    load_app_config(path)
    assert stat.S_IMODE(os.stat(config_dir).st_mode) == 0o755
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_save_rejects_invalid_config_before_writing(tmp_path):
    bad = AppConfig(
        remote=RemoteConfig(
            enabled=True,
            provider="custom",
            base_url="ftp://example.com/v1",
            model="m",
            use_for_llm=True,
        )
    )
    path = tmp_path / "config.toml"
    with pytest.raises(AppConfigError):
        save_app_config(bad, path)
    assert not path.exists()
    with pytest.raises(AppConfigError):
        validate_app_config(bad)


def test_save_rejects_legacy_missing_decision_model(tmp_path):
    config = AppConfig(
        remote=RemoteConfig(
            enabled=True,
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            model="m",
            decision_model="",
            api_key="sk-test",
            use_for_decision=True,
        )
    )
    with pytest.raises(AppConfigError):
        save_app_config(config, tmp_path / "config.toml")


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/v1",
        "https://",
        "http:///path",
        "example.com/v1",
        "https://example.com:bad/v1",
        "https://exa mple.com/v1",
        "http://example.com/v1",
        "https://user:secret@example.com/v1",
        "https://example.com/\x01v1",
    ],
)
def test_remote_base_url_requires_http_or_https_with_host(url):
    with pytest.raises(AppConfigError):
        parse_app_config(
            {
                "remote": {
                    "enabled": True,
                    "provider": "custom",
                    "base_url": url,
                    "model": "m",
                    "use_for_llm": True,
                }
            }
        )
    with pytest.raises(AppConfigError):
        validate_remote_base_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000/v1",
        "http://localhost.:8000/v1",
        "http://foo.localhost:8000/v1",
        "http://127.0.0.1:8000/v1",
        "http://127.1.2.3:8000/v1",
        "http://[::1]:8000/v1",
        "https://example.com/v1",
    ],
)
def test_remote_base_url_accepts_https_and_loopback_http(url):
    validate_remote_base_url(url)
    parse_app_config(
        {
            "remote": {
                "enabled": True,
                "provider": "custom",
                "base_url": url,
                "model": "m",
                "use_for_llm": True,
            }
        }
    )


def test_hand_edited_config_rejects_non_loopback_http_and_userinfo(tmp_path):
    for base_url in (
        "http://example.com/v1",
        "https://user:secret@example.com/v1",
    ):
        path = tmp_path / "config.toml"
        path.write_text(
            f"""
[remote]
enabled = true
provider = "custom"
base_url = "{base_url}"
model = "m"
use_for_llm = true
""",
            encoding="utf-8",
        )
        with pytest.raises(AppConfigError):
            load_app_config(path)


def test_remote_config_api_key_not_in_repr():
    config = RemoteConfig(
        enabled=True,
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="m",
        api_key="sk-super-secret",
    )
    assert "sk-super-secret" not in repr(config)


def test_custom_provider_is_not_openrouter_decisions_api():
    assert REMOTE_PROVIDERS["custom"]["decisions_api"] is False
    assert REMOTE_PROVIDERS["openrouter"]["decisions_api"] is True


def test_backup_config_file_preserves_invalid_original(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("not = [valid", encoding="utf-8")
    backup = backup_config_file(path)
    assert backup == tmp_path / "config.toml.bak"
    assert backup is not None
    assert backup.read_text(encoding="utf-8") == "not = [valid"
    assert stat.S_IMODE(os.stat(backup).st_mode) == 0o600
    second = backup_config_file(path)
    assert second == tmp_path / "config.toml.bak.1"
    assert backup.read_text(encoding="utf-8") == "not = [valid"
    assert backup_config_file(tmp_path / "missing.toml") is None


class _FakeClipboardBackend:
    name = "fake"

    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self, on_event, on_error) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def write_text(self, text: str) -> None:
        pass


def test_application_fails_closed_on_invalid_config_and_backs_up_on_save(
    qapp, tmp_path, isolated_xdg
):
    from cliboaid_guard.app import GuardApplication
    from cliboaid_guard.config import AiConfig, UiConfig

    config_path = tmp_path / "config.toml"
    config_path.write_text("not = [valid", encoding="utf-8")
    backend = _FakeClipboardBackend()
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
        assert guard._config_load_error is not None
        assert guard._config.protection.enabled is False
        assert backend.started is False
        assert guard._controller.snapshot().protection_enabled is False
        guard.show_settings()
        dialog = guard._settings_dialog
        assert dialog is not None
        assert guard._config_load_error in dialog._error_label.text()
        repaired = AppConfig(
            protection=ProtectionConfig(enabled=True, threshold=0.7),
            ui=UiConfig(notifications=False),
            ai=AiConfig(preload=False),
        )
        guard._on_save_settings(repaired, False)
        assert guard._config_load_error is None
        assert backend.started is True
        assert config_path.with_name("config.toml.bak").read_text(
            encoding="utf-8"
        ) == "not = [valid"
        assert load_app_config(config_path).protection.threshold == 0.7
        assert guard._config.protection.threshold == 0.7
    finally:
        guard.shutdown()
    assert backend.stopped is True


def test_application_explicit_missing_config_fails_closed(qapp, tmp_path):
    from cliboaid_guard.app import GuardApplication

    backend = _FakeClipboardBackend()
    guard = GuardApplication(
        qapp,
        config_path=tmp_path / "missing.toml",
        dev_mode=False,
        start_hidden=True,
        open_settings=False,
        config_explicit=True,
        clipboard_backend=backend,
    )
    guard.start()
    try:
        assert guard._config_load_error is not None
        assert "not found" in guard._config_load_error.lower()
        assert guard._config.protection.enabled is False
        assert backend.started is False
    finally:
        guard.shutdown()


def test_xdg_state_home_and_default_log_path(tmp_path):
    env = {"XDG_STATE_HOME": str(tmp_path / "state"), "HOME": str(tmp_path)}
    assert xdg_state_home(env) == tmp_path / "state"
    assert default_log_path(env) == tmp_path / "state" / "cliboaid-guard" / "guard.log"
    fallback = {"XDG_STATE_HOME": "relative", "HOME": str(tmp_path)}
    assert xdg_state_home(fallback) == tmp_path / ".local" / "state"
    assert default_log_path(fallback) == (
        tmp_path / ".local" / "state" / "cliboaid-guard" / "guard.log"
    )


def test_configure_logging_creates_private_rotating_file(tmp_path):
    import logging

    import cliboaid_guard.app as app_module

    env = {"XDG_STATE_HOME": str(tmp_path), "HOME": str(tmp_path)}
    try:
        path = app_module.configure_logging(env)
        assert path == tmp_path / "cliboaid-guard" / "guard.log"
        assert path is not None and path.exists()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        test_logger = logging.getLogger("cliboaid_guard.test_logging")
        test_logger.setLevel(logging.INFO)
        test_logger.info("diagnostic test message")
        for handler in logging.getLogger().handlers:
            handler.flush()
        assert "diagnostic test message" in path.read_text(encoding="utf-8")
        assert app_module.configure_logging(env) == path
        attached = [
            handler
            for handler in logging.getLogger().handlers
            if getattr(handler, "_cliboaid_guard_log_handler", False)
        ]
        assert len(attached) == 1
    finally:
        root = logging.getLogger()
        for handler in list(root.handlers):
            if getattr(handler, "_cliboaid_guard_log_handler", False):
                root.removeHandler(handler)
                handler.close()


def test_main_sets_desktop_file_name_and_resolves_config_path(
    monkeypatch, tmp_path
):
    import cliboaid_guard.app as app_module

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    calls: dict[str, object] = {}

    class FakeSignal:
        def connect(self, *_args, **_kwargs) -> None:
            pass

    class FakeApp:
        def __init__(self, argv):
            calls["argv"] = argv

        def setApplicationName(self, value):
            calls["app_name"] = value

        def setOrganizationName(self, value):
            pass

        def setDesktopFileName(self, value):
            calls["desktop_file_name"] = value

        def setQuitOnLastWindowClosed(self, value):
            pass

        def setWindowIcon(self, value):
            pass

        def exec(self):
            return 0

    class FakeSingleInstance:
        def __init__(self):
            self.show_settings_requested = FakeSignal()

        def acquire(self) -> bool:
            calls["acquired"] = True
            return True

    class FakeGuardApplication:
        def __init__(self, qt_app, **kwargs):
            calls["guard_kwargs"] = kwargs

        def start(self) -> None:
            calls["started"] = True

        def show_settings(self) -> None:
            pass

    monkeypatch.setattr(app_module, "QApplication", FakeApp)
    monkeypatch.setattr(app_module, "SingleInstance", FakeSingleInstance)
    monkeypatch.setattr(app_module, "GuardApplication", FakeGuardApplication)
    monkeypatch.setattr(app_module, "app_icon", lambda: None)
    config_path = tmp_path / "config.toml"
    rc = app_module.main(["--config", str(config_path)])
    assert rc == 0
    assert calls["desktop_file_name"] == "cliboaid-guard"
    kwargs = calls["guard_kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["config_explicit"] is True
    assert kwargs["config_path"] == config_path.resolve()


def test_main_invalid_home_config_path_returns_error(caplog, monkeypatch, tmp_path):
    import cliboaid_guard.app as app_module

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    rc = app_module.main(
        ["--config", "~cliboaid_no_such_user_987654/config.toml"]
    )
    assert rc == 2
    assert "Invalid configuration path" in caplog.text


def test_application_save_rejects_invalid_home_path_in_settings(
    qapp, tmp_path, isolated_xdg
):
    from cliboaid_guard.app import GuardApplication
    from cliboaid_guard.config import AiConfig, UiConfig

    config_path = tmp_path / "config.toml"
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=False),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=False,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=_FakeClipboardBackend(),
    )
    try:
        guard.show_settings()
        dialog = guard._settings_dialog
        assert dialog is not None
        bad = AppConfig(
            cliboaid=CliboaidConfig(
                config_path="~cliboaid_no_such_user_987654/x.toml"
            ),
            ui=UiConfig(notifications=False),
            ai=AiConfig(preload=False),
        )
        guard._on_save_settings(bad, False)
        assert "Could not save settings" in dialog._error_label.text()
        assert "invalid home-relative path" in dialog._error_label.text()
        assert load_app_config(config_path).cliboaid.config_path == ""
        guard._on_save_settings(
            AppConfig(
                protection=ProtectionConfig(threshold=0.75),
                ui=UiConfig(notifications=False),
                ai=AiConfig(preload=False),
            ),
            False,
        )
        assert load_app_config(config_path).protection.threshold == 0.75
    finally:
        guard.shutdown()


def test_application_settings_save_normalizes_relative_cliboaid_path(
    qapp, tmp_path, isolated_xdg
):
    from cliboaid_guard.app import GuardApplication
    from cliboaid_guard.config import AiConfig, UiConfig

    config_path = tmp_path / "app-config" / "config.toml"
    config_path.parent.mkdir()
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=False),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=False,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=_FakeClipboardBackend(),
    )
    try:
        guard.show_settings()
        new_config = AppConfig(
            cliboaid=CliboaidConfig(config_path="nested/cliboaid.toml"),
            ui=UiConfig(notifications=False),
            ai=AiConfig(preload=False),
        )
        guard._on_save_settings(new_config, False)
        expected = (config_path.parent / "nested" / "cliboaid.toml").resolve()
        assert Path(guard._config.cliboaid.config_path) == expected
        assert Path(load_app_config(config_path).cliboaid.config_path) == expected
    finally:
        guard.shutdown()


def test_ai_notification_dedup_close_on_recovery_and_disabled_fallback(
    qapp, tmp_path, isolated_xdg
):
    from dataclasses import replace

    from cliboaid_guard.ai import AiState
    from cliboaid_guard.app import GuardApplication
    from cliboaid_guard.config import AiConfig, UiConfig

    config_path = tmp_path / "config.toml"
    save_app_config(
        AppConfig(
            ui=UiConfig(notifications=True),
            ai=AiConfig(preload=False),
        ),
        config_path,
    )
    guard = GuardApplication(
        qapp,
        config_path=config_path,
        dev_mode=False,
        start_hidden=True,
        open_settings=False,
        clipboard_backend=_FakeClipboardBackend(),
    )
    notified: list[tuple[str, str, object]] = []
    closed: list[str] = []
    tray_notices: list[tuple[tuple, dict]] = []
    guard._notifications.notify = lambda summary, body, **kwargs: (
        notified.append((summary, body, kwargs.get("tag"))),
        True,
    )[1]
    guard._notifications.close_tag = lambda tag: closed.append(tag)
    guard._tray.show_notice = lambda *args, **kwargs: tray_notices.append(
        (args, kwargs)
    )
    try:
        unavailable = AiState(status="unavailable", detail="missing")
        guard._maybe_notify_ai_state(unavailable)
        guard._maybe_notify_ai_state(unavailable)
        assert len(notified) == 1
        guard._maybe_notify_ai_state(AiState(status="ok", detail="active"))
        assert "ai_status" in closed
        assert guard._last_ai_notice_key is None

        guard._config = replace(
            guard._config,
            ui=replace(guard._config.ui, notifications=False),
        )
        guard._maybe_notify_ai_state(unavailable)
        assert len(notified) == 1
        assert tray_notices
        assert guard._last_ai_notice_key is None

        guard._show_generic_notice("Something happened", warning=True)
        assert len(tray_notices) >= 2
    finally:
        guard.shutdown()
