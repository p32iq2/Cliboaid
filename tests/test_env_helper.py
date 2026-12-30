from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "cliboaid_env.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("cliboaid_env", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


env = _load_helper()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in env.ENV_VARS.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("CLIBOAID_ENV_CONFIG", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)


def test_default_venv_and_cli_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "missing.toml"

    settings, _, _ = env._load_settings(
        str(config_path), {"_allow_missing_config": True}
    )
    assert settings.venv == Path(env.DEFAULT_VENV).resolve()
    assert settings.create_venv is False
    assert settings.library_extras == []
    assert settings.guard_extras == []

    settings, _, _ = env._load_settings(
        str(config_path),
        {"_allow_missing_config": True, "venv": "custom-venv"},
    )
    assert settings.venv == (tmp_path / "custom-venv").resolve()


def test_config_relative_venv_and_precedence(tmp_path, monkeypatch):
    config = tmp_path / "env.toml"
    config.write_text(
        'venv = "from-config"\nlibrary_extras = ["pytorch", "quantization"]\n',
        encoding="utf-8",
    )
    settings, _, _ = env._load_settings(str(config), {})
    assert settings.venv == (ROOT / "from-config").resolve()
    assert settings.library_extras == ["pytorch", "quantization"]

    monkeypatch.setenv("CLIBOAID_VENV", str(tmp_path / "from-env"))
    settings, _, _ = env._load_settings(str(config), {})
    assert settings.venv == (tmp_path / "from-env").resolve()

    settings, _, _ = env._load_settings(
        str(config), {"venv": str(tmp_path / "from-cli")}
    )
    assert settings.venv == (tmp_path / "from-cli").resolve()


def test_save_round_trip_and_env_current(tmp_path, monkeypatch):
    config = tmp_path / "saved.toml"
    settings, _, _ = env._load_settings(
        str(config),
        {
            "_allow_missing_config": True,
            "venv": str(tmp_path / "my-venv"),
            "library_extras": "pytorch,dev",
            "guard_extras": "none",
            "cpu_torch": True,
            "pip_args": "--timeout 10",
        },
    )
    env._save_settings(settings, config)
    reloaded, _, _ = env._load_settings(str(config), {})
    assert reloaded.venv == (tmp_path / "my-venv").resolve()
    assert reloaded.library_extras == ["pytorch", "dev"]
    assert reloaded.guard_extras == []
    assert reloaded.cpu_torch is True
    assert reloaded.pip_args == ["--timeout", "10"]

    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "active-venv"))
    current, _, _ = env._load_settings(str(config), {"venv": "current"})
    assert current.venv == (tmp_path / "active-venv").resolve()


def test_missing_venv_is_not_created_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = env.Settings(venv=tmp_path / "missing-venv", create_venv=False)
    with pytest.raises(env.CliError, match="creating it is disabled"):
        env._ensure_venv(settings)
    assert not (tmp_path / "missing-venv").exists()


def test_base_python_expansion_and_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert env._normalize_base_python("~/bin/python3") == str(tmp_path / "bin" / "python3")

    settings = env.Settings(
        venv=tmp_path / "missing-venv",
        base_python="~/definitely-not-python",
        create_venv=True,
    )
    with pytest.raises(env.CliError, match="Could not run base Python"):
        env._ensure_venv(settings)
    assert not (tmp_path / "missing-venv").exists()


def test_base_python_minimum_version_enforced(tmp_path):
    fake = tmp_path / "python3.11"
    fake.write_text("#!/bin/sh\necho 3.11.2\n", encoding="utf-8")
    fake.chmod(0o755)
    settings = env.Settings(
        venv=tmp_path / "new-venv", base_python=str(fake), create_venv=True
    )
    with pytest.raises(env.CliError, match="requires Python 3.12"):
        env._ensure_venv(settings)
    assert not (tmp_path / "new-venv").exists()


def test_cpu_torch_preinstall_honors_no_deps(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(env, "_torch_present", lambda _python: False)
    monkeypatch.setattr(
        env, "_run_pip_install", lambda python, settings, args: calls.append(list(args))
    )
    settings = env.Settings(venv=tmp_path / "v", no_deps=True, cpu_torch=True)
    env._install_cpu_torch(tmp_path / "v" / "bin" / "python", settings)
    assert calls and "--no-deps" in calls[0]


def test_with_tests_save_does_not_persist_dev_extras(tmp_path):
    config = tmp_path / "env.toml"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--config",
            str(config),
            "--with-tests",
            "--save",
            "--show-config",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={k: v for k, v in os.environ.items() if not k.startswith("CLIBOAID_")},
    )
    assert result.returncode == 0, result.stderr
    saved = config.read_text(encoding="utf-8")
    saved_data = tomllib.loads(saved)
    assert saved_data["library_extras"] == []
    assert saved_data["guard_extras"] == []
    assert "extras: dev" in result.stdout


def test_invalid_tilde_config_path_is_reported_as_cli_error():
    with pytest.raises(env.CliError, match="Invalid config path"):
        env._config_path("~definitely_no_such_user_xyz/cfg.toml")


def test_empty_xdg_data_home_falls_back_to_home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", "")
    settings = env.Settings(venv=tmp_path / "v", create_venv=False)
    desktop = env._install_desktop_entry(settings)
    assert desktop.is_file()
    assert str(tmp_path / "home") in str(desktop)
    assert not (tmp_path / "applications").exists()


def test_install_sh_does_not_treat_option_value_as_gui_flag(tmp_path):
    config = tmp_path / "env.toml"
    env_vars = {k: v for k, v in os.environ.items() if not k.startswith("CLIBOAID_")}
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "install.sh"),
            "--config",
            str(config),
            "--pip-args",
            "--gui",
            "--show-config",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env_vars,
    )
    # argparse rejects an option-looking value, but the setup GUI must not start.
    assert result.returncode != 0
    assert "setup GUI" not in result.stdout.lower()
    assert "http://127.0.0.1" not in result.stdout
