from __future__ import annotations

import importlib.util
import sys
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
    assert settings.venv == (ROOT / ".venv").resolve()
    assert settings.library_extras == ["pytorch"]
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
