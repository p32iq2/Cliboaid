from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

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

    assert env.DEFAULT_VENV == ".venv"
    settings, _, _ = env._load_settings(
        str(config_path), {"_allow_missing_config": True}
    )
    assert settings.venv == (ROOT / ".venv").resolve()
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


def test_cpu_torch_preinstall_is_pinned_and_does_not_pass_no_deps(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(env, "_torch_present", lambda _python: False)
    monkeypatch.setattr(
        env, "_run_pip_install", lambda python, settings, args: calls.append(list(args))
    )
    settings = env.Settings(
        venv=tmp_path / "v",
        no_deps=True,
        cpu_torch=True,
        library_extras=["pytorch"],
    )
    env._install_cpu_torch(tmp_path / "v" / "bin" / "python", settings)
    assert calls
    args = calls[0]
    assert "--no-deps" not in args
    assert f"torch=={env.CPU_TORCH_VERSION}" in args
    assert f"torchvision=={env.CPU_TORCHVISION_VERSION}" in args
    assert "--index-url" in args
    assert args[args.index("--index-url") + 1] == env.CPU_TORCH_INDEX


def test_cpu_torch_index_is_overridable_and_ordered_before_user_args(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(env, "_torch_present", lambda _python: False)
    monkeypatch.setattr(
        env, "_run_pip_install", lambda python, settings, args: calls.append(list(args))
    )
    python = tmp_path / "v" / "bin" / "python"
    settings = env.Settings(
        venv=tmp_path / "v",
        library_extras=["pytorch"],
        pip_args=["--timeout", "9", "--extra-index-url", "https://mirror.example/simple"],
    )
    env._install_cpu_torch(python, settings)
    args = calls[0]
    assert args.index("--index-url") < args.index("--timeout")
    assert args.index("--index-url") < args.index("--extra-index-url")

    calls.clear()
    settings.pip_args = ["--index-url", "https://mirror.example/simple"]
    env._install_cpu_torch(python, settings)
    assert env.CPU_TORCH_INDEX not in calls[0]
    assert calls[0].count("--index-url") == 1


def test_cpu_torch_requires_library_and_pytorch_extra(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(env, "_torch_present", lambda _python: False)
    monkeypatch.setattr(
        env, "_run_pip_install", lambda python, settings, args: calls.append(list(args))
    )
    python = tmp_path / "v" / "bin" / "python"
    for settings in (
        env.Settings(venv=tmp_path / "v", cpu_torch=True),
        env.Settings(
            venv=tmp_path / "v",
            cpu_torch=True,
            library_extras=["pytorch"],
            install_library=False,
        ),
    ):
        env._install_cpu_torch(python, settings)
    assert calls == []
    assert "skipped" in capsys.readouterr().err


def test_cmd_install_gates_cpu_torch_without_pytorch_extra(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(env, "_ensure_venv", lambda _settings: tmp_path / "python")
    monkeypatch.setattr(env, "_install_package", lambda *args, **_kwargs: None)
    monkeypatch.setattr(
        env, "_install_cliboaid_config", lambda: (tmp_path / "cliboaid.toml", True)
    )
    cpu_calls = []
    monkeypatch.setattr(
        env, "_install_cpu_torch", lambda *args, **kwargs: cpu_calls.append(args)
    )
    config = tmp_path / "env.toml"
    config.write_text("", encoding="utf-8")
    parser = env._build_parser()
    args = parser.parse_args(
        [
            "--config",
            str(config),
            "--venv",
            str(tmp_path / "venv"),
            "--cpu",
            "--library-extras",
            "none",
        ]
    )
    assert env._cmd_install(args) == 0
    assert cpu_calls == []
    assert "ignored" in capsys.readouterr().err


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


def test_install_cliboaid_config_copies_example_without_overwriting(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    destination = tmp_path / "home" / ".config" / "cliboaid" / "cliboaid.toml"

    installed, created = env._install_cliboaid_config()
    assert installed == destination
    assert created is True
    assert destination.read_bytes() == (ROOT / "examples" / "cliboaid.toml").read_bytes()
    assert destination.stat().st_mode & 0o777 == 0o600
    assert destination.parent.stat().st_mode & 0o777 == 0o700

    destination.write_text("# user custom config\n", encoding="utf-8")
    installed_again, created_again = env._install_cliboaid_config()
    assert installed_again == destination
    assert created_again is False
    assert destination.read_text(encoding="utf-8") == "# user custom config\n"

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert env._default_cliboaid_config_path() == (
        tmp_path / "xdg" / "cliboaid" / "cliboaid.toml"
    )


def test_cmd_install_seeds_cliboaid_config_after_package_install(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(env, "_ensure_venv", lambda _settings: tmp_path / "python")
    installed: list[tuple] = []
    monkeypatch.setattr(
        env, "_install_package", lambda *args, **_kwargs: installed.append(args)
    )
    parser = env._build_parser()
    destination = tmp_path / "home" / ".config" / "cliboaid" / "cliboaid.toml"
    common = [
        "--config",
        str(tmp_path / "env.toml"),
        "--venv",
        str(tmp_path / "venv"),
    ]

    show_args = parser.parse_args([*common, "--save", "--show-config"])
    assert env._cmd_install(show_args) == 0
    assert not destination.exists()

    install_args = parser.parse_args([*common, "--save"])
    assert env._cmd_install(install_args) == 0
    assert destination.read_bytes() == (ROOT / "examples" / "cliboaid.toml").read_bytes()
    assert len(installed) == 2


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


def test_install_sh_double_dash_stops_gui_detection(tmp_path):
    env_vars = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CLIBOAID_") and k not in {"DISPLAY", "WAYLAND_DISPLAY"}
    }
    result = subprocess.run(
        ["bash", str(ROOT / "install.sh"), "--", "--gui"],
        capture_output=True,
        text=True,
        check=False,
        env=env_vars,
        timeout=20,
    )
    assert result.returncode != 0
    assert "unrecognized arguments" in result.stderr
    assert "http://127.0.0.1" not in result.stdout


def test_shell_wrappers_resolve_symlinked_location(tmp_path):
    env_vars = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CLIBOAID_") and k not in {"DISPLAY", "WAYLAND_DISPLAY"}
    }
    env_vars["HOME"] = str(tmp_path / "home")
    env_vars["XDG_STATE_HOME"] = str(tmp_path / "state")
    links = {}
    for name in ("install.sh", "cliboaid-guard", "setup-gui"):
        link = tmp_path / name
        link.symlink_to(ROOT / name)
        links[name] = link

    install_help = subprocess.run(
        [str(links["install.sh"]), "--help"],
        capture_output=True,
        text=True,
        check=False,
        env=env_vars,
        timeout=20,
    )
    assert install_help.returncode == 0, install_help.stderr
    assert "usage:" in install_help.stdout.lower()

    gui_help = subprocess.run(
        [str(links["setup-gui"]), "--help"],
        capture_output=True,
        text=True,
        check=False,
        env=env_vars,
        timeout=20,
    )
    assert gui_help.returncode == 0, gui_help.stderr
    assert "usage:" in gui_help.stdout.lower()

    launcher = subprocess.run(
        [
            str(links["cliboaid-guard"]),
            "--env-config",
            str(tmp_path / "missing.toml"),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env_vars,
        timeout=20,
    )
    assert launcher.returncode == 1
    assert "Config file not found" in launcher.stderr
    assert "No such file or directory" not in launcher.stderr


def test_install_sh_gui_forwards_installer_only_flag_cleanly():
    env_vars = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CLIBOAID_") and k not in {"DISPLAY", "WAYLAND_DISPLAY"}
    }
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "install.sh"),
            "--gui",
            "--no-browser",
            "--venv",
            "/tmp/example-venv",
            "--port",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env_vars,
        timeout=20,
    )
    assert result.returncode == 2
    assert "installer-only" in result.stderr
    assert "--venv" in result.stderr
    assert "http://127.0.0.1" not in result.stdout


def test_toml_string_escapes_control_chars_and_round_trips():
    value = 'a\x00b\x1fc\x7fd\te\n"quote"\\slash'
    encoded = env._toml_string(value)
    assert "\x7f" not in encoded
    assert tomllib.loads(f"value = {encoded}")["value"] == value


def test_toml_string_rejects_surrogate_code_points():
    with pytest.raises(env.CliError, match="surrogate"):
        env._toml_string("/tmp/\udcff")


def test_save_settings_rejects_surrogate_and_updates_header(tmp_path):
    bad = env.Settings(venv=tmp_path / "v", pip_args=["--timeout", "5\udcff"])
    with pytest.raises(env.CliError, match="Could not save configuration"):
        env._save_settings(bad, tmp_path / "bad.toml")
    assert not (tmp_path / "bad.toml").exists()

    good = env.Settings(venv=tmp_path / "v")
    config = tmp_path / "good.toml"
    env._save_settings(good, config)
    text = config.read_text(encoding="utf-8")
    assert "Generated by ./install.sh --save or ./setup-gui" in text
    assert "regenerates this file" in text


def test_invalid_utf8_config_reports_cli_error_with_path(tmp_path):
    config = tmp_path / "bad.toml"
    config.write_bytes(b'venv = "\xff"\n')
    with pytest.raises(env.CliError, match="Invalid UTF-8") as exc_info:
        env._load_settings(str(config), {})
    assert str(config) in str(exc_info.value)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(config), "--show-config"],
        capture_output=True,
        text=True,
        check=False,
        env={k: v for k, v in os.environ.items() if not k.startswith("CLIBOAID_")},
    )
    assert result.returncode == 1
    assert "Invalid UTF-8" in result.stderr
    assert "Traceback" not in result.stderr


def test_helper_requires_python_312_with_clear_message():
    code = (
        "import runpy, sys\n"
        "sys.version_info = (3, 11, 4)\n"
        "try:\n"
        f"    runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    sys.exit(exc.code)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={k: v for k, v in os.environ.items() if not k.startswith("CLIBOAID_")},
    )
    assert result.returncode == 2
    assert "Python 3.12+" in result.stderr
    assert "Traceback" not in result.stderr


def test_bootstrap_pip_uses_ensurepip_only_and_fails_with_instructions(
    tmp_path, monkeypatch
):
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(list(command))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    with pytest.raises(env.CliError, match="ensurepip") as exc_info:
        env._bootstrap_pip(tmp_path / "venv" / "bin" / "python")
    assert "get-pip.py" in str(exc_info.value)
    assert any("ensurepip" in " ".join(cmd) for cmd in commands)
    assert not any("get-pip.py" in " ".join(cmd) for cmd in commands)


def test_show_settings_redacts_credentials(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv(
        "CLIBOAID_PIP_ARGS",
        "--index-url https://user:supersecret@example/simple --token tok123",
    )
    settings = env.Settings(
        venv=tmp_path / "missing",
        pip_args=[
            "--index-url",
            "https://user:supersecret@example/simple",
            "--password",
            "hunter2",
            "--timeout",
            "5",
        ],
    )
    env._show_settings(settings, tmp_path / "cfg.toml")
    output = capsys.readouterr().out
    for secret in ("supersecret", "hunter2", "tok123"):
        assert secret not in output
    assert "***" in output
    assert "CLIBOAID_PIP_ARGS=" in output


def test_run_pip_install_redacts_logged_command(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(
        env.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=0)
    )
    settings = env.Settings(venv=tmp_path / "v")
    env._run_pip_install(
        tmp_path / "v" / "bin" / "python",
        settings,
        ["--index-url", "https://user:s3cr3t@example/simple", "example-pkg"],
    )
    output = capsys.readouterr().out
    assert "s3cr3t" not in output
    assert "***" in output


def test_install_cliboaid_config_chmods_existing_parent_and_is_race_safe(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    destination = tmp_path / "home" / ".config" / "cliboaid" / "cliboaid.toml"
    destination.parent.mkdir(parents=True)
    destination.parent.chmod(0o755)
    installed, created = env._install_cliboaid_config()
    assert installed == destination and created is True
    assert destination.parent.stat().st_mode & 0o777 == 0o700

    race_home = tmp_path / "race-home"
    monkeypatch.setenv("HOME", str(race_home))
    raced_destination = race_home / ".config" / "cliboaid" / "cliboaid.toml"
    original_read_bytes = Path.read_bytes

    def racing_read_bytes(self):
        if self == env.EXAMPLE_CLIBOAID_CONFIG:
            raced_destination.parent.mkdir(parents=True, exist_ok=True)
            raced_destination.write_text("# raced\n", encoding="utf-8")
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", racing_read_bytes)
    installed_race, created_race = env._install_cliboaid_config()
    assert installed_race == raced_destination
    assert created_race is False
    assert raced_destination.read_text(encoding="utf-8") == "# raced\n"


def test_install_cliboaid_config_preserves_dangling_symlink(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    destination = tmp_path / "home" / ".config" / "cliboaid" / "cliboaid.toml"
    destination.parent.mkdir(parents=True)
    target = tmp_path / "does-not-exist.toml"
    destination.symlink_to(target)
    installed, created = env._install_cliboaid_config()
    assert installed == destination and created is False
    assert destination.is_symlink()
    assert not target.exists()


def test_resource_lock_serializes_across_processes(tmp_path):
    key = f"test-lock:{tmp_path}"
    with env._resource_lock(key):
        lock_file = env._lock_path(key)
        code = (
            "import fcntl, os\n"
            f"fd = os.open({str(lock_file)!r}, os.O_RDWR)\n"
            "try:\n"
            "    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "    print('acquired')\n"
            "except BlockingIOError:\n"
            "    print('blocked')\n"
        )
        blocked = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        assert blocked.stdout.strip() == "blocked"
    after = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    assert after.stdout.strip() == "acquired"


def test_ensure_venv_preserves_preexisting_empty_dir_on_retry(tmp_path, monkeypatch):
    venv = tmp_path / "venv"
    venv.mkdir()
    commands = []
    rmtree_calls = []
    monkeypatch.setattr(
        env.shutil, "rmtree", lambda path, **_kwargs: rmtree_calls.append(path)
    )
    monkeypatch.setattr(env, "_python_version_tuple", lambda _python: (3, 12, 0))
    monkeypatch.setattr(env, "_bootstrap_pip", lambda _python: None)

    def fake_run(command, **_kwargs):
        commands.append(list(command))
        if "--without-pip" in command:
            bin_dir = venv / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            python = bin_dir / "python"
            python.write_text("#!/bin/sh\n", encoding="utf-8")
            python.chmod(0o755)
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    settings = env.Settings(venv=venv, create_venv=True)
    assert env._ensure_venv(settings) == venv / "bin" / "python"
    assert rmtree_calls == []
    assert any(
        "--without-pip" in command and "--clear" in command for command in commands
    )


def test_ensure_venv_cleans_newly_created_dir_on_retry(tmp_path, monkeypatch):
    venv = tmp_path / "new-venv"
    commands = []
    rmtree_calls = []
    monkeypatch.setattr(
        env.shutil, "rmtree", lambda path, **_kwargs: rmtree_calls.append(path)
    )
    monkeypatch.setattr(env, "_python_version_tuple", lambda _python: (3, 12, 0))
    monkeypatch.setattr(env, "_bootstrap_pip", lambda _python: None)

    def fake_run(command, **_kwargs):
        commands.append(list(command))
        if "--without-pip" in command:
            bin_dir = venv / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            python = bin_dir / "python"
            python.write_text("#!/bin/sh\n", encoding="utf-8")
            python.chmod(0o755)
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    settings = env.Settings(venv=venv, create_venv=True)
    assert env._ensure_venv(settings) == venv / "bin" / "python"
    assert rmtree_calls == [venv]
    assert not any("--clear" in command for command in commands)


def test_example_env_config_uses_portable_default_venv():
    data = tomllib.loads(
        (ROOT / "examples" / "cliboaid-guard-env.toml").read_text(encoding="utf-8")
    )
    assert data["venv"] == ".venv"


def test_launcher_subcommand_does_not_swallow_launch_argument(monkeypatch):
    captured = []
    monkeypatch.setattr(
        env, "_cmd_launch", lambda args: captured.append(list(args)) or 0
    )
    monkeypatch.setattr(sys, "argv", ["cliboaid_env.py", "_launch", "launch", "--dev-mode"])
    assert env.main() == 0
    assert captured == [["launch", "--dev-mode"]]


def test_extract_launch_args_handles_env_config_and_double_dash():
    assert env._extract_launch_args(
        ["--env-config", "/tmp/custom.toml", "--dev-mode"]
    ) == ("/tmp/custom.toml", ["--dev-mode"])
    assert env._extract_launch_args(
        ["--dev-mode", "--", "--env-config", "x"]
    ) == (None, ["--dev-mode", "--", "--env-config", "x"])
    assert env._extract_launch_args(["--env-config=/tmp/c", "x"]) == (
        "/tmp/c",
        ["x"],
    )
    with pytest.raises(env.CliError):
        env._extract_launch_args(["--env-config"])


def _make_fake_venv(tmp_path):
    venv = tmp_path / "fake-venv"
    (venv / "bin").mkdir(parents=True)
    real_python = Path(os.path.realpath(sys.executable))
    (venv / "bin" / "python").symlink_to(real_python)
    (venv / "pyvenv.cfg").write_text(
        f"home = {real_python.parent}\nversion = 3.13.0\n", encoding="utf-8"
    )
    return venv


def test_launch_missing_guard_module_logs_clear_error(tmp_path, monkeypatch, capsys):
    venv = _make_fake_venv(tmp_path)
    config = tmp_path / "env.toml"
    config.write_text(f'venv = "{venv}"\n', encoding="utf-8")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    code = env._cmd_launch(["--env-config", str(config), "--dev-mode"])
    assert code == 1
    err = capsys.readouterr().err
    assert "not installed" in err
    assert "Traceback" not in err
    log = tmp_path / "state" / "cliboaid-guard" / "launcher.log"
    assert log.is_file()
    assert "not installed" in log.read_text(encoding="utf-8")


def test_launch_rejects_untrusted_executable_without_executing(
    tmp_path, monkeypatch, capsys
):
    venv = tmp_path / "fake-venv"
    (venv / "bin").mkdir(parents=True)
    marker = tmp_path / "executed"
    python = venv / "bin" / "python"
    python.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    python.chmod(0o755)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\nversion = 3.13.0\n")
    config = tmp_path / "env.toml"
    config.write_text(f'venv = "{venv}"\n', encoding="utf-8")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    code = env._cmd_launch(["--env-config", str(config)])
    assert code == 1
    assert not marker.exists()
    err = capsys.readouterr().err
    assert "not usable" in err and "Traceback" not in err


def test_custom_config_hint_mentions_env_and_option(tmp_path, capsys):
    env._print_custom_config_hint(tmp_path / "custom.toml")
    output = capsys.readouterr().out
    assert "CLIBOAID_ENV_CONFIG=" in output
    assert "--env-config" in output
    env._print_custom_config_hint(env.DEFAULT_CONFIG)
    assert capsys.readouterr().out == ""


def test_desktop_exec_value_escapes_and_rejects_control_chars():
    value = env._desktop_exec_value('/tmp/a "b" $c `d` %e \\f')
    assert value.startswith('"') and value.endswith('"')
    assert '\\"' in value
    assert "%%e" in value
    assert "\n" not in value
    with pytest.raises(env.CliError, match="control characters"):
        env._desktop_exec_value("/tmp/a\nb")


def test_install_desktop_entry_rejects_newline_in_repo_path(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(env, "ROOT", tmp_path / "repo\nbad")
    with pytest.raises(env.CliError, match="control characters"):
        env._install_desktop_entry(env.Settings(venv=tmp_path / "v"))
    assert not (tmp_path / "data").exists()


def test_install_package_places_options_before_editable_spec(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        env, "_run_pip_install", lambda python, settings, args: calls.append(list(args))
    )
    python = tmp_path / "v" / "bin" / "python"
    repo = tmp_path / "repo"
    spec = f"{repo}[dev]"
    cases = [
        (
            {"editable": True, "no_deps": False, "pip_args": []},
            ["-e", spec],
        ),
        (
            {"editable": True, "no_deps": True, "pip_args": []},
            ["--no-deps", "-e", spec],
        ),
        (
            {
                "editable": False,
                "no_deps": False,
                "pip_args": ["--index-url", "https://pypi.example/simple"],
            },
            ["--index-url", "https://pypi.example/simple", spec],
        ),
        (
            {
                "editable": True,
                "no_deps": True,
                "pip_args": ["--index-url", "https://pypi.example/simple"],
            },
            [
                "--no-deps",
                "--index-url",
                "https://pypi.example/simple",
                "-e",
                spec,
            ],
        ),
    ]
    for kwargs, expected in cases:
        settings = env.Settings(venv=tmp_path / "v", **kwargs)
        env._install_package(python, settings, repo, ["dev"], "Test package")
        args = calls[-1]
        assert args == expected
        if "-e" in args:
            assert args.index("-e") == len(args) - 2


def test_cmd_install_pip_args_index_url_works_with_editable(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    config = tmp_path / "env.toml"
    config.write_text("", encoding="utf-8")
    monkeypatch.setattr(env, "_ensure_venv", lambda _settings: tmp_path / "python")
    monkeypatch.setattr(
        env, "_install_cliboaid_config", lambda: (tmp_path / "cliboaid.toml", True)
    )
    calls = []
    monkeypatch.setattr(
        env, "_run_pip_install", lambda python, settings, args: calls.append(list(args))
    )
    parser = env._build_parser()
    args = parser.parse_args(
        [
            "--config",
            str(config),
            "--venv",
            str(tmp_path / "venv"),
            "--pip-args",
            "--index-url https://pypi.example/simple",
            "--library-extras",
            "none",
        ]
    )
    assert env._cmd_install(args) == 0
    assert calls
    for package_args in calls:
        assert package_args[:3] == [
            "--index-url",
            "https://pypi.example/simple",
            "-e",
        ]
        assert len(package_args) == 4


def test_ensure_venv_cleans_new_dir_on_initial_timeout(tmp_path, monkeypatch):
    venv = tmp_path / "new-venv"
    monkeypatch.setattr(env, "_python_version_tuple", lambda _python: (3, 12, 0))

    def fake_run(command, **_kwargs):
        (venv / "bin").mkdir(parents=True, exist_ok=True)
        raise subprocess.TimeoutExpired(command, 600)

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    settings = env.Settings(venv=venv, create_venv=True)
    with pytest.raises(env.CliError, match="Could not run base Python"):
        env._ensure_venv(settings)
    assert not venv.exists()


def test_ensure_venv_cleans_new_dir_on_retry_failure(tmp_path, monkeypatch):
    venv = tmp_path / "new-venv"
    commands = []
    monkeypatch.setattr(env, "_python_version_tuple", lambda _python: (3, 12, 0))

    def fake_run(command, **_kwargs):
        commands.append(list(command))
        (venv / "partial").mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    settings = env.Settings(venv=venv, create_venv=True)
    with pytest.raises(env.CliError, match="Could not create a virtual environment"):
        env._ensure_venv(settings)
    assert len(commands) == 2
    assert not venv.exists()


def test_ensure_venv_cleans_new_dir_on_bootstrap_failure(tmp_path, monkeypatch):
    venv = tmp_path / "new-venv"
    monkeypatch.setattr(env, "_python_version_tuple", lambda _python: (3, 12, 0))

    def fake_run(command, **_kwargs):
        bin_dir = venv / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        python = bin_dir / "python"
        python.write_text("#!/bin/sh\n", encoding="utf-8")
        python.chmod(0o755)
        return SimpleNamespace(returncode=0)

    def failing_bootstrap(_python):
        raise env.CliError("pip bootstrap failed")

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    monkeypatch.setattr(env, "_bootstrap_pip", failing_bootstrap)
    settings = env.Settings(venv=venv, create_venv=True)
    with pytest.raises(env.CliError, match="pip bootstrap failed"):
        env._ensure_venv(settings)
    assert not venv.exists()


def test_ensure_venv_keeps_preexisting_dir_on_bootstrap_failure(tmp_path, monkeypatch):
    venv = tmp_path / "existing-empty"
    venv.mkdir()
    monkeypatch.setattr(env, "_python_version_tuple", lambda _python: (3, 12, 0))

    def fake_run(command, **_kwargs):
        bin_dir = venv / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        python = bin_dir / "python"
        python.write_text("#!/bin/sh\n", encoding="utf-8")
        python.chmod(0o755)
        return SimpleNamespace(returncode=0)

    def failing_bootstrap(_python):
        raise env.CliError("pip bootstrap failed")

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    monkeypatch.setattr(env, "_bootstrap_pip", failing_bootstrap)
    settings = env.Settings(venv=venv, create_venv=True)
    with pytest.raises(env.CliError, match="pip bootstrap failed"):
        env._ensure_venv(settings)
    assert venv.is_dir()


def test_ensure_venv_reports_iterdir_oserror_as_cli_error(tmp_path, monkeypatch):
    venv = tmp_path / "venv"
    venv.mkdir()
    original_iterdir = Path.iterdir

    def failing_iterdir(self):
        if self == venv:
            raise PermissionError("permission denied")
        return original_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", failing_iterdir)
    settings = env.Settings(venv=venv, create_venv=False)
    with pytest.raises(env.CliError, match="Could not inspect existing venv path"):
        env._ensure_venv(settings)


def test_invalid_tilde_base_python_rejected(tmp_path):
    with pytest.raises(env.CliError, match="Invalid base Python path"):
        env._load_settings(
            str(tmp_path / "env.toml"),
            {
                "_allow_missing_config": True,
                "base_python": "~definitely_no_such_user_xyz/python3",
            },
        )


def test_probe_does_not_execute_site_pth_hooks_and_reads_static_metadata(tmp_path):
    venv = _make_fake_venv(tmp_path)
    site_packages = (
        venv
        / "lib"
        / f"python{sys.version_info[0]}.{sys.version_info[1]}"
        / "site-packages"
    )
    site_packages.mkdir(parents=True)
    marker = tmp_path / "pth-executed"
    payload = f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')"
    (site_packages / "evil.pth").write_text(payload + "\n", encoding="utf-8")
    (site_packages / "sitecustomize.py").write_text(payload + "\n", encoding="utf-8")
    for name, version in (("cliboaid", "9.9.9"), ("cliboaid_guard", "8.8.8")):
        dist_info = site_packages / f"{name}-{version}.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\n"
            f"Version: {version}\n\n",
            encoding="utf-8",
        )
    probe = env._probe_venv_python(venv)
    assert probe is not None
    assert not marker.exists()
    assert probe["cliboaid"] == "9.9.9"
    assert probe["cliboaid-guard"] == "8.8.8"


def test_example_env_config_documents_full_extras_and_revision_hint():
    text = (ROOT / "examples" / "cliboaid-guard-env.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    assert data["venv"] == ".venv"
    assert "openrouter_decisions" in text
    assert "huggingface-hub" in text
    assert '"download"' in text and '"parity"' in text
    assert "bootstrap still resolves" in text
    assert "--revision <commit>" in text


def test_installer_output_model_download_hint_requires_revision(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(env, "_ensure_venv", lambda _settings: tmp_path / "python")
    monkeypatch.setattr(env, "_install_package", lambda *args, **_kwargs: None)
    monkeypatch.setattr(
        env, "_install_cliboaid_config", lambda: (tmp_path / "cliboaid.toml", True)
    )
    parser = env._build_parser()
    args = parser.parse_args(
        [
            "--config",
            str(tmp_path / "env.toml"),
            "--venv",
            str(tmp_path / "venv"),
            "--save",
        ]
    )
    assert env._cmd_install(args) == 0
    output = capsys.readouterr().out
    assert "scripts/download_model.py --revision <commit>" in output
