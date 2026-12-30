#!/usr/bin/env python3
"""Configure, inspect, install, and launch the Cliboaid dev environment.

This helper is run by the repository's system Python before the project
virtual environment exists. It intentionally uses only the standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    print(
        "Error: Python 3.11+ is required to run the Cliboaid environment helper.",
        file=sys.stderr,
    )
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / ".cliboaid-env.toml"
GUARD_DIR = ROOT / "apps" / "cliboaid-guard"
CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
EXTRA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

DEFAULT_VENV = "/media/user/LocalStorage/ai/tools/venv"
MIN_PYTHON = (3, 12)

DEFAULTS: dict[str, Any] = {
    "venv": DEFAULT_VENV,
    "base_python": "python3",
    # Minimal install by default: no local-model dependencies (torch,
    # transformers, safetensors, ...). Add "pytorch" only for the local PyTorch
    # decision backend; remote providers and local llama.cpp need no extra.
    "library_extras": [],
    "guard_extras": [],
    # Never create another environment implicitly; use the configured one.
    "create_venv": False,
    "editable": True,
    "cpu_torch": False,
    "install_desktop": False,
    "install_library": True,
    "install_guard": True,
    "no_deps": False,
    "pip_args": [],
}

ENV_VARS: dict[str, str] = {
    "venv": "CLIBOAID_VENV",
    "base_python": "CLIBOAID_BASE_PYTHON",
    "library_extras": "CLIBOAID_LIBRARY_EXTRAS",
    "guard_extras": "CLIBOAID_GUARD_EXTRAS",
    "create_venv": "CLIBOAID_CREATE_VENV",
    "editable": "CLIBOAID_EDITABLE",
    "cpu_torch": "CLIBOAID_CPU_TORCH",
    "install_desktop": "CLIBOAID_DESKTOP",
    "install_library": "CLIBOAID_INSTALL_LIBRARY",
    "install_guard": "CLIBOAID_INSTALL_GUARD",
    "no_deps": "CLIBOAID_NO_DEPS",
    "pip_args": "CLIBOAID_PIP_ARGS",
}


class CliError(Exception):
    pass


@dataclass
class Settings:
    venv: Path
    base_python: str = "python3"
    library_extras: list[str] = field(default_factory=list)
    guard_extras: list[str] = field(default_factory=list)
    create_venv: bool = False
    editable: bool = True
    cpu_torch: bool = False
    install_desktop: bool = False
    install_library: bool = True
    install_guard: bool = True
    no_deps: bool = False
    pip_args: list[str] = field(default_factory=list)


def _parse_extras(value: Any, name: str) -> list[str]:
    if isinstance(value, str):
        parts: Sequence[Any] = value.split(",")
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        parts = value
    else:
        raise CliError(f"{name} must be a list of strings or a comma-separated string.")
    result: list[str] = []
    for part in parts:
        item = str(part).strip()
        if not item or item.lower() == "none":
            continue
        if not EXTRA_RE.fullmatch(item):
            raise CliError(f"Invalid extra name for {name}: {item!r}")
        if item not in result:
            result.append(item)
    return result


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise CliError(f"{name} must be a boolean (true/false).")


def _parse_pip_args(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            return shlex.split(value)
        except ValueError as exc:
            raise CliError(f"Invalid shell quoting in {name}: {exc}") from None
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise CliError(f"{name} must be a list of strings or a shell-style string.")


def _resolve_venv(raw: Any, base_dir: Path, source: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise CliError("venv must be a non-empty path (or 'current' for $VIRTUAL_ENV).")
    text = raw.strip()
    if text == "current":
        active = os.environ.get("VIRTUAL_ENV")
        if not active:
            raise CliError(
                "venv='current' was requested, but VIRTUAL_ENV is not set. "
                "Activate your virtual environment first."
            )
        text = active
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _config_path(cli_config: str | None) -> tuple[Path, bool]:
    raw = cli_config or os.environ.get("CLIBOAID_ENV_CONFIG")
    if raw:
        try:
            return Path(raw).expanduser().resolve(), True
        except (RuntimeError, OSError) as exc:
            raise CliError(f"Invalid config path {raw!r}: {exc}") from None
    return DEFAULT_CONFIG, False


def _load_settings(
    cli_config: str | None, cli_overrides: dict[str, Any] | None
) -> tuple[Settings, Path, bool]:
    config_path, explicit = _config_path(cli_config)
    if explicit and not config_path.exists() and not (cli_overrides or {}).get("_allow_missing_config"):
        raise CliError(f"Config file not found: {config_path}")

    values: dict[str, Any] = {
        key: list(value) if isinstance(value, list) else value
        for key, value in DEFAULTS.items()
    }
    sources: dict[str, str] = {key: "default" for key in values}

    if config_path.exists():
        if not config_path.is_file():
            raise CliError(f"Config path is not a file: {config_path}")
        try:
            with config_path.open("rb") as handle:
                data = tomllib.load(handle)
        except tomllib.TOMLDecodeError as exc:
            raise CliError(f"Invalid TOML in {config_path}: {exc}") from None
        except OSError as exc:
            raise CliError(f"Could not read config file {config_path}: {exc}") from None
        unknown = sorted(set(data) - set(DEFAULTS))
        if unknown:
            raise CliError(
                f"Unknown config key(s) in {config_path}: {', '.join(unknown)}"
            )
        for key, value in data.items():
            values[key] = value
            sources[key] = "config"

    for key, env_name in ENV_VARS.items():
        if env_name in os.environ:
            values[key] = os.environ[env_name]
            sources[key] = "environment"

    overrides = dict(cli_overrides or {})
    overrides.pop("_allow_missing_config", None)
    for key, value in overrides.items():
        if value is not None:
            values[key] = value
            sources[key] = "cli"

    try:
        # Default and config-file relative paths are relative to the repo root.
        # Explicit CLI/environment paths are relative to the caller's cwd.
        venv_base = Path.cwd() if sources["venv"] in {"cli", "environment"} else ROOT
        venv = _resolve_venv(values["venv"], venv_base, sources["venv"])
        base_python = values["base_python"]
        if not isinstance(base_python, str) or not base_python.strip():
            raise CliError("base_python/python must be a non-empty command or path.")
        library_extras = _parse_extras(values["library_extras"], "library_extras")
        guard_extras = _parse_extras(values["guard_extras"], "guard_extras")
        settings = Settings(
            venv=venv,
            base_python=base_python.strip(),
            library_extras=library_extras,
            guard_extras=guard_extras,
            create_venv=_parse_bool(values["create_venv"], "create_venv"),
            editable=_parse_bool(values["editable"], "editable"),
            cpu_torch=_parse_bool(values["cpu_torch"], "cpu_torch"),
            install_desktop=_parse_bool(values["install_desktop"], "install_desktop"),
            install_library=_parse_bool(values["install_library"], "install_library"),
            install_guard=_parse_bool(values["install_guard"], "install_guard"),
            no_deps=_parse_bool(values["no_deps"], "no_deps"),
            pip_args=_parse_pip_args(values["pip_args"], "pip_args"),
        )
    except CliError as exc:
        raise CliError(f"{exc} (config file: {config_path})") from None
    except (RuntimeError, OSError) as exc:
        raise CliError(f"{exc} (config file: {config_path})") from None
    return settings, config_path, explicit


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_list(values: Sequence[str]) -> str:
    return "[" + ", ".join(_toml_string(item) for item in values) + "]"


def _saved_venv_path(venv: Path) -> str:
    try:
        return venv.relative_to(ROOT).as_posix()
    except ValueError:
        try:
            relative = os.path.relpath(venv, ROOT)
        except ValueError:
            return str(venv)
        if relative == "." or relative.startswith(".." + os.sep) or relative == "..":
            return str(venv)
        return Path(relative).as_posix()


def _save_settings(settings: Settings, config_path: Path) -> None:
    lines = [
        "# Cliboaid Guard local environment settings.",
        "# Generated by ./install.sh; edit or override with CLI flags/env vars.",
        "# Minimal install: library_extras is empty (no local-model dependencies).",
        '# For the local PyTorch decision model add "pytorch" (and optionally',
        '# "quantization"), e.g. run: ./install.sh --library-extras pytorch',
        f"venv = {_toml_string(_saved_venv_path(settings.venv))}",
        f"base_python = {_toml_string(settings.base_python)}",
        f"library_extras = {_toml_list(settings.library_extras)}",
        f"guard_extras = {_toml_list(settings.guard_extras)}",
        f"create_venv = {'true' if settings.create_venv else 'false'}",
        f"editable = {'true' if settings.editable else 'false'}",
        f"cpu_torch = {'true' if settings.cpu_torch else 'false'}",
        f"install_desktop = {'true' if settings.install_desktop else 'false'}",
        f"install_library = {'true' if settings.install_library else 'false'}",
        f"install_guard = {'true' if settings.install_guard else 'false'}",
        f"no_deps = {'true' if settings.no_deps else 'false'}",
        f"pip_args = {_toml_list(settings.pip_args)}",
    ]
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=".cliboaid-env-", suffix=".tmp", dir=str(config_path.parent)
        )
    except OSError as exc:
        raise CliError(f"Could not save configuration to {config_path}: {exc}") from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        os.replace(temp_name, config_path)
    except Exception as exc:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        if isinstance(exc, CliError):
            raise
        raise CliError(f"Could not save configuration to {config_path}: {exc}") from None


def _venv_python(settings: Settings) -> Path:
    return settings.venv / "bin" / "python"


def _has_executable_python(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _capture_version(python: Path) -> str | None:
    try:
        result = subprocess.run(
            [str(python), "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _python_version_tuple(python: str | Path) -> tuple[int, int, int] | None:
    version = _capture_version(Path(python))
    if not version:
        return None
    parts = version.split(".")
    try:
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    except (IndexError, ValueError):
        return None


def _normalize_base_python(raw: str) -> str:
    if raw.startswith("~") or os.sep in raw:
        try:
            return str(Path(raw).expanduser())
        except (RuntimeError, OSError) as exc:
            raise CliError(f"Invalid base Python path {raw!r}: {exc}") from None
    return raw


def _installed_versions(python: Path) -> dict[str, str | None]:
    script = (
        "import importlib.metadata as m, json\n"
        "found = {}\n"
        "for name in ('cliboaid', 'cliboaid-guard'):\n"
        "    try:\n"
        "        found[name] = m.version(name)\n"
        "    except Exception:\n"
        "        found[name] = None\n"
        "print(json.dumps(found))\n"
    )
    try:
        result = subprocess.run(
            [str(python), "-c", script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return {"cliboaid": None, "cliboaid-guard": None}
    if result.returncode != 0:
        return {"cliboaid": None, "cliboaid-guard": None}
    try:
        data = json.loads(result.stdout)
    except Exception:
        return {"cliboaid": None, "cliboaid-guard": None}
    return {
        "cliboaid": data.get("cliboaid"),
        "cliboaid-guard": data.get("cliboaid-guard"),
    }


def _show_settings(settings: Settings, config_path: Path) -> None:
    python = _venv_python(settings)
    print(f"Repository:        {ROOT}")
    print(f"Config file:       {config_path}" + ("" if config_path.exists() else " (not created)"))
    if _has_executable_python(python):
        version = _capture_version(python)
        print(f"Virtual env:       {settings.venv} (exists, Python {version or 'unknown'})")
        versions = _installed_versions(python)
        print("Installed packages:")
        print(f"  cliboaid:        {versions.get('cliboaid') or 'not installed'}")
        print(f"  cliboaid-guard:  {versions.get('cliboaid-guard') or 'not installed'}")
    elif settings.venv.exists():
        print(f"Virtual env:       {settings.venv} (exists, but has no bin/python)")
    else:
        print(f"Virtual env:       {settings.venv} (missing)")
    print(f"Base Python:       {settings.base_python} (used only when creating a new venv)")
    print(f"Create if missing: {'yes' if settings.create_venv else 'no'}")
    extras_lib = ", ".join(settings.library_extras) or "none"
    extras_guard = ", ".join(settings.guard_extras) or "none"
    print(f"Install library:   {'yes' if settings.install_library else 'no'} (extras: {extras_lib})")
    print(f"Install Guard:     {'yes' if settings.install_guard else 'no'} (extras: {extras_guard})")
    print(f"Editable install:  {'yes' if settings.editable else 'no'}")
    print(f"Install deps:      {'no (--no-deps)' if settings.no_deps else 'yes'}")
    print(f"CPU PyTorch:       {'yes' if settings.cpu_torch else 'no'}")
    print(f"Desktop entry:     {'yes' if settings.install_desktop else 'no'}")
    print("Pip arguments:     " + (shlex.join(settings.pip_args) if settings.pip_args else "(none)"))
    active_env = [
        f"{ENV_VARS[key]}={os.environ[ENV_VARS[key]]}"
        for key in ENV_VARS
        if ENV_VARS[key] in os.environ
    ]
    print("Env overrides:     " + (", ".join(active_env) if active_env else "(none)"))
    print(f"Launcher:          {ROOT / 'cliboaid-guard'}")


def _pip_works(python: Path) -> bool:
    result = subprocess.run(
        [str(python), "-m", "pip", "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def _bootstrap_pip(python: Path) -> None:
    if _pip_works(python):
        return
    print(f"Bootstrapping pip in {python.parent.parent} ...")
    result = subprocess.run(
        [str(python), "-c", "import ensurepip; ensurepip.bootstrap()"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode == 0 and _pip_works(python):
        return
    print("Downloading pip bootstrap script (get-pip.py) ...")
    try:
        with tempfile.TemporaryDirectory(prefix="cliboaid-get-pip-") as temp_dir:
            destination = Path(temp_dir) / "get-pip.py"
            urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", destination)
            subprocess.run([str(python), str(destination)], check=True)
    except Exception as exc:
        raise CliError(
            f"Could not bootstrap pip in {python.parent.parent}: {exc}"
        ) from None
    if not _pip_works(python):
        raise CliError(f"pip is still unavailable in {python.parent.parent} after bootstrapping.")


def _ensure_venv(settings: Settings) -> Path:
    python = _venv_python(settings)
    if _has_executable_python(python):
        version = _python_version_tuple(python)
        if version is None:
            raise CliError(f"Could not run Python in the existing virtual environment: {python}")
        if version < MIN_PYTHON:
            found = ".".join(map(str, version))
            raise CliError(
                f"Existing virtual environment {settings.venv} uses Python {found}; "
                f"Cliboaid requires Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer."
            )
        print(f"Using existing virtual environment: {settings.venv}")
        _bootstrap_pip(python)
        return python
    if settings.venv.exists():
        if not settings.venv.is_dir():
            raise CliError(f"Venv path exists but is not a directory: {settings.venv}")
        if any(settings.venv.iterdir()):
            raise CliError(
                f"{settings.venv} exists but is not a virtual environment "
                "(no bin/python found). Point --venv at a valid venv or remove it."
            )
    if not settings.create_venv:
        raise CliError(
            f"Virtual environment not found at {settings.venv}, and creating it is "
            "disabled by default. Point at an existing venv or pass --create-venv "
            "(or set create_venv = true)."
        )
    base_python = _normalize_base_python(settings.base_python)
    base_version = _python_version_tuple(base_python)
    if base_version is None:
        raise CliError(f"Could not run base Python: {settings.base_python}")
    if base_version < MIN_PYTHON:
        found = ".".join(map(str, base_version))
        raise CliError(
            f"Base Python {settings.base_python} is Python {found}; "
            f"Cliboaid requires Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer."
        )
    print(f"Creating virtual environment: {settings.venv}")
    try:
        result = subprocess.run(
            [base_python, "-m", "venv", str(settings.venv)],
            check=False,
        )
    except OSError as exc:
        raise CliError(f"Could not run base Python {settings.base_python}: {exc}") from None
    if result.returncode != 0 or not _has_executable_python(python):
        print("Standard venv creation failed; retrying without pip (ensurepip unavailable) ...")
        shutil.rmtree(settings.venv, ignore_errors=True)
        try:
            retry = subprocess.run(
                [base_python, "-m", "venv", "--without-pip", str(settings.venv)],
                check=False,
            )
        except OSError as exc:
            raise CliError(
                f"Could not run base Python {settings.base_python}: {exc}"
            ) from None
        if retry.returncode != 0 or not _has_executable_python(python):
            raise CliError(
                f"Could not create a virtual environment at {settings.venv} "
                f"using {settings.base_python!r}."
            )
    _bootstrap_pip(python)
    return python


def _package_spec(path: Path, extras: Sequence[str]) -> str:
    spec = str(path)
    if extras:
        spec += "[" + ",".join(extras) + "]"
    return spec


def _run_pip_install(python: Path, settings: Settings, args: Sequence[str]) -> None:
    command = [str(python), "-m", "pip", "install", *args]
    print("  $ " + shlex.join(command))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise CliError(f"pip install failed with exit code {result.returncode}.")


def _torch_present(python: Path) -> bool:
    result = subprocess.run(
        [
            str(python),
            "-c",
            "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def _install_cpu_torch(python: Path, settings: Settings) -> None:
    if _torch_present(python):
        print("PyTorch is already installed in this environment; skipping CPU preinstall.")
        return
    print("Installing CPU-only PyTorch ...")
    args: list[str] = []
    if settings.no_deps:
        args.append("--no-deps")
    args.extend(settings.pip_args)
    args.extend(["torch", "torchvision", "--index-url", CPU_TORCH_INDEX])
    _run_pip_install(python, settings, args)


def _install_package(python: Path, settings: Settings, path: Path, extras: Sequence[str], label: str) -> None:
    extras_text = ", ".join(extras) or "none"
    print(f"Installing {label} (extras: {extras_text}) ...")
    args: list[str] = []
    if settings.editable:
        args.append("-e")
    if settings.no_deps:
        args.append("--no-deps")
    args.extend(settings.pip_args)
    args.append(_package_spec(path, extras))
    _run_pip_install(python, settings, args)


def _install_desktop_entry(settings: Settings) -> Path:
    data_home = Path(
        os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")
    ).expanduser()
    apps_dir = data_home / "applications"
    icon_dir = data_home / "icons" / "hicolor" / "scalable" / "apps"
    apps_dir.mkdir(parents=True, exist_ok=True)
    icon_dir.mkdir(parents=True, exist_ok=True)

    launcher = str(ROOT / "cliboaid-guard")
    quoted = (
        launcher.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("`", "\\`")
        .replace("$", "\\$")
        .replace("%", "%%")
    )
    exec_value = f'"{quoted}"'
    packaging = GUARD_DIR / "packaging"
    template = (packaging / "cliboaid-guard.desktop").read_text(encoding="utf-8")
    lines: list[str] = []
    for line in template.splitlines():
        if line.startswith("Exec="):
            line = f"Exec={exec_value}"
        lines.append(line)
    desktop_path = apps_dir / "cliboaid-guard.desktop"
    desktop_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (icon_dir / "cliboaid-guard.svg").write_bytes(
        (packaging / "cliboaid-guard.svg").read_bytes()
    )
    print(f"Installed application-menu entry: {desktop_path}")
    if shutil.which("update-desktop-database"):
        subprocess.run(
            ["update-desktop-database", str(apps_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    return desktop_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="./install.sh",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Install and configure Cliboaid + Cliboaid Guard in a user-selected "
            "virtual environment. Existing environments are reused; nothing is "
            "removed or recreated automatically."
        ),
        epilog=(
            "Precedence: CLI flags > environment variables > config file > defaults.\n"
            "Default config file: .cliboaid-env.toml at the repository root\n"
            "  (override with --config PATH or CLIBOAID_ENV_CONFIG).\n"
            "Environment variables: CLIBOAID_VENV, CLIBOAID_BASE_PYTHON,\n"
            "  CLIBOAID_LIBRARY_EXTRAS, CLIBOAID_GUARD_EXTRAS, CLIBOAID_CREATE_VENV,\n"
            "  CLIBOAID_EDITABLE, CLIBOAID_CPU_TORCH, CLIBOAID_DESKTOP,\n"
            "  CLIBOAID_INSTALL_LIBRARY, CLIBOAID_INSTALL_GUARD, CLIBOAID_NO_DEPS,\n"
            "  CLIBOAID_PIP_ARGS.\n"
            "\n"
            "Examples:\n"
            "  ./install.sh --gui              (browser GUI; works before installing)\n"
            "  ./install.sh\n"
            "  ./install.sh --venv ~/.venvs/cliboaid\n"
            "  ./install.sh --venv ~/.venvs/cliboaid --create-venv\n"
            "  ./install.sh --venv ~/.venvs/cliboaid --save --show-config\n"
            "  ./install.sh --show-config\n"
            "  ./install.sh --with-tests\n"
            "  ./install.sh --pip-args \"--index-url https://pypi.example/simple\"\n"
            "  ./install.sh --library-extras pytorch   # optional local PyTorch model deps\n"
            "  ./install.sh --no-library --no-deps --guard\n"
            "  ./install.sh --desktop\n"
            "  ./install.sh --cpu\n"
        ),
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="Config file (default: .cliboaid-env.toml; env: CLIBOAID_ENV_CONFIG)",
    )
    parser.add_argument(
        "--venv",
        metavar="PATH",
        help="Virtual environment directory, or 'current' for the active $VIRTUAL_ENV",
    )
    parser.add_argument(
        "--python",
        metavar="PATH",
        dest="base_python",
        help="Python interpreter used only when creating a new venv (default: python3)",
    )
    parser.add_argument(
        "--library-extras",
        metavar="LIST",
        help=(
            "Comma-separated extras for cliboaid (default: none/minimal). "
            "Use 'pytorch' for the optional local PyTorch decision model "
            "(+ 'quantization' for int8)"
        ),
    )
    parser.add_argument(
        "--guard-extras",
        metavar="LIST",
        help="Comma-separated extras for cliboaid-guard (default: none; 'dev' for tests)",
    )
    parser.add_argument(
        "--with-tests",
        action="store_true",
        help="Add the 'dev' extra to both packages for this run",
    )
    parser.add_argument(
        "--pip-args",
        metavar="ARGS",
        help="Extra arguments for pip install, shell-quoted (replaces configured pip_args)",
    )
    parser.add_argument(
        "--deps",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Install package dependencies (default: yes; --no-deps skips them)",
    )
    parser.add_argument(
        "--cpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Install CPU-only PyTorch first when PyTorch is missing from the venv "
            "(only relevant with the optional 'pytorch' extra)"
        ),
    )
    parser.add_argument(
        "--desktop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Install/update the per-user application-menu entry and icon",
    )
    parser.add_argument(
        "--editable",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Install local packages in editable mode (default: yes)",
    )
    parser.add_argument(
        "--create-venv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Create the venv if missing (default: no; --create-venv allows it)",
    )
    parser.add_argument(
        "--library",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Install/update the Cliboaid library package (default: yes)",
    )
    parser.add_argument(
        "--guard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Install/update the Cliboaid Guard application package (default: yes)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save effective settings to the config file",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Show effective settings and venv/package status, then exit without installing",
    )
    return parser


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {
        "venv": args.venv,
        "base_python": args.base_python,
        "library_extras": args.library_extras,
        "guard_extras": args.guard_extras,
        "pip_args": args.pip_args,
        "create_venv": args.create_venv,
        "editable": args.editable,
        "cpu_torch": args.cpu,
        "install_desktop": args.desktop,
        "install_library": args.library,
        "install_guard": args.guard,
    }
    if args.deps is not None:
        overrides["no_deps"] = not args.deps
    else:
        overrides["no_deps"] = None
    return overrides


def _cmd_install(args: argparse.Namespace) -> int:
    cli = _cli_overrides(args)
    if args.save:
        cli["_allow_missing_config"] = True
    settings, config_path, _explicit = _load_settings(args.config, cli)
    if args.save:
        _save_settings(settings, config_path)
        print(f"Saved configuration: {config_path}")
    if args.with_tests:
        if "dev" not in settings.library_extras:
            settings.library_extras.append("dev")
        if "dev" not in settings.guard_extras:
            settings.guard_extras.append("dev")
    if args.show_config:
        _show_settings(settings, config_path)
        return 0

    if not settings.install_library and not settings.install_guard:
        print("Skipping virtual environment setup (no package installs selected).")
        print("Skipping Cliboaid library install (configured).")
        print("Skipping Cliboaid Guard install (configured).")
        python = None
    else:
        python = _ensure_venv(settings)
        if settings.cpu_torch:
            _install_cpu_torch(python, settings)
        if settings.install_library:
            _install_package(
                python,
                settings,
                ROOT,
                settings.library_extras,
                "Cliboaid library",
            )
        else:
            print("Skipping Cliboaid library install (configured).")
        if settings.install_guard:
            _install_package(
                python,
                settings,
                GUARD_DIR,
                settings.guard_extras,
                "Cliboaid Guard",
            )
        else:
            print("Skipping Cliboaid Guard install (configured).")
    if settings.install_desktop:
        _install_desktop_entry(settings)

    print()
    print("Ready.")
    print(f"Configured venv: {settings.venv}")
    print(f"Config file:     {config_path}")
    print("Start Cliboaid Guard:")
    print(f"  {ROOT / 'cliboaid-guard'}              # normal mode (configure Cliboaid models first)")
    print(f"  {ROOT / 'cliboaid-guard'} --dev-mode   # workflow demo without models")
    if "pytorch" not in settings.library_extras:
        print("Optional local PyTorch decision model: install its extra dependencies with")
        print(f"  {ROOT / 'install.sh'} --library-extras pytorch")
        print("and download the model files separately with scripts/download_model.py.")
    print("Wayland note: clipboard monitoring needs wl-clipboard >= 2.3.0; X11 needs no extra tools.")
    return 0


def _cmd_launch(args: list[str]) -> int:
    try:
        settings, config_path, _explicit = _load_settings(None, {})
    except CliError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    python = _venv_python(settings)
    if not _has_executable_python(python):
        print(
            f"Cliboaid Guard virtual environment not found: {settings.venv}",
            file=sys.stderr,
        )
        print(
            f"Run {ROOT / 'install.sh'} (or configure a venv with "
            f"{ROOT / 'install.sh'} --venv PATH --save).",
            file=sys.stderr,
        )
        return 1
    try:
        os.execv(str(python), [str(python), "-m", "cliboaid_guard", *args])
    except OSError as exc:
        print(f"Error: could not start Cliboaid Guard: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(line_buffering=True)
            except Exception:
                pass
    argv = sys.argv[1:]
    if argv and argv[0] == "launch":
        return _cmd_launch(argv[1:])
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _cmd_install(args)
    except CliError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        raise SystemExit(0)
