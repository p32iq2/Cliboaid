#!/usr/bin/env python3
"""Configure, inspect, install, and launch the Cliboaid dev environment.

This helper is run by the repository's system Python before the project
virtual environment exists. It intentionally uses only the standard library.
"""

from __future__ import annotations

import sys

MIN_PYTHON = (3, 12)
if sys.version_info[:2] < MIN_PYTHON:
    _found = ".".join(str(part) for part in sys.version_info[:3])
    print(
        f"Error: Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required to run the "
        f"Cliboaid setup/install helpers (found Python {_found}).\n"
        "Install Python 3.12 or newer and rerun, or point PYTHON at a Python 3.12+ "
        "interpreter (for example: PYTHON=/usr/bin/python3.12 ./install.sh).",
        file=sys.stderr,
    )
    raise SystemExit(2)

import argparse
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import tomllib

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / ".cliboaid-env.toml"
GUARD_DIR = ROOT / "apps" / "cliboaid-guard"
EXAMPLE_CLIBOAID_CONFIG = ROOT / "examples" / "cliboaid.toml"
CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
# Keep the CPU wheel pins aligned with pyproject.toml's "pytorch" extra
# (torch>=2.13 and the matching torchvision release).
CPU_TORCH_VERSION = "2.13.0"
CPU_TORCHVISION_VERSION = "0.28.0"
CPU_TORCH_SPECS = (
    f"torch=={CPU_TORCH_VERSION}",
    f"torchvision=={CPU_TORCHVISION_VERSION}",
)
EXTRA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Portable repository-relative default (ignored by git); users can override
# with --venv, CLIBOAID_VENV, or .cliboaid-env.toml.
DEFAULT_VENV = ".venv"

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


_URL_CRED_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/\s@]+)@")
_SECRET_OPTION_RE = re.compile(
    r"(--(?:password|passwd|pass|token|api-key|apikey|secret|auth|client-cert)(?:=|\s+))(\S+)",
    re.IGNORECASE,
)
_URL_QUERY_SECRET_RE = re.compile(
    r"([?&](?:token|access_token|api_key|apikey|key|password|secret)=)[^&\s'\"]+",
    re.IGNORECASE,
)
_SENSITIVE_ENV_NAME_RE = re.compile(
    r"(?:TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|CREDENTIAL|AUTH)", re.IGNORECASE
)
REDACTED = "***"


def _redact_text(value: str) -> str:
    """Mask URL credentials and secret-looking option values in text."""
    text = _URL_CRED_RE.sub(rf"\1{REDACTED}@", value)
    text = _URL_QUERY_SECRET_RE.sub(rf"\1{REDACTED}", text)
    text = _SECRET_OPTION_RE.sub(rf"\1{REDACTED}", text)
    return text


def _redact_env_value(name: str, value: str) -> str:
    if _SENSITIVE_ENV_NAME_RE.search(name):
        return REDACTED
    return _redact_text(value)


def _redact_pip_args(pip_args: Sequence[str]) -> str:
    if not pip_args:
        return ""
    return _redact_text(shlex.join(pip_args))


_LOCK_TLS = threading.local()
_FALLBACK_MUTEX = threading.Lock()
_FALLBACK_LOCKS: dict[str, threading.RLock] = {}


def _lock_directory() -> Path:
    raw = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    try:
        base = Path(raw).expanduser() if raw else Path(tempfile.gettempdir())
        uid = os.getuid() if hasattr(os, "getuid") else 0
        lock_dir = base / f"cliboaid-{uid}"
        lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = lock_dir.lstat()
        if not stat.S_ISDIR(info.st_mode) or (
            hasattr(os, "getuid") and info.st_uid != os.getuid()
        ):
            raise CliError(f"Unsafe lock directory: {lock_dir}")
        try:
            os.chmod(lock_dir, 0o700)
        except OSError:
            pass
        return lock_dir
    except CliError:
        raise
    except (OSError, RuntimeError) as exc:
        raise CliError(f"Could not prepare lock directory: {exc}") from None


def _lock_path(key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:32]
    return _lock_directory() / f"{digest}.lock"


@contextlib.contextmanager
def _resource_lock(key: str) -> Iterator[None]:
    """Inter-process advisory lock (reentrant within the same thread)."""
    held: dict[str, int] | None = getattr(_LOCK_TLS, "held", None)
    if held is None:
        held = {}
        _LOCK_TLS.held = held
    if key in held:
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
            if held[key] <= 0:
                del held[key]
        return

    if fcntl is None:  # pragma: no cover - non-POSIX fallback
        with _FALLBACK_MUTEX:
            fallback_lock = _FALLBACK_LOCKS.setdefault(key, threading.RLock())
        fallback_lock.acquire()
        held[key] = 1
        try:
            yield
        finally:
            del held[key]
            fallback_lock.release()
        return

    path = _lock_path(key)
    try:
        fd = os.open(
            path,
            os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
    except OSError as exc:
        raise CliError(f"Could not open lock file {path}: {exc}") from None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:
            raise CliError(f"Could not acquire lock {path}: {exc}") from None
        held[key] = 1
        try:
            yield
        finally:
            del held[key]
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        os.close(fd)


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
    try:
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = base_dir / path
        return path.resolve()
    except (RuntimeError, OSError) as exc:
        raise CliError(f"Invalid venv path {raw!r}: {exc}") from None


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
        except UnicodeDecodeError as exc:
            raise CliError(f"Invalid UTF-8 in config file {config_path}: {exc}") from None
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
        _normalize_base_python(base_python.strip())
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
    out = ['"']
    for char in value:
        code = ord(char)
        if char == '"':
            out.append('\\"')
        elif char == "\\":
            out.append("\\\\")
        elif char == "\b":
            out.append("\\b")
        elif char == "\t":
            out.append("\\t")
        elif char == "\n":
            out.append("\\n")
        elif char == "\f":
            out.append("\\f")
        elif char == "\r":
            out.append("\\r")
        elif 0xD800 <= code <= 0xDFFF:
            raise CliError(
                "Cannot write TOML: path/setting contains an invalid Unicode surrogate code point."
            )
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04X}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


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
    try:
        lines = [
            "# Cliboaid Guard local environment settings.",
            "# Generated by ./install.sh --save or ./setup-gui; saving again regenerates this file",
            "# (manual comments are not preserved). Precedence: CLI > environment > this file > defaults.",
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
        content = "\n".join(lines) + "\n"
    except CliError as exc:
        raise CliError(f"Could not save configuration to {config_path}: {exc}") from None
    try:
        with _resource_lock(f"config:{config_path}"):
            try:
                config_path.parent.mkdir(parents=True, exist_ok=True)
                fd, temp_name = tempfile.mkstemp(
                    prefix=".cliboaid-env-", suffix=".tmp", dir=str(config_path.parent)
                )
            except OSError as exc:
                raise CliError(
                    f"Could not save configuration to {config_path}: {exc}"
                ) from None
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(content)
                os.replace(temp_name, config_path)
            except Exception as exc:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
                if isinstance(exc, CliError):
                    raise
                raise CliError(
                    f"Could not save configuration to {config_path}: {exc}"
                ) from None
    except CliError:
        raise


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


def _parse_version_text(version: str | None) -> tuple[int, int, int] | None:
    if not version:
        return None
    parts = version.split(".")
    try:
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    except (IndexError, ValueError):
        return None


def _python_version_tuple(python: str | Path) -> tuple[int, int, int] | None:
    return _parse_version_text(_capture_version(Path(python)))


_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")


def _is_native_executable(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            magic = handle.read(4)
    except OSError:
        return False
    return magic == b"\x7fELF" or magic in {
        b"\xcf\xfa\xed\xfe",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xfe\xed\xfa\xce",
        b"\xca\xfe\xba\xbe",
    }


def _read_pyvenv_cfg(venv: Path) -> dict[str, str] | None:
    cfg_path = venv / "pyvenv.cfg"
    try:
        if cfg_path.is_symlink() or not cfg_path.is_file():
            return None
        if cfg_path.stat().st_size > 65536:
            return None
        text = cfg_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    data: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            data[key.strip().lower()] = value.strip()
    return data


def _venv_python_static_error(venv: Path) -> str | None:
    """Validate a candidate venv without executing its bin/python.

    Returns None when the layout and the symlinked/copied interpreter look
    trustworthy enough to probe; otherwise a short human-readable reason.
    """
    try:
        if not venv.exists():
            return "virtual environment path does not exist"
        if not venv.is_dir():
            return "virtual environment path is not a directory"
        cfg = _read_pyvenv_cfg(venv)
        if cfg is None:
            return "missing or invalid pyvenv.cfg"
        home_raw = cfg.get("home", "")
        if not home_raw or not os.path.isabs(home_raw):
            return "pyvenv.cfg has no valid home directory"
        home_dir = Path(home_raw)
        if not home_dir.is_dir():
            return "pyvenv.cfg home directory does not exist"
        python = venv / "bin" / "python"
        if not _has_executable_python(python):
            return "missing executable bin/python"
        try:
            resolved_python = python.resolve(strict=True)
        except (OSError, RuntimeError):
            return "bin/python is a broken symlink"
        if not _has_executable_python(resolved_python):
            return "bin/python is not executable"
        if not _is_native_executable(resolved_python):
            return "bin/python is not a native Python executable"
        if python.is_symlink():
            if not _PYTHON_BIN_RE.fullmatch(resolved_python.name):
                return "bin/python does not point to a Python interpreter"
            allowed_dirs = {home_dir.resolve()}
            allowed_files: set[Path] = set()
            exec_raw = cfg.get("executable", "")
            if exec_raw and os.path.isabs(exec_raw):
                exec_path = Path(exec_raw)
                allowed_dirs.add(exec_path.parent.resolve())
                try:
                    allowed_files.add(exec_path.resolve(strict=True))
                except (OSError, RuntimeError):
                    pass
            if resolved_python.parent not in allowed_dirs and resolved_python not in allowed_files:
                return "bin/python points outside the base Python declared in pyvenv.cfg"
        else:
            try:
                resolved_python.relative_to((venv / "bin").resolve())
            except ValueError:
                return "bin/python resolves outside the virtual environment"
        return None
    except (OSError, RuntimeError) as exc:
        return f"could not inspect virtual environment: {exc}"


_DIST_NAME_RE = re.compile(r"[-_.]+")


def _normalize_dist_name(name: str) -> str:
    return _DIST_NAME_RE.sub("-", name).lower()


def _venv_site_packages_dirs(venv: Path) -> list[Path]:
    candidates: list[Path] = []
    lib_dirs = [venv / "lib", venv / "lib64", venv / "Lib"]
    for lib_dir in lib_dirs:
        try:
            if not lib_dir.is_dir():
                continue
            entries = list(lib_dir.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue
            if entry.name.lower() == "site-packages":
                candidates.append(entry)
            elif entry.name.startswith("python"):
                site_packages = entry / "site-packages"
                try:
                    if site_packages.is_dir():
                        candidates.append(site_packages)
                except OSError:
                    continue
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            key = os.path.realpath(str(candidate))
        except OSError:
            key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _read_dist_metadata(path: Path) -> dict[str, str] | None:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1_048_576:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    text = raw.decode("utf-8", errors="replace")
    headers: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            break
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        headers.setdefault(key.strip().lower(), value.strip())
    return headers


def _installed_versions_static(venv: Path) -> dict[str, str | None]:
    """Read installed package versions from dist-info without executing code."""
    found: dict[str, str | None] = {"cliboaid": None, "cliboaid-guard": None}
    for site_packages in _venv_site_packages_dirs(venv):
        try:
            entries = list(site_packages.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.name.endswith(".dist-info"):
                continue
            try:
                if entry.is_symlink() or not entry.is_dir():
                    continue
            except OSError:
                continue
            headers = _read_dist_metadata(entry / "METADATA")
            if not headers:
                continue
            name = headers.get("name")
            version = headers.get("version")
            if not name or not version:
                continue
            normalized = _normalize_dist_name(name)
            if normalized in found and found[normalized] is None:
                found[normalized] = version
    return found


def _probe_venv_python(
    venv: Path, python: Path | None = None
) -> dict[str, Any] | None:
    """Execute a statically validated venv Python and verify its identity.

    Runs Python with ``-I -S`` so candidate ``site.py``, ``sitecustomize``,
    and ``.pth`` hooks are never executed during status checks. Package
    versions are read from site-packages dist-info metadata instead.

    The native interpreter binary itself is still executed for the identity
    probe; static validation is not a sandbox for a crafted executable.
    """
    if _venv_python_static_error(venv) is not None:
        return None
    executable = python or (venv / "bin" / "python")
    script = (
        "import json, sys\n"
        "print(json.dumps({\n"
        "    'version': '.'.join(map(str, sys.version_info[:3])),\n"
        "    'prefix': sys.prefix,\n"
        "    'base_prefix': sys.base_prefix,\n"
        "    'executable': sys.executable,\n"
        "}))\n"
    )
    probe_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        result = subprocess.run(
            [str(executable), "-I", "-S", "-c", script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            env=probe_env,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    prefix = data.get("prefix")
    base_prefix = data.get("base_prefix")
    executable_out = data.get("executable")
    if not all(
        isinstance(item, str) and item
        for item in (prefix, base_prefix, executable_out)
    ):
        return None
    try:
        if prefix != base_prefix:
            if os.path.realpath(prefix) != os.path.realpath(str(venv)):
                return None
        else:
            # With -S, CPython's site.py venv hook does not run, so venv
            # interpreters can report the base prefix here. Static validation
            # above already confirmed pyvenv.cfg and the interpreter link.
            pass
        venv_abs = os.path.abspath(str(venv))
        exe_abs = os.path.abspath(executable_out)
        if os.path.commonpath([exe_abs, venv_abs]) != venv_abs:
            return None
        if os.path.realpath(executable_out) != os.path.realpath(str(executable)):
            return None
    except (OSError, ValueError):
        return None
    version = data.get("version")
    packages = _installed_versions_static(venv)
    return {
        "version": version if isinstance(version, str) else None,
        "prefix": prefix,
        "base_prefix": base_prefix,
        "executable": executable_out,
        "cliboaid": packages.get("cliboaid"),
        "cliboaid-guard": packages.get("cliboaid-guard"),
    }


def _normalize_base_python(raw: str) -> str:
    if raw.startswith("~") or os.sep in raw:
        try:
            return str(Path(raw).expanduser())
        except (RuntimeError, OSError) as exc:
            raise CliError(f"Invalid base Python path {raw!r}: {exc}") from None
    return raw


def _installed_versions(python: Path) -> dict[str, str | None]:
    """Compatibility wrapper: read versions statically from the venv."""
    return _installed_versions_static(python.parent.parent)


def _show_settings(settings: Settings, config_path: Path) -> None:
    print(f"Repository:        {ROOT}")
    print(f"Config file:       {config_path}" + ("" if config_path.exists() else " (not created)"))
    if settings.venv.exists():
        static_error = _venv_python_static_error(settings.venv)
        probe = _probe_venv_python(settings.venv) if static_error is None else None
        if probe is not None:
            version = probe.get("version") or "unknown"
            print(f"Virtual env:       {settings.venv} (exists, Python {version})")
            print("Installed packages:")
            print(f"  cliboaid:        {probe.get('cliboaid') or 'not installed'}")
            print(f"  cliboaid-guard:  {probe.get('cliboaid-guard') or 'not installed'}")
        else:
            reason = static_error or "Python probe failed"
            print(f"Virtual env:       {settings.venv} (exists, invalid: {reason})")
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
    if settings.cpu_torch:
        cpu_text = "yes"
        if not _cpu_torch_gate_ok(settings):
            cpu_text = "yes (ignored: requires install_library and library_extras pytorch)"
    else:
        cpu_text = "no"
    print(f"CPU PyTorch:       {cpu_text}")
    print(f"Desktop entry:     {'yes' if settings.install_desktop else 'no'}")
    print("Pip arguments:     " + (_redact_pip_args(settings.pip_args) or "(none)"))
    active_env = [
        f"{ENV_VARS[key]}={_redact_env_value(ENV_VARS[key], os.environ[ENV_VARS[key]])}"
        for key in ENV_VARS
        if ENV_VARS[key] in os.environ
    ]
    print("Env overrides:     " + (", ".join(active_env) if active_env else "(none)"))
    print(f"Launcher:          {ROOT / 'cliboaid-guard'}")


def _pip_works(python: Path) -> bool:
    try:
        result = subprocess.run(
            [str(python), "-m", "pip", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _bootstrap_pip(python: Path) -> None:
    if _pip_works(python):
        return
    print(f"Bootstrapping pip in {python.parent.parent} ...")
    try:
        result = subprocess.run(
            [str(python), "-c", "import ensurepip; ensurepip.bootstrap()"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is not None and result.returncode == 0 and _pip_works(python):
        return
    raise CliError(
        f"pip is unavailable in {python.parent.parent} and could not be bootstrapped "
        "with ensurepip. Install pip/venv support for your Python (for example, the "
        "python3-venv package on Debian/Ubuntu) or bootstrap pip manually in that "
        "environment and rerun. Refusing to download an unverified get-pip.py script."
    )


def _ensure_venv(settings: Settings) -> Path:
    with _resource_lock(f"venv:{settings.venv}"):
        return _ensure_venv_locked(settings)


def _ensure_venv_locked(settings: Settings) -> Path:
    python = _venv_python(settings)
    if _has_executable_python(python):
        static_error = _venv_python_static_error(settings.venv)
        if static_error is not None:
            raise CliError(
                f"Existing virtual environment {settings.venv} is not valid: {static_error} "
                "(expected pyvenv.cfg and bin/python pointing to a real base Python)."
            )
        probe = _probe_venv_python(settings.venv)
        if probe is None:
            raise CliError(
                f"Could not verify Python in the existing virtual environment: {python} "
                "(the interpreter did not report the candidate venv as sys.prefix)."
            )
        version = _parse_version_text(probe.get("version"))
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
        try:
            has_entries = any(settings.venv.iterdir())
        except OSError as exc:
            raise CliError(
                f"Could not inspect existing venv path {settings.venv}: {exc}"
            ) from None
        if has_entries:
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
    venv_pre_existed = settings.venv.exists()
    print(f"Creating virtual environment: {settings.venv}")
    try:
        try:
            result = subprocess.run(
                [base_python, "-m", "venv", str(settings.venv)],
                timeout=600,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise CliError(
                f"Could not run base Python {settings.base_python}: {exc}"
            ) from None
        if result.returncode != 0 or not _has_executable_python(python):
            print("Standard venv creation failed; retrying without pip (ensurepip unavailable) ...")
            if not venv_pre_existed:
                shutil.rmtree(settings.venv, ignore_errors=True)
            retry_command = [base_python, "-m", "venv", "--without-pip"]
            if venv_pre_existed:
                retry_command.append("--clear")
            retry_command.append(str(settings.venv))
            try:
                retry = subprocess.run(
                    retry_command,
                    timeout=600,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise CliError(
                    f"Could not run base Python {settings.base_python}: {exc}"
                ) from None
            if retry.returncode != 0 or not _has_executable_python(python):
                raise CliError(
                    f"Could not create a virtual environment at {settings.venv} "
                    f"using {settings.base_python!r}."
                )
        _bootstrap_pip(python)
    except BaseException:
        if not venv_pre_existed:
            shutil.rmtree(settings.venv, ignore_errors=True)
        raise
    return python


def _package_spec(path: Path, extras: Sequence[str]) -> str:
    spec = str(path)
    if extras:
        spec += "[" + ",".join(extras) + "]"
    return spec


def _run_pip_install(python: Path, settings: Settings, args: Sequence[str]) -> None:
    command = [str(python), "-m", "pip", "install", *args]
    print("  $ " + _redact_text(shlex.join(command)))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise CliError(f"pip install failed with exit code {result.returncode}.")


def _torch_present(python: Path) -> bool:
    try:
        result = subprocess.run(
            [
                str(python),
                "-c",
                "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _cpu_torch_gate_ok(settings: Settings) -> bool:
    return settings.install_library and "pytorch" in settings.library_extras


def _pip_args_has_option(pip_args: Sequence[str], options: Sequence[str]) -> bool:
    for arg in pip_args:
        for option in options:
            if arg == option or arg.startswith(option + "="):
                return True
    return False


def _install_cpu_torch(python: Path, settings: Settings) -> None:
    if not _cpu_torch_gate_ok(settings):
        print(
            "Warning: CPU PyTorch preinstall skipped: it requires install_library=true "
            "and 'pytorch' in library_extras.",
            file=sys.stderr,
        )
        return
    if _torch_present(python):
        print("PyTorch is already installed in this environment; skipping CPU preinstall.")
        return
    print("Installing CPU-only PyTorch ...")
    args: list[str] = []
    if not _pip_args_has_option(settings.pip_args, ("--index-url", "-i")):
        args.extend(["--index-url", CPU_TORCH_INDEX])
    args.extend(settings.pip_args)
    args.extend(CPU_TORCH_SPECS)
    _run_pip_install(python, settings, args)


def _install_package(python: Path, settings: Settings, path: Path, extras: Sequence[str], label: str) -> None:
    extras_text = ", ".join(extras) or "none"
    print(f"Installing {label} (extras: {extras_text}) ...")
    args: list[str] = []
    if settings.no_deps:
        args.append("--no-deps")
    args.extend(settings.pip_args)
    if settings.editable:
        args.append("-e")
    args.append(_package_spec(path, extras))
    _run_pip_install(python, settings, args)


def _default_cliboaid_config_path() -> Path:
    raw = os.environ.get("XDG_CONFIG_HOME", "").strip()
    try:
        config_home = Path(raw).expanduser() if raw else Path.home() / ".config"
    except (RuntimeError, OSError) as exc:
        raise CliError(f"Invalid config home directory: {exc}") from None
    return config_home / "cliboaid" / "cliboaid.toml"


def _install_cliboaid_config() -> tuple[Path, bool]:
    """Seed the default Cliboaid config from the example if none exists yet."""
    destination = _default_cliboaid_config_path()
    with _resource_lock(f"seed:{destination}"):
        if destination.exists() or destination.is_symlink():
            print(f"Keeping existing Cliboaid config: {destination}")
            return destination, False
        try:
            source_bytes = EXAMPLE_CLIBOAID_CONFIG.read_bytes()
        except OSError as exc:
            raise CliError(
                f"Could not read example Cliboaid config {EXAMPLE_CLIBOAID_CONFIG}: {exc}"
            ) from None
        try:
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(destination.parent, 0o700)
        except OSError as exc:
            raise CliError(
                f"Could not prepare Cliboaid config directory {destination.parent}: {exc}"
            ) from None
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(destination, flags, 0o600)
        except FileExistsError:
            # Another installer created the file (or a symlink) after our check.
            print(f"Keeping existing Cliboaid config: {destination}")
            return destination, False
        except OSError as exc:
            raise CliError(
                f"Could not create Cliboaid config at {destination}: {exc}"
            ) from None
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(source_bytes)
            os.chmod(destination, 0o600)
        except Exception as exc:
            try:
                os.unlink(destination)
            except OSError:
                pass
            raise CliError(
                f"Could not create Cliboaid config at {destination}: {exc}"
            ) from None
        print(f"Installed example Cliboaid config: {destination}")
        return destination, True


def _desktop_exec_value(launcher: str) -> str:
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in launcher):
        raise CliError(
            "Cannot install desktop entry: launcher path contains unsupported "
            "control characters (newline/tab). Move the repository to a path "
            "without control characters."
        )
    quoted = (
        launcher.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("`", "\\`")
        .replace("$", "\\$")
        .replace("%", "%%")
    )
    return f'"{quoted}"'


def _install_desktop_entry(settings: Settings) -> Path:
    try:
        data_home = Path(
            os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")
        ).expanduser()
    except (RuntimeError, OSError) as exc:
        raise CliError(f"Invalid desktop data directory: {exc}") from None
    exec_value = _desktop_exec_value(str(ROOT / "cliboaid-guard"))
    apps_dir = data_home / "applications"
    icon_dir = data_home / "icons" / "hicolor" / "scalable" / "apps"
    apps_dir.mkdir(parents=True, exist_ok=True)
    icon_dir.mkdir(parents=True, exist_ok=True)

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


def _print_custom_config_hint(config_path: Path) -> None:
    if config_path == DEFAULT_CONFIG:
        return
    quoted = shlex.quote(str(config_path))
    print(f"Custom environment config: {config_path}")
    print(
        "  Launch with: "
        f"CLIBOAID_ENV_CONFIG={quoted} {ROOT / 'cliboaid-guard'} "
        f"(or {ROOT / 'cliboaid-guard'} --env-config {quoted})"
    )


def _cmd_install(args: argparse.Namespace) -> int:
    cli = _cli_overrides(args)
    if args.save:
        cli["_allow_missing_config"] = True
    settings, config_path, _explicit = _load_settings(args.config, cli)
    if args.save:
        _save_settings(settings, config_path)
        print(f"Saved configuration: {config_path}")
        _print_custom_config_hint(config_path)
    if args.with_tests:
        if "dev" not in settings.library_extras:
            settings.library_extras.append("dev")
        if "dev" not in settings.guard_extras:
            settings.guard_extras.append("dev")
    if args.show_config:
        _show_settings(settings, config_path)
        if not args.save:
            _print_custom_config_hint(config_path)
        return 0

    if settings.cpu_torch and not _cpu_torch_gate_ok(settings):
        print(
            "Warning: cpu_torch/--cpu is ignored: it requires install_library=true "
            "and 'pytorch' in library_extras.",
            file=sys.stderr,
        )

    cliboaid_config: Path | None = None
    if not settings.install_library and not settings.install_guard:
        print("Skipping virtual environment setup (no package installs selected).")
        print("Skipping Cliboaid library install (configured).")
        print("Skipping Cliboaid Guard install (configured).")
        python = None
    else:
        with _resource_lock(f"venv:{settings.venv}"):
            python = _ensure_venv(settings)
            if settings.cpu_torch and _cpu_torch_gate_ok(settings):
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
        cliboaid_config, _created = _install_cliboaid_config()
    if settings.install_desktop:
        _install_desktop_entry(settings)

    print()
    print("Ready.")
    print(f"Configured venv: {settings.venv}")
    print(f"Config file:     {config_path}")
    if cliboaid_config is not None:
        print(f"Cliboaid config: {cliboaid_config}")
    _print_custom_config_hint(config_path)
    print("Start Cliboaid Guard:")
    print(f"  {ROOT / 'cliboaid-guard'}              # normal mode (configure Cliboaid models first)")
    print(f"  {ROOT / 'cliboaid-guard'} --dev-mode   # workflow demo without models")
    if "pytorch" not in settings.library_extras:
        print("Optional local PyTorch decision model: install its extra dependencies with")
        print(f"  {ROOT / 'install.sh'} --library-extras pytorch")
        print(
            "and download the model files separately with "
            "scripts/download_model.py --revision <commit>."
        )
    print("Wayland note: clipboard monitoring needs wl-clipboard >= 2.3.0; X11 needs no extra tools.")
    return 0


def _launcher_log_path() -> Path | None:
    try:
        raw = os.environ.get("XDG_STATE_HOME", "").strip()
        base = (
            Path(raw).expanduser()
            if raw
            else Path.home() / ".local" / "state"
        )
        return base / "cliboaid-guard" / "launcher.log"
    except (RuntimeError, OSError):
        return None


def _write_launch_log(message: str) -> Path | None:
    path = _launcher_log_path()
    if path is None:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")
    except (OSError, RuntimeError):
        return None
    return path


def _report_launch_error(message: str) -> None:
    log_path = _write_launch_log(message)
    full = message if log_path is None else f"{message} (details logged to {log_path})"
    print(f"Error: {full}", file=sys.stderr)
    try:
        interactive = sys.stderr.isatty()
    except Exception:
        interactive = False
    if not interactive and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        notify_send = shutil.which("notify-send")
        if notify_send:
            try:
                subprocess.run(
                    [
                        notify_send,
                        "--app-name",
                        "Cliboaid Guard",
                        "Cliboaid Guard",
                        full,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass


def _extract_launch_args(args: Sequence[str]) -> tuple[str | None, list[str]]:
    guard_args: list[str] = []
    env_config: str | None = None
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            guard_args.extend(args[index:])
            break
        if arg == "--env-config":
            if index + 1 >= len(args):
                raise CliError("--env-config requires a PATH argument.")
            env_config = args[index + 1]
            index += 2
            continue
        if arg.startswith("--env-config="):
            env_config = arg.split("=", 1)[1]
            index += 1
            continue
        guard_args.append(arg)
        index += 1
    if env_config is not None and not env_config.strip():
        raise CliError("--env-config requires a non-empty PATH argument.")
    return env_config, guard_args


def _guard_module_available(python: Path) -> tuple[bool, str | None]:
    script = (
        "import importlib.util, sys\n"
        "sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)\n"
    )
    try:
        result = subprocess.run(
            [str(python), "-I", "-c", script, "cliboaid_guard"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if result.returncode == 0:
        return True, None
    detail = (result.stderr or result.stdout or "").strip()
    return False, detail or f"module check exited with code {result.returncode}"


def _cmd_launch(args: list[str]) -> int:
    try:
        env_config, guard_args = _extract_launch_args(args)
        settings, _config_path_value, _explicit = _load_settings(env_config, {})
    except CliError as exc:
        _report_launch_error(str(exc))
        return 1
    static_error = _venv_python_static_error(settings.venv)
    if static_error is not None:
        _report_launch_error(
            f"Cliboaid Guard virtual environment is not usable: {settings.venv} "
            f"({static_error}). Run {ROOT / 'install.sh'} (or configure a venv with "
            f"{ROOT / 'install.sh'} --venv PATH --save)."
        )
        return 1
    probe = _probe_venv_python(settings.venv)
    if probe is None:
        _report_launch_error(
            f"Cliboaid Guard virtual environment Python probe failed: {settings.venv}. "
            f"Run {ROOT / 'install.sh'} to create/repair the environment."
        )
        return 1
    python = _venv_python(settings)
    available, detail = _guard_module_available(python)
    if not available:
        message = (
            f"Cliboaid Guard is not installed in the configured virtual environment "
            f"{settings.venv}. Run {ROOT / 'install.sh'} (or {ROOT / 'install.sh'} "
            f"--venv PATH --save) to install it."
        )
        if detail:
            message += f" Details: {detail}"
        _report_launch_error(message)
        return 1
    try:
        os.execv(str(python), [str(python), "-m", "cliboaid_guard", *guard_args])
    except OSError as exc:
        _report_launch_error(f"Could not start Cliboaid Guard: {exc}")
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
    if argv and argv[0] == "_launch":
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
