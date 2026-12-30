"""XDG autostart integration for the desktop session."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Mapping

from . import APP_NAME
from .config import xdg_config_home

_EXEC_NEEDS_QUOTING = set(' \t\n\r"\'\\><~|&;$*?#()`')


def autostart_path(environ: Mapping[str, str] | None = None) -> Path:
    return xdg_config_home(environ) / "autostart" / "cliboaid-guard.desktop"


def is_autostart_enabled(environ: Mapping[str, str] | None = None) -> bool:
    path = autostart_path(environ)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    in_desktop_entry = False
    disabled = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_desktop_entry = line == "[Desktop Entry]"
            continue
        if not in_desktop_entry or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        normalized_value = value.strip().lower()
        if key == "Hidden" and normalized_value in {"true", "1"}:
            disabled = True
        elif key == "X-GNOME-Autostart-enabled" and normalized_value in {
            "false",
            "0",
        }:
            disabled = True
    return not disabled


def _desktop_string_escape(value: str) -> str:
    """Escape a value of Desktop Entry type ``string``."""
    out: list[str] = []
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError("Path contains unsupported control characters")
        else:
            out.append(ch)
    return "".join(out)


def _exec_argument(arg: str) -> str:
    """Encode one Exec argument, including Desktop Entry string escaping."""
    escaped = arg.replace("%", "%%")
    if any(ch in _EXEC_NEEDS_QUOTING for ch in escaped):
        inner = (
            escaped.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("`", "\\`")
            .replace("$", "\\$")
        )
        exec_value = f'"{inner}"'
    else:
        exec_value = escaped
    return _desktop_string_escape(exec_value)


def _absolute(path: str | Path) -> str:
    return os.path.abspath(os.path.expanduser(str(path)))


def _launcher_args() -> list[str]:
    entry = shutil.which("cliboaid-guard")
    if entry and os.path.isabs(entry):
        return [entry]

    python_executable = sys.executable or ""
    if python_executable:
        python_abs = _absolute(python_executable)
        adjacent = Path(python_abs).parent / "cliboaid-guard"
        try:
            if adjacent.is_file() and os.access(adjacent, os.X_OK):
                return [str(adjacent.absolute())]
        except OSError:
            pass

    if entry:
        # A relative ``which`` result would break at login when the session
        # working directory differs; make it absolute.
        return [_absolute(entry)]
    return [python_abs if python_executable else "python3", "-m", "cliboaid_guard"]


def launch_command(config_path: str | Path | None = None) -> str:
    args = _launcher_args()
    args.append("--hidden")
    if config_path is not None:
        args.extend(["--config", _absolute(config_path)])
    return " ".join(_exec_argument(arg) for arg in args)


def desktop_entry(
    config_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    _ = environ
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={APP_NAME}\n"
        "Comment=Clipboard privacy assistant powered by Cliboaid\n"
        f"Exec={launch_command(config_path)}\n"
        "Icon=cliboaid-guard\n"
        "Terminal=false\n"
        "X-GNOME-Autostart-enabled=true\n"
    )


def set_autostart_enabled(
    enabled: bool,
    environ: Mapping[str, str] | None = None,
    *,
    config_path: str | Path | None = None,
) -> None:
    path = autostart_path(environ)
    if enabled:
        path.parent.mkdir(parents=True, exist_ok=True)
        content_bytes = desktop_entry(config_path, environ).encode("utf-8")
        if path.is_file() and is_autostart_enabled(environ):
            try:
                if path.read_bytes() == content_bytes:
                    return
            except OSError:
                pass
        fd, temp_name = tempfile.mkstemp(
            prefix=".cliboaid-autostart-", suffix=".tmp", dir=str(path.parent)
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_path, 0o644)
            os.replace(temp_path, path)
        except Exception:
            try:
                temp_path.unlink()
            except OSError:
                pass
            raise
    else:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            raise
