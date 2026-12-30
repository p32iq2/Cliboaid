"""XDG autostart integration for the desktop session."""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Mapping

from . import APP_NAME
from .config import xdg_config_home


def autostart_path(environ: Mapping[str, str] | None = None) -> Path:
    return xdg_config_home(environ) / "autostart" / "cliboaid-guard.desktop"


def is_autostart_enabled(environ: Mapping[str, str] | None = None) -> bool:
    return autostart_path(environ).is_file()


def _desktop_quote(arg: str) -> str:
    escaped = arg.replace("%", "%%")
    if re.search(r'[\s"\'\\><~|&;$*?#()`]', escaped):
        escaped = (
            escaped.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("`", "\\`")
            .replace("$", "\\$")
        )
        return f'"{escaped}"'
    return escaped


def launch_command() -> str:
    entry = shutil.which("cliboaid-guard")
    if entry:
        base = _desktop_quote(entry)
    else:
        base = f"{_desktop_quote(sys.executable)} -m cliboaid_guard"
    return f"{base} --hidden"


def desktop_entry() -> str:
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={APP_NAME}\n"
        "Comment=Clipboard privacy assistant powered by Cliboaid\n"
        f"Exec={launch_command()}\n"
        "Icon=cliboaid-guard\n"
        "Terminal=false\n"
        "X-GNOME-Autostart-enabled=true\n"
    )


def set_autostart_enabled(
    enabled: bool, environ: Mapping[str, str] | None = None
) -> None:
    path = autostart_path(environ)
    if enabled:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(desktop_entry(), encoding="utf-8")
    else:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            raise
