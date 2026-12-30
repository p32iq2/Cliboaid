#!/usr/bin/env python3
"""Local, dependency-free setup GUI for Cliboaid + Cliboaid Guard.

Runs with the system Python before the project virtual environment exists and
serves a localhost-only web UI in the default browser. All settings are saved
to the same TOML config used by ./install.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cliboaid_env as env  # noqa: E402

HTML_PATH = SCRIPT_DIR / "setup_gui.html"
HELPER_PATH = SCRIPT_DIR / "cliboaid_env.py"


class SetupState:
    def __init__(self, config_override: str | None) -> None:
        self._config_path = env._config_path(config_override)[0]
        explicit = bool(config_override or os.environ.get("CLIBOAID_ENV_CONFIG"))
        self._config_arg = str(self._config_path) if explicit else None
        self.token = secrets.token_urlsafe(24)
        self._lock = threading.Lock()
        self._log: list[str] = []
        self._process: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._run_id = 0
        self._exit_code: int | None = None
        self._redacted_pip_args: str | None = None
        self._original_pip_args: list[str] = []

    # ------------------------------------------------------------- settings
    def _state(
        self,
        settings: env.Settings,
        *,
        warning: str | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        try:
            venv_exists = settings.venv.exists()
        except OSError:
            venv_exists = False
        venv_error: str | None = None
        probe: dict[str, Any] | None = None
        if venv_exists:
            venv_error = env._venv_python_static_error(settings.venv)
            if venv_error is None:
                probe = env._probe_venv_python(settings.venv)
                if probe is None:
                    venv_error = (
                        "Python probe failed (sys.prefix mismatch or interpreter error)"
                    )
        status: dict[str, Any] = {
            "venv_exists": venv_exists,
            "venv_python": probe is not None,
            "venv_error": venv_error,
            "python_version": probe.get("version") if probe else None,
            "cliboaid": probe.get("cliboaid") if probe else None,
            "cliboaid_guard": probe.get("cliboaid-guard") if probe else None,
        }
        if warning is None and settings.cpu_torch and not env._cpu_torch_gate_ok(settings):
            warning = (
                "CPU PyTorch is enabled but will be ignored unless 'pytorch' is included "
                "in library extras and the library install is enabled."
            )
        redacted_pip_args = env._redact_pip_args(settings.pip_args)
        raw_pip_args = shlex.join(settings.pip_args) if settings.pip_args else ""
        with self._lock:
            running = self._process is not None and self._process.poll() is None
            exit_code = self._exit_code
            if redacted_pip_args != raw_pip_args:
                self._redacted_pip_args = redacted_pip_args
                self._original_pip_args = list(settings.pip_args)
            else:
                self._redacted_pip_args = None
                self._original_pip_args = []
        payload: dict[str, Any] = {
            "ok": True,
            "config_path": str(self._config_path),
            "config_exists": self._config_path.exists(),
            "root": str(env.ROOT),
            "settings": _settings_payload(settings),
            "venv_status": status,
            "env_overrides": [
                env.ENV_VARS[key]
                for key in env.ENV_VARS
                if env.ENV_VARS[key] in os.environ
            ],
            "warning": warning,
            "install": {"running": running, "exit_code": exit_code},
        }
        if message:
            payload["message"] = message
        return payload

    def _default_settings(self) -> env.Settings:
        raw = env.DEFAULTS["venv"]
        try:
            venv = Path(raw).expanduser()
            if not venv.is_absolute():
                venv = env.ROOT / venv
            resolved = venv.resolve()
        except (RuntimeError, OSError):
            resolved = (env.ROOT / ".venv").resolve()
        return env.Settings(venv=resolved, create_venv=False)

    def load_state(self) -> dict[str, Any]:
        try:
            settings, _, _ = env._load_settings(
                self._config_arg, {"_allow_missing_config": True}
            )
        except env.CliError as exc:
            return self._state(
                self._default_settings(),
                warning=(
                    "Existing configuration could not be loaded; showing defaults. "
                    f"{exc}"
                ),
            )
        return self._state(settings)

    def _restore_redacted_payload(self, payload: Any) -> Any:
        if not isinstance(payload, dict):
            return payload
        pip_raw = payload.get("pip_args")
        if not isinstance(pip_raw, str):
            return payload
        with self._lock:
            if self._redacted_pip_args is not None and pip_raw == self._redacted_pip_args:
                restored = dict(payload)
                restored["pip_args"] = (
                    shlex.join(self._original_pip_args)
                    if self._original_pip_args
                    else ""
                )
                return restored
        return payload

    def check_form(self, payload: Any) -> dict[str, Any]:
        settings = _settings_from_payload(self._restore_redacted_payload(payload))
        return self._state(settings, message="Settings are valid.")

    def save_form(self, payload: Any) -> dict[str, Any]:
        settings = _settings_from_payload(self._restore_redacted_payload(payload))
        with self._lock:
            env._save_settings(settings, self._config_path)
        return self._state(
            settings, message=f"Configuration saved to {self._config_path}."
        )

    # -------------------------------------------------------------- install
    def start_install(self, payload: Any) -> dict[str, Any]:
        settings = _settings_from_payload(self._restore_redacted_payload(payload))
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise env.CliError("An installation is already running.")
            env._save_settings(settings, self._config_path)
            self._log = [f"Saved configuration: {self._config_path}\n"]
            self._exit_code = None
            command = [
                sys.executable,
                str(HELPER_PATH),
                "--config",
                str(self._config_path),
            ]
            child_env = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("CLIBOAID_")
            }
            child_env["PYTHONUNBUFFERED"] = "1"
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(env.ROOT),
                    env=child_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except OSError as exc:
                raise env.CliError(f"Could not start the installer: {exc}") from None
            self._process = process
            self._run_id += 1
            run_id = self._run_id
            reader = threading.Thread(
                target=self._read_process, args=(process, run_id), daemon=True
            )
            self._reader = reader
            reader.start()
        return self._state(settings, message="Installation started.")

    def _read_process(self, process: subprocess.Popen[str], run_id: int) -> None:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                with self._lock:
                    if run_id == self._run_id:
                        self._log.append(line)
        finally:
            code = process.wait()
            try:
                process.stdout.close()
            except Exception:
                pass
            with self._lock:
                if run_id == self._run_id:
                    self._exit_code = code
                    if self._process is process:
                        self._process = None

    def log_snapshot(self, offset: Any) -> dict[str, Any]:
        try:
            start = int(offset)
        except (TypeError, ValueError):
            start = 0
        with self._lock:
            start = max(0, min(start, len(self._log)))
            lines = self._log[start:]
            running = self._process is not None and self._process.poll() is None
            return {
                "ok": True,
                "lines": lines,
                "offset": len(self._log),
                "running": running,
                "exit_code": self._exit_code,
            }

    def stop_install(self) -> None:
        with self._lock:
            process = self._process
            reader = self._reader
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    process.terminate()
                except Exception:
                    pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        process.kill()
                    except Exception:
                        pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            except Exception:
                pass
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=2)

    # --------------------------------------------------------------- browse
    def browse(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise env.CliError("Invalid browse request.")
        kind = payload.get("kind")
        if kind not in {"directory", "file"}:
            raise env.CliError("Unknown browse target type.")
        title = payload.get("title")
        if not isinstance(title, str) or not title.strip():
            title = "Select a path"
        initial_raw = payload.get("initial")
        try:
            if not isinstance(initial_raw, str) or not initial_raw.strip():
                initial = env.ROOT
            elif initial_raw.strip() == "current" and os.environ.get("VIRTUAL_ENV"):
                initial = Path(os.environ["VIRTUAL_ENV"]).expanduser()
            else:
                initial = Path(initial_raw).expanduser()
                if not initial.is_absolute():
                    initial = env.ROOT / initial
        except (RuntimeError, OSError) as exc:
            raise env.CliError(f"Invalid initial path: {exc}") from None
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

        if has_display and shutil.which("kdialog"):
            if kind == "directory":
                start = initial if initial.is_dir() else env.ROOT
                command = [
                    "kdialog",
                    "--title",
                    title,
                    "--getexistingdirectory",
                    str(start),
                ]
            else:
                if initial.is_dir():
                    start = initial
                elif initial.exists():
                    start = initial.parent
                else:
                    start = env.ROOT
                command = ["kdialog", "--title", title, "--getopenfilename", str(start)]
            return _run_browse_dialog(command)

        if has_display and shutil.which("zenity"):
            if kind == "directory":
                start = initial if initial.is_dir() else env.ROOT
                command = [
                    "zenity",
                    "--file-selection",
                    "--directory",
                    "--title",
                    title,
                    f"--filename={start}/",
                ]
            else:
                start = initial if initial.exists() else env.ROOT
                command = [
                    "zenity",
                    "--file-selection",
                    "--title",
                    title,
                    f"--filename={start}",
                ]
            return _run_browse_dialog(command)

        raise env.CliError(
            "No native file dialog is available (kdialog/zenity not found or no display). "
            "Type the path directly in the field."
        )


def _run_browse_dialog(command: list[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise env.CliError("The file dialog timed out.") from None
    except OSError as exc:
        raise env.CliError(f"Could not open the file dialog: {exc}") from None
    if result.returncode == 0:
        selected = result.stdout.rstrip("\r\n")
        return {"ok": True, "path": selected or None}
    if result.returncode == 1:
        return {"ok": True, "path": None}
    message = result.stderr.strip() or "Native dialog failed."
    raise env.CliError(f"Could not select a path: {message}")


# ---------------------------------------------------------------- payloads
def _settings_payload(settings: env.Settings) -> dict[str, Any]:
    return {
        "venv": str(settings.venv),
        "base_python": settings.base_python,
        "library_extras": list(settings.library_extras),
        "guard_extras": list(settings.guard_extras),
        "create_venv": settings.create_venv,
        "editable": settings.editable,
        "cpu_torch": settings.cpu_torch,
        "install_desktop": settings.install_desktop,
        "install_library": settings.install_library,
        "install_guard": settings.install_guard,
        "no_deps": settings.no_deps,
        "pip_args": env._redact_pip_args(settings.pip_args),
    }


def _required_string(payload: dict[str, Any], key: str, label: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise env.CliError(f"{label} must be a non-empty string.")
    return value.strip()


def _required_bool(payload: dict[str, Any], key: str, label: str) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise env.CliError(f"{label} must be true or false.")
    return value


def _extras_field(payload: dict[str, Any], key: str, label: str) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise env.CliError(f"{label} must be a list of strings.")
    return env._parse_extras(value, label)


def _settings_from_payload(payload: Any) -> env.Settings:
    if not isinstance(payload, dict):
        raise env.CliError("Invalid settings payload.")
    venv_raw = _required_string(payload, "venv", "Virtual environment path")
    venv = env._resolve_venv(venv_raw, env.ROOT, "gui")
    base_python = _required_string(payload, "base_python", "Base Python")
    env._normalize_base_python(base_python)
    library_extras = _extras_field(payload, "library_extras", "Library extras")
    guard_extras = _extras_field(payload, "guard_extras", "Guard extras")
    pip_raw = payload.get("pip_args", "")
    if not isinstance(pip_raw, str):
        raise env.CliError("Pip arguments must be a string.")
    pip_args = env._parse_pip_args(pip_raw, "pip_args")
    if any(env.REDACTED in arg for arg in pip_args):
        raise env.CliError(
            "Pip arguments contain redacted credentials. Edit the config file directly "
            "or pass credentials via environment variables/CLI; the GUI does not retain "
            "redacted secrets."
        )
    return env.Settings(
        venv=venv,
        base_python=base_python,
        library_extras=library_extras,
        guard_extras=guard_extras,
        create_venv=_required_bool(payload, "create_venv", "Create venv if missing"),
        editable=_required_bool(payload, "editable", "Editable install"),
        cpu_torch=_required_bool(payload, "cpu_torch", "CPU PyTorch"),
        install_desktop=_required_bool(payload, "install_desktop", "Desktop entry"),
        install_library=_required_bool(payload, "install_library", "Install library"),
        install_guard=_required_bool(payload, "install_guard", "Install Guard"),
        no_deps=_required_bool(payload, "no_deps", "Skip dependencies"),
        pip_args=pip_args,
    )


# ------------------------------------------------------------------ server
_ALLOWED_HOSTNAMES = {"127.0.0.1", "localhost"}


def _host_header_allowed(header: str | None, port: int) -> bool:
    if header is None:
        return False
    value = header.strip().lower()
    if not value or any(char in value for char in "/@?#"):
        return False
    if value.startswith("[") or value.count(":") > 1:
        return False
    if ":" in value:
        hostname, port_text = value.split(":", 1)
        if not port_text.isdigit():
            return False
        requested_port = int(port_text)
    else:
        hostname = value
        requested_port = 80
    return hostname in _ALLOWED_HOSTNAMES and requested_port == port


def _origin_header_allowed(origin: str | None, port: int) -> bool:
    if origin is None:
        return True
    text = origin.strip().lower()
    if not text:
        return False
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme != "http" or parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return False
    try:
        requested_port = parsed.port
    except ValueError:
        return False
    if requested_port is None:
        requested_port = 80
    return parsed.hostname in _ALLOWED_HOSTNAMES and requested_port == port


def _make_handler(state: SetupState):
    state_token = state.token
    state_token_bytes = state_token.encode("utf-8")

    class SetupHandler(BaseHTTPRequestHandler):
        server_version = "CliboaidSetup/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(
            self, status: int, body: bytes, content_type: str
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header(
                    "Content-Security-Policy", "frame-ancestors 'none'"
                )
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _server_port(self) -> int:
            return int(self.server.server_address[1])

        def _host_allowed(self) -> bool:
            return _host_header_allowed(self.headers.get("Host"), self._server_port())

        def _origin_allowed(self) -> bool:
            return _origin_header_allowed(
                self.headers.get("Origin"), self._server_port()
            )

        def _token_allowed(self) -> bool:
            supplied = (self.headers.get("X-Setup-Token") or "").encode("utf-8")
            try:
                return secrets.compare_digest(supplied, state_token_bytes)
            except Exception:
                return False

        def _read_json(self) -> Any:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError:
                raise ValueError("Invalid Content-Length.") from None
            if length < 0 or length > 1_000_000:
                raise ValueError("Request body is too large.")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON body: {exc}") from None

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_allowed():
                self._send_bytes(
                    403, b"Forbidden host.", "text/plain; charset=utf-8"
                )
                return
            path = urllib.parse.urlsplit(self.path).path
            if path == "/":
                try:
                    html = HTML_PATH.read_text(encoding="utf-8")
                except OSError:
                    self._send_bytes(
                        500, b"Setup UI template is missing.", "text/plain; charset=utf-8"
                    )
                    return
                self._send_bytes(200, html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/favicon.ico":
                self._send_bytes(204, b"", "image/x-icon")
                return
            self._send_bytes(404, b"Not found.", "text/plain; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_allowed() or not self._origin_allowed():
                self._send_json(
                    403, {"ok": False, "error": "Forbidden request origin."}
                )
                return
            if not self._token_allowed():
                self._send_json(403, {"ok": False, "error": "Invalid setup token."})
                return
            path = urllib.parse.urlsplit(self.path).path
            try:
                payload = self._read_json()
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            try:
                if path == "/api/state":
                    result = state.load_state()
                elif path == "/api/check":
                    result = state.check_form(payload)
                elif path == "/api/save":
                    result = state.save_form(payload)
                elif path == "/api/install":
                    result = state.start_install(payload)
                elif path == "/api/log":
                    offset = payload.get("offset", 0) if isinstance(payload, dict) else 0
                    result = state.log_snapshot(offset)
                elif path == "/api/browse":
                    result = state.browse(payload)
                elif path == "/api/quit":
                    self._send_json(
                        200, {"ok": True, "message": "Stopping setup GUI."}
                    )
                    server = self.server

                    def _shutdown() -> None:
                        state.stop_install()
                        server.shutdown()

                    threading.Thread(target=_shutdown, daemon=True).start()
                    return
                else:
                    self._send_json(404, {"ok": False, "error": "Unknown endpoint."})
                    return
            except env.CliError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:  # pragma: no cover - defensive server guard
                print(
                    f"Setup GUI internal error ({type(exc).__name__}).",
                    file=sys.stderr,
                    flush=True,
                )
                self._send_json(500, {"ok": False, "error": "Internal server error."})
                return
            self._send_json(200, result)

    return SetupHandler


def run_gui(
    config_override: str | None,
    *,
    port: int = 0,
    open_browser: bool = True,
) -> int:
    try:
        state = SetupState(config_override)
    except env.CliError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    handler = _make_handler(state)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as exc:
        print(f"Error: could not start setup GUI server: {exc}", file=sys.stderr)
        return 1
    actual_port = server.server_address[1]
    base_url = f"http://127.0.0.1:{actual_port}/"
    url = f"{base_url}#token={state.token}"
    print(f"Cliboaid Guard setup GUI: {url}", flush=True)
    print(
        "Local-only setup page. Keep this terminal open while using the GUI; "
        "use Quit or Ctrl+C to stop.",
        flush=True,
    )
    if open_browser:
        def _open() -> None:
            try:
                webbrowser.open(url)
            except Exception:
                pass

        timer = threading.Timer(0.25, _open)
        timer.daemon = True
        timer.start()

    previous_handlers: dict[int, Any] = {}

    def _handle_stop_signal(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    for signum in (signal.SIGTERM, signal.SIGHUP):
        try:
            previous_handlers[signum] = signal.signal(signum, _handle_stop_signal)
        except (ValueError, OSError):
            pass
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nStopping setup GUI ...", flush=True)
    finally:
        state.stop_install()
        server.server_close()
        for signum, previous in previous_handlers.items():
            try:
                signal.signal(signum, previous)
            except (ValueError, OSError):
                pass
    print("Setup GUI stopped.", flush=True)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="./install.sh --gui",
        description=(
            "Open a local browser GUI to configure all Cliboaid + Cliboaid Guard "
            "installation settings, save the TOML config, and run installation "
            "with live logs. Uses only the Python standard library, so it works "
            "before any virtual environment or package is installed."
        ),
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="Config file to edit/save (default: .cliboaid-env.toml or CLIBOAID_ENV_CONFIG)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Localhost port to use (default: choose a free port automatically)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the URL without opening a browser automatically",
    )
    return parser


_INSTALLER_ONLY_OPTIONS = {
    "--venv",
    "--python",
    "--library-extras",
    "--guard-extras",
    "--with-tests",
    "--pip-args",
    "--deps",
    "--no-deps",
    "--cpu",
    "--no-cpu",
    "--desktop",
    "--no-desktop",
    "--editable",
    "--no-editable",
    "--create-venv",
    "--no-create-venv",
    "--library",
    "--no-library",
    "--guard",
    "--no-guard",
    "--save",
    "--show-config",
    "--gui",
}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        flags = [
            item.split("=", 1)[0]
            for item in unknown
            if item.startswith("-") and item != "--"
        ]
        if any(flag in _INSTALLER_ONLY_OPTIONS for flag in flags):
            print(
                "Error: installer-only option(s) cannot be used with the setup GUI: "
                + ", ".join(flags)
                + ". Configure these values in the setup GUI or in the config file "
                "passed with --config.",
                file=sys.stderr,
            )
        else:
            print(
                "Error: unrecognized argument(s) for the setup GUI: "
                + " ".join(unknown),
                file=sys.stderr,
            )
        return 2
    if args.port < 0 or args.port > 65535:
        print("Error: --port must be between 0 and 65535.", file=sys.stderr)
        return 2
    return run_gui(
        args.config,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(0)
