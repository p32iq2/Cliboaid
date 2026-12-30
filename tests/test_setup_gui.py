from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "setup_gui.py"


def _load_gui_module(name: str = "setup_gui_under_test"):
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    gui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gui
    spec.loader.exec_module(gui)
    return gui


def _post(url: str, token: str, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Setup-Token": token,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_for_log(url: str, token: str, timeout: float = 20.0) -> tuple[int, str]:
    offset = 0
    lines: list[str] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = _post(url, token, "/api/log", {"offset": offset})
        lines.extend(data["lines"])
        offset = data["offset"]
        if not data["running"] and data["exit_code"] is not None:
            return int(data["exit_code"]), "".join(lines)
        time.sleep(0.1)
    raise AssertionError("timed out waiting for setup GUI install log")


def test_setup_gui_config_status_save_and_install_pipeline(tmp_path):
    config = tmp_path / "guard-env.toml"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "--no-browser",
            "--port",
            "0",
            "--config",
            str(config),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={k: v for k, v in os.environ.items() if not k.startswith("CLIBOAID_")},
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        match = re.search(
            r"(http://127\.0\.0\.1:(\d+)/)#token=([A-Za-z0-9_-]+)", line
        )
        assert match, f"unexpected setup GUI startup output: {line!r}"
        url = match.group(1).rstrip("/")
        port = int(match.group(2))
        token = match.group(3)

        html = urllib.request.urlopen(url + "/", timeout=5).read().decode("utf-8")
        assert token not in html
        assert "__SETUP_TOKEN__" not in html
        assert "location.hash" in html
        assert "X-Setup-Token" in html

        # DNS-rebinding / foreign-origin requests are rejected before auth.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/", headers={"Host": "evil.example"})
        response = conn.getresponse()
        assert response.status == 403
        response.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/state",
            body=b"{}",
            headers={
                "Host": "evil.example",
                "Content-Type": "application/json",
                "X-Setup-Token": token,
            },
        )
        response = conn.getresponse()
        assert response.status == 403
        response.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/state",
            body=b"{}",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": "http://evil.example",
                "Content-Type": "application/json",
                "X-Setup-Token": token,
            },
        )
        response = conn.getresponse()
        assert response.status == 403
        response.read()
        conn.close()
        for required_id in (
            "venv",
            "base-python",
            "install-library",
            "install-guard",
            "pip-args",
            "save-install",
        ):
            assert f'id="{required_id}"' in html

        # Requests without the page token are rejected.
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(
                urllib.request.Request(
                    url + "/api/state",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                ),
                timeout=5,
            )
        assert exc_info.value.code == 403

        state = _post(url, token, "/api/state", {})
        assert state["ok"] is True
        assert Path(state["config_path"]) == config.resolve()
        payload = state["settings"]
        assert payload["library_extras"] == []
        assert payload["guard_extras"] == []
        assert "local-model dependencies" in html or "local-model" in html

        # Check status does not save the config.
        check_payload = dict(
            payload,
            venv=str(tmp_path / "missing-venv"),
            library_extras=["pytorch", "dev"],
            guard_extras=["dev"],
        )
        checked = _post(url, token, "/api/check", check_payload)
        assert checked["venv_status"]["venv_exists"] is False
        assert not config.exists()

        # Invalid settings are rejected with an HTTP 400 error.
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _post(url, token, "/api/save", dict(payload, venv=""))
        assert exc_info.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _post(
                url,
                token,
                "/api/check",
                dict(payload, base_python="~definitely_no_such_user_xyz/python3"),
            )
        assert exc_info.value.code == 400

        # Save writes TOML.
        saved = _post(
            url,
            token,
            "/api/save",
            dict(
                payload,
                venv=str(tmp_path / "custom-venv"),
                cpu_torch=True,
                pip_args="--timeout 5",
            ),
        )
        assert saved["ok"] is True
        assert config.exists()
        saved_data = tomllib.loads(config.read_text(encoding="utf-8"))
        assert saved_data["venv"] == str(tmp_path / "custom-venv")
        assert saved_data["library_extras"] == []
        assert saved_data["cpu_torch"] is True
        assert saved_data["pip_args"] == ["--timeout", "5"]

        # Run the real install pipeline without touching packages so the test is fast.
        ignored_venv = tmp_path / "ignored-venv"
        install_payload = dict(
            payload,
            venv=str(ignored_venv),
            create_venv=True,
            install_library=False,
            install_guard=False,
            install_desktop=False,
            cpu_torch=False,
            pip_args="",
        )
        install_state = _post(url, token, "/api/install", install_payload)
        assert install_state["ok"] is True
        exit_code, log = _wait_for_log(url, token)
        assert exit_code == 0, log
        assert "Skipping Cliboaid library install" in log
        assert "Skipping Cliboaid Guard install" in log
        assert "Ready." in log
        assert not ignored_venv.exists()

        quit_result = _post(url, token, "/api/quit", {})
        assert quit_result["ok"] is True
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_stop_install_kills_child_process_group(tmp_path, monkeypatch):
    gui = _load_gui_module()

    child_pid_file = tmp_path / "child.pid"
    child_marker = tmp_path / "child-term.txt"
    child_script = tmp_path / "child.py"
    child_script.write_text(
        f"""import pathlib, signal, sys, time
def on_term(*_args):
    pathlib.Path({str(child_marker)!r}).write_text("terminated", encoding="utf-8")
    sys.exit(0)
signal.signal(signal.SIGTERM, on_term)
time.sleep(30)
""",
        encoding="utf-8",
    )
    fake_helper = tmp_path / "fake_helper.py"
    fake_helper.write_text(
        f"""import pathlib, subprocess, sys
child = subprocess.Popen([sys.executable, {str(child_script)!r}])
pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))
print("STARTED", flush=True)
child.wait()
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(gui, "HELPER_PATH", fake_helper)
    state = gui.SetupState(str(tmp_path / "env.toml"))
    settings = gui.env.Settings(
        venv=tmp_path / "venv",
        create_venv=False,
        install_library=False,
        install_guard=False,
    )
    payload = gui._settings_payload(settings)
    try:
        state.start_install(payload)
        deadline = time.monotonic() + 5
        while not child_pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert child_pid_file.is_file(), "fake helper did not start its child"
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            snapshot = state.log_snapshot(0)
            if not snapshot["running"]:
                break
            time.sleep(0.02)
        assert snapshot["running"] is True
        assert child_pid > 0
        state.stop_install()

        deadline = time.monotonic() + 5
        while not child_marker.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert child_marker.is_file(), "installer child process survived stop_install"

        snapshot = state.log_snapshot(0)
        assert snapshot["running"] is False
        assert snapshot["exit_code"] is not None
    finally:
        state.stop_install()


def test_setup_gui_state_redacts_env_and_redacted_pip_args(tmp_path, monkeypatch):
    gui = _load_gui_module()
    monkeypatch.setenv(
        "CLIBOAID_PIP_ARGS",
        "--index-url https://user:supersecret@example/simple --token tok123",
    )
    state = gui.SetupState(str(tmp_path / "env.toml"))
    data = state.load_state()
    serialized = json.dumps(data)
    assert "supersecret" not in serialized
    assert "tok123" not in serialized
    assert "CLIBOAID_PIP_ARGS" in data["env_overrides"]
    assert "***" in data["settings"]["pip_args"]
    checked = state.check_form(data["settings"])
    assert "supersecret" not in json.dumps(checked)
    saved = state.save_form(data["settings"])
    assert "supersecret" not in json.dumps(saved)
    saved_data = tomllib.loads((tmp_path / "env.toml").read_text(encoding="utf-8"))
    assert saved_data["pip_args"] == [
        "--index-url",
        "https://user:supersecret@example/simple",
        "--token",
        "tok123",
    ]
    with pytest.raises(gui.env.CliError, match="redacted"):
        state.save_form(dict(data["settings"], pip_args="--token ***"))


def test_setup_gui_check_does_not_execute_untrusted_venv_python(tmp_path):
    gui = _load_gui_module()
    fake = tmp_path / "fake-venv"
    (fake / "bin").mkdir(parents=True)
    marker = tmp_path / "executed"
    python = fake / "bin" / "python"
    python.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    python.chmod(0o755)
    (fake / "pyvenv.cfg").write_text("home = /usr/bin\nversion = 3.13.0\n")
    state = gui.SetupState(str(tmp_path / "env.toml"))
    payload = gui._settings_payload(gui.env.Settings(venv=fake))
    result = state.check_form(payload)
    assert not marker.exists()
    assert result["venv_status"]["venv_exists"] is True
    assert result["venv_status"]["venv_python"] is False
    assert "native" in result["venv_status"]["venv_error"]


def _make_fake_venv(tmp_path):
    venv = tmp_path / "fake-venv"
    (venv / "bin").mkdir(parents=True)
    real_python = Path(os.path.realpath(sys.executable))
    (venv / "bin" / "python").symlink_to(real_python)
    (venv / "pyvenv.cfg").write_text(
        f"home = {real_python.parent}\nversion = 3.13.0\n", encoding="utf-8"
    )
    return venv


def test_setup_gui_check_probes_valid_venv(tmp_path):
    gui = _load_gui_module()
    venv = _make_fake_venv(tmp_path)
    state = gui.SetupState(str(tmp_path / "env.toml"))
    payload = gui._settings_payload(gui.env.Settings(venv=venv))
    result = state.check_form(payload)
    assert result["venv_status"]["venv_python"] is True
    assert result["venv_status"]["venv_error"] is None
    assert result["venv_status"]["python_version"]


def test_setup_gui_loads_invalid_utf8_config_as_warning(tmp_path):
    gui = _load_gui_module()
    config = tmp_path / "env.toml"
    config.write_bytes(b'venv = "\xff"\n')
    state = gui.SetupState(str(config))
    result = state.load_state()
    assert result["ok"] is True
    assert "Invalid UTF-8" in (result["warning"] or "")


def test_setup_gui_invalid_config_path_exits_cleanly():
    env_vars = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CLIBOAID_")
    }
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--no-browser",
            "--config",
            "~definitely_no_such_user_xyz/cfg.toml",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env_vars,
        timeout=15,
    )
    assert result.returncode == 2
    assert "Error:" in result.stderr
    assert "Invalid config path" in result.stderr
    assert "Traceback" not in result.stderr


def test_setup_gui_internal_error_does_not_leak_exception(
    tmp_path, monkeypatch, capsys
):
    gui = _load_gui_module()
    state = gui.SetupState(str(tmp_path / "env.toml"))

    def boom():
        raise RuntimeError("SUPER-SECRET-INTERNAL-DETAIL")

    monkeypatch.setattr(state, "load_state", boom)
    server = gui.ThreadingHTTPServer(("127.0.0.1", 0), gui._make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _post(url, state.token, "/api/state", {})
        assert exc_info.value.code == 500
        body = exc_info.value.read().decode("utf-8")
        assert "SUPER-SECRET-INTERNAL-DETAIL" not in body
        assert "Internal server error" in body
        captured = capsys.readouterr()
        assert "SUPER-SECRET-INTERNAL-DETAIL" not in captured.err
        assert "RuntimeError" in captured.err
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_setup_gui_check_does_not_execute_site_pth_hooks(tmp_path):
    gui = _load_gui_module()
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
    state = gui.SetupState(str(tmp_path / "env.toml"))
    payload_dict = gui._settings_payload(gui.env.Settings(venv=venv))
    result = state.check_form(payload_dict)
    assert not marker.exists()
    assert result["venv_status"]["venv_python"] is True
    assert result["venv_status"]["cliboaid"] == "9.9.9"
    assert result["venv_status"]["cliboaid_guard"] == "8.8.8"


def test_host_and_origin_normalization_for_default_port():
    gui = _load_gui_module()
    assert gui._host_header_allowed("127.0.0.1", 80)
    assert gui._host_header_allowed("localhost:80", 80)
    assert gui._host_header_allowed("127.0.0.1:8080", 8080)
    assert not gui._host_header_allowed("127.0.0.1", 8080)
    assert gui._origin_header_allowed("http://127.0.0.1", 80)
    assert gui._origin_header_allowed("http://localhost:80", 80)
    assert gui._origin_header_allowed("http://127.0.0.1:8080", 8080)
    assert not gui._origin_header_allowed("http://127.0.0.1", 8080)
    assert not gui._origin_header_allowed("http://evil.example", 80)


def test_setup_gui_rejects_installer_only_flags_cleanly():
    env_vars = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CLIBOAID_") and k not in {"DISPLAY", "WAYLAND_DISPLAY"}
    }
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--no-browser",
            "--port",
            "0",
            "--venv",
            "/tmp/example-venv",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env_vars,
        timeout=15,
    )
    assert result.returncode == 2
    assert "installer-only" in result.stderr
    assert "--venv" in result.stderr
    assert "http://127.0.0.1" not in result.stdout


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_setup_gui_signal_stops_install_child_group(tmp_path, signum):
    child_pid_file = tmp_path / "child.pid"
    child_marker = tmp_path / "child-term.txt"
    child_ready = tmp_path / "child-ready.txt"
    child_script = tmp_path / "child.py"
    child_script.write_text(
        f"""import pathlib, signal, sys, time
def on_term(*_args):
    pathlib.Path({str(child_marker)!r}).write_text("terminated", encoding="utf-8")
    sys.exit(0)
signal.signal(signal.SIGTERM, on_term)
signal.signal(signal.SIGHUP, on_term)
pathlib.Path({str(child_ready)!r}).write_text("ready", encoding="utf-8")
time.sleep(30)
""",
        encoding="utf-8",
    )
    fake_helper = tmp_path / "fake_helper.py"
    fake_helper.write_text(
        f"""import pathlib, subprocess, sys
child = subprocess.Popen([sys.executable, {str(child_script)!r}])
pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))
print("STARTED", flush=True)
child.wait()
""",
        encoding="utf-8",
    )
    config = tmp_path / "env.toml"
    runner = tmp_path / "runner.py"
    runner.write_text(
        f"""import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("gui_runner", {str(SCRIPT)!r})
gui = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gui
spec.loader.exec_module(gui)
gui.HELPER_PATH = Path({str(fake_helper)!r})
sys.exit(gui.run_gui({str(config)!r}, port=0, open_browser=False))
""",
        encoding="utf-8",
    )
    env_vars = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CLIBOAID_") and k not in {"DISPLAY", "WAYLAND_DISPLAY"}
    }
    proc = subprocess.Popen(
        [sys.executable, str(runner)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env_vars,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        match = re.search(
            r"http://127\.0\.0\.1:(\d+)/#token=([A-Za-z0-9_-]+)", line
        )
        assert match, f"unexpected setup GUI startup output: {line!r}"
        port = int(match.group(1))
        token = match.group(2)
        url = f"http://127.0.0.1:{port}"
        payload = {
            "venv": str(tmp_path / "venv"),
            "base_python": "python3",
            "library_extras": [],
            "guard_extras": [],
            "create_venv": False,
            "editable": True,
            "cpu_torch": False,
            "install_desktop": False,
            "install_library": False,
            "install_guard": False,
            "no_deps": False,
            "pip_args": "",
        }
        started = _post(url, token, "/api/install", payload)
        assert started["ok"] is True
        deadline = time.monotonic() + 5
        while not child_pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert child_pid_file.is_file(), "fake helper did not start its child"
        deadline = time.monotonic() + 5
        while not child_ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert child_ready.is_file(), "child did not finish installing signal handlers"
        proc.send_signal(signum)
        proc.wait(timeout=10)
        assert proc.returncode == 0, proc.stdout.read()
        deadline = time.monotonic() + 5
        while not child_marker.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert child_marker.is_file(), "installer child survived GUI shutdown signal"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
