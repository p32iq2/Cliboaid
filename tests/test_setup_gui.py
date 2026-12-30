from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "setup_gui.py"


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
        match = re.search(r"(http://127\.0\.0\.1:\d+/)", line)
        assert match, f"unexpected setup GUI startup output: {line!r}"
        url = match.group(1).rstrip("/")
        port = int(url.rsplit(":", 1)[1])

        html = urllib.request.urlopen(url + "/", timeout=5).read().decode("utf-8")
        token_match = re.search(r'const SETUP_TOKEN = "([^"]+)";', html)
        assert token_match is not None
        token = token_match.group(1)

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
    spec = importlib.util.spec_from_file_location("setup_gui_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    gui = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gui
    spec.loader.exec_module(gui)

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
