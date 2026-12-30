from __future__ import annotations

import json
import re
import subprocess
import sys
import time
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
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        match = re.search(r"(http://127\.0\.0\.1:\d+/)", line)
        assert match, f"unexpected setup GUI startup output: {line!r}"
        url = match.group(1).rstrip("/")

        html = urllib.request.urlopen(url + "/", timeout=5).read().decode("utf-8")
        token_match = re.search(r'const SETUP_TOKEN = "([^"]+)";', html)
        assert token_match is not None
        token = token_match.group(1)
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
        assert payload["library_extras"] == ["pytorch"]
        assert payload["guard_extras"] == []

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
        saved_text = config.read_text(encoding="utf-8")
        assert 'venv = "/' in saved_text or 'venv = "' in saved_text
        assert "cpu_torch = true" in saved_text
        assert 'pip_args = ["--timeout", "5"]' in saved_text

        # Run the real install pipeline without touching packages so the test is fast.
        install_payload = dict(
            payload,
            venv=str(ROOT / ".venv"),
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

        quit_result = _post(url, token, "/api/quit", {})
        assert quit_result["ok"] is True
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
