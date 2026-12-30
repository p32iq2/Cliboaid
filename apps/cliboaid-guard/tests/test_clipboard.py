from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import threading
import time

import pytest
from PySide6.QtCore import QMimeData
from PySide6.QtGui import QClipboard, QGuiApplication

import cliboaid_guard.clipboard as clipboard_module
from cliboaid_guard.clipboard import (
    ClipboardError,
    ClipboardEvent,
    ClipboardService,
    UnavailableClipboardBackend,
    WaylandClipboardBackend,
    X11ClipboardBackend,
    check_wl_clipboard_version,
    content_digest,
    create_clipboard_backend,
    event_from_frame,
    parse_wl_clipboard_version,
)
from cliboaid_guard.watch_protocol import encode_frame, read_frame


def write_executable(path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def write_wl_copy_stub(path, body: str = "cat >/dev/null\n") -> None:
    script = (
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        "  echo 'wl-clipboard 2.3.0'\n"
        "  exit 0\n"
        "fi\n"
        + body
    )
    write_executable(path, script)


def test_parse_wl_clipboard_version():
    assert parse_wl_clipboard_version("wl-clipboard 2.3.0") == (2, 3, 0)
    assert parse_wl_clipboard_version("wl-clipboard v2.10.4\n") == (2, 10, 4)
    assert parse_wl_clipboard_version("unknown") is None


def test_check_wl_clipboard_version(tmp_path):
    good = tmp_path / "good"
    write_executable(good, "#!/bin/sh\necho 'wl-clipboard 2.3.0'\n")
    assert check_wl_clipboard_version(str(good)) == (2, 3, 0)

    old = tmp_path / "old"
    write_executable(old, "#!/bin/sh\necho 'wl-clipboard 2.2.1'\n")
    with pytest.raises(ClipboardError, match="too old"):
        check_wl_clipboard_version(str(old))
    with pytest.raises(ClipboardError, match="wl-copy.*too old"):
        check_wl_clipboard_version(str(old), tool_name="wl-copy")

    bad = tmp_path / "bad"
    write_executable(bad, "#!/bin/sh\necho 'weird'\n")
    with pytest.raises(ClipboardError, match="Could not determine"):
        check_wl_clipboard_version(str(bad))
    with pytest.raises(ClipboardError, match="wl-copy"):
        check_wl_clipboard_version(str(bad), tool_name="wl-copy")


def test_event_from_frame():
    text = event_from_frame(
        {"kind": "text", "mime": "text/plain;charset=utf-8"}, b"secret"
    )
    assert text == ClipboardEvent(
        kind="text",
        text="secret",
        mime_type="text/plain;charset=utf-8",
        digest=content_digest("secret"),
    )
    assert event_from_frame({"kind": "text", "mime": "text/plain"}, b"\xff\xfe").kind == "non_text"
    assert event_from_frame({"kind": "text", "mime": "image/png"}, b"abc").kind == "non_text"
    assert event_from_frame({"kind": "text", "mime": "text/plain"}, b"").kind == "empty"
    assert event_from_frame({"kind": "text", "mime": "text/plain"}, b"a\x00b").kind == "non_text"
    assert event_from_frame(
        {"kind": "text", "mime": "text/plain;charset=iso-8859-1"}, b"abc"
    ).kind == "non_text"
    assert event_from_frame(
        {"kind": "text", "mime": "text/plain;charset=us-ascii"}, b"abc"
    ).text == "abc"
    assert event_from_frame(
        {"kind": "text", "mime": "text/plain;charset=us-ascii"}, "é".encode("utf-8")
    ).kind == "non_text"
    assert event_from_frame({"kind": "sensitive_hint", "mime": "image/png"}).kind == "sensitive_hint"
    assert event_from_frame({"kind": "non_text", "mime": "image/png"}).kind == "non_text"
    assert event_from_frame({"kind": "empty"}, b"").kind == "empty"
    assert event_from_frame({"kind": "self_test"}, b"") is None
    assert event_from_frame({"kind": "unknown"}, b"").kind == "helper_error"


def test_wayland_backend_watch_skips_initial_and_reports_events(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import json, struct, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
def frame(meta, content=b""):
    meta_bytes = json.dumps(meta).encode("utf-8")
    return struct.pack("!II", len(meta_bytes), len(content)) + meta_bytes + content
out = sys.stdout.buffer
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"pre-existing"))
out.flush()
time.sleep(0.15)
out.write(frame({{"kind": "sensitive_hint", "mime": "text/plain"}}))
out.write(frame({{"kind": "text", "mime": "text/plain;charset=utf-8"}}, b"new secret"))
out.write(frame({{"kind": "non_text", "mime": "image/png"}}))
out.flush()
time.sleep(10)
"""
    write_executable(wl_paste, script)

    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    events: list[ClipboardEvent] = []
    errors: list[str] = []
    received = threading.Event()

    def on_event(event: ClipboardEvent) -> None:
        events.append(event)
        if len(events) >= 3:
            received.set()

    backend.start(on_event, errors.append)
    try:
        assert received.wait(timeout=5), "watcher events did not arrive"
        assert errors == []
        assert [event.kind for event in events] == ["sensitive_hint", "text", "non_text"]
        assert events[1].text == "new secret"
        assert all(event.text != "pre-existing" for event in events)
    finally:
        backend.stop()


@pytest.fixture
def qclip_guard(qapp):
    clipboard = qapp.clipboard()
    old_mime = QMimeData()
    old_mime.setText("initial")
    clipboard.setMimeData(old_mime)
    qapp.processEvents()
    yield qapp
    clipboard.clear()


def test_x11_backend_reads_text_and_respects_password_hint(qclip_guard):
    backend = X11ClipboardBackend()
    events: list[ClipboardEvent] = []
    errors: list[str] = []
    backend.start(events.append, errors.append)
    try:
        mime = QMimeData()
        mime.setText("x11 secret")
        qclip_guard.clipboard().setMimeData(mime)
        qclip_guard.processEvents()
        assert events, "expected QClipboard change event"
        assert events[-1].kind == "text"
        assert events[-1].text == "x11 secret"
        assert events[-1].digest == content_digest("x11 secret")

        clear_events = len(events)
        hint_mime = QMimeData()
        hint_mime.setText("should never be read")
        hint_mime.setData("x-kde-passwordManagerHint", b"secret")
        qclip_guard.clipboard().setMimeData(hint_mime)
        qclip_guard.processEvents()
        new_events = events[clear_events:]
        assert new_events, "expected hint event"
        assert any(event.kind == "sensitive_hint" for event in new_events)
        assert all(event.text is None for event in new_events)
        assert errors == []

        image_mime = QMimeData()
        image_mime.setData("image/png", b"\x89PNG")
        qclip_guard.clipboard().setMimeData(image_mime)
        qclip_guard.processEvents()
        assert events[-1].kind == "non_text"
    finally:
        backend.stop()
        # Make sure write_text works while connected.
        backend.write_text("replacement")
        qclip_guard.processEvents()
        assert qclip_guard.clipboard().text() == "replacement"


def test_x11_coalesces_rapid_changes_to_latest(qclip_guard):
    backend = X11ClipboardBackend()
    events: list[ClipboardEvent] = []
    errors: list[str] = []
    backend.start(events.append, errors.append)
    try:
        first = QMimeData()
        first.setText("first")
        qclip_guard.clipboard().setMimeData(first)
        second = QMimeData()
        second.setText("second")
        qclip_guard.clipboard().setMimeData(second)
        qclip_guard.processEvents()
        assert len(events) == 1
        assert events[0].kind == "text"
        assert events[0].text == "second"
        assert errors == []
    finally:
        backend.stop()


def test_x11_multibyte_text_respects_byte_limit(monkeypatch):
    monkeypatch.setattr(clipboard_module, "MAX_CONTENT_BYTES", 4)
    backend = X11ClipboardBackend()
    mime = QMimeData()
    mime.setText("ééé")  # 3 characters, 6 UTF-8 bytes
    event = backend._handle_mime(mime)
    assert event.kind == "oversized"
    assert event.text is None


def test_x11_allocation_error_is_reported(qclip_guard, monkeypatch):
    backend = X11ClipboardBackend()
    events: list[ClipboardEvent] = []
    errors: list[str] = []
    backend.start(events.append, errors.append)
    try:
        def raise_memory_error(_mime):
            raise MemoryError()

        monkeypatch.setattr(backend, "_handle_mime", raise_memory_error)
        mime = QMimeData()
        mime.setText("x")
        qclip_guard.clipboard().setMimeData(mime)
        qclip_guard.processEvents()
        assert events == []
        assert errors
        assert "too large" in errors[-1]
    finally:
        backend.stop()


def test_wayland_write_passes_content_via_stdin_not_argv(tmp_path):
    stdin_file = tmp_path / "stdin.bin"
    argv_file = tmp_path / "argv.txt"
    wl_copy = tmp_path / "wl-copy"
    script = f"""#!{sys.executable}
import sys
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
open({str(argv_file)!r}, "w").write(repr(sys.argv))
open({str(stdin_file)!r}, "wb").write(sys.stdin.buffer.read())
"""
    write_executable(wl_copy, script)
    wl_paste = tmp_path / "wl-paste"
    write_executable(wl_paste, "#!/bin/sh\necho 'wl-clipboard 2.3.0'\n")
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste), wl_copy_path=str(wl_copy)
    )
    secret_redacted = "My password is [REDACTED]"
    backend.write_text(secret_redacted)
    assert stdin_file.read_bytes() == secret_redacted.encode("utf-8")
    assert "REDACTED" not in argv_file.read_text(encoding="utf-8")


def test_wayland_write_reports_wl_copy_failure(tmp_path):
    wl_paste = tmp_path / "wl-paste"
    write_executable(wl_paste, "#!/bin/sh\necho 'wl-clipboard 2.3.0'\n")
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy, "cat >/dev/null\nexit 1\n")
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste), wl_copy_path=str(wl_copy)
    )
    with pytest.raises(ClipboardError, match="Could not replace"):
        backend.write_text("My password is [REDACTED]")


def test_wayland_write_sanitizes_env_and_keeps_wayland_vars(tmp_path, monkeypatch):
    env_file = tmp_path / "env.json"
    wl_copy = tmp_path / "wl-copy"
    script = f"""#!{sys.executable}
import json, os, sys
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
sys.stdin.buffer.read()
keys = ["PYTHONPATH", "CLIPBOARD_STATE", "CLIPBOARD_TYPE", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "LANG"]
open({str(env_file)!r}, "w", encoding="utf-8").write(json.dumps({{key: os.environ.get(key) for key in keys}}))
"""
    write_executable(wl_copy, script)
    monkeypatch.setenv("PYTHONPATH", "/shadow")
    monkeypatch.setenv("CLIPBOARD_STATE", "data")
    monkeypatch.setenv("CLIPBOARD_TYPE", "text/plain")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-test")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    monkeypatch.setenv("LANG", "C.UTF-8")
    backend = WaylandClipboardBackend(
        wl_paste_path=str(tmp_path / "wl-paste"), wl_copy_path=str(wl_copy)
    )
    backend.write_text("secret")
    env = json.loads(env_file.read_text(encoding="utf-8"))
    assert env["PYTHONPATH"] is None
    assert env["CLIPBOARD_STATE"] is None
    assert env["CLIPBOARD_TYPE"] is None
    assert env["WAYLAND_DISPLAY"] == "wayland-test"
    assert env["XDG_RUNTIME_DIR"] == "/run/user/1000"
    assert env["LANG"] == "C.UTF-8"


def test_wayland_command_is_isolated_and_env_sanitized(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/shadow")
    monkeypatch.setenv("CLIPBOARD_STATE", "data")
    monkeypatch.setenv("CLIPBOARD_TYPE", "text/plain")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-test")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    monkeypatch.setenv("LANG", "C.UTF-8")
    backend = WaylandClipboardBackend(
        wl_paste_path="/usr/bin/wl-paste",
        wl_copy_path="/usr/bin/wl-copy",
        python_executable="/venv/bin/python",
    )
    command = backend._watch_command("/usr/bin/wl-paste")
    assert command == [
        "/venv/bin/python",
        "-I",
        "-m",
        "cliboaid_guard.watch_bridge",
        "--parent-death-exec",
        "/usr/bin/wl-paste",
        "--watch",
        "/venv/bin/python",
        "-I",
        "-m",
        "cliboaid_guard.watch_bridge",
    ]
    env = clipboard_module._helper_environment()
    assert "PYTHONPATH" not in env
    assert "CLIPBOARD_STATE" not in env
    assert "CLIPBOARD_TYPE" not in env
    assert env["WAYLAND_DISPLAY"] == "wayland-test"
    assert env["XDG_RUNTIME_DIR"] == "/run/user/1000"
    assert env["LANG"] == "C.UTF-8"


def test_wayland_self_test_helper_uses_isolated_python(monkeypatch):
    captured: list[list[str]] = []

    def fake_run(command, **kwargs):
        captured.append(list(command))
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=encode_frame({"kind": "self_test"}),
            stderr=b"",
        )

    monkeypatch.setattr(clipboard_module.subprocess, "run", fake_run)
    monkeypatch.setenv("PYTHONPATH", "/shadow")
    backend = WaylandClipboardBackend(python_executable="/venv/bin/python")
    backend._self_test_helper()
    assert captured == [
        [
            "/venv/bin/python",
            "-I",
            "-m",
            "cliboaid_guard.watch_bridge",
            "--self-test",
        ]
    ]


def test_wayland_start_checks_wl_copy_version_when_path_differs(tmp_path):
    wl_paste = tmp_path / "wl-paste"
    write_executable(wl_paste, "#!/bin/sh\necho 'wl-clipboard 2.3.0'\n")
    wl_copy = tmp_path / "wl-copy"
    write_executable(
        wl_copy,
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo \'wl-clipboard 2.2.0\'; exit 0; fi\n'
        "cat >/dev/null\n",
    )
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste), wl_copy_path=str(wl_copy)
    )
    with pytest.raises(ClipboardError, match="too old"):
        backend.start(lambda _event: None, lambda _message: None)


def test_watch_bridge_self_test_frame():
    result = subprocess.run(
        [sys.executable, "-I", "-m", "cliboaid_guard.watch_bridge", "--self-test"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0
    frame = read_frame(io.BytesIO(result.stdout))
    assert frame == ({"kind": "self_test"}, b"")


def test_wayland_real_helper_missing_clipboard_type_integration(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import os, subprocess, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
idx = sys.argv.index("--watch")
cmd = sys.argv[idx + 1 :]
env = dict(os.environ)
env["CLIPBOARD_STATE"] = "data"
env.pop("CLIPBOARD_TYPE", None)
out = sys.stdout.buffer
for payload in (b"pre-existing", b"My password is hunter2"):
    result = subprocess.run(cmd, input=payload, env=env, capture_output=True)
    out.write(result.stdout)
    out.flush()
    time.sleep(0.05)
time.sleep(10)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    events: list[ClipboardEvent] = []
    errors: list[str] = []
    received = threading.Event()

    def on_event(event: ClipboardEvent) -> None:
        events.append(event)
        received.set()

    backend.start(on_event, errors.append)
    try:
        assert received.wait(timeout=5), "helper fallback frame did not arrive"
        assert errors == []
        assert events[-1].kind == "text"
        assert events[-1].text == "My password is hunter2"
        assert all(event.text != "pre-existing" for event in events)
    finally:
        backend.stop()


def test_wayland_helper_startup_check_failure(tmp_path):
    wl_paste = tmp_path / "wl-paste"
    write_executable(wl_paste, "#!/bin/sh\necho 'wl-clipboard 2.3.0'\n")
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=str(tmp_path / "missing-python"),
    )
    with pytest.raises(ClipboardError, match="helper could not be started"):
        backend.start(lambda _event: None, lambda _message: None)


def test_wayland_watcher_protocol_error_terminates_process(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    pid_file = tmp_path / "watcher.pid"
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import os, struct, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
open({str(pid_file)!r}, "w").write(str(os.getpid()))
sys.stdout.buffer.write(struct.pack("!II", 100000, 0))
sys.stdout.buffer.flush()
time.sleep(30)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    backend.restart_backoff_initial = 0.02
    errors: list[str] = []
    error_event = threading.Event()

    def on_error(message: str) -> None:
        errors.append(message)
        error_event.set()

    backend.start(lambda _event: None, on_error)
    try:
        assert error_event.wait(timeout=5), "watcher error was not reported"
        assert any("protocol failed" in message for message in errors)
        deadline = time.monotonic() + 3
        while backend._started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert backend._started is False
        pid = int(pid_file.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        else:
            pytest.fail("watcher process was not terminated after protocol error")
    finally:
        backend.stop()


def test_wayland_late_first_frame_is_baseline_and_skipped(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import json, struct, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
def frame(meta, content=b""):
    meta_bytes = json.dumps(meta).encode("utf-8")
    return struct.pack("!II", len(meta_bytes), len(content)) + meta_bytes + content
time.sleep(0.3)
out = sys.stdout.buffer
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"late baseline"))
out.flush()
time.sleep(0.1)
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"real copy"))
out.flush()
time.sleep(10)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    events: list[ClipboardEvent] = []
    received = threading.Event()

    def on_event(event: ClipboardEvent) -> None:
        events.append(event)
        received.set()

    backend.start(on_event, lambda _message: None)
    try:
        assert received.wait(timeout=5), "second frame was not delivered"
        assert events[0].kind == "text"
        assert events[0].text == "real copy"
        assert all(event.text != "late baseline" for event in events)
    finally:
        backend.stop()


def test_wayland_early_genuine_copy_after_baseline_is_processed(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import json, struct, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
def frame(meta, content=b""):
    meta_bytes = json.dumps(meta).encode("utf-8")
    return struct.pack("!II", len(meta_bytes), len(content)) + meta_bytes + content
out = sys.stdout.buffer
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"baseline"))
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"early copy"))
out.flush()
time.sleep(10)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    events: list[ClipboardEvent] = []
    received = threading.Event()

    def on_event(event: ClipboardEvent) -> None:
        events.append(event)
        received.set()

    backend.start(on_event, lambda _message: None)
    try:
        assert received.wait(timeout=5), "early genuine copy was dropped"
        assert events[0].text == "early copy"
        assert all(event.text != "baseline" for event in events)
    finally:
        backend.stop()


def test_wayland_supervisor_restarts_after_watcher_exits(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    count_file = tmp_path / "invocations"
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import json, os, struct, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
def frame(meta, content=b""):
    meta_bytes = json.dumps(meta).encode("utf-8")
    return struct.pack("!II", len(meta_bytes), len(content)) + meta_bytes + content
idx_path = {str(count_file)!r}
idx = int(open(idx_path).read()) if os.path.exists(idx_path) else 0
open(idx_path, "w").write(str(idx + 1))
out = sys.stdout.buffer
if idx == 0:
    out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"baseline-first"))
    out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"first watcher event"))
    out.flush()
    sys.exit(0)
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"baseline-second"))
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"second watcher event"))
out.flush()
time.sleep(30)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    backend.restart_backoff_initial = 0.05
    events: list[ClipboardEvent] = []
    errors: list[str] = []
    received = threading.Event()

    def on_event(event: ClipboardEvent) -> None:
        events.append(event)
        if len(events) >= 2:
            received.set()

    backend.start(on_event, errors.append)
    try:
        assert received.wait(timeout=5), "restarted watcher did not deliver events"
        assert errors == []
        assert [event.text for event in events] == [
            "first watcher event",
            "second watcher event",
        ]
        assert int(count_file.read_text()) >= 2
    finally:
        backend.stop()


def test_wayland_stop_prevents_supervisor_restart(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    count_file = tmp_path / "invocations"
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import os, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
idx_path = {str(count_file)!r}
idx = int(open(idx_path).read()) if os.path.exists(idx_path) else 0
open(idx_path, "w").write(str(idx + 1))
sys.exit(0)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    backend.restart_backoff_initial = 0.3
    errors: list[str] = []
    backend.start(lambda _event: None, errors.append)
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if count_file.exists() and count_file.read_text() == "1":
                break
            time.sleep(0.01)
        else:
            pytest.fail("watcher never started")
    finally:
        backend.stop()
    time.sleep(0.5)
    assert count_file.read_text() == "1"
    assert errors == []


def test_wayland_stalled_watcher_is_terminated_and_restarted(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    count_file = tmp_path / "invocations"
    pids_file = tmp_path / "pids"
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import json, os, struct, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
def frame(meta, content=b""):
    meta_bytes = json.dumps(meta).encode("utf-8")
    return struct.pack("!II", len(meta_bytes), len(content)) + meta_bytes + content
idx_path = {str(count_file)!r}
idx = int(open(idx_path).read()) if os.path.exists(idx_path) else 0
open(idx_path, "w").write(str(idx + 1))
with open({str(pids_file)!r}, "a") as handle:
    handle.write(str(os.getpid()) + "\\n")
out = sys.stdout.buffer
if idx == 0:
    out.write(struct.pack("!II", 2, 0)[:4])
    out.flush()
    time.sleep(30)
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"baseline"))
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"after stall"))
out.flush()
time.sleep(30)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    backend.frame_stall_timeout = 0.2
    backend.restart_backoff_initial = 0.05
    events: list[ClipboardEvent] = []
    errors: list[str] = []
    received = threading.Event()

    def on_event(event: ClipboardEvent) -> None:
        events.append(event)
        received.set()

    backend.start(on_event, errors.append)
    try:
        assert received.wait(timeout=5), "watcher was not restarted after stall"
        assert errors == []
        assert events[-1].text == "after stall"
        first_pid = int(pids_file.read_text().splitlines()[0])
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                os.kill(first_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        else:
            pytest.fail("stalled watcher process was not terminated")
    finally:
        backend.stop()


def test_wayland_watcher_does_not_retain_clipboard_content_in_locals(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    wl_paste = tmp_path / "wl-paste"
    baseline_secret = "BASELINE_PRIVATE_UNIQUE_9f8e7d"
    event_secret = "EVENT_PRIVATE_UNIQUE_1a2b3c"
    script = f"""#!{sys.executable}
import json, struct, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
def frame(meta, content=b""):
    meta_bytes = json.dumps(meta).encode("utf-8")
    return struct.pack("!II", len(meta_bytes), len(content)) + meta_bytes + content
out = sys.stdout.buffer
out.write(frame({{"kind": "text", "mime": "text/plain"}}, {baseline_secret.encode()!r}))
out.write(frame({{"kind": "text", "mime": "text/plain"}}, {event_secret.encode()!r}))
out.flush()
time.sleep(30)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    events: list[ClipboardEvent] = []
    received = threading.Event()

    def on_event(event: ClipboardEvent) -> None:
        events.append(event)
        received.set()

    backend.start(on_event, lambda _message: None)
    try:
        assert received.wait(timeout=5), "event was not delivered"
        assert [event.text for event in events] == [event_secret]
        watcher = backend._watcher_thread
        assert watcher is not None
        frames = sys._current_frames()
        deadline = time.monotonic() + 3
        watcher_frame = None
        while time.monotonic() < deadline:
            frame_obj = frames.get(watcher.ident)
            if frame_obj is not None:
                names = []
                current = frame_obj
                while current is not None:
                    names.append(current.f_code.co_name)
                    current = current.f_back
                if "read_some" in names and "_watch_session" in names:
                    watcher_frame = frame_obj
                    break
            time.sleep(0.02)
            frames = sys._current_frames()
        assert watcher_frame is not None, "watcher did not block on next frame"
        found: list[tuple[str, str]] = []
        current = watcher_frame
        while current is not None:
            for name, value in current.f_locals.items():
                values = [value]
                if isinstance(value, (list, tuple, set)):
                    values = list(value)
                elif isinstance(value, dict):
                    values = list(value.keys()) + list(value.values())
                for item in values:
                    if isinstance(item, (str, bytes)):
                        text = item.decode("utf-8", errors="ignore") if isinstance(item, bytes) else item
                        if baseline_secret in text or event_secret in text:
                            found.append((current.f_code.co_name, name))
            current = current.f_back
        assert found == []
    finally:
        backend.stop()


def test_wayland_async_writes_are_serialized_and_stale_rejected(tmp_path, qtbot):
    wl_copy = tmp_path / "wl-copy"
    log_file = tmp_path / "copy.log"
    clipboard_file = tmp_path / "clipboard.txt"
    script = f"""#!{sys.executable}
import sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
data = sys.stdin.buffer.read().decode("utf-8")
with open({str(log_file)!r}, "a", encoding="utf-8") as handle:
    handle.write("start:" + data + "\\n")
time.sleep(0.12)
with open({str(clipboard_file)!r}, "w", encoding="utf-8") as handle:
    handle.write(data)
with open({str(log_file)!r}, "a", encoding="utf-8") as handle:
    handle.write("end:" + data + "\\n")
"""
    write_executable(wl_copy, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(tmp_path / "wl-paste"), wl_copy_path=str(wl_copy)
    )
    service = ClipboardService(backend)
    results: list[tuple[int, bool, str]] = []
    service.write_finished.connect(
        lambda token, ok, message: results.append((token, ok, message))
    )
    service.write_text_async(1, "first")
    service.write_text_async(2, "second")
    service.write_text_async(3, "third")
    try:
        qtbot.waitUntil(lambda: len({item[0] for item in results}) >= 3, timeout=5000)
        by_token = {token: (ok, message) for token, ok, message in results}
        assert by_token[3][0] is True
        assert by_token[1][0] is False
        assert by_token[2][0] is False
        assert "superseded" in by_token[1][1]
        assert "superseded" in by_token[2][1]
        assert clipboard_file.read_text(encoding="utf-8") == "third"
        lines = log_file.read_text(encoding="utf-8").splitlines()
        active = 0
        max_active = 0
        for line in lines:
            if line.startswith("start:"):
                active += 1
                max_active = max(max_active, active)
            elif line.startswith("end:"):
                active -= 1
        assert max_active == 1
        assert active == 0
    finally:
        service.stop()


def test_wayland_service_stop_cancels_and_joins_inflight_write(tmp_path, qtbot):
    wl_copy = tmp_path / "wl-copy"
    started_file = tmp_path / "started"
    log_file = tmp_path / "copy.log"
    script = f"""#!{sys.executable}
import os, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
data = sys.stdin.buffer.read().decode("utf-8")
open({str(started_file)!r}, "w").write(str(os.getpid()))
with open({str(log_file)!r}, "a", encoding="utf-8") as handle:
    handle.write("start:" + data + "\\n")
time.sleep(30)
"""
    write_executable(wl_copy, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(tmp_path / "wl-paste"), wl_copy_path=str(wl_copy)
    )
    service = ClipboardService(backend)
    results: list[tuple[int, bool, str]] = []
    service.write_finished.connect(
        lambda token, ok, message: results.append((token, ok, message))
    )
    service.write_text_async(11, "slow")
    qtbot.waitUntil(lambda: started_file.exists(), timeout=5000)
    service.write_text_async(12, "queued")
    started = time.monotonic()
    service.stop()
    elapsed = time.monotonic() - started
    # The fake wl-copy sleeps 30s; stop must cancel it rather than wait.
    # Keep headroom for CPU-loaded CI while staying safely below 30s.
    assert elapsed < 8.0
    qtbot.waitUntil(lambda: len({item[0] for item in results}) >= 2, timeout=5000)
    by_token = {token: (ok, message) for token, ok, message in results}
    assert by_token[11][0] is False
    assert "cancelled" in by_token[11][1]
    assert by_token[12][0] is False
    assert "cancelled" in by_token[12][1]
    worker = service._write_worker
    assert worker is None or not worker.is_alive()
    log_lines = log_file.read_text(encoding="utf-8").splitlines()
    assert log_lines == ["start:slow"]
    pid = int(started_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        pytest.fail("wl-copy process was not terminated during stop")


def test_x11_rejects_nul_and_disallowed_controls_but_keeps_whitespace():
    class FakeMime:
        def __init__(self, text):
            self._text = text

        def formats(self):
            return ["text/plain"]

        def hasText(self):
            return True

        def text(self):
            return self._text

    backend = X11ClipboardBackend()
    nul_event = backend._handle_mime(FakeMime("before\x00after"))
    assert nul_event.kind == "non_text"
    assert nul_event.text is None
    control_event = backend._handle_mime(FakeMime("before\x01after"))
    assert control_event.kind == "non_text"
    assert control_event.text is None
    whitespace_event = backend._handle_mime(FakeMime("line 1\n\tline 2\r\n"))
    assert whitespace_event.kind == "text"
    assert whitespace_event.text == "line 1\n\tline 2\r\n"


def test_x11_utf8_digest_matches_content_digest_at_byte_boundary():
    text = "é" * 10  # 10 characters, 20 UTF-8 bytes
    assert X11ClipboardBackend._utf8_digest_within_limit(text, 20) == content_digest(text)
    assert X11ClipboardBackend._utf8_digest_within_limit(text, 19) is None
    ascii_text = "a" * 100
    assert X11ClipboardBackend._utf8_digest_within_limit(
        ascii_text, 100
    ) == content_digest(ascii_text)
    assert X11ClipboardBackend._utf8_digest_within_limit(ascii_text, 99) is None


def test_wayland_drain_stderr_bounds_overlong_lines():
    backend = WaylandClipboardBackend()
    payload = b"A" * 10000 + b"\n" + b"B" * 5000 + b"\n" + b"short\n"
    backend._drain_stderr(io.BytesIO(payload))
    assert list(backend._stderr_tail) == [
        "A" * 200,
        "B" * 200,
        "short",
    ]
    assert all(len(line) <= 200 for line in backend._stderr_tail)


def test_wayland_repeated_helper_error_exit_reaches_permanent_error(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    count_file = tmp_path / "invocations"
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import json, os, struct, sys
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
def frame(meta, content=b""):
    meta_bytes = json.dumps(meta).encode("utf-8")
    return struct.pack("!II", len(meta_bytes), len(content)) + meta_bytes + content
idx_path = {str(count_file)!r}
idx = int(open(idx_path).read()) if os.path.exists(idx_path) else 0
open(idx_path, "w").write(str(idx + 1))
out = sys.stdout.buffer
out.write(frame({{"kind": "text", "mime": "text/plain"}}, b"baseline"))
out.write(frame({{"kind": "helper_error", "reason": "timeout"}}))
out.flush()
sys.exit(0)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    backend.max_consecutive_failures = 2
    backend.restart_backoff_initial = 0.01
    error_event = threading.Event()
    errors: list[str] = []
    events: list[ClipboardEvent] = []

    def on_error(message: str) -> None:
        errors.append(message)
        error_event.set()

    backend.start(events.append, on_error)
    try:
        assert error_event.wait(timeout=5), "helper_error loop never hit permanent error"
        assert errors
        assert any(event.kind == "helper_error" for event in events)
        assert int(count_file.read_text()) == 3
        deadline = time.monotonic() + 3
        while backend._started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert backend._started is False
    finally:
        backend.stop()


def test_wayland_concurrent_start_is_idempotent(tmp_path, monkeypatch):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    count_file = tmp_path / "invocations"
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
with open({str(count_file)!r}, "a") as handle:
    handle.write("x")
time.sleep(30)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    original_self_test = backend._self_test_helper

    def slow_self_test():
        original_self_test()
        time.sleep(0.1)

    monkeypatch.setattr(backend, "_self_test_helper", slow_self_test)
    barrier = threading.Barrier(3)
    start_errors: list[Exception] = []

    def do_start():
        barrier.wait()
        try:
            backend.start(lambda _event: None, lambda _message: None)
        except Exception as exc:  # pragma: no cover - asserted empty
            start_errors.append(exc)

    threads = [threading.Thread(target=do_start) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    try:
        assert start_errors == []
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not count_file.exists():
            time.sleep(0.02)
        assert count_file.exists()
        time.sleep(0.15)
        assert count_file.read_text() == "x"
        assert backend._started is True
    finally:
        backend.stop()


def test_wayland_stop_during_start_cancels_watcher(tmp_path, monkeypatch):
    wl_copy = tmp_path / "wl-copy"
    write_wl_copy_stub(wl_copy)
    count_file = tmp_path / "invocations"
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
with open({str(count_file)!r}, "a") as handle:
    handle.write("x")
time.sleep(30)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    entered_self_test = threading.Event()

    def slow_self_test():
        entered_self_test.set()
        time.sleep(0.15)

    monkeypatch.setattr(backend, "_self_test_helper", slow_self_test)
    start_errors: list[Exception] = []

    def do_start():
        try:
            backend.start(lambda _event: None, lambda _message: None)
        except Exception as exc:  # pragma: no cover - asserted empty
            start_errors.append(exc)

    start_thread = threading.Thread(target=do_start)
    start_thread.start()
    assert entered_self_test.wait(timeout=3), "start never reached self-test"
    stop_thread = threading.Thread(target=backend.stop)
    stop_thread.start()
    start_thread.join(timeout=5)
    stop_thread.join(timeout=5)
    assert not start_thread.is_alive()
    assert not stop_thread.is_alive()
    assert start_errors == []
    assert backend._started is False
    time.sleep(0.2)
    assert not count_file.exists()


def test_threaded_service_processes_sequential_writes(qtbot):
    class FakeThreadedBackend:
        name = "fake-wayland"
        can_write_in_thread = True

        def __init__(self):
            self.writes: list[str] = []

        def start(self, on_event, on_error):
            pass

        def stop(self):
            pass

        def write_text(self, text: str):
            self.writes.append(text)

    backend = FakeThreadedBackend()
    service = ClipboardService(backend)
    results: list[tuple[int, bool, str]] = []
    service.write_finished.connect(
        lambda token, ok, message: results.append((token, ok, message))
    )
    try:
        service.write_text_async(1, "first")
        qtbot.waitUntil(lambda: any(t == 1 for t, _, _ in results), timeout=2000)
        service.write_text_async(2, "second")
        qtbot.waitUntil(lambda: any(t == 2 for t, _, _ in results), timeout=2000)
        by_token = {token: (ok, message) for token, ok, message in results}
        assert by_token[1] == (True, "")
        assert by_token[2] == (True, "")
        assert backend.writes == ["first", "second"]
    finally:
        service.stop()


def test_x11_oversized_text_event(monkeypatch):
    monkeypatch.setattr(clipboard_module, "MAX_CONTENT_BYTES", 4)
    backend = X11ClipboardBackend()
    mime = QMimeData()
    mime.setText("abcdef")
    event = backend._handle_mime(mime)
    assert event.kind == "oversized"
    assert event.text is None


def test_create_backend_and_unavailable_service_errors(qtbot):
    assert isinstance(create_clipboard_backend("wayland"), WaylandClipboardBackend)
    assert isinstance(create_clipboard_backend("wayland-egl"), WaylandClipboardBackend)
    assert isinstance(create_clipboard_backend("xcb"), X11ClipboardBackend)
    unavailable = create_clipboard_backend("offscreen")
    assert isinstance(unavailable, UnavailableClipboardBackend)
    service = ClipboardService(unavailable)
    with qtbot.waitSignal(service.error_occurred, timeout=1000) as blocker:
        service.start()
    assert "not supported" in blocker.args[0]
    with pytest.raises(ClipboardError):
        service.write_text("x")
