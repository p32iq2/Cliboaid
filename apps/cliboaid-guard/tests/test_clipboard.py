from __future__ import annotations

import io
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
from cliboaid_guard.watch_protocol import read_frame


def write_executable(path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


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

    bad = tmp_path / "bad"
    write_executable(bad, "#!/bin/sh\necho 'weird'\n")
    with pytest.raises(ClipboardError, match="Could not determine"):
        check_wl_clipboard_version(str(bad))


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
    assert event_from_frame({"kind": "sensitive_hint", "mime": "image/png"}).kind == "sensitive_hint"
    assert event_from_frame({"kind": "non_text", "mime": "image/png"}).kind == "non_text"
    assert event_from_frame({"kind": "empty"}, b"").kind == "empty"
    assert event_from_frame({"kind": "unknown"}, b"") is None


def test_wayland_backend_watch_skips_initial_and_reports_events(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_executable(wl_copy, "#!/bin/sh\ncat >/dev/null\n")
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


def test_wayland_write_passes_content_via_stdin_not_argv(tmp_path):
    stdin_file = tmp_path / "stdin.bin"
    argv_file = tmp_path / "argv.txt"
    wl_copy = tmp_path / "wl-copy"
    script = f"""#!{sys.executable}
import sys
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
    write_executable(wl_copy, "#!/bin/sh\ncat >/dev/null\nexit 1\n")
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste), wl_copy_path=str(wl_copy)
    )
    with pytest.raises(ClipboardError, match="Could not replace"):
        backend.write_text("My password is [REDACTED]")


def test_watch_bridge_self_test_frame():
    result = subprocess.run(
        [sys.executable, "-m", "cliboaid_guard.watch_bridge", "--self-test"],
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
    write_executable(wl_copy, "#!/bin/sh\ncat >/dev/null\n")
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
    write_executable(wl_copy, "#!/bin/sh\ncat >/dev/null\n")
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=str(tmp_path / "missing-python"),
    )
    with pytest.raises(ClipboardError, match="helper could not be started"):
        backend.start(lambda _event: None, lambda _message: None)


def test_wayland_watcher_protocol_error_terminates_process(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_executable(wl_copy, "#!/bin/sh\ncat >/dev/null\n")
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


def test_wayland_late_first_frame_is_processed(tmp_path):
    wl_copy = tmp_path / "wl-copy"
    write_executable(wl_copy, "#!/bin/sh\ncat >/dev/null\n")
    wl_paste = tmp_path / "wl-paste"
    script = f"""#!{sys.executable}
import json, struct, sys, time
if "--version" in sys.argv:
    print("wl-clipboard 2.3.0")
    sys.exit(0)
time.sleep(0.3)
meta = json.dumps({{"kind": "text", "mime": "text/plain"}}).encode("utf-8")
content = b"late text"
sys.stdout.buffer.write(struct.pack("!II", len(meta), len(content)) + meta + content)
sys.stdout.buffer.flush()
time.sleep(10)
"""
    write_executable(wl_paste, script)
    backend = WaylandClipboardBackend(
        wl_paste_path=str(wl_paste),
        wl_copy_path=str(wl_copy),
        python_executable=sys.executable,
    )
    backend.initial_frame_grace = 0.05
    events: list[ClipboardEvent] = []
    received = threading.Event()

    def on_event(event: ClipboardEvent) -> None:
        events.append(event)
        received.set()

    backend.start(on_event, lambda _message: None)
    try:
        assert received.wait(timeout=5), "late first frame was dropped"
        assert events[0].kind == "text"
        assert events[0].text == "late text"
    finally:
        backend.stop()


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
