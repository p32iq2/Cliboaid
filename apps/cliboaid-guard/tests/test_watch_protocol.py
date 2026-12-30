from __future__ import annotations

import io
import json
import os
import struct
import time
from types import SimpleNamespace

import pytest

import cliboaid_guard.watch_bridge as watch_bridge
from cliboaid_guard.watch_bridge import build_frame
from cliboaid_guard.watch_protocol import (
    FRAME_HEADER,
    MAX_CONTENT_BYTES,
    FrameReadTimeout,
    encode_frame,
    is_supported_text_mime,
    read_frame,
    text_encoding_for_mime,
)


class UnreadableStream:
    def read(self, _n=-1):
        raise AssertionError("stdin must not be read for skipped clipboard events")


class NeverClosingStream:
    def read(self, _n=-1):
        time.sleep(5)
        return b""


def decode_single(frame: bytes) -> tuple[dict, bytes]:
    return read_frame(io.BytesIO(frame))


def test_frame_roundtrip_multiple():
    stream = io.BytesIO(encode_frame({"kind": "empty"}) + encode_frame({"kind": "text"}, b"secret"))
    assert read_frame(stream) == ({"kind": "empty"}, b"")
    assert read_frame(stream) == ({"kind": "text"}, b"secret")
    assert read_frame(stream) is None


def test_frame_truncated():
    frame = encode_frame({"kind": "text"}, b"hello")
    with pytest.raises(EOFError):
        read_frame(io.BytesIO(frame[:-1]))
    with pytest.raises(EOFError):
        read_frame(io.BytesIO(struct.pack("!I", 10)))  # partial header
    with pytest.raises(ValueError):
        read_frame(io.BytesIO(FRAME_HEADER.pack(100_000, 0)))


def test_frame_rejects_content_for_non_content_kinds_and_unknown_kinds():
    meta = json.dumps({"kind": "empty"}).encode("utf-8")
    frame = FRAME_HEADER.pack(len(meta), 3) + meta + b"abc"
    with pytest.raises(ValueError, match="content"):
        read_frame(io.BytesIO(frame))
    with pytest.raises(ValueError, match="content"):
        encode_frame({"kind": "empty"}, b"abc")
    unknown = json.dumps({"kind": "future-kind"}).encode("utf-8")
    unknown_frame = FRAME_HEADER.pack(len(unknown), 3) + unknown + b"abc"
    with pytest.raises(ValueError, match="content"):
        read_frame(io.BytesIO(unknown_frame))
    assert read_frame(io.BytesIO(encode_frame({"kind": "future-kind"}))) == (
        {"kind": "future-kind"},
        b"",
    )


def test_read_frame_discard_content_drains_stream_without_returning_it():
    frame = encode_frame({"kind": "text", "mime": "text/plain"}, b"baseline secret")
    stream = io.BytesIO(frame)
    meta, content = read_frame(stream, discard_content=True)
    assert meta["kind"] == "text"
    assert content == b""
    assert stream.tell() == len(frame)


def test_read_frame_stall_timeout_on_partial_header():
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(read_fd, "rb", buffering=0) as reader:
            os.write(write_fd, FRAME_HEADER.pack(2, 0)[:4])
            started = time.monotonic()
            with pytest.raises(FrameReadTimeout):
                read_frame(reader, stall_timeout=0.05)
            assert time.monotonic() - started < 1.0
    finally:
        os.close(write_fd)


def test_supported_text_mimes():
    assert is_supported_text_mime("text/plain")
    assert is_supported_text_mime("text/plain;charset=utf-8")
    assert is_supported_text_mime("text/plain; charset=\"UTF-8\"")
    assert is_supported_text_mime("text/plain;charset=us-ascii")
    assert is_supported_text_mime("text/plain;charset=ascii")
    assert is_supported_text_mime("UTF8_STRING")
    assert not is_supported_text_mime("text/plain;charset=iso-8859-1")
    assert not is_supported_text_mime("text/plain;charset=utf-16")
    assert not is_supported_text_mime("text/html")
    assert not is_supported_text_mime("image/png")
    assert not is_supported_text_mime(None)
    assert text_encoding_for_mime("text/plain;charset=utf-8") == "utf-8"
    assert text_encoding_for_mime("text/plain;charset=us-ascii") == "ascii"
    assert text_encoding_for_mime("text/plain") == "utf-8"
    assert text_encoding_for_mime("text/plain;charset=utf-16") is None


def test_bridge_skips_nil_without_reading_stdin():
    meta, content = decode_single(build_frame({"CLIPBOARD_STATE": "nil"}, UnreadableStream()))
    assert meta == {"kind": "empty"}
    assert content == b""


def test_bridge_skips_sensitive_hint_without_reading_stdin():
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "sensitive", "CLIPBOARD_TYPE": "text/plain;charset=utf-8"},
            UnreadableStream(),
        )
    )
    assert meta["kind"] == "sensitive_hint"
    assert meta["mime"] == "text/plain;charset=utf-8"
    assert content == b""


def test_bridge_skips_non_text_without_reading_stdin():
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": "image/png"},
            UnreadableStream(),
        )
    )
    assert meta["kind"] == "non_text"
    assert content == b""


@pytest.mark.parametrize(
    "mime",
    [
        "text/plain;charset=iso-8859-1",
        "text/plain;charset=utf-16",
        "text/html",
    ],
)
def test_bridge_rejects_unsupported_declared_mime_without_reading_stdin(mime):
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": mime},
            UnreadableStream(),
        )
    )
    assert meta["kind"] == "non_text"
    assert content == b""


def test_bridge_reads_text_content():
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": "text/plain;charset=utf-8"},
            io.BytesIO("My password is hunter2".encode("utf-8")),
        )
    )
    assert meta["kind"] == "text"
    assert content == b"My password is hunter2"


def test_bridge_reads_declared_us_ascii_text():
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": "text/plain;charset=us-ascii"},
            io.BytesIO(b"plain ascii"),
        )
    )
    assert meta["kind"] == "text"
    assert content == b"plain ascii"


def test_bridge_declared_text_rejects_nul_and_wrong_encoding():
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": "text/plain;charset=utf-8"},
            io.BytesIO(b"a\x00b"),
        )
    )
    assert meta["kind"] == "non_text"
    assert content == b""
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": "text/plain;charset=us-ascii"},
            io.BytesIO("é".encode("utf-8")),
        )
    )
    assert meta["kind"] == "non_text"
    assert content == b""
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": "text/plain;charset=utf-8"},
            io.BytesIO(b"a\x01b"),
        )
    )
    assert meta["kind"] == "non_text"
    assert content == b""


def test_bridge_wl_clipboard_230_without_clipboard_type_infers_text():
    # wl-clipboard 2.3.0 sets CLIPBOARD_STATE but not CLIPBOARD_TYPE.
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data"},
            io.BytesIO("My password is hunter2".encode("utf-8")),
        )
    )
    assert meta["kind"] == "text"
    assert meta["mime"] == "text/plain;charset=utf-8"
    assert content == b"My password is hunter2"


@pytest.mark.parametrize(
    "payload",
    [
        b"\xff\xfe",
        b"text\x00binary",
        b"control\x01bytes",
        b"file:///tmp/secret-a\nfile:///tmp/secret-b\n",
        b"https://example.invalid/single-link\n",
        b'{"api_key": "secret"}',
        b'[{"api_key": "secret"}]',
        b"<svg xmlns='http://www.w3.org/2000/svg'></svg>",
        b"<?xml version='1.0'?><root/>",
        b"<!DOCTYPE html><html><body>secret</body></html>",
    ],
)
def test_bridge_wl_clipboard_230_missing_type_rejects_non_text_patterns(payload):
    meta, content = decode_single(
        build_frame({"CLIPBOARD_STATE": "data"}, io.BytesIO(payload))
    )
    assert meta["kind"] == "non_text"
    assert content == b""


@pytest.mark.parametrize(
    "payload",
    [
        b"\x00" * 11,
        b"<svg>" + b"x" * 20,
        b'{"a": "value"}' + b" " * 20,
        b"file:///tmp/large-uri-list\n" * 2,
    ],
)
def test_bridge_large_non_text_is_classified_non_text_not_oversized(payload):
    meta, content = decode_single(
        build_frame({"CLIPBOARD_STATE": "data"}, io.BytesIO(payload), max_bytes=10)
    )
    assert meta["kind"] == "non_text"
    assert content == b""


@pytest.mark.parametrize(
    "payload",
    [
        b"plain text with unicode \xc3\xa9",
        b"Visit https://example.invalid/single-link tomorrow",
        b"line one\nline two\n",
    ],
)
def test_bridge_wl_clipboard_230_missing_type_keeps_plain_text(payload):
    meta, content = decode_single(
        build_frame({"CLIPBOARD_STATE": "data"}, io.BytesIO(payload))
    )
    assert meta["kind"] == "text"
    assert content == payload


def test_bridge_clear_is_empty_without_reading_stdin():
    meta, content = decode_single(
        build_frame({"CLIPBOARD_STATE": "clear"}, UnreadableStream())
    )
    assert meta == {"kind": "empty"}
    assert content == b""


@pytest.mark.parametrize(
    "environ",
    [{}, {"CLIPBOARD_STATE": "future-state"}, {"CLIPBOARD_STATE": ""}],
)
def test_bridge_unknown_or_missing_state_fails_closed(environ):
    meta, content = decode_single(build_frame(environ, UnreadableStream()))
    assert meta["kind"] == "non_text"
    assert content == b""


@pytest.mark.parametrize(
    "environ",
    [
        {"CLIPBOARD_STATE": "data"},
        {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": "text/plain"},
    ],
)
def test_bridge_oversized_content_is_rejected_without_sending_bytes(environ):
    meta, content = decode_single(
        build_frame(environ, io.BytesIO(b"x" * 11), max_bytes=10)
    )
    assert meta["kind"] == "oversized"
    assert content == b""


def test_bridge_stdin_read_times_out_when_stream_never_closes():
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(read_fd, "rb", buffering=0) as reader:
            started = time.monotonic()
            with pytest.raises(FrameReadTimeout):
                build_frame(
                    {
                        "CLIPBOARD_STATE": "data",
                        "CLIPBOARD_TYPE": "text/plain;charset=utf-8",
                    },
                    reader,
                    timeout=0.05,
                )
            assert time.monotonic() - started < 1.0
    finally:
        os.close(write_fd)


def test_bridge_stdin_deadline_is_overall_not_reset_by_chunks():
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(read_fd, "rb", buffering=0) as reader:
            for _ in range(3):
                os.write(write_fd, b"a")
                time.sleep(0.03)
            with pytest.raises(FrameReadTimeout):
                build_frame(
                    {
                        "CLIPBOARD_STATE": "data",
                        "CLIPBOARD_TYPE": "text/plain;charset=utf-8",
                    },
                    reader,
                    timeout=0.05,
                )
    finally:
        os.close(write_fd)


def test_bridge_stdin_timeout_falls_back_to_alarm_for_non_fd_stream():
    started = time.monotonic()
    with pytest.raises(FrameReadTimeout):
        build_frame(
            {"CLIPBOARD_STATE": "data"},
            NeverClosingStream(),
            timeout=0.05,
        )
    assert time.monotonic() - started < 1.0


def test_helper_main_emits_helper_error_timeout_frame(monkeypatch):
    output = io.BytesIO()
    original_build_frame = watch_bridge.build_frame
    monkeypatch.setenv("CLIPBOARD_STATE", "data")
    monkeypatch.setenv("CLIPBOARD_TYPE", "text/plain;charset=utf-8")
    monkeypatch.setattr(watch_bridge, "_set_parent_death_signal", lambda: True)
    monkeypatch.setattr(
        watch_bridge,
        "build_frame",
        lambda environ, stream, timeout=None: original_build_frame(
            environ, stream, timeout=0.05
        ),
    )
    monkeypatch.setattr(watch_bridge.sys, "stdin", SimpleNamespace(buffer=NeverClosingStream()))
    monkeypatch.setattr(watch_bridge.sys, "stdout", SimpleNamespace(buffer=output))
    assert watch_bridge.main([]) == 1
    frame = read_frame(io.BytesIO(output.getvalue()))
    assert frame is not None
    meta, content = frame
    assert meta["kind"] == "helper_error"
    assert meta.get("reason") == "timeout"
    assert content == b""


def test_parent_death_signal_detects_parent_change(monkeypatch):
    import ctypes
    import signal

    calls: list[tuple[int, int]] = []

    class FakeLibc:
        def prctl(self, option, sig):
            calls.append((option, sig))
            return 0

    monkeypatch.setattr(watch_bridge.sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: FakeLibc())
    ppids = iter([4321, 1])
    monkeypatch.setattr(watch_bridge.os, "getppid", lambda: next(ppids))
    assert watch_bridge._set_parent_death_signal() is False
    assert calls == [(1, signal.SIGTERM)]


def test_parent_death_signal_succeeds_when_parent_unchanged(monkeypatch):
    import ctypes

    class FakeLibc:
        def prctl(self, _option, _sig):
            return 0

    monkeypatch.setattr(watch_bridge.sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: FakeLibc())
    ppids = iter([4321, 4321])
    monkeypatch.setattr(watch_bridge.os, "getppid", lambda: next(ppids))
    assert watch_bridge._set_parent_death_signal() is True


def test_parent_death_signal_rejects_already_reparented_ppid_one(monkeypatch):
    import ctypes

    calls: list[tuple[int, int]] = []

    class FakeLibc:
        def prctl(self, option, sig):
            calls.append((option, sig))
            return 0

    monkeypatch.setattr(watch_bridge.sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: FakeLibc())
    ppids = iter([1, 1])
    monkeypatch.setattr(watch_bridge.os, "getppid", lambda: next(ppids))
    assert watch_bridge._set_parent_death_signal() is False
    assert calls == []


def test_parent_death_exec_aborts_when_parent_changed(monkeypatch):
    monkeypatch.setattr(watch_bridge, "_set_parent_death_signal", lambda: False)
    assert watch_bridge._exec_with_parent_death(["true"]) == 1


def test_read_frame_rejects_oversized_content_length():
    header = FRAME_HEADER.pack(2, MAX_CONTENT_BYTES + 1)
    with pytest.raises(ValueError, match="content is too large"):
        read_frame(io.BytesIO(header))


def test_encode_frame_rejects_oversized_content():
    with pytest.raises(ValueError, match="content is too large"):
        encode_frame({"kind": "text"}, b"x" * (MAX_CONTENT_BYTES + 1))
