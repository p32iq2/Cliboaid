from __future__ import annotations

import io
import struct

import pytest

from cliboaid_guard.watch_bridge import build_frame
from cliboaid_guard.watch_protocol import (
    FRAME_HEADER,
    encode_frame,
    is_supported_text_mime,
    read_frame,
)


class UnreadableStream:
    def read(self, _n=-1):
        raise AssertionError("stdin must not be read for skipped clipboard events")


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


def test_supported_text_mimes():
    assert is_supported_text_mime("text/plain")
    assert is_supported_text_mime("text/plain;charset=utf-8")
    assert is_supported_text_mime("UTF8_STRING")
    assert not is_supported_text_mime("text/html")
    assert not is_supported_text_mime("image/png")
    assert not is_supported_text_mime(None)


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


def test_bridge_reads_text_content():
    meta, content = decode_single(
        build_frame(
            {"CLIPBOARD_STATE": "data", "CLIPBOARD_TYPE": "text/plain;charset=utf-8"},
            io.BytesIO("My password is hunter2".encode("utf-8")),
        )
    )
    assert meta["kind"] == "text"
    assert content == b"My password is hunter2"
