from __future__ import annotations

import io
import struct

import pytest

from cliboaid_guard.watch_bridge import build_frame
from cliboaid_guard.watch_protocol import (
    FRAME_HEADER,
    MAX_CONTENT_BYTES,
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


@pytest.mark.parametrize("payload", [b"\xff\xfe", b"text\x00binary"])
def test_bridge_wl_clipboard_230_missing_type_rejects_non_text(payload):
    meta, content = decode_single(
        build_frame({"CLIPBOARD_STATE": "data"}, io.BytesIO(payload))
    )
    assert meta["kind"] == "non_text"
    assert content == b""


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


def test_read_frame_rejects_oversized_content_length():
    header = FRAME_HEADER.pack(2, MAX_CONTENT_BYTES + 1)
    with pytest.raises(ValueError, match="content is too large"):
        read_frame(io.BytesIO(header))


def test_encode_frame_rejects_oversized_content():
    with pytest.raises(ValueError, match="content is too large"):
        encode_frame({"kind": "text"}, b"x" * (MAX_CONTENT_BYTES + 1))
