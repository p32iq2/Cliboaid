"""Framing protocol used between ``wl-paste --watch`` and the application.

The watch helper is a short-lived process spawned by ``wl-paste`` for each
clipboard event. It writes one length-prefixed frame to stdout:

    [meta_len: u32 BE][content_len: u32 BE][meta JSON][content bytes]

The metadata is tiny (kind, MIME type); content is only present for plain text
events. Passing content over an inherited pipe keeps it out of argv, temporary
files, and the network.
"""

from __future__ import annotations

import json
import os
import select
import signal
import struct
import threading
import time
from typing import Any, BinaryIO

FRAME_HEADER = struct.Struct("!II")
MAX_META_BYTES = 64 * 1024
MAX_CONTENT_BYTES = 8 * 1024 * 1024
_READ_CHUNK = 64 * 1024
CONTENT_FRAME_KINDS = frozenset({"text"})
SUPPORTED_TEXT_MIMES = frozenset(
    {
        "text/plain",
        "text/plain;charset=utf-8",
        "utf8_string",
        "text",
        "string",
    }
)
_UTF8_CHARSETS = frozenset({"utf-8", "utf8"})
_US_ASCII_CHARSETS = frozenset({"us-ascii", "ascii"})


class FrameReadTimeout(TimeoutError):
    """Timed out while waiting for more bytes of a frame."""


def _parse_mime(mime: str) -> tuple[str, dict[str, str]]:
    parts = mime.strip().lower().split(";")
    base = parts[0].strip()
    params: dict[str, str] = {}
    for part in parts[1:]:
        if "=" not in part:
            continue
        name, value = part.split("=", 1)
        params[name.strip()] = value.strip().strip('"')
    return base, params


def is_supported_text_mime(mime: str | None) -> bool:
    """Return True when MIME type is plain text that Cliboaid can analyze.

    Only UTF-8 (the default when unspecified) and US-ASCII are accepted for
    declared charsets. Other charsets are rejected instead of being guessed or
    transcoded.
    """
    if not mime:
        return False
    normalized = mime.strip().lower()
    if normalized in SUPPORTED_TEXT_MIMES:
        return True
    base, params = _parse_mime(mime)
    if base != "text/plain":
        return False
    charset = params.get("charset")
    if charset is None:
        return True
    return charset in _UTF8_CHARSETS or charset in _US_ASCII_CHARSETS


def text_encoding_for_mime(mime: str | None) -> str | None:
    """Return the strict decode encoding for a supported text MIME type."""
    if not is_supported_text_mime(mime):
        return None
    assert mime is not None
    _base, params = _parse_mime(mime)
    charset = params.get("charset")
    if charset in _US_ASCII_CHARSETS:
        return "ascii"
    return "utf-8"


def has_disallowed_control_chars(text: str) -> bool:
    """Return True for NUL/binary control chars outside tab/newline/CR."""
    for char in text:
        code = ord(char)
        if char in "\t\n\r":
            continue
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            return True
    return False


def encode_frame(meta: dict[str, Any], content: bytes = b"") -> bytes:
    if not isinstance(meta, dict):
        raise ValueError("frame metadata must be an object")
    kind = meta.get("kind")
    if not isinstance(kind, str):
        raise ValueError("frame kind must be a string")
    if kind not in CONTENT_FRAME_KINDS and content:
        raise ValueError("frame content is only allowed for text frames")
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(meta_bytes) > MAX_META_BYTES:
        raise ValueError("frame metadata is too large")
    if len(content) > MAX_CONTENT_BYTES:
        raise ValueError("frame content is too large")
    return FRAME_HEADER.pack(len(meta_bytes), len(content)) + meta_bytes + content


def _stream_fileno(stream: BinaryIO) -> int | None:
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return None
    if isinstance(fd, int) and fd >= 0:
        return fd
    return None


def _read_with_alarm(stream: BinaryIO, count: int, timeout: float) -> bytes:
    """Fallback timeout for non-fd blocking streams when on the main thread."""
    if (
        threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "setitimer")
        or not hasattr(signal, "SIGALRM")
    ):
        return stream.read(count)
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0)

    def _on_alarm(_signum, _frame) -> None:
        raise FrameReadTimeout("timed out waiting for frame data")

    try:
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(timeout, 0.001))
        return stream.read(count)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0 or previous_timer[1] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def read_some(stream: BinaryIO, max_bytes: int, timeout: float | None = None) -> bytes:
    """Read up to ``max_bytes`` with an optional timeout.

    For real file descriptors this uses ``select`` + ``os.read`` so a partial
    pipe read cannot block past the timeout and a blocking first byte can be
    waited on separately with ``timeout=None``. In-memory streams (``BytesIO``)
    never block and ignore the timeout; other streams fall back to an alarm on
    the main thread so tests can use simple never-closing fakes too.
    """
    if max_bytes <= 0:
        return b""
    count = min(max_bytes, _READ_CHUNK)
    if timeout is not None and timeout <= 0:
        raise FrameReadTimeout("timed out waiting for frame data")
    fd = _stream_fileno(stream)
    if fd is not None:
        if timeout is not None:
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FrameReadTimeout("timed out waiting for frame data")
                try:
                    readable, _, _ = select.select([fd], [], [], remaining)
                except InterruptedError:
                    continue
                if readable:
                    break
                raise FrameReadTimeout("timed out waiting for frame data")
        while True:
            try:
                return os.read(fd, count)
            except InterruptedError:
                continue
    if timeout is not None:
        return _read_with_alarm(stream, count, timeout)
    return stream.read(count)


def _read_exact(
    stream: BinaryIO,
    count: int,
    *,
    first_timeout: float | None = None,
    stall_timeout: float | None = None,
    discard: bool = False,
) -> bytes | None:
    if count <= 0:
        return b""
    chunks: list[bytes] | None = None if discard else []
    total = 0
    first = True
    while total < count:
        wait = first_timeout if first else stall_timeout
        try:
            chunk = read_some(stream, count - total, wait)
        except FrameReadTimeout:
            raise
        if not chunk:
            if total == 0:
                return None
            raise EOFError("truncated frame")
        total += len(chunk)
        first = False
        if chunks is not None:
            chunks.append(chunk)
        else:
            # Do not retain the last discarded chunk while the next read blocks.
            del chunk
    if chunks is None:
        return b""
    return b"".join(chunks)


def read_frame(
    stream: BinaryIO,
    *,
    max_content_bytes: int = MAX_CONTENT_BYTES,
    stall_timeout: float | None = None,
    first_byte_timeout: float | None = None,
    discard_content: bool = False,
) -> tuple[dict[str, Any], bytes] | None:
    """Read one frame, or return None on clean EOF.

    ``stall_timeout`` bounds each read once a frame has started. Waiting for
    the first byte of the header is controlled by ``first_byte_timeout`` so an
    idle clipboard watcher can block indefinitely until stopped, while a
    partial frame that stops making progress raises ``FrameReadTimeout``.
    ``discard_content`` drains text content without ever storing it in memory
    (used for the initial clipboard baseline).
    """
    header = _read_exact(
        stream,
        FRAME_HEADER.size,
        first_timeout=first_byte_timeout,
        stall_timeout=stall_timeout,
    )
    if header is None:
        return None
    meta_len, content_len = FRAME_HEADER.unpack(header)
    if meta_len > MAX_META_BYTES:
        raise ValueError("frame metadata is too large")
    if content_len > max_content_bytes:
        raise ValueError("frame content is too large")
    meta_raw = _read_exact(
        stream,
        meta_len,
        first_timeout=stall_timeout,
        stall_timeout=stall_timeout,
    )
    if meta_raw is None:
        raise EOFError("truncated frame")
    meta = json.loads(meta_raw.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("frame metadata must be an object")
    kind = meta.get("kind")
    if kind not in CONTENT_FRAME_KINDS and content_len != 0:
        raise ValueError("frame content is only allowed for text frames")
    if content_len:
        if discard_content:
            discarded = _read_exact(
                stream,
                content_len,
                first_timeout=stall_timeout,
                stall_timeout=stall_timeout,
                discard=True,
            )
            if discarded is None:
                raise EOFError("truncated frame")
            content = b""
        else:
            content = _read_exact(
                stream,
                content_len,
                first_timeout=stall_timeout,
                stall_timeout=stall_timeout,
            )
            if content is None:
                raise EOFError("truncated frame")
    else:
        content = b""
    return meta, content
