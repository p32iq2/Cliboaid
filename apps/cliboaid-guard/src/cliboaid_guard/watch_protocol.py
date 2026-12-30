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
import struct
from typing import Any, BinaryIO

FRAME_HEADER = struct.Struct("!II")
MAX_META_BYTES = 64 * 1024
MAX_CONTENT_BYTES = 8 * 1024 * 1024
SUPPORTED_TEXT_MIMES = frozenset(
    {
        "text/plain",
        "text/plain;charset=utf-8",
        "utf8_string",
        "text",
        "string",
    }
)


def is_supported_text_mime(mime: str | None) -> bool:
    """Return True when MIME type is plain text that Cliboaid can analyze."""
    if not mime:
        return False
    normalized = mime.strip().lower()
    return normalized in SUPPORTED_TEXT_MIMES or normalized.startswith("text/plain;")


def encode_frame(meta: dict[str, Any], content: bytes = b"") -> bytes:
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(meta_bytes) > MAX_META_BYTES:
        raise ValueError("frame metadata is too large")
    if len(content) > MAX_CONTENT_BYTES:
        raise ValueError("frame content is too large")
    return FRAME_HEADER.pack(len(meta_bytes), len(content)) + meta_bytes + content


def _read_exact(stream: BinaryIO, count: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            if not chunks:
                return None
            raise EOFError("truncated frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(
    stream: BinaryIO, *, max_content_bytes: int = MAX_CONTENT_BYTES
) -> tuple[dict[str, Any], bytes] | None:
    """Read one frame, or return None on clean EOF."""
    header = _read_exact(stream, FRAME_HEADER.size)
    if header is None:
        return None
    meta_len, content_len = FRAME_HEADER.unpack(header)
    if meta_len > MAX_META_BYTES:
        raise ValueError("frame metadata is too large")
    if content_len > max_content_bytes:
        raise ValueError("frame content is too large")
    meta_raw = _read_exact(stream, meta_len)
    if meta_raw is None:
        raise EOFError("truncated frame")
    content = _read_exact(stream, content_len) if content_len else b""
    if content is None:
        raise EOFError("truncated frame")
    meta = json.loads(meta_raw.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("frame metadata must be an object")
    return meta, content
