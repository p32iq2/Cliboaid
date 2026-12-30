"""One-shot helper invoked by ``wl-paste --watch``.

``wl-paste`` sets ``CLIPBOARD_STATE`` (``data``, ``sensitive``, ``nil``, or
``clear``) and feeds the clipboard data on stdin. wl-clipboard 2.3.0 only sets
``CLIPBOARD_STATE``; ``CLIPBOARD_TYPE`` is set by newer builds. This helper
classifies events *before* reading stdin, so password-manager hints and empty
events never enter Python memory at all. When ``CLIPBOARD_TYPE`` is absent
(wl-clipboard 2.3.0) and the state is ordinary ``data``, a bounded and timed
read is decoded strictly as UTF-8 and checked against a best-effort plain-text
heuristic to distinguish text from non-text.

The heuristic cannot be perfect without a declared MIME type: valid UTF-8
documents such as JSON, HTML/SVG/XML, URI lists, and text-looking binary
payloads are classified conservatively where recognizable, but an unusual
non-text format that looks like ordinary UTF-8 text may still be reported as
text. Declared text MIME types are validated for UTF-8/US-ASCII and NUL bytes.
"""

from __future__ import annotations

import codecs
import json
import os
import re
import sys
import time
from typing import Any, BinaryIO, Mapping

from .watch_protocol import (
    MAX_CONTENT_BYTES,
    FrameReadTimeout,
    encode_frame,
    has_disallowed_control_chars,
    is_supported_text_mime,
    read_some,
    text_encoding_for_mime,
)

_READ_CHUNK = 64 * 1024
_SAMPLE_BYTES = 8192
DEFAULT_READ_TIMEOUT = 5.0
_URI_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:[^\s]+$")


def _read_limited(
    stream: BinaryIO,
    limit: int,
    *,
    timeout: float | None = DEFAULT_READ_TIMEOUT,
) -> tuple[bytes, bool, bytes]:
    """Read at most ``limit`` bytes; return (data, too_big, sample).

    The read has an overall deadline, not just a per-chunk timeout, so a
    slowly trickling writer cannot keep the helper alive indefinitely. Only a
    small prefix is kept when the payload is oversized.
    """
    chunks: list[bytes] = []
    sample = bytearray()
    total = 0
    deadline = time.monotonic() + timeout if timeout is not None else None
    while True:
        remaining_limit = limit + 1 - total
        if remaining_limit <= 0:
            return b"", True, bytes(sample)
        wait: float | None = None
        if deadline is not None:
            wait = deadline - time.monotonic()
            if wait <= 0:
                raise FrameReadTimeout("timed out reading clipboard helper stdin")
        try:
            chunk = read_some(stream, min(_READ_CHUNK, remaining_limit), wait)
        except FrameReadTimeout:
            raise
        if not chunk:
            return b"".join(chunks), False, bytes(sample)
        total += len(chunk)
        if len(sample) < _SAMPLE_BYTES:
            sample.extend(chunk[: _SAMPLE_BYTES - len(sample)])
        if total > limit:
            return b"", True, bytes(sample)
        chunks.append(chunk)


def _looks_like_non_text_document(text: str, *, truncated: bool = False) -> bool:
    """Best-effort rejection of common non-plain-text UTF-8 documents."""
    stripped = text.lstrip("\ufeff \t\r\n")
    lowered = stripped.lower()
    if not stripped:
        return False
    if lowered.startswith(("<?xml", "<!doctype", "<html", "<svg", "<!--")):
        return True
    if stripped.startswith("<") and stripped.endswith(">") and (
        lowered.startswith(("<head", "<body", "<script", "<style"))
    ):
        return True
    if stripped.startswith("{") or stripped.startswith("["):
        if not truncated:
            try:
                json.loads(stripped)
            except (ValueError, RecursionError):
                pass
            else:
                return True
        elif len(stripped) > 1 and '"' in stripped[:1024]:
            return True
    if not truncated:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            uri_lines = [line for line in lines if not line.startswith("#")]
            if uri_lines and all(_URI_RE.match(line) for line in uri_lines):
                return True
    return False


def _decode_fallback_text(content: bytes) -> str | None:
    if b"\x00" in content:
        return None
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if has_disallowed_control_chars(text):
        return None
    if _looks_like_non_text_document(text):
        return None
    return text


def _sample_looks_non_text(sample: bytes) -> bool:
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    try:
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        text = decoder.decode(sample, final=False)
    except UnicodeDecodeError:
        return True
    if has_disallowed_control_chars(text):
        return True
    stripped = text.lstrip("\ufeff \t\r\n")
    lowered = stripped.lower()
    if lowered.startswith(("<?xml", "<!doctype", "<html", "<svg", "<!--")):
        return True
    if (stripped.startswith("{") or stripped.startswith("[")) and '"' in stripped[:1024]:
        return True
    first_line = stripped.splitlines()[0].strip() if stripped.splitlines() else stripped
    if first_line and _URI_RE.match(first_line):
        return True
    return False


def build_frame(
    environ: Mapping[str, str],
    stdin_buffer: BinaryIO,
    *,
    max_bytes: int = MAX_CONTENT_BYTES,
    timeout: float | None = DEFAULT_READ_TIMEOUT,
) -> bytes:
    state = environ.get("CLIPBOARD_STATE")
    mime = environ.get("CLIPBOARD_TYPE") or None

    if state in {"nil", "clear"}:
        return encode_frame({"kind": "empty"})

    if state == "sensitive":
        # Presence of x-kde-passwordManagerHint is enough to treat content as
        # a password-manager secret. Do not read stdin.
        return encode_frame({"kind": "sensitive_hint", "mime": mime})

    # Fail closed for missing or unknown states: never read content we cannot
    # classify safely.
    if state != "data":
        return encode_frame({"kind": "non_text", "mime": mime})

    if mime is not None and not is_supported_text_mime(mime):
        return encode_frame({"kind": "non_text", "mime": mime})

    if mime is not None:
        content, too_big, _sample = _read_limited(
            stdin_buffer, max_bytes, timeout=timeout
        )
        if too_big:
            return encode_frame({"kind": "oversized", "mime": mime})
        encoding = text_encoding_for_mime(mime) or "utf-8"
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError:
            return encode_frame({"kind": "non_text", "mime": mime})
        if has_disallowed_control_chars(text):
            return encode_frame({"kind": "non_text", "mime": mime})
        meta: dict[str, Any] = {"kind": "text", "mime": mime, "state": "data"}
        return encode_frame(meta, content)

    # wl-clipboard 2.3.0 does not export CLIPBOARD_TYPE. Only non-sensitive
    # data reaches this point; classify it conservatively from its bytes.
    content, too_big, sample = _read_limited(stdin_buffer, max_bytes, timeout=timeout)
    if too_big:
        if _sample_looks_non_text(sample):
            return encode_frame({"kind": "non_text", "mime": None})
        return encode_frame({"kind": "oversized", "mime": None})
    decoded = _decode_fallback_text(content)
    if decoded is None:
        return encode_frame({"kind": "non_text", "mime": None})
    mime = "text/plain;charset=utf-8"
    meta = {"kind": "text", "mime": mime, "state": "data"}
    return encode_frame(meta, content)


def _set_parent_death_signal() -> bool:
    """Set PR_SET_PDEATHSIG without the classic parent-already-dead race.

    Returns False when already reparented (ppid 1) or when the parent changed
    between recording its pid and installing the signal. On non-Linux or if
    prctl is unavailable this is a best-effort no-op returning True.
    """
    if not sys.platform.startswith("linux"):
        return True
    try:
        import ctypes
        import signal

        libc = ctypes.CDLL(None, use_errno=True)
        pr_set_pdeathsig = 1
        parent_pid = os.getppid()
        if parent_pid <= 1:
            return False
        if libc.prctl(pr_set_pdeathsig, signal.SIGTERM) != 0:
            return True
        return os.getppid() == parent_pid
    except Exception:
        return True


def _exec_with_parent_death(command: list[str]) -> int:
    """Set PR_SET_PDEATHSIG on Linux and exec ``command``."""
    if not _set_parent_death_signal():
        return 1
    if not command:
        return 2
    try:
        os.execvp(command[0], command)
    except OSError:
        return 127


def _write_frame(frame: bytes) -> bool:
    try:
        sys.stdout.buffer.write(frame)
        sys.stdout.buffer.flush()
        return True
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--parent-death-exec"]:
        return _exec_with_parent_death(args[1:])
    if args[:1] == ["--self-test"]:
        return 0 if _write_frame(encode_frame({"kind": "self_test"})) else 1
    if not _set_parent_death_signal():
        return 1
    try:
        frame = build_frame(os.environ, sys.stdin.buffer, timeout=DEFAULT_READ_TIMEOUT)
        _write_frame(frame)
        return 0
    except FrameReadTimeout:
        # Never include clipboard content in any output frame or stderr.
        _write_frame(encode_frame({"kind": "helper_error", "reason": "timeout"}))
        return 1
    except Exception:
        # Never write clipboard content or exception text to stderr/stdout.
        _write_frame(encode_frame({"kind": "helper_error"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
