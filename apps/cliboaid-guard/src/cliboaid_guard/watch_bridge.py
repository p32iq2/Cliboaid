"""One-shot helper invoked by ``wl-paste --watch``.

``wl-paste`` sets ``CLIPBOARD_STATE`` (``data``, ``sensitive``, ``nil``, or
``clear``) and feeds the clipboard data on stdin. wl-clipboard 2.3.0 only sets
``CLIPBOARD_STATE``; ``CLIPBOARD_TYPE`` is set by newer builds. This helper
classifies events *before* reading stdin, so password-manager hints and empty
events never enter Python memory at all. When ``CLIPBOARD_TYPE`` is absent
(wl-clipboard 2.3.0) and the state is ordinary ``data``, a bounded read is
decoded strictly as UTF-8 to distinguish text from non-text.
"""

from __future__ import annotations

import os
import sys
from typing import Any, BinaryIO, Mapping

from .watch_protocol import (
    MAX_CONTENT_BYTES,
    encode_frame,
    is_supported_text_mime,
)

_READ_CHUNK = 64 * 1024


def _read_limited(stream: BinaryIO, limit: int) -> tuple[bytes, bool]:
    """Read at most ``limit`` bytes; return (b"", True) when larger."""
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining = limit + 1 - total
        if remaining <= 0:
            return b"", True
        chunk = stream.read(min(_READ_CHUNK, remaining))
        if not chunk:
            return b"".join(chunks), False
        chunks.append(chunk)
        total += len(chunk)
        if total > limit:
            return b"", True


def build_frame(
    environ: Mapping[str, str],
    stdin_buffer: BinaryIO,
    *,
    max_bytes: int = MAX_CONTENT_BYTES,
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

    content, too_big = _read_limited(stdin_buffer, max_bytes)
    if too_big:
        return encode_frame({"kind": "oversized", "mime": mime})

    if mime is None:
        # wl-clipboard 2.3.0 does not export CLIPBOARD_TYPE. Only non-sensitive
        # data reaches this point; classify it conservatively from its bytes.
        if b"\x00" in content:
            return encode_frame({"kind": "non_text", "mime": None})
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            return encode_frame({"kind": "non_text", "mime": None})
        mime = "text/plain;charset=utf-8"

    meta: dict[str, Any] = {"kind": "text", "mime": mime, "state": "data"}
    return encode_frame(meta, content)


def _exec_with_parent_death(command: list[str]) -> int:
    """Set PR_SET_PDEATHSIG on Linux and exec ``command``."""
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            import signal

            libc = ctypes.CDLL(None, use_errno=True)
            pr_set_pdeathsig = 1
            if libc.prctl(pr_set_pdeathsig, signal.SIGTERM) == 0:
                # If the parent already died before prctl took effect, exit.
                if os.getppid() == 1:
                    return 1
        except Exception:
            pass
    if not command:
        return 2
    try:
        os.execvp(command[0], command)
    except OSError:
        return 127


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--parent-death-exec"]:
        return _exec_with_parent_death(args[1:])
    if args[:1] == ["--self-test"]:
        try:
            sys.stdout.buffer.write(encode_frame({"kind": "self_test"}))
            sys.stdout.buffer.flush()
            return 0
        except Exception:
            return 1
    try:
        sys.stdout.buffer.write(build_frame(os.environ, sys.stdin.buffer))
        sys.stdout.buffer.flush()
        return 0
    except Exception:
        # Never write clipboard content or exception text to stderr/stdout.
        try:
            sys.stdout.buffer.write(encode_frame({"kind": "helper_error"}))
            sys.stdout.buffer.flush()
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
