"""One-shot helper invoked by ``wl-paste --watch``.

``wl-paste`` sets ``CLIPBOARD_STATE`` (``data``, ``sensitive``, or ``nil``) and
``CLIPBOARD_TYPE`` and feeds the clipboard data on stdin. This helper classifies
the event *before* reading stdin, so password-manager hints and non-text content
never enter Python memory at all.
"""

from __future__ import annotations

import os
import sys
from typing import Any, BinaryIO, Mapping

from .watch_protocol import encode_frame, is_supported_text_mime


def build_frame(
    environ: Mapping[str, str], stdin_buffer: BinaryIO
) -> bytes:
    state = environ.get("CLIPBOARD_STATE", "")
    mime = environ.get("CLIPBOARD_TYPE")

    if state == "nil":
        return encode_frame({"kind": "empty"})

    if state == "sensitive":
        # Presence of x-kde-passwordManagerHint is enough to treat content as
        # a password-manager secret. Do not read stdin.
        return encode_frame({"kind": "sensitive_hint", "mime": mime})

    if not is_supported_text_mime(mime):
        return encode_frame({"kind": "non_text", "mime": mime})

    content = stdin_buffer.read()
    meta: dict[str, Any] = {"kind": "text", "mime": mime, "state": state or "data"}
    return encode_frame(meta, content)


def main() -> int:
    try:
        sys.stdout.buffer.write(build_frame(os.environ, sys.stdin.buffer))
        sys.stdout.buffer.flush()
        return 0
    except Exception:
        # Never write clipboard content or exception text to stderr/stdout.
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
