"""Shared prompt-safety helpers for chat-template HTTP backends.

Untrusted text interpolated into prompts may contain chat-template control
tokens such as ``<|im_start|>``, ``<|eot_id|>``, or ``[INST]``. Those tokens
must be treated strictly as data. Escaping replaces the delimiters of known
template tokens with full-width lookalikes, mirroring the PyTorch decider's
special-token escaping, while leaving ordinary text unchanged.
"""

from __future__ import annotations

import re

# Common chat-template / special-token delimiters across Llama, Mistral, Qwen,
# Gemma, Phi, gpt-oss, and reasoning-template models.
_SPECIAL_TOKEN_RE = re.compile(
    r"<\|[^<>\n]{1,64}\|>"
    r"|\[/?INST\]"
    r"|<<\s*/?\s*SYS\s*>>"
    r"|</?s>"
    r"|</?(?:start_of_turn|end_of_turn)>"
    r"|</?(?:think|thinking|reasoning|thought)>",
    re.IGNORECASE,
)

_ESCAPE_TRANSLATION = str.maketrans(
    {
        "<": "\uff1c",  # fullwidth less-than
        ">": "\uff1e",  # fullwidth greater-than
        "[": "\uff3b",  # fullwidth left square bracket
        "]": "\uff3d",  # fullwidth right square bracket
    }
)


def escape_untrusted_text(value: str) -> str:
    """Escape known template/special tokens in untrusted prompt data.

    Ordinary text is returned unchanged. Non-string inputs raise ``TypeError``
    so callers fail clearly instead of interpolating arbitrary objects.
    """
    if not isinstance(value, str):
        raise TypeError("untrusted prompt text must be a string")
    if not value:
        return value
    return _SPECIAL_TOKEN_RE.sub(
        lambda match: match.group(0).translate(_ESCAPE_TRANSLATION), value
    )
