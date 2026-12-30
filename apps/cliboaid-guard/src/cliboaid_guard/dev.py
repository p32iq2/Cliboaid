"""Explicit development mode: pure mock AI components.

These components only exist for exercising the complete UI/workflow when real
models are unavailable. They are enabled only by the explicit ``--dev-mode``
CLI flag and are never used as a fallback in normal operation.

There is no content pattern or word detection anywhere in this module or in
normal operation: production detection, explanation, and redaction are entirely
delegated to the Cliboaid AI library. The development mock deliberately has
trivial, content-independent behavior:

* every non-empty text is scored high;
* explanation is a fixed generic sentence (never quotes the content);
* redaction returns ``[REDACTED]`` immediately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEV_BANNER = "DEVELOPMENT MODE — simulated AI, not real protection"
DEV_WARMUP_TEXT = "[cliboaid-guard development warmup]"
DEV_SCORE = 0.93


@dataclass(frozen=True)
class _DevDecisionConfig:
    backend: str = "pytorch"
    model_path: str = "/dev/null/cliboaid-guard-dev-model"
    keep_alive: bool = True
    idle_timeout: float = 300.0
    server_url: str | None = None


@dataclass(frozen=True)
class _DevLlmConfig:
    enabled: bool = True
    explain: bool = True
    redact: bool = True
    server_url: str | None = None
    server_binary: str | None = None
    keep_alive: bool = True
    idle_timeout: float = 300.0


@dataclass(frozen=True)
class _DevConfig:
    decision: _DevDecisionConfig
    llm: _DevLlmConfig


class DevDecisionModel:
    """Content-independent stand-in for the Cliboaid decision component."""

    def __init__(self) -> None:
        self.closed = False

    def score(self, content: str, *, context: str | None = None) -> float:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if not content.strip():
            return 0.0
        return DEV_SCORE

    def close(self) -> None:
        self.closed = True


class DevLlmComponent:
    """Content-independent stand-in for the optional LLM component."""

    def __init__(self) -> None:
        self.closed = False

    def explain(self, content: str) -> str:
        return (
            "Development mode simulation: simulated AI treats all non-empty "
            "clipboard text as sensitive. No literal values from the content "
            "are reproduced."
        )

    def redact(self, content: str) -> str:
        return "[REDACTED]" if content.strip() else content

    def close(self) -> None:
        self.closed = True


class DevDetector:
    """Lightweight mock detector implementing the subset of the Cliboaid API used."""

    def __init__(self) -> None:
        self.config = _DevConfig(
            decision=_DevDecisionConfig(),
            llm=_DevLlmConfig(),
        )
        self._decision = DevDecisionModel()
        self._llm = DevLlmComponent()
        self.closed = False

    def score(self, content: str, *, context: str | None = None) -> float:
        return self._decision.score(content, context=context)

    def explain(self, content: str) -> str:
        return self._llm.explain(content)

    def redact(self, content: str) -> str:
        return self._llm.redact(content)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._decision.close()
        self._llm.close()


def build_dev_detector() -> tuple[Any, Any]:
    """Build the lightweight dev mock detector and its synthetic config."""
    detector = DevDetector()
    return detector, detector.config
