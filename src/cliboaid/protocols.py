"""Public protocols for replaceable decision and LLM components."""

from __future__ import annotations


from typing import Protocol


class DecisionModel(Protocol):
    """A threshold-independent sensitivity scorer returning a score in [0, 1]."""

    def score(self, content: str, *, context: str | None = None) -> float: ...

    def close(self) -> None: ...


class LlmComponent(Protocol):
    """Optional explanation and redaction provider."""

    def explain(self, content: str) -> str: ...

    def redact(self, content: str) -> str: ...

    def close(self) -> None: ...
