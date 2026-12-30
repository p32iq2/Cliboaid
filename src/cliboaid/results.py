"""Public result types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """Policy-applied view of a threshold-independent sensitivity score.

    ``score`` is the raw model score in ``[0, 1]``: higher means more likely
    sensitive. ``sensitive`` is ``score >= threshold`` as configured by the
    calling application. ``confidence`` is an alias for ``score``.
    """

    score: float
    sensitive: bool

    @property
    def confidence(self) -> float:
        return self.score


@dataclass(frozen=True)
class Analysis:
    """Detection result plus optional LLM outputs."""

    score: float
    sensitive: bool
    explanation: str | None = None
    redacted: str | None = None

    @property
    def confidence(self) -> float:
        return self.score
