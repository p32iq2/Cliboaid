"""High-level Detector facade."""

from __future__ import annotations

import atexit
from pathlib import Path

from .config import Config, load_config
from .decision import PplxDecisionModel
from .errors import ConfigError, FeatureDisabledError
from .llama_cpp import LlamaCppDecisionModel, LlamaCppLlm
from .openai_compatible import (
    OpenAICompatibleDecisionModel,
    OpenAICompatibleLlm,
    OpenRouterDecisionsDecisionModel,
)
from .protocols import DecisionModel, LlmComponent
from .results import Analysis, Detection


def _make_decision_model(config: Config) -> DecisionModel:
    if config.decision.backend == "pytorch":
        return PplxDecisionModel(config.decision)
    if config.decision.backend == "llama_cpp":
        return LlamaCppDecisionModel(config.decision)
    if config.decision.backend == "openai_compatible":
        return OpenAICompatibleDecisionModel(config.decision)
    if config.decision.backend == "openrouter_decisions":
        return OpenRouterDecisionsDecisionModel(config.decision)
    raise ConfigError(f"Unknown decision backend: {config.decision.backend!r}")


def _make_llm(config: Config) -> LlmComponent | None:
    if config.llm is None:
        return None
    if config.llm.backend == "openai_compatible":
        return OpenAICompatibleLlm(config.llm)
    if config.llm.backend == "llama_cpp":
        return LlamaCppLlm(config.llm)
    raise ConfigError(f"Unknown LLM backend: {config.llm.backend!r}")


class Detector:
    """Detect sensitivity with an optional, explicit explanation/redaction LLM.

    ``score`` and ``detect`` never invoke the LLM. ``explain`` and ``redact``
    are explicit LLM requests; ``analyze`` combines detection with the enabled
    optional operations.
    """

    def __init__(
        self,
        config: Config,
        *,
        decision_model: DecisionModel | None = None,
        llm: LlmComponent | None = None,
    ) -> None:
        self._config = config
        self._decision = (
            decision_model if decision_model is not None else _make_decision_model(config)
        )
        if llm is not None:
            self._llm = llm
        else:
            self._llm = _make_llm(config)
        self._closed = False
        atexit.register(self.close)

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        decision_model: DecisionModel | None = None,
        llm: LlmComponent | None = None,
    ) -> "Detector":
        return cls(load_config(path), decision_model=decision_model, llm=llm)

    @property
    def config(self) -> Config:
        return self._config

    def score(self, content: str, *, context: str | None = None) -> float:
        """Return the raw, threshold-independent sensitivity score in [0, 1]."""
        return self._decision.score(content, context=context)

    def detect(self, content: str, *, context: str | None = None) -> Detection:
        """Score content and apply the configured threshold policy."""
        raw = self.score(content, context=context)
        return Detection(score=raw, sensitive=raw >= self._config.threshold)

    def _require_llm(self, feature: str, enabled: bool) -> LlmComponent:
        if self._llm is None or not enabled:
            raise FeatureDisabledError(
                f"{feature} is not enabled. Configure and enable [llm] in the config file."
            )
        return self._llm

    def explain(self, content: str) -> str:
        """Explicitly ask the configured LLM why content is sensitive."""
        llm_cfg = self._config.llm
        enabled = True if llm_cfg is None else llm_cfg.explain
        return self._require_llm("Explanation", enabled).explain(content)

    def redact(self, content: str) -> str:
        """Explicitly ask the configured LLM for a redacted version of content."""
        llm_cfg = self._config.llm
        enabled = True if llm_cfg is None else llm_cfg.redact
        return self._require_llm("Redaction", enabled).redact(content)

    def analyze(self, content: str, *, context: str | None = None) -> Analysis:
        """Detect sensitivity, then run enabled LLM operations if sensitive.

        Detection itself never invokes the LLM. Explicit ``explain`` and
        ``redact`` calls are available independently on this object.
        """
        detection = self.detect(content, context=context)
        explanation: str | None = None
        redacted: str | None = None
        if detection.sensitive and self._llm is not None:
            if self._config.llm is None or self._config.llm.explain:
                explanation = self._llm.explain(content)
            if self._config.llm is None or self._config.llm.redact:
                redacted = self._llm.redact(content)
        return Analysis(
            score=detection.score,
            sensitive=detection.sensitive,
            explanation=explanation,
            redacted=redacted,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._decision.close()
        if self._llm is not None:
            self._llm.close()

    def __enter__(self) -> "Detector":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
