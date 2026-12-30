"""High-level Detector facade."""

from __future__ import annotations

import atexit
import threading
import weakref
from pathlib import Path

from .config import Config, load_config
from .decision import PplxDecisionModel, _validate_score
from .errors import (
    ConfigError,
    DetectorClosedError,
    FeatureDisabledError,
)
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

    Once ``close`` is called, the detector is permanently closed and all
    inference methods raise :class:`DetectorClosedError`. ``close`` itself is
    idempotent; after a cleanup failure a later ``close`` retries only the
    components whose cleanup has not completed yet.
    """

    def __init__(
        self,
        config: Config,
        *,
        decision_model: DecisionModel | None = None,
        llm: LlmComponent | None = None,
    ) -> None:
        if not isinstance(config, Config):
            raise TypeError("config must be a Config instance")
        self._config = config
        self._lock = threading.RLock()
        self._decision: DecisionModel | None = None
        self._llm: LlmComponent | None = None
        self._closed = False
        self._decision_closed = False
        self._llm_closed = False
        self._atexit_callback = None
        try:
            if decision_model is not None:
                self._decision = decision_model
            else:
                self._decision = _make_decision_model(config)
            if llm is not None:
                self._llm = llm
            else:
                self._llm = _make_llm(config)
        except BaseException:
            for component in (self._decision, self._llm):
                if component is not None:
                    try:
                        component.close()
                    except Exception:
                        pass
            raise
        self._register_atexit()

    def _register_atexit(self) -> None:
        ref = weakref.ref(self)

        def _close_on_exit() -> None:
            detector = ref()
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass

        self._atexit_callback = _close_on_exit
        atexit.register(_close_on_exit)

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

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise DetectorClosedError("Detector is closed and cannot be reused")

    def score(self, content: str, *, context: str | None = None) -> float:
        """Return the raw, threshold-independent sensitivity score in [0, 1]."""
        with self._lock:
            self._require_open()
            assert self._decision is not None
            raw = self._decision.score(content, context=context)
            return _validate_score(raw)

    def detect(self, content: str, *, context: str | None = None) -> Detection:
        """Score content and apply the configured threshold policy."""
        with self._lock:
            self._require_open()
            raw = self.score(content, context=context)
            return Detection(score=raw, sensitive=raw >= self._config.threshold)

    def _require_llm(self, feature: str, flag: str) -> LlmComponent:
        llm_cfg = self._config.llm
        if llm_cfg is None:
            raise FeatureDisabledError(
                f"{feature} is not enabled: no enabled [llm] section is configured "
                "(add [llm] or set llm.enabled=true)."
            )
        if not getattr(llm_cfg, flag, False):
            raise FeatureDisabledError(
                f"{feature} is disabled in configuration (llm.{flag}=false)"
            )
        if self._llm is None:
            raise FeatureDisabledError(
                f"{feature} is not enabled: no LLM component is configured."
            )
        return self._llm

    def explain(self, content: str) -> str:
        """Explicitly ask the configured LLM why content is sensitive."""
        with self._lock:
            self._require_open()
            return self._require_llm("Explanation", "explain").explain(content)

    def redact(self, content: str) -> str:
        """Explicitly ask the configured LLM for a redacted version of content."""
        with self._lock:
            self._require_open()
            return self._require_llm("Redaction", "redact").redact(content)

    def analyze(self, content: str, *, context: str | None = None) -> Analysis:
        """Detect sensitivity, then run enabled LLM operations if sensitive.

        Detection itself never invokes the LLM. Explicit ``explain`` and
        ``redact`` calls are available independently on this object.
        """
        with self._lock:
            self._require_open()
            detection = self.detect(content, context=context)
            explanation: str | None = None
            redacted: str | None = None
            llm_cfg = self._config.llm
            if detection.sensitive and llm_cfg is not None and self._llm is not None:
                if llm_cfg.explain:
                    explanation = self._llm.explain(content)
                if llm_cfg.redact:
                    redacted = self._llm.redact(content)
            return Analysis(
                score=detection.score,
                sensitive=detection.sensitive,
                explanation=explanation,
                redacted=redacted,
            )

    def _unregister_atexit(self) -> None:
        callback, self._atexit_callback = self._atexit_callback, None
        if callback is not None:
            atexit.unregister(callback)

    def close(self) -> None:
        with self._lock:
            # Inference/direct use is terminal immediately, even if component
            # cleanup fails and is retried by a later close() call.
            self._closed = True
            decision_done = self._decision is None or self._decision_closed
            llm_done = self._llm is None or self._llm_closed
            if decision_done and llm_done:
                self._unregister_atexit()
                return
            errors: list[BaseException] = []
            if self._decision is not None and not self._decision_closed:
                try:
                    self._decision.close()
                except Exception as exc:
                    errors.append(exc)
                else:
                    self._decision_closed = True
            if self._llm is not None and not self._llm_closed:
                try:
                    self._llm.close()
                except Exception as exc:
                    errors.append(exc)
                else:
                    self._llm_closed = True
            decision_done = self._decision is None or self._decision_closed
            llm_done = self._llm is None or self._llm_closed
            if decision_done and llm_done:
                self._unregister_atexit()
            if len(errors) == 1:
                raise errors[0]
            if errors:
                raise ExceptionGroup("Errors while closing Detector components", errors)

    def __enter__(self) -> "Detector":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
