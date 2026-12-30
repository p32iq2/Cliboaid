"""Decision component: converts content into a threshold-independent score."""

from __future__ import annotations

import gc
import math
import threading
from typing import Any

from .config import DecisionConfig
from .errors import (
    BackendError,
    ConfigError,
    DetectorClosedError,
    MissingDependencyError,
)
from .lifecycle import IdleUnloader

# Loaded lazily on the first local PyTorch score so the base package (remote
# providers, llama.cpp, Guard --dev-mode) has no optional dependency imports.
PplxEngine: Any = None
_LOCAL_MODEL_INSTALL_HINT = (
    'pip install -e ".[pytorch]" (or from an installed checkout: '
    'pip install "cliboaid[pytorch]" / ./install.sh --library-extras pytorch)'
)


def _load_pplx_engine() -> Any:
    global PplxEngine
    if PplxEngine is not None:
        return PplxEngine
    try:
        from ._pplx_engine import PplxEngine as engine_class
    except ImportError as exc:
        missing = getattr(exc, "name", None)
        detail = f" (missing module: {missing})" if missing else ""
        raise MissingDependencyError(
            "The local PyTorch decision backend requires optional dependencies "
            f"that are not installed{detail}. Install them with: "
            f"{_LOCAL_MODEL_INSTALL_HINT}, then download the model files with "
            "scripts/download_model.py --revision <commit>."
        ) from exc
    PplxEngine = engine_class
    return PplxEngine


def _validate_score(value: Any, *, source: str = "Decision model") -> float:
    """Return ``value`` as a finite float in [0, 1] or raise BackendError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackendError(
            f"{source} returned a non-numeric score of type {type(value).__name__}"
        )
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise BackendError(
            f"{source} returned an invalid score {score!r}; expected a finite value in [0, 1]"
        )
    return score


def _clear_accelerator_cache() -> None:
    """Best-effort release of CUDA/MPS allocator caches after unloading."""
    try:
        import torch
    except Exception:  # pragma: no cover - optional dependency
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - best-effort cleanup
        pass
    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            empty_cache = getattr(getattr(torch, "mps", None), "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
    except Exception:  # pragma: no cover - best-effort cleanup
        pass


class PplxDecisionModel:
    """Lazy pplx-decider decision scorer with idle unloading."""

    def __init__(self, config: DecisionConfig) -> None:
        if not isinstance(config, DecisionConfig):
            raise TypeError("config must be a DecisionConfig instance")
        if config.backend != "pytorch":
            raise ConfigError(
                f"Decision backend {config.backend!r} is not supported by PplxDecisionModel"
            )
        if config.model_path is None:
            raise ConfigError("decision.model_path is required for backend='pytorch'")
        self._config = config
        self._lock = threading.RLock()
        self._engine: PplxEngine | None = None
        self._pending_close: list[PplxEngine] = []
        self._lifecycle = IdleUnloader(
            lock=self._lock,
            unload=self._unload,
            keep_alive=config.keep_alive,
            idle_timeout=config.idle_timeout,
        )

    @property
    def closed(self) -> bool:
        return self._lifecycle.closed

    def _require_open(self) -> None:
        if self._lifecycle.closed:
            raise DetectorClosedError("The PyTorch decision model is closed and cannot be reused")

    def _ensure_engine(self) -> PplxEngine:
        if self._engine is None:
            engine_class = _load_pplx_engine()
            self._engine = engine_class(
                self._config.model_path,
                device=self._config.device,
                precision=self._config.precision,
                quantization=self._config.quantization,
                max_length=self._config.max_length,
            )
        return self._engine

    def _unload(self) -> None:
        engines: list[PplxEngine] = []
        if self._pending_close:
            engines.extend(self._pending_close)
            self._pending_close = []
        if self._engine is not None:
            engines.append(self._engine)
            self._engine = None
        errors: list[Exception] = []
        failed: list[PplxEngine] = []
        try:
            for engine in engines:
                try:
                    engine.close()
                except Exception as exc:
                    failed.append(engine)
                    errors.append(exc)
        finally:
            if failed:
                self._pending_close.extend(failed)
            engines = []
            failed = []
            gc.collect()
            _clear_accelerator_cache()
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("Errors while unloading PyTorch engine(s)", errors)

    def score(self, content: str, *, context: str | None = None) -> float:
        with self._lock:
            self._require_open()
            if not isinstance(content, str):
                raise TypeError("content must be a string")
            if context is not None and not isinstance(context, str):
                raise TypeError("context must be a string or None")
            if not content.strip():
                return 0.0
            self._lifecycle.cancel()
            try:
                engine = self._ensure_engine()
                return _validate_score(
                    engine.score(content, context=context, prompts=self._config.prompts),
                    source="PyTorch decision model",
                )
            finally:
                self._lifecycle.release()

    def close(self) -> None:
        with self._lock:
            self._lifecycle.close()
