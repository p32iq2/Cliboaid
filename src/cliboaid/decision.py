"""Decision component: converts content into a threshold-independent score."""

from __future__ import annotations

import gc
import threading
from typing import Any

from .config import DecisionConfig
from .errors import ConfigError, MissingDependencyError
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
            "scripts/download_model.py."
        ) from exc
    PplxEngine = engine_class
    return PplxEngine


class PplxDecisionModel:
    """Lazy pplx-decider decision scorer with idle unloading."""

    def __init__(self, config: DecisionConfig) -> None:
        if config.backend != "pytorch":
            raise ConfigError(
                f"Decision backend {config.backend!r} is not supported by PplxDecisionModel"
            )
        if config.model_path is None:
            raise ConfigError("decision.model_path is required for backend='pytorch'")
        self._config = config
        self._lock = threading.RLock()
        self._engine: PplxEngine | None = None
        self._lifecycle = IdleUnloader(
            lock=self._lock,
            unload=self._unload,
            keep_alive=config.keep_alive,
            idle_timeout=config.idle_timeout,
        )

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
        engine, self._engine = self._engine, None
        if engine is not None:
            engine.close()
            del engine
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # pragma: no cover - best-effort cleanup
                pass

    def score(self, content: str, *, context: str | None = None) -> float:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if context is not None and not isinstance(context, str):
            raise TypeError("context must be a string or None")
        if not content.strip():
            return 0.0
        with self._lock:
            self._lifecycle.cancel()
            try:
                engine = self._ensure_engine()
                return engine.score(content, context=context, prompts=self._config.prompts)
            finally:
                self._lifecycle.release()

    def close(self) -> None:
        with self._lock:
            self._lifecycle.close()
