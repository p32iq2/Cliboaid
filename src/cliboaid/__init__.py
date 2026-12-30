"""Context-aware sensitive information detection, explanation, and redaction."""

from .api import Detector
from .config import (
    Config,
    DecisionConfig,
    DecisionPrompts,
    LlmConfig,
    LlmPrompts,
    load_config,
    parse_config,
)
from .errors import (
    BackendError,
    CliboaidError,
    ConfigError,
    DetectorClosedError,
    FeatureDisabledError,
    InputTooLongError,
    MissingDependencyError,
    ModelLoadError,
)
from .protocols import DecisionModel, LlmComponent
from .results import Analysis, Detection

__all__ = [
    "Analysis",
    "BackendError",
    "CliboaidError",
    "Config",
    "ConfigError",
    "DecisionConfig",
    "DecisionModel",
    "DecisionPrompts",
    "Detection",
    "Detector",
    "DetectorClosedError",
    "FeatureDisabledError",
    "InputTooLongError",
    "LlmComponent",
    "LlmConfig",
    "LlmPrompts",
    "MissingDependencyError",
    "ModelLoadError",
    "load_config",
    "parse_config",
]
__version__ = "0.1.0"
