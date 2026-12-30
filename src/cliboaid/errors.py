"""Typed errors raised by Cliboaid."""


class CliboaidError(Exception):
    """Base class for all library errors."""


class ConfigError(CliboaidError):
    """Configuration is missing or invalid."""


class ModelLoadError(CliboaidError):
    """A configured model could not be loaded."""


class MissingDependencyError(ModelLoadError):
    """Optional backend dependencies are not installed."""


class BackendError(CliboaidError):
    """A model backend failed while serving a request."""


class FeatureDisabledError(CliboaidError):
    """An explicitly requested feature is disabled in configuration."""


class DetectorClosedError(CliboaidError):
    """The detector or one of its components has been closed."""


class InputTooLongError(CliboaidError):
    """Input does not fit within the configured model context length."""
