"""Application configuration (separate from the Cliboaid library config)."""

from __future__ import annotations

import os
import tempfile
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import tomli_w

from . import APP_CONFIG_DIR_NAME


class AppConfigError(ValueError):
    """Raised when the application configuration is invalid."""


@dataclass(frozen=True)
class ProtectionConfig:
    enabled: bool = True
    # Strictly: warn when score > threshold. Default is 60%.
    threshold: float = 0.60


@dataclass(frozen=True)
class CliboaidConfig:
    # Empty means: use $XDG_CONFIG_HOME/cliboaid/cliboaid.toml if present.
    config_path: str = ""


@dataclass(frozen=True)
class UiConfig:
    notifications: bool = True
    open_dialog_automatically: bool = False


@dataclass(frozen=True)
class AiConfig:
    preload: bool = True


@dataclass(frozen=True)
class PrivacyConfig:
    allow_remote_detection: bool = False
    allow_remote_actions: bool = False


@dataclass(frozen=True)
class RemoteConfig:
    """Optional Guard-managed remote OpenAI-compatible provider override.

    When enabled, Guard applies this provider to the loaded Cliboaid config at
    runtime (without rewriting the Cliboaid TOML/prompts). The API key is
    stored in the app config (mode 0600) and passed to the Cliboaid library.
    """

    enabled: bool = False
    provider: str = "openrouter"
    base_url: str = ""
    model: str = ""
    decision_model: str = ""
    reasoning_effort: str = ""
    api_key: str = ""
    use_for_llm: bool = True
    use_for_decision: bool = False


# OpenRouter Decisions API models (POST /api/v1/decisions, output_modalities=decisions).
OPENROUTER_DECISION_MODELS: tuple[str, ...] = (
    "typesafe/jev-1.14",
    "cloudflare/clef-flash",
    "cloudflare/clef",
    "perplexity/pplx-decider-flash-v1.3:free",
    "perplexity/pplx-decider-v1.3:free",
    "liquid/d1.2",
)

REASONING_EFFORTS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


REMOTE_PROVIDERS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "models": (
            "deepseek/deepseek-v4.1-flash",
            "z-ai/glm-5.3-flash",
            "deepseek/deepseek-v4.1-flash-1214",
        ),
        "requires_key": True,
        "decisions_api": True,
    },
    "opencode_go": {
        "label": "OpenCode Go",
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "models": ("deepseek-v4.1-flash", "glm-5.3-flash"),
        "requires_key": True,
        "decisions_api": False,
    },
    "opencode_zen": {
        "label": "OpenCode Zen",
        "base_url": "https://opencode.ai/inference/openai/v1",
        "models": ("deepseek-v4.1-flash", "glm-5.3-flash", "big-pickle"),
        "requires_key": True,
        "decisions_api": False,
    },
    "custom": {
        "label": "Custom OpenAI-compatible API",
        "base_url": "",
        "models": (),
        "requires_key": False,
        "decisions_api": True,
    },
}


@dataclass(frozen=True)
class AppConfig:
    protection: ProtectionConfig = field(default_factory=ProtectionConfig)
    cliboaid: CliboaidConfig = field(default_factory=CliboaidConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    ai: AiConfig = field(default_factory=AiConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    remote: RemoteConfig = field(default_factory=RemoteConfig)


def xdg_config_home(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    raw = env.get("XDG_CONFIG_HOME", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".config"


def default_app_config_path(environ: Mapping[str, str] | None = None) -> Path:
    return xdg_config_home(environ) / APP_CONFIG_DIR_NAME / "config.toml"


def default_cliboaid_config_path(environ: Mapping[str, str] | None = None) -> Path:
    return xdg_config_home(environ) / "cliboaid" / "cliboaid.toml"


def resolve_cliboaid_config_path(
    config: AppConfig, environ: Mapping[str, str] | None = None
) -> Path | None:
    """Resolve the configured Cliboaid TOML path.

    An explicitly configured path is returned even if it does not exist so that
    the UI can report the missing file. When no path is configured, the XDG
    default is used only if it exists.
    """
    raw = config.cliboaid.config_path.strip()
    if raw:
        return Path(raw).expanduser()
    default = default_cliboaid_config_path(environ)
    return default if default.is_file() else None


def _expect_table(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise AppConfigError(f"[{key}] must be a table")
    return value


def _check_keys(table: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise AppConfigError(f"Unknown key(s) in {where}: {', '.join(unknown)}")


def _expect_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise AppConfigError(f"{field_name} must be true or false")
    return value


def _expect_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise AppConfigError(f"{field_name} must be a string")
    return value


def _expect_threshold(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AppConfigError("protection.threshold must be a number between 0 and 1")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise AppConfigError("protection.threshold must be between 0 and 1")
    return number


def parse_app_config(data: Mapping[str, Any]) -> AppConfig:
    if not isinstance(data, dict):
        raise AppConfigError("Configuration must be a TOML table")
    _check_keys(
        data,
        {"protection", "cliboaid", "ui", "ai", "privacy", "remote"},
        "configuration",
    )

    protection = _expect_table(data, "protection")
    _check_keys(protection, {"enabled", "threshold"}, "[protection]")
    enabled = _expect_bool(protection.get("enabled", True), "protection.enabled")
    threshold = _expect_threshold(protection.get("threshold", 0.60))

    cliboaid = _expect_table(data, "cliboaid")
    _check_keys(cliboaid, {"config_path"}, "[cliboaid]")
    config_path = _expect_str(cliboaid.get("config_path", ""), "cliboaid.config_path")

    ui = _expect_table(data, "ui")
    _check_keys(ui, {"notifications", "open_dialog_automatically"}, "[ui]")
    notifications = _expect_bool(ui.get("notifications", True), "ui.notifications")
    auto_open = _expect_bool(
        ui.get("open_dialog_automatically", False), "ui.open_dialog_automatically"
    )

    ai = _expect_table(data, "ai")
    _check_keys(ai, {"preload"}, "[ai]")
    preload = _expect_bool(ai.get("preload", True), "ai.preload")

    privacy = _expect_table(data, "privacy")
    _check_keys(
        privacy,
        {"allow_remote_detection", "allow_remote_actions"},
        "[privacy]",
    )
    allow_remote_detection = _expect_bool(
        privacy.get("allow_remote_detection", False), "privacy.allow_remote_detection"
    )
    allow_remote_actions = _expect_bool(
        privacy.get("allow_remote_actions", False), "privacy.allow_remote_actions"
    )

    remote = _expect_table(data, "remote")
    _check_keys(
        remote,
        {
            "enabled",
            "provider",
            "base_url",
            "model",
            "decision_model",
            "reasoning_effort",
            "api_key",
            "use_for_llm",
            "use_for_decision",
        },
        "[remote]",
    )
    remote_enabled = _expect_bool(remote.get("enabled", False), "remote.enabled")
    remote_provider = _expect_str(
        remote.get("provider", "openrouter"), "remote.provider"
    ).strip()
    if remote_provider not in REMOTE_PROVIDERS:
        raise AppConfigError(
            "remote.provider must be one of: " + ", ".join(sorted(REMOTE_PROVIDERS))
        )
    remote_base_url = _expect_str(remote.get("base_url", ""), "remote.base_url").strip()
    remote_model = _expect_str(remote.get("model", ""), "remote.model").strip()
    remote_decision_model = _expect_str(
        remote.get("decision_model", ""), "remote.decision_model"
    ).strip()
    remote_reasoning_effort = _expect_str(
        remote.get("reasoning_effort", ""), "remote.reasoning_effort"
    ).strip().lower()
    if remote_reasoning_effort and remote_reasoning_effort not in REASONING_EFFORTS:
        raise AppConfigError(
            "remote.reasoning_effort must be empty or one of: "
            + ", ".join(REASONING_EFFORTS)
        )
    remote_api_key = _expect_str(remote.get("api_key", ""), "remote.api_key").strip()
    remote_use_for_llm = _expect_bool(
        remote.get("use_for_llm", True), "remote.use_for_llm"
    )
    remote_use_for_decision = _expect_bool(
        remote.get("use_for_decision", False), "remote.use_for_decision"
    )
    if remote_enabled:
        if not remote_base_url:
            raise AppConfigError("remote.base_url is required when remote.enabled is true")
        if not (remote_use_for_llm or remote_use_for_decision):
            raise AppConfigError(
                "remote requires use_for_llm or use_for_decision when enabled"
            )
        if remote_use_for_llm and not remote_model:
            raise AppConfigError(
                "remote.model is required when remote.use_for_llm is true"
            )
        if (
            REMOTE_PROVIDERS[remote_provider].get("requires_key")
            and not remote_api_key
        ):
            raise AppConfigError(
                f"remote.api_key is required for provider {remote_provider!r}"
            )

    return AppConfig(
        protection=ProtectionConfig(enabled=enabled, threshold=threshold),
        cliboaid=CliboaidConfig(config_path=config_path.strip()),
        ui=UiConfig(
            notifications=notifications,
            open_dialog_automatically=auto_open,
        ),
        ai=AiConfig(preload=preload),
        privacy=PrivacyConfig(
            allow_remote_detection=allow_remote_detection,
            allow_remote_actions=allow_remote_actions,
        ),
        remote=RemoteConfig(
            enabled=remote_enabled,
            provider=remote_provider,
            base_url=remote_base_url,
            model=remote_model,
            decision_model=remote_decision_model,
            reasoning_effort=remote_reasoning_effort,
            api_key=remote_api_key,
            use_for_llm=remote_use_for_llm,
            use_for_decision=remote_use_for_decision,
        ),
    )


def load_app_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        return AppConfig()
    try:
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise AppConfigError(f"Invalid TOML in {config_path}: {exc}") from None
    except OSError as exc:
        raise AppConfigError(f"Could not read {config_path}: {exc}") from None
    return parse_app_config(data)


def config_to_dict(config: AppConfig) -> dict[str, Any]:
    return {
        "protection": {
            "enabled": config.protection.enabled,
            "threshold": config.protection.threshold,
        },
        "cliboaid": {"config_path": config.cliboaid.config_path},
        "ui": {
            "notifications": config.ui.notifications,
            "open_dialog_automatically": config.ui.open_dialog_automatically,
        },
        "ai": {"preload": config.ai.preload},
        "privacy": {
            "allow_remote_detection": config.privacy.allow_remote_detection,
            "allow_remote_actions": config.privacy.allow_remote_actions,
        },
        "remote": {
            "enabled": config.remote.enabled,
            "provider": config.remote.provider,
            "base_url": config.remote.base_url,
            "model": config.remote.model,
            "decision_model": config.remote.decision_model,
            "reasoning_effort": config.remote.reasoning_effort,
            "api_key": config.remote.api_key,
            "use_for_llm": config.remote.use_for_llm,
            "use_for_decision": config.remote.use_for_decision,
        },
    }


def save_app_config(config: AppConfig, path: str | Path) -> None:
    """Atomically write the app config with private permissions."""
    config_path = Path(path).expanduser()
    parent = config_path.parent
    parent_existed = parent.exists()
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not parent_existed:
        try:
            parent.chmod(0o700)
        except OSError:
            pass
    text = tomli_w.dumps(config_to_dict(config))
    fd, temp_name = tempfile.mkstemp(prefix=".config-", suffix=".toml", dir=parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, config_path)
    except Exception:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise


def with_threshold(config: AppConfig, threshold: float) -> AppConfig:
    return replace(config, protection=replace(config.protection, threshold=threshold))
