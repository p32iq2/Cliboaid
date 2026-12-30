"""Application configuration (separate from the Cliboaid library config)."""

from __future__ import annotations

import ipaddress
import logging
import os
import stat
import tempfile
import tomllib
import urllib.parse
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import tomli_w

from . import APP_CONFIG_DIR_NAME

logger = logging.getLogger(__name__)


class AppConfigError(ValueError):
    """Raised when the application configuration is invalid."""


def safe_expanduser(
    value: str | os.PathLike[str], *, field: str = "path"
) -> Path:
    """Expand ``~`` safely, converting RuntimeError/KeyError to AppConfigError."""
    try:
        raw = os.fspath(value)
    except TypeError:
        raise AppConfigError(f"{field} must be a path string") from None
    try:
        return Path(raw).expanduser()
    except (RuntimeError, KeyError, OSError, ValueError) as exc:
        raise AppConfigError(
            f"{field} has an invalid home-relative path: {raw!r} ({exc})"
        ) from None


def resolve_app_config_path(
    value: str | os.PathLike[str],
    *,
    field: str = "config path",
    base_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Return an absolute, normalized config path without raising raw errors."""
    path = safe_expanduser(value, field=field)
    try:
        if not path.is_absolute():
            base = safe_expanduser(base_dir, field=field) if base_dir else Path.cwd()
            if not base.is_absolute():
                base = Path.cwd() / base
            path = base / path
        return path.resolve(strict=False)
    except AppConfigError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise AppConfigError(f"Invalid {field}: {path} ({exc})") from None


def is_loopback_host(host: str | None) -> bool:
    """Return True for localhost/*.localhost, trailing-dot forms, and loopback IPs."""
    if not host or not isinstance(host, str):
        return False
    normalized = host.strip().strip("[]").lower().rstrip(".")
    if not normalized:
        return False
    if normalized == "localhost":
        return True
    if normalized.endswith(".localhost") and len(normalized) > len(".localhost"):
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def validate_remote_base_url(value: str) -> None:
    """Validate a Guard-managed remote provider base URL.

    Single source of truth shared by config loading, runtime overrides, and
    Settings UI: http/https only, valid host/port, no credentials/userinfo,
    no whitespace/control characters, and HTTPS required for non-loopback hosts
    (plain HTTP is allowed only for loopback endpoints).
    """
    if not isinstance(value, str):
        raise AppConfigError("Base URL must be a string")
    candidate = value.strip()
    if not candidate:
        raise AppConfigError("Base URL is required")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in candidate):
        raise AppConfigError("Base URL must not contain whitespace or control characters")
    try:
        parsed = urllib.parse.urlsplit(candidate)
    except ValueError:
        raise AppConfigError("Base URL is not a valid URL") from None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise AppConfigError("Base URL must use an http:// or https:// URL")
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
    ):
        raise AppConfigError(
            "Base URL must not include credentials/userinfo; use the API key field"
        )
    try:
        hostname = parsed.hostname
        # Accessing .port validates malformed/out-of-range ports.
        _ = parsed.port
    except ValueError:
        raise AppConfigError("Base URL has an invalid host or port") from None
    if not parsed.netloc or not hostname:
        raise AppConfigError("Base URL must include a host")
    if scheme == "http" and not is_loopback_host(hostname):
        raise AppConfigError(
            "Base URL must use https:// for non-loopback hosts "
            "(plain http is only allowed for loopback endpoints)"
        )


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
    api_key: str = field(default="", repr=False)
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
        # Custom endpoints use chat-completions Yes/No scoring; the
        # proprietary /decisions endpoint is OpenRouter-specific.
        "decisions_api": False,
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
        # The XDG Base Directory spec says paths must be absolute; ignore
        # relative/invalid values (including syntactically non-absolute ~ paths).
        if os.path.isabs(raw):
            try:
                candidate = Path(raw)
                if candidate.is_absolute():
                    return candidate
            except (OSError, ValueError):
                pass
        logger.warning("Ignoring invalid XDG_CONFIG_HOME value: %r", raw)
    home_raw = env.get("HOME", "").strip()
    if home_raw:
        if os.path.isabs(home_raw):
            return Path(home_raw) / ".config"
    try:
        home = Path.home()
    except (RuntimeError, KeyError, OSError) as exc:
        raise AppConfigError(
            f"Could not determine home directory for configuration ({exc})"
        ) from None
    if not home.is_absolute():
        raise AppConfigError(
            "Could not determine an absolute home directory for configuration"
        )
    return home / ".config"


def xdg_state_home(environ: Mapping[str, str] | None = None) -> Path:
    """Return an absolute XDG state directory (default: ~/.local/state)."""
    env = os.environ if environ is None else environ
    raw = env.get("XDG_STATE_HOME", "").strip()
    if raw:
        if os.path.isabs(raw):
            try:
                candidate = Path(raw)
                if candidate.is_absolute():
                    return candidate
            except (OSError, ValueError):
                pass
        logger.warning("Ignoring invalid XDG_STATE_HOME value: %r", raw)
    home_raw = env.get("HOME", "").strip()
    if home_raw and os.path.isabs(home_raw):
        return Path(home_raw) / ".local" / "state"
    try:
        home = Path.home()
    except (RuntimeError, KeyError, OSError) as exc:
        raise AppConfigError(
            f"Could not determine home directory for state ({exc})"
        ) from None
    if not home.is_absolute():
        raise AppConfigError(
            "Could not determine an absolute home directory for state"
        )
    return home / ".local" / "state"


def default_log_path(environ: Mapping[str, str] | None = None) -> Path:
    return xdg_state_home(environ) / APP_CONFIG_DIR_NAME / "guard.log"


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
        return resolve_app_config_path(raw, field="cliboaid.config_path")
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


def parse_app_config(
    data: Mapping[str, Any], *, base_dir: str | os.PathLike[str] | None = None
) -> AppConfig:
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
    config_path = _expect_str(
        cliboaid.get("config_path", ""), "cliboaid.config_path"
    ).strip()
    if config_path:
        config_path = str(
            resolve_app_config_path(
                config_path, field="cliboaid.config_path", base_dir=base_dir
            )
        )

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
    if remote_base_url:
        validate_remote_base_url(remote_base_url)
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
        # Older app configs may omit remote.decision_model even with
        # use_for_decision=true (see test_old_remote_config_without_decision_model).
        # They still load so users can repair them; runtime applies a clear
        # RemoteConfigError and Settings requires a decision model on save.
        if (
            REMOTE_PROVIDERS[remote_provider].get("requires_key")
            and not remote_api_key
        ):
            raise AppConfigError(
                f"remote.api_key is required for provider {remote_provider!r}"
            )

    return AppConfig(
        protection=ProtectionConfig(enabled=enabled, threshold=threshold),
        cliboaid=CliboaidConfig(config_path=config_path),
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


def _tighten_permissions(path: Path, mode: int) -> None:
    """Best-effort chmod for files/dirs owned by the current user."""
    try:
        info = path.stat()
        if info.st_uid != os.geteuid():
            return
        if stat.S_IMODE(info.st_mode) == mode:
            return
        os.chmod(path, mode)
    except OSError:
        pass


def _fsync_directory(path: Path) -> None:
    try:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _is_app_config_directory(path: Path) -> bool:
    try:
        app_dir = default_app_config_path().parent.resolve(strict=False)
        return path.resolve(strict=False) == app_dir
    except (AppConfigError, OSError, RuntimeError, ValueError):
        return False


def load_app_config(path: str | Path) -> AppConfig:
    config_path = resolve_app_config_path(path, field="config path")
    if not config_path.is_file():
        return AppConfig()
    # Tighten the app-owned config file (0600). Only tighten the directory
    # when it is the app-owned $XDG_CONFIG_HOME/cliboaid-guard directory;
    # custom parent directories must keep their existing permissions.
    _tighten_permissions(config_path, 0o600)
    if _is_app_config_directory(config_path.parent):
        _tighten_permissions(config_path.parent, 0o700)
    try:
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise AppConfigError(f"Invalid TOML in {config_path}: {exc}") from None
    except UnicodeDecodeError as exc:
        raise AppConfigError(
            f"Invalid UTF-8 in {config_path}: {exc.reason} at byte {exc.start}"
        ) from None
    except OSError as exc:
        raise AppConfigError(f"Could not read {config_path}: {exc}") from None
    return parse_app_config(data, base_dir=config_path.parent)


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


def normalize_app_config(
    config: AppConfig, *, base_dir: str | os.PathLike[str] | None = None
) -> AppConfig:
    """Return a validated AppConfig with paths/URLs normalized."""
    if not isinstance(config, AppConfig):
        raise AppConfigError("Configuration must be an AppConfig instance")
    return parse_app_config(config_to_dict(config), base_dir=base_dir)


def validate_app_config(config: AppConfig) -> None:
    """Validate an AppConfig before persisting or applying it."""
    if not isinstance(config, AppConfig):
        raise AppConfigError("Configuration must be an AppConfig instance")
    normalized = normalize_app_config(config)
    remote = normalized.remote
    if remote.enabled and remote.use_for_decision and not remote.decision_model.strip():
        # Legacy configs are allowed to load so they can be repaired, but a
        # newly saved config must be complete.
        raise AppConfigError(
            "remote.decision_model is required when remote.use_for_decision is true"
        )


def backup_config_file(path: str | Path) -> Path | None:
    """Back up an existing config file to a private sibling .bak file.

    Returns the backup path, or None when the source file does not exist.
    Existing backups are preserved by choosing .bak.1, .bak.2, ...
    """
    source = resolve_app_config_path(path, field="config path")
    if not source.is_file():
        return None
    candidate = source.with_name(source.name + ".bak")
    suffix = 1
    while candidate.exists():
        candidate = source.with_name(f"{source.name}.bak.{suffix}")
        suffix += 1
    try:
        data = source.read_bytes()
    except OSError as exc:
        raise AppConfigError(f"Could not read {source} for backup: {exc}") from None
    try:
        fd = os.open(
            candidate,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _tighten_permissions(candidate, 0o600)
        _fsync_directory(candidate.parent)
    except Exception as exc:
        try:
            candidate.unlink()
        except OSError:
            pass
        if isinstance(exc, OSError):
            raise AppConfigError(f"Could not back up {source}: {exc}") from None
        raise
    return candidate


def save_app_config(config: AppConfig, path: str | Path) -> None:
    """Atomically write the app config with private permissions."""
    config_path = resolve_app_config_path(path, field="config path")
    normalized = normalize_app_config(config, base_dir=config_path.parent)
    validate_app_config(normalized)
    parent = config_path.parent
    parent_existed = parent.exists()
    try:
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError as exc:
        raise AppConfigError(
            f"Could not create config directory {parent}: {exc}"
        ) from None
    if not parent_existed or _is_app_config_directory(parent):
        _tighten_permissions(parent, 0o700)
    text = tomli_w.dumps(config_to_dict(normalized))
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=".config-", suffix=".toml", dir=parent
        )
    except OSError as exc:
        raise AppConfigError(
            f"Could not write temporary config in {parent}: {exc}"
        ) from None
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, config_path)
        _tighten_permissions(config_path, 0o600)
        _fsync_directory(parent)
    except Exception:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise


def with_threshold(config: AppConfig, threshold: float) -> AppConfig:
    return replace(config, protection=replace(config.protection, threshold=threshold))
