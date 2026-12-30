"""Fetch OpenAI-compatible provider model catalogs for Guard's Settings GUI.

Uses only the standard library. Supports OpenRouter (including the separate
Decisions model catalog and per-model reasoning metadata), OpenCode Go/Zen, and
generic OpenAI-compatible ``/models`` endpoints. Results are normalized into
model IDs plus optional reasoning metadata; fetching runs in a worker thread
from the dialog so the GUI never blocks on network I/O.
"""

from __future__ import annotations

import http.client
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from .config import REASONING_EFFORTS, AppConfigError, validate_remote_base_url

_EFFORT_SET = set(REASONING_EFFORTS)
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_KNOWN_ENDPOINT_SUFFIXES = (
    "/chat/completions",
    "/completions",
    "/decisions",
    "/models",
    "/responses",
)


class CatalogError(RuntimeError):
    """Safe provider-catalog fetching error (never includes API keys)."""


@dataclass(frozen=True)
class ReasoningInfo:
    efforts: tuple[str, ...] = ()
    mandatory: bool = False
    supported: bool | None = None
    default_effort: str | None = None
    default_enabled: bool | None = None


@dataclass(frozen=True)
class ProviderCatalog:
    chat_models: tuple[str, ...] = ()
    decision_models: tuple[str, ...] = ()
    reasoning: dict[str, ReasoningInfo] = field(default_factory=dict)


def normalize_provider_base_url(base_url: str) -> str:
    """Validate and normalize a provider base URL.

    Validation policy comes from :func:`cliboaid_guard.config.validate_remote_base_url`
    (http/https, host/port, no credentials/control characters, HTTPS for
    non-loopback hosts). This helper then drops query/fragment components and
    known endpoint suffixes (``/models``, ``/chat/completions``,
    ``/decisions``, ``/completions``, ``/responses``) so catalog and provider
    URLs can be constructed reliably.
    """
    raw = (base_url or "").strip()
    if not raw:
        raise CatalogError("Base URL is required")
    try:
        validate_remote_base_url(raw)
    except AppConfigError as exc:
        raise CatalogError(str(exc)) from None
    try:
        parsed = urlparse(raw)
    except ValueError:
        raise CatalogError("Base URL is not a valid URL") from None
    scheme = parsed.scheme.lower()
    path = parsed.path or ""
    while path.endswith("/") and path != "/":
        path = path[:-1]
    lowered = path.lower()
    for suffix in _KNOWN_ENDPOINT_SUFFIXES:
        if lowered.endswith(suffix):
            path = path[: -len(suffix)]
            break
    path = path.rstrip("/")
    return f"{scheme}://{parsed.netloc}{path}"


def build_catalog_urls(
    base_url: str, *, decisions_api: bool = False
) -> tuple[str, str | None]:
    """Return ``(models_url, decisions_models_url)`` for a base URL."""
    normalized = normalize_provider_base_url(base_url)
    models_url = normalized + "/models"
    decisions_url = (
        models_url + "?output_modalities=decisions" if decisions_api else None
    )
    return models_url, decisions_url


def _normalize_efforts(values: Any) -> tuple[str, ...]:
    found: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, str):
            for token in re.split(r"[\s,]+", value.strip()):
                effort = token.lower()
                if effort in _EFFORT_SET:
                    found.add(effort)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                collect(item)

    collect(values)
    return tuple(effort for effort in REASONING_EFFORTS if effort in found)


def _real_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _reasoning_info(item: dict[str, Any]) -> ReasoningInfo:
    efforts: set[str] = set()
    mandatory = False
    supported_flags: list[bool] = []
    default_effort: str | None = None
    default_enabled: bool | None = None

    def merge_efforts(raw: Any) -> bool:
        normalized = _normalize_efforts(raw)
        if normalized:
            efforts.update(normalized)
            return True
        return False

    def merge_block(block: Any) -> None:
        nonlocal mandatory, default_effort, default_enabled
        if isinstance(block, bool):
            supported_flags.append(block)
            return
        if not isinstance(block, dict):
            return

        if "supported" in block:
            flag = _real_bool(block.get("supported"))
            if flag is not None:
                supported_flags.append(flag)

        for key in ("supported_efforts", "efforts", "effort", "supported_effort"):
            if key in block:
                merge_efforts(block.get(key))

        if "mandatory" in block:
            flag = _real_bool(block.get("mandatory"))
            if flag is not None and flag:
                mandatory = True

        if "default_effort" in block:
            raw_default = block.get("default_effort")
            if isinstance(raw_default, str):
                effort = raw_default.strip().lower()
                if effort in _EFFORT_SET:
                    default_effort = effort

        if "default_enabled" in block:
            flag = _real_bool(block.get("default_enabled"))
            if flag is not None:
                default_enabled = flag

    merge_block(item.get("reasoning"))

    capabilities = item.get("capabilities")
    if isinstance(capabilities, dict):
        merge_block(capabilities.get("reasoning"))

    supported_parameters = item.get("supported_parameters")
    if isinstance(supported_parameters, (list, tuple, set)):
        names = {
            value.strip().lower()
            for value in supported_parameters
            if isinstance(value, str)
        }
        if names & {"reasoning", "reasoning_effort", "include_reasoning"}:
            supported_flags.append(True)

    if any(flag is False for flag in supported_flags):
        supported: bool | None = False
    elif any(flag is True for flag in supported_flags):
        supported = True
    elif efforts or mandatory or default_enabled is True or default_effort is not None:
        supported = True
    else:
        supported = None

    return ReasoningInfo(
        efforts=tuple(effort for effort in REASONING_EFFORTS if effort in efforts),
        mandatory=mandatory,
        supported=supported,
        default_effort=default_effort,
        default_enabled=default_enabled,
    )


class _CatalogRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so Authorization headers never follow cross-origin hops."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise CatalogError(
            "Provider models endpoint tried to redirect; use the final https URL directly"
        )


def _get_json(
    url: str, headers: dict[str, str], timeout: float, *, label: str = "models"
) -> dict[str, Any]:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        opener = urllib.request.build_opener(_CatalogRedirectHandler())
        with opener.open(request, timeout=timeout) as response:
            length_header = response.headers.get("Content-Length")
            if length_header:
                try:
                    if int(length_header) > _MAX_RESPONSE_BYTES:
                        raise CatalogError("Provider catalog response is too large")
                except ValueError:
                    pass
            body = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(body) > _MAX_RESPONSE_BYTES:
                raise CatalogError("Provider catalog response is too large")
    except CatalogError:
        raise
    except urllib.error.HTTPError as exc:
        raise CatalogError(
            f"Provider returned HTTP {exc.code} for /{label}"
        ) from None
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise CatalogError(
            f"Could not reach provider models endpoint: {reason}"
        ) from None
    except TimeoutError:
        raise CatalogError("Timed out loading provider models") from None
    except (http.client.HTTPException, ValueError, OSError):
        raise CatalogError("Could not reach provider models endpoint") from None
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CatalogError("Provider models endpoint returned invalid JSON") from None
    if not isinstance(parsed, dict):
        raise CatalogError("Provider models endpoint returned an unexpected response")
    return parsed


def _decision_ids_from_metadata(
    data: list[Any], chat_ids: set[str]
) -> list[str]:
    decision_ids: list[str] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        model_id = model_id.strip()
        if model_id in seen or model_id in chat_ids:
            continue
        architecture = item.get("architecture")
        outputs = (
            architecture.get("output_modalities")
            if isinstance(architecture, dict)
            else None
        )
        endpoints = item.get("endpoints")
        item_type = item.get("type")
        is_decisions = (
            (
                isinstance(outputs, list)
                and any(str(value).lower() == "decisions" for value in outputs)
            )
            or (
                isinstance(endpoints, list)
                and any(
                    isinstance(value, str) and "/decisions" in value
                    for value in endpoints
                )
            )
            or (
                isinstance(item_type, str)
                and item_type.strip().lower() in {"decisions", "decision"}
            )
        )
        if is_decisions:
            seen.add(model_id)
            decision_ids.append(model_id)
    return decision_ids


def fetch_provider_catalog(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout: float = 15.0,
    decisions_api: bool = False,
) -> ProviderCatalog:
    normalized = normalize_provider_base_url(base_url)
    models_url = normalized + "/models"
    headers = {
        "Accept": "application/json",
        "User-Agent": "cliboaid-guard/0.1",
    }
    key = (api_key or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    general = _get_json(models_url, headers, timeout, label="models")
    data = general.get("data")
    if not isinstance(data, list):
        raise CatalogError("Provider models response has no data list")

    chat_ids: list[str] = []
    chat_seen: set[str] = set()
    all_ids: set[str] = set()
    reasoning_by_model: dict[str, ReasoningInfo] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        model_id = model_id.strip()
        all_ids.add(model_id)
        architecture = item.get("architecture")
        if isinstance(architecture, dict):
            outputs = architecture.get("output_modalities")
            if isinstance(outputs, list) and outputs:
                normalized_outputs = {str(value).lower() for value in outputs}
                if "text" not in normalized_outputs:
                    continue
        item_type = item.get("type")
        if isinstance(item_type, str) and item_type.lower() not in {
            "chat",
            "text",
            "language",
        }:
            continue
        if model_id not in chat_seen:
            chat_seen.add(model_id)
            chat_ids.append(model_id)
        reasoning_by_model[model_id] = _reasoning_info(item)

    chat_ids.sort(key=str.lower)

    decision_ids: list[str] = []
    metadata_decision_ids = _decision_ids_from_metadata(data, chat_seen)
    if decisions_api:
        try:
            decisions = _get_json(
                models_url + "?output_modalities=decisions",
                headers,
                timeout,
                label="models?output_modalities=decisions",
            )
        except CatalogError:
            decisions = None
        candidate_ids: list[str] = []
        candidate_seen: set[str] = set()
        decision_data = decisions.get("data") if isinstance(decisions, dict) else None
        if isinstance(decision_data, list):
            for item in decision_data:
                if not isinstance(item, dict):
                    continue
                model_id = item.get("id")
                if not isinstance(model_id, str) or not model_id.strip():
                    continue
                model_id = model_id.strip()
                if model_id not in candidate_seen:
                    candidate_seen.add(model_id)
                    candidate_ids.append(model_id)
        # The filtered endpoint is only trustworthy when it returned a
        # non-empty list that is not the unfiltered/chat catalog. When the
        # general catalog contains only decision models, an identical list is
        # expected and valid.
        overlaps_chat = any(model_id in chat_seen for model_id in candidate_ids)
        non_decision_ids = all_ids - set(metadata_decision_ids)
        identical_unfiltered = (
            bool(non_decision_ids) and set(candidate_ids) == all_ids
        )
        if candidate_ids and not overlaps_chat and not identical_unfiltered:
            decision_ids = candidate_ids
        else:
            decision_ids = metadata_decision_ids
    else:
        decision_ids = metadata_decision_ids

    return ProviderCatalog(
        chat_models=tuple(chat_ids),
        decision_models=tuple(decision_ids),
        reasoning=reasoning_by_model,
    )
