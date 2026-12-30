"""Fetch OpenAI-compatible provider model catalogs for Guard's Settings GUI.

Uses only the standard library. Supports OpenRouter (including the separate
Decisions model catalog and per-model reasoning metadata), OpenCode Go/Zen, and
generic OpenAI-compatible ``/models`` endpoints. Results are normalized into
model IDs plus optional reasoning metadata; fetching runs in a worker thread
from the dialog so the GUI never blocks on network I/O.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from .config import REASONING_EFFORTS

_EFFORT_SET = set(REASONING_EFFORTS)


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


def _normalize_efforts(values: Any) -> tuple[str, ...]:
    if not isinstance(values, list):
        return ()
    found: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        effort = value.strip().lower()
        if effort in _EFFORT_SET:
            found.add(effort)
    return tuple(effort for effort in REASONING_EFFORTS if effort in found)


def _reasoning_info(item: dict[str, Any]) -> ReasoningInfo:
    efforts: tuple[str, ...] = ()
    mandatory = False
    supported: bool | None = None
    default_effort: str | None = None
    default_enabled: bool | None = None

    reasoning = item.get("reasoning")
    if isinstance(reasoning, dict):
        supported = True
        efforts = _normalize_efforts(reasoning.get("supported_efforts"))
        mandatory = bool(reasoning.get("mandatory", False))
        raw_default = reasoning.get("default_effort")
        if isinstance(raw_default, str) and raw_default.strip():
            default_effort = raw_default.strip().lower()
        raw_enabled = reasoning.get("default_enabled")
        if isinstance(raw_enabled, bool):
            default_enabled = raw_enabled

    capabilities = item.get("capabilities")
    if isinstance(capabilities, dict):
        cap_reasoning = capabilities.get("reasoning")
        if isinstance(cap_reasoning, dict):
            flag = cap_reasoning.get("supported")
            if flag is False:
                supported = False
            elif flag is True and supported is None:
                supported = True
            extra = (
                cap_reasoning.get("effort")
                or cap_reasoning.get("efforts")
                or cap_reasoning.get("supported_efforts")
            )
            normalized_extra = _normalize_efforts(extra)
            if normalized_extra:
                efforts = normalized_extra
            if isinstance(cap_reasoning.get("mandatory"), bool):
                mandatory = mandatory or bool(cap_reasoning["mandatory"])

    return ReasoningInfo(
        efforts=efforts,
        mandatory=mandatory,
        supported=supported,
        default_effort=default_effort,
        default_enabled=default_enabled,
    )


def _get_json(url: str, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        raise CatalogError(f"Provider returned HTTP {exc.code} for /models") from None
    except urllib.error.URLError as exc:
        raise CatalogError(f"Could not reach provider models endpoint: {exc.reason}") from None
    except TimeoutError:
        raise CatalogError("Timed out loading provider models") from None
    except OSError:
        raise CatalogError("Could not reach provider models endpoint") from None
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CatalogError("Provider models endpoint returned invalid JSON") from None
    if not isinstance(parsed, dict):
        raise CatalogError("Provider models endpoint returned an unexpected response")
    return parsed


def fetch_provider_catalog(
    base_url: str, *, api_key: str | None = None, timeout: float = 15.0
) -> ProviderCatalog:
    parsed_url = urlparse(base_url.strip())
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise CatalogError("Base URL must be an http:// or https:// URL")
    base = base_url.strip().rstrip("/")
    models_url = base if base.endswith("/models") else base + "/models"
    headers = {
        "Accept": "application/json",
        "User-Agent": "cliboaid-guard/0.1",
    }
    key = (api_key or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    general = _get_json(models_url, headers, timeout)
    data = general.get("data")
    if not isinstance(data, list):
        raise CatalogError("Provider models response has no data list")

    chat_ids: list[str] = []
    reasoning_by_model: dict[str, ReasoningInfo] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        model_id = model_id.strip()
        architecture = item.get("architecture")
        if isinstance(architecture, dict):
            outputs = architecture.get("output_modalities")
            if isinstance(outputs, list) and outputs:
                normalized = {str(value).lower() for value in outputs}
                if "text" not in normalized:
                    continue
        item_type = item.get("type")
        if isinstance(item_type, str) and item_type.lower() not in {
            "chat",
            "text",
            "language",
        }:
            continue
        if model_id not in chat_ids:
            chat_ids.append(model_id)
        reasoning_by_model[model_id] = _reasoning_info(item)

    chat_ids.sort(key=str.lower)

    decision_ids: list[str] = []
    try:
        decisions = _get_json(
            models_url + "?output_modalities=decisions", headers, timeout
        )
        decision_data = decisions.get("data")
        if isinstance(decision_data, list):
            for item in decision_data:
                if not isinstance(item, dict):
                    continue
                model_id = item.get("id")
                if isinstance(model_id, str) and model_id.strip():
                    model_id = model_id.strip()
                    if model_id not in decision_ids:
                        decision_ids.append(model_id)
    except CatalogError:
        # Not every OpenAI-compatible endpoint supports the Decisions filter
        # (OpenCode Go/Zen, generic servers). Fall back to inspecting the full
        # catalog for decisions output endpoints.
        for item in data:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            architecture = item.get("architecture")
            outputs = (
                architecture.get("output_modalities")
                if isinstance(architecture, dict)
                else None
            )
            endpoints = item.get("endpoints")
            is_decisions = (
                isinstance(outputs, list)
                and any(str(value).lower() == "decisions" for value in outputs)
            ) or (
                isinstance(endpoints, list)
                and any(
                    isinstance(value, str) and "/decisions" in value
                    for value in endpoints
                )
            )
            if is_decisions and model_id.strip() not in decision_ids:
                decision_ids.append(model_id.strip())

    return ProviderCatalog(
        chat_models=tuple(chat_ids),
        decision_models=tuple(decision_ids),
        reasoning=reasoning_by_model,
    )
