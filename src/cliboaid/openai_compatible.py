"""OpenAI-compatible remote/provider backend for explanation, redaction, and decisions.

Works with hosted OpenAI-compatible Chat Completions endpoints such as
OpenRouter, OpenCode Go/Zen, vLLM, and similar gateways. API keys can be given
directly in config or, preferably, through an environment variable name in
``api_key_env``. No provider-specific SDK is required.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import threading
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from ._prompt_safety import escape_untrusted_text
from .config import DecisionConfig, LlmConfig
from .errors import BackendError, FeatureDisabledError, ConfigError
from .llama_cpp import (
    MAX_RESPONSE_BYTES,
    _build_opener,
    _parse_json_object,
    _prompt_tokens_from_usage,
    _read_bounded,
    _read_error_body,
    _strip_thinking,
    _validate_http_url,
)


__all__ = [
    "OpenAICompatibleClient",
    "OpenAICompatibleDecisionModel",
    "OpenAICompatibleHTTPError",
    "OpenAICompatibleLlm",
    "OpenRouterDecisionsDecisionModel",
]


class OpenAICompatibleHTTPError(BackendError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _endpoint(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                part_type = item.get("type")
                # Only accept explicit text content parts. Reasoning/analysis
                # or unknown structured parts must not leak into the answer.
                if part_type not in {"text", "output_text"}:
                    continue
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif text is not None:
                    raise BackendError(
                        "Unexpected OpenAI-compatible chat response: "
                        "text content part is not a string"
                    )
            else:
                raise BackendError(
                    "Unexpected OpenAI-compatible chat response: "
                    "content part has unsupported type"
                )
        return "".join(parts)
    raise BackendError(
        "Unexpected OpenAI-compatible chat response: content has unsupported type"
    )


class OpenAICompatibleClient:
    """Small standard-library OpenAI-compatible Chat Completions client."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        api_key_env: str | None = None,
        timeout: float = 120.0,
        context_size: int = 8192,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ConfigError("OpenAI-compatible base URL must not be empty")
        if not isinstance(model, str) or not model.strip():
            raise ConfigError("OpenAI-compatible model must not be empty")
        validated_base = _validate_http_url(
            base_url, error_cls=ConfigError, what="OpenAI-compatible base URL"
        )
        self.base_url = validated_base.rstrip("/")
        self.endpoint = _endpoint(self.base_url)
        self.model = model.strip()
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.api_key_env = (
            api_key_env.strip()
            if isinstance(api_key_env, str) and api_key_env.strip()
            else None
        )
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ConfigError("OpenAI-compatible timeout must be a positive number")
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ConfigError("OpenAI-compatible timeout must be a positive number")
        if isinstance(context_size, bool) or not isinstance(context_size, int):
            raise ConfigError("OpenAI-compatible context_size must be an integer")
        if context_size <= 0:
            raise ConfigError("OpenAI-compatible context_size must be positive")
        self.context_size = context_size
        self._opener = _build_opener(self.base_url)
        self._use_compat_params = False

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "cliboaid/0.1",
        }
        key = self.api_key
        if key is None and self.api_key_env is not None:
            key = os.environ.get(self.api_key_env, "").strip()
            if not key:
                raise BackendError(
                    f"API key environment variable {self.api_key_env!r} is not set"
                )
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _post_url(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        validated_url = _validate_http_url(
            url, error_cls=BackendError, what="OpenAI-compatible endpoint URL"
        )
        headers = self._headers()
        request = urllib.request.Request(
            validated_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                body = _read_bounded(
                    response, MAX_RESPONSE_BYTES, what="OpenAI-compatible response"
                )
        except urllib.error.HTTPError as exc:
            detail = _read_error_body(exc, max_chars=400)
            raise OpenAICompatibleHTTPError(
                int(exc.code),
                f"OpenAI-compatible endpoint returned HTTP {exc.code}"
                + (f": {detail}" if detail else ""),
            ) from None
        except urllib.error.URLError as exc:
            raise BackendError(
                f"Could not reach OpenAI-compatible endpoint: {exc.reason}"
            ) from None
        except TimeoutError:
            raise BackendError("OpenAI-compatible request timed out") from None
        except (ValueError, http.client.HTTPException) as exc:
            raise BackendError(
                f"OpenAI-compatible request failed: {exc}"
            ) from None
        return _parse_json_object(body, label="OpenAI-compatible")

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post_url(self.endpoint, payload)

    @staticmethod
    def _compat_param_payload(payload: dict[str, Any]) -> dict[str, Any]:
        compat = dict(payload)
        max_tokens = compat.pop("max_tokens", None)
        if max_tokens is not None:
            compat["max_completion_tokens"] = max_tokens
        compat.pop("temperature", None)
        return compat

    @staticmethod
    def _is_unsupported_param_error(exc: OpenAICompatibleHTTPError) -> bool:
        if exc.status not in {400, 422}:
            return False
        message = str(exc).lower()
        if not any(
            phrase in message
            for phrase in (
                "unsupported",
                "not supported",
                "does not support",
                "unrecognized",
                "unknown",
                "not allowed",
                "invalid",
            )
        ):
            return False
        return any(
            name in message
            for name in ("max_tokens", "max_completion_tokens", "temperature")
        )

    def _post_chat_compatible(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._use_compat_params:
            return self._post_chat(self._compat_param_payload(payload))
        try:
            return self._post_chat(payload)
        except OpenAICompatibleHTTPError as exc:
            if not self._is_unsupported_param_error(exc):
                raise
            self._use_compat_params = True
            return self._post_chat(self._compat_param_payload(payload))

    def _extract_choice(
        self, parsed: dict[str, Any]
    ) -> tuple[dict[str, Any], Any, str | None, dict[str, Any]]:
        if not isinstance(parsed, dict):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: not a JSON object"
            )
        choices = parsed.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: missing choices"
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: choice is not an object"
            )
        message = choice.get("message")
        if not isinstance(message, dict):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: message is not an object"
            )
        finish_reason = choice.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: finish_reason is not a string"
            )
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: content has unsupported type"
            )
        return message, content, finish_reason, choice

    def chat(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        reasoning_effort: str | None = None,
    ) -> str:
        if not isinstance(system, str) or not isinstance(user, str):
            raise TypeError("system and user must be strings")
        safe_user = escape_untrusted_text(user)
        budget = max_tokens
        attempts = 0
        host = (urlparse(self.base_url).hostname or "").lower()
        # NOTE: reasoning style is selected by hostname only. Custom gateways
        # or aliases that proxy OpenRouter (or self-hosted endpoints named
        # *.openrouter.ai) cannot be distinguished because config has no
        # per-provider reasoning-style option; they receive reasoning_effort.
        is_openrouter = host == "openrouter.ai" or host.endswith(".openrouter.ai")
        while True:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": safe_user},
                ],
                "temperature": temperature,
                "max_tokens": budget,
                "stream": False,
            }
            if reasoning_effort:
                effort = reasoning_effort.strip().lower()
                if is_openrouter:
                    # OpenRouter unified reasoning control; exclude hides
                    # reasoning text from the response (still charged if used).
                    payload["reasoning"] = {"effort": effort, "exclude": True}
                else:
                    # OpenAI-compatible reasoning models (OpenCode Go/Zen, etc.)
                    payload["reasoning_effort"] = effort
            parsed = self._post_chat_compatible(payload)
            _message, content, finish_reason, _choice = self._extract_choice(parsed)
            result = _strip_thinking(_message_text(content))
            if finish_reason == "length":
                if attempts >= 2:
                    raise BackendError(
                        "OpenAI-compatible response was truncated at max_tokens; "
                        "increase llm.max_tokens or shorten the input/prompts"
                    )
                prompt_tokens = _prompt_tokens_from_usage(parsed)
                room = 0
                if self.context_size and prompt_tokens:
                    room = self.context_size - prompt_tokens - 32
                new_budget = budget * 2
                if room > 0:
                    new_budget = min(new_budget, room)
                if new_budget <= budget:
                    raise BackendError(
                        "OpenAI-compatible response was truncated at max_tokens; "
                        "increase llm.max_tokens or context_size"
                    )
                budget = new_budget
                attempts += 1
                continue
            if not result:
                raise BackendError("OpenAI-compatible endpoint returned an empty response")
            return result

    @staticmethod
    def _score_from_logprobs(parsed: dict[str, Any]) -> float | None:
        if not isinstance(parsed, dict):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: not a JSON object"
            )
        choices = parsed.get("choices")
        if not isinstance(choices, list):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: choices is not a list"
            )
        if not choices:
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: missing choices"
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: choice is not an object"
            )
        logprobs = choice.get("logprobs")
        if logprobs is None:
            return None
        if not isinstance(logprobs, dict):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: logprobs is not an object"
            )
        content = logprobs.get("content")
        if content is None:
            return None
        if not isinstance(content, list):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: logprobs content is not a list"
            )
        if not content:
            return None
        first = content[0]
        if not isinstance(first, dict):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: logprobs entry is not an object"
            )
        candidates = first.get("top_logprobs")
        if candidates is None:
            return None
        if not isinstance(candidates, list):
            raise BackendError(
                "Unexpected OpenAI-compatible chat response: top_logprobs is not a list"
            )
        yes = 0.0
        no = 0.0
        for item in candidates:
            if not isinstance(item, dict):
                raise BackendError(
                    "Unexpected OpenAI-compatible response: top_logprobs entry is not an object"
                )
            token = item.get("token")
            if not isinstance(token, str):
                raw = item.get("bytes")
                if isinstance(raw, list):
                    try:
                        token = bytes(raw).decode("utf-8")
                    except (TypeError, ValueError, UnicodeDecodeError):
                        token = ""
                else:
                    token = ""
            token = token.strip().lower().lstrip("▁ġ").strip()
            if token not in {"yes", "no"}:
                continue
            raw_logprob = item.get("logprob")
            if isinstance(raw_logprob, bool) or not isinstance(raw_logprob, (int, float)):
                raise BackendError(
                    "Unexpected OpenAI-compatible decision response: invalid logprob"
                )
            logprob = float(raw_logprob)
            if not math.isfinite(logprob):
                raise BackendError(
                    "Unexpected OpenAI-compatible decision response: non-finite logprob"
                )
            try:
                probability = math.exp(logprob)
            except OverflowError:
                continue
            if not math.isfinite(probability):
                continue
            if token == "yes":
                yes += probability
            else:
                no += probability
        total = yes + no
        if not math.isfinite(total) or total <= 0:
            return None
        score = yes / total
        if not math.isfinite(score):
            raise BackendError(
                "Unexpected OpenAI-compatible decision response: non-finite probability"
            )
        return max(0.0, min(1.0, score))

    def binary_probability(self, system: str, user: str) -> float:
        """Ask a one-token Yes/No question and return P(Yes).

        Uses OpenAI-style logprobs/top_logprobs when the provider supports
        them, and falls back to a short plain Yes/No answer (score 1.0/0.0)
        when logprobs are unavailable.
        """
        if not isinstance(system, str) or not isinstance(user, str):
            raise TypeError("system and user must be strings")
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": escape_untrusted_text(user)},
        ]
        logprobs_error: BackendError | None = None
        parsed: dict[str, Any] | None = None
        try:
            parsed = self._post_chat_compatible(
                {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "stream": False,
                    "logprobs": True,
                    "top_logprobs": 20,
                }
            )
        except OpenAICompatibleHTTPError as exc:
            if exc.status not in {400, 404, 422}:
                raise
            logprobs_error = exc
            parsed = None
        # Network/timeout/malformed-response BackendErrors must not trigger the
        # plain-answer fallback; only an explicit parameter-unsupported HTTP
        # error or missing Yes/No logprobs does.
        if parsed is not None:
            score = self._score_from_logprobs(parsed)
            if score is not None:
                return score
            logprobs_error = BackendError(
                "OpenAI-compatible decision response did not include Yes/No token logprobs"
            )
        fallback = self._post_chat_compatible(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 8,
                "stream": False,
            }
        )
        _message, content, _finish_reason, _choice = self._extract_choice(fallback)
        text = _strip_thinking(_message_text(content)).strip()
        if re.match(r"^[^A-Za-z0-9]*yes\b", text, re.IGNORECASE):
            return 1.0
        if re.match(r"^[^A-Za-z0-9]*no\b", text, re.IGNORECASE):
            return 0.0
        raise BackendError(
            "OpenAI-compatible decision response did not include Yes/No token "
            "probabilities or a Yes/No answer; adjust the prompts or use a "
            "provider/model that supports logprobs"
        ) from logprobs_error


class OpenAICompatibleLlm:
    """Optional explanation/redaction component backed by a remote provider."""

    def __init__(self, config: LlmConfig) -> None:
        if config.backend != "openai_compatible":
            raise ConfigError(
                f"LLM backend {config.backend!r} is not openai_compatible"
            )
        if not config.server_url:
            raise ConfigError("llm.server_url is required for openai_compatible")
        if not config.model:
            raise ConfigError("llm.model is required for openai_compatible")
        self._config = config
        self._lock = threading.RLock()
        self._client = OpenAICompatibleClient(
            base_url=config.server_url,
            model=config.model,
            api_key=config.api_key,
            api_key_env=config.api_key_env,
            timeout=config.timeout,
            context_size=config.context_size,
        )

    def _run(self, system: str, prefix: str, content: str) -> str:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        safe_content = escape_untrusted_text(content)
        with self._lock:
            return self._client.chat(
                system,
                prefix + safe_content,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
                reasoning_effort=self._config.reasoning_effort,
            )

    def explain(self, content: str) -> str:
        if not self._config.explain:
            raise FeatureDisabledError(
                "Explanation is disabled in configuration (llm.explain=false)"
            )
        return self._run(
            self._config.prompts.explain_system,
            self._config.prompts.explain_prefix,
            content,
        )

    def redact(self, content: str) -> str:
        if not self._config.redact:
            raise FeatureDisabledError(
                "Redaction is disabled in configuration (llm.redact=false)"
            )
        return self._run(
            self._config.prompts.redact_system,
            self._config.prompts.redact_prefix,
            content,
        )

    def close(self) -> None:
        return None


class OpenRouterDecisionsDecisionModel:
    """Decision scorer using OpenRouter's typed Decisions API (noul question).

    Endpoint: POST <base_url>/decisions with a ``noul`` question; the response
    ``answers.<key>.noul`` is a calibrated probability in [0, 1]. Provider
    refusals or malformed/missing answers fail closed with BackendError.
    """

    QUESTION_KEY = "sensitive"

    def __init__(self, config: DecisionConfig) -> None:
        if config.backend != "openrouter_decisions":
            raise ConfigError(
                f"Decision backend {config.backend!r} is not openrouter_decisions"
            )
        if not config.server_url:
            raise ConfigError(
                "decision.server_url is required for openrouter_decisions"
            )
        if not config.model:
            raise ConfigError("decision.model is required for openrouter_decisions")
        self._config = config
        self._lock = threading.RLock()
        self._client = OpenAICompatibleClient(
            base_url=config.server_url,
            model=config.model,
            api_key=config.api_key,
            api_key_env=config.api_key_env,
            timeout=config.timeout,
            context_size=config.context_size,
        )
        base = config.server_url.strip().rstrip("/")
        self._endpoint = base if base.endswith("/decisions") else base + "/decisions"

    def _build_state(self, content: str, context: str | None) -> str:
        prompts = self._config.prompts
        safe_content = escape_untrusted_text(content)
        safe_context = escape_untrusted_text(context) if context else ""
        if context:
            return (
                prompts.state_prefix
                + prompts.context_prefix
                + safe_context
                + prompts.content_prefix
                + safe_content
            )
        return prompts.state_prefix + safe_content

    def score(self, content: str, *, context: str | None = None) -> float:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if context is not None and not isinstance(context, str):
            raise TypeError("context must be a string or None")
        if not content.strip():
            return 0.0
        prompts = self._config.prompts
        payload = {
            "model": self._config.model,
            "state": self._build_state(content, context),
            "questions": {
                self.QUESTION_KEY: {
                    "type": "noul",
                    "instructions": escape_untrusted_text(prompts.question),
                    "criteria": {
                        "true": escape_untrusted_text(prompts.yes_when),
                        "false": escape_untrusted_text(prompts.no_when),
                    },
                }
            },
        }
        with self._lock:
            parsed = self._client._post_url(self._endpoint, payload)
        try:
            answers = parsed["answers"]
            if not isinstance(answers, dict):
                raise TypeError("answers is not an object")
            answer = answers[self.QUESTION_KEY]
            if not isinstance(answer, dict):
                raise TypeError("answer is not an object")
            answer_type = answer.get("type")
            if answer_type == "refusal":
                raise BackendError(
                    "OpenRouter Decisions model refused to answer the sensitivity question"
                )
            if answer_type != "noul":
                raise BackendError(
                    f"Unexpected OpenRouter Decisions answer type: {answer_type!r}"
                )
            value = answer.get("noul")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("noul is not numeric")
            score = float(value)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("noul score out of range")
            return score
        except BackendError:
            raise
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise BackendError(
                f"Unexpected OpenRouter Decisions response: {exc}"
            ) from None

    def close(self) -> None:
        return None


class OpenAICompatibleDecisionModel:
    """Optional decision scorer using an OpenAI-compatible remote model."""

    def __init__(self, config: DecisionConfig) -> None:
        if config.backend != "openai_compatible":
            raise ConfigError(
                f"Decision backend {config.backend!r} is not openai_compatible"
            )
        if not config.server_url:
            raise ConfigError("decision.server_url is required for openai_compatible")
        if not config.model:
            raise ConfigError("decision.model is required for openai_compatible")
        self._config = config
        self._lock = threading.RLock()
        self._client = OpenAICompatibleClient(
            base_url=config.server_url,
            model=config.model,
            api_key=config.api_key,
            api_key_env=config.api_key_env,
            timeout=config.timeout,
            context_size=config.context_size,
        )

    def _build_user_prompt(self, content: str, context: str | None) -> str:
        prompts = self._config.prompts
        safe_content = escape_untrusted_text(content)
        safe_context = escape_untrusted_text(context) if context else ""
        if context:
            state = (
                prompts.state_prefix
                + prompts.context_prefix
                + safe_context
                + prompts.content_prefix
                + safe_content
            )
        else:
            state = prompts.state_prefix + safe_content
        options = "\n".join(
            prompts.option_line.format(
                code=code, description=escape_untrusted_text(description)
            )
            for code, description in (
                ("Yes", prompts.yes_when),
                ("No", prompts.no_when),
            )
        )
        return (
            state
            + prompts.question_prefix
            + escape_untrusted_text(prompts.question)
            + prompts.options_prefix
            + options
            + prompts.chat_answer_prefix
        )

    def score(self, content: str, *, context: str | None = None) -> float:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if context is not None and not isinstance(context, str):
            raise TypeError("context must be a string or None")
        if not content.strip():
            return 0.0
        user = self._build_user_prompt(content, context)
        with self._lock:
            return self._client.binary_probability(
                self._config.prompts.chat_system, user
            )

    def close(self) -> None:
        return None
