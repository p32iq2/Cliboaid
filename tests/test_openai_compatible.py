from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cliboaid import BackendError, ConfigError, Detector, parse_config
from cliboaid.openai_compatible import (
    OpenAICompatibleDecisionModel,
    OpenAICompatibleLlm,
    OpenRouterDecisionsDecisionModel,
)


class MockOpenAI:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.responses: list[tuple[int, dict]] = []
        state = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                state.requests.append(
                    {
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "payload": payload,
                    }
                )
                if state.responses:
                    status, body = state.responses.pop(0)
                else:
                    status, body = 500, {"error": "no mock response queued"}
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


@pytest.fixture
def mock_openai():
    server = MockOpenAI()
    try:
        yield server
    finally:
        server.close()


def chat_response(
    content: str,
    *,
    reasoning_content: str | None = None,
    finish_reason: str = "stop",
    logprobs: dict | None = None,
) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    choice: dict = {"message": message, "finish_reason": finish_reason}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {"choices": [choice], "usage": {"prompt_tokens": 50, "completion_tokens": 10}}


def test_config_parses_openai_compatible_backends(tmp_path):
    cfg = parse_config(
        {
            "decision": {
                "backend": "openai_compatible",
                "server_url": "https://openrouter.ai/api/v1/",
                "model": "deepseek/deepseek-v4.1-flash",
                "api_key_env": "OPENROUTER_API_KEY",
                "timeout": 30,
            },
            "llm": {
                "enabled": True,
                "backend": "openai_compatible",
                "server_url": "https://opencode.ai/inference/go/openai/v1",
                "model": "glm-5.3-flash",
                "api_key": "literal-key",
                "temperature": 0.2,
                "max_tokens": 512,
            },
        }
    )
    assert cfg.decision.backend == "openai_compatible"
    assert cfg.decision.model_path is None
    assert cfg.decision.model == "deepseek/deepseek-v4.1-flash"
    assert cfg.decision.server_url == "https://openrouter.ai/api/v1"
    assert cfg.decision.api_key_env == "OPENROUTER_API_KEY"
    assert cfg.decision.timeout == 30.0
    assert cfg.llm is not None
    assert cfg.llm.backend == "openai_compatible"
    assert cfg.llm.model == "glm-5.3-flash"
    assert cfg.llm.api_key == "literal-key"
    assert cfg.llm.server_url == "https://opencode.ai/inference/go/openai/v1"
    assert cfg.llm.max_tokens == 512


def test_config_rejects_incomplete_openai_compatible(tmp_path):
    minimal = {"decision": {"model_path": str(tmp_path / "model")}}
    with pytest.raises(ConfigError, match="requires decision.server_url"):
        parse_config(
            {
                "decision": {
                    "backend": "openai_compatible",
                    "model": "m",
                }
            }
        )
    with pytest.raises(ConfigError, match="requires decision.model"):
        parse_config(
            {
                "decision": {
                    "backend": "openai_compatible",
                    "server_url": "https://example.test/v1",
                }
            }
        )
    with pytest.raises(ConfigError, match="server_binary is not supported"):
        parse_config(
            {
                "decision": {
                    "backend": "openai_compatible",
                    "server_url": "https://example.test/v1",
                    "model": "m",
                    "server_binary": "/tmp/llama-server",
                }
            }
        )
    with pytest.raises(ConfigError, match="requires llm.server_url"):
        parse_config(
            {
                **minimal,
                "llm": {"enabled": True, "backend": "openai_compatible", "model": "m"},
            }
        )
    with pytest.raises(ConfigError, match="requires llm.model"):
        parse_config(
            {
                **minimal,
                "llm": {
                    "enabled": True,
                    "backend": "openai_compatible",
                    "server_url": "https://example.test/v1",
                },
            }
        )
    with pytest.raises(ConfigError, match="server_binary is not supported"):
        parse_config(
            {
                **minimal,
                "llm": {
                    "enabled": True,
                    "backend": "openai_compatible",
                    "server_url": "https://example.test/v1",
                    "model": "m",
                    "server_binary": "/tmp/llama-server",
                },
            }
        )
    with pytest.raises(ConfigError, match="model_path is not used"):
        parse_config(
            {
                **minimal,
                "llm": {
                    "enabled": True,
                    "backend": "openai_compatible",
                    "server_url": "https://example.test/v1",
                    "model": "m",
                    "model_path": "/tmp/model.gguf",
                },
            }
        )


def test_config_parses_and_validates_reasoning_effort(tmp_path):
    minimal = {"decision": {"model_path": str(tmp_path / "model")}}
    cfg = parse_config(
        {
            **minimal,
            "llm": {
                "enabled": True,
                "backend": "openai_compatible",
                "server_url": "https://openrouter.ai/api/v1",
                "model": "deepseek/deepseek-v4.1-flash",
                "reasoning_effort": "HIGH",
            },
        }
    )
    assert cfg.llm is not None
    assert cfg.llm.reasoning_effort == "high"
    with pytest.raises(ConfigError, match="reasoning_effort"):
        parse_config(
            {
                **minimal,
                "llm": {
                    "enabled": True,
                    "backend": "openai_compatible",
                    "server_url": "https://openrouter.ai/api/v1",
                    "model": "m",
                    "reasoning_effort": "turbo",
                },
            }
        )


def make_remote_llm(tmp_path, base_url: str, **overrides):
    data = {
        "decision": {"model_path": str(tmp_path / "model")},
        "llm": {
            "enabled": True,
            "backend": "openai_compatible",
            "server_url": base_url,
            "model": "test/model",
            "api_key_env": "TEST_REMOTE_KEY",
            "max_tokens": 256,
            **overrides,
        },
    }
    return parse_config(data).llm


def test_remote_llm_sends_auth_prompts_and_ignores_reasoning(
    tmp_path, mock_openai, monkeypatch
):
    monkeypatch.setenv("TEST_REMOTE_KEY", "sk-test")
    cfg = make_remote_llm(
        tmp_path,
        mock_openai.base_url + "/",
        prompts={
            "explain_system": "sys-explain",
            "explain_prefix": "EXPLAIN>",
            "redact_system": "sys-redact",
            "redact_prefix": "REDACT>",
        },
    )
    mock_openai.responses.append(
        (200, chat_response("Final explanation", reasoning_content="hidden thoughts"))
    )
    mock_openai.responses.append(
        (
            200,
            chat_response("My password is [REDACTED]", reasoning_content="hidden thoughts"),
        )
    )
    llm = OpenAICompatibleLlm(cfg)
    assert llm.explain("secret") == "Final explanation"
    assert llm.redact("secret") == "My password is [REDACTED]"

    first = mock_openai.requests[0]
    assert first["path"] == "/v1/chat/completions"
    assert first["headers"]["authorization"] == "Bearer sk-test"
    assert first["payload"]["model"] == "test/model"
    assert first["payload"]["messages"] == [
        {"role": "system", "content": "sys-explain"},
        {"role": "user", "content": "EXPLAIN>secret"},
    ]
    assert first["payload"]["max_tokens"] == 256
    assert "chat_template_kwargs" not in first["payload"]
    second = mock_openai.requests[1]
    assert second["payload"]["messages"][0]["content"] == "sys-redact"
    assert second["payload"]["messages"][1]["content"] == "REDACT>secret"


def test_remote_llm_strips_inline_thinking_and_retries_truncation(
    tmp_path, mock_openai, monkeypatch
):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    cfg = make_remote_llm(tmp_path, mock_openai.base_url, max_tokens=128)
    mock_openai.responses.append(
        (
            200,
            chat_response(
                "plain reasoning without closing",
                finish_reason="length",
            ),
        )
    )
    mock_openai.responses.append(
        (200, chat_response("Final answer", reasoning_content="hidden"))
    )
    mock_openai.responses.append(
        (200, chat_response("more reasoning</think>\nClean result"))
    )
    llm = OpenAICompatibleLlm(cfg)
    assert llm.explain("secret") == "Final answer"
    assert [r["payload"]["max_tokens"] for r in mock_openai.requests] == [128, 256]
    assert llm.redact("secret") == "Clean result"
    assert len(mock_openai.requests) == 3


@pytest.mark.parametrize(
    "base_url",
    ["https://openrouter.ai/api/v1", "https://api.example.test/v1"],
)
def test_remote_llm_reasoning_effort_payload(
    tmp_path, monkeypatch, base_url
):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    cfg = make_remote_llm(tmp_path, base_url, reasoning_effort="medium")
    llm = OpenAICompatibleLlm(cfg)
    seen = []
    monkeypatch.setattr(
        llm._client,
        "_post_chat",
        lambda payload: seen.append(payload) or chat_response("ok"),
    )
    assert llm.explain("secret") == "ok"
    payload = seen[-1]
    if "openrouter.ai" in base_url:
        assert payload["reasoning"] == {"effort": "medium", "exclude": True}
        assert "reasoning_effort" not in payload
    else:
        assert payload["reasoning_effort"] == "medium"
        assert "reasoning" not in payload


def test_remote_llm_missing_key_env_and_http_errors(
    tmp_path, mock_openai, monkeypatch
):
    monkeypatch.delenv("TEST_REMOTE_KEY", raising=False)
    cfg = make_remote_llm(tmp_path, mock_openai.base_url)
    llm = OpenAICompatibleLlm(cfg)
    with pytest.raises(BackendError, match="TEST_REMOTE_KEY"):
        llm.explain("secret")
    assert mock_openai.requests == []

    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    mock_openai.responses.append((401, {"error": {"message": "bad key"}}))
    with pytest.raises(BackendError, match="HTTP 401"):
        llm.explain("secret")


def test_remote_llm_truncation_persists_and_empty_response(
    tmp_path, mock_openai, monkeypatch
):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    cfg = make_remote_llm(tmp_path, mock_openai.base_url, max_tokens=64)
    llm = OpenAICompatibleLlm(cfg)
    for _ in range(3):
        mock_openai.responses.append(
            (200, chat_response("still thinking", finish_reason="length"))
        )
    with pytest.raises(BackendError, match="truncated"):
        llm.explain("secret")

    mock_openai.responses.append(
        (200, chat_response("<think>only thoughts</think>"))
    )
    with pytest.raises(BackendError, match="empty response"):
        llm.explain("secret")


def make_remote_decision(tmp_path, base_url: str, **overrides):
    return parse_config(
        {
            "decision": {
                "backend": "openai_compatible",
                "server_url": base_url,
                "model": "test/model",
                "api_key_env": "TEST_REMOTE_KEY",
                **overrides,
            }
        }
    ).decision


def yes_no_logprobs(yes_logprob: float, no_logprob: float) -> dict:
    return {
        "content": [
            {
                "token": "Yes",
                "top_logprobs": [
                    {"token": " Yes", "logprob": math.log(yes_logprob)},
                    {"token": "No", "logprob": math.log(no_logprob)},
                ],
            }
        ]
    }


def test_remote_decision_uses_logprobs(tmp_path, mock_openai, monkeypatch):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    cfg = make_remote_decision(tmp_path, mock_openai.base_url)
    mock_openai.responses.append(
        (200, chat_response("Yes", logprobs=yes_no_logprobs(0.8, 0.2)))
    )
    model = OpenAICompatibleDecisionModel(cfg)
    score = model.score("my secret", context="ctx")
    assert score == pytest.approx(0.8)
    req = mock_openai.requests[-1]
    assert req["headers"]["authorization"] == "Bearer k"
    payload = req["payload"]
    assert payload["model"] == "test/model"
    assert payload["max_tokens"] == 1
    assert payload["logprobs"] is True
    assert payload["top_logprobs"] == 20
    assert "my secret" in payload["messages"][1]["content"]
    assert "ctx" in payload["messages"][1]["content"]
    assert payload["messages"][0]["content"] == cfg.prompts.chat_system


def test_remote_decision_falls_back_to_plain_yes_no_answer(
    tmp_path, mock_openai, monkeypatch
):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    cfg = make_remote_decision(tmp_path, mock_openai.base_url)
    mock_openai.responses.append((400, {"error": "logprobs unsupported"}))
    mock_openai.responses.append((200, chat_response("No")))
    model = OpenAICompatibleDecisionModel(cfg)
    assert model.score("harmless") == 0.0
    assert len(mock_openai.requests) == 2
    assert mock_openai.requests[0]["payload"]["logprobs"] is True
    assert "logprobs" not in mock_openai.requests[1]["payload"]

    mock_openai.responses.append(
        (200, chat_response("Yes", logprobs=yes_no_logprobs(0.3, 0.7)))
    )
    assert model.score("secret") == pytest.approx(0.3)

    mock_openai.responses.append((200, chat_response("Maybe")))
    with pytest.raises(BackendError, match="Yes/No"):
        model.score("ambiguous")


def test_openrouter_decisions_config_validation(tmp_path):
    cfg = parse_config(
        {
            "decision": {
                "backend": "openrouter_decisions",
                "server_url": "https://openrouter.ai/api/v1",
                "model": "typesafe/jev-1.14",
                "api_key_env": "OPENROUTER_API_KEY",
            }
        }
    )
    assert cfg.decision.backend == "openrouter_decisions"
    assert cfg.decision.model == "typesafe/jev-1.14"

    with pytest.raises(ConfigError, match="requires decision.server_url"):
        parse_config(
            {"decision": {"backend": "openrouter_decisions", "model": "m"}}
        )
    with pytest.raises(ConfigError, match="requires decision.model"):
        parse_config(
            {
                "decision": {
                    "backend": "openrouter_decisions",
                    "server_url": "https://openrouter.ai/api/v1",
                }
            }
        )
    with pytest.raises(ConfigError, match="server_binary is not supported"):
        parse_config(
            {
                "decision": {
                    "backend": "openrouter_decisions",
                    "server_url": "https://openrouter.ai/api/v1",
                    "model": "m",
                    "server_binary": "/tmp/llama-server",
                }
            }
        )


def make_decisions_model(tmp_path, base_url: str):
    cfg = parse_config(
        {
            "decision": {
                "backend": "openrouter_decisions",
                "server_url": base_url,
                "model": "typesafe/jev-1.14",
                "api_key_env": "TEST_REMOTE_KEY",
                "prompts": {
                    "question": "Is this sensitive?",
                    "yes_when": "yes criteria",
                    "no_when": "no criteria",
                },
            }
        }
    ).decision
    return OpenRouterDecisionsDecisionModel(cfg)


def test_openrouter_decisions_noul_request_and_score(
    tmp_path, mock_openai, monkeypatch
):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    model = make_decisions_model(tmp_path, mock_openai.base_url)
    mock_openai.responses.append(
        (
            200,
            {
                "model": "typesafe/jev-1.14",
                "provider": "TypeSafe",
                "answers": {
                    "sensitive": {"type": "noul", "noul": 0.87, "confidence": 0.9}
                },
            },
        )
    )
    assert model.score("my secret", context="ctx") == pytest.approx(0.87)
    req = mock_openai.requests[-1]
    assert req["path"] == "/v1/decisions"
    assert req["headers"]["authorization"] == "Bearer k"
    payload = req["payload"]
    assert payload["model"] == "typesafe/jev-1.14"
    assert "my secret" in payload["state"]
    assert "ctx" in payload["state"]
    assert payload["questions"]["sensitive"] == {
        "type": "noul",
        "instructions": "Is this sensitive?",
        "criteria": {"true": "yes criteria", "false": "no criteria"},
    }


@pytest.mark.parametrize(
    "body",
    [
        {"answers": {"sensitive": {"type": "refusal"}}},
        {"answers": {"sensitive": {"type": "choice", "choice": "x"}}},
        {"answers": {"sensitive": {"type": "noul", "noul": 1.5}}},
        {"answers": {"sensitive": {"type": "noul", "noul": True}}},
        {"answers": {"other": {"type": "noul", "noul": 0.5}}},
        {"answers": {}},
        {},
    ],
)
def test_openrouter_decisions_fails_closed_on_refusal_or_bad_answer(
    tmp_path, mock_openai, monkeypatch, body
):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    model = make_decisions_model(tmp_path, mock_openai.base_url)
    mock_openai.responses.append((200, body))
    with pytest.raises(BackendError):
        model.score("secret")


def test_openrouter_decisions_http_and_missing_key_errors(
    tmp_path, mock_openai, monkeypatch
):
    monkeypatch.delenv("TEST_REMOTE_KEY", raising=False)
    model = make_decisions_model(tmp_path, mock_openai.base_url)
    with pytest.raises(BackendError, match="TEST_REMOTE_KEY"):
        model.score("secret")
    assert mock_openai.requests == []

    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    mock_openai.responses.append((401, {"error": "bad key"}))
    with pytest.raises(BackendError, match="HTTP 401"):
        model.score("secret")


def test_detector_factory_supports_openrouter_decisions(
    tmp_path, mock_openai, monkeypatch
):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    cfg = parse_config(
        {
            "decision": {
                "backend": "openrouter_decisions",
                "server_url": mock_openai.base_url,
                "model": "cloudflare/clef-flash",
                "api_key_env": "TEST_REMOTE_KEY",
            }
        }
    )
    mock_openai.responses.append(
        (
            200,
            {"answers": {"sensitive": {"type": "noul", "noul": 0.25}}},
        )
    )
    detector = Detector(cfg)
    try:
        assert detector.score("some text") == pytest.approx(0.25)
    finally:
        detector.close()


def test_detector_with_remote_decision_and_llm(tmp_path, mock_openai, monkeypatch):
    monkeypatch.setenv("TEST_REMOTE_KEY", "k")
    cfg = parse_config(
        {
            "decision": {
                "backend": "openai_compatible",
                "server_url": mock_openai.base_url,
                "model": "decision/model",
                "api_key_env": "TEST_REMOTE_KEY",
            },
            "llm": {
                "enabled": True,
                "backend": "openai_compatible",
                "server_url": mock_openai.base_url,
                "model": "explain/model",
                "api_key_env": "TEST_REMOTE_KEY",
            },
        }
    )
    mock_openai.responses.append(
        (200, chat_response("Yes", logprobs=yes_no_logprobs(0.9, 0.1)))
    )
    mock_openai.responses.append((200, chat_response("Because credentials.")))
    mock_openai.responses.append((200, chat_response("[REDACTED]")))
    detector = Detector(cfg)
    try:
        assert detector.score("password") == pytest.approx(0.9)
        assert detector.explain("password") == "Because credentials."
        assert detector.redact("password") == "[REDACTED]"
    finally:
        detector.close()
