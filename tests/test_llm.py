from __future__ import annotations

import pytest

from cliboaid import BackendError, FeatureDisabledError, parse_config
from cliboaid.llama_cpp import LlamaCppLlm, LlamaServer, _strip_thinking


def make_llm(tmp_path, **overrides):
    data = {
        "decision": {"model_path": str(tmp_path / "model")},
        "llm": {"server_url": "http://127.0.0.1:9", **overrides},
    }
    return parse_config(data).llm


def test_explain_and_redact_use_configured_prompts(tmp_path, monkeypatch):
    cfg = make_llm(
        tmp_path,
        prompts={
            "explain_system": "sys-explain",
            "explain_prefix": "PREFIX-EXPLAIN>",
            "redact_system": "sys-redact",
            "redact_prefix": "PREFIX-REDACT>",
        },
    )
    captured = []
    monkeypatch.setattr(
        LlamaServer,
        "chat",
        lambda self, system, user, *, temperature, max_tokens: captured.append((system, user)) or "ok",
    )
    llm = LlamaCppLlm(cfg)
    assert llm.explain("abc") == "ok"
    assert llm.redact("xyz") == "ok"
    assert captured == [
        ("sys-explain", "PREFIX-EXPLAIN>abc"),
        ("sys-redact", "PREFIX-REDACT>xyz"),
    ]
    llm.close()


def test_strip_thinking_handles_complete_orphan_and_channel_formats():
    assert _strip_thinking("<think>reasoning</think>\nFinal answer") == "Final answer"
    assert _strip_thinking("<THINK>reasoning</THINK>Final") == "Final"
    # LFM3 template pre-fills <think></think>, so the model can emit reasoning
    # followed by an orphan closing tag; only the suffix is the answer.
    assert (
        _strip_thinking("draft\nreasoning here</think>Final answer")
        == "Final answer"
    )
    assert _strip_thinking("<reasoning>secret thoughts</reasoning>Done") == "Done"
    assert _strip_thinking("thoughts</thinking><thinking>x</thinking>Done") == "Done"
    # Unclosed reasoning must not leak; return empty so callers raise an error.
    assert _strip_thinking("<think>never finished") == ""
    assert _strip_thinking("<reasoning>truncated") == ""
    # gpt-oss channel format.
    gpt_oss = (
        "<|channel|>analysis<|message|>hidden reasoning<|end|>"
        "<|start|>assistant<|channel|>final<|message|>visible answer"
    )
    assert _strip_thinking(gpt_oss) == "visible answer"


def _make_server(context_size: int = 1024) -> LlamaServer:
    return LlamaServer(
        server_binary=None,
        server_url="http://127.0.0.1:9",
        model_path=None,
        context_size=context_size,
        gpu_layers=0,
        timeout=5.0,
    )


def test_chat_strips_thinking_and_errors_when_only_thinking(monkeypatch):
    server = _make_server()
    seen_payloads = []

    def respond(payload):
        seen_payloads.append(payload)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "reasoning</think>\nFinal answer",
                        "reasoning_content": "hidden reasoning",
                    },
                }
            ]
        }

    monkeypatch.setattr(server, "_post_chat", respond)
    assert (
        server.chat("sys", "user", temperature=0.1, max_tokens=64)
        == "Final answer"
    )
    assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": True}

    monkeypatch.setattr(
        server,
        "_post_chat",
        lambda _payload: {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "<think>only thinking", "reasoning_content": "x"},
                }
            ]
        },
    )
    with pytest.raises(BackendError, match="empty response"):
        server.chat("sys", "user", temperature=0.1, max_tokens=64)


def test_chat_retries_once_with_doubled_budget_on_truncated_reasoning(monkeypatch):
    server = _make_server(context_size=4096)
    budgets = []

    def respond(payload):
        budgets.append(payload["max_tokens"])
        if len(budgets) == 1:
            return {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": "plain reasoning without a final answer",
                            "reasoning_content": None,
                        },
                    }
                ],
                "usage": {"prompt_tokens": 200},
            }
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "Final answer",
                        "reasoning_content": "hidden reasoning",
                    },
                }
            ],
            "usage": {"prompt_tokens": 200},
        }

    monkeypatch.setattr(server, "_post_chat", respond)
    assert (
        server.chat("sys", "user", temperature=0.1, max_tokens=1024)
        == "Final answer"
    )
    assert budgets == [1024, 2048]


def test_chat_raises_when_truncation_persists(monkeypatch):
    server = _make_server(context_size=4096)
    monkeypatch.setattr(
        server,
        "_post_chat",
        lambda payload: {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": "truncated reasoning", "reasoning_content": None},
                }
            ],
            "usage": {"prompt_tokens": 200},
        },
    )
    with pytest.raises(BackendError, match="truncated at the token limit"):
        server.chat("sys", "user", temperature=0.1, max_tokens=1024)


def test_disabled_flags_raise(tmp_path, monkeypatch):
    cfg = make_llm(tmp_path, explain=False, redact=False)
    monkeypatch.setattr(
        LlamaServer, "chat", lambda self, system, user, *, temperature, max_tokens: "should not run"
    )
    llm = LlamaCppLlm(cfg)
    try:
        llm.explain("x")
    except FeatureDisabledError:
        pass
    else:
        raise AssertionError("expected FeatureDisabledError")
    try:
        llm.redact("x")
    except FeatureDisabledError:
        pass
    else:
        raise AssertionError("expected FeatureDisabledError")
    llm.close()
