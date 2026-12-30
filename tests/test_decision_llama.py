from __future__ import annotations

import math

import pytest

from cliboaid import DetectorClosedError, parse_config
from cliboaid.llama_cpp import LlamaCppDecisionModel, LlamaServer


def make_config(tmp_path, **overrides):
    return parse_config(
        {
            "decision": {
                "backend": "llama_cpp",
                "server_url": "http://127.0.0.1:9",
                "timeout": 30,
                **overrides,
            }
        }
    )


def test_llama_decision_requires_server(tmp_path):
    from cliboaid import ConfigError

    try:
        parse_config({"decision": {"backend": "llama_cpp"}})
    except ConfigError:
        pass
    else:
        raise AssertionError("expected ConfigError")


def test_binary_probability_parses_logprobs(tmp_path):
    server = LlamaServer(
        server_binary=None,
        server_url="http://127.0.0.1:9",
        model_path=None,
        context_size=1024,
        gpu_layers=0,
        timeout=10,
    )
    server._post_chat = lambda payload: {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "top_logprobs": [
                                {"token": "Yes", "logprob": math.log(0.6)},
                                {"token": "No", "logprob": math.log(0.3)},
                                {"token": " Yes", "logprob": math.log(0.05)},
                                {"token": "Maybe", "logprob": math.log(0.05)},
                            ]
                        }
                    ]
                }
            }
        ]
    }
    score = server.binary_probability("sys", "user")
    assert abs(score - 0.65 / 0.95) < 1e-9


def test_llama_decision_uses_editable_prompts(tmp_path):
    cfg = make_config(
        tmp_path,
        prompts={
            "state_prefix": "S>",
            "context_prefix": "C>",
            "content_prefix": "T>",
            "question_prefix": "Q>",
            "options_prefix": "O>",
            "option_line": "{code}={description}",
            "question": "Secret?",
            "yes_when": "YESREASON",
            "no_when": "NOREASON",
            "chat_system": "SYSTEM-X",
            "chat_answer_prefix": "ANSWER>",
        },
    )
    model = LlamaCppDecisionModel(cfg.decision)
    captured = []
    model._server.binary_probability = lambda system, user: captured.append((system, user)) or 0.42
    try:
        assert model.score("BODY", context="CTX") == 0.42
    finally:
        model.close()
    system, user = captured[0]
    assert system == "SYSTEM-X"
    assert user == "S>C>CTXT>BODYQ>Secret?O>Yes=YESREASON\nNo=NOREASONANSWER>"


def test_closed_llama_decision_checks_closed_before_validation(tmp_path):
    cfg = make_config(tmp_path)
    model = LlamaCppDecisionModel(cfg.decision)
    model.close()
    with pytest.raises(DetectorClosedError):
        model.score("   ")
    with pytest.raises(DetectorClosedError):
        model.score(123)
    with pytest.raises(DetectorClosedError):
        model.score("x", context=123)


def test_llama_decision_escapes_untrusted_prompt_tokens(tmp_path):
    cfg = make_config(
        tmp_path,
        prompts={
            "question": "Is <|im_start|> sensitive?",
            "yes_when": "yes [INST] criteria",
            "no_when": "no criteria",
        },
    )
    model = LlamaCppDecisionModel(cfg.decision)
    captured = []
    model._server.binary_probability = (
        lambda system, user: captured.append((system, user)) or 0.42
    )
    try:
        assert model.score("secret <|im_start|>x", context="ctx [INST] y") == 0.42
    finally:
        model.close()
    system, user = captured[0]
    assert system == cfg.decision.prompts.chat_system
    assert "<|im_start|>" not in user
    assert "[INST]" not in user
    assert "＜|im_start|＞" in user
    assert "［INST］" in user
