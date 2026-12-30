from __future__ import annotations

from cliboaid import FeatureDisabledError, parse_config
from cliboaid.llama_cpp import LlamaCppLlm, LlamaServer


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
