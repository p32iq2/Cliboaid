from __future__ import annotations

import threading
import time

from cliboaid import parse_config
from cliboaid.llama_cpp import LlamaCppLlm, LlamaServer


def test_llm_idle_unload_stops_managed_server(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        LlamaServer, "chat", lambda self, system, user, *, temperature, max_tokens: "ok"
    )
    monkeypatch.setattr(LlamaServer, "stop", lambda self: calls.append("stopped"))
    cfg = parse_config(
        {
            "decision": {"model_path": str(tmp_path / "m")},
            "llm": {
                "server_url": "http://127.0.0.1:9",
                "keep_alive": True,
                "idle_timeout": 0.05,
            },
        }
    ).llm
    llm = LlamaCppLlm(cfg)
    assert llm.explain("x") == "ok"
    time.sleep(0.15)
    assert calls == ["stopped"]
    llm.close()
