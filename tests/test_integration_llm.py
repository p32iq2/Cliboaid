from __future__ import annotations

import os
from pathlib import Path

import pytest

from cliboaid import parse_config
from cliboaid.llama_cpp import LlamaCppLlm

SERVER_BINARY = Path(
    os.environ.get(
        "CLIBOAID_TEST_LLAMA_SERVER",
        "/media/user/LocalStorage/ai/tools/llama-b13406/llama-server",
    )
)
MODEL_PATH = Path(
    os.environ.get(
        "CLIBOAID_TEST_LLM_MODEL",
        "/media/user/LocalStorage/ai/llm/gguf/lfm3-1.7b/LFM3-1.7B-Q4_K_M.gguf",
    )
)


def _skip_if_missing() -> None:
    if not (SERVER_BINARY.is_file() and os.access(SERVER_BINARY, os.X_OK)):
        pytest.skip(f"llama-server not available at {SERVER_BINARY}")
    if not MODEL_PATH.is_file():
        pytest.skip(f"LLM GGUF not available at {MODEL_PATH}")


@pytest.mark.llama
def test_llama_cpp_explain_and_redact():
    _skip_if_missing()
    cfg = parse_config(
        {
            "decision": {"model_path": "/tmp/unused"},
            "llm": {
                "enabled": True,
                "backend": "llama_cpp",
                "model_path": str(MODEL_PATH),
                "server_binary": str(SERVER_BINARY),
                "context_size": 4096,
                "gpu_layers": 99,
                "timeout": 120,
                "max_tokens": 256,
                "keep_alive": False,
            },
        }
    ).llm
    llm = LlamaCppLlm(cfg)
    try:
        explanation = llm.explain("My email password is hunter2.")
        assert explanation.strip()
        assert "hunter2" not in explanation
        redacted = llm.redact("My email password is hunter2.")
        assert "hunter2" not in redacted
        assert "REDACTED" in redacted.upper()
    finally:
        llm.close()
