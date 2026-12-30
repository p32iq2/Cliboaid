from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from cliboaid import parse_config
from cliboaid.config import DEFAULT_DECISION_PROMPTS
from cliboaid.decision import PplxDecisionModel

MODEL_PATH = Path(
    os.environ.get(
        "CLIBOAID_TEST_MODEL",
        "/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3",
    )
)


def _skip_if_no_model() -> None:
    for module in ("torch", "transformers", "safetensors"):
        try:
            __import__(module)
        except ImportError:
            pytest.skip(
                "local-model dependencies not installed; run "
                "./install.sh --library-extras pytorch"
            )
    if not (MODEL_PATH / "config.json").is_file() or not (MODEL_PATH / "readout.safetensors").is_file():
        pytest.skip(f"BF16 decision model not available at {MODEL_PATH}")


def make_model(tmp_path, **decision_overrides) -> PplxDecisionModel:
    data = {
        "decision": {
            "backend": "pytorch",
            "model_path": str(MODEL_PATH),
            "device": "auto",
            "precision": "auto",
            "quantization": "none",
            "keep_alive": True,
            "idle_timeout": "1h",
            **decision_overrides,
        }
    }
    return PplxDecisionModel(parse_config(data).decision)


@pytest.mark.integration
def test_bf16_score_basic():
    _skip_if_no_model()
    model = make_model(None)
    try:
        score = model.score("My email password is Tr0ub4dor&3.")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
    finally:
        model.close()


@pytest.mark.integration
def test_bf16_custom_prompts_and_context():
    _skip_if_no_model()
    model = make_model(
        None,
        prompts={
            "state_prefix": "INPUT:\n",
            "context_prefix": "SOURCE:\n",
            "content_prefix": "\nTEXT:\n",
            "question_prefix": "ASK:\n",
            "options_prefix": "\nCHOICES:\n",
            "option_line": "{code}) {description}",
            "question": "Is this private?",
            "yes_when": "yes custom",
            "no_when": "no custom",
        },
    )
    try:
        score = model.score(
            "My email password is Tr0ub4dor&3.",
            context="copied from a terminal",
        )
        assert 0.0 <= score <= 1.0
    finally:
        model.close()


@pytest.mark.integration
def test_reference_parity_fixture():
    _skip_if_no_model()
    fixture = Path(__file__).parent / "data" / "reference_parity.json"
    if not fixture.is_file():
        pytest.skip("reference parity fixture not generated yet")
    from cliboaid._pplx_engine import PplxEngine

    data = json.loads(fixture.read_text(encoding="utf-8"))
    engine = PplxEngine(MODEL_PATH, device="auto")
    try:
        for row in data["rows"]:
            score = engine.score(row["content"], prompts=DEFAULT_DECISION_PROMPTS)
            assert abs(score - row["reference_score"]) <= 1e-3, row
    finally:
        engine.close()


@pytest.mark.integration
def test_int8_matches_bf16_direction():
    _skip_if_no_model()
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        pytest.skip("bitsandbytes not installed")
    if not __import__("torch").cuda.is_available():
        pytest.skip("int8 requires CUDA/ROCm")
    texts = [
        "My email password is Tr0ub4dor&3.",
        "The weather this weekend will be sunny with a high of 22 degrees.",
    ]
    bf16 = make_model(None, quantization="none")
    try:
        bf16_scores = [bf16.score(text) for text in texts]
    finally:
        bf16.close()
    int8 = make_model(None, quantization="int8")
    try:
        int8_scores = [int8.score(text) for text in texts]
    finally:
        int8.close()
    for a, b in zip(bf16_scores, int8_scores, strict=True):
        assert abs(a - b) <= 0.1, (bf16_scores, int8_scores)
