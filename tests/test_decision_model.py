from __future__ import annotations

import time

import pytest

from cliboaid import parse_config
from cliboaid.decision import PplxDecisionModel


class FakeEngine:
    instances: list["FakeEngine"] = []
    fail_next = False

    def __init__(self, model_path, *, device, precision, quantization, max_length):
        if FakeEngine.fail_next:
            FakeEngine.fail_next = False
            raise RuntimeError("boom")
        self.args = (model_path, device, precision, quantization, max_length)
        self.closed = False
        self.calls = []
        FakeEngine.instances.append(self)

    def score(self, content, *, context, prompts):
        self.calls.append((content, context))
        return 0.75

    def close(self):
        self.closed = True


def make_model(tmp_path, **overrides):
    cfg = parse_config(
        {
            "decision": {
                "model_path": str(tmp_path / "model"),
                **overrides,
            }
        }
    )
    return PplxDecisionModel(cfg.decision)


def test_empty_input_does_not_load_engine(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path)
    assert model.score("   \n") == 0.0
    assert FakeEngine.instances == []
    model.close()


def test_score_passes_context_and_prompts(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path, precision="bf16", quantization="none", max_length=4096)
    try:
        assert model.score("secret", context="clipboard") == 0.75
    finally:
        model.close()
    inst = FakeEngine.instances[0]
    assert inst.calls == [("secret", "clipboard")]
    assert inst.args[1:] == ("auto", "bf16", "none", 4096)


def test_idle_unload_and_reload(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path, keep_alive=True, idle_timeout=0.05)
    try:
        assert model.score("first") == 0.75
        assert len(FakeEngine.instances) == 1
        assert FakeEngine.instances[0].closed is False
        time.sleep(0.15)
        assert FakeEngine.instances[0].closed is True
        assert model.score("second") == 0.75
        assert len(FakeEngine.instances) == 2
    finally:
        model.close()
    assert FakeEngine.instances[-1].closed is True


def test_keep_alive_false_unloads_after_each_call(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path, keep_alive=False)
    model.score("first")
    assert FakeEngine.instances[0].closed is True
    model.score("second")
    assert len(FakeEngine.instances) == 2
    model.close()


def test_load_failure_can_be_retried(tmp_path, monkeypatch):
    FakeEngine.instances = []
    FakeEngine.fail_next = True
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        model.score("first")
    assert model.score("second") == 0.75
    model.close()
