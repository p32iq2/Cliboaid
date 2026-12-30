from __future__ import annotations

import pytest

from cliboaid import (
    Analysis,
    Config,
    ConfigError,
    Detection,
    Detector,
    FeatureDisabledError,
    parse_config,
)
from cliboaid.config import DecisionConfig, DEFAULT_DECISION_PROMPTS


class FakeDecision:
    def __init__(self, value: float, events: list[str]):
        self.value = value
        self.events = events
        self.closed = False

    def score(self, content: str, *, context: str | None = None) -> float:
        self.events.append(f"score:{content}:{context}")
        return self.value

    def close(self) -> None:
        self.closed = True


class FakeLlm:
    def __init__(self, events: list[str]):
        self.events = events
        self.closed = False

    def explain(self, content: str) -> str:
        self.events.append(f"explain:{content}")
        return "because secret"

    def redact(self, content: str) -> str:
        self.events.append(f"redact:{content}")
        return "[REDACTED]"

    def close(self) -> None:
        self.closed = True


def make_config(tmp_path, *, threshold=0.5, llm=None):
    data = {"policy": {"threshold": threshold}, "decision": {"model_path": str(tmp_path / "m")}}
    if llm is not None:
        data["llm"] = llm
    return parse_config(data)


def test_score_independent_of_threshold(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path, threshold=0.9)
    detector = Detector(cfg, decision_model=FakeDecision(0.7, events))
    assert detector.score("abc") == 0.7
    result = detector.detect("abc")
    assert isinstance(result, Detection)
    assert result.score == 0.7
    assert result.confidence == 0.7
    assert result.sensitive is False
    assert events == ["score:abc:None", "score:abc:None"]
    detector.close()


def test_threshold_policy_applies(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path, threshold=0.6)
    detector = Detector(cfg, decision_model=FakeDecision(0.7, events))
    assert detector.detect("abc", context="terminal").sensitive is True
    assert events == ["score:abc:terminal"]
    detector.close()


def test_detect_never_invokes_llm(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})
    detector = Detector(cfg, decision_model=FakeDecision(0.9, events), llm=FakeLlm(events))
    detector.detect("secret")
    assert events == ["score:secret:None"]
    detector.close()


def test_explicit_explain_and_redact(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})
    detector = Detector(cfg, decision_model=FakeDecision(0.9, events), llm=FakeLlm(events))
    assert detector.explain("secret") == "because secret"
    assert detector.redact("secret") == "[REDACTED]"
    assert "explain:secret" in events and "redact:secret" in events
    detector.close()


def test_analyze_skips_llm_when_not_sensitive(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})
    detector = Detector(cfg, decision_model=FakeDecision(0.1, events), llm=FakeLlm(events))
    result = detector.analyze("hello")
    assert result == Analysis(score=0.1, sensitive=False, explanation=None, redacted=None)
    assert events == ["score:hello:None"]
    detector.close()


def test_analyze_runs_enabled_llm_operations_when_sensitive(tmp_path):
    events: list[str] = []
    cfg = make_config(
        tmp_path,
        llm={"server_url": "http://127.0.0.1:9999", "explain": True, "redact": False},
    )
    detector = Detector(cfg, decision_model=FakeDecision(0.9, events), llm=FakeLlm(events))
    result = detector.analyze("secret")
    assert result.sensitive is True
    assert result.explanation == "because secret"
    assert result.redacted is None
    assert events == ["score:secret:None", "explain:secret"]
    with pytest.raises(FeatureDisabledError):
        detector.redact("secret")
    detector.close()


def test_disabled_llm_raises_on_explicit_requests(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path)
    detector = Detector(cfg, decision_model=FakeDecision(0.9, events))
    with pytest.raises(FeatureDisabledError):
        detector.explain("secret")
    with pytest.raises(FeatureDisabledError):
        detector.redact("secret")
    assert detector.analyze("secret").explanation is None
    detector.close()


def test_close_closes_components_once(tmp_path):
    events: list[str] = []
    decision = FakeDecision(0.5, events)
    llm = FakeLlm(events)
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})
    detector = Detector(cfg, decision_model=decision, llm=llm)
    with detector:
        pass
    assert decision.closed and llm.closed
    detector.close()


def test_pytorch_backend_factory_only(tmp_path):
    from cliboaid.decision import PplxDecisionModel

    cfg = parse_config(
        {
            "decision": {
                "model_path": str(tmp_path / "m"),
                "backend": "llama_cpp",
                "server_url": "http://127.0.0.1:8080",
            }
        }
    )
    with pytest.raises(ConfigError):
        PplxDecisionModel(cfg.decision)
