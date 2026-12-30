from __future__ import annotations

import gc
import weakref

import pytest

from cliboaid import (
    Analysis,
    BackendError,
    Config,
    ConfigError,
    DecisionModel,
    Detection,
    Detector,
    DetectorClosedError,
    FeatureDisabledError,
    LlmComponent,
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


def test_public_protocols_and_closed_error_are_exported():
    import cliboaid

    assert "DecisionModel" in cliboaid.__all__
    assert "LlmComponent" in cliboaid.__all__
    assert "DetectorClosedError" in cliboaid.__all__
    assert cliboaid.DecisionModel is DecisionModel
    assert cliboaid.LlmComponent is LlmComponent


def test_detector_config_type_validation(tmp_path):
    for bad in (None, "config", object()):
        with pytest.raises(TypeError, match="Config"):
            Detector(bad)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -0.1, 1.1, True, "0.5"])
def test_detector_rejects_invalid_scores(tmp_path, bad_value):
    events: list[str] = []
    cfg = make_config(tmp_path)
    decision = FakeDecision(bad_value, events)
    detector = Detector(cfg, decision_model=decision)
    try:
        with pytest.raises(BackendError):
            detector.score("abc")
        with pytest.raises(BackendError):
            detector.detect("abc")
    finally:
        detector.close()


def test_detector_accepts_boundary_scores(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path)
    decision = FakeDecision(0.0, events)
    detector = Detector(cfg, decision_model=decision)
    try:
        assert detector.score("abc") == 0.0
        decision.value = 1.0
        assert detector.score("abc") == 1.0
    finally:
        detector.close()


def test_closed_detector_rejects_all_inference_methods(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})
    decision = FakeDecision(0.9, events)
    llm = FakeLlm(events)
    detector = Detector(cfg, decision_model=decision, llm=llm)
    detector.close()
    assert detector.closed is True
    assert decision.closed and llm.closed
    calls = [
        lambda: detector.score("abc"),
        lambda: detector.detect("abc"),
        lambda: detector.explain("abc"),
        lambda: detector.redact("abc"),
        lambda: detector.analyze("abc"),
    ]
    for call in calls:
        with pytest.raises(DetectorClosedError):
            call()
    detector.close()
    detector.close()
    assert events == []


def test_close_attempts_both_components_and_retries_failed_component(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})
    close_calls = {"decision": 0, "llm": 0}

    class RaisingDecision(FakeDecision):
        def close(self):
            close_calls["decision"] += 1
            self.closed = True
            raise RuntimeError("decision cleanup failed")

    class CountingLlm(FakeLlm):
        def close(self):
            close_calls["llm"] += 1
            super().close()

    decision = RaisingDecision(0.9, events)
    llm = CountingLlm(events)
    detector = Detector(cfg, decision_model=decision, llm=llm)
    with pytest.raises(RuntimeError, match="decision cleanup failed"):
        detector.close()
    assert detector.closed is True
    assert decision.closed and llm.closed
    assert close_calls == {"decision": 1, "llm": 1}
    with pytest.raises(DetectorClosedError):
        detector.score("secret")
    with pytest.raises(RuntimeError, match="decision cleanup failed"):
        detector.close()
    assert close_calls == {"decision": 2, "llm": 1}


def test_close_retry_succeeds_and_unregisters_atexit(tmp_path, monkeypatch):
    import cliboaid.api as api_module

    registered = []
    unregistered = []
    monkeypatch.setattr(api_module.atexit, "register", lambda callback: registered.append(callback))
    monkeypatch.setattr(
        api_module.atexit, "unregister", lambda callback: unregistered.append(callback)
    )
    events: list[str] = []
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})
    close_calls = {"decision": 0, "llm": 0}

    class FlakyDecision(FakeDecision):
        def close(self):
            close_calls["decision"] += 1
            if close_calls["decision"] == 1:
                raise RuntimeError("transient cleanup failure")
            self.closed = True

    class CountingLlm(FakeLlm):
        def close(self):
            close_calls["llm"] += 1
            super().close()

    decision = FlakyDecision(0.9, events)
    llm = CountingLlm(events)
    detector = Detector(cfg, decision_model=decision, llm=llm)
    callback = registered[-1]
    with pytest.raises(RuntimeError, match="transient cleanup failure"):
        detector.close()
    assert detector.closed is True
    assert decision.closed is False and llm.closed is True
    assert close_calls == {"decision": 1, "llm": 1}
    assert unregistered == []

    detector.close()
    assert decision.closed is True
    assert close_calls == {"decision": 2, "llm": 1}
    assert unregistered == [callback]
    detector.close()
    assert close_calls == {"decision": 2, "llm": 1}


def test_close_collects_multiple_component_errors(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})

    class RaisingDecision(FakeDecision):
        def close(self):
            self.closed = True
            raise ValueError("decision failed")

    class RaisingLlm(FakeLlm):
        def close(self):
            self.closed = True
            raise RuntimeError("llm failed")

    decision = RaisingDecision(0.9, events)
    llm = RaisingLlm(events)
    detector = Detector(cfg, decision_model=decision, llm=llm)
    with pytest.raises(ExceptionGroup) as excinfo:
        detector.close()
    assert {type(exc) for exc in excinfo.value.exceptions} == {ValueError, RuntimeError}
    assert decision.closed and llm.closed


def test_constructor_failure_cleans_up_components(tmp_path, monkeypatch):
    import cliboaid.api as api_module

    events: list[str] = []
    cfg = make_config(tmp_path)
    decision = FakeDecision(0.9, events)

    def fail_llm(config):
        raise ConfigError("bad llm factory")

    monkeypatch.setattr(api_module, "_make_llm", fail_llm)
    with pytest.raises(ConfigError, match="bad llm factory"):
        Detector(cfg, decision_model=decision)
    assert decision.closed is True


def test_constructor_failure_closes_created_decision(tmp_path, monkeypatch):
    import cliboaid.api as api_module

    events: list[str] = []
    cfg = make_config(tmp_path)
    decision = FakeDecision(0.9, events)
    monkeypatch.setattr(api_module, "_make_decision_model", lambda config: decision)
    monkeypatch.setattr(
        api_module, "_make_llm", lambda config: (_ for _ in ()).throw(ConfigError("no llm"))
    )
    with pytest.raises(ConfigError, match="no llm"):
        Detector(cfg)
    assert decision.closed is True


def test_atexit_callback_uses_weakref_and_unregisters(tmp_path, monkeypatch):
    import cliboaid.api as api_module

    registered = []
    unregistered = []
    monkeypatch.setattr(api_module.atexit, "register", lambda callback: registered.append(callback))
    monkeypatch.setattr(
        api_module.atexit, "unregister", lambda callback: unregistered.append(callback)
    )
    events: list[str] = []
    cfg = make_config(tmp_path)
    detector = Detector(
        cfg,
        decision_model=FakeDecision(0.9, events),
        llm=None,
    )
    assert len(registered) == 1
    callback = registered[0]
    ref = weakref.ref(detector)
    del detector
    gc.collect()
    assert ref() is None
    callback()  # dead weakref: no error, no resurrection

    detector2 = Detector(cfg, decision_model=FakeDecision(0.9, events), llm=None)
    callback2 = registered[-1]
    detector2.close()
    assert unregistered == [callback2]


def test_atexit_callback_closes_live_detector(tmp_path, monkeypatch):
    import cliboaid.api as api_module

    registered = []
    monkeypatch.setattr(api_module.atexit, "register", lambda callback: registered.append(callback))
    events: list[str] = []
    cfg = make_config(tmp_path, llm={"server_url": "http://127.0.0.1:9999"})
    decision = FakeDecision(0.9, events)
    llm = FakeLlm(events)
    detector = Detector(cfg, decision_model=decision, llm=llm)
    registered[-1]()
    assert detector.closed is True
    assert decision.closed and llm.closed


def test_injected_llm_respects_absent_llm_config(tmp_path):
    events: list[str] = []
    cfg = make_config(tmp_path)
    detector = Detector(
        cfg,
        decision_model=FakeDecision(0.9, events),
        llm=FakeLlm(events),
    )
    try:
        with pytest.raises(FeatureDisabledError, match=r"no enabled \[llm\]"):
            detector.explain("secret")
        with pytest.raises(FeatureDisabledError, match=r"no enabled \[llm\]"):
            detector.redact("secret")
        result = detector.analyze("secret")
        assert result == Analysis(
            score=0.9, sensitive=True, explanation=None, redacted=None
        )
        assert events == ["score:secret:None"]
    finally:
        detector.close()


def test_llm_disabled_flag_error_messages_are_distinct(tmp_path):
    events: list[str] = []
    cfg = make_config(
        tmp_path,
        llm={
            "server_url": "http://127.0.0.1:9999",
            "explain": False,
            "redact": False,
        },
    )
    detector = Detector(
        cfg,
        decision_model=FakeDecision(0.9, events),
        llm=FakeLlm(events),
    )
    try:
        with pytest.raises(FeatureDisabledError, match=r"llm\.explain=false"):
            detector.explain("secret")
        with pytest.raises(FeatureDisabledError, match=r"llm\.redact=false"):
            detector.redact("secret")
        result = detector.analyze("secret")
        assert result.explanation is None and result.redacted is None
        assert events == ["score:secret:None"]
    finally:
        detector.close()
