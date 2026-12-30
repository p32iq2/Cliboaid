from __future__ import annotations

import logging
import threading
from dataclasses import replace

import pytest

from cliboaid_guard.ai import (
    AiService,
    RemoteConfigError,
    _DetectorHandle,
    classify_exception,
    is_loopback_host,
)
from cliboaid_guard.clipboard import content_digest
from cliboaid_guard.config import (
    AppConfig,
    AiConfig,
    CliboaidConfig,
    PrivacyConfig,
    RemoteConfig,
    save_app_config,
)
from cliboaid_guard.dev import DEV_WARMUP_TEXT


def wait_for_loaded(qtbot, service: AiService, timeout: int = 30000) -> None:
    qtbot.waitUntil(
        lambda: service.state.status not in {"loading"}, timeout=timeout
    )


def make_service(qtbot, *, dev_mode: bool) -> AiService:
    service = AiService(dev_mode=dev_mode)
    qtbot.addWidget if False else None
    return service


def write_cliboaid_config(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_dev_mode_uses_fast_content_independent_mock(qtbot):
    service = AiService(dev_mode=True)
    try:
        app_config = AppConfig(ai=AiConfig(preload=False))
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "dev"
        assert service.state.is_dev_mode is True
        assert service.state.detection_available is True
        assert service.state.explain_available is True
        assert service.state.redact_available is True

        from cliboaid_guard.dev import DevDetector

        assert isinstance(service._handle.detector, DevDetector)

        secret_text = "My password is hunter2"
        digest = content_digest(secret_text)
        with qtbot.waitSignal(service.score_ready, timeout=10000) as blocker:
            assert service.request_score(secret_text, 11, digest) is True
        assert blocker.args[0] == 11
        assert blocker.args[1] == digest
        assert blocker.args[2] > 0.60
        assert secret_text not in repr(blocker.args)

        with qtbot.waitSignal(service.score_ready, timeout=10000) as blocker:
            assert service.request_score("hello world", 12, content_digest("hello world"))
        # Development mode mock has no content detection: all non-empty text
        # is treated as sensitive for exercising the workflow.
        assert blocker.args[2] > 0.60

        with qtbot.waitSignal(service.explain_ready, timeout=10000) as blocker:
            assert service.request_explain(secret_text, 11) is True
        explanation = blocker.args[1]
        assert blocker.args[0] == 11
        assert "hunter2" not in explanation
        assert "Development mode" in explanation

        with qtbot.waitSignal(service.redact_ready, timeout=10000) as blocker:
            assert service.request_redact(secret_text, 11) is True
        redacted = blocker.args[1]
        assert blocker.args[0] == 11
        assert "hunter2" not in redacted
        assert redacted == "[REDACTED]"
    finally:
        service.shutdown()


def test_normal_mode_missing_config_is_unavailable_not_simulated(qtbot, isolated_xdg):
    service = AiService(dev_mode=False)
    try:
        service.configure(AppConfig(ai=AiConfig(preload=False)))
        wait_for_loaded(qtbot, service)
        assert service.state.status == "unavailable"
        assert service.state.is_dev_mode is False
        assert service.state.detection_available is False
        assert service.state.explain_available is False
        assert "not found" in service.state.detail.lower()
        assert service.request_score("My password is hunter2", 1, "x") is False
        assert service.request_explain("x", 1) is False
        assert service.request_redact("x", 1) is False
    finally:
        service.shutdown()


def test_normal_mode_invalid_config_is_reported(qtbot, tmp_path):
    bad = tmp_path / "cliboaid.toml"
    bad.write_text("this is not = [valid toml", encoding="utf-8")
    service = AiService(dev_mode=False)
    try:
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(bad)),
            ai=AiConfig(preload=False),
        )
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "unavailable"
        assert "configuration" in service.state.detail.lower()
        assert service.request_score("secret", 1, "x") is False
    finally:
        service.shutdown()


def test_normal_mode_missing_model_marks_unavailable_without_crashing(qtbot, tmp_path, caplog):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/cliboaid-guard-test-model"
keep_alive = false
""",
    )
    secret_text = "My password is hunter2"
    service = AiService(dev_mode=False)
    try:
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
        )
        with caplog.at_level(logging.DEBUG):
            service.configure(app_config)
            wait_for_loaded(qtbot, service)
            assert service.state.status == "ok"
            assert service.state.explain_available is False
            assert service.state.redact_available is False
            digest = content_digest(secret_text)
            with qtbot.waitSignal(service.score_failed, timeout=10000) as blocker:
                assert service.request_score(secret_text, 5, digest) is True
            assert blocker.args[0] == 5
            assert blocker.args[1] == digest
            message = blocker.args[3]
            assert secret_text not in message
            assert secret_text not in service.state.detail
            qtbot.waitUntil(lambda: service.state.status == "unavailable", timeout=10000)
            assert secret_text not in service.state.detail
            assert all(secret_text not in record.getMessage() for record in caplog.records)
    finally:
        service.shutdown()


def test_llm_capabilities_follow_cliboaid_config(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/model"

[llm]
enabled = true
backend = "llama_cpp"
server_url = "http://127.0.0.1:8080"
explain = false
redact = true
""",
    )
    service = AiService(dev_mode=False)
    try:
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
        )
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "ok"
        assert service.state.explain_available is False
        assert service.state.redact_available is True
        assert service.request_explain("secret", 1) is False
    finally:
        service.shutdown()


def test_remote_provider_gating_for_actions(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/model"

[llm]
enabled = true
backend = "llama_cpp"
server_url = "https://192.0.2.10:8080"
explain = true
redact = true
""",
    )
    service = AiService(dev_mode=False)
    try:
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
        )
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "ok"
        assert service.state.remote_action_hosts == ("192.0.2.10",)
        assert service.state.explain_available is False
        assert service.state.redact_available is False
        assert service.request_explain("secret", 1) is False
        assert service.request_redact("secret", 1) is False

        allowed = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            privacy=PrivacyConfig(allow_remote_actions=True),
        )
        service.configure(allowed)
        qtbot.waitUntil(
            lambda: service.state.explain_available and service.state.redact_available,
            timeout=5000,
        )
    finally:
        service.shutdown()


def test_remote_detection_requires_explicit_opt_in(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "llama_cpp"
server_url = "https://192.0.2.20:8080"
""",
    )
    service = AiService(dev_mode=False)
    try:
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
        )
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "blocked_remote"
        assert service.state.remote_detection is True
        assert service.state.remote_detection_host == "192.0.2.20"
        assert service.state.detection_available is False
        assert service.request_score("secret", 1, "x") is False

        allowed = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            privacy=PrivacyConfig(allow_remote_detection=True),
        )
        service.configure(allowed)
        qtbot.waitUntil(
            lambda: service.state.detection_available and service.state.status == "ok",
            timeout=5000,
        )
    finally:
        service.shutdown()


def test_openai_compatible_remote_endpoints_are_gated(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "openai_compatible"
server_url = "https://openrouter.ai/api/v1"
model = "deepseek/deepseek-v4.1-flash"
api_key_env = "OPENROUTER_API_KEY"

[llm]
enabled = true
backend = "openai_compatible"
server_url = "https://api.example.test/v1"
model = "test/model"
api_key_env = "TEST_API_KEY"
explain = true
redact = true
""",
    )
    service = AiService(dev_mode=False)
    try:
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
        )
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "blocked_remote"
        assert service.state.remote_detection is True
        assert service.state.remote_detection_host == "openrouter.ai"
        assert service.state.detection_available is False
        assert service.state.explain_available is False
        assert service.state.redact_available is False
        assert set(service.state.remote_action_hosts) == {"api.example.test"}
        assert service.request_score("secret", 1, "x") is False

        allowed = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            privacy=PrivacyConfig(
                allow_remote_detection=True, allow_remote_actions=True
            ),
        )
        service.configure(allowed)
        qtbot.waitUntil(
            lambda: service.state.detection_available
            and service.state.explain_available
            and service.state.redact_available,
            timeout=5000,
        )
        assert service.state.status == "ok"
    finally:
        service.shutdown()


def test_guard_managed_remote_provider_overrides_cliboaid_backend(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/local-model"
""",
    )
    service = AiService(dev_mode=False)
    try:
        base = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
        )
        service.configure(base)
        wait_for_loaded(qtbot, service)
        assert service._handle is not None
        assert service._handle.config.decision.backend == "pytorch"
        assert service._handle.config.llm is None
        assert service.state.explain_available is False

        remote = RemoteConfig(
            enabled=True,
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            model="deepseek/deepseek-v4.1-flash",
            reasoning_effort="low",
            api_key="sk-test",
            use_for_llm=True,
            use_for_decision=False,
        )
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            privacy=PrivacyConfig(allow_remote_actions=True),
            remote=remote,
        )
        first_handle = service._handle
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service._handle is not first_handle
        loaded = service._handle.config
        assert loaded.decision.backend == "pytorch"
        assert loaded.llm is not None
        assert loaded.llm.backend == "openai_compatible"
        assert loaded.llm.server_url == "https://openrouter.ai/api/v1"
        assert loaded.llm.model == "deepseek/deepseek-v4.1-flash"
        assert loaded.llm.api_key == "sk-test"
        assert loaded.llm.reasoning_effort == "low"
        assert loaded.llm.explain is True and loaded.llm.redact is True
        assert service.state.status == "ok"
        assert service.state.remote_detection is False
        assert service.state.explain_available is True
        assert service.state.redact_available is True
        assert service.state.remote_action_hosts == ("openrouter.ai",)

        # Remote detection override requires/uses the remote privacy opt-in.
        decision_remote = RemoteConfig(
            enabled=True,
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            model="",
            decision_model="typesafe/jev-1.14",
            api_key="sk-or-test",
            use_for_llm=False,
            use_for_decision=True,
        )
        decision_cfg = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            privacy=PrivacyConfig(allow_remote_detection=True),
            remote=decision_remote,
        )
        service.configure(decision_cfg)
        wait_for_loaded(qtbot, service)
        loaded = service._handle.config
        assert loaded.decision.backend == "openrouter_decisions"
        assert loaded.decision.server_url == "https://openrouter.ai/api/v1"
        assert loaded.decision.model == "typesafe/jev-1.14"
        assert loaded.decision.api_key == "sk-or-test"
        assert loaded.llm is None
        assert service.state.status == "ok"
        assert service.state.remote_detection is True
        assert service.state.remote_detection_host == "openrouter.ai"
        assert service.state.detection_available is True
        assert service.state.explain_available is False

        # OpenCode presets have no Decisions API, so remote detection falls
        # back to chat-completions Yes/No scoring with the selected model.
        opencode_decision = RemoteConfig(
            enabled=True,
            provider="opencode_go",
            base_url="https://opencode.ai/inference/go/openai/v1",
            model="glm-5.3-flash",
            decision_model="deepseek-v4.1-flash",
            api_key="oc_sk_test",
            use_for_llm=False,
            use_for_decision=True,
        )
        service.configure(
            AppConfig(
                cliboaid=CliboaidConfig(config_path=str(cfg)),
                ai=AiConfig(preload=False),
                privacy=PrivacyConfig(allow_remote_detection=True),
                remote=opencode_decision,
            )
        )
        wait_for_loaded(qtbot, service)
        loaded = service._handle.config
        assert loaded.decision.backend == "openai_compatible"
        assert loaded.decision.model == "deepseek-v4.1-flash"
        assert service.state.status == "ok"
        assert service.state.remote_detection_host == "opencode.ai"
        assert service.state.detection_available is True

        # Disabling the override returns to the original Cliboaid config.
        service.configure(base)
        wait_for_loaded(qtbot, service)
        assert service._handle.config.decision.backend == "pytorch"
        assert service._handle.config.llm is None
    finally:
        service.shutdown()


def test_reload_retires_old_handle(qtbot):
    service = AiService(dev_mode=True)
    try:
        service.configure(AppConfig(ai=AiConfig(preload=False)))
        wait_for_loaded(qtbot, service)
        first_handle = service._handle
        assert first_handle is not None
        service.retry()
        wait_for_loaded(qtbot, service)
        second_handle = service._handle
        assert second_handle is not None
        assert second_handle is not first_handle
        first_handle.wait_closed(timeout=2)
        assert first_handle._close_started is True
        assert first_handle.detector._decision.closed is True
        assert first_handle.detector._llm.closed is True
    finally:
        service.shutdown()


def test_warmup_is_skipped_for_blocked_remote_detection(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "llama_cpp"
server_url = "https://192.0.2.20:8080"
""",
    )
    service = AiService(dev_mode=False)
    try:
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=True),
        )
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "blocked_remote"
        qtbot.wait(200)
        assert service._pending_score is None
    finally:
        service.shutdown()


def test_cancel_actions_drops_queued_and_suppresses_inflight_result(qtbot):
    import threading

    service = AiService(dev_mode=True)
    try:
        service.configure(AppConfig(ai=AiConfig(preload=False)))
        wait_for_loaded(qtbot, service)
        detector = service._handle.detector
        started = threading.Event()
        release = threading.Event()
        calls: list[tuple[str, str]] = []

        def slow_explain(text: str) -> str:
            calls.append(("explain", text))
            started.set()
            release.wait(5)
            return "explanation"

        def fake_redact(text: str) -> str:
            calls.append(("redact", text))
            return "redacted"

        detector.explain = slow_explain
        detector.redact = fake_redact
        explanations: list[tuple[int, str]] = []
        redactions: list[tuple[int, str]] = []
        service.explain_ready.connect(lambda token, text: explanations.append((token, text)))
        service.redact_ready.connect(lambda token, text: redactions.append((token, text)))

        assert service.request_explain("first", 1) is True
        assert started.wait(timeout=5)
        assert service.request_redact("second", 2) is True
        service.cancel_actions()
        release.set()
        qtbot.wait(300)

        assert calls == [("explain", "first")]
        assert explanations == []
        assert redactions == []
    finally:
        service.shutdown()


def test_classify_exception_and_loopback_detection():
    assert classify_exception(TimeoutError("x"))[0] == "error"

    class MissingDependencyError(Exception):
        pass

    kind, message = classify_exception(MissingDependencyError("missing torch"))
    assert kind == "dependency"
    assert "pytorch" in message
    assert "library-extras pytorch" in message
    assert "--revision <commit>" in message

    class ModelLoadError(Exception):
        pass

    assert classify_exception(ModelLoadError("bad checkpoint"))[0] == "model"
    assert is_loopback_host("localhost")
    assert is_loopback_host("localhost.")
    assert is_loopback_host("sub.localhost")
    assert is_loopback_host("sub.localhost.")
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("127.1.2.3")
    assert is_loopback_host("::1")
    assert not is_loopback_host(".localhost")
    assert not is_loopback_host("192.0.2.1")
    assert not is_loopback_host("example.com")
    assert not is_loopback_host(None)


def test_cancel_pending_score_drops_queued_and_suppresses_inflight_result(qtbot):
    service = AiService(dev_mode=True)
    try:
        service.configure(AppConfig(ai=AiConfig(preload=False)))
        wait_for_loaded(qtbot, service)
        detector = service._handle.detector
        started = threading.Event()
        release = threading.Event()
        calls: list[str] = []

        def slow_score(text: str, *, context: str | None = None) -> float:
            calls.append(text)
            started.set()
            release.wait(5)
            return 0.95

        detector.score = slow_score
        ready: list[tuple[int, str, float]] = []
        failed: list[tuple[int, str, str, str]] = []
        service.score_ready.connect(lambda t, d, s: ready.append((t, d, s)))
        service.score_failed.connect(lambda t, d, k, m: failed.append((t, d, k, m)))

        assert service.request_score("first secret", 1, "d1") is True
        assert started.wait(5)
        assert service.request_score("second secret", 2, "d2") is True
        service.cancel_pending_score()
        release.set()
        qtbot.wait(300)

        assert calls == ["first secret"]
        assert ready == []
        assert failed == []
    finally:
        service.shutdown()


def test_privacy_revocation_cancels_pending_score(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "openai_compatible"
server_url = "https://openrouter.ai/api/v1"
model = "deepseek/deepseek-v4.1-flash"
api_key_env = "TEST_API_KEY"
""",
    )
    service = AiService(dev_mode=False)
    try:
        base = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            privacy=PrivacyConfig(allow_remote_detection=True),
        )
        service.configure(base)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "ok"
        detector = service._handle.detector
        started = threading.Event()
        release = threading.Event()

        def slow_score(text: str, *, context: str | None = None) -> float:
            started.set()
            release.wait(5)
            return 0.9

        detector.score = slow_score
        ready: list[tuple[int, str, float]] = []
        failed: list[tuple[int, str, str, str]] = []
        service.score_ready.connect(lambda t, d, s: ready.append((t, d, s)))
        service.score_failed.connect(lambda t, d, k, m: failed.append((t, d, k, m)))

        assert service.request_score("secret", 1, "d1") is True
        assert started.wait(5)
        revoked = replace(
            base, privacy=PrivacyConfig(allow_remote_detection=False)
        )
        service.configure(revoked)
        assert service.state.status == "blocked_remote"
        assert service.state.detection_available is False
        release.set()
        qtbot.wait(300)

        assert ready == []
        assert failed == []
        assert service.request_score("secret2", 2, "d2") is False
    finally:
        service.shutdown()


def test_privacy_revocation_cancels_pending_actions(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/model"

[llm]
enabled = true
backend = "llama_cpp"
server_url = "https://192.0.2.10:8080"
explain = true
redact = true
""",
    )
    service = AiService(dev_mode=False)
    try:
        base = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            privacy=PrivacyConfig(allow_remote_actions=True),
        )
        service.configure(base)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "ok"
        assert service.state.explain_available is True
        assert service.state.redact_available is True
        detector = service._handle.detector
        started = threading.Event()
        release = threading.Event()
        calls: list[tuple[str, str]] = []

        def slow_explain(text: str) -> str:
            calls.append(("explain", text))
            started.set()
            release.wait(5)
            return "explanation"

        def fake_redact(text: str) -> str:
            calls.append(("redact", text))
            return "redacted"

        detector.explain = slow_explain
        detector.redact = fake_redact
        explanations: list[tuple[int, str]] = []
        redactions: list[tuple[int, str]] = []
        service.explain_ready.connect(
            lambda token, text: explanations.append((token, text))
        )
        service.redact_ready.connect(
            lambda token, text: redactions.append((token, text))
        )

        assert service.request_explain("first", 1) is True
        assert started.wait(5)
        assert service.request_redact("second", 2) is True
        revoked = replace(
            base, privacy=PrivacyConfig(allow_remote_actions=False)
        )
        service.configure(revoked)
        assert service.state.explain_available is False
        assert service.state.redact_available is False
        release.set()
        qtbot.wait(300)

        assert calls == [("explain", "first")]
        assert explanations == []
        assert redactions == []
        assert service.request_explain("third", 3) is False
        assert service.request_redact("third", 3) is False
    finally:
        service.shutdown()


def test_remote_override_preserves_capabilities_prompts_and_api_keys(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "openai_compatible"
server_url = "https://decision.example.test/v1"
model = "local-decision"
api_key_env = "DECISION_KEY_ENV"

[llm]
enabled = true
backend = "openai_compatible"
server_url = "https://llm.example.test/v1"
model = "local-llm"
api_key = "old-llm-key"
explain = false
redact = true

[llm.prompts]
explain_system = "Custom explain system"
redact_system = "Custom redact system"
""",
    )
    service = AiService(dev_mode=False)
    try:
        remote = RemoteConfig(
            enabled=True,
            provider="custom",
            base_url="http://127.0.0.1:8000/v1",
            model="remote-model",
            decision_model="remote-decision",
            api_key="",
            use_for_llm=True,
            use_for_decision=True,
        )
        base = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            privacy=PrivacyConfig(
                allow_remote_detection=True, allow_remote_actions=True
            ),
            remote=remote,
        )
        service.configure(base)
        wait_for_loaded(qtbot, service)
        loaded = service._handle.config
        assert loaded.decision.backend == "openai_compatible"
        assert loaded.decision.server_url == "http://127.0.0.1:8000/v1"
        assert loaded.decision.model == "remote-decision"
        assert loaded.decision.api_key is None
        assert loaded.decision.api_key_env == "DECISION_KEY_ENV"
        assert loaded.llm.backend == "openai_compatible"
        assert loaded.llm.server_url == "http://127.0.0.1:8000/v1"
        assert loaded.llm.model == "remote-model"
        assert loaded.llm.api_key == "old-llm-key"
        assert loaded.llm.api_key_env is None
        assert loaded.llm.explain is False
        assert loaded.llm.redact is True
        assert loaded.llm.prompts.explain_system == "Custom explain system"
        assert loaded.llm.prompts.redact_system == "Custom redact system"

        replaced_key = replace(remote, api_key="guard-key")
        service.configure(replace(base, remote=replaced_key))
        wait_for_loaded(qtbot, service)
        loaded = service._handle.config
        assert loaded.decision.api_key == "guard-key"
        assert loaded.decision.api_key_env is None
        assert loaded.llm.api_key == "guard-key"
        assert loaded.llm.api_key_env is None
        assert loaded.llm.explain is False
        assert loaded.llm.redact is True
        assert loaded.llm.prompts.explain_system == "Custom explain system"
    finally:
        service.shutdown()


def test_remote_override_preserves_disabled_llm_prompts(qtbot, tmp_path):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/model"

[llm]
enabled = false
explain = false
redact = true
api_key_env = "DISABLED_LLM_KEY_ENV"

[llm.prompts]
explain_system = "Disabled custom explain"
redact_system = "Disabled custom redact"
""",
    )
    service = AiService(dev_mode=False)
    try:
        remote = RemoteConfig(
            enabled=True,
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            model="remote-model",
            api_key="",
            use_for_llm=True,
            use_for_decision=False,
        )
        service.configure(
            AppConfig(
                cliboaid=CliboaidConfig(config_path=str(cfg)),
                ai=AiConfig(preload=False),
                privacy=PrivacyConfig(allow_remote_actions=True),
                remote=remote,
            )
        )
        wait_for_loaded(qtbot, service)
        loaded = service._handle.config
        assert loaded.llm is not None
        assert loaded.llm.model == "remote-model"
        assert loaded.llm.api_key is None
        assert loaded.llm.api_key_env == "DISABLED_LLM_KEY_ENV"
        assert loaded.llm.explain is False
        assert loaded.llm.redact is True
        assert loaded.llm.prompts.explain_system == "Disabled custom explain"
        assert loaded.llm.prompts.redact_system == "Disabled custom redact"
    finally:
        service.shutdown()


def test_remote_override_clears_disabled_llm_env_when_guard_key_set(
    qtbot, tmp_path
):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/model"

[llm]
enabled = false
api_key_env = "DISABLED_LLM_KEY_ENV"
""",
    )
    service = AiService(dev_mode=False)
    try:
        remote = RemoteConfig(
            enabled=True,
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            model="remote-model",
            api_key="sk-guard-key",
            use_for_llm=True,
            use_for_decision=False,
        )
        service.configure(
            AppConfig(
                cliboaid=CliboaidConfig(config_path=str(cfg)),
                ai=AiConfig(preload=False),
                privacy=PrivacyConfig(allow_remote_actions=True),
                remote=remote,
            )
        )
        wait_for_loaded(qtbot, service)
        assert service.state.status == "ok"
        loaded = service._handle.config
        assert loaded.llm is not None
        assert loaded.llm.api_key == "sk-guard-key"
        assert loaded.llm.api_key_env is None
    finally:
        service.shutdown()


@pytest.mark.parametrize(
    "base_url",
    [
        "http://non-loopback.example.test/v1",
        "https://user:secret@openrouter.ai/api/v1",
    ],
)
def test_remote_override_rejects_insecure_or_userinfo_base_url(
    qtbot, tmp_path, base_url
):
    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/model"
""",
    )
    service = AiService(dev_mode=False)
    try:
        remote = RemoteConfig(
            enabled=True,
            provider="custom",
            base_url=base_url,
            model="remote-model",
            decision_model="remote-decision",
            api_key="",
            use_for_llm=True,
            use_for_decision=True,
        )
        service.configure(
            AppConfig(
                cliboaid=CliboaidConfig(config_path=str(cfg)),
                ai=AiConfig(preload=False),
                privacy=PrivacyConfig(
                    allow_remote_detection=True, allow_remote_actions=True
                ),
                remote=remote,
            )
        )
        wait_for_loaded(qtbot, service)
        assert service.state.status == "unavailable"
        assert "Guard remote provider configuration error" in service.state.detail
        assert (
            "https://" in service.state.detail
            or "credentials" in service.state.detail
        )
    finally:
        service.shutdown()


def test_remote_config_errors_distinguished_from_cliboaid_config(qtbot, tmp_path):
    kind, message = classify_exception(RemoteConfigError("bad remote settings"))
    assert kind == "remote_config"
    assert "Guard remote provider" in message
    assert "Invalid Cliboaid configuration" not in message

    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/model"
""",
    )
    service = AiService(dev_mode=False)
    try:
        remote = RemoteConfig(
            enabled=True,
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            model="remote-model",
            decision_model="",
            api_key="sk-test",
            use_for_llm=False,
            use_for_decision=True,
        )
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
            remote=remote,
        )
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "unavailable"
        assert "Guard remote provider configuration error" in service.state.detail
        assert "decision model" in service.state.detail
        assert "Invalid Cliboaid configuration" not in service.state.detail

        bad_url = replace(remote, decision_model="d", base_url="ftp://bad.test/v1")
        service.configure(replace(app_config, remote=bad_url))
        wait_for_loaded(qtbot, service)
        assert service.state.status == "unavailable"
        assert "Guard remote provider configuration error" in service.state.detail
        assert "base URL" in service.state.detail
    finally:
        service.shutdown()


def test_warmup_does_not_overwrite_pending_real_score(qtbot):
    service = AiService(dev_mode=True)
    try:
        service.configure(AppConfig(ai=AiConfig(preload=False)))
        wait_for_loaded(qtbot, service)
        handle = service._handle
        detector = handle.detector
        started = threading.Event()
        release = threading.Event()
        calls: list[str] = []

        def slow_score(text: str, *, context: str | None = None) -> float:
            calls.append(text)
            started.set()
            release.wait(5)
            return 0.93

        detector.score = slow_score
        assert service.request_score("first", 1, "d1") is True
        assert started.wait(5)
        assert service.request_score("second", 2, "d2") is True
        assert service._pending_score is not None
        assert service._pending_score.token == 2
        service._maybe_warmup(service._generation, handle)
        assert service._pending_score is not None
        assert service._pending_score.token == 2
        assert service._pending_score.warmup is False
        release.set()
        qtbot.waitUntil(lambda: len(calls) == 2, timeout=5000)
        assert calls == ["first", "second"]
    finally:
        service.shutdown()


def test_toggling_preload_warms_existing_handle(qtbot):
    service = AiService(dev_mode=True)
    try:
        service.configure(AppConfig(ai=AiConfig(preload=False)))
        wait_for_loaded(qtbot, service)
        handle = service._handle
        calls: list[str] = []

        def recording_score(text: str, *, context: str | None = None) -> float:
            calls.append(text)
            return 0.93

        handle.detector.score = recording_score
        qtbot.wait(100)
        assert calls == []
        service.configure(AppConfig(ai=AiConfig(preload=True)))
        qtbot.waitUntil(lambda: calls == [DEV_WARMUP_TEXT], timeout=5000)
        assert service._handle is handle
    finally:
        service.shutdown()


def test_detector_handle_wait_closed_handles_scheduled_close_race(qtbot):
    class FakeDetector:
        def __init__(self) -> None:
            self.closed = False
            self.started = threading.Event()
            self.release = threading.Event()

        def close(self) -> None:
            self.started.set()
            self.release.wait(5)
            self.closed = True

    detector = FakeDetector()
    handle = _DetectorHandle(detector, object(), is_dev=True)
    with handle._lock:
        handle._close_started = True
    waits: list[bool] = []

    def wait() -> None:
        handle.wait_closed(timeout=2.0)
        waits.append(True)

    waiter = threading.Thread(target=wait)
    waiter.start()
    qtbot.wait(50)
    handle._start_close()
    assert detector.started.wait(5)
    assert waits == []
    detector.release.set()
    waiter.join(2.0)
    assert waits == [True]
    assert detector.closed is True


def test_score_failed_suppressed_after_generation_change(qtbot):
    service = AiService(dev_mode=True)
    try:
        service.configure(AppConfig(ai=AiConfig(preload=False)))
        wait_for_loaded(qtbot, service)
        detector = service._handle.detector
        started = threading.Event()
        release = threading.Event()

        def failing_score(text: str, *, context: str | None = None) -> float:
            started.set()
            release.wait(5)
            raise TimeoutError("slow failure")

        detector.score = failing_score
        failed: list[tuple[int, str, str, str]] = []
        service.score_failed.connect(lambda t, d, k, m: failed.append((t, d, k, m)))
        assert service.request_score("secret", 1, "d1") is True
        assert started.wait(5)
        service.retry()
        wait_for_loaded(qtbot, service)
        release.set()
        qtbot.wait(300)
        assert failed == []
    finally:
        service.shutdown()


def test_disabled_score_failure_marks_ai_unavailable(qtbot):
    class FeatureDisabledError(Exception):
        pass

    service = AiService(dev_mode=True)
    try:
        service.configure(AppConfig(ai=AiConfig(preload=False)))
        wait_for_loaded(qtbot, service)
        detector = service._handle.detector

        def disabled_score(text: str, *, context: str | None = None) -> float:
            raise FeatureDisabledError("disabled")

        detector.score = disabled_score
        with qtbot.waitSignal(service.score_failed, timeout=5000) as blocker:
            assert service.request_score("secret", 1, "d1") is True
        assert blocker.args[2] == "disabled"
        qtbot.waitUntil(lambda: service.state.status == "unavailable", timeout=5000)
        assert "feature is disabled" in service.state.detail.lower()
    finally:
        service.shutdown()


def test_too_long_score_failure_keeps_ai_available(qtbot, tmp_path):
    from PySide6.QtCore import Qt

    from cliboaid_guard.clipboard import ClipboardEvent
    from cliboaid_guard.controller import Controller, Notice

    class InputTooLongError(Exception):
        pass

    cfg = tmp_path / "cliboaid.toml"
    write_cliboaid_config(
        cfg,
        """
[decision]
backend = "pytorch"
model_path = "/nonexistent/model"
keep_alive = false
""",
    )
    service = AiService(dev_mode=False)
    try:
        app_config = AppConfig(
            cliboaid=CliboaidConfig(config_path=str(cfg)),
            ai=AiConfig(preload=False),
        )
        service.configure(app_config)
        wait_for_loaded(qtbot, service)
        assert service.state.status == "ok"
        assert service.state.detection_available is True

        detector = service._handle.detector

        def too_long_score(text: str, *, context: str | None = None) -> float:
            raise InputTooLongError("too long")

        detector.score = too_long_score
        events: list[tuple[str, object]] = []
        controller = Controller(
            app_config,
            service,
            lambda _text: None,
            listener=lambda event, payload=None: events.append((event, payload)),
        )
        service.score_failed.connect(
            controller.on_score_failed, Qt.ConnectionType.QueuedConnection
        )
        failed: list[tuple[int, str, str, str]] = []
        service.score_failed.connect(lambda t, d, k, m: failed.append((t, d, k, m)))

        text = "x" * 100
        digest = content_digest(text)
        controller.handle_clipboard_event(
            ClipboardEvent(kind="text", text=text, mime_type="text/plain", digest=digest)
        )
        qtbot.waitUntil(
            lambda: any(event == "notice" for event, _ in events), timeout=5000
        )
        qtbot.waitUntil(lambda: len(failed) == 1, timeout=5000)

        assert failed[0][2] == "too_long"
        notices = [payload for event, payload in events if event == "notice"]
        assert notices == [
            Notice("Clipboard content is too long to analyze.", "info")
        ]
        assert service.state.status == "ok"
        assert service.state.detection_available is True
        assert controller.current_item is None
        assert controller._pending_token is None
        assert controller._last_seen_digest is None
    finally:
        service.shutdown()
