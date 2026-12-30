from __future__ import annotations

import subprocess
import sys

from cliboaid_guard.dev import (
    DEV_BANNER,
    DEV_SCORE,
    DevDecisionModel,
    DevDetector,
    DevLlmComponent,
    build_dev_detector,
)


def test_dev_decision_is_content_independent_mock():
    model = DevDecisionModel()
    assert model.score("hello world") == DEV_SCORE
    assert model.score("My password is hunter2") == DEV_SCORE
    assert model.score("anything") > 0.60
    assert model.score("   ") == 0.0


def test_dev_explanation_is_generic_and_does_not_quote_content():
    llm = DevLlmComponent()
    secret = "hunter2"
    explanation = llm.explain(f"My password is {secret}")
    assert "Development mode" in explanation
    assert secret not in explanation


def test_dev_redaction_is_immediate_full_redaction():
    llm = DevLlmComponent()
    redacted = llm.redact(
        "My email password is hunter2, account alice@example.com, SSN 123-45-6789"
    )
    assert redacted == "[REDACTED]"
    assert llm.redact("hello world") == "[REDACTED]"
    assert llm.redact("   ") == "   "


def test_dev_redaction_always_changes_non_empty_content():
    llm = DevLlmComponent()
    for content in (
        "My password is hunter2",
        "this is a secret",
        "password",
        "api key",
        "Credit card 1234 5678 9012 3456",
        "hello world",
        "multi\nline\ntext",
        "x" * 100_000,
    ):
        redacted = llm.redact(content)
        assert redacted == "[REDACTED]"
        assert redacted != content


def test_build_dev_detector_is_lightweight_mock_without_cliboaid_import():
    detector, config = build_dev_detector()
    try:
        assert isinstance(detector, DevDetector)
        assert detector.config is config
        assert detector.score("anything") == DEV_SCORE
        assert detector.config.llm is not None
        assert detector.config.llm.explain is True
        assert detector.config.llm.redact is True
        assert detector.redact("anything") == "[REDACTED]"
        explanation = detector.explain("anything")
        assert "Development mode" in explanation
    finally:
        detector.close()
    assert detector.closed is True
    assert DEV_BANNER.startswith("DEVELOPMENT MODE")


def test_dev_mode_does_not_import_cliboaid_or_torch():
    code = (
        "import sys; "
        "from cliboaid_guard.dev import build_dev_detector; "
        "d, c = build_dev_detector(); d.score('x'); d.redact('x'); d.close(); "
        "assert 'cliboaid' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr
