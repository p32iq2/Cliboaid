from __future__ import annotations

import time

import pytest

from cliboaid_guard.ai import AiState
from cliboaid_guard.clipboard import ClipboardEvent, content_digest
from cliboaid_guard.config import (
    AppConfig,
    CliboaidConfig,
    PrivacyConfig,
    ProtectionConfig,
    UiConfig,
)
from cliboaid_guard.controller import ActionFailure, Controller, Notice, RedactionResult


class FakeAi:
    def __init__(self, state: AiState | None = None):
        self.state = state or AiState(
            status="ok",
            detail="AI protection active.",
            detection_available=True,
            explain_available=True,
            redact_available=True,
        )
        self.score_requests: list[tuple[str, int, str]] = []
        self.explain_requests: list[tuple[str, int]] = []
        self.redact_requests: list[tuple[str, int]] = []
        self.accept_score = True
        self.accept_explain = True
        self.accept_redact = True
        self.cancel_count = 0
        self.cancel_score_count = 0

    def cancel_actions(self) -> None:
        self.cancel_count += 1

    def cancel_pending_score(self) -> None:
        self.cancel_score_count += 1

    def request_score(self, text: str, token: int, digest: str) -> bool:
        self.score_requests.append((text, token, digest))
        return self.accept_score

    def request_explain(self, text: str, token: int) -> bool:
        self.explain_requests.append((text, token))
        return self.accept_explain

    def request_redact(self, text: str, token: int) -> bool:
        self.redact_requests.append((text, token))
        return self.accept_redact


def make_controller(
    config: AppConfig | None = None,
    ai: FakeAi | None = None,
    write_text=None,
):
    writes: list[str] = []

    def default_write(text: str) -> None:
        writes.append(text)

    ai = ai or FakeAi()
    events: list[tuple[str, object]] = []
    controller = Controller(
        config or AppConfig(),
        ai,
        write_text or default_write,
        listener=lambda event, payload=None: events.append((event, payload)),
    )
    return controller, ai, events, writes


def text_event(text: str) -> ClipboardEvent:
    return ClipboardEvent(
        kind="text", text=text, mime_type="text/plain", digest=content_digest(text)
    )


def sensitive_controller(text: str = "My password is hunter2", score: float = 0.9):
    controller, ai, events, writes = make_controller()
    controller.handle_clipboard_event(text_event(text))
    text_arg, token, digest = ai.score_requests[0]
    controller.on_score_ready(token, digest, score)
    return controller, ai, events, writes, token


def test_threshold_is_strictly_greater_than_default_60_percent():
    controller, ai, events, _ = make_controller()
    controller.handle_clipboard_event(text_event("exactly threshold"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.60)
    assert controller.current_item is None
    assert not any(event == "warning" for event, _ in events)

    controller.handle_clipboard_event(text_event("above threshold"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.601)
    assert controller.current_item is not None
    assert any(event == "warning" for event, _ in events)


def test_custom_threshold():
    config = AppConfig(protection=ProtectionConfig(threshold=0.8))
    controller, ai, events, _ = make_controller(config=config)
    controller.handle_clipboard_event(text_event("secret"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.79)
    assert controller.current_item is None
    controller.handle_clipboard_event(text_event("secret2"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.81)
    assert controller.current_item is not None


def test_warning_payload_contains_no_clipboard_text():
    secret = "My password is hunter2"
    controller, _, events, _, _ = sensitive_controller(secret)
    warning = [payload for event, payload in events if event == "warning"][0]
    assert secret not in repr(warning)
    assert "text" not in warning.__dataclass_fields__
    assert controller.current_item is not None
    assert controller.current_item.text == secret


def test_non_sensitive_result_holds_no_content():
    controller, ai, events, _ = make_controller()
    secret = "This is harmless"
    controller.handle_clipboard_event(text_event(secret))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.1)
    assert controller.current_item is None
    assert controller._pending_text is None
    assert not any(event == "warning" for event, _ in events)


def test_dismiss_clears_warning_and_content():
    controller, _, events, _, _ = sensitive_controller()
    assert controller.current_item is not None
    controller.dismiss_warning()
    assert controller.current_item is None
    assert any(event == "warning_closed" for event, _ in events)
    assert controller.snapshot().has_warning is False


def test_new_event_invalidates_stale_results():
    controller, ai, events, _ = make_controller()
    controller.handle_clipboard_event(text_event("first secret"))
    _, first_token, first_digest = ai.score_requests[-1]
    controller.handle_clipboard_event(text_event("second secret"))
    assert len(ai.score_requests) == 2
    # Stale result for the first copy must be ignored.
    controller.on_score_ready(first_token, first_digest, 0.99)
    assert controller.current_item is None
    _, second_token, second_digest = ai.score_requests[-1]
    controller.on_score_ready(second_token, second_digest, 0.9)
    assert controller.current_item is not None
    assert controller.current_item.text == "second secret"


def test_duplicate_event_for_same_content_is_deduplicated():
    controller, ai, _, _ = make_controller()
    controller.handle_clipboard_event(text_event("same secret"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.9)
    assert controller.current_item is not None
    controller.handle_clipboard_event(text_event("same secret"))
    assert len(ai.score_requests) == 1
    assert controller.current_item is not None


def test_skipped_events_clear_warning_and_baseline():
    controller, ai, events, _, _ = sensitive_controller()
    controller.handle_clipboard_event(ClipboardEvent(kind="sensitive_hint"))
    assert controller.current_item is None
    assert any(event == "warning_closed" for event, _ in events)
    controller.handle_clipboard_event(ClipboardEvent(kind="non_text", mime_type="image/png"))
    controller.handle_clipboard_event(ClipboardEvent(kind="empty"))
    assert len(ai.score_requests) == 1
    # Same content can be analyzed again after a skipped event cleared baseline.
    controller.handle_clipboard_event(text_event("My password is hunter2"))
    assert len(ai.score_requests) == 2


def test_pause_blocks_detection_and_resume_does_not_analyze_old_copy():
    controller, ai, events, _ = make_controller()
    controller.pause_for(15)
    assert controller.snapshot().paused is True
    controller.handle_clipboard_event(text_event("copied while paused"))
    assert ai.score_requests == []
    controller.resume()
    assert controller.snapshot().paused is False
    # Nothing retroactive is analyzed when resuming.
    controller.poll_pause()
    assert ai.score_requests == []
    controller.handle_clipboard_event(text_event("new copy"))
    assert len(ai.score_requests) == 1


def test_pause_forever_and_expiry():
    controller, ai, events, _ = make_controller()
    controller.pause_for(None)
    snapshot = controller.snapshot()
    assert snapshot.paused is True
    assert snapshot.paused_forever is True
    controller.resume()
    assert controller.snapshot().paused is False

    controller, ai, events, _ = make_controller()
    controller._pause_deadline = time.monotonic() - 1
    controller.poll_pause()
    assert controller.snapshot().paused is False
    assert any(event == "state" for event, _ in events)


def test_pause_clears_active_warning():
    controller, ai, events, _, _ = sensitive_controller()
    controller.pause_for(5)
    assert controller.current_item is None
    assert any(event == "warning_closed" for event, _ in events)


def test_disabled_protection_ignores_events_and_clears_warning():
    controller, ai, events, _, _ = sensitive_controller()
    disabled = AppConfig(protection=ProtectionConfig(enabled=False))
    controller.apply_config(disabled)
    assert controller.current_item is None
    assert controller.snapshot().protection_enabled is False
    controller.handle_clipboard_event(text_event("new secret"))
    assert len(ai.score_requests) == 1


def test_threshold_change_closes_or_updates_warning():
    controller, _, events, _, _ = sensitive_controller(score=0.7)
    assert controller.current_item is not None
    # Raising threshold above score closes the warning.
    controller.apply_config(AppConfig(protection=ProtectionConfig(threshold=0.8)))
    assert controller.current_item is None
    assert any(event == "warning_closed" for event, _ in events)

    controller, _, events, _, _ = sensitive_controller(score=0.9)
    controller.apply_config(AppConfig(protection=ProtectionConfig(threshold=0.8)))
    assert controller.current_item is not None
    assert any(event == "warning_updated" for event, _ in events)
    warning = [payload for event, payload in events if event == "warning_updated"][-1]
    assert warning.threshold == 0.8


def test_ai_unavailable_clears_warning_and_capabilities_update():
    controller, _, events, _, _ = sensitive_controller()
    assert controller.current_item is not None
    controller.on_ai_state_changed(
        AiState(status="unavailable", detail="model missing", detection_available=False)
    )
    assert controller.current_item is None
    warning = [payload for event, payload in events if event == "warning"][0]
    assert warning.ai_state.explain_available is True
    # Capability loss while a warning is open updates the warning.
    controller, _, events, _, _ = sensitive_controller()
    controller.on_ai_state_changed(
        AiState(
            status="ok",
            detection_available=True,
            explain_available=False,
            redact_available=True,
        )
    )
    assert controller.current_item is not None
    updated = [payload for event, payload in events if event == "warning_updated"][-1]
    assert updated.ai_state.explain_available is False


def test_score_failure_for_too_long_emits_generic_notice():
    controller, ai, events, _ = make_controller()
    controller.handle_clipboard_event(text_event("long text"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_failed(token, digest, "too_long", "ignore")
    notices = [payload for event, payload in events if event == "notice"]
    assert notices == [Notice("Clipboard content is too long to analyze.", "info")]
    assert controller.current_item is None


def test_explanation_flow_and_stale_result_ignored():
    controller, ai, events, _, token = sensitive_controller()
    assert controller.request_explanation() is True
    assert ai.explain_requests == [("My password is hunter2", token)]
    assert controller.pending_action == "explain"
    assert any(event == "action_started" and payload == "explain" for event, payload in events)
    controller.on_explain_ready(token, "It looks like a credential.")
    assert controller.pending_action is None
    explanation = [payload for event, payload in events if event == "explanation"]
    assert explanation == ["It looks like a credential."]
    # Wrong token is ignored.
    controller.request_explanation()
    controller.on_explain_ready(token + 999, "stale")
    assert controller.pending_action == "explain"


def test_explanation_failure():
    controller, ai, events, _, token = sensitive_controller()
    controller.request_explanation()
    controller.on_explain_failed(token, "disabled", "Explanation is disabled")
    failure = [payload for event, payload in events if event == "explanation_failed"][0]
    assert failure == ActionFailure("explain", "Explanation is disabled")
    assert controller.pending_action is None


def test_explanation_not_allowed_when_capability_missing():
    ai = FakeAi(
        AiState(status="ok", detection_available=True, explain_available=False, redact_available=True)
    )
    controller, ai, events, writes = make_controller(ai=ai)
    controller.handle_clipboard_event(text_event("secret"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.9)
    assert controller.request_explanation() is False
    assert ai.explain_requests == []


def test_redaction_preview_and_replace_workflow():
    controller, ai, events, writes, token = sensitive_controller()
    assert controller.request_redaction() is True
    assert ai.redact_requests == [("My password is hunter2", token)]
    controller.on_redact_ready(token, "My password is [REDACTED]")
    previews = [payload for event, payload in events if event == "redaction"]
    assert previews == [RedactionResult(token, "My password is [REDACTED]")]
    assert controller.request_redaction() is True  # replace cleared pending action
    controller.on_redact_ready(token, "My password is [REDACTED]")
    # User edits preview before replacing.
    assert controller.replace_clipboard_with_redacted(token, "My password is [EDITED]") is True
    assert writes == ["My password is [EDITED]"]
    assert controller.current_item is None
    assert controller._pending_text is None
    assert any(event == "warning_closed" for event, _ in events)
    notices = [payload for event, payload in events if event == "notice"]
    assert notices[-1] == Notice("Clipboard replaced with the redacted version.", "info")
    # The self-triggered clipboard event for the redacted text is ignored.
    controller.handle_clipboard_event(text_event("My password is [EDITED]"))
    assert len(ai.score_requests) == 1


def test_redaction_result_reports_unchanged_content():
    controller, ai, events, writes, token = sensitive_controller("this is a secret")
    controller.request_redaction()
    controller.on_redact_ready(token, "this is a secret")
    result = [payload for event, payload in events if event == "redaction"][-1]
    assert result == RedactionResult(token, "this is a secret", changed=False)
    assert controller.replace_clipboard_with_redacted(token, "this is a secret") is True
    assert writes == ["this is a secret"]


def test_replace_refused_when_warning_no_longer_current():
    controller, ai, events, writes, token = sensitive_controller()
    controller.dismiss_warning()
    assert controller.replace_clipboard_with_redacted(token, "redacted") is False
    assert writes == []
    notices = [payload for event, payload in events if event == "notice"]
    assert isinstance(notices[-1], Notice)
    assert notices[-1].level == "warning"


def test_replace_refused_when_clipboard_changed():
    controller, ai, events, writes = make_controller()
    # Simulate an item whose clipboard baseline no longer matches.
    controller.handle_clipboard_event(text_event("secret"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.9)
    controller._last_seen_digest = content_digest("something else")
    assert controller.replace_clipboard_with_redacted(token, "redacted") is False
    assert writes == []
    assert controller.current_item is not None


def test_replace_failure_keeps_warning_and_restores_baseline():
    def failing_write(_text: str) -> None:
        raise RuntimeError("wl-copy failed")

    controller, ai, events, _, token = sensitive_controller()
    controller._write_text = failing_write
    controller._last_seen_digest = content_digest("My password is hunter2")
    assert controller.replace_clipboard_with_redacted(token, "redacted") is False
    assert controller.current_item is not None
    assert controller._last_seen_digest == content_digest("My password is hunter2")
    notices = [payload for event, payload in events if event == "notice"]
    assert notices[-1] == Notice(
        "Could not replace the clipboard. The clipboard was not changed.", "error"
    )


def test_clipboard_error_clears_warning():
    controller, ai, events, _, _ = sensitive_controller()
    controller.set_clipboard_error("Watcher stopped")
    assert controller.current_item is None
    assert controller.snapshot().clipboard_error == "Watcher stopped"
    assert any(event == "warning_closed" for event, _ in events)


def test_clipboard_error_recovers_on_next_event():
    controller, ai, events, _ = make_controller()
    controller.set_clipboard_error("Watcher stopped")
    assert controller.snapshot().clipboard_error == "Watcher stopped"
    controller.handle_clipboard_event(text_event("new secret"))
    assert controller.snapshot().clipboard_error is None


def test_oversized_and_helper_error_events_emit_notices():
    controller, ai, events, _ = make_controller()
    controller.handle_clipboard_event(ClipboardEvent(kind="oversized"))
    notices = [payload for event, payload in events if event == "notice"]
    assert notices[-1] == Notice("Clipboard content is too long to analyze.", "info")
    controller.handle_clipboard_event(ClipboardEvent(kind="helper_error"))
    notices = [payload for event, payload in events if event == "notice"]
    assert notices[-1].level == "warning"
    assert "helper failed" in notices[-1].message.lower()


def test_invalidating_warning_cancels_pending_actions():
    controller, ai, events, _, _token = sensitive_controller()
    assert controller.request_explanation() is True
    assert ai.cancel_count == 0
    controller.dismiss_warning()
    assert ai.cancel_count == 1
    assert controller.pending_action is None


def test_dedup_baseline_not_committed_while_paused_and_resume_reanalyzes():
    controller, ai, events, _ = make_controller()
    controller.pause_for(15)
    controller.handle_clipboard_event(text_event("same secret"))
    assert ai.score_requests == []
    controller.resume()
    controller.handle_clipboard_event(text_event("same secret"))
    assert len(ai.score_requests) == 1


def test_pause_invalidates_inflight_score_and_recopy_after_resume_works():
    controller, ai, events, _ = make_controller()
    controller.handle_clipboard_event(text_event("same secret"))
    _, token, digest = ai.score_requests[-1]
    before_cancel = ai.cancel_score_count
    controller.pause_for(5)
    assert ai.cancel_score_count > before_cancel
    controller.on_score_ready(token, digest, 0.99)
    assert controller.current_item is None
    controller.resume()
    controller.handle_clipboard_event(text_event("same secret"))
    assert len(ai.score_requests) == 2


def test_disabled_protection_clears_baseline_and_reenable_reanalyzes():
    controller, ai, events, _ = make_controller()
    disabled = AppConfig(protection=ProtectionConfig(enabled=False))
    controller.apply_config(disabled)
    controller.handle_clipboard_event(text_event("same secret"))
    assert ai.score_requests == []
    controller.apply_config(AppConfig())
    controller.handle_clipboard_event(text_event("same secret"))
    assert len(ai.score_requests) == 1


def test_ai_unavailable_clears_baseline_and_recovery_reanalyzes():
    controller, ai, events, _ = make_controller()
    controller.on_ai_state_changed(
        AiState(status="unavailable", detail="model missing", detection_available=False)
    )
    controller.handle_clipboard_event(text_event("same secret"))
    assert ai.score_requests == []
    controller.on_ai_state_changed(
        AiState(
            status="ok",
            detail="AI protection active.",
            detection_available=True,
            explain_available=True,
            redact_available=True,
        )
    )
    controller.handle_clipboard_event(text_event("same secret"))
    assert len(ai.score_requests) == 1


def test_failed_request_clears_baseline_so_recopy_retries():
    controller, ai, events, _ = make_controller()
    ai.accept_score = False
    controller.handle_clipboard_event(text_event("same secret"))
    assert len(ai.score_requests) == 1
    assert controller._last_seen_digest is None
    ai.accept_score = True
    controller.handle_clipboard_event(text_event("same secret"))
    assert len(ai.score_requests) == 2


def test_clipboard_error_clears_baseline_and_recopy_after_recovery_works():
    controller, ai, events, _ = make_controller()
    controller.handle_clipboard_event(text_event("first secret"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_ready(token, digest, 0.9)
    assert controller.current_item is not None
    before_cancel = ai.cancel_score_count
    controller.set_clipboard_error("Watcher stopped")
    assert ai.cancel_score_count > before_cancel
    assert controller._last_seen_digest is None
    controller.handle_clipboard_event(text_event("first secret"))
    assert len(ai.score_requests) == 2


def test_non_text_event_cancels_pending_score():
    controller, ai, events, _ = make_controller()
    controller.handle_clipboard_event(text_event("secret"))
    before_cancel = ai.cancel_score_count
    controller.handle_clipboard_event(ClipboardEvent(kind="non_text", mime_type="image/png"))
    assert ai.cancel_score_count > before_cancel
    assert controller._pending_token is None


def test_score_failure_clears_baseline_and_surfaces_non_too_long_notice():
    controller, ai, events, _ = make_controller()
    controller.handle_clipboard_event(text_event("same secret"))
    _, token, digest = ai.score_requests[-1]
    controller.on_score_failed(token, digest, "disabled", "This feature is disabled.")
    notices = [payload for event, payload in events if event == "notice"]
    assert notices[-1] == Notice("This feature is disabled.", "error")
    assert controller._last_seen_digest is None
    controller.handle_clipboard_event(text_event("same secret"))
    assert len(ai.score_requests) == 2


def test_privacy_change_invalidates_current_and_cancels_actions():
    controller, ai, events, _, token = sensitive_controller()
    assert controller.request_explanation() is True
    before_cancel = ai.cancel_count
    controller.apply_config(
        AppConfig(privacy=PrivacyConfig(allow_remote_actions=True))
    )
    assert ai.cancel_count == before_cancel + 1
    assert controller.pending_action is None
    assert controller.current_item is None
    assert controller._last_seen_digest is None
