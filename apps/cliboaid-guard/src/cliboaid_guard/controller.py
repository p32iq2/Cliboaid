"""Qt-independent application state machine.

Owns clipboard content only while it is needed (pending analysis or an active
warning/redaction workflow), enforces the strict threshold, guards clipboard
replacement, and emits UI-agnostic events through a listener callback.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from .ai import AiState
from .clipboard import ClipboardEvent, content_digest
from .config import AppConfig


@dataclass(frozen=True)
class CurrentItem:
    token: int
    text: str
    digest: str
    score: float


@dataclass(frozen=True)
class WarningInfo:
    """Content-free view for warning UI/notifications."""

    token: int
    score: float
    threshold: float
    ai_state: AiState


@dataclass(frozen=True)
class StatusSnapshot:
    protection_enabled: bool
    paused: bool
    paused_forever: bool
    pause_deadline: float | None
    pause_remaining_seconds: float | None
    ai_state: AiState
    has_warning: bool
    pending_action: str | None
    analyzing: bool
    clipboard_error: str | None


@dataclass(frozen=True)
class ActionFailure:
    kind: str
    message: str


@dataclass(frozen=True)
class RedactionResult:
    token: int
    text: str
    changed: bool = True


@dataclass(frozen=True)
class Notice:
    message: str
    level: str  # info | warning | error


@dataclass(frozen=True)
class _ReplacementTicket:
    token: int
    new_digest: str
    old_last_seen: str | None


class Controller:
    def __init__(
        self,
        config: AppConfig,
        ai: Any,
        write_text: Callable[[str], None],
        listener: Callable[[str, Any], None] | None = None,
    ) -> None:
        self._config = config
        self._ai = ai
        self._write_text = write_text
        self._listener = listener
        self._ai_state: AiState = getattr(ai, "state", AiState())
        self._current: CurrentItem | None = None
        self._pending_token: int | None = None
        self._pending_text: str | None = None
        self._pending_digest: str | None = None
        self._pending_action: tuple[str, int] | None = None
        self._pending_replacement: _ReplacementTicket | None = None
        self._last_seen_digest: str | None = None
        self._dismissed_digest: str | None = None
        self._token_seq = 0
        self._pause_deadline: float | None = None
        self._paused_forever = False
        self._clipboard_error: str | None = None

    # ---------------------------------------------------------------- helpers
    def _emit(self, event: str, payload: Any = None) -> None:
        if self._listener is not None:
            self._listener(event, payload)

    def _new_token(self) -> int:
        self._token_seq += 1
        return self._token_seq

    def _refresh_pause(self) -> bool:
        if (
            not self._paused_forever
            and self._pause_deadline is not None
            and time.monotonic() >= self._pause_deadline
        ):
            self._pause_deadline = None
            self._paused_forever = False
            self._last_seen_digest = None
            return True
        return False

    def _is_paused(self) -> bool:
        self._refresh_pause()
        return self._paused_forever or self._pause_deadline is not None

    def _clear_pending(self) -> None:
        self._pending_token = None
        self._pending_text = None
        self._pending_digest = None

    def _cancel_actions(self) -> None:
        cancel = getattr(self._ai, "cancel_actions", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:
                pass

    def _cancel_pending_score(self) -> None:
        cancel = getattr(self._ai, "cancel_pending_score", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:
                pass

    def _invalidate_current(self, *, bump_token: bool = True) -> None:
        had_warning = self._current is not None
        if bump_token:
            self._token_seq += 1
        self._current = None
        self._clear_pending()
        self._cancel_pending_score()
        if self._pending_action is not None:
            self._cancel_actions()
        self._pending_action = None
        self._pending_replacement = None
        if had_warning:
            self._emit("warning_closed")

    def _warning_info(self) -> WarningInfo | None:
        if self._current is None:
            return None
        return WarningInfo(
            token=self._current.token,
            score=self._current.score,
            threshold=self._config.protection.threshold,
            ai_state=self._ai_state,
        )

    def _emit_state(self) -> None:
        self._emit("state", self.snapshot())

    # -------------------------------------------------------------- properties
    @property
    def current_item(self) -> CurrentItem | None:
        return self._current

    @property
    def pending_action(self) -> str | None:
        return self._pending_action[0] if self._pending_action is not None else None

    @property
    def ai_state(self) -> AiState:
        return self._ai_state

    def warning_info(self) -> WarningInfo | None:
        return self._warning_info()

    def snapshot(self) -> StatusSnapshot:
        paused = self._paused_forever or self._pause_deadline is not None
        remaining = None
        if self._pause_deadline is not None:
            remaining = max(0.0, self._pause_deadline - time.monotonic())
        return StatusSnapshot(
            protection_enabled=self._config.protection.enabled,
            paused=paused,
            paused_forever=self._paused_forever,
            pause_deadline=self._pause_deadline,
            pause_remaining_seconds=remaining,
            ai_state=self._ai_state,
            has_warning=self._current is not None,
            pending_action=self.pending_action,
            analyzing=self._pending_token is not None,
            clipboard_error=self._clipboard_error,
        )

    # ---------------------------------------------------------- clipboard flow
    def handle_clipboard_event(self, event: ClipboardEvent) -> None:
        self._refresh_pause()
        error_cleared = self._clipboard_error is not None
        self._clipboard_error = None

        if event.kind != "text":
            self._last_seen_digest = None
            self._dismissed_digest = None
            self._invalidate_current()
            if event.kind == "oversized":
                self._emit(
                    "notice",
                    Notice("Clipboard content is too long to analyze.", "info"),
                )
            elif event.kind == "helper_error":
                self._emit(
                    "notice",
                    Notice(
                        "Clipboard watcher helper failed to process a clipboard event.",
                        "warning",
                    ),
                )
            self._emit_state()
            return

        text = event.text or ""
        digest = event.digest or content_digest(text)

        if digest == self._last_seen_digest:
            if error_cleared:
                self._emit_state()
            return
        self._dismissed_digest = None
        self._last_seen_digest = None
        self._invalidate_current()

        if not self._config.protection.enabled or self._is_paused():
            self._emit_state()
            return

        if not self._ai_state.detection_available:
            self._emit_state()
            return

        token = self._new_token()
        self._pending_token = token
        self._pending_digest = digest
        self._pending_text = text
        try:
            accepted = bool(self._ai.request_score(text, token, digest))
        except Exception:
            accepted = False
        if not accepted:
            self._clear_pending()
            self._last_seen_digest = None
            self._emit_state()
            return
        # Commit the dedup baseline only once work is actually accepted.
        self._last_seen_digest = digest
        self._emit_state()

    def on_score_ready(self, token: int, digest: str, score: float) -> None:
        if token != self._pending_token or digest != self._pending_digest:
            return
        text = self._pending_text or ""
        self._clear_pending()
        if (
            not self._config.protection.enabled
            or self._is_paused()
            or not self._ai_state.detection_available
        ):
            self._last_seen_digest = None
            self._emit_state()
            return
        if score > self._config.protection.threshold:
            self._current = CurrentItem(
                token=token, text=text, digest=digest, score=float(score)
            )
            info = self._warning_info()
            if info is not None:
                self._emit("warning", info)
        self._emit_state()

    def on_score_failed(
        self, token: int, digest: str, kind: str, message: str
    ) -> None:
        if token != self._pending_token or digest != self._pending_digest:
            return
        self._clear_pending()
        self._last_seen_digest = None
        if kind == "too_long":
            self._emit(
                "notice",
                Notice("Clipboard content is too long to analyze.", "info"),
            )
        else:
            self._emit(
                "notice",
                Notice(message or "AI analysis failed.", "error"),
            )
        self._emit_state()

    def dismiss_warning(self) -> None:
        if self._current is None:
            return
        self._dismissed_digest = self._current.digest
        self._invalidate_current()
        self._emit_state()

    # ----------------------------------------------------------- AI state sync
    def on_ai_state_changed(self, state: AiState) -> None:
        self._ai_state = state
        if not state.detection_available:
            self._last_seen_digest = None
            self._dismissed_digest = None
            self._invalidate_current()
            self._emit_state()
            return
        if self._current is not None:
            if self._pending_action is not None:
                kind, _ = self._pending_action
                if (kind == "explain" and not state.explain_available) or (
                    kind == "redact" and not state.redact_available
                ):
                    self._pending_action = None
                    self._cancel_actions()
            info = self._warning_info()
            if info is not None:
                self._emit("warning_updated", info)
        self._emit_state()

    # --------------------------------------------------------------- actions
    def request_explanation(self) -> bool:
        if self._current is None or self._pending_action is not None:
            return False
        if not self._ai_state.explain_available:
            return False
        token = self._current.token
        try:
            accepted = bool(self._ai.request_explain(self._current.text, token))
        except Exception:
            accepted = False
        if not accepted:
            return False
        self._pending_action = ("explain", token)
        self._emit("action_started", "explain")
        self._emit_state()
        return True

    def request_redaction(self) -> bool:
        if self._current is None or self._pending_action is not None:
            return False
        if not self._ai_state.redact_available:
            return False
        token = self._current.token
        try:
            accepted = bool(self._ai.request_redact(self._current.text, token))
        except Exception:
            accepted = False
        if not accepted:
            return False
        self._pending_action = ("redact", token)
        self._emit("action_started", "redact")
        self._emit_state()
        return True

    def on_explain_ready(self, token: int, text: str) -> None:
        if self._pending_action != ("explain", token):
            return
        if self._current is None or self._current.token != token:
            return
        self._pending_action = None
        self._emit("explanation", text)
        self._emit_state()

    def on_explain_failed(self, token: int, kind: str, message: str) -> None:
        if self._pending_action != ("explain", token):
            return
        self._pending_action = None
        self._emit("explanation_failed", ActionFailure("explain", message))
        self._emit_state()

    def on_redact_ready(self, token: int, text: str) -> None:
        if self._pending_action != ("redact", token):
            return
        if self._current is None or self._current.token != token:
            return
        self._pending_action = None
        changed = text != self._current.text
        self._emit("redaction", RedactionResult(token, text, changed=changed))
        self._emit_state()

    def on_redact_failed(self, token: int, kind: str, message: str) -> None:
        if self._pending_action != ("redact", token):
            return
        self._pending_action = None
        self._emit("redaction_failed", ActionFailure("redact", message))
        self._emit_state()

    def begin_clipboard_replacement(self, token: int, text: str) -> bool:
        """Validate a replacement and reserve the expected clipboard digest."""
        current = self._current
        if current is None or token != current.token:
            self._emit(
                "notice",
                Notice(
                    "This warning is no longer current; the clipboard was not changed.",
                    "warning",
                ),
            )
            return False
        if self._pending_replacement is not None:
            return False
        if self._last_seen_digest != current.digest:
            self._emit(
                "notice",
                Notice(
                    "The clipboard changed since this content was analyzed; nothing was replaced.",
                    "warning",
                ),
            )
            return False
        new_digest = content_digest(text)
        old_last_seen = self._last_seen_digest
        self._pending_replacement = _ReplacementTicket(
            token=token, new_digest=new_digest, old_last_seen=old_last_seen
        )
        self._last_seen_digest = new_digest
        return True

    def complete_clipboard_replacement(self, token: int) -> bool:
        ticket = self._pending_replacement
        if ticket is None or ticket.token != token:
            return False
        self._pending_replacement = None
        self._invalidate_current()
        self._dismissed_digest = None
        self._emit(
            "notice",
            Notice("Clipboard replaced with the redacted version.", "info"),
        )
        self._emit_state()
        return True

    def fail_clipboard_replacement(
        self, token: int, message: str | None = None
    ) -> bool:
        ticket = self._pending_replacement
        if ticket is None or ticket.token != token:
            return False
        self._pending_replacement = None
        if self._last_seen_digest == ticket.new_digest:
            self._last_seen_digest = ticket.old_last_seen
        self._emit(
            "notice",
            Notice(
                message or "Could not replace the clipboard. The clipboard was not changed.",
                "error",
            ),
        )
        self._emit_state()
        return True

    def replace_clipboard_with_redacted(self, token: int, text: str) -> bool:
        if not self.begin_clipboard_replacement(token, text):
            return False
        try:
            self._write_text(text)
        except Exception:
            self.fail_clipboard_replacement(token)
            return False
        return self.complete_clipboard_replacement(token)

    # --------------------------------------------------------- pause/enable
    def pause_for(self, minutes: int | None) -> None:
        if minutes is not None and minutes <= 0:
            self.resume()
            return
        self._paused_forever = minutes is None
        self._pause_deadline = None if minutes is None else time.monotonic() + minutes * 60
        self._last_seen_digest = None
        self._dismissed_digest = None
        self._invalidate_current()
        self._emit_state()

    def resume(self) -> None:
        if not (self._paused_forever or self._pause_deadline is not None):
            return
        self._paused_forever = False
        self._pause_deadline = None
        self._last_seen_digest = None
        self._cancel_pending_score()
        self._emit_state()

    def poll_pause(self) -> None:
        if self._refresh_pause():
            self._emit_state()

    def apply_config(self, config: AppConfig) -> None:
        old_config = self._config
        old_threshold = old_config.protection.threshold
        privacy_changed = old_config.privacy != config.privacy
        self._config = config
        if privacy_changed or (
            not old_config.protection.enabled and config.protection.enabled
        ):
            self._last_seen_digest = None
            self._dismissed_digest = None
            self._invalidate_current()
            self._emit_state()
            return
        if not config.protection.enabled:
            self._last_seen_digest = None
            self._dismissed_digest = None
            self._invalidate_current()
            self._emit_state()
            return
        if self._current is not None and self._current.score <= config.protection.threshold:
            self._invalidate_current()
            self._emit_state()
            return
        if self._current is not None and old_threshold != config.protection.threshold:
            info = self._warning_info()
            if info is not None:
                self._emit("warning_updated", info)
        self._emit_state()

    def set_clipboard_error(self, message: str | None) -> None:
        self._clipboard_error = message
        if message:
            self._last_seen_digest = None
            self._dismissed_digest = None
            self._invalidate_current()
        self._emit_state()
