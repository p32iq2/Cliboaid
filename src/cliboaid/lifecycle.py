"""Small idle-unload helper shared by the model components."""

from __future__ import annotations

import threading
from collections.abc import Callable

from .errors import DetectorClosedError


class IdleUnloader:
    """Own the open/closed lifecycle and idle timer for one model component.

    The owner may hold ``lock`` (a re-entrant lock) around calls to ``cancel``
    and ``release``; all methods acquire the same lock internally so timer
    callbacks, close, cancel, and release are serialized.

    Lifecycle contract:

    * ``cancel`` starts a use and invalidates any pending idle unload. It
      raises :class:`DetectorClosedError` once the component has been closed.
    * ``release`` finishes a use and schedules (or performs) unloading. It is
      safe and a no-op after ``close`` and idempotent for repeated calls
      without an intervening ``cancel``. Unload callback errors are contained
      on timer and release paths so observations keep working.
    * ``close`` marks the component permanently closed (inference/direct use
      is terminal via ``closed``), cancels the timer, and invokes the unload
      callback immediately. A cleanup failure propagates and a subsequent
      ``close`` retries only the unload cleanup; a successful close is
      idempotent.
    * The unload callback is invoked with the lock held.
    """

    def __init__(
        self,
        *,
        lock: threading.RLock,
        unload: Callable[[], None],
        keep_alive: bool,
        idle_timeout: float,
    ) -> None:
        self._lock = lock
        self._unload = unload
        self._keep_alive = keep_alive
        self._idle_timeout = idle_timeout
        self._timer: threading.Timer | None = None
        self._generation = 0
        self._closed = False
        self._released = False
        self._unloaded = False

    @property
    def closed(self) -> bool:
        """Whether ``close`` has permanently closed this component."""
        with self._lock:
            return self._closed

    def _cancel_timer_locked(self, *, invalidate: bool) -> None:
        had_timer = self._timer is not None
        if had_timer:
            self._timer.cancel()
            self._timer = None
        if had_timer or invalidate:
            self._generation += 1

    def _unload_guarded(self) -> bool:
        try:
            self._unload()
        except Exception:  # noqa: BLE001 - cleanup is best effort on use paths
            return False
        self._unloaded = True
        return True

    def cancel(self) -> None:
        """Cancel a pending idle unload before a new use."""
        with self._lock:
            if self._closed:
                raise DetectorClosedError("The detector component is closed and cannot be reused")
            self._released = False
            self._unloaded = False
            self._cancel_timer_locked(invalidate=True)

    def release(self) -> None:
        """Mark a use as finished; schedule or perform unloading."""
        with self._lock:
            if self._closed:
                return
            if not self._keep_alive or self._idle_timeout <= 0:
                if self._released:
                    return
                self._released = True
                self._cancel_timer_locked(invalidate=False)
                self._unload_guarded()
                return
            if self._released and self._timer is None:
                return
            # A new release always replaces any pending timer so repeated
            # releases cannot schedule duplicate unloads.
            self._cancel_timer_locked(invalidate=False)
            self._released = True
            self._unloaded = False
            generation = self._generation
            timer = threading.Timer(self._idle_timeout, self._fire, args=(generation,))
            timer.daemon = True
            self._timer = timer
            timer.start()

    def _fire(self, generation: int) -> None:
        with self._lock:
            if self._closed or generation != self._generation:
                return
            self._timer = None
            self._unload_guarded()

    def close(self) -> None:
        """Cancel any pending timer and unload immediately (retryable on error)."""
        with self._lock:
            if self._closed:
                if self._unloaded:
                    return
                self._unload()
                self._unloaded = True
                return
            self._closed = True
            self._generation += 1
            self._cancel_timer_locked(invalidate=False)
            if self._unloaded:
                return
            self._unload()
            self._unloaded = True
