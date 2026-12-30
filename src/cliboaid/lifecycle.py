"""Small idle-unload helper shared by the two model components."""

from __future__ import annotations

import threading
from collections.abc import Callable


class IdleUnloader:
    """Run an unload callback after a period of inactivity.

    The owner must hold ``lock`` (a re-entrant lock) around calls to ``cancel``
    and ``release``. The callback is invoked with the same lock held.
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

    def cancel(self) -> None:
        """Cancel a pending idle unload before a new use."""
        self._generation += 1
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def release(self) -> None:
        """Mark a use as finished; schedule or perform unloading."""
        if self._closed:
            return
        if not self._keep_alive or self._idle_timeout <= 0:
            self._unload()
            return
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
            self._unload()

    def close(self) -> None:
        """Cancel any pending timer and unload immediately (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._unload()
