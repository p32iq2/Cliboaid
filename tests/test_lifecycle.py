from __future__ import annotations

import threading
import time

import pytest

from cliboaid import DetectorClosedError
from cliboaid.lifecycle import IdleUnloader


def test_unload_after_idle_timeout():
    lock = threading.RLock()
    calls = []
    unloader = IdleUnloader(
        lock=lock, unload=lambda: calls.append("unloaded"), keep_alive=True, idle_timeout=0.05
    )
    with lock:
        unloader.cancel()
        unloader.release()
    time.sleep(0.15)
    assert calls == ["unloaded"]


def test_cancel_prevents_unload():
    lock = threading.RLock()
    calls = []
    unloader = IdleUnloader(
        lock=lock, unload=lambda: calls.append("unloaded"), keep_alive=True, idle_timeout=0.05
    )
    with lock:
        unloader.cancel()
        unloader.release()
        unloader.cancel()
    time.sleep(0.12)
    assert calls == []


def test_keep_alive_false_unloads_immediately():
    lock = threading.RLock()
    calls = []
    unloader = IdleUnloader(
        lock=lock, unload=lambda: calls.append("unloaded"), keep_alive=False, idle_timeout=60
    )
    with lock:
        unloader.cancel()
        unloader.release()
    assert calls == ["unloaded"]


def test_close_is_idempotent():
    lock = threading.RLock()
    calls = []
    unloader = IdleUnloader(
        lock=lock, unload=lambda: calls.append("unloaded"), keep_alive=True, idle_timeout=60
    )
    unloader.close()
    unloader.close()
    assert calls == ["unloaded"]


def test_closed_state_is_terminal_and_release_remains_safe():
    lock = threading.RLock()
    calls = []
    unloader = IdleUnloader(
        lock=lock, unload=lambda: calls.append("unloaded"), keep_alive=True, idle_timeout=60
    )
    assert unloader.closed is False
    unloader.cancel()
    unloader.close()
    assert unloader.closed is True
    with pytest.raises(DetectorClosedError):
        unloader.cancel()
    unloader.release()
    unloader.close()
    assert calls == ["unloaded"]


def test_double_release_with_timer_does_not_duplicate_unload():
    lock = threading.RLock()
    calls = []
    unloader = IdleUnloader(
        lock=lock, unload=lambda: calls.append("unloaded"), keep_alive=True, idle_timeout=0.05
    )
    with lock:
        unloader.cancel()
        unloader.release()
        unloader.release()
    time.sleep(0.15)
    assert calls == ["unloaded"]


def test_double_release_without_keep_alive_unloads_once():
    lock = threading.RLock()
    calls = []
    unloader = IdleUnloader(
        lock=lock, unload=lambda: calls.append("unloaded"), keep_alive=False, idle_timeout=60
    )
    with lock:
        unloader.cancel()
        unloader.release()
        unloader.release()
    assert calls == ["unloaded"]


def test_release_cancels_existing_timer_when_rescheduled():
    lock = threading.RLock()
    calls = []
    unloader = IdleUnloader(
        lock=lock, unload=lambda: calls.append("unloaded"), keep_alive=True, idle_timeout=0.08
    )
    with lock:
        unloader.cancel()
        unloader.release()
        first_timer = unloader._timer
        assert first_timer is not None
        unloader.release()
        second_timer = unloader._timer
        assert second_timer is not first_timer
    time.sleep(0.18)
    assert calls == ["unloaded"]


def test_unload_callback_exceptions_are_contained_on_timer_and_release():
    lock = threading.RLock()

    def boom() -> None:
        raise RuntimeError("cleanup failed")

    timer_unloader = IdleUnloader(
        lock=lock, unload=boom, keep_alive=True, idle_timeout=0.02
    )
    with lock:
        timer_unloader.cancel()
        timer_unloader.release()
    time.sleep(0.08)
    assert timer_unloader.closed is False
    with pytest.raises(RuntimeError, match="cleanup failed"):
        timer_unloader.close()
    assert timer_unloader.closed is True

    immediate = IdleUnloader(
        lock=lock, unload=boom, keep_alive=False, idle_timeout=60
    )
    with lock:
        immediate.cancel()
        immediate.release()
    assert immediate.closed is False
    with pytest.raises(RuntimeError, match="cleanup failed"):
        immediate.close()


def test_close_propagates_and_retries_cleanup_failure():
    lock = threading.RLock()
    attempts = []

    def flaky_unload() -> None:
        attempts.append("unload")
        if len(attempts) < 3:
            raise RuntimeError("cleanup failed")

    unloader = IdleUnloader(
        lock=lock, unload=flaky_unload, keep_alive=True, idle_timeout=60
    )
    with pytest.raises(RuntimeError, match="cleanup failed"):
        unloader.close()
    assert unloader.closed is True
    with pytest.raises(DetectorClosedError):
        unloader.cancel()
    unloader.release()
    assert len(attempts) == 1

    with pytest.raises(RuntimeError, match="cleanup failed"):
        unloader.close()
    assert len(attempts) == 2

    unloader.close()
    assert len(attempts) == 3
    unloader.close()
    assert len(attempts) == 3


def test_close_retry_does_not_recall_successful_unload():
    lock = threading.RLock()
    calls = []

    def flaky_unload() -> None:
        calls.append("unload")
        if len(calls) == 1:
            raise RuntimeError("first failed")

    unloader = IdleUnloader(
        lock=lock, unload=flaky_unload, keep_alive=True, idle_timeout=60
    )
    with pytest.raises(RuntimeError):
        unloader.close()
    unloader.close()
    unloader.close()
    assert calls == ["unload", "unload"]
    assert unloader.closed is True
