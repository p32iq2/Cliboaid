from __future__ import annotations

import threading
import time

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
