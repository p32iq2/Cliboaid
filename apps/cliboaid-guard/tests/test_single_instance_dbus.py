from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.skipif(
    shutil.which("dbus-run-session") is None,
    reason="dbus-run-session is not installed",
)
def test_single_instance_secondary_asks_primary_to_show_settings(tmp_path):
    primary = tmp_path / "primary.py"
    primary.write_text(
        textwrap.dedent(
            """
            import os
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PySide6.QtCore import QCoreApplication, QTimer
            from cliboaid_guard.single_instance import SingleInstance

            app = QCoreApplication([])
            single = SingleInstance()
            print("PRIMARY", single.acquire(), flush=True)
            single.show_settings_requested.connect(
                lambda: (print("REQUESTED", flush=True), app.quit())
            )
            print("READY", flush=True)
            QTimer.singleShot(5000, app.quit)
            app.exec()
            single.release()
            """
        ),
        encoding="utf-8",
    )
    secondary = tmp_path / "secondary.py"
    secondary.write_text(
        textwrap.dedent(
            """
            import os
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PySide6.QtCore import QCoreApplication
            from cliboaid_guard.single_instance import SingleInstance

            app = QCoreApplication([])
            single = SingleInstance()
            print("SECONDARY", single.acquire(), flush=True)
            """
        ),
        encoding="utf-8",
    )
    primary_out = tmp_path / "primary.out"
    script = (
        f'"{sys.executable}" "{primary}" > "{primary_out}" 2>&1 & primary_pid=$!; '
        "for _ in $(seq 1 100); do "
        f'grep -q "^READY$" "{primary_out}" 2>/dev/null && break; '
        "sleep 0.05; done; "
        f'"{sys.executable}" "{secondary}"; '
        "wait $primary_pid; "
        f'cat "{primary_out}"'
    )
    result = subprocess.run(
        ["dbus-run-session", "--", "bash", "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "PRIMARY True" in result.stdout
    assert "SECONDARY False" in result.stdout
    assert "REQUESTED" in result.stdout


class _FakeInterface:
    def __init__(self, owner: str | None) -> None:
        self.owner = owner

    def serviceOwner(self, _name: str) -> str:
        return self.owner or ""

    def isServiceRegistered(self, _name: str) -> bool:
        return self.owner is not None


class _FakeBus:
    def __init__(
        self,
        *,
        connected: bool = True,
        register_object: bool = True,
        register_service: bool = True,
        owner: str | None = None,
        call_raises: bool = False,
    ) -> None:
        self.connected = connected
        self.register_object_result = register_object
        self.register_service_result = register_service
        self.owner = owner
        self.call_raises = call_raises
        self.calls: list[str] = []
        self.messages: list[object] = []

    def isConnected(self) -> bool:
        return self.connected

    def registerObject(self, path, interface, obj, options) -> bool:
        self.calls.append("registerObject")
        return self.register_object_result

    def registerService(self, name) -> bool:
        self.calls.append("registerService")
        return self.register_service_result

    def unregisterObject(self, path) -> bool:
        self.calls.append("unregisterObject")
        return True

    def unregisterService(self, name) -> bool:
        self.calls.append("unregisterService")
        return True

    def interface(self):
        return _FakeInterface(self.owner)

    def call(self, message, mode, timeout):
        self.calls.append("call")
        self.messages.append(message)
        if self.call_raises:
            raise RuntimeError("call failed")
        return None


def test_single_instance_registers_object_before_service_and_release_clears(
    qapp,
):
    from cliboaid_guard.single_instance import SingleInstance

    bus = _FakeBus()
    single = SingleInstance(bus=bus)
    assert single.acquire() is True
    assert bus.calls[:2] == ["registerObject", "registerService"]
    assert single._object is not None
    single.release()
    assert single._object is None
    assert single._registered is False
    # Name is released before the local object is unregistered.
    assert bus.calls[-2:] == ["unregisterService", "unregisterObject"]

    assert single.acquire() is True
    assert single._object is not None
    single.release()
    assert single._object is None


def test_single_instance_bus_unavailable_returns_primary(qapp):
    from cliboaid_guard.single_instance import SingleInstance

    bus = _FakeBus(connected=False)
    single = SingleInstance(bus=bus)
    assert single.acquire() is True
    assert single._object is None
    assert bus.calls == []


def test_single_instance_object_registration_failure_continues_and_logs(
    qapp, caplog
):
    from cliboaid_guard.single_instance import SingleInstance

    bus = _FakeBus(register_object=False)
    single = SingleInstance(bus=bus)
    assert single.acquire() is True
    assert single._object is None
    assert "registerService" not in bus.calls
    assert "single-instance" in caplog.text.lower()


def test_single_instance_secondary_requests_show_settings_and_exits(qapp):
    from cliboaid_guard.single_instance import SingleInstance

    bus = _FakeBus(register_service=False, owner=":1.42")
    single = SingleInstance(bus=bus)
    assert single.acquire() is False
    assert bus.calls[0] == "registerObject"
    assert "call" in bus.calls
    assert len(bus.messages) == 1
    assert single._object is None
    assert "unregisterObject" in bus.calls


def test_single_instance_service_failure_without_owner_continues_primary(
    qapp, caplog
):
    from cliboaid_guard.single_instance import SingleInstance

    bus = _FakeBus(register_service=False, owner=None)
    single = SingleInstance(bus=bus)
    assert single.acquire() is True
    assert single._object is None
    assert "continuing as primary" in caplog.text.lower()


def test_single_instance_secondary_call_failure_logs_not_silent(qapp, caplog):
    from cliboaid_guard.single_instance import SingleInstance

    bus = _FakeBus(
        register_service=False, owner=":1.42", call_raises=True
    )
    single = SingleInstance(bus=bus)
    assert single.acquire() is False
    assert "show settings" in caplog.text.lower()
    assert single._object is None


def test_single_instance_release_disconnected_clears_object(qapp):
    from cliboaid_guard.single_instance import SingleInstance

    bus = _FakeBus()
    single = SingleInstance(bus=bus)
    assert single.acquire() is True
    assert single._object is not None
    bus.connected = False
    single.release()
    assert single._object is None
    assert single._registered is False
    assert "unregisterService" not in bus.calls
