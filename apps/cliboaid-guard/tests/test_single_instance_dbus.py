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
