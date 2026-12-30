"""System clipboard abstraction: X11 (Qt) and Wayland (wl-clipboard 2.3+)."""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QClipboard, QGuiApplication

from .watch_protocol import MAX_CONTENT_BYTES, is_supported_text_mime, read_frame

PASSWORD_HINT_MIME = "x-kde-passwordManagerHint"
MIN_WL_CLIPBOARD_VERSION = (2, 3, 0)


class ClipboardError(RuntimeError):
    """A safe, user-presentable clipboard error (never contains clipboard data)."""


@dataclass(frozen=True)
class ClipboardEvent:
    kind: Literal[
        "text", "sensitive_hint", "non_text", "empty", "oversized", "helper_error"
    ]
    text: str | None = None
    mime_type: str | None = None
    digest: str | None = None


def content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_wl_clipboard_version(output: str) -> tuple[int, int, int] | None:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", output)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def check_wl_clipboard_version(wl_paste_path: str) -> tuple[int, int, int]:
    try:
        result = subprocess.run(
            [wl_paste_path, "--version"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise ClipboardError("Could not run wl-paste to check its version.") from None
    if result.returncode != 0:
        raise ClipboardError("wl-paste --version failed.")
    output = (
        result.stdout.decode("utf-8", errors="replace")
        + " "
        + result.stderr.decode("utf-8", errors="replace")
    )
    version = parse_wl_clipboard_version(output)
    if version is None:
        raise ClipboardError(
            "Could not determine the wl-clipboard version; version 2.3.0 or newer is required on Wayland."
        )
    if version < MIN_WL_CLIPBOARD_VERSION:
        found = ".".join(str(part) for part in version)
        raise ClipboardError(
            f"wl-clipboard {found} is too old; version 2.3.0 or newer is required on Wayland "
            "so password-manager hints and modern data-control protocols are handled safely."
        )
    return version


def event_from_frame(meta: dict, content: bytes = b"") -> ClipboardEvent | None:
    kind = meta.get("kind")
    mime = meta.get("mime")
    if not isinstance(mime, str):
        mime = None
    if kind == "empty":
        return ClipboardEvent(kind="empty")
    if kind == "sensitive_hint":
        return ClipboardEvent(kind="sensitive_hint", mime_type=mime)
    if kind == "non_text":
        return ClipboardEvent(kind="non_text", mime_type=mime)
    if kind == "oversized":
        return ClipboardEvent(kind="oversized", mime_type=mime)
    if kind == "helper_error":
        return ClipboardEvent(kind="helper_error")
    if kind == "self_test":
        return None
    if kind == "text":
        if not isinstance(mime, str) or not is_supported_text_mime(mime):
            return ClipboardEvent(kind="non_text", mime_type=mime)
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            return ClipboardEvent(kind="non_text", mime_type=mime)
        if not text:
            return ClipboardEvent(kind="empty")
        return ClipboardEvent(
            kind="text",
            text=text,
            mime_type=mime,
            digest=content_digest(text),
        )
    return None


class ClipboardBackend(Protocol):
    name: str

    def start(
        self,
        on_event: Callable[[ClipboardEvent], None],
        on_error: Callable[[str], None],
    ) -> None: ...

    def stop(self) -> None: ...

    def write_text(self, text: str) -> None: ...


class WaylandClipboardBackend:
    """Wayland clipboard using wl-clipboard >= 2.3.0.

    ``wl-paste --watch`` runs a tiny helper per clipboard event. The helper
    classifies sensitive hints and non-text offers before reading stdin, so
    password-manager secrets never enter this process.
    """

    name = "wayland"
    can_write_in_thread = True
    # wl-paste sends the pre-existing selection when watch mode starts. The
    # first frame is treated as that baseline only when it arrives promptly;
    # a later first frame is a real copy from a compositor that does not send
    # an initial selection event.
    initial_frame_grace = 2.0

    def __init__(
        self,
        *,
        wl_paste_path: str | None = None,
        wl_copy_path: str | None = None,
        python_executable: str | None = None,
    ) -> None:
        self._wl_paste_path = wl_paste_path
        self._wl_copy_path = wl_copy_path
        self._python_executable = python_executable or sys.executable
        self._stop_event = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None
        self._watcher_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: deque[str] = deque(maxlen=4)
        self._on_event: Callable[[ClipboardEvent], None] | None = None
        self._on_error: Callable[[str], None] | None = None
        self._started = False
        self._process_lock = threading.Lock()

    def _resolve_binaries(self) -> tuple[str, str]:
        wl_paste = self._wl_paste_path or shutil.which("wl-paste")
        if not wl_paste:
            raise ClipboardError(
                "wl-paste was not found. Install wl-clipboard 2.3.0 or newer for Wayland clipboard monitoring."
            )
        wl_copy = self._wl_copy_path or shutil.which("wl-copy")
        if not wl_copy:
            raise ClipboardError(
                "wl-copy was not found. Install wl-clipboard 2.3.0 or newer for Wayland clipboard actions."
            )
        return wl_paste, wl_copy

    def _self_test_helper(self) -> None:
        command = [
            self._python_executable,
            "-m",
            "cliboaid_guard.watch_bridge",
            "--self-test",
        ]
        try:
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise ClipboardError(
                "Clipboard watcher helper could not be started. "
                "Check that Cliboaid Guard is installed in the configured environment."
            ) from None
        frame = None
        if result.returncode == 0:
            try:
                frame = read_frame(io.BytesIO(result.stdout))
            except Exception:
                frame = None
        if frame is None or frame[0].get("kind") != "self_test":
            raise ClipboardError(
                "Clipboard watcher helper failed its startup check. "
                "Check that Cliboaid Guard is installed in the configured environment."
            )

    def _watch_command(self, wl_paste: str) -> list[str]:
        helper = [
            self._python_executable,
            "-m",
            "cliboaid_guard.watch_bridge",
        ]
        command = [wl_paste, "--watch", *helper]
        if sys.platform.startswith("linux"):
            # Set PR_SET_PDEATHSIG before exec'ing wl-paste so that a crashed
            # or killed app does not leave the watcher running indefinitely.
            return [
                self._python_executable,
                "-m",
                "cliboaid_guard.watch_bridge",
                "--parent-death-exec",
                *command,
            ]
        return command

    def start(
        self,
        on_event: Callable[[ClipboardEvent], None],
        on_error: Callable[[str], None],
    ) -> None:
        if self._started:
            return
        wl_paste, wl_copy = self._resolve_binaries()
        self._wl_copy_path = wl_copy
        check_wl_clipboard_version(wl_paste)
        self._self_test_helper()
        self._stop_event.clear()
        self._on_event = on_event
        self._on_error = on_error
        self._stderr_tail.clear()
        command = self._watch_command(wl_paste)
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError:
            raise ClipboardError("Could not start the Wayland clipboard watcher.") from None
        with self._process_lock:
            self._process = process
            self._started = True
        started_at = time.monotonic()
        self._watcher_thread = threading.Thread(
            target=self._watch_loop,
            args=(process, started_at),
            name="cliboaid-guard-wayland-clipboard",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(process.stderr,),
            name="cliboaid-guard-wayland-stderr",
            daemon=True,
        )
        self._watcher_thread.start()
        self._stderr_thread.start()

    def _drain_stderr(self, stream) -> None:
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_tail.append(line[:200])
        except Exception:
            pass

    @staticmethod
    def _terminate_process(process: subprocess.Popen[bytes]) -> None:
        try:
            if process.poll() is not None:
                return
        except Exception:
            return
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.terminate()
            except OSError:
                pass
        try:
            process.wait(timeout=2)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill()
            except OSError:
                pass
        try:
            process.wait(timeout=1)
        except (subprocess.TimeoutExpired, OSError):
            pass

    def _close_streams(self, process: subprocess.Popen[bytes]) -> None:
        for stream in (process.stdout, process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def _watch_loop(
        self, process: subprocess.Popen[bytes], started_at: float
    ) -> None:
        first_frame = True
        error_message: str | None = None
        stdout = process.stdout
        try:
            while not self._stop_event.is_set():
                if stdout is None:
                    error_message = "Wayland clipboard watcher has no output stream."
                    break
                try:
                    frame = read_frame(stdout, max_content_bytes=MAX_CONTENT_BYTES)
                except Exception:
                    if not self._stop_event.is_set():
                        error_message = "Wayland clipboard watcher protocol failed. Restart the application."
                    break
                if frame is None:
                    if not self._stop_event.is_set():
                        code = process.poll()
                        suffix = f" (exit code {code})" if code is not None else ""
                        error_message = (
                            "Wayland clipboard watcher stopped unexpectedly" + suffix + ". "
                            "Check that the compositor supports clipboard monitoring."
                        )
                    break
                meta, content = frame
                if first_frame:
                    first_frame = False
                    if time.monotonic() - started_at <= self.initial_frame_grace:
                        # wl-paste sends the pre-existing selection when watch
                        # mode starts. Newly copied content only is analyzed.
                        continue
                event = event_from_frame(meta, content)
                if event is not None and self._on_event is not None:
                    try:
                        self._on_event(event)
                    except Exception:
                        pass
        finally:
            if error_message is not None:
                self._stop_event.set()
            if error_message is not None:
                self._terminate_process(process)
            with self._process_lock:
                if self._process is process:
                    self._process = None
                    self._started = False
            stderr_thread = self._stderr_thread
            if stderr_thread is not None and stderr_thread is not threading.current_thread():
                stderr_thread.join(timeout=1.0)
            self._close_streams(process)
            if error_message is not None and self._on_error is not None:
                try:
                    self._on_error(error_message)
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop_event.set()
        with self._process_lock:
            process, self._process = self._process, None
            self._started = False
        if process is not None:
            self._terminate_process(process)
        watcher, self._watcher_thread = self._watcher_thread, None
        if watcher is not None and watcher.is_alive() and watcher is not threading.current_thread():
            watcher.join(timeout=2)
        stderr_thread, self._stderr_thread = self._stderr_thread, None
        if stderr_thread is not None and stderr_thread.is_alive() and stderr_thread is not threading.current_thread():
            stderr_thread.join(timeout=1)
        if process is not None:
            self._close_streams(process)

    def write_text(self, text: str) -> None:
        wl_copy = self._wl_copy_path or shutil.which("wl-copy")
        if not wl_copy:
            raise ClipboardError("wl-copy was not found. Install wl-clipboard 2.3.0 or newer.")
        try:
            # wl-copy reads stdin, sets the Wayland selection with a roundtrip,
            # then forks/backgrounds and exits 0. stdout/stderr are /dev/null so
            # the background child never holds a pipe open.
            result = subprocess.run(
                [wl_copy, "--type", "text/plain;charset=utf-8"],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ClipboardError("Timed out while replacing the Wayland clipboard.") from None
        except OSError:
            raise ClipboardError("Could not run wl-copy to replace the Wayland clipboard.") from None
        if result.returncode != 0:
            raise ClipboardError("Could not replace the Wayland clipboard.")


class X11ClipboardBackend:
    """X11 clipboard via Qt's QClipboard (XFixes selection notifications)."""

    name = "x11"

    def __init__(self) -> None:
        self._clipboard: QClipboard | None = None
        self._connected = False
        self._on_event: Callable[[ClipboardEvent], None] | None = None
        self._on_error: Callable[[str], None] | None = None

    def start(
        self,
        on_event: Callable[[ClipboardEvent], None],
        on_error: Callable[[str], None],
    ) -> None:
        if self._connected:
            return
        app = QGuiApplication.instance()
        if app is None:
            raise ClipboardError("Qt GUI application is not initialized.")
        clipboard = app.clipboard()
        if clipboard is None:
            raise ClipboardError("The X11 clipboard is unavailable in this Qt platform.")
        self._clipboard = clipboard
        self._on_event = on_event
        self._on_error = on_error
        self._clipboard.dataChanged.connect(self._on_data_changed)
        self._connected = True

    def stop(self) -> None:
        if self._connected and self._clipboard is not None:
            try:
                self._clipboard.dataChanged.disconnect(self._on_data_changed)
            except (TypeError, RuntimeError):
                pass
        self._connected = False
        self._on_event = None
        self._on_error = None

    def _handle_mime(self, mime) -> ClipboardEvent:
        if mime is None:
            return ClipboardEvent(kind="empty")
        formats = [str(fmt) for fmt in (mime.formats() or [])]
        if not formats:
            return ClipboardEvent(kind="empty")
        if any(fmt.lower() == PASSWORD_HINT_MIME.lower() for fmt in formats):
            return ClipboardEvent(kind="sensitive_hint", mime_type=PASSWORD_HINT_MIME)
        if mime.hasText():
            text = mime.text()
            if not text:
                return ClipboardEvent(kind="empty")
            if len(text) > MAX_CONTENT_BYTES:
                return ClipboardEvent(kind="oversized", mime_type="text/plain")
            data = text.encode("utf-8")
            if len(data) > MAX_CONTENT_BYTES:
                return ClipboardEvent(kind="oversized", mime_type="text/plain")
            return ClipboardEvent(
                kind="text",
                text=text,
                mime_type="text/plain",
                digest=hashlib.sha256(data).hexdigest(),
            )
        return ClipboardEvent(kind="non_text", mime_type=formats[0])

    def _on_data_changed(self, mode: QClipboard.Mode = QClipboard.Mode.Clipboard) -> None:
        if mode != QClipboard.Mode.Clipboard or self._on_event is None:
            return
        try:
            if self._clipboard is None:
                return
            event = self._handle_mime(self._clipboard.mimeData(QClipboard.Mode.Clipboard))
            self._on_event(event)
        except Exception:
            if self._on_error is not None:
                self._on_error("Could not read the X11 clipboard.")

    def write_text(self, text: str) -> None:
        if self._clipboard is None:
            app = QGuiApplication.instance()
            clipboard = app.clipboard() if app is not None else None
            if clipboard is None:
                raise ClipboardError("The X11 clipboard is unavailable.")
            self._clipboard = clipboard
        try:
            self._clipboard.setText(text)
        except Exception:
            raise ClipboardError("Could not write to the X11 clipboard.") from None
        app = QGuiApplication.instance()
        platform = app.platformName().lower() if app is not None else ""
        if platform in {"xcb", "x11"}:
            try:
                owns = self._clipboard.ownsClipboard()
            except Exception:
                owns = False
            if not owns:
                raise ClipboardError(
                    "Could not verify ownership of the X11 clipboard after replacement."
                )


class UnavailableClipboardBackend:
    """Used when the current Qt platform has no supported clipboard backend."""

    def __init__(self, reason: str) -> None:
        self.name = "unavailable"
        self._reason = reason

    def start(self, on_event, on_error) -> None:
        raise ClipboardError(self._reason)

    def stop(self) -> None:
        pass

    def write_text(self, text: str) -> None:
        raise ClipboardError(self._reason)


def create_clipboard_backend(platform_name: str) -> ClipboardBackend:
    normalized = platform_name.strip().lower()
    if normalized.startswith("wayland"):
        return WaylandClipboardBackend()
    if normalized in {"xcb", "x11"}:
        return X11ClipboardBackend()
    return UnavailableClipboardBackend(
        f"Clipboard monitoring is not supported on Qt platform '{platform_name}'."
    )


class ClipboardService(QObject):
    """Qt-thread-safe wrapper around a clipboard backend."""

    event_received = Signal(object)
    error_occurred = Signal(str)
    write_finished = Signal(int, bool, str)  # token, ok, safe error message

    def __init__(self, backend: ClipboardBackend, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._backend = backend
        self._write_lock = threading.Lock()
        self._write_threads: list[threading.Thread] = []
        self._stopping = False

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def start(self) -> None:
        self._stopping = False
        try:
            self._backend.start(self._emit_event, self._emit_error)
        except ClipboardError as exc:
            self.error_occurred.emit(str(exc))
        except Exception as exc:
            self.error_occurred.emit(f"Clipboard backend failed ({type(exc).__name__}).")

    def _emit_event(self, event: ClipboardEvent) -> None:
        self.event_received.emit(event)

    def _emit_error(self, message: str) -> None:
        self.error_occurred.emit(message)

    def write_text(self, text: str) -> None:
        self._backend.write_text(text)

    def write_text_async(self, token: int, text: str) -> None:
        """Replace clipboard content without blocking the GUI thread.

        X11 QClipboard must run on the GUI thread; Wayland's subprocess and
        watcher verification run in a background thread.
        """
        with self._write_lock:
            if self._stopping:
                self.write_finished.emit(
                    token, False, "Clipboard replacement was cancelled during shutdown."
                )
                return
            if getattr(self._backend, "can_write_in_thread", False):
                def runner() -> None:
                    try:
                        self._run_write(token, text)
                    finally:
                        current = threading.current_thread()
                        with self._write_lock:
                            self._write_threads = [
                                item for item in self._write_threads if item is not current
                            ]

                thread = threading.Thread(
                    target=runner,
                    name="cliboaid-guard-clipboard-write",
                    daemon=True,
                )
                self._write_threads.append(thread)
                thread.start()
                return
        self._run_write(token, text)

    def _run_write(self, token: int, text: str) -> None:
        try:
            self._backend.write_text(text)
        except ClipboardError as exc:
            self.write_finished.emit(token, False, str(exc))
        except Exception:
            self.write_finished.emit(
                token, False, "Could not replace the clipboard. The clipboard was not changed."
            )
        else:
            self.write_finished.emit(token, True, "")

    def stop(self) -> None:
        with self._write_lock:
            self._stopping = True
            threads = list(self._write_threads)
        current = threading.current_thread()
        for thread in threads:
            if thread is not current and thread.is_alive():
                thread.join(timeout=5.5)
        try:
            self._backend.stop()
        except Exception:
            pass
