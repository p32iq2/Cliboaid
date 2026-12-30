"""System clipboard abstraction: X11 (Qt) and Wayland (wl-clipboard 2.3+)."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QClipboard, QGuiApplication

from .watch_protocol import (
    MAX_CONTENT_BYTES,
    FrameReadTimeout,
    has_disallowed_control_chars,
    is_supported_text_mime,
    read_frame,
    text_encoding_for_mime,
)

PASSWORD_HINT_MIME = "x-kde-passwordManagerHint"
MIN_WL_CLIPBOARD_VERSION = (2, 3, 0)
_STDERR_LINE_LIMIT = 2048

logger = logging.getLogger(__name__)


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


def _helper_environment() -> dict[str, str]:
    """Sanitized subprocess environment for wl-clipboard and the helper.

    Keep Wayland/XDG/locale/display variables intact, but drop clipboard state
    inherited from a parent shell and Python import-path settings that could
    shadow the helper package from the current working directory.
    """
    env = dict(os.environ)
    for key in list(env):
        if key in {"CLIPBOARD_STATE", "CLIPBOARD_TYPE"} or key.startswith("PYTHON"):
            env.pop(key, None)
    return env


def check_wl_clipboard_version(
    wl_paste_path: str,
    *,
    env: dict[str, str] | None = None,
    tool_name: str = "wl-paste",
) -> tuple[int, int, int]:
    try:
        result = subprocess.run(
            [wl_paste_path, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
            check=False,
            env=env if env is not None else _helper_environment(),
        )
    except (OSError, subprocess.TimeoutExpired):
        raise ClipboardError(
            f"Could not run {tool_name} to check its version."
        ) from None
    if result.returncode != 0:
        raise ClipboardError(f"{tool_name} --version failed.")
    output = (
        result.stdout.decode("utf-8", errors="replace")
        + " "
        + result.stderr.decode("utf-8", errors="replace")
    )
    version = parse_wl_clipboard_version(output)
    if version is None:
        raise ClipboardError(
            f"Could not determine the wl-clipboard version ({tool_name}); "
            "version 2.3.0 or newer is required on Wayland."
        )
    if version < MIN_WL_CLIPBOARD_VERSION:
        found = ".".join(str(part) for part in version)
        raise ClipboardError(
            f"{tool_name}: wl-clipboard {found} is too old; version 2.3.0 or newer is required on Wayland "
            "so password-manager hints and modern data-control protocols are handled safely."
        )
    return version


def event_from_frame(meta: dict, content: bytes = b"") -> ClipboardEvent | None:
    kind = meta.get("kind") if isinstance(meta, dict) else None
    mime = meta.get("mime") if isinstance(meta, dict) else None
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
        encoding = text_encoding_for_mime(mime) or "utf-8"
        try:
            text = content.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            return ClipboardEvent(kind="non_text", mime_type=mime)
        if has_disallowed_control_chars(text):
            return ClipboardEvent(kind="non_text", mime_type=mime)
        if not text:
            return ClipboardEvent(kind="empty")
        return ClipboardEvent(
            kind="text",
            text=text,
            mime_type=mime,
            digest=content_digest(text),
        )
    # Unknown protocol kinds must never be silently ignored.
    return ClipboardEvent(kind="helper_error")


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

    The first frame from each watcher process is deterministically treated as
    the pre-existing selection baseline and discarded without storing its
    content: Wayland data-control sends the current selection when ``wl-paste
    --watch`` binds. Every subsequent frame is a real copy. This avoids any
    wall-clock ambiguity; a compositor that does not emit an initial baseline
    is not the target platform behavior and would lose its first event.

    A supervisor restarts the watcher with bounded exponential backoff after
    unexpected exits, protocol errors, or stalls. Only a healthy delivered
    frame resets the consecutive-failure counter; skipped baselines and
    helper_error frames do not.

    Async replacement writes are serialized by ``ClipboardService`` (latest
    request wins, superseded tokens are rejected). A replacement still has a
    check-to-write race against a copy the watcher has not yet delivered; the
    controller's digest check narrows but cannot eliminate that window.
    """

    name = "wayland"
    can_write_in_thread = True
    restart_backoff_initial = 0.1
    restart_backoff_max = 2.0
    max_consecutive_failures = 4
    frame_stall_timeout = 10.0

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
        self._lifecycle_lock = threading.Lock()
        self._lifecycle_epoch = 0
        self._generation = 0
        self._write_mutex = threading.Lock()
        self._copy_lock = threading.Lock()
        self._copy_process: subprocess.Popen[bytes] | None = None
        self._write_cancel_event = threading.Event()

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

    def _helper_python_command(self) -> list[str]:
        # -I isolates the helper from cwd, PYTHONPATH, user site, and other
        # environment-based import shadowing.
        return [
            self._python_executable,
            "-I",
            "-m",
            "cliboaid_guard.watch_bridge",
        ]

    def _self_test_helper(self) -> None:
        command = [*self._helper_python_command(), "--self-test"]
        try:
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
                check=False,
                env=_helper_environment(),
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
        helper = self._helper_python_command()
        command = [wl_paste, "--watch", *helper]
        if sys.platform.startswith("linux"):
            # Set PR_SET_PDEATHSIG before exec'ing wl-paste so that a crashed
            # or killed app does not leave the watcher running indefinitely.
            return [
                *self._helper_python_command(),
                "--parent-death-exec",
                *command,
            ]
        return command

    def _popen_watcher(self, wl_paste: str) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            self._watch_command(wl_paste),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env=_helper_environment(),
        )

    def _spawn_watcher(
        self, wl_paste: str, generation: int
    ) -> subprocess.Popen[bytes] | None:
        if self._stop_event.is_set():
            return None
        process = self._popen_watcher(wl_paste)
        with self._process_lock:
            cancelled = self._stop_event.is_set() or self._generation != generation
            if not cancelled:
                self._process = process
        if cancelled:
            self._terminate_process(process)
            self._close_streams(process)
            return None
        return process

    def _start_cancelled(self, entry_epoch: int) -> bool:
        with self._process_lock:
            return (
                self._lifecycle_epoch != entry_epoch
                or self._stop_event.is_set()
            )

    def start(
        self,
        on_event: Callable[[ClipboardEvent], None],
        on_error: Callable[[str], None],
    ) -> None:
        with self._process_lock:
            entry_epoch = self._lifecycle_epoch
        with self._lifecycle_lock:
            with self._process_lock:
                if self._started:
                    return
                if self._lifecycle_epoch != entry_epoch:
                    # stop() interleaved while this start was waiting.
                    return
            self._stop_event.clear()
            self._write_cancel_event.clear()
            wl_paste, wl_copy = self._resolve_binaries()
            self._wl_copy_path = wl_copy
            env = _helper_environment()
            check_wl_clipboard_version(wl_paste, env=env, tool_name="wl-paste")
            if self._start_cancelled(entry_epoch):
                return
            try:
                same_binary = os.path.realpath(wl_copy) == os.path.realpath(wl_paste)
            except OSError:
                same_binary = wl_copy == wl_paste
            if not same_binary:
                check_wl_clipboard_version(wl_copy, env=env, tool_name="wl-copy")
                if self._start_cancelled(entry_epoch):
                    return
            self._self_test_helper()
            if self._start_cancelled(entry_epoch):
                return
            try:
                process = self._popen_watcher(wl_paste)
            except OSError:
                raise ClipboardError(
                    "Could not start the Wayland clipboard watcher."
                ) from None
            with self._process_lock:
                if (
                    self._lifecycle_epoch != entry_epoch
                    or self._stop_event.is_set()
                ):
                    cancelled = True
                    generation = self._generation
                else:
                    cancelled = False
                    self._generation += 1
                    generation = self._generation
                    self._on_event = on_event
                    self._on_error = on_error
                    self._stderr_tail.clear()
                    self._process = process
                    self._started = True
            if cancelled:
                self._terminate_process(process)
                self._close_streams(process)
                return
            thread = threading.Thread(
                target=self._supervisor_loop,
                args=(wl_paste, process, generation),
                name="cliboaid-guard-wayland-clipboard",
                daemon=True,
            )
            self._watcher_thread = thread
            thread.start()

    def _drain_stderr(self, stream) -> None:
        if stream is None:
            return
        try:
            while not self._stop_event.is_set():
                chunk = stream.readline(_STDERR_LINE_LIMIT)
                if not chunk:
                    break
                if len(chunk) >= _STDERR_LINE_LIMIT and not chunk.endswith(b"\n"):
                    # Discard the remainder of an overlong line without
                    # allocating unbounded memory.
                    line = chunk[:200]
                    while not self._stop_event.is_set():
                        rest = stream.readline(_STDERR_LINE_LIMIT)
                        if not rest or rest.endswith(b"\n"):
                            break
                        if len(rest) < _STDERR_LINE_LIMIT:
                            break
                else:
                    line = chunk[:200]
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    self._stderr_tail.append(text[:200])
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

    @staticmethod
    def _close_streams(process: subprocess.Popen[bytes]) -> None:
        for stream in (process.stdout, process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def _read_dispatch_once(self, stdout, *, discard_content: bool) -> str:
        """Read and dispatch one frame in a short-lived stack frame.

        Keeping frame/content/event locals out of the blocking session loop
        ensures previous clipboard content is not retained across reads. The
        baseline frame is drained with ``discard_content=True`` so its text
        never enters Python memory as a stored frame payload.
        """
        try:
            frame = read_frame(
                stdout,
                max_content_bytes=MAX_CONTENT_BYTES,
                stall_timeout=self.frame_stall_timeout,
                discard_content=discard_content,
            )
        except FrameReadTimeout:
            return "stalled"
        except Exception:
            return "protocol_error"
        if frame is None:
            return "eof"
        if discard_content:
            # The per-session baseline is skipped and must not reset the
            # supervisor's failure counter.
            return "baseline"
        meta, content = frame
        event = event_from_frame(meta, content)
        if event is None:
            return "ignored"
        callback = self._on_event
        if callback is not None:
            try:
                callback(event)
            except Exception:
                pass
        if event.kind == "helper_error":
            return "helper_error"
        return "healthy"

    def _watch_session(
        self, process: subprocess.Popen[bytes]
    ) -> tuple[bool, str | None]:
        had_healthy_frame = False
        error_message: str | None = None
        stdout = process.stdout
        stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(process.stderr,),
            name="cliboaid-guard-wayland-stderr",
            daemon=True,
        )
        self._stderr_thread = stderr_thread
        stderr_thread.start()
        first_frame = True
        try:
            while not self._stop_event.is_set():
                if stdout is None:
                    error_message = "Wayland clipboard watcher has no output stream."
                    break
                status = self._read_dispatch_once(
                    stdout, discard_content=first_frame
                )
                if status == "healthy":
                    had_healthy_frame = True
                    first_frame = False
                    continue
                if status in {"baseline", "ignored", "helper_error"}:
                    first_frame = False
                    continue
                if status == "eof":
                    if not self._stop_event.is_set():
                        try:
                            code = process.poll()
                        except Exception:
                            code = None
                        suffix = f" (exit code {code})" if code is not None else ""
                        error_message = (
                            "Wayland clipboard watcher stopped unexpectedly"
                            + suffix
                            + ". Check that the compositor supports clipboard monitoring."
                        )
                    break
                if status == "stalled":
                    if not self._stop_event.is_set():
                        error_message = (
                            "Wayland clipboard watcher stalled while reading a frame. "
                            "Check that the compositor supports clipboard monitoring."
                        )
                    break
                if not self._stop_event.is_set():
                    error_message = (
                        "Wayland clipboard watcher protocol failed. Restart the application."
                    )
                break
        finally:
            self._terminate_process(process)
            if (
                stderr_thread is not threading.current_thread()
                and stderr_thread.is_alive()
            ):
                stderr_thread.join(timeout=1.0)
            self._stderr_thread = None
            self._close_streams(process)
            with self._process_lock:
                if self._process is process:
                    self._process = None
        return had_healthy_frame, error_message

    def _supervisor_loop(
        self,
        wl_paste: str,
        initial_process: subprocess.Popen[bytes],
        generation: int,
    ) -> None:
        process: subprocess.Popen[bytes] | None = initial_process
        failures = 0
        permanent_error: str | None = None
        try:
            while not self._stop_event.is_set():
                if process is None:
                    try:
                        process = self._spawn_watcher(wl_paste, generation)
                    except OSError:
                        process = None
                        if self._stop_event.is_set():
                            break
                        failures += 1
                        if failures > self.max_consecutive_failures:
                            permanent_error = (
                                "Could not start the Wayland clipboard watcher."
                            )
                            break
                        delay = min(
                            self.restart_backoff_initial
                            * (2 ** (failures - 1)),
                            self.restart_backoff_max,
                        )
                        if self._stop_event.wait(delay):
                            break
                        continue
                    if process is None:
                        break
                had_healthy_frame, error_message = self._watch_session(process)
                process = None
                if self._stop_event.is_set():
                    break
                if had_healthy_frame:
                    failures = 0
                if error_message is None:
                    error_message = (
                        "Wayland clipboard watcher stopped unexpectedly. "
                        "Check that the compositor supports clipboard monitoring."
                    )
                failures += 1
                if failures > self.max_consecutive_failures:
                    permanent_error = error_message
                    break
                delay = min(
                    self.restart_backoff_initial * (2 ** (failures - 1)),
                    self.restart_backoff_max,
                )
                if self._stop_event.wait(delay):
                    break
        finally:
            if process is not None:
                self._terminate_process(process)
                self._close_streams(process)
            with self._process_lock:
                if self._generation == generation:
                    self._process = None
                    self._started = False
            if permanent_error is not None and not self._stop_event.is_set():
                callback = self._on_error
                if callback is not None:
                    try:
                        callback(permanent_error)
                    except Exception:
                        pass

    def stop(self) -> None:
        # Signal cancellation immediately so an in-progress start() aborts
        # even while it holds the lifecycle lock during slow checks.
        with self._process_lock:
            self._lifecycle_epoch += 1
            self._stop_event.set()
        with self._lifecycle_lock:
            with self._process_lock:
                # Also cancel any start() that captured the epoch while this
                # stop was in progress before acquiring the lifecycle lock.
                self._lifecycle_epoch += 1
                self._stop_event.set()
                self._generation += 1
                process, self._process = self._process, None
                self._started = False
            if process is not None:
                self._terminate_process(process)
            watcher, self._watcher_thread = self._watcher_thread, None
            if (
                watcher is not None
                and watcher.is_alive()
                and watcher is not threading.current_thread()
            ):
                watcher.join(timeout=3.0)
            stderr_thread, self._stderr_thread = self._stderr_thread, None
            if (
                stderr_thread is not None
                and stderr_thread.is_alive()
                and stderr_thread is not threading.current_thread()
            ):
                stderr_thread.join(timeout=1.0)
            if process is not None:
                self._close_streams(process)

    def cancel_write(self) -> None:
        """Cancel an in-flight ``wl-copy`` replacement (used on shutdown)."""
        self._write_cancel_event.set()
        with self._copy_lock:
            process = self._copy_process
        if process is not None:
            self._terminate_process(process)

    def write_text(self, text: str) -> None:
        if self._write_cancel_event.is_set():
            raise ClipboardError(
                "Clipboard replacement was cancelled during shutdown."
            )
        wl_copy = self._wl_copy_path or shutil.which("wl-copy")
        if not wl_copy:
            raise ClipboardError(
                "wl-copy was not found. Install wl-clipboard 2.3.0 or newer."
            )
        encoded = text.encode("utf-8")
        env = _helper_environment()
        with self._write_mutex:
            if self._write_cancel_event.is_set():
                raise ClipboardError(
                    "Clipboard replacement was cancelled during shutdown."
                )
            try:
                # wl-copy reads stdin, sets the Wayland selection with a
                # roundtrip, then forks/backgrounds and exits 0. stdout/stderr
                # are /dev/null so the background child never holds a pipe open.
                process = subprocess.Popen(
                    [wl_copy, "--type", "text/plain;charset=utf-8"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    env=env,
                )
            except OSError:
                raise ClipboardError(
                    "Could not run wl-copy to replace the Wayland clipboard."
                ) from None
            with self._copy_lock:
                cancelled = self._write_cancel_event.is_set()
                if not cancelled:
                    self._copy_process = process
            if cancelled:
                self._terminate_process(process)
                raise ClipboardError(
                    "Clipboard replacement was cancelled during shutdown."
                )
            try:
                try:
                    process.communicate(input=encoded, timeout=5)
                except subprocess.TimeoutExpired:
                    self._terminate_process(process)
                    raise ClipboardError(
                        "Timed out while replacing the Wayland clipboard."
                    ) from None
                if self._write_cancel_event.is_set():
                    raise ClipboardError(
                        "Clipboard replacement was cancelled during shutdown."
                    )
                if process.returncode != 0:
                    raise ClipboardError("Could not replace the Wayland clipboard.")
            finally:
                with self._copy_lock:
                    if self._copy_process is process:
                        self._copy_process = None


class X11ClipboardBackend:
    """X11 clipboard via Qt's QClipboard (XFixes selection notifications).

    Qt's ``QClipboard.mimeData()`` / ``QMimeData.text()`` performs a
    synchronous X11 selection transfer on the GUI thread and materializes the
    entire offered selection before Cliboaid Guard can inspect its size. The
    8 MiB limit therefore rejects oversized content only after Qt has already
    loaded it; memory cannot be bounded inside the Qt API. Text handling avoids
    an additional full UTF-8 encode copy by hashing bounded chunks, and rapid
    dataChanged signals are coalesced into one read per event-loop turn. A slow
    or unresponsive selection owner can still block the GUI during that read.
    """

    name = "x11"
    read_debounce_ms = 0

    def __init__(self) -> None:
        self._clipboard: QClipboard | None = None
        self._connected = False
        self._on_event: Callable[[ClipboardEvent], None] | None = None
        self._on_error: Callable[[str], None] | None = None
        self._read_pending = False
        self._read_scheduled = False
        self._generation = 0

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
        self._read_pending = False
        self._read_scheduled = False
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
        self._read_pending = False
        self._read_scheduled = False
        self._generation += 1

    @staticmethod
    def _utf8_digest_within_limit(text: str, limit: int) -> str | None:
        if len(text) > limit:
            return None
        digest = hashlib.sha256()
        total = 0
        chunk_chars = 64 * 1024
        for start in range(0, len(text), chunk_chars):
            encoded = text[start : start + chunk_chars].encode("utf-8")
            total += len(encoded)
            if total > limit:
                return None
            digest.update(encoded)
        return digest.hexdigest()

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
            if has_disallowed_control_chars(text):
                return ClipboardEvent(kind="non_text", mime_type="text/plain")
            if len(text) > MAX_CONTENT_BYTES:
                return ClipboardEvent(kind="oversized", mime_type="text/plain")
            digest = self._utf8_digest_within_limit(text, MAX_CONTENT_BYTES)
            if digest is None:
                return ClipboardEvent(kind="oversized", mime_type="text/plain")
            return ClipboardEvent(
                kind="text",
                text=text,
                mime_type="text/plain",
                digest=digest,
            )
        return ClipboardEvent(kind="non_text", mime_type=formats[0])

    def _report_error(self, message: str) -> None:
        callback = self._on_error
        if callback is not None:
            try:
                callback(message)
            except Exception:
                pass

    def _on_data_changed(self, mode: QClipboard.Mode = QClipboard.Mode.Clipboard) -> None:
        if (
            mode != QClipboard.Mode.Clipboard
            or not self._connected
            or self._on_event is None
        ):
            return
        self._read_pending = True
        if self._read_scheduled:
            return
        self._read_scheduled = True
        generation = self._generation
        QTimer.singleShot(
            self.read_debounce_ms,
            lambda gen=generation: self._flush_pending_read(gen),
        )

    def _flush_pending_read(self, generation: int) -> None:
        if generation != self._generation:
            return
        self._read_scheduled = False
        if not self._connected or self._on_event is None:
            self._read_pending = False
            return
        if not self._read_pending:
            return
        self._read_pending = False
        try:
            if self._clipboard is None:
                return
            event = self._handle_mime(self._clipboard.mimeData(QClipboard.Mode.Clipboard))
        except MemoryError:
            self._report_error("Clipboard content is too large to process safely.")
            return
        except Exception:
            self._report_error("Could not read the X11 clipboard.")
            return
        callback = self._on_event
        if callback is not None:
            try:
                callback(event)
            except Exception:
                pass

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
    """Qt-thread-safe wrapper around a clipboard backend.

    Wayland replacement writes are queued to a single background worker with
    latest-request-wins semantics: a newer write supersedes a pending one, and
    a write that is already in flight is reported as superseded rather than
    successful if a newer request arrived meanwhile. ``stop()`` rejects queued
    writes, cancels the active ``wl-copy`` process when supported, and joins
    the worker. X11 writes still run synchronously on the GUI threading
    because Qt requires it.
    """

    event_received = Signal(object)
    error_occurred = Signal(str)
    write_finished = Signal(int, bool, str)  # token, ok, safe error message

    def __init__(self, backend: ClipboardBackend, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._backend = backend
        self._write_lock = threading.Lock()
        self._write_condition = threading.Condition(self._write_lock)
        self._pending_write: tuple[int, str] | None = None
        self._active_write_token: int | None = None
        self._active_write_generation: int | None = None
        self._write_generation = 0
        self._write_worker: threading.Thread | None = None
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
        watcher verification are serialized through a single background
        worker thread. Newer requests supersede queued older requests.
        """
        if getattr(self._backend, "can_write_in_thread", False):
            stale_tokens: list[int] = []
            cancelled = False
            with self._write_lock:
                if self._stopping:
                    cancelled = True
                else:
                    self._write_generation += 1
                    if (
                        self._pending_write is not None
                        and self._pending_write[0] != token
                    ):
                        stale_tokens.append(self._pending_write[0])
                    self._pending_write = (token, text)
                    if self._write_worker is None or not self._write_worker.is_alive():
                        worker = threading.Thread(
                            target=self._write_worker_loop,
                            name="cliboaid-guard-clipboard-write",
                            daemon=True,
                        )
                        self._write_worker = worker
                        worker.start()
                    # Wake an existing idle worker; without this, later writes
                    # stay queued forever and the redaction dialog never
                    # receives a completion signal.
                    self._write_condition.notify_all()
            if cancelled:
                logger.info(
                    "Clipboard replacement cancelled during shutdown (token=%s, backend=%s)",
                    token,
                    self.backend_name,
                )
                self.write_finished.emit(
                    token, False, "Clipboard replacement was cancelled during shutdown."
                )
                return
            logger.info(
                "Clipboard replacement queued (token=%s, backend=%s, chars=%d)",
                token,
                self.backend_name,
                len(text),
            )
            if stale_tokens:
                logger.info(
                    "Clipboard replacement superseded before start (tokens=%s, backend=%s)",
                    stale_tokens,
                    self.backend_name,
                )
            for stale_token in stale_tokens:
                self.write_finished.emit(
                    stale_token,
                    False,
                    "Clipboard replacement was superseded by a newer request; "
                    "the stale write was rejected.",
                )
            return
        with self._write_lock:
            cancelled = self._stopping
        if cancelled:
            self.write_finished.emit(
                token, False, "Clipboard replacement was cancelled during shutdown."
            )
            return
        self._run_write(token, text)

    def _execute_write(self, text: str) -> tuple[bool, str]:
        try:
            self._backend.write_text(text)
        except ClipboardError as exc:
            logger.warning(
                "Clipboard replacement backend error (backend=%s): %s",
                self.backend_name,
                exc,
            )
            return False, str(exc)
        except Exception as exc:
            logger.error(
                "Clipboard replacement failed unexpectedly (backend=%s, %s)",
                self.backend_name,
                type(exc).__name__,
            )
            return False, "Could not replace the clipboard. The clipboard was not changed."
        return True, ""

    def _write_worker_loop(self) -> None:
        while True:
            with self._write_lock:
                while self._pending_write is None and not self._stopping:
                    self._write_condition.wait()
                if self._stopping:
                    self._pending_write = None
                    self._active_write_token = None
                    self._active_write_generation = None
                    break
                assert self._pending_write is not None
                token, text = self._pending_write
                self._pending_write = None
                generation = self._write_generation
                self._active_write_token = token
                self._active_write_generation = generation
                superseded_before_start = self._write_generation != generation
                stopping_before_start = self._stopping
            if superseded_before_start or stopping_before_start:
                with self._write_lock:
                    self._active_write_token = None
                    self._active_write_generation = None
                if stopping_before_start:
                    logger.info(
                        "Clipboard replacement cancelled during shutdown (token=%s, backend=%s)",
                        token,
                        self.backend_name,
                    )
                    self.write_finished.emit(
                        token,
                        False,
                        "Clipboard replacement was cancelled during shutdown.",
                    )
                    break
                logger.info(
                    "Clipboard replacement superseded before start (token=%s, backend=%s)",
                    token,
                    self.backend_name,
                )
                self.write_finished.emit(
                    token,
                    False,
                    "Clipboard replacement was superseded by a newer request; "
                    "the stale write was rejected.",
                )
                continue
            logger.info(
                "Clipboard replacement worker executing write (token=%s, backend=%s)",
                token,
                self.backend_name,
            )
            ok, message = self._execute_write(text)
            with self._write_lock:
                stopping_after = self._stopping
                superseded_after = self._write_generation != generation
                self._active_write_token = None
                self._active_write_generation = None
            if stopping_after:
                logger.info(
                    "Clipboard replacement cancelled during shutdown (token=%s, backend=%s)",
                    token,
                    self.backend_name,
                )
                self.write_finished.emit(
                    token,
                    False,
                    "Clipboard replacement was cancelled during shutdown.",
                )
            elif superseded_after:
                logger.info(
                    "Clipboard replacement superseded after write (token=%s, backend=%s)",
                    token,
                    self.backend_name,
                )
                self.write_finished.emit(
                    token,
                    False,
                    "Clipboard replacement was superseded by a newer request; "
                    "the stale write was rejected.",
                )
            else:
                logger.info(
                    "Clipboard replacement finished (token=%s, backend=%s, ok=%s)",
                    token,
                    self.backend_name,
                    ok,
                )
                self.write_finished.emit(token, ok, message)

    def _run_write(self, token: int, text: str) -> None:
        logger.info(
            "Clipboard replacement executing synchronously (token=%s, backend=%s)",
            token,
            self.backend_name,
        )
        ok, message = self._execute_write(text)
        logger.info(
            "Clipboard replacement finished (token=%s, backend=%s, ok=%s)",
            token,
            self.backend_name,
            ok,
        )
        self.write_finished.emit(token, ok, message)

    def stop(self) -> None:
        with self._write_lock:
            self._stopping = True
            pending = self._pending_write
            self._pending_write = None
            worker = self._write_worker
            self._write_condition.notify_all()
        pending_token = pending[0] if pending is not None else None
        cancel = getattr(self._backend, "cancel_write", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:
                pass
        if pending_token is not None:
            self.write_finished.emit(
                pending_token,
                False,
                "Clipboard replacement was cancelled during shutdown.",
            )
        current = threading.current_thread()
        if (
            worker is not None
            and worker is not current
            and worker.is_alive()
        ):
            worker.join(timeout=6.0)
        try:
            self._backend.stop()
        except Exception:
            pass
