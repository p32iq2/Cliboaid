"""Cliboaid integration, background workers, status, and provider gating."""

from __future__ import annotations

import ipaddress
import logging
import threading
import urllib.parse
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal, Slot

from .config import (
    REMOTE_PROVIDERS,
    AppConfig,
    RemoteConfig,
    resolve_cliboaid_config_path,
)
from .dev import DEV_BANNER, DEV_WARMUP_TEXT, build_dev_detector

logger = logging.getLogger(__name__)

REAL_WARMUP_TEXT = "[cliboaid-guard warmup]"


@dataclass(frozen=True)
class AiState:
    """User-visible AI availability/capability state.

    ``detail`` never contains clipboard content or secrets.
    """

    status: str = "unavailable"  # loading | ok | dev | unavailable | blocked_remote
    detail: str = "AI protection unavailable."
    is_dev_mode: bool = False
    detection_available: bool = False
    explain_available: bool = False
    redact_available: bool = False
    remote_detection: bool = False
    remote_detection_host: str | None = None
    remote_explain: bool = False
    remote_redact: bool = False
    remote_action_hosts: tuple[str, ...] = ()
    config_path: str | None = None
    config_error: str | None = None


def _safe_detail(exc: BaseException, limit: int = 400) -> str:
    text = " ".join(str(exc).split())
    return text[:limit]


def classify_exception(exc: BaseException) -> tuple[str, str]:
    """Map Cliboaid/library exceptions to a category and safe message."""
    name = type(exc).__name__
    names = {cls.__name__ for cls in type(exc).__mro__}
    if "InputTooLongError" in names:
        return "too_long", "Clipboard content is too long to analyze."
    if "FeatureDisabledError" in names:
        return "disabled", "This feature is disabled in the Cliboaid configuration."
    if "ConfigError" in names:
        return "config", f"Invalid Cliboaid configuration: {_safe_detail(exc)}"
    if "MissingDependencyError" in names:
        return (
            "dependency",
            "Local PyTorch decision-model dependencies are not installed. "
            "Install the optional extra with ./install.sh --library-extras pytorch "
            '(or pip install "cliboaid[pytorch]"), then download the model files '
            "with scripts/download_model.py.",
        )
    if "ModelLoadError" in names:
        return (
            "model",
            "The Cliboaid model could not be loaded. Check the model configuration and files.",
        )
    if "BackendError" in names:
        return (
            "backend",
            "The Cliboaid backend reported an error. Check the configuration and try again.",
        )
    if isinstance(exc, ImportError):
        return (
            "import",
            "Cliboaid could not be imported. Reinstall the Cliboaid package and its base dependencies.",
        )
    return "error", f"The AI operation failed ({name})."


def url_host(url: str | None) -> str | None:
    if not url or not isinstance(url, str):
        return None
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return url.strip() or None
    return parsed.hostname or None


def is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    normalized = host.strip().strip("[]").lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _apply_remote_provider(cliboaid_mod: Any, config: Any, remote: RemoteConfig) -> Any:
    """Apply Guard-managed remote provider settings on top of the Cliboaid config.

    The Cliboaid TOML file and its prompts are left untouched; only the active
    backend fields are replaced in memory at load time.
    """
    if not remote.enabled:
        return config
    base_url = remote.base_url.strip()
    model = remote.model.strip()
    decision_model = remote.decision_model.strip()
    if not base_url:
        raise cliboaid_mod.ConfigError(
            "Remote provider requires a base URL in Guard Settings"
        )
    api_key = remote.api_key.strip() or None
    if remote.use_for_decision:
        if not decision_model:
            raise cliboaid_mod.ConfigError(
                "Remote detection requires a decision model in Guard Settings "
                "(for example typesafe/jev-1.14 or cloudflare/clef-flash)"
            )
        decisions_api = bool(
            REMOTE_PROVIDERS.get(remote.provider, {}).get("decisions_api")
        )
        decision = replace(
            config.decision,
            backend=(
                "openrouter_decisions" if decisions_api else "openai_compatible"
            ),
            model_path=None,
            server_binary=None,
            server_url=base_url,
            model=decision_model,
            api_key=api_key,
            api_key_env=None,
        )
        config = replace(config, decision=decision)
    if remote.use_for_llm:
        if not model:
            raise cliboaid_mod.ConfigError(
                "Remote LLM requires a model in Guard Settings"
            )
        effort = remote.reasoning_effort.strip().lower() or None
        if config.llm is not None:
            llm = replace(
                config.llm,
                backend="openai_compatible",
                model_path=None,
                server_binary=None,
                server_url=base_url,
                model=model,
                api_key=api_key,
                api_key_env=None,
                reasoning_effort=effort,
                explain=True,
                redact=True,
            )
        else:
            llm_data: dict[str, Any] = {
                "enabled": True,
                "backend": "openai_compatible",
                "server_url": base_url,
                "model": model,
                "max_tokens": 2048,
            }
            if api_key is not None:
                llm_data["api_key"] = api_key
            if effort is not None:
                llm_data["reasoning_effort"] = effort
            llm = cliboaid_mod.parse_config(
                {"decision": {"model_path": "/unused"}, "llm": llm_data}
            ).llm
        config = replace(config, llm=llm)
    return config


def _endpoint_host(server_url: str | None) -> str | None:
    """Return a non-loopback host for a server URL, else None."""
    if not server_url:
        return None
    host = url_host(server_url)
    if host is not None and is_loopback_host(host):
        return None
    # A configured URL we cannot parse as loopback is treated as remote.
    return host or server_url.strip() or "configured endpoint"


class _DetectorHandle:
    """Reference-counted Detector wrapper with asynchronous close."""

    def __init__(self, detector: Any, config: Any, *, is_dev: bool) -> None:
        self.detector = detector
        self.config = config
        self.is_dev = is_dev
        self._lock = threading.Lock()
        self._refs = 0
        self._retired = False
        self._close_started = False
        self._close_thread: threading.Thread | None = None

    def acquire(self) -> bool:
        with self._lock:
            if self._close_started:
                return False
            self._refs += 1
            return True

    def release(self) -> None:
        should_close = False
        with self._lock:
            if self._refs > 0:
                self._refs -= 1
            if self._refs == 0 and self._retired and not self._close_started:
                self._close_started = True
                should_close = True
        if should_close:
            self._start_close()

    def retire(self) -> None:
        should_close = False
        with self._lock:
            self._retired = True
            if self._refs == 0 and not self._close_started:
                self._close_started = True
                should_close = True
        if should_close:
            self._start_close()

    def _start_close(self) -> None:
        def run() -> None:
            try:
                self.detector.close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.warning("Detector close failed (%s)", type(exc).__name__)

        thread = threading.Thread(
            target=run, name="cliboaid-guard-detector-close", daemon=True
        )
        self._close_thread = thread
        thread.start()

    def wait_closed(self, timeout: float = 2.0) -> None:
        thread = self._close_thread
        if thread is not None:
            thread.join(timeout)


@dataclass
class _LoadTask:
    gen: int
    dev_mode: bool
    config_path: str | None
    remote: RemoteConfig


@dataclass
class _ScoreTask:
    gen: int
    token: int
    digest: str
    text: str
    handle: _DetectorHandle
    warmup: bool = False


@dataclass
class _ActionTask:
    gen: int
    epoch: int
    token: int
    kind: str  # explain | redact
    text: str
    handle: _DetectorHandle


class AiService(QObject):
    """Owns the Cliboaid Detector and its background workers.

    * Configuration loading (including importing Cliboaid) and inference run
      off the GUI thread.
    * Detection is a latest-wins queue so rapid copies never pile up.
    * Explicit explanation/redaction run on a separate worker so detection is
      not blocked by a slow LLM request.
    * Content is passed only to the configured Cliboaid components; errors and
      status details never include clipboard text.
    """

    state_changed = Signal(object)
    score_ready = Signal(int, str, float)  # token, digest, score
    score_failed = Signal(int, str, str, str)  # token, digest, kind, message
    explain_ready = Signal(int, str)  # token, explanation
    explain_failed = Signal(int, str, str)  # token, kind, message
    redact_ready = Signal(int, str)  # token, redacted
    redact_failed = Signal(int, str, str)  # token, kind, message

    _handle_loaded = Signal(int, object, object)
    _worker_failure = Signal(int, str, str)

    def __init__(self, *, dev_mode: bool = False, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.dev_mode = bool(dev_mode)
        self._app_config = AppConfig()
        self._state = AiState(is_dev_mode=self.dev_mode)
        self._handle: _DetectorHandle | None = None
        self._handle_error: str | None = None
        self._loading = False
        self._generation = 0
        self._requested_key: tuple[Any, ...] | None = None
        self._display_path: str | None = None
        self._closed = False

        self._cond = threading.Condition()
        self._pending_load: _LoadTask | None = None
        self._pending_score: _ScoreTask | None = None

        self._action_cond = threading.Condition()
        self._action_queue: deque[_ActionTask] = deque()
        self._action_epoch = 0
        self._stopping = False

        self._handle_loaded.connect(self._on_handle_loaded)
        self._worker_failure.connect(self._on_worker_failure)

        self._detection_thread = threading.Thread(
            target=self._detection_loop,
            name="cliboaid-guard-detection",
            daemon=True,
        )
        self._action_thread = threading.Thread(
            target=self._action_loop,
            name="cliboaid-guard-actions",
            daemon=True,
        )
        self._detection_thread.start()
        self._action_thread.start()

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> AiState:
        return self._state

    @property
    def is_dev_mode(self) -> bool:
        return self.dev_mode

    def configure(self, app_config: AppConfig, *, force_reload: bool = False) -> None:
        """Apply app configuration and reload the detector if needed.

        Must be called from the GUI/main thread.
        """
        if self._closed:
            return
        self._app_config = app_config
        if self.dev_mode:
            path_str = None
            key: tuple[Any, ...] = ("dev",)
            self._display_path = None
            remote_snapshot = RemoteConfig()
        else:
            path = resolve_cliboaid_config_path(app_config)
            path_str = str(path) if path is not None else None
            remote_snapshot = app_config.remote
            remote = app_config.remote
            key = (
                path_str or "",
                remote.enabled,
                remote.provider,
                remote.base_url.strip(),
                remote.model.strip(),
                remote.decision_model.strip(),
                remote.reasoning_effort,
                remote.api_key,
                remote.use_for_llm,
                remote.use_for_decision,
            )
            self._display_path = path_str

        need_load = (
            force_reload
            or key != self._requested_key
            or (
                not self._loading
                and (self._handle is None or self._handle_error is not None)
            )
        )
        if not need_load:
            self._emit_state()
            return

        # Invalidate previous work and retire the previous detector handle.
        old_handle = self._handle
        old_pending_handle: _DetectorHandle | None = None
        with self._cond:
            self._generation += 1
            generation = self._generation
            self._pending_load = _LoadTask(
                generation, self.dev_mode, path_str, remote_snapshot
            )
            old_score = self._pending_score
            self._pending_score = None
            if old_score is not None:
                old_pending_handle = old_score.handle
            self._cond.notify_all()
        self._handle = None
        self._handle_error = None
        self._requested_key = key
        self._loading = True
        if old_pending_handle is not None:
            old_pending_handle.release()
        self._clear_action_queue()
        if old_handle is not None:
            old_handle.retire()
        self._emit_state()

    def retry(self) -> None:
        self.configure(self._app_config, force_reload=True)

    def _current_generation(self) -> int:
        return self._generation

    def _make_state(self) -> AiState:
        remote_detection_host: str | None = None
        remote_explain_host: str | None = None
        remote_redact_host: str | None = None
        explain_cap = False
        redact_cap = False

        handle = self._handle
        if handle is not None:
            config = handle.config
            decision = getattr(config, "decision", None)
            if decision is not None and getattr(decision, "backend", None) in {
                "llama_cpp",
                "openai_compatible",
                "openrouter_decisions",
            }:
                remote_detection_host = _endpoint_host(
                    getattr(decision, "server_url", None)
                )
            llm = getattr(config, "llm", None)
            if llm is not None:
                explain_cap = bool(getattr(llm, "explain", False))
                redact_cap = bool(getattr(llm, "redact", False))
                llm_host = _endpoint_host(getattr(llm, "server_url", None))
                if llm_host is not None:
                    if explain_cap:
                        remote_explain_host = llm_host
                    if redact_cap:
                        remote_redact_host = llm_host

        allow_detect = self._app_config.privacy.allow_remote_detection
        allow_actions = self._app_config.privacy.allow_remote_actions
        remote_detection = remote_detection_host is not None
        remote_explain = remote_explain_host is not None
        remote_redact = remote_redact_host is not None
        remote_action_hosts = tuple(
            dict.fromkeys(
                host for host in (remote_explain_host, remote_redact_host) if host
            )
        )

        detection_available = False
        explain_available = False
        redact_available = False
        config_error: str | None = None

        if self._loading:
            status = "loading"
            detail = "Loading Cliboaid configuration and checking AI availability…"
        elif self._handle is None or self._handle_error is not None:
            status = "unavailable"
            detail = self._handle_error or "AI protection unavailable."
            config_error = detail
        else:
            detection_ok = not (remote_detection and not allow_detect)
            explain_ok = explain_cap and not (remote_explain and not allow_actions)
            redact_ok = redact_cap and not (remote_redact and not allow_actions)
            detection_available = detection_ok
            explain_available = explain_ok
            redact_available = redact_ok
            if not detection_ok:
                status = "blocked_remote"
                detail = (
                    f"Remote AI detection endpoint ({remote_detection_host}) is configured. "
                    "Allow remote detection in Settings or use a local configuration."
                )
            elif self.dev_mode:
                status = "dev"
                detail = DEV_BANNER
            else:
                status = "ok"
                detail = "AI protection active."

        return AiState(
            status=status,
            detail=detail,
            is_dev_mode=self.dev_mode,
            detection_available=detection_available,
            explain_available=explain_available,
            redact_available=redact_available,
            remote_detection=remote_detection,
            remote_detection_host=remote_detection_host,
            remote_explain=remote_explain,
            remote_redact=remote_redact,
            remote_action_hosts=remote_action_hosts,
            config_path=self._display_path,
            config_error=config_error,
        )

    def _emit_state(self, *, force: bool = False) -> None:
        new_state = self._make_state()
        if force or new_state != self._state:
            self._state = new_state
            self.state_changed.emit(new_state)

    @Slot(int, object, object)
    def _on_handle_loaded(self, gen: int, handle: object, error: object) -> None:
        if self._closed or gen != self._generation:
            if isinstance(handle, _DetectorHandle):
                handle.retire()
            return
        self._loading = False
        self._pending_load = None
        if error is not None or not isinstance(handle, _DetectorHandle):
            self._handle = None
            self._handle_error = str(error or "AI protection unavailable.")
            self._emit_state()
            return
        self._handle = handle
        self._handle_error = None
        self._emit_state()
        self._maybe_warmup(gen, handle)

    @Slot(int, str, str)
    def _on_worker_failure(self, gen: int, kind: str, message: str) -> None:
        if self._closed or gen != self._generation:
            return
        if self._handle is not None:
            self._handle_error = message
            self._emit_state()

    def _maybe_warmup(self, gen: int, handle: _DetectorHandle) -> None:
        if self._closed or gen != self._generation:
            return
        if not self._app_config.ai.preload:
            return
        if not self._state.detection_available:
            return
        decision = getattr(handle.config, "decision", None)
        keep_alive = bool(getattr(decision, "keep_alive", True))
        if not keep_alive:
            return
        if not handle.acquire():
            return
        warmup_text = DEV_WARMUP_TEXT if handle.is_dev else REAL_WARMUP_TEXT
        task = _ScoreTask(
            gen=gen,
            token=0,
            digest="",
            text=warmup_text,
            handle=handle,
            warmup=True,
        )
        old: _ScoreTask | None = None
        with self._cond:
            if self._closed or gen != self._generation or self._stopping:
                old = task
            else:
                old = self._pending_score
                self._pending_score = task
                self._cond.notify_all()
        if old is not None:
            old.handle.release()

    # --------------------------------------------------------------- requests
    def request_score(self, text: str, token: int, digest: str) -> bool:
        """Queue a latest-wins sensitivity score request."""
        if self._closed or not self._state.detection_available:
            return False
        handle = self._handle
        if handle is None or not handle.acquire():
            return False
        gen = self._generation
        task = _ScoreTask(
            gen=gen, token=token, digest=digest, text=text, handle=handle
        )
        old: _ScoreTask | None = None
        accepted = False
        with self._cond:
            if (
                self._closed
                or self._stopping
                or gen != self._generation
                or not self._state.detection_available
            ):
                old = task
            else:
                old = self._pending_score
                self._pending_score = task
                accepted = True
                self._cond.notify_all()
        if old is not None:
            old.handle.release()
        return accepted

    def request_explain(self, text: str, token: int) -> bool:
        return self._request_action("explain", text, token)

    def request_redact(self, text: str, token: int) -> bool:
        return self._request_action("redact", text, token)

    def _request_action(self, kind: str, text: str, token: int) -> bool:
        if self._closed:
            return False
        if kind == "explain" and not self._state.explain_available:
            return False
        if kind == "redact" and not self._state.redact_available:
            return False
        handle = self._handle
        if handle is None or not handle.acquire():
            return False
        gen = self._generation
        with self._action_cond:
            epoch = self._action_epoch
            task = _ActionTask(
                gen=gen,
                epoch=epoch,
                token=token,
                kind=kind,
                text=text,
                handle=handle,
            )
            if (
                self._closed
                or self._stopping
                or gen != self._generation
                or not self._state.detection_available
            ):
                rejected = True
            else:
                rejected = False
                self._action_queue.append(task)
                self._action_cond.notify_all()
        if rejected:
            handle.release()
            return False
        return True

    def cancel_actions(self) -> None:
        """Drop queued explanation/redaction work and mark in-flight work stale."""
        tasks: list[_ActionTask]
        with self._action_cond:
            self._action_epoch += 1
            tasks = list(self._action_queue)
            self._action_queue.clear()
        for task in tasks:
            task.handle.release()

    def _clear_action_queue(self) -> None:
        self.cancel_actions()

    # ------------------------------------------------------------------ workers
    def _detection_loop(self) -> None:
        while True:
            load_task: _LoadTask | None = None
            score_task: _ScoreTask | None = None
            with self._cond:
                while (
                    not self._stopping
                    and self._pending_load is None
                    and self._pending_score is None
                ):
                    self._cond.wait()
                if self._stopping:
                    load_task = self._pending_load
                    score_task = self._pending_score
                    self._pending_load = None
                    self._pending_score = None
                elif self._pending_load is not None:
                    load_task = self._pending_load
                    self._pending_load = None
                else:
                    score_task = self._pending_score
                    self._pending_score = None

            if self._stopping:
                if score_task is not None:
                    score_task.handle.release()
                return

            if load_task is not None:
                handle, error = self._build_handle(load_task)
                if self._closed or load_task.gen != self._generation:
                    if handle is not None:
                        handle.retire()
                else:
                    self._handle_loaded.emit(load_task.gen, handle, error)
                continue

            if score_task is None:
                continue

            try:
                if score_task.gen != self._generation:
                    continue
                if score_task.warmup:
                    warmup_text = (
                        DEV_WARMUP_TEXT
                        if score_task.handle.is_dev
                        else REAL_WARMUP_TEXT
                    )
                    try:
                        score_task.handle.detector.score(warmup_text)
                    except Exception as exc:
                        kind, message = classify_exception(exc)
                        self._worker_failure.emit(score_task.gen, kind, message)
                    continue
                try:
                    raw_score = score_task.handle.detector.score(score_task.text)
                    score = float(raw_score)
                except Exception as exc:
                    kind, message = classify_exception(exc)
                    self.score_failed.emit(
                        score_task.token, score_task.digest, kind, message
                    )
                    if kind not in {"too_long", "disabled"}:
                        self._worker_failure.emit(score_task.gen, kind, message)
                else:
                    if score_task.gen == self._generation:
                        self.score_ready.emit(
                            score_task.token, score_task.digest, score
                        )
            finally:
                score_task.handle.release()

    def _action_loop(self) -> None:
        while True:
            task: _ActionTask | None = None
            discarded: list[_ActionTask] = []
            stop = False
            with self._action_cond:
                while not self._stopping and not self._action_queue:
                    self._action_cond.wait()
                if self._stopping:
                    discarded = list(self._action_queue)
                    self._action_queue.clear()
                    stop = True
                else:
                    task = self._action_queue.popleft()
            if discarded:
                for item in discarded:
                    item.handle.release()
            if stop:
                return
            if task is None:
                continue
            try:
                if task.gen != self._generation or task.epoch != self._action_epoch:
                    continue
                if task.kind == "explain":
                    try:
                        result = task.handle.detector.explain(task.text)
                    except Exception as exc:
                        kind, message = classify_exception(exc)
                        if (
                            task.gen == self._generation
                            and task.epoch == self._action_epoch
                        ):
                            self.explain_failed.emit(task.token, kind, message)
                    else:
                        if (
                            task.gen == self._generation
                            and task.epoch == self._action_epoch
                        ):
                            self.explain_ready.emit(task.token, str(result))
                else:
                    try:
                        result = task.handle.detector.redact(task.text)
                    except Exception as exc:
                        kind, message = classify_exception(exc)
                        if (
                            task.gen == self._generation
                            and task.epoch == self._action_epoch
                        ):
                            self.redact_failed.emit(task.token, kind, message)
                    else:
                        if (
                            task.gen == self._generation
                            and task.epoch == self._action_epoch
                        ):
                            self.redact_ready.emit(task.token, str(result))
            finally:
                task.handle.release()

    def _build_handle(
        self, task: _LoadTask
    ) -> tuple[_DetectorHandle | None, str | None]:
        try:
            if task.dev_mode:
                detector, config = build_dev_detector()
                return _DetectorHandle(detector, config, is_dev=True), None
            if not task.config_path:
                return (
                    None,
                    "Cliboaid configuration not found. Choose a Cliboaid TOML config in Settings.",
                )
            path = Path(task.config_path).expanduser()
            if not path.is_file():
                return None, f"Cliboaid configuration file not found: {path}"
            try:
                import cliboaid
            except Exception as exc:
                detail = (
                    "Cliboaid could not be imported. Reinstall Cliboaid and its base "
                    "dependencies (the local PyTorch backend extra is optional)."
                )
                if isinstance(exc, ImportError):
                    missing = getattr(exc, "name", None)
                    if missing:
                        detail = f"{detail} Missing module: {missing}."
                return None, detail
            try:
                config = cliboaid.load_config(path)
                config = _apply_remote_provider(cliboaid, config, task.remote)
                detector = cliboaid.Detector(config)
            except Exception as exc:
                _, message = classify_exception(exc)
                return None, message
            return _DetectorHandle(detector, config, is_dev=False), None
        except Exception as exc:  # pragma: no cover - defensive boundary
            return None, f"Could not initialize Cliboaid ({type(exc).__name__})."

    # ---------------------------------------------------------------- shutdown
    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._cond:
            self._stopping = True
            load_task = self._pending_load
            score_task = self._pending_score
            self._pending_load = None
            self._pending_score = None
            self._cond.notify_all()
        with self._action_cond:
            self._action_epoch += 1
            self._action_cond.notify_all()
        if score_task is not None:
            score_task.handle.release()
        self._clear_action_queue()
        handle, self._handle = self._handle, None
        if handle is not None:
            handle.retire()
            handle.wait_closed(timeout=1.0)
        self._detection_thread.join(timeout=2.0)
        self._action_thread.join(timeout=2.0)
        _ = load_task
