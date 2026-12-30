"""llama.cpp integration: user-provided server for explanation, redaction, and optional decisions."""

from __future__ import annotations

import http.client
import ipaddress
import json
import math
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

from ._prompt_safety import escape_untrusted_text
from .config import DecisionConfig, LlmConfig
from .errors import (
    BackendError,
    ConfigError,
    DetectorClosedError,
    FeatureDisabledError,
)
from .lifecycle import IdleUnloader

MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP redirects so auth headers cannot cross origins/schemes."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        try:
            fp.close()
        except Exception:  # noqa: BLE001 - best-effort close
            pass
        raise BackendError(
            f"HTTP redirects are not allowed (received HTTP {code} from "
            f"{urllib.parse.urlsplit(req.full_url).hostname or 'endpoint'})"
        )


def _is_loopback_host(hostname: str) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_http_url(
    url: str, *, error_cls: type[Exception] = BackendError, what: str = "URL"
) -> str:
    """Validate an endpoint URL and return the trimmed value.

    Only http/https URLs with a host are accepted, embedded userinfo is
    rejected, and non-loopback hosts must use HTTPS.
    """
    if not isinstance(url, str) or not url.strip():
        raise error_cls(f"{what} must not be empty")
    raw = url.strip()
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise error_cls(f"{what} must not contain whitespace or control characters")
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError as exc:
        raise error_cls(f"Invalid {what}: {exc}") from None
    if parsed.scheme not in {"http", "https"}:
        raise error_cls(f"{what} must use http:// or https://")
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise error_cls(f"{what} must not include userinfo")
    host = parsed.hostname
    if not host:
        raise error_cls(f"{what} must include a hostname")
    try:
        parsed.port
    except ValueError as exc:
        raise error_cls(f"Invalid {what}: {exc}") from None
    if parsed.scheme != "https" and not _is_loopback_host(host):
        raise error_cls(
            f"{what} must use https:// for non-loopback hosts (got {host!r})"
        )
    return raw


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    """Build a urllib opener that rejects redirects and bypasses loopback proxies."""
    host = ""
    try:
        host = urllib.parse.urlsplit(url).hostname or ""
    except ValueError:
        host = ""
    if _is_loopback_host(host):
        # Passing an explicit empty ProxyHandler prevents build_opener() from
        # installing the environment-configured proxy handler.
        return urllib.request.build_opener(
            _NoRedirectHandler(), urllib.request.ProxyHandler({})
        )
    return urllib.request.build_opener(_NoRedirectHandler())


def _read_bounded(response: Any, max_bytes: int, *, what: str) -> bytes:
    """Read a response body up to ``max_bytes`` or raise BackendError."""
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            remaining = max_bytes - total + 1
            chunk = response.read(min(64 * 1024, remaining))
            if not chunk:
                break
            if not isinstance(chunk, (bytes, bytearray)):
                raise BackendError(f"Could not read {what}: unexpected non-byte response")
            chunks.append(bytes(chunk))
            total += len(chunk)
            if total > max_bytes:
                raise BackendError(
                    f"{what} exceeded maximum size of {max_bytes} bytes"
                )
    except BackendError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize transport/read errors
        raise BackendError(f"Could not read {what}: {exc}") from None
    return b"".join(chunks)


def _read_error_body(
    response: Any, *, max_bytes: int | None = None, max_chars: int = 400
) -> str:
    """Read and normalize a bounded error response body, never raising."""
    if max_bytes is None:
        max_bytes = MAX_ERROR_BODY_BYTES
    try:
        data = response.read(max_bytes)
    except Exception:  # noqa: BLE001 - error detail is best-effort
        data = b""
    finally:
        try:
            response.close()
        except Exception:  # noqa: BLE001 - best-effort close
            pass
    if isinstance(data, str):
        text = data[:max_bytes]
    elif isinstance(data, (bytes, bytearray)):
        text = bytes(data[:max_bytes]).decode("utf-8", errors="replace")
    else:
        text = ""
    return " ".join(text.split())[:max_chars]


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant {value}")


def _parse_json_object(body: bytes, *, label: str) -> dict[str, Any]:
    try:
        parsed = json.loads(
            body.decode("utf-8"), parse_constant=_reject_json_constant
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise BackendError(f"Unexpected {label} response: {exc}") from None
    if not isinstance(parsed, dict):
        raise BackendError(f"Unexpected {label} response: not a JSON object")
    return parsed


def _prompt_tokens_from_usage(parsed: dict[str, Any]) -> int:
    usage = parsed.get("usage")
    if not isinstance(usage, dict):
        return 0
    raw = usage.get("prompt_tokens")
    if isinstance(raw, bool):
        return 0
    try:
        tokens = int(raw or 0)
    except (TypeError, ValueError, OverflowError):
        return 0
    return tokens if tokens > 0 else 0


_THINK_TAGS = (
    ("<think>", "</think>"),
    ("<thinking>", "</thinking>"),
    ("<reasoning>", "</reasoning>"),
    ("<thought>", "</thought>"),
)
_THINK_BLOCK_RES = tuple(
    re.compile(
        re.escape(open_tag) + r".*?" + re.escape(close_tag) + r"\s*",
        re.IGNORECASE | re.DOTALL,
    )
    for open_tag, close_tag in _THINK_TAGS
)
_ORPHAN_CLOSE_RE = re.compile(
    "|".join(re.escape(close_tag) for _, close_tag in _THINK_TAGS),
    re.IGNORECASE,
)
_OPEN_THINK_RE = re.compile(
    "^(" + "|".join(re.escape(open_tag) for open_tag, _ in _THINK_TAGS) + ")",
    re.IGNORECASE,
)
_GPTOSS_ANALYSIS_RE = re.compile(
    r"<\|channel\|>analysis<\|message\|>.*?(?=<\|end\|>|<\|channel\|>|$)",
    re.IGNORECASE | re.DOTALL,
)
_GPTOSS_FINAL_RE = re.compile(
    r"<\|channel\|>final<\|message\|>", re.IGNORECASE
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _looks_like_bind_failure(log_text: str) -> bool:
    lower = log_text.lower()
    if any(
        marker in lower
        for marker in (
            "failed to bind",
            "could not bind",
            "couldn't bind",
            "unable to bind",
            "address already in use",
            "eaddrinuse",
            "port is already in use",
        )
    ):
        return True
    return "bind" in lower and any(
        word in lower for word in ("failed", "in use", "error")
    )


def _strip_thinking(text: str) -> str:
    """Remove model reasoning so only the final answer is returned.

    Handles complete ``/`<reasoning>`/`<thinking>`/`<thought>` blocks, stray
    closing tags left when a chat template pre-fills the opening tag (or the
    model reasons in plain text), truncated unclosed reasoning, and gpt-oss
    analysis/final channel markers.
    """
    if not isinstance(text, str):
        return ""
    cleaned = text
    for pattern in _THINK_BLOCK_RES:
        cleaned = pattern.sub("", cleaned)
    cleaned = _GPTOSS_ANALYSIS_RE.sub("", cleaned)
    final_matches = list(_GPTOSS_FINAL_RE.finditer(cleaned))
    if final_matches:
        cleaned = cleaned[final_matches[-1].end() :]
    # If an opening tag was pre-filled in the prompt, or the model emitted
    # reasoning in plain text, only a closing tag may remain. Keep the final
    # answer after the last closing tag.
    close_matches = list(_ORPHAN_CLOSE_RE.finditer(cleaned))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]
    cleaned = cleaned.strip()
    # Unclosed reasoning with no final answer: return empty rather than leak it.
    # Only a leading unclosed opening tag is treated as truncated reasoning;
    # a literal marker mentioned later in an otherwise normal answer is data,
    # not reasoning. Likewise, orphan closing tags above are stripped as the
    # template-prefill delimiter, so a closing-tag mention mid-sentence is
    # inherently ambiguous with reasoning delimiters.
    if _OPEN_THINK_RE.match(cleaned):
        return ""
    if cleaned.startswith(("<|channel|>", "<|end|>", "<|start|>")):
        # Remove leftover control markers if any remain around the answer.
        cleaned = re.sub(
            r"<\|(?:start|end|channel|message)\|>[^\n]*?<\|message\|>",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if _OPEN_THINK_RE.match(cleaned):
            return ""
    return cleaned


class LlamaServer:
    """Owns either a loopback llama-server child process or an external server URL."""

    _MAX_START_ATTEMPTS = 3

    def __init__(
        self,
        *,
        server_binary: str | None,
        server_url: str | None,
        model_path: str | None,
        context_size: int,
        gpu_layers: int,
        timeout: float,
    ) -> None:
        if server_url is not None:
            server_url = _validate_http_url(
                server_url, error_cls=ConfigError, what="llama.cpp server_url"
            ).rstrip("/")
        self.server_binary = server_binary
        self.server_url = server_url
        self.model_path = model_path
        self.context_size = context_size
        self.gpu_layers = gpu_layers
        self.timeout = timeout
        self._process: subprocess.Popen[str] | None = None
        self._base_url: str | None = None
        self._log: deque[str] = deque(maxlen=40)
        self._reader: threading.Thread | None = None
        self._opener = _build_opener(self.server_url or "http://127.0.0.1")

    @property
    def base_url(self) -> str:
        if self._base_url is None:
            raise BackendError("llama.cpp server is not running")
        return self._base_url

    def _tail(self) -> str:
        if not self._log:
            return ""
        return " | ".join(self._log)[-600:]

    def _read_logs(self, stream: Any) -> None:
        try:
            for line in stream:
                text = line.rstrip("\r\n")
                if text:
                    self._log.append(text[:400])
        except Exception:  # noqa: BLE001 - log reader is best effort
            pass

    def _drain_reader(self, timeout: float = 0.2) -> None:
        reader = self._reader
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=timeout)
        self._reader = None

    def _discard_process(self) -> None:
        process = self._process
        self._process = None
        self._base_url = None
        if process is None:
            return
        if process.poll() is not None:
            try:
                process.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._drain_reader()

    def _discard_if_exited(self) -> None:
        if self._process is not None and self._process.poll() is not None:
            self._discard_process()

    def _health_ok(self) -> bool:
        if self._process is not None and self._process.poll() is not None:
            return False
        if self._base_url is None:
            return False
        try:
            with self._opener.open(f"{self._base_url}/health", timeout=1.0) as response:
                return 200 <= response.status < 300
        except Exception:  # noqa: BLE001
            return False

    def start(self) -> str:
        if self.server_url is not None:
            self._base_url = _validate_http_url(
                self.server_url, error_cls=BackendError, what="llama.cpp server_url"
            ).rstrip("/")
            return self._base_url
        if self._process is not None:
            code = self._process.poll()
            if code is None and self._base_url is not None:
                return self._base_url
            if code is not None:
                # Crashed/exited managed server: reap and restart below.
                self._discard_process()
            else:
                # Process is alive but has no active endpoint (for example a
                # previous stop() failed); terminate it before starting over.
                self.stop()
        self._start_managed()
        if self._base_url is None:  # pragma: no cover - defensive
            raise BackendError("llama-server failed to start")
        return self._base_url

    def _handle_startup_exit(
        self, process: subprocess.Popen[str], code: int, attempt: int
    ) -> bool:
        self._drain_reader()
        tail = self._tail()
        self._process = None
        self._base_url = None
        try:
            process.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if attempt < self._MAX_START_ATTEMPTS and _looks_like_bind_failure(tail):
            return True
        raise BackendError(
            f"llama-server exited during startup (code {code})"
            + (f": {tail}" if tail else "")
        )

    def _start_managed(self) -> None:
        binary = Path(self.server_binary or "").expanduser()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise BackendError(
                f"llama-server binary not found or not executable: {binary}. "
                "Install llama.cpp and configure server_binary or server_url."
            )
        model = Path(self.model_path or "").expanduser()
        if not model.is_file():
            raise BackendError(f"llama.cpp model file not found: {model}. Configure model_path.")

        for attempt in range(1, self._MAX_START_ATTEMPTS + 1):
            port = _free_port()
            command = [
                str(binary),
                "--model",
                str(model),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--ctx-size",
                str(self.context_size),
                "--n-gpu-layers",
                str(self.gpu_layers),
            ]
            self._log.clear()
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(binary.parent),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    bufsize=1,
                )
            except OSError as exc:
                raise BackendError(f"Could not start llama-server: {exc}") from exc
            self._process = process
            self._base_url = f"http://127.0.0.1:{port}"
            self._reader = threading.Thread(
                target=self._read_logs,
                args=(process.stdout,),
                name="cliboaid-llama-log",
                daemon=True,
            )
            self._reader.start()

            deadline = time.monotonic() + max(120.0, self.timeout)
            while time.monotonic() < deadline:
                code = process.poll()
                if code is not None:
                    if self._handle_startup_exit(process, code, attempt):
                        break
                if self._health_ok():
                    code = process.poll()
                    if code is not None:
                        if self._handle_startup_exit(process, code, attempt):
                            break
                    return
                time.sleep(0.2)
            else:
                tail = self._tail()
                try:
                    self.stop()
                except BackendError:
                    pass
                raise BackendError(
                    f"llama-server did not become ready within the startup timeout: {tail}"
                )

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        base_url = self.start()
        url = _validate_http_url(
            f"{base_url}/v1/chat/completions",
            error_cls=BackendError,
            what="llama.cpp endpoint URL",
        )
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                body = _read_bounded(
                    response, MAX_RESPONSE_BYTES, what="llama-server response"
                )
        except urllib.error.HTTPError as exc:
            detail = _read_error_body(exc, max_chars=400)
            raise BackendError(
                f"llama-server returned HTTP {exc.code}: {detail}"
                + (f" (server log: {self._tail()})" if self._log else "")
            ) from None
        except urllib.error.URLError as exc:
            self._discard_if_exited()
            raise BackendError(f"Could not reach llama-server: {exc.reason}") from None
        except TimeoutError:
            self._discard_if_exited()
            raise BackendError("llama-server request timed out") from None
        except (ValueError, http.client.HTTPException) as exc:
            self._discard_if_exited()
            raise BackendError(f"llama-server request failed: {exc}") from None
        return _parse_json_object(body, label="llama-server chat")

    def chat(
        self, system: str, user: str, *, temperature: float, max_tokens: int
    ) -> str:
        if not isinstance(system, str) or not isinstance(user, str):
            raise TypeError("system and user must be strings")
        safe_user = escape_untrusted_text(user)
        budget = max_tokens
        attempts = 0
        while True:
            payload = {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": safe_user},
                ],
                "temperature": temperature,
                "max_tokens": budget,
                "stream": False,
                # Keep thinking enabled so reasoning-aware llama-server
                # builds place reasoning in message.reasoning_content instead
                # of mixing plain-text chain-of-thought into message.content
                # (which happens when the template pre-fills <think></think>).
                # Servers that do not extract reasoning are handled by
                # _strip_thinking() below.
                "chat_template_kwargs": {"enable_thinking": True},
            }
            parsed = self._post_chat(payload)
            if not isinstance(parsed, dict):
                raise BackendError(
                    "Unexpected llama-server chat response: not a JSON object"
                )
            choices = parsed.get("choices")
            if not isinstance(choices, list) or not choices:
                raise BackendError(
                    "Unexpected llama-server chat response: missing choices"
                )
            choice = choices[0]
            if not isinstance(choice, dict):
                raise BackendError(
                    "Unexpected llama-server chat response: choice is not an object"
                )
            message = choice.get("message")
            if not isinstance(message, dict):
                raise BackendError(
                    "Unexpected llama-server chat response: message is not an object"
                )
            content = message.get("content")
            finish_reason = choice.get("finish_reason")
            if finish_reason is not None and not isinstance(finish_reason, str):
                raise BackendError(
                    "Unexpected llama-server chat response: finish_reason is not a string"
                )
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise BackendError(
                    "Unexpected llama-server chat response: content is not text"
                )
            result = _strip_thinking(content)
            if finish_reason == "length":
                if attempts >= 2:
                    raise BackendError(
                        "llama-server response was truncated at the token limit; "
                        "increase llm.max_tokens or shorten the input/prompts"
                    )
                prompt_tokens = _prompt_tokens_from_usage(parsed)
                context_limit = max(int(self.context_size or 0), 0)
                room = (
                    context_limit - prompt_tokens - 32
                    if context_limit and prompt_tokens
                    else 0
                )
                new_budget = budget * 2
                if room > 0:
                    new_budget = min(new_budget, room)
                if new_budget <= budget:
                    raise BackendError(
                        "llama-server response was truncated at the token limit; "
                        "increase llm.max_tokens or the server context size"
                    )
                budget = new_budget
                attempts += 1
                continue
            if not result:
                raise BackendError("llama-server returned an empty response")
            return result

    def binary_probability(self, system: str, user: str) -> float:
        """Ask a one-token Yes/No question and return P(Yes) from token logprobs."""
        if not isinstance(system, str) or not isinstance(user, str):
            raise TypeError("system and user must be strings")
        payload = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": escape_untrusted_text(user)},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        parsed = self._post_chat(payload)
        try:
            if not isinstance(parsed, dict):
                raise TypeError("response is not an object")
            choices = parsed.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("missing choices")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise TypeError("choice is not an object")
            logprobs = choice.get("logprobs")
            if not isinstance(logprobs, dict):
                raise TypeError("logprobs is not an object")
            content = logprobs.get("content")
            if not isinstance(content, list) or not content:
                raise ValueError("missing logprobs content")
            first = content[0]
            if not isinstance(first, dict):
                raise TypeError("logprobs entry is not an object")
            candidates = first.get("top_logprobs")
            if candidates is None:
                candidates = []
            if not isinstance(candidates, list):
                raise TypeError("top_logprobs is not a list")
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise BackendError(
                "llama-server did not return token logprobs for the decision; "
                "check that the configured server/model supports logprobs"
            ) from exc
        yes = 0.0
        no = 0.0
        for item in candidates:
            if not isinstance(item, dict):
                raise BackendError(
                    "Unexpected llama-server decision logprobs: entry is not an object"
                )
            token = item.get("token", "")
            if not isinstance(token, str):
                token = str(token)
            token = token.strip().lower().lstrip("▁ġ").strip()
            if token not in {"yes", "no"}:
                continue
            raw_logprob = item.get("logprob")
            if isinstance(raw_logprob, bool) or not isinstance(raw_logprob, (int, float)):
                raise BackendError(
                    "Unexpected llama-server decision logprobs: invalid logprob"
                )
            logprob = float(raw_logprob)
            if not math.isfinite(logprob):
                raise BackendError(
                    "Unexpected llama-server decision logprobs: non-finite logprob"
                )
            try:
                probability = math.exp(logprob)
            except OverflowError:
                continue
            if not math.isfinite(probability):
                continue
            if token == "yes":
                yes += probability
            else:
                no += probability
        total = yes + no
        if not math.isfinite(total) or total <= 0:
            raise BackendError(
                "llama-server decision response did not include Yes/No token probabilities; "
                "adjust the prompt so the model answers with one of those tokens"
            )
        score = yes / total
        if not math.isfinite(score):
            raise BackendError(
                "llama-server decision response produced a non-finite probability"
            )
        return max(0.0, min(1.0, score))

    def stop(self) -> None:
        process = self._process
        self._base_url = None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        raise BackendError(
                            "llama-server did not exit after terminate/kill"
                        ) from None
            else:
                try:
                    process.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        except BackendError:
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            raise BackendError(f"Could not stop llama-server: {exc}") from None
        self._process = None
        self._drain_reader(timeout=0.2)


def _raise_if_closed(lifecycle: IdleUnloader) -> None:
    if lifecycle.closed:
        raise DetectorClosedError("The detector component is closed and cannot be reused")


class LlamaCppLlm:
    """Lazy LLM component backed by llama-server, with independent idle unloading."""

    def __init__(self, config: LlmConfig) -> None:
        self._config = config
        self._lock = threading.RLock()
        self._server = LlamaServer(
            server_binary=config.server_binary,
            server_url=config.server_url,
            model_path=config.model_path,
            context_size=config.context_size,
            gpu_layers=config.gpu_layers,
            timeout=config.timeout,
        )
        self._lifecycle = IdleUnloader(
            lock=self._lock,
            unload=self._server.stop,
            keep_alive=config.keep_alive,
            idle_timeout=config.idle_timeout,
        )

    def _run(self, system: str, prefix: str, content: str) -> str:
        _raise_if_closed(self._lifecycle)
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        safe_content = escape_untrusted_text(content)
        with self._lock:
            self._lifecycle.cancel()
            try:
                return self._server.chat(
                    system,
                    prefix + safe_content,
                    temperature=self._config.temperature,
                    max_tokens=self._config.max_tokens,
                )
            finally:
                self._lifecycle.release()

    def explain(self, content: str) -> str:
        _raise_if_closed(self._lifecycle)
        if not self._config.explain:
            raise FeatureDisabledError("Explanation is disabled in configuration (llm.explain=false)")
        return self._run(
            self._config.prompts.explain_system,
            self._config.prompts.explain_prefix,
            content,
        )

    def redact(self, content: str) -> str:
        _raise_if_closed(self._lifecycle)
        if not self._config.redact:
            raise FeatureDisabledError("Redaction is disabled in configuration (llm.redact=false)")
        return self._run(
            self._config.prompts.redact_system,
            self._config.prompts.redact_prefix,
            content,
        )

    def close(self) -> None:
        with self._lock:
            self._lifecycle.close()


class LlamaCppDecisionModel:
    """Generic llama.cpp decision scorer using a user-provided server and model.

    Uses one-token Yes/No chat completion logprobs; no model-specific llama.cpp
    patches or decision endpoints are required. Confidence is the normalized
    probability mass of Yes versus No among the returned top tokens.
    """

    def __init__(self, config: DecisionConfig) -> None:
        self._config = config
        self._lock = threading.RLock()
        self._server = LlamaServer(
            server_binary=config.server_binary,
            server_url=config.server_url,
            model_path=config.model_path,
            context_size=config.context_size,
            gpu_layers=config.gpu_layers,
            timeout=config.timeout,
        )
        self._lifecycle = IdleUnloader(
            lock=self._lock,
            unload=self._server.stop,
            keep_alive=config.keep_alive,
            idle_timeout=config.idle_timeout,
        )

    def _build_user_prompt(self, content: str, context: str | None) -> str:
        prompts = self._config.prompts
        safe_content = escape_untrusted_text(content)
        safe_context = escape_untrusted_text(context) if context else ""
        if context:
            state = (
                prompts.state_prefix
                + prompts.context_prefix
                + safe_context
                + prompts.content_prefix
                + safe_content
            )
        else:
            state = prompts.state_prefix + safe_content
        options = "\n".join(
            prompts.option_line.format(
                code=code, description=escape_untrusted_text(description)
            )
            for code, description in (("Yes", prompts.yes_when), ("No", prompts.no_when))
        )
        return (
            state
            + prompts.question_prefix
            + escape_untrusted_text(prompts.question)
            + prompts.options_prefix
            + options
            + prompts.chat_answer_prefix
        )

    def score(self, content: str, *, context: str | None = None) -> float:
        _raise_if_closed(self._lifecycle)
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if context is not None and not isinstance(context, str):
            raise TypeError("context must be a string or None")
        if not content.strip():
            return 0.0
        user = self._build_user_prompt(content, context)
        with self._lock:
            self._lifecycle.cancel()
            try:
                return self._server.binary_probability(self._config.prompts.chat_system, user)
            finally:
                self._lifecycle.release()

    def close(self) -> None:
        with self._lock:
            self._lifecycle.close()
