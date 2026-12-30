"""llama.cpp integration: user-provided server for explanation, redaction, and optional decisions."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

from .config import DecisionConfig, LlmConfig
from .errors import BackendError, FeatureDisabledError
from .lifecycle import IdleUnloader

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _strip_thinking(text: str) -> str:
    cleaned = _THINK_RE.sub("", text).strip()
    if cleaned.startswith("<think>"):
        end = cleaned.find("</think>")
        if end != -1:
            cleaned = cleaned[end + len("</think>") :].strip()
    return cleaned


class LlamaServer:
    """Owns either a loopback llama-server child process or an external server URL."""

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
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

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

    def _health_ok(self) -> bool:
        try:
            with self._opener.open(f"{self._base_url}/health", timeout=1.0) as response:
                return 200 <= response.status < 300
        except Exception:  # noqa: BLE001
            return False

    def start(self) -> str:
        if self._base_url is not None:
            return self._base_url
        if self.server_url is not None:
            self._base_url = self.server_url
            return self._base_url

        binary = Path(self.server_binary or "").expanduser()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise BackendError(
                f"llama-server binary not found or not executable: {binary}. "
                "Install llama.cpp and configure server_binary or server_url."
            )
        model = Path(self.model_path or "").expanduser()
        if not model.is_file():
            raise BackendError(f"llama.cpp model file not found: {model}. Configure model_path.")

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
            target=self._read_logs, args=(process.stdout,), name="cliboaid-llama-log", daemon=True
        )
        self._reader.start()

        deadline = time.monotonic() + max(120.0, self.timeout)
        while time.monotonic() < deadline:
            code = process.poll()
            if code is not None:
                tail = self._tail()
                self._process = None
                self._base_url = None
                raise BackendError(
                    f"llama-server exited during startup (code {code})" + (f": {tail}" if tail else "")
                )
            if self._health_ok():
                return self._base_url
            time.sleep(0.2)

        self.stop()
        raise BackendError(
            f"llama-server did not become ready within the startup timeout: {self._tail()}"
        )

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.start()}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise BackendError(
                f"llama-server returned HTTP {exc.code}: {detail}"
                + (f" (server log: {self._tail()})" if self._log else "")
            ) from None
        except urllib.error.URLError as exc:
            raise BackendError(f"Could not reach llama-server: {exc.reason}") from None
        except TimeoutError:
            raise BackendError("llama-server request timed out") from None
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendError(f"Unexpected llama-server chat response: {exc}") from None

    def chat(
        self, system: str, user: str, *, temperature: float, max_tokens: int
    ) -> str:
        payload = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        parsed = self._post_chat(payload)
        try:
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"Unexpected llama-server chat response: {exc}") from None
        result = _strip_thinking(content)
        if not result:
            raise BackendError("llama-server returned an empty response")
        return result

    def binary_probability(self, system: str, user: str) -> float:
        """Ask a one-token Yes/No question and return P(Yes) from token logprobs."""
        payload = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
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
            content = parsed["choices"][0]["logprobs"]["content"]
            if not content:
                raise KeyError("empty logprobs content")
            candidates = content[0].get("top_logprobs") or []
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(
                "llama-server did not return token logprobs for the decision; "
                "check that the configured server/model supports logprobs"
            ) from exc
        yes = 0.0
        no = 0.0
        for item in candidates:
            token = str(item.get("token", "")).strip().lower().lstrip("▁ġ")
            try:
                probability = math.exp(float(item["logprob"]))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if token == "yes":
                yes += probability
            elif token == "no":
                no += probability
        total = yes + no
        if total <= 0:
            raise BackendError(
                "llama-server decision response did not include Yes/No token probabilities; "
                "adjust the prompt so the model answers with one of those tokens"
            )
        return max(0.0, min(1.0, yes / total))

    def stop(self) -> None:
        process, self._process = self._process, None
        self._base_url = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:  # pragma: no cover
                    pass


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
        with self._lock:
            self._lifecycle.cancel()
            try:
                return self._server.chat(
                    system,
                    prefix + content,
                    temperature=self._config.temperature,
                    max_tokens=self._config.max_tokens,
                )
            finally:
                self._lifecycle.release()

    def explain(self, content: str) -> str:
        if not self._config.explain:
            raise FeatureDisabledError("Explanation is disabled in configuration (llm.explain=false)")
        return self._run(
            self._config.prompts.explain_system,
            self._config.prompts.explain_prefix,
            content,
        )

    def redact(self, content: str) -> str:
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
        if context:
            state = (
                prompts.state_prefix
                + prompts.context_prefix
                + context
                + prompts.content_prefix
                + content
            )
        else:
            state = prompts.state_prefix + content
        options = "\n".join(
            prompts.option_line.format(code=code, description=description)
            for code, description in (("Yes", prompts.yes_when), ("No", prompts.no_when))
        )
        return (
            state
            + prompts.question_prefix
            + prompts.question
            + prompts.options_prefix
            + options
            + prompts.chat_answer_prefix
        )

    def score(self, content: str, *, context: str | None = None) -> float:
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
