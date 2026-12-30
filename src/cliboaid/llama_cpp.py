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
        budget = max_tokens
        attempts = 0
        while True:
            payload = {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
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
            try:
                choice = parsed["choices"][0]
                message = choice["message"]
                content = message["content"]
                finish_reason = choice.get("finish_reason")
            except (KeyError, IndexError, TypeError) as exc:
                raise BackendError(
                    f"Unexpected llama-server chat response: {exc}"
                ) from None
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise BackendError("Unexpected llama-server chat response: content is not text")
            result = _strip_thinking(content)
            if finish_reason == "length":
                if attempts >= 2:
                    raise BackendError(
                        "llama-server response was truncated at the token limit; "
                        "increase llm.max_tokens or shorten the input/prompts"
                    )
                prompt_tokens = 0
                try:
                    prompt_tokens = int(
                        (parsed.get("usage") or {}).get("prompt_tokens") or 0
                    )
                except (TypeError, ValueError):
                    prompt_tokens = 0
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
