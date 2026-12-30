# Architecture

Cliboaid is a small local-first library with two independently replaceable
components and a thin facade.

```
                       +--------------------------------------------------+
  text / context ----> | Detector.detect / score                          | ---> raw score [0,1]
                       |  decision component                              |      (threshold applied
                       |  PplxDecisionModel (BF16/INT8)                   |      in Detector only)
                       |  LlamaCppDecisionModel (loopback llama-server)   |
                       |  OpenAICompatibleDecisionModel (remote chat)     |
                       |  OpenRouterDecisionsDecisionModel (remote noul)  |
                       +--------------------------------------------------+
                                      |
  Detector.explain / redact / analyze |  (explicit; never called by detect/score)
                                      v
                       +--------------------------------------------------+
                       | Optional LLM component                           |
                       |  LlamaCppLlm (loopback llama-server HTTP)        |
                       |  OpenAICompatibleLlm (remote Chat Completions)   |
                       +--------------------------------------------------+
```

## Components

- **Decision component** (`decision.py`, `_pplx_engine.py`, `llama_cpp.py`,
  `openai_compatible.py`)
  - Returns one threshold-independent sensitivity score in `[0, 1]`.
  - The base package has no third-party dependencies: the PyTorch engine
    (torch/transformers/safetensors) is imported lazily only when a local
    `pytorch` backend is scored. Without the optional `pytorch` extra this
    raises `MissingDependencyError` with install instructions; remote and
    `llama_cpp` backends never import those modules.
  - `PplxDecisionModel` lazily loads the BF16 SafeTensors checkpoint
    (`pplx-decider-flash-v1.3`) through a minimal, text-only adaptation of
    Perplexity's protocol v4 `noul` path. Architecture dimensions and protocol
    fields are read from the checkpoint's `config.json`,
    `decision_config.json`, and `joint_config.json`.
  - `LlamaCppDecisionModel` is an optional generic backend for a user-provided
    `llama-server` and model. It uses one-token Yes/No chat logprobs and makes
    no model-specific assumptions or patches.
  - `OpenAICompatibleDecisionModel` is an optional remote/provider backend for
    OpenAI-compatible Chat Completions endpoints (OpenRouter, OpenCode Go/Zen,
    etc.). It prefers Yes/No token logprobs and falls back to a binary plain
    Yes/No answer.
  - `OpenRouterDecisionsDecisionModel` calls OpenRouter's typed Decisions API
    (`POST /decisions`, `noul` question from `question` + `yes_when`/`no_when`
    criteria) for specialized decision models such as `typesafe/jev-1.14` and
    `cloudflare/clef-flash`; refusals/missing answers fail closed.
- **Optional LLM component** (`llama_cpp.py`, `openai_compatible.py`)
  - Explanation and redaction are separate plain-text chat completion calls.
  - `llama_cpp` accepts a user-provided `server_binary` (spawned on a loopback
    port) or `server_url` (user-managed server).
  - `openai_compatible` calls a remote base URL + model using `api_key` or
    `api_key_env`, with optional `reasoning_effort` (OpenRouter `reasoning.effort`
    + `exclude`, or `reasoning_effort` for other OpenAI-compatible endpoints);
    provider reasoning fields are ignored and inline thinking tags are stripped.
    Truncated explanation/redaction responses (`finish_reason="length"`) are
    retried up to twice with a doubled token budget bounded by `context_size`
    when the response reports prompt-token usage; decision calls do not use
    truncation retries. Managed `llama-server` startup waits up to
    `max(120, timeout)` seconds; HTTP requests use `timeout`.
    Guard's Settings GUI fetches model catalogs live from `/models`, includes
    OpenRouter Decisions models via `?output_modalities=decisions`, and derives
    per-model reasoning-effort choices from API metadata. Guard-managed remote
    detection uses `openrouter_decisions` only with the OpenRouter preset;
    OpenCode and Custom presets use the `openai_compatible` chat-completions
    Yes/No fallback.
- **Facade** (`api.py`)
  - `Detector.score()` / `detect()` invoke only the decision component.
  - `Detector.explain()` / `redact()` are explicit LLM requests.
  - `Detector.analyze()` combines detection with enabled LLM operations only
    when the policy threshold marks the content sensitive.
- **Policy** (`threshold` in config) is applied in the facade, keeping the
  decision component's score independent from application thresholds.

## Configuration and prompts

TOML is parsed with the standard library (`tomllib`). Every literal prompt
piece is configurable: decision system/state/context/content/question/options
prefixes, option template, sensitivity question, `yes_when`/`no_when`
descriptions, generative chat system/answer instruction, and LLM
system/prefix prompts. Defaults match the official pplx-decider protocol and
produce the default sensitivity question. Validation rejects unknown keys,
wrong types, non-finite numbers, empty required prompts, `option_line` values
other than literal `{code}`/`{description}` placeholders, malformed or
credential-bearing URLs, non-loopback plain HTTP, mutually exclusive
`api_key`/`api_key_env` or `server_binary`/`server_url`, and backend-incompatible
fields. `max_length` is bounded to `[32, 262144]` and enforced by the PyTorch
decision backend; `llama_cpp`/remote decision backends rely on server/provider
limits. `api_key` fields are excluded from dataclass reprs.

## Lifecycle

Both components load lazily and share an `IdleUnloader` helper:

- `keep_alive = true` with `idle_timeout` keeps the model loaded until the
  timeout after the last use, then unloads it.
- `keep_alive = false` or `idle_timeout = 0` unloads immediately after each
  operation.
- PyTorch unload drops references, runs `gc.collect()`, clears CUDA/MPS caches,
  and retries failed engine closes on later unload/close attempts.
- Managed `llama-server` unload terminates the child process; the next request
  respawns it (crashed managed servers are detected and restarted). External
  `server_url` servers are never stopped by Cliboaid.
- `Detector.close()` and context management cancel timers and mark the
  detector/backends terminal: later inference calls raise `DetectorClosedError`.
  Both components are closed even if one close raises, and subsequent
  `close()` calls retry only components whose cleanup has not yet completed.
  `IdleUnloader.release()` cancels any previous timer and guards unload callback
  exceptions; `close()` propagates cleanup failures for retry.

## Quantization

The PyTorch decision backend loads the original BF16 SafeTensors directory and,
when `quantization = "int8"`, passes a `BitsAndBytesConfig(load_in_8bit=True)`
and device map to the Qwen3.5 backbone loader. The readout head stays in base
precision. No quantized model files are written or required.

## Safety and privacy

- By default no network access occurs during detection, explanation, or
  redaction; local PyTorch and managed `llama-server` run locally (managed
  `llama-server` binds to `127.0.0.1`). Network access happens only when an
  explicit remote backend is configured (`openai_compatible`,
  `openrouter_decisions`, or an external non-loopback `server_url` for
  `llama_cpp`). Cliboaid Guard blocks non-loopback endpoints until the matching
  Privacy opt-in is explicitly checked; configuring a remote provider in Guard
  does not enable consent automatically.
- The library runtime does not import Python code from the downloaded
  checkpoint; only local tokenizer/config/SafeTensors files are read, loaders
  require exact SafeTensors weights and pass `use_safetensors=True`,
  `trust_remote_code=False`, and `local_files_only=True`, and checkpoint
  metadata/dimensions are validated and bounded before allocation. HTTP clients
  reject redirects, bound response/error bodies, validate URLs, bypass
  environment proxies for loopback hosts, and escape model special tokens in
  untrusted prompt content. The optional reference-parity verification
  script verifies the snapshot's `release-manifest.json` and required files
  before loading Perplexity's reference source from the snapshot for comparison
  only (without mutating `sys.path`); it compares Cliboaid via the public
  `Detector` API and exits nonzero when the max absolute difference exceeds
  `--tolerance`.
- Model weights are not distributed with the package; `scripts/download_model.py`
  requires an explicit pinned commit SHA (`--revision`), rejects a symlink
  manifest and escaped manifest paths, validates the manifest schema/repo_id,
  and verifies required files including `LICENSE`/`NOTICE` (optional files only
  with `--verify-all`).
- Long inputs raise `InputTooLongError` rather than being silently truncated
  when using the PyTorch decision backend; `llama_cpp` and remote decision
  backends rely on their server/provider token limits.

## Future extension points

- **Locate spans:** the checkpoint ships a native `locate-span/` adapter for
  verbatim span extraction. It is not exposed yet; future work can use it for
  sensitive-span extraction and LLM-free redaction.
- **Remote/other backends:** `DecisionModel` and `LlmComponent` are protocols;
  the `openai_compatible` implementation satisfies the same interfaces without
  changing the facade, and other remote providers can be added the same way.
- **Multimodal input:** the pplx checkpoint supports images, but Cliboaid's
  public API is currently text-only.
