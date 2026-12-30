# Cliboaid

Local-first, context-aware sensitive information detection, explanation, and redaction.

Cliboaid is a Python library built around two independent components:

1. **Decision component (required):** returns a threshold-independent
   sensitivity score in `[0, 1]` using one of: the local
   `pplx-decider-flash-v1.3` model (optional `pytorch` extra + downloaded
   model files), a user-provided `llama.cpp` server/model, or a remote
   OpenAI-compatible/OpenRouter provider (no local model dependencies).
2. **Optional LLM component:** explanation and redaction through a user-provided
   local `llama.cpp` installation + GGUF model, or a remote OpenAI-compatible
   provider.

Detection never invokes the LLM. Explanation and redaction are explicit,
independently configurable operations. The library has no REST API or server of
its own; when configured to use `llama.cpp`, it starts a loopback-only
`llama-server` subprocess (or connects to one you already run).

## Repository layout

This repository contains the Cliboaid library at the root and the
[Cliboaid Guard](apps/cliboaid-guard/README.md) Linux desktop clipboard assistant
under [`apps/cliboaid-guard/`](apps/cliboaid-guard/). The application is an
independent package that depends on Cliboaid only through its public Python API:

- **Library package:** root [`pyproject.toml`](pyproject.toml) (`cliboaid`).
- **Application package:** [`apps/cliboaid-guard/pyproject.toml`](apps/cliboaid-guard/pyproject.toml)
  (`cliboaid-guard`).

Cliboaid Guard adds a system-tray clipboard monitor, desktop notifications, and
optional explanation/redaction preview flows. See its
[README](apps/cliboaid-guard/README.md) for requirements, configuration, and the
explicit `--dev-mode` workflow.

## Quick start: library + desktop app

From a source checkout, install the library and the application into a shared
virtual environment, then start the tray app:

```bash
# On a fresh checkout, create the default .venv first (or pass --create-venv):
python3 -m venv .venv
./install.sh --gui            # optional local setup GUI (configure before installing)
./install.sh                  # minimal runtime install (no local model deps)
./install.sh --library-extras pytorch   # optional: local PyTorch model deps
./cliboaid-guard              # start Cliboaid Guard (normal AI mode)
./cliboaid-guard --dev-mode   # try the workflow without models
```

The installer uses the virtual environment configured in `.cliboaid-env.toml`
(default: `.venv` at the repository root) and does not create it unless
`create_venv = true` / `--create-venv` is set explicitly (for a fresh checkout,
either create `.venv` first or run `./install.sh --create-venv`). It is **minimal**:
the Cliboaid base package uses only the Python standard library and Cliboaid
Guard installs its desktop dependencies; no `torch`, `transformers`,
`safetensors`, test tools, or model files are installed or downloaded. Remote
providers, user-provided `llama.cpp`, and `--dev-mode` work without those
extras. If you want the local PyTorch decision backend, opt in explicitly with
`./install.sh --library-extras pytorch` (and optionally `--cpu`) and download
the model files separately (see [Model setup](#model-setup)). In normal mode,
missing/invalid Cliboaid config or import errors show an unavailable status
immediately; model load failures surface during preload (when enabled) or on
the first score, after which the app shows unavailable status. `--dev-mode` is
an explicit simulation for trying the UI. Guard logs safe lifecycle metadata
and error messages (never clipboard content or API keys) to stderr and a
private rotating file at `$XDG_STATE_HOME/cliboaid-guard/guard.log` (default
`~/.local/state/cliboaid-guard/guard.log`, mode 0600 in a 0700 directory);
Settings displays the active log path.

On a successful package install, if `~/.config/cliboaid/cliboaid.toml` (or
`$XDG_CONFIG_HOME/cliboaid/cliboaid.toml` when `XDG_CONFIG_HOME` is set) does
not exist, the installer copies [`examples/cliboaid.toml`](examples/cliboaid.toml)
there as the default Cliboaid configuration. An existing Cliboaid config is
never overwritten. The seeded file is the portable repository example with
placeholder model paths; review its backend and replace `/path/to/...` values
with paths on your machine before relying on local models. Only a package
install seeds it: `--show-config` and `--save --show-config` skip installation
and do not create it, while `--save` alone still installs (and therefore seeds
it).

### Setup GUI

`./install.sh --gui` (or `./setup-gui`) starts a local-only setup page in your
browser using only the system Python standard library, so it works before any
venv or package is installed. The printed launch URL carries a one-time secret
token in its URL fragment; open the URL exactly as printed (the page removes it
from the address bar and keeps it in session storage) and do not share it. All
setup API requests require that token plus Host/Origin validation, and the page
binds to `127.0.0.1` only. It lets you configure everything — venv path, base
Python, package extras, optional test tools, editable mode, `--no-deps`, CPU
PyTorch, pip arguments, desktop entry, and which components to install — then
check venv/package status (candidate venv probes run in isolated mode and read
installed versions statically, without executing site/`.pth` hooks), save
`.cliboaid-env.toml` without installing, or run installation with live logs.
Nothing is installed until you click **Save & Install**. The page stops when
you click **Quit setup**, press Ctrl+C, or the process receives SIGTERM/SIGHUP
(stopping any running installer child process group as well). Installer-only
flags must be passed to `./install.sh` without `--gui` (configure those values
in the GUI or config file); the setup GUI accepts `--config`, `--port`, and
`--no-browser`. The helper requires Python 3.12+ on the host system (aligned
with the package requirement).

### Use your own venv and configuration

The installer never deletes or recreates an existing virtual environment, and
pip leaves already-satisfied packages alone. Configure and inspect the resolved
setup with:

```bash
./install.sh --show-config                              # show settings + venv/package status
./install.sh --venv ~/.venvs/cliboaid                   # install into an existing venv
./install.sh --venv ~/.venvs/cliboaid --create-venv     # create a missing venv explicitly
./install.sh --venv ~/.venvs/cliboaid --save            # save that venv and install
./install.sh --venv ~/.venvs/cliboaid --save --show-config  # save/show without installing
./cliboaid-guard                                        # launcher uses the configured venv
```

Settings live in `.cliboaid-env.toml` at the repository root (ignored by git;
see [`examples/cliboaid-guard-env.toml`](examples/cliboaid-guard-env.toml)).
Precedence is: CLI flags > environment variables > config file > defaults.
Useful options include:

- `--with-tests` — add the `dev` extra to both packages so both test suites run.
- `--library-extras LIST`, `--guard-extras LIST` — choose package extras
  (`none` clears them). The default is `none`; add `pytorch` only for the
  optional local PyTorch decision backend (`pytorch,quantization` for int8).
- `--pip-args "ARGS"` — pass options such as an index URL or constraints file
  to every pip install.
- `--no-deps` — pass `--no-deps` to the local package installs (editable or
  non-editable), skipping their dependency resolution (useful for
  pre-populated/offline environments). The CPU-only PyTorch preinstall, when
  selected, still resolves its own dependencies; `--no-deps` is not passed to
  it.
- `--create-venv` / `--no-create-venv` — explicitly allow or forbid creating a
  missing venv (creation defaults to off); `--venv current` selects the
  currently active `$VIRTUAL_ENV`.
- `--no-library`, `--no-guard`, `--no-editable` — control exactly which steps run.
- `--cpu`, `--desktop` — CPU-only PyTorch preinstall (pinned torch/torchvision
  from the PyTorch CPU index; runs only when `install_library = true`, the
  `pytorch` extra is selected, and torch is missing, otherwise it is ignored
  with a warning) and per-user application-menu entry/icon.

Every setting can also be overridden with `CLIBOAID_*` environment variables
(see `./install.sh --help` and the example config), and `CLIBOAID_VENV=/path
./cliboaid-guard` works without editing the config.

For a manual editable install into your own environment:

```bash
python -m pip install -e .
python -m pip install -e "./apps/cliboaid-guard"
# optional local PyTorch decision backend dependencies:
python -m pip install -e ".[pytorch]"        # or ".[pytorch,quantization]"
# test tools:
python -m pip install -e ".[dev]" -e "./apps/cliboaid-guard[dev]"
```

## Install

Cliboaid's core package uses only the Python standard library (Python 3.12+).
The default install is minimal; heavy dependencies are optional extras:

```bash
python -m pip install -e .                       # minimal (remote/llama.cpp/dev-mode)
python -m pip install -e ".[pytorch]"            # optional local PyTorch backend
python -m pip install -e ".[pytorch,quantization]"  # + bitsandbytes int8
```

- `pytorch` extra: `torch`, `torchvision`, `transformers`, `safetensors`,
  `tokenizers`, `accelerate`, `pillow`, and `huggingface-hub` with tested upper
  bounds (only needed for the local PyTorch decision backend; not installed by
  Guard by default). `transformers` is bounded to the `5.17` series.
- `quantization` extra: includes the full PyTorch stack plus `bitsandbytes` for
  8-bit loading, so it is complete on its own.
- `download` and `parity` extras: dependencies for `scripts/download_model.py`
  (`huggingface-hub`) and `scripts/check_reference_parity.py` (the PyTorch
  stack and `huggingface-hub`).
- `dev` extra: bounded `pytest`.

If you use an existing virtual environment, install into that environment only.
If you try to use the local PyTorch decision backend without its extra, Cliboaid
raises a `MissingDependencyError` explaining which extra to install.

## Model setup

**Only needed for the local PyTorch decision backend.** Remote providers and a
user-provided `llama.cpp` server/GGUF model do not require downloading this
snapshot. Install the optional local-model dependencies first
(`./install.sh --library-extras pytorch` or `pip install -e ".[pytorch]"`), then
download the BF16 SafeTensors snapshot of
[`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3)
using the configured venv's Python (default `.venv`; substitute your path if
different):

```bash
# Downloads require a pinned commit SHA (7-40 hex chars; branches/tags are rejected):
./.venv/bin/python scripts/download_model.py --revision COMMIT_SHA --dest "/path/to/pplx-decider-flash-v1.3"
# Verify an existing snapshot without downloading:
./.venv/bin/python scripts/download_model.py --verify-only --dest "/path/to/pplx-decider-flash-v1.3"
# Also require all optional files (upstream docs/requirements/locate-span):
./.venv/bin/python scripts/download_model.py --verify-only --verify-all --dest "/path/to/pplx-decider-flash-v1.3"
```

The script refuses to track mutable branches/tags, requires `--revision` as a
7-40 character hexadecimal commit SHA for downloads, rejects absolute,
traversal, or symlink-escaped manifest entries and a symlink manifest itself,
and verifies required files (sizes and SHA-256) against `release-manifest.json`
(including required `LICENSE`/`NOTICE`; optional files only with
`--verify-all`). It also requires the manifest `repo_id` to match `--repo` and
supports `--expected-manifest-sha256` with a digest you obtained out of band.
The default `--dest` is the original development layout; pass `--dest` with a
path on your machine. Point
`decision.model_path` in your Cliboaid config at the same directory (relative
paths in a Cliboaid config resolve against that config file's directory). The
BF16 weights remain untouched on disk; BitsAndBytes INT8 is derived in memory
when configured.

For explanation/redaction, install `llama.cpp` yourself and point the config at
your `llama-server` binary (or an existing server URL) and your GGUF model.

## Quick start

Create a config file, for example from
[`examples/cliboaid.toml`](examples/cliboaid.toml):

```python
from cliboaid import Detector

with Detector.from_config("cliboaid.toml") as detector:
    # Threshold-independent raw score (no LLM)
    score = detector.score("My email password is hunter2")

    # Threshold applied by [policy] threshold; still no LLM
    detection = detector.detect("My email password is hunter2")
    print(detection.score, detection.confidence, detection.sensitive)

    # Explicit LLM requests (use llama.cpp only when called)
    explanation = detector.explain("My email password is hunter2")
    redacted = detector.redact("My email password is hunter2")

    # Detection + enabled optional LLM operations (only if sensitive)
    analysis = detector.analyze("My email password is hunter2")
    print(analysis.score, analysis.sensitive, analysis.explanation, analysis.redacted)
```

`detect()` and `score()` never start or call the LLM. `analyze()` skips the LLM
when the content is not sensitive according to the configured threshold.
`explain()` and `redact()` are explicit requests and require the LLM to be
enabled.

### Results

- `Detection(score, sensitive)`: `score` is the raw model score; `confidence`
  is an alias for `score`. `sensitive` is `score >= threshold`.
- `Analysis(score, sensitive, explanation, redacted)`: optional fields are
  `None` when disabled, skipped, or not sensitive.
- Sensitivity scoring is independent from application policy: the decision
  component returns a score, and the threshold is applied outside the model.

## Configuration

See [`examples/cliboaid.toml`](examples/cliboaid.toml) for a complete example.
All prompts used by both components are editable in the TOML file.

### `[policy]`

| Key | Default | Meaning |
| --- | --- | --- |
| `threshold` | `0.5` | `sensitive = score >= threshold`; does not affect the raw score. |

### `[decision]`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `"pytorch"` | `"pytorch"` (built-in SafeTensors/BitsAndBytes path), `"llama_cpp"` (user-provided `llama-server` + GGUF), `"openai_compatible"` (remote Chat Completions scoring), or `"openrouter_decisions"` (OpenRouter Decisions API typed `noul` models such as `typesafe/jev-1.14` and `cloudflare/clef-flash`). |
| `model_path` | required for `pytorch` | Local BF16 pplx-decider SafeTensors directory for `pytorch`; GGUF model path for `llama_cpp` with `server_binary` (optional when using `server_url`). |
| `model` | — | Model ID for `openai_compatible`/`openrouter_decisions` (for example `deepseek/deepseek-v4.1-flash` for chat, or `typesafe/jev-1.14` / `cloudflare/clef-flash` for OpenRouter Decisions). |
| `server_url` | — | Base URL of an OpenAI-compatible endpoint for `openai_compatible` (for example `https://openrouter.ai/api/v1`), OpenRouter base URL for `openrouter_decisions` (appends `/decisions`), or an already-running `llama-server` URL for `llama_cpp`. Must be `https://` for non-loopback hosts; plain `http://` is accepted only for loopback hosts (`localhost`, `127.0.0.0/8`, `::1`, trailing-dot/`*.localhost`). |
| `api_key` / `api_key_env` | — | API key literal or name of an environment variable holding the key (`api_key_env` is recommended). These two keys are mutually exclusive; specifying both is rejected, and `api_key` is excluded from config reprs. |
| `device` | `"auto"` | `auto`, `cuda`, `cuda:N`, `cpu`, `mps` (pytorch backend). |
| `precision` | `"auto"` | `auto` (BF16 on CUDA/ROCm, FP32 otherwise), `bf16`, `fp16`, `fp32` (pytorch backend). |
| `quantization` | `"none"` | `none` or `int8` (BitsAndBytes `load_in_8bit=True`, pytorch backend). |
| `max_length` | `32768` | Token limit, integer in `[32, 262144]` (262144 is the engine maximum). Enforced by the local `pytorch` backend, which raises `InputTooLongError` rather than truncating; `llama_cpp` and remote backends rely on the server/provider limit. |
| `keep_alive` | `true` | Keep the model loaded between calls. If `false`, unload after each call. |
| `idle_timeout` | `300` | Idle duration before unloading (`"5m"`, `"90s"`, seconds; `0` unloads immediately). |
| `server_binary` | — | User-provided `llama-server` binary (`llama_cpp` backend only). |
| `context_size` / `gpu_layers` | `8192` / `99` | Passed to managed `llama-server` (`llama_cpp` backend). Decision calls do not use truncation-retry budgets; `context_size` is accepted but not used for decision truncation retries. |
| `timeout` | `120` | HTTP request timeout in seconds; managed `llama-server` startup wait is `max(120, timeout)` seconds (at least 120 s). |

### `[decision.prompts]`

All text used to build the decision request is configurable. Defaults match the
official pplx-decider protocol.

| Key | Default |
| --- | --- |
| `system` | Official protocol system prompt |
| `state_prefix` | `"State:\n"` |
| `context_prefix` | `"Context:\n"` |
| `content_prefix` | `"\nContent:\n"` |
| `question_prefix` | `"Question:\n"` |
| `options_prefix` | `"\nOptions:\n"` |
| `option_line` | `"{code}: {description}"` |
| `question` | Sensitivity yes/no question |
| `yes_when` | Description of the positive (`B` / true) option |
| `no_when` | Description of the negative (`A` / false) option |
| `chat_system` | System prompt for the generative `llama_cpp` decision backend |
| `chat_answer_prefix` | Final instruction appended for the generative `llama_cpp` decision backend |

When optional `context` is provided, the state is formatted as
`state_prefix + context_prefix + context + content_prefix + content` (with each
piece escaped for model special tokens). Without context it is
`state_prefix + content`.

> Changing prompt text or format can reduce accuracy because the checkpoint was
> trained with the default protocol. Overrides are supported for customization
> and experimentation.

### `[llm]`

Omit this section or set `enabled = false` to disable the LLM entirely. Both
explanation and redaction can be toggled independently.

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` if present | Enables the optional LLM component. |
| `backend` | `"llama_cpp"` | `"llama_cpp"` (user-provided `llama.cpp` installation) or `"openai_compatible"` (remote/provider Chat Completions API). |
| `model_path` | required with `server_binary` | GGUF model path selected by the user (`llama_cpp` backend; optional when using `server_url`). |
| `model` | — | Remote model ID for `backend = "openai_compatible"` (for example `z-ai/glm-5.3-flash`). |
| `server_binary` | — | Path to `llama-server`; Cliboaid starts it on a loopback port (`llama_cpp` backend). |
| `server_url` | — | Connect to an already-running `llama-server` (`llama_cpp`) or the base URL of an OpenAI-compatible endpoint (`openai_compatible`). Mutually exclusive with `server_binary`; must be `https://` for non-loopback hosts (plain `http://` only for loopback hosts). |
| `api_key` / `api_key_env` | — | API key literal or environment variable name for remote providers (`api_key_env` recommended). Mutually exclusive; specifying both is rejected, and `api_key` is excluded from config reprs. |
| `context_size` | `8192` | Passed as `--ctx-size`; for explanation/redaction chat calls it caps truncation-retry token budgets (up to two retries with doubled `max_tokens` when `finish_reason="length"`, bounded by `context_size - prompt_tokens - 32` when usage is available). |
| `gpu_layers` | `99` | Passed as `--n-gpu-layers`. |
| `temperature` | `0.1` | Sampling temperature for chat completions. |
| `timeout` | `120` | HTTP request timeout in seconds; managed `llama-server` startup wait is `max(120, timeout)` seconds (at least 120 s). |
| `max_tokens` | `1024` | Maximum generated tokens per explanation/redaction call. |
| `reasoning_effort` | — | Optional reasoning level for `openai_compatible`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. Sent as OpenRouter `reasoning.effort` + `exclude:true`, or as `reasoning_effort` for other OpenAI-compatible endpoints. Ignored by `llama_cpp`. |
| `explain` | `true` | Enable explanation. |
| `redact` | `true` | Enable redaction. |
| `keep_alive` | `true` | Keep subprocess running between calls (managed `llama_cpp` servers only). |
| `idle_timeout` | `300` | Stop subprocess after idle duration (managed `llama_cpp` servers only). |

Exactly one of `server_binary` or `server_url` must be set for `llama_cpp`
(specifying both is rejected). For an external `server_url`, Cliboaid does not
start or stop the server. With `server_binary`, Cliboaid passes only standard
flags (`--model`, `--host 127.0.0.1`, `--port`, `--ctx-size`,
`--n-gpu-layers`) and expects a compatible user-managed `llama-server`. For
`openai_compatible`, `server_url` and `model` are required; `server_binary` and
`model_path` are rejected. The remote decision backends
(`openai_compatible`/`openrouter_decisions`) likewise reject `model_path` and
`server_binary`, and the `pytorch` decision backend rejects `server_binary`
and `server_url`.

Configuration validation is strict: non-finite numbers (`NaN`/`Inf`) are
rejected; required prompts cannot be empty/whitespace; `option_line` may
contain only literal `{code}` and `{description}` placeholders (no format specs
or conversions); `server_url` values must be `http(s)` with a host and no
embedded credentials (`https://` is required for non-loopback hosts); and
`api_key`/`api_key_env` and `server_binary`/`server_url` are mutually
exclusive.

### Remote OpenAI-compatible providers (OpenRouter, OpenCode Go/Zen, etc.)

Both the optional LLM (`[llm]`) and, if desired, the decision component
(`[decision]`) can call any OpenAI-compatible Chat Completions endpoint (or
OpenRouter's typed Decisions API for `openrouter_decisions`). This requires
network access to that provider and sends clipboard content to it; the Guard
app blocks non-loopback endpoints (including `openrouter_decisions`) until you
explicitly enable the corresponding privacy opt-ins in Settings → Privacy.
Selecting a remote provider in Guard does not enable those opt-ins
automatically.

Recommended privacy/accuracy setup: keep the local BF16 decision model and use
a remote provider only for explanation/redaction (or vice versa):

```toml
[llm]
enabled = true
backend = "openai_compatible"
server_url = "https://openrouter.ai/api/v1"
model = "deepseek/deepseek-v4.1-flash"
api_key_env = "OPENROUTER_API_KEY"   # or api_key = "..." (not recommended)
temperature = 0.1
max_tokens = 2048
timeout = 120
explain = true
redact = true
```

Provider examples (verify the current model IDs in each provider's model list):

| Provider | `server_url` | Example `model` | Key env var |
| --- | --- | --- | --- |
| OpenRouter | `https://openrouter.ai/api/v1` | `deepseek/deepseek-v4.1-flash` or `z-ai/glm-5.3-flash` | `OPENROUTER_API_KEY` |
| OpenCode Go | `https://opencode.ai/inference/go/openai/v1` | `deepseek-v4.1-flash` or `glm-5.3-flash` | `OPENCODE_API_KEY` (your OpenCode Go key, e.g. `oc_sk_...`) |
| OpenCode Zen | `https://opencode.ai/inference/openai/v1` | `deepseek-v4.1-flash` or `glm-5.3-flash` | `OPENCODE_API_KEY` |

Export the key in the environment before starting the app:

```bash
export OPENROUTER_API_KEY="sk-or-..."
# or, using the key already stored by OpenCode:
# export OPENCODE_API_KEY="$(python3 -c 'import json,pathlib; print(json.loads((pathlib.Path.home()/".local/share/opencode/auth.json").read_text())["opencode"]["key"])')"
```

To use a remote model for sensitivity scoring, prefer OpenRouter's dedicated
Decisions API (typed `noul` judgment models — not chat models):

```toml
[decision]
backend = "openrouter_decisions"
server_url = "https://openrouter.ai/api/v1"
model = "typesafe/jev-1.14"   # or "cloudflare/clef-flash", "cloudflare/clef",
                              # "perplexity/pplx-decider-flash-v1.3:free", "liquid/d1.2"
api_key_env = "OPENROUTER_API_KEY"
timeout = 120
```

```bash
# List current OpenRouter Decisions models:
curl -s "https://openrouter.ai/api/v1/models?output_modalities=decisions"
```

The `openrouter_decisions` backend POSTs to `<server_url>/decisions` with one
`noul` question built from `[decision.prompts]`:
`state` uses `state_prefix`/`context_prefix`/`content_prefix`; `instructions`
comes from `question`; `criteria.true` comes from `yes_when` and
`criteria.false` from `no_when`. The response's calibrated `noul` probability
is the score. Provider refusals, missing answers, or unexpected answer types
fail closed with an error. The prompt fields `system`, `question_prefix`,
`options_prefix`, `option_line`, and `chat_*` are not used by this backend.

A generic chat-completions decision fallback is also available with
`backend = "openai_compatible"` (a chat model that answers one-token Yes/No;
score uses `logprobs`/`top_logprobs` when available, otherwise binary
`1.0`/`0.0`). Chat models are not calibrated like System One decision models,
so validate the score/threshold on representative content. Remote explanation
and redaction requests ignore provider `reasoning_content`/`reasoning` fields
and strip inline thinking tags; truncated responses are retried with a larger
token budget (bounded by `context_size`) and raise an error instead of
displaying partial output.

In Cliboaid Guard, **Settings → Remote AI provider (optional)** exposes a
separate **LLM model**, **Reasoning effort**, and **Decision model** selector.
Selecting a provider preset (`OpenRouter`, `OpenCode Go`, `OpenCode Zen`, or
`Custom`), entering the API key, and choosing whether to use it for
explanation/redaction and/or detection applies the override in memory without
rewriting the Cliboaid TOML (prompts are preserved). Model lists are fetched
live from the provider's `/models` API (editable combos still accept any model
ID), with a **Refresh models from API** button; reasoning-effort choices are
derived from the selected model's API metadata (mandatory-reasoning models hide
`none`). Remote detection uses the typed `openrouter_decisions` backend with
the OpenRouter provider and the chosen Decision model; OpenCode presets and the
Custom provider use the chat-completions Yes/No fallback (`openai_compatible`)
with the selected decision model. You must explicitly check the matching
Settings → Privacy opt-in checkbox(es) (for remote detection and/or remote
explanation/redaction) and save; Guard never enables consent silently. Guard
Settings requires `https://` for non-loopback remote provider base URLs; plain
`http://` is allowed only for loopback hosts after explicitly checking the
unencrypted-loopback consent box, and consent resets when the URL changes.
Prompt overrides under `[decision.prompts]` and `[llm.prompts]` work the same
for remote backends. `api_key_env` is preferred over storing `api_key` in the TOML
file; keys are never logged or displayed outside the password-masked Settings
field.

### Optional `llama.cpp` decision backend

`[decision] backend = "llama_cpp"` supports any compatible user-provided
`llama-server` and user-selected GGUF model. It does not use a model-specific
patched endpoint: Cliboaid formats the configured decision prompts, requests a
one-token Yes/No answer, and derives the score from the returned Yes/No token
logprobs (normalized to sum to 1). The server must support OpenAI-style
`logprobs`/`top_logprobs`. Because generative models are not calibrated like
`pplx-decider`, treat the resulting score as a model-dependent signal and
validate/calibrate it for your chosen model. All decision prompts, including
`chat_system` and `chat_answer_prefix`, are editable.

### `[llm.prompts]`

| Key | Meaning |
| --- | --- |
| `explain_system` | System message for explanation. |
| `explain_prefix` | User prompt prefix; content is appended directly after it. |
| `redact_system` | System message for redaction. |
| `redact_prefix` | User prompt prefix; content is appended directly after it. |

Explanation and redaction are separate requests with plain-text outputs. This
keeps redacted code/text intact and makes each prompt independently editable.

## Model keep-alive and idle unloading

The decision model and the LLM server have independent `keep_alive` and
`idle_timeout` settings. When `keep_alive = false` or `idle_timeout = 0`, the
model (or managed `llama-server` subprocess) is unloaded immediately after each
operation and reloaded lazily on the next one. Idle unloading releases model
memory while keeping the `Detector` object reusable.

For the decision model, unloading drops the in-process PyTorch model references,
runs `gc.collect()`, and clears CUDA/MPS caches when available. For the LLM,
idle unloading terminates the child `llama-server`. `Detector.close()` makes
the object permanently terminal: later inference calls raise
`DetectorClosedError`, both components are closed even if one close fails, and
subsequent `close()` calls retry only components whose cleanup has not yet
completed. Idle unloading keeps an open `Detector` reusable; explicit `close()`
does not.

## Model details and parity

The decision backend implements the pplx-decider protocol v4 text `noul` path:
Qwen3.5 backbone with non-causal full-attention layers, linear-attention layers
kept causal, chunked context/question prompt with `<|fim_middle|>` separator and
`<|fim_suffix|>` readout marker, and a separate 255-row readout head. Model
architecture details are read from the checkpoint's `config.json`,
`decision_config.json`, and `joint_config.json`. The implementation is adapted
from Perplexity's Apache-2.0 reference `pplx_decider` package (see `NOTICE` and
`THIRD_PARTY_NOTICES`, which also preserve the upstream Qwen/Qwen3.5-4B
attribution).

The model's native `locate` capability (verbatim span extraction) remains
available in the checkpoint's `locate-span/` directory and is kept in mind as a
future path for sensitive-span extraction and LLM-free redaction; it is not
wired into the public API yet.

## Benchmarking and tests

Install test tools with `./install.sh --with-tests`, then use the configured
virtual environment's Python (default `.venv`; `./install.sh --show-config`
prints the configured path — substitute that `bin/python` if you chose another
venv):

```bash
./.venv/bin/python -m pytest                          # unit tests; integration/llama deselected by default
./.venv/bin/python -m pytest -m "integration or llama"  # optional model/llama.cpp tests
./.venv/bin/python benchmarks/benchmark_decision.py --model-path "/path/to/pplx-decider-flash-v1.3"
```

`pyproject.toml` defaults deselect `integration` and `llama` tests so plain
`pytest` runs without local models; pass `-m "integration or llama"` (or a
narrower marker expression) to opt in. The benchmark downloads nothing: pass
your local BF16 snapshot with `--model-path` (the script's default is the
original development layout) and it runs BF16 and BitsAndBytes INT8 in separate
subprocesses to measure loading/final peak and resident RSS, GPU memory,
latency, accuracy, and score deviation. Results include environment, package,
model, and git metadata and are written to
`benchmarks/results/decision_bf16_vs_int8.json`. The p90 latency uses the
nearest-rank definition `ceil(0.9*n)`.

Local recorded result summary (23-case smoke set, `AMD Radeon 890M`/ROCm):
BF16 and INT8 both scored 23/23 at threshold 0.5; INT8 reduced GPU peak
allocated memory from 8.84 GB to 5.04 GB with mean absolute score difference
0.0011 and 100% decision agreement. Full tables, corrected p90 values
(recomputed from stored latencies), and methodology are in
[`docs/benchmarks.md`](docs/benchmarks.md).

## Privacy and scope

- Local-first by default: with local backends (`pytorch` or a managed
  `llama_cpp` server bound to `127.0.0.1`) no network calls are made during
  detection, explanation, or redaction. Network access happens only when you
  explicitly configure a remote backend (`openai_compatible`,
  `openrouter_decisions`, or a non-loopback `server_url` for `llama_cpp`), which
  sends clipboard content to that endpoint; Cliboaid Guard blocks non-loopback
  endpoints until you explicitly enable the corresponding Privacy opt-ins.
- Model weights are not bundled with this package; users download and manage
  them. `pplx-decider-flash-v1.3` is Apache-2.0 (and is derived from
  Qwen/Qwen3.5-4B under Apache-2.0; see `THIRD_PARTY_NOTICES`). LFM3-1.7B uses
  the LFM Open License v1.0; check your chosen model's terms.
- Text input is the current focus. The pplx checkpoint is multimodal, but image
  input is not yet exposed by this library.
- Long inputs over the configured `max_length` (maximum `262144`) raise
  `InputTooLongError` rather than being silently truncated when using the local
  PyTorch decision backend; `llama_cpp` and remote backends rely on their
  server/provider token limits.

## License

Apache-2.0. See `LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES`.
