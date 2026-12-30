# Cliboaid

Local-first, context-aware sensitive information detection, explanation, and redaction.

Cliboaid is a Python library built around two independent components:

1. **Decision component (required):** a local `pplx-decider-flash-v1.3` model
   that returns a threshold-independent sensitivity score in `[0, 1]`.
2. **Optional LLM component:** explanation and redaction through a user-provided
   `llama.cpp` installation and a user-selected GGUF model.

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
./install.sh --gui            # optional local setup GUI (configure before installing)
./install.sh                  # runtime install; reuses .venv if it exists
./cliboaid-guard              # start Cliboaid Guard (normal AI mode)
./cliboaid-guard --dev-mode   # try the workflow without models
```

The default install contains the Cliboaid library with its `pytorch` extra and
Cliboaid Guard. It does not install test tools or download models. In normal
mode the app reports an unavailable status until Cliboaid is configured with
valid models; `--dev-mode` is an explicit simulation for trying the UI.

### Setup GUI

`./install.sh --gui` (or `./setup-gui`) starts a local-only setup page in your
browser using only the system Python standard library, so it works before any
venv or package is installed. It lets you configure everything — venv path,
base Python, package extras, optional test tools, editable mode, `--no-deps`,
CPU PyTorch, pip arguments, desktop entry, and which components to install —
then check venv/package status, save `.cliboaid-env.toml` without installing,
or run installation with live logs. Nothing is installed until you click
**Save & Install**. The page binds to `127.0.0.1` only and stops when you click
**Quit setup** or press Ctrl+C in the terminal.

### Use your own venv and configuration

The installer never deletes or recreates an existing virtual environment, and
pip leaves already-satisfied packages alone. Configure and inspect the resolved
setup with:

```bash
./install.sh --show-config                              # show settings + venv/package status
./install.sh --venv ~/.venvs/cliboaid                   # install into an existing/new venv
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
  (`none` clears them).
- `--pip-args "ARGS"` — pass options such as an index URL or constraints file
  to every pip install.
- `--no-deps` — install only the local editable packages, skipping dependency
  resolution (useful for pre-populated environments).
- `--no-create-venv` — fail instead of creating a missing venv; `--venv current`
  selects the currently active `$VIRTUAL_ENV`.
- `--no-library`, `--no-guard`, `--no-editable` — control exactly which steps run.
- `--cpu`, `--desktop` — CPU-only PyTorch preinstall (only when torch is missing)
  and per-user application-menu entry/icon.

Every setting can also be overridden with `CLIBOAID_*` environment variables
(see `./install.sh --help` and the example config), and `CLIBOAID_VENV=/path
./cliboaid-guard` works without editing the config.

For a manual editable install into your own environment:

```bash
python -m pip install -e ".[pytorch]"
python -m pip install -e "./apps/cliboaid-guard"
# add "./apps/cliboaid-guard[dev]" and ".[pytorch,dev]" for test tools
```

## Install

Cliboaid's core package uses only the Python standard library (Python 3.12+).
Heavy dependencies are optional extras:

```bash
python -m pip install -e ".[pytorch,quantization]"
```

- `pytorch` extra: `torch`, `torchvision`, `transformers`, `safetensors`,
  `tokenizers`, `accelerate`, `pillow`.
- `quantization` extra: `bitsandbytes` for 8-bit loading.

If you use an existing virtual environment, install into that environment only.

## Model setup

Download the BF16 SafeTensors snapshot of
[`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3):

```bash
python scripts/download_model.py
# or: python scripts/download_model.py --dest "/path/to/pplx-decider-flash-v1.3"
```

The default destination is
`/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3`.
The BF16 weights remain untouched on disk; BitsAndBytes INT8 is derived in
memory when configured.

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
| `backend` | `"pytorch"` | `"pytorch"` (built-in SafeTensors/BitsAndBytes path) or `"llama_cpp"` (generic user-provided `llama-server` + GGUF). |
| `model_path` | required | Local BF16 pplx-decider SafeTensors directory for `pytorch`; GGUF model path for `llama_cpp` with `server_binary` (optional when using `server_url`). |
| `device` | `"auto"` | `auto`, `cuda`, `cuda:N`, `cpu`, `mps` (pytorch backend). |
| `precision` | `"auto"` | `auto` (BF16 on CUDA/ROCm, FP32 otherwise), `bf16`, `fp16`, `fp32` (pytorch backend). |
| `quantization` | `"none"` | `none` or `int8` (BitsAndBytes `load_in_8bit=True`, pytorch backend). |
| `max_length` | `32768` | Token limit; longer input raises `InputTooLongError` (never truncated). |
| `keep_alive` | `true` | Keep the model loaded between calls. If `false`, unload after each call. |
| `idle_timeout` | `300` | Idle duration before unloading (`"5m"`, `"90s"`, seconds; `0` unloads immediately). |
| `server_binary` / `server_url` | — | User-provided `llama-server` binary or already-running server URL (`llama_cpp` backend). |
| `context_size` / `gpu_layers` | `8192` / `99` | Passed to managed `llama-server` (`llama_cpp` backend). |
| `timeout` | `120` | Startup/request timeout in seconds (`llama_cpp` backend). |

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
| `backend` | `"llama_cpp"` | User-provided `llama.cpp` installation. |
| `model_path` | required with `server_binary` | GGUF model path selected by the user. |
| `server_binary` | — | Path to `llama-server`; Cliboaid starts it on a loopback port. |
| `server_url` | — | Connect to an already-running server instead (user-managed). |
| `context_size` | `8192` | Passed as `--ctx-size`. |
| `gpu_layers` | `99` | Passed as `--n-gpu-layers`. |
| `temperature` | `0.1` | Sampling temperature for chat completions. |
| `timeout` | `120` | Request/startup timeout in seconds. |
| `max_tokens` | `1024` | Maximum generated tokens per explanation/redaction call. |
| `explain` | `true` | Enable explanation. |
| `redact` | `true` | Enable redaction. |
| `keep_alive` | `true` | Keep subprocess running between calls (managed servers only). |
| `idle_timeout` | `300` | Stop subprocess after idle duration. |

At least one of `server_binary` or `server_url` is required. For an external
`server_url`, Cliboaid does not start or stop the server. With `server_binary`,
Cliboaid passes only standard flags (`--model`, `--host 127.0.0.1`, `--port`,
`--ctx-size`, `--n-gpu-layers`) and expects a compatible user-managed
`llama-server`.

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
runs `gc.collect()`, and calls `torch.cuda.empty_cache()` when available. For
the LLM, idle unloading terminates the child `llama-server`.

## Model details and parity

The decision backend implements the pplx-decider protocol v4 text `noul` path:
Qwen3.5 backbone with non-causal full-attention layers, linear-attention layers
kept causal, chunked context/question prompt with `<|fim_middle|>` separator and
`<|fim_suffix|>` readout marker, and a separate 255-row readout head. Model
architecture details are read from the checkpoint's `config.json`,
`decision_config.json`, and `joint_config.json`. The implementation is adapted
from Perplexity's Apache-2.0 reference `pplx_decider` package (see `NOTICE`).

The model's native `locate` capability (verbatim span extraction) remains
available in the checkpoint's `locate-span/` directory and is kept in mind as a
future path for sensitive-span extraction and LLM-free redaction; it is not
wired into the public API yet.

## Benchmarking and tests

Use the virtual environment you installed dependencies into (in the
repo-managed `.venv`, install test tools with `./install.sh --with-tests`):

```bash
.venv/bin/python -m pytest
.venv/bin/python -m pytest -m integration
.venv/bin/python benchmarks/benchmark_decision.py
```

The benchmark downloads nothing: it expects the BF16 model at the configured
default path and runs BF16 and BitsAndBytes INT8 in separate subprocesses to
measure peak loading RSS, resident RSS, GPU memory, latency, accuracy, and
score deviation. Results are written to
`benchmarks/results/decision_bf16_vs_int8.json`.

Local recorded result summary (23-case smoke set, `AMD Radeon 890M`/ROCm):
BF16 and INT8 both scored 23/23 at threshold 0.5; INT8 reduced GPU peak
allocated memory from 8.84 GB to 5.04 GB with mean absolute score difference
0.0011 and 100% decision agreement. Full tables and methodology are in
[`docs/benchmarks.md`](docs/benchmarks.md).

Python and model dependencies for local development live in the existing
`/media/user/LocalStorage/ai/tools/venv` environment.

## Privacy and scope

- Local-first: no network calls are made during detection, explanation, or
  redaction. The optional llama.cpp server is bound to `127.0.0.1`.
- Model weights are not bundled with this package; users download and manage
  them. `pplx-decider-flash-v1.3` is Apache-2.0. LFM3-1.7B uses the LFM Open
  License v1.0; check your chosen model's terms.
- Text input is the current focus. The pplx checkpoint is multimodal, but image
  input is not yet exposed by this library.
- Long inputs over the configured `max_length` raise `InputTooLongError` rather
  than being silently truncated.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
# Cliboaid
