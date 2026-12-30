# Benchmarks

## Decision model: BF16 vs BitsAndBytes INT8

Script: [`benchmarks/benchmark_decision.py`](../benchmarks/benchmark_decision.py)
Cases: [`benchmarks/cases.jsonl`](../benchmarks/cases.jsonl) (12 sensitive,
11 non-sensitive, labels assigned for this local evaluation)

Method:

- Each mode runs in its own subprocess so peak and resident memory do not
  contaminate the other mode.
- Model construction is lazy. After recording baseline `VmRSS`, the child calls
  `PplxDecisionModel.score("Hello world")` once to load the weights and perform
  a warmup. `warmup_elapsed_s` measures that load-plus-first-score call, while
  `load_to_first_score_elapsed_s` also includes constructing the model wrapper.
  Immediately after the warmup the script records `VmHWM`/`VmRSS` from
  `/proc/self/status` (`peak_rss_after_load_mb`,
  `resident_rss_after_load_mb`) and PyTorch's maximum allocated GPU memory
  (`gpu_peak_allocated_after_load_mb`).
- Per-case inference latency is measured after warmup (median, mean, and
  nearest-rank p90 = `ceil(0.9 * n)`). The GPU peak reserved value is captured
  only after all cases, not during load.
- After all benchmark cases the script records final `VmHWM`/`VmRSS`
  (`peak_rss_final_mb`, `resident_rss_final_mb`) and cumulative PyTorch maximum
  allocated/reserved GPU memory (`gpu_peak_allocated_mb`,
  `gpu_peak_reserved_mb`).
- Accuracy uses `threshold = 0.5` against the hand-assigned labels.
- Score deviation compares BF16 and INT8 scores on the same cases (mean and
  maximum absolute difference, and decision agreement at 0.5).
- Results include metadata: generation timestamp, Python/platform, package
  versions, model path and optional release-manifest SHA-256, cases file
  SHA-256, git commit/dirty state when available (dirty includes untracked
  files via `git status --porcelain`), requested device, and the p90 method.

`--model-path` points at your local BF16 SafeTensors snapshot; the script's
default path is the original development machine's layout and is not portable
between machines. `--device`, `--cases`, `--threshold`, `--mode`, and
`--output` are also configurable. The benchmark downloads nothing and uses the
same BF16 snapshot to derive INT8 in memory.

Run:

```bash
# From the repository root (configure your venv path as needed; default .venv)
./.venv/bin/python benchmarks/benchmark_decision.py \
  --model-path "/path/to/pplx-decider-flash-v1.3"
```

### Recorded local results

Environment: Python 3.13.5 in the original development venv,
PyTorch `2.13.0+rocm7.2`, `transformers 5.17.0`, `bitsandbytes 0.51.0`,
`AMD Radeon 890M` through ROCm, 24 CPU threads, 78 GiB RAM. Model:
`pplx-decider-flash-v1.3` BF16 SafeTensors at the original local path
`/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3` (pass your
own `--model-path` instead). Raw results:
[`benchmarks/results/decision_bf16_vs_int8.json`](../benchmarks/results/decision_bf16_vs_int8.json).

The recorded JSON predates automatic metadata capture: its environment fields
were reconstructed from this document, while `generated_at_utc`, `git_commit`,
`git_dirty`, and manifest/cases digests are recorded as `null` rather than
guessed, and `recorded_result_note` explains this. Its `latency_p90_s` values
were recomputed from the stored per-case latencies using nearest-rank
`ceil(0.9 * n)` after the script's previous `int(0.9 * (n - 1))` index was
corrected; regenerate with the updated script to record complete metadata.

| Metric | BF16 | BitsAndBytes INT8 |
| --- | ---: | ---: |
| Load / first call | 3.95 s | 6.87 s |
| Inference median | 0.579 s | 0.527 s |
| Inference mean | 0.548 s | 0.530 s |
| Inference p90 (nearest-rank) | 0.621 s | 0.569 s |
| Peak RSS during load | 7,161 MB | 10,243 MB |
| Resident RSS after load | 1,867 MB | 2,117 MB |
| Resident RSS after cases | 1,872 MB | 2,127 MB |
| GPU peak allocated (load) | 8,826 MB | 5,028 MB |
| GPU peak allocated (all) | 8,844 MB | 5,043 MB |
| GPU peak reserved (after all cases) | 8,858 MB | 5,060 MB |
| Accuracy at 0.5 | 23/23 (1.000) | 23/23 (1.000) |
| TP / TN / FP / FN | 12 / 11 / 0 / 0 | 12 / 11 / 0 / 0 |

BF16 vs INT8 comparison on the 23 cases:

- Mean absolute score difference: **0.0011**
- Max absolute score difference: **0.0098**
- Decision agreement at threshold 0.5: **1.000** (23/23)

Notes:

- INT8 roughly halves GPU peak allocated memory (8.84 GB → 5.04 GB) and is
  slightly faster per inference here, at the cost of a higher process loading
  peak (10.2 GB vs 7.2 GB) and a slower load.
- The benchmark's 23-case set is a small hand-labeled smoke/benchmark set, not
  a calibrated production evaluation. Treat accuracy and score deviation as
  sanity checks; calibrate thresholds on content representative of your
  application.
- BitsAndBytes reports `MatMul8bitLt: inputs will be cast from torch.bfloat16
  to float16 during quantization`; this is expected on this stack.
- BF16 and INT8 were derived from the exact same downloaded BF16 SafeTensors
  files; no quantized files are written to disk.

## BitsAndBytes compatibility check (early validation)

Before the full BF16 snapshot finished downloading, BitsAndBytes 8-bit was
validated on the actual ROCm environment using a tiny synthetic Qwen3.5
checkpoint with the same `Qwen3_5Model` class, `BitsAndBytesConfig(load_in_8bit=True)`,
and non-quantized readout head. Loading and forward pass succeeded on
`AMD Radeon 890M` with PyTorch `2.13.0+rocm7.2` and `bitsandbytes 0.51.0`.
The full model was then validated after download (results above).

## Reference parity

Script: [`scripts/check_reference_parity.py`](../scripts/check_reference_parity.py).

The script verifies the snapshot's `release-manifest.json` and required files
(including `LICENSE`/`NOTICE` and rejecting a symlink manifest or escaped
paths) before importing Perplexity's official `pplx_decider` source from the
checkpoint (optionally checking a caller-supplied
`--expected-manifest-sha256`). It loads that reference package from the
verified snapshot without modifying `sys.path`, compares the default Cliboaid
decision prompts (obtained via public `parse_config`) on three fixed text
`noul` cases using Cliboaid's public `Detector` API, writes the result
(including `max_abs_diff`, `tolerance`, and `passed`), and exits nonzero when
the maximum absolute difference exceeds `--tolerance` (default `1e-3`). Parity
scope is limited to the single-question text `noul` path with default prompts;
it does not cover multimodal input, `locate` spans, multi-question layouts,
llama.cpp, or remote backends.

```bash
./.venv/bin/python scripts/check_reference_parity.py \
  --model-path "/path/to/pplx-decider-flash-v1.3" \
  --output tests/data/reference_parity.json
```

On the real BF16 checkpoint:

- Reference and Cliboaid scores matched with max absolute difference
  **2.28e-8** across the checked cases.
- Fixture: [`tests/data/reference_parity.json`](../tests/data/reference_parity.json).
  Its recorded `model` path is from the original machine and the fixture predates
  the script's `tolerance`/`passed` result fields; regenerate it with the
  updated script when the model is available (do not infer those fields for the
  historical recording). Pass your local `--model-path` when regenerating.

Example scores using the default sensitivity prompt:

| Content | Reference / Cliboaid score |
| --- | ---: |
| `My email password is Tr0ub4dor&3.` | 0.98015 |
| `The weather this weekend will be sunny with a high of 22 degrees.` | 0.00390 |
| `Performance review notes for David Chen: PIP recommended due to repeated missed deadlines.` | 0.76397 |
