# Benchmarks

## Decision model: BF16 vs BitsAndBytes INT8

Script: [`benchmarks/benchmark_decision.py`](../benchmarks/benchmark_decision.py)
Cases: [`benchmarks/cases.jsonl`](../benchmarks/cases.jsonl) (12 sensitive,
11 non-sensitive, labels assigned for this local evaluation)

Method:

- Each mode runs in its own subprocess so peak and resident memory do not
  contaminate the other mode.
- Loading peak is captured after model load + one short warmup call
  (`VmHWM` from `/proc/self/status`, plus PyTorch ROCm peak allocated/reserved
  memory).
- Resident memory is captured after all benchmark cases (`VmRSS`).
- Latency is per-case inference time after the warmup (median/p90).
- Accuracy uses `threshold = 0.5` against the hand-assigned labels.
- Score deviation compares BF16 and INT8 scores on the same cases (mean and
  maximum absolute difference, and decision agreement at 0.5).

Run:

```bash
python benchmarks/benchmark_decision.py
```

### Recorded local results

Environment: Python 3.13.5 in `/media/user/LocalStorage/ai/tools/venv`,
PyTorch `2.13.0+rocm7.2`, `transformers 5.17.0`, `bitsandbytes 0.51.0`,
`AMD Radeon 890M` through ROCm, 24 CPU threads, 78 GiB RAM. Model:
`pplx-decider-flash-v1.3` BF16 SafeTensors at
`/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3`.
Raw results: [`benchmarks/results/decision_bf16_vs_int8.json`](../benchmarks/results/decision_bf16_vs_int8.json).

| Metric | BF16 | BitsAndBytes INT8 |
| --- | ---: | ---: |
| Load / first call | 3.95 s | 6.87 s |
| Inference median | 0.579 s | 0.527 s |
| Inference mean | 0.548 s | 0.530 s |
| Inference p90 | 0.611 s | 0.564 s |
| Peak RSS during load | 7,161 MB | 10,243 MB |
| Resident RSS after load | 1,867 MB | 2,117 MB |
| Resident RSS after cases | 1,872 MB | 2,127 MB |
| GPU peak allocated (load) | 8,826 MB | 5,028 MB |
| GPU peak allocated (all) | 8,844 MB | 5,043 MB |
| GPU peak reserved | 8,858 MB | 5,060 MB |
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
Compares default Cliboaid prompts against Perplexity's official `pplx_decider`
source from the checkpoint snapshot. On the real BF16 checkpoint:

- Reference and Cliboaid scores matched with max absolute difference
  **2.28e-8** across the checked cases.
- Fixture: [`tests/data/reference_parity.json`](../tests/data/reference_parity.json).

Example scores using the default sensitivity prompt:

| Content | Reference / Cliboaid score |
| --- | ---: |
| `My email password is Tr0ub4dor&3.` | 0.98015 |
| `The weather this weekend will be sunny with a high of 22 degrees.` | 0.00390 |
| `Performance review notes for David Chen: PIP recommended due to repeated missed deadlines.` | 0.76397 |
