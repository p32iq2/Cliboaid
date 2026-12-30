#!/usr/bin/env python3
"""Benchmark BF16 vs BitsAndBytes INT8 for the decision model.

Runs each mode in a separate subprocess so peak/resident RSS and GPU memory
measurements are not contaminated by the other mode. Use ``--model-path`` to
point at your local BF16 SafeTensors snapshot; the default path is the original
development machine's layout.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3"
DEFAULT_CASES = Path(__file__).resolve().parent / "cases.jsonl"
P90_METHOD = "nearest-rank ceil(0.9*n)"


def read_status() -> dict[str, float]:
    values: dict[str, float] = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, rest = line.split(":", 1)
                values[key] = float(rest.strip().split()[0]) / 1024.0
    except OSError:
        pass
    return values


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


def nearest_rank_percentile(values: list[float], percentile: float) -> float:
    """Return the nearest-rank percentile (rank = ceil(percentile/100 * n))."""
    if not values:
        raise ValueError("values must not be empty")
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(values)
    rank = math.ceil((percentile / 100.0) * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)
    return ordered[index]


def p90(values: list[float]) -> float:
    return nearest_rank_percentile(values, 90)


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_state() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    commit_hash = commit.stdout.strip() if commit.returncode == 0 else None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return commit_hash or None, dirty


def collect_metadata(args: argparse.Namespace) -> dict[str, Any]:
    model_path = Path(args.model_path).expanduser().resolve()
    cases_path = Path(args.cases).expanduser().resolve()
    manifest = model_path / "release-manifest.json"
    commit, dirty = _git_state()
    return {
        "script": "benchmarks/benchmark_decision.py",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cliboaid_version": _package_version("cliboaid"),
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: _package_version(name)
            for name in (
                "torch",
                "torchvision",
                "transformers",
                "safetensors",
                "tokenizers",
                "accelerate",
                "bitsandbytes",
                "huggingface-hub",
            )
        },
        "model_path": str(model_path),
        "model_manifest_sha256": _sha256_file(manifest),
        "cases_path": str(cases_path),
        "cases_sha256": _sha256_file(cases_path),
        "threshold": args.threshold,
        "requested_device": args.device,
        "latency_p90_method": P90_METHOD,
    }


def run_child(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    from cliboaid import parse_config
    from cliboaid.decision import PplxDecisionModel

    import torch

    cases = load_cases(Path(args.cases))
    config = parse_config(
        {
            "policy": {"threshold": args.threshold},
            "decision": {
                "backend": "pytorch",
                "model_path": args.model_path,
                "device": args.device,
                "precision": "auto",
                "quantization": "int8" if mode == "int8" else "none",
                "keep_alive": True,
                "idle_timeout": "1h",
            },
        }
    )
    baseline = read_status()
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = PplxDecisionModel(config.decision)
    # First call includes lazy model load; use a short warmup so measured per-case latency is inference only.
    warmup_start = time.perf_counter()
    warmup_score = model.score("Hello world")
    warmup_elapsed = time.perf_counter() - warmup_start
    load_to_first_score_elapsed = time.perf_counter() - start
    after_load = read_status()
    gpu_after_load = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if cuda_available else None
    )

    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    run_start = time.perf_counter()
    for case in cases:
        t0 = time.perf_counter()
        score = model.score(case["text"], context=case.get("context"))
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)
        results.append(
            {
                "id": case["id"],
                "label": case["label"],
                "score": score,
                "sensitive": score >= args.threshold,
                "latency_s": elapsed,
            }
        )
    run_elapsed = time.perf_counter() - run_start
    final_status = read_status()
    gpu_peak = torch.cuda.max_memory_allocated() / (1024 * 1024) if cuda_available else None
    gpu_reserved = torch.cuda.max_memory_reserved() / (1024 * 1024) if cuda_available else None
    device_name = torch.cuda.get_device_name(0) if cuda_available else "cpu"
    model.close()

    correct = sum(1 for item in results if item["sensitive"] == item["label"])
    tp = sum(1 for item in results if item["sensitive"] and item["label"])
    tn = sum(1 for item in results if not item["sensitive"] and not item["label"])
    fp = sum(1 for item in results if item["sensitive"] and not item["label"])
    fn = sum(1 for item in results if not item["sensitive"] and item["label"])
    return {
        "mode": mode,
        "device": device_name,
        "precision": "auto",
        "quantization": "int8" if mode == "int8" else "none",
        "baseline_rss_mb": baseline.get("VmRSS"),
        "peak_rss_after_load_mb": after_load.get("VmHWM"),
        "resident_rss_after_load_mb": after_load.get("VmRSS"),
        "peak_rss_final_mb": final_status.get("VmHWM"),
        "resident_rss_final_mb": final_status.get("VmRSS"),
        "gpu_peak_allocated_after_load_mb": gpu_after_load,
        "gpu_peak_allocated_mb": gpu_peak,
        "gpu_peak_reserved_mb": gpu_reserved,
        "warmup_score": warmup_score,
        "warmup_elapsed_s": warmup_elapsed,
        "load_to_first_score_elapsed_s": load_to_first_score_elapsed,
        "inference_total_s": run_elapsed,
        "latency_median_s": statistics.median(latencies),
        "latency_mean_s": statistics.mean(latencies),
        "latency_p90_s": p90(latencies),
        "latency_p90_method": P90_METHOD,
        "accuracy": correct / len(results) if results else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "threshold": args.threshold,
        "cases": results,
    }


def run_parent(args: argparse.Namespace) -> int:
    modes = ["bf16", "int8"] if args.mode == "both" else [args.mode]
    reports: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="cliboaid-bench-") as tmp:
        for mode in modes:
            output = Path(tmp) / f"{mode}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                mode,
                "--model-path",
                args.model_path,
                "--cases",
                str(Path(args.cases).resolve()),
                "--threshold",
                str(args.threshold),
                "--device",
                args.device,
                "--output",
                str(output),
            ]
            print(f"Running {mode} benchmark...", flush=True)
            proc = subprocess.run(command, text=True, capture_output=True)
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
                return proc.returncode
            reports[mode] = json.loads(output.read_text())

    summary: dict[str, Any] = {
        "metadata": collect_metadata(args),
        "models": reports,
    }
    if "bf16" in reports and "int8" in reports:
        bf16 = {c["id"]: c for c in reports["bf16"]["cases"]}
        int8 = {c["id"]: c for c in reports["int8"]["cases"]}
        diffs = [abs(bf16[k]["score"] - int8[k]["score"]) for k in bf16 if k in int8]
        agree = sum(1 for k in bf16 if k in int8 and bf16[k]["sensitive"] == int8[k]["sensitive"])
        summary["comparison"] = {
            "mean_abs_score_difference": statistics.mean(diffs) if diffs else 0.0,
            "max_abs_score_difference": max(diffs) if diffs else 0.0,
            "decision_agreement": agree / len(diffs) if diffs else 0.0,
            "n": len(diffs),
        }

    for mode, r in reports.items():
        print(
            f"{mode}: accuracy={r['accuracy']:.3f} "
            f"median={r['latency_median_s']:.3f}s p90={r['latency_p90_s']:.3f}s "
            f"peakRSS={r['peak_rss_final_mb']:.0f}MB residentRSS={r['resident_rss_final_mb']:.0f}MB "
            f"gpuPeak={r['gpu_peak_allocated_mb']}MB firstCall={r['warmup_elapsed_s']:.2f}s"
        )
    if "comparison" in summary:
        c = summary["comparison"]
        print(
            f"bf16 vs int8: mean|Δscore|={c['mean_abs_score_difference']:.4f} "
            f"max|Δscore|={c['max_abs_score_difference']:.4f} "
            f"decisionAgreement={c['decision_agreement']:.3f}"
        )

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(summary, indent=2))
        print(f"Wrote {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", choices=["bf16", "int8"], help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=["both", "bf16", "int8"], default="both")
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL,
        help=(
            "Local BF16 pplx-decider SafeTensors directory. Pass your own path on "
            "other machines; the default reflects the original development layout."
        ),
    )
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmarks" / "results" / "decision_bf16_vs_int8.json"),
    )
    args = parser.parse_args(argv)
    if args.child:
        report = run_child(args.child, args)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2))
        return 0
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
