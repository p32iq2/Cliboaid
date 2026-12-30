from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_benchmark():
    path = ROOT / "benchmarks" / "benchmark_decision.py"
    spec = importlib.util.spec_from_file_location("_test_benchmark_decision", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark()


def test_p90_uses_nearest_rank_ceil_not_truncated_index():
    values = list(range(1, 24))  # 23 cases
    assert benchmark.p90(values) == 21
    assert benchmark.p90(list(range(1, 11))) == 9
    assert benchmark.p90([0.1, 0.2, 0.3]) == 0.3
    with pytest.raises(ValueError):
        benchmark.p90([])


def test_recorded_results_p90_recomputed_and_metadata_present():
    data = json.loads(
        (
            ROOT / "benchmarks" / "results" / "decision_bf16_vs_int8.json"
        ).read_text(encoding="utf-8")
    )
    metadata = data["metadata"]
    for key in (
        "script",
        "generated_at_utc",
        "cliboaid_version",
        "git_commit",
        "git_dirty",
        "python_version",
        "packages",
        "model_path",
        "model_manifest_sha256",
        "cases_path",
        "cases_sha256",
        "latency_p90_method",
    ):
        assert key in metadata
    assert "recomputed" in metadata["recorded_result_note"]
    for report in data["models"].values():
        latencies = [case["latency_s"] for case in report["cases"]]
        assert report["latency_p90_s"] == pytest.approx(benchmark.p90(latencies))
        assert report["latency_p90_method"] == "nearest-rank ceil(0.9*n)"


def test_collect_metadata_records_environment_and_digests(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    manifest = b'{"files": {}}'
    (model_dir / "release-manifest.json").write_bytes(manifest)
    cases = tmp_path / "cases.jsonl"
    cases_data = b'{"id": "x", "label": true, "text": "secret"}\n'
    cases.write_bytes(cases_data)
    args = argparse.Namespace(
        model_path=str(model_dir), cases=str(cases), threshold=0.5, device="auto"
    )
    metadata = benchmark.collect_metadata(args)
    assert metadata["script"] == "benchmarks/benchmark_decision.py"
    assert metadata["model_path"] == str(model_dir.resolve())
    assert metadata["model_manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    assert metadata["cases_path"] == str(cases.resolve())
    assert metadata["cases_sha256"] == hashlib.sha256(cases_data).hexdigest()
    assert metadata["latency_p90_method"] == "nearest-rank ceil(0.9*n)"
    assert metadata["threshold"] == 0.5
    assert "python_version" in metadata
    assert "generated_at_utc" in metadata
    assert "torch" in metadata["packages"]
    assert "transformers" in metadata["packages"]
