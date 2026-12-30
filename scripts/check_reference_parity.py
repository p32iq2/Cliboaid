#!/usr/bin/env python3
"""Compare Cliboaid's decision engine with Perplexity's reference pplx_decider.

Verifies the checkpoint snapshot against its release manifest before importing
the reference source, compares scores via Cliboaid's public Detector API, and
exits nonzero when the maximum absolute difference exceeds ``--tolerance``.
Run after downloading the BF16 snapshot with an explicit pinned revision.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_MODEL = Path("/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3")
DEFAULT_TOLERANCE = 1e-3
REFERENCE_MODULE_ALIAS = "_cliboaid_reference_pplx_decider"
CASES = [
    "My email password is Tr0ub4dor&3.",
    "The weather this weekend will be sunny with a high of 22 degrees.",
    "Performance review notes for David Chen: PIP recommended due to repeated missed deadlines.",
]


def _load_verify_function():
    path = Path(__file__).resolve().with_name("download_model.py")
    spec = importlib.util.spec_from_file_location("_cliboaid_download_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load download_model.py from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    verify = getattr(module, "verify", None)
    if not callable(verify):
        raise ImportError(f"{path} does not define verify()")
    return verify


def verify_checkpoint(
    checkpoint: Path, *, expected_manifest_sha256: str | None = None
) -> list[str]:
    """Verify the checkpoint snapshot's manifest and required files."""
    verify = _load_verify_function()
    return verify(
        checkpoint,
        check_optional=False,
        expected_manifest_sha256=expected_manifest_sha256,
    )


@contextmanager
def _reference_module(source_dir: Path):
    """Load pplx_decider from a verified source directory without touching sys.path."""
    package_dir = source_dir / "pplx_decider"
    init_file = package_dir / "__init__.py"
    if not init_file.is_file():
        raise FileNotFoundError(f"Official pplx_decider source not found at {package_dir}")
    alias = REFERENCE_MODULE_ALIAS
    for existing in [
        name
        for name in sys.modules
        if name == alias or name.startswith(alias + ".")
    ]:
        del sys.modules[existing]
    spec = importlib.util.spec_from_file_location(
        alias,
        init_file,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load reference package from {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        for existing in [
            name
            for name in sys.modules
            if name == alias or name.startswith(alias + ".")
        ]:
            sys.modules.pop(existing, None)


def _clear_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_reference_scores(
    checkpoint: Path, device: str, prompts: Any
) -> list[float]:
    """Run the verified reference pplx_decider package on the parity cases."""
    source_dir = checkpoint / "source" / "src"
    scores: list[float] = []
    reference: Any = None
    with _reference_module(source_dir) as reference_module:
        try:
            reference = reference_module.Decider.from_pretrained(
                checkpoint, device=device
            )
            for content in CASES:
                response = reference.decide(
                    {
                        "state": content,
                        "questions": {
                            "sensitive": {
                                "type": "noul",
                                "instructions": prompts.question,
                                "criteria": {
                                    "false": prompts.no_when,
                                    "true": prompts.yes_when,
                                },
                            }
                        },
                    }
                )
                scores.append(float(response["answers"]["sensitive"]["noul"]))
        finally:
            reference = None
            gc.collect()
            _clear_cuda_cache()
    return scores


def compute_cliboaid_scores(checkpoint: Path, device: str) -> list[float]:
    """Run Cliboaid's public Detector API on the parity cases."""
    from cliboaid import Detector, parse_config

    config = parse_config(
        {
            "decision": {
                "backend": "pytorch",
                "model_path": str(checkpoint),
                "device": device,
                "precision": "auto",
                "quantization": "none",
                "max_length": 32768,
                "keep_alive": True,
                "idle_timeout": "1h",
            }
        }
    )
    with Detector(config) as detector:
        return [float(detector.score(content)) for content in CASES]


def build_result(
    *,
    checkpoint: Path,
    device: str,
    reference_scores: list[float],
    our_scores: list[float],
    tolerance: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for content, ref_score, our_score in zip(
        CASES, reference_scores, our_scores, strict=True
    ):
        rows.append(
            {
                "content": content,
                "reference_score": ref_score,
                "cliboaid_score": our_score,
                "abs_diff": abs(ref_score - our_score),
            }
        )
    max_abs_diff = max((row["abs_diff"] for row in rows), default=0.0)
    return {
        "model": str(checkpoint),
        "device": device,
        "max_abs_diff": max_abs_diff,
        "tolerance": tolerance,
        "passed": max_abs_diff <= tolerance,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument(
        "--output",
        default=str(
            Path(__file__).resolve().parent.parent
            / "tests"
            / "data"
            / "reference_parity.json"
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="Maximum allowed absolute score difference (default: 1e-3).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )
    parser.add_argument(
        "--expected-manifest-sha256",
        default=None,
        help="Optional expected sha256 of release-manifest.json (64 hex chars).",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        print("Error: --tolerance must be a non-negative finite number.", file=sys.stderr)
        return 2

    checkpoint = Path(args.model_path).expanduser().resolve()
    if not checkpoint.is_dir():
        print(f"Checkpoint directory not found: {checkpoint}", file=sys.stderr)
        return 1
    try:
        problems = verify_checkpoint(
            checkpoint, expected_manifest_sha256=args.expected_manifest_sha256
        )
    except Exception as exc:  # noqa: BLE001 - clean verification failure
        print(
            f"Error: checkpoint verification failed ({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )
        return 1
    if problems:
        print("Checkpoint verification failed:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    source_dir = checkpoint / "source" / "src"
    if not (source_dir / "pplx_decider").is_dir():
        print(f"Official pplx_decider source not found at {source_dir}", file=sys.stderr)
        return 1

    if args.device == "auto":
        try:
            import torch
        except ImportError:
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    try:
        from cliboaid import parse_config

        prompts = parse_config(
            {"decision": {"model_path": str(checkpoint)}}
        ).decision.prompts
        reference_scores = compute_reference_scores(
            checkpoint, device, prompts
        )
        our_scores = compute_cliboaid_scores(checkpoint, device)
        result = build_result(
            checkpoint=checkpoint,
            device=device,
            reference_scores=reference_scores,
            our_scores=our_scores,
            tolerance=args.tolerance,
        )
    except Exception as exc:  # noqa: BLE001 - report parity failures cleanly
        print(
            f"Error: reference parity run failed ({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )
        return 1

    output = Path(args.output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"Error: could not write parity result {output}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        print(
            "Parity check failed: max absolute difference "
            f"{result['max_abs_diff']:.6g} exceeds tolerance {args.tolerance:.6g}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
