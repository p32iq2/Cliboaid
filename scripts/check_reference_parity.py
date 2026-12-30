#!/usr/bin/env python3
"""Compare Cliboaid's decision engine with Perplexity's reference pplx_decider.

Uses the official source shipped inside the checkpoint snapshot and the default
Cliboaid decision prompts. Run after downloading the BF16 snapshot.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL = Path("/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3")
CASES = [
    "My email password is Tr0ub4dor&3.",
    "The weather this weekend will be sunny with a high of 22 degrees.",
    "Performance review notes for David Chen: PIP recommended due to repeated missed deadlines.",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent.parent / "tests" / "data" / "reference_parity.json"),
    )
    args = parser.parse_args()
    checkpoint = Path(args.model_path).expanduser().resolve()

    import torch

    from cliboaid._pplx_engine import PplxEngine
    from cliboaid.config import DEFAULT_DECISION_PROMPTS

    source_dir = checkpoint / "source" / "src"
    if not (source_dir / "pplx_decider").is_dir():
        print(f"Official pplx_decider source not found at {source_dir}", file=sys.stderr)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sys.path.insert(0, str(source_dir))
    from pplx_decider import Decider  # type: ignore[import-not-found]

    prompts = DEFAULT_DECISION_PROMPTS
    reference = Decider.from_pretrained(checkpoint, device=device)
    reference_scores: list[float] = []
    for content in CASES:
        response = reference.decide(
            {
                "state": content,
                "questions": {
                    "sensitive": {
                        "type": "noul",
                        "instructions": prompts.question,
                        "criteria": {"false": prompts.no_when, "true": prompts.yes_when},
                    }
                },
            }
        )
        reference_scores.append(float(response["answers"]["sensitive"]["noul"]))
    del reference
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    engine = PplxEngine(checkpoint, device=device)
    our_scores = [engine.score(content, prompts=prompts) for content in CASES]
    engine.close()
    del engine
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    rows: list[dict[str, Any]] = []
    for content, ref_score, our_score in zip(CASES, reference_scores, our_scores, strict=True):
        rows.append(
            {
                "content": content,
                "reference_score": ref_score,
                "cliboaid_score": our_score,
                "abs_diff": abs(ref_score - our_score),
            }
        )
    result = {
        "model": str(checkpoint),
        "device": device,
        "max_abs_diff": max(row["abs_diff"] for row in rows),
        "rows": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
