#!/usr/bin/env python3
"""Download the BF16 pplx-decider-flash-v1.3 snapshot and verify its files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

DEFAULT_REPO = "perplexity-ai/pplx-decider-flash-v1.3"
DEFAULT_DEST = Path("/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3")
CORE_PREFIXES = (
    "model-",
    "readout.safetensors",
    "config.json",
    "decision_config.json",
    "joint_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "source/",
    "release-manifest.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(dest: Path, *, check_optional: bool = False) -> list[str]:
    manifest_path = dest / "release-manifest.json"
    if not manifest_path.is_file():
        return [f"missing release manifest: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for name, expected in manifest.get("files", {}).items():
        path = dest / name
        core = any(name.startswith(prefix) for prefix in CORE_PREFIXES)
        if not path.is_file():
            if core:
                problems.append(f"missing: {name}")
            continue
        if not core and not check_optional:
            continue
        size = path.stat().st_size
        if size != expected["bytes"]:
            problems.append(f"size mismatch: {name} ({size} != {expected['bytes']})")
            continue
        if core or check_optional:
            actual = sha256_file(path)
            if actual != expected["sha256"]:
                problems.append(f"sha256 mismatch: {name}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    parser.add_argument("--revision", default=None)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    args = parser.parse_args()
    dest = Path(args.dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            print(
                "Error: huggingface_hub is required to download model weights.\n"
                "Install the optional local-model dependencies first, e.g.:\n"
                '  ./install.sh --library-extras pytorch\n'
                '  # or: pip install -e ".[pytorch]"',
                file=sys.stderr,
            )
            return 1

        print(f"Downloading {args.repo} to {dest}...")
        snapshot_download(repo_id=args.repo, revision=args.revision, local_dir=str(dest), max_workers=4)
    problems = verify(dest, check_optional=args.verify_all)
    if problems:
        print("Model verification failed:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"Verified model files in {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
