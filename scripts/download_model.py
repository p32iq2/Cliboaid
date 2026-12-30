#!/usr/bin/env python3
"""Download the BF16 pplx-decider-flash-v1.3 snapshot and verify its files.

Downloads require an explicit pinned commit SHA (7-40 hex characters) rather
than tracking a mutable branch or tag. The snapshot's ``release-manifest.json``
is verified before use, its manifest file must not be a symlink, and every
manifest entry name is validated so it cannot escape the destination directory.
Pass ``--expected-manifest-sha256`` when you have an independently known
manifest digest. ``--verify-only`` verifies an existing directory without
downloading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

DEFAULT_REPO = "perplexity-ai/pplx-decider-flash-v1.3"
DEFAULT_DEST = Path("/media/user/LocalStorage/ai/Decision Models/pplx-decider-flash-v1.3")
MANIFEST_NAME = "release-manifest.json"
CORE_FILES = frozenset(
    {
        "LICENSE",
        "NOTICE",
        "config.json",
        "decision_config.json",
        "joint_config.json",
        "model.safetensors.index.json",
        "readout.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    }
)
CORE_PREFIXES = ("source/",)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_core(name: str) -> bool:
    return (
        name in CORE_FILES
        or name == MANIFEST_NAME
        or name.startswith(CORE_PREFIXES)
        or (name.startswith("model") and name.endswith(".safetensors"))
    )


def _manifest_name_error(name: object) -> str | None:
    """Return an error message if a manifest file name is unsafe/invalid."""
    if not isinstance(name, str) or not name:
        return "file name must be a non-empty string"
    if "\x00" in name or "\\" in name:
        return "file name contains a disallowed character"
    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        return "absolute paths are not allowed"
    parts = name.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return "path traversal or empty path components are not allowed"
    if ".." in posix.parts or ".." in windows.parts:
        return "path traversal is not allowed"
    return None


def _entry_error(entry: object) -> str | None:
    if not isinstance(entry, dict):
        return "manifest entry must be an object"
    expected_bytes = entry.get("bytes")
    if (
        isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
        or expected_bytes < 0
    ):
        return "manifest entry 'bytes' must be a non-negative integer"
    expected_sha = entry.get("sha256")
    if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
        return "manifest entry 'sha256' must be a 64-character hex string"
    return None


def _load_manifest(manifest_path: Path) -> tuple[dict | None, list[str]]:
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        return None, [f"missing release manifest: {manifest_path} ({exc})"]
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"invalid release manifest JSON: {exc}"]
    if not isinstance(manifest, dict):
        return None, ["invalid release manifest: top level must be an object"]
    repo_id = manifest.get("repo_id")
    if repo_id is not None and (not isinstance(repo_id, str) or not repo_id.strip()):
        return None, ["invalid release manifest: 'repo_id' must be a non-empty string"]
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return None, ["invalid release manifest: 'files' must be a non-empty object"]
    return manifest, []


def verify(
    dest: Path,
    *,
    check_optional: bool = False,
    expected_manifest_sha256: str | None = None,
    expected_repo: str | None = None,
) -> list[str]:
    """Verify a downloaded snapshot against its release manifest.

    Every required core file in ``CORE_FILES`` (runtime files plus
    ``LICENSE``/``NOTICE``) must be declared in the manifest and is checked
    (size and sha256); a manifest that omits a required core entry fails with a
    clear problem. Optional manifest files (upstream docs, requirements,
    locate-span) are ignored if absent. With ``check_optional=True`` all
    manifest entries are required and verified (``--verify-all``). Optional
    files present on disk are not hashed unless ``check_optional`` is true.

    Returns a list of human-readable problems; an empty list means success.
    Manifest names are validated before any filesystem access so absolute paths
    and traversal entries cannot read outside ``dest``. The manifest file itself
    must be a regular non-symlink file inside ``dest``.
    """
    dest = Path(dest)
    try:
        resolved_dest = dest.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        return [f"could not resolve destination {dest}: {exc}"]
    manifest_path = dest / MANIFEST_NAME
    if manifest_path.is_symlink():
        return [f"release manifest must not be a symlink: {manifest_path}"]
    if not manifest_path.is_file():
        return [f"missing release manifest: {manifest_path}"]
    try:
        resolved_manifest = manifest_path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        return [f"could not resolve release manifest {manifest_path}: {exc}"]
    if not resolved_manifest.is_relative_to(resolved_dest):
        return [f"unsafe release manifest path escapes destination: {manifest_path}"]

    problems: list[str] = []
    expected_digest: str | None = None
    if expected_manifest_sha256 is not None:
        candidate = expected_manifest_sha256.strip().lower()
        if not _HEX64.fullmatch(candidate):
            problems.append(
                "invalid expected manifest sha256: must be 64 hex characters"
            )
        else:
            expected_digest = candidate
            try:
                actual_manifest_digest = sha256_file(manifest_path)
            except OSError as exc:
                problems.append(f"could not read release manifest: {exc}")
            else:
                if actual_manifest_digest != expected_digest:
                    problems.append(
                        "release manifest sha256 mismatch: "
                        f"{actual_manifest_digest} != {expected_digest}"
                    )

    manifest, manifest_problems = _load_manifest(manifest_path)
    if manifest is None:
        return problems + manifest_problems
    problems.extend(manifest_problems)

    if expected_repo is not None:
        repo_id = manifest.get("repo_id")
        if not isinstance(repo_id, str) or not repo_id.strip():
            problems.append(
                f"release manifest is missing repo_id; expected {expected_repo!r}"
            )
        elif repo_id != expected_repo:
            problems.append(
                f"release manifest repo_id mismatch: {repo_id!r} != {expected_repo!r}"
            )

    files = manifest["files"]
    assert isinstance(files, dict)
    for missing_name in sorted(CORE_FILES - set(files)):
        problems.append(
            f"missing required manifest entry for core file: {missing_name}"
        )
    for name in sorted(files):
        entry = files[name]
        name_error = _manifest_name_error(name)
        if name_error is not None:
            problems.append(f"invalid manifest entry {name!r}: {name_error}")
            continue
        entry_error = _entry_error(entry)
        if entry_error is not None:
            problems.append(f"invalid manifest entry {name!r}: {entry_error}")
            continue
        assert isinstance(name, str)
        assert isinstance(entry, dict)
        expected_bytes = entry["bytes"]
        expected_sha = entry["sha256"].lower()
        core = _is_core(name)
        if not core and not check_optional:
            continue
        try:
            target = dest / PurePosixPath(name)
            resolved_target = target.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            problems.append(f"invalid manifest entry {name!r}: {exc}")
            continue
        if not resolved_target.is_relative_to(resolved_dest):
            problems.append(f"unsafe path escapes destination: {name}")
            continue
        if not target.is_file():
            problems.append(f"missing: {name}")
            continue
        try:
            size = target.stat().st_size
        except OSError as exc:
            problems.append(f"could not stat {name}: {exc}")
            continue
        if size != expected_bytes:
            problems.append(f"size mismatch: {name} ({size} != {expected_bytes})")
            continue
        try:
            actual = sha256_file(target)
        except OSError as exc:
            problems.append(f"could not read {name}: {exc}")
            continue
        if actual != expected_sha:
            problems.append(f"sha256 mismatch: {name}")
    return problems


def _validate_revision(revision: str | None) -> tuple[str | None, str | None]:
    value = (revision or "").strip()
    if not value:
        return None, (
            "--revision is required for downloads; pass a pinned commit SHA "
            "(7-40 hexadecimal characters, full 40 recommended). Refusing to "
            "track a mutable branch or tag."
        )
    if not _COMMIT_RE.fullmatch(value):
        return None, (
            f"--revision {value!r} must be a 7-40 character hexadecimal commit "
            "SHA; branch and tag names are rejected because they can move "
            "(resolve a tag to its commit SHA first)."
        )
    return value, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    parser.add_argument(
        "--revision",
        default=None,
        help=(
            "Pinned Hugging Face repository commit SHA (7-40 hex characters; "
            "branch/tag names are rejected) to download. Required unless "
            "--verify-only is used."
        ),
    )
    parser.add_argument(
        "--expected-manifest-sha256",
        default=None,
        help="Optional expected sha256 of release-manifest.json (64 hex chars).",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help=(
            "Require and verify every manifest entry, including optional "
            "upstream docs/requirements/locate-span files."
        ),
    )
    args = parser.parse_args(argv)
    dest = Path(args.dest).expanduser()

    expected_manifest = args.expected_manifest_sha256
    if expected_manifest is not None and not _HEX64.fullmatch(
        expected_manifest.strip().lower()
    ):
        print(
            "Error: --expected-manifest-sha256 must be 64 hexadecimal characters.",
            file=sys.stderr,
        )
        return 2

    if not args.verify_only:
        revision, error = _validate_revision(args.revision)
        if error is not None:
            print(f"Error: {error}", file=sys.stderr)
            return 2
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            print(
                "Error: huggingface_hub is required to download model weights.\n"
                "Install the optional local-model dependencies first, e.g.:\n"
                '  ./install.sh --library-extras pytorch\n'
                '  # or: pip install -e ".[download]"',
                file=sys.stderr,
            )
            return 1
        try:
            dest.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"Error: could not create destination {dest}: {exc}", file=sys.stderr)
            return 1
        print(f"Downloading {args.repo}@{revision} to {dest}...")
        try:
            snapshot_download(
                repo_id=args.repo,
                revision=revision,
                local_dir=str(dest),
                max_workers=4,
            )
        except Exception as exc:  # noqa: BLE001 - surface all download failures cleanly
            print(
                f"Error: model download failed ({type(exc).__name__}): {exc}",
                file=sys.stderr,
            )
            return 1
    elif not dest.is_dir():
        print(f"Error: destination directory not found: {dest}", file=sys.stderr)
        return 1

    problems = verify(
        dest,
        check_optional=args.verify_all,
        expected_manifest_sha256=expected_manifest,
        expected_repo=args.repo,
    )
    if problems:
        print("Model verification failed:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"Verified model files in {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
