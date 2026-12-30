from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


download_model = _load_script("download_model")
parity = _load_script("check_reference_parity")


def _core_files() -> dict[str, bytes]:
    return {
        "LICENSE": b"license",
        "NOTICE": b"notice",
        "config.json": b"{}",
        "decision_config.json": b"{}",
        "joint_config.json": b"{}",
        "model.safetensors.index.json": b"{}",
        "readout.safetensors": b"readout",
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
        "processor_config.json": b"{}",
        "chat_template.jinja": b"template",
    }


def _make_snapshot(
    dest: Path,
    files: dict[str, bytes],
    *,
    repo_id: str | None = "perplexity-ai/pplx-decider-flash-v1.3",
) -> Path:
    entries = {}
    for relative, data in files.items():
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        entries[relative] = {
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "release-manifest.json"
    payload: dict[str, object] = {"files": entries}
    if repo_id is not None:
        payload["repo_id"] = repo_id
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest


def test_download_cli_requires_explicit_immutable_revision(tmp_path, monkeypatch):
    calls: list[dict] = []
    fake = SimpleNamespace(snapshot_download=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    dest = tmp_path / "missing"
    assert download_model.main(["--dest", str(dest)]) == 2
    for bad in ("main", "master", "HEAD", "feature-branch", "v1.3.0", "abc12"):
        assert (
            download_model.main(["--dest", str(dest), "--revision", bad]) == 2
        ), bad
    assert calls == []
    assert not dest.exists()


def test_download_uses_pinned_revision_and_verifies_manifest(tmp_path, monkeypatch, capsys):
    dest = tmp_path / "snapshot"
    calls: list[dict] = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        _make_snapshot(dest, _core_files())
        return str(dest)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=fake_snapshot_download),
    )
    fixture = tmp_path / "fixture"
    manifest_sha = hashlib.sha256(
        _make_snapshot(fixture, _core_files()).read_bytes()
    ).hexdigest()
    assert (
        download_model.main(
            [
                "--dest",
                str(dest),
                "--revision",
                "deadbeef1234",
                "--expected-manifest-sha256",
                manifest_sha,
            ]
        )
        == 0
    )
    assert calls and calls[-1]["revision"] == "deadbeef1234"
    assert "Verified model files" in capsys.readouterr().out

    assert (
        download_model.main(
            [
                "--dest",
                str(dest),
                "--revision",
                "deadbeef1234",
                "--expected-manifest-sha256",
                "0" * 64,
            ]
        )
        == 1
    )


def test_download_failure_is_reported_cleanly(tmp_path, monkeypatch, capsys):
    def failing_snapshot_download(**kwargs):
        raise RuntimeError("network down")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=failing_snapshot_download),
    )
    rc = download_model.main(
        ["--dest", str(tmp_path / "snap"), "--revision", "abc1234"]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "model download failed" in captured.err.lower()
    assert "Traceback" not in captured.err


def test_verify_checks_required_files_and_optional_flag(tmp_path):
    dest = tmp_path / "snap"
    _make_snapshot(dest, {**_core_files(), "README.md": b"readme"})
    assert download_model.verify(dest) == []
    assert download_model.verify(dest, check_optional=True) == []

    (dest / "README.md").unlink()
    assert download_model.verify(dest) == []
    problems = download_model.verify(dest, check_optional=True)
    assert any("missing: README.md" in problem for problem in problems)

    (dest / "LICENSE").unlink()
    problems = download_model.verify(dest)
    assert any("missing: LICENSE" in problem for problem in problems)

    (dest / "NOTICE").unlink()
    problems = download_model.verify(dest)
    assert any("missing: NOTICE" in problem for problem in problems)

    (dest / "config.json").write_bytes(b"{}!")
    problems = download_model.verify(dest)
    assert any("size mismatch: config.json" in problem for problem in problems)

    (dest / "config.json").write_bytes(b"{}")
    (dest / "config.json").write_bytes(b"xx")
    problems = download_model.verify(dest)
    # Same size as b"{}" but different digest exercises sha256 validation.
    assert any("sha256 mismatch: config.json" in problem for problem in problems)

    (dest / "config.json").unlink()
    problems = download_model.verify(dest)
    assert any("missing: config.json" in problem for problem in problems)


def test_verify_validates_manifest_schema_and_json_cleanly(tmp_path):
    dest = tmp_path / "snap"
    dest.mkdir()
    manifest = dest / "release-manifest.json"
    manifest.write_text(json.dumps({"files": {}}), encoding="utf-8")
    assert any(
        "non-empty" in problem for problem in download_model.verify(dest)
    )
    manifest.write_text(json.dumps({"files": {"config.json": "bad"}}), encoding="utf-8")
    assert any(
        "invalid manifest entry" in problem for problem in download_model.verify(dest)
    )
    manifest.write_text('{"files": {"config.json": {"bytes": "1", "sha256": "x"}}}')
    assert any(
        "invalid manifest entry" in problem for problem in download_model.verify(dest)
    )
    manifest.write_text("{not json")
    problems = download_model.verify(dest)
    assert any("invalid release manifest JSON" in problem for problem in problems)


def test_verify_rejects_unsafe_manifest_paths(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside secret")
    digest = hashlib.sha256(b"outside secret").hexdigest()
    entry = {"bytes": len(b"outside secret"), "sha256": digest}
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "config.json").symlink_to(outside)
    manifest = {
        "repo_id": "perplexity-ai/pplx-decider-flash-v1.3",
        "files": {
            "config.json": entry,
            "../outside.txt": entry,
            str(outside): entry,
            "/etc/passwd": entry,
            "sub/../../outside.txt": entry,
            "C:\\outside.txt": entry,
        },
    }
    (dest / "release-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    problems = download_model.verify(dest)
    joined = "\n".join(problems)
    assert "unsafe path escapes destination: config.json" in joined
    assert "invalid manifest entry" in joined
    assert "../outside.txt" in joined
    assert str(outside) in joined
    assert "/etc/passwd" in joined
    assert outside.read_bytes() == b"outside secret"


def test_verify_requires_core_files_in_manifest(tmp_path):
    dest = tmp_path / "snap"
    _make_snapshot(dest, _core_files())
    assert download_model.verify(dest) == []

    manifest_path = dest / "release-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["files"]["LICENSE"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    problems = download_model.verify(dest)
    assert any(
        "missing required manifest entry for core file: LICENSE" in problem
        for problem in problems
    )
    assert not any(
        "missing required manifest entry for core file: NOTICE" in problem
        for problem in problems
    )

    dest2 = tmp_path / "only-config"
    _make_snapshot(dest2, {"config.json": b"{}"})
    problems = download_model.verify(dest2)
    assert any("LICENSE" in problem for problem in problems)
    assert any("NOTICE" in problem for problem in problems)
    assert any("readout.safetensors" in problem for problem in problems)


def test_verify_rejects_symlink_manifest_and_missing_repo_id(tmp_path):
    outside = tmp_path / "outside-manifest.json"
    _make_snapshot(tmp_path / "fixture", _core_files())
    outside.write_bytes((tmp_path / "fixture" / "release-manifest.json").read_bytes())
    dest = tmp_path / "symlink-dest"
    dest.mkdir()
    (dest / "release-manifest.json").symlink_to(outside)
    problems = download_model.verify(dest)
    assert any("must not be a symlink" in problem for problem in problems)

    dest2 = tmp_path / "no-repo-id"
    _make_snapshot(dest2, _core_files(), repo_id=None)
    assert any(
        "missing repo_id" in problem
        for problem in download_model.verify(
            dest2, expected_repo="perplexity-ai/pplx-decider-flash-v1.3"
        )
    )
    assert download_model.main(["--verify-only", "--dest", str(dest2)]) == 1


def test_verify_only_and_repo_mismatch(tmp_path):
    missing = tmp_path / "missing"
    assert download_model.main(["--verify-only", "--dest", str(missing)]) == 1
    assert not missing.exists()

    base_files = _core_files()
    dest = tmp_path / "snap"
    _make_snapshot(dest, base_files)
    assert download_model.main(["--verify-only", "--dest", str(dest)]) == 0
    assert (
        download_model.main(
            [
                "--verify-only",
                "--dest",
                str(dest),
                "--expected-manifest-sha256",
                "f" * 64,
            ]
        )
        == 1
    )

    dest2 = tmp_path / "snap2"
    _make_snapshot(dest2, base_files, repo_id="someone/else")
    assert download_model.main(["--verify-only", "--dest", str(dest2)]) == 1


def test_parity_verifies_manifest_before_importing_reference_source(
    tmp_path, capsys
):
    checkpoint = tmp_path / "checkpoint"
    source_dir = checkpoint / "source" / "src" / "pplx_decider"
    source_dir.mkdir(parents=True)
    marker = tmp_path / "executed"
    (source_dir / "__init__.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('imported')\n"
        "raise RuntimeError('must not be imported before verification')\n",
        encoding="utf-8",
    )
    (checkpoint / "release-manifest.json").write_text(
        json.dumps(
            {
                "repo_id": "perplexity-ai/pplx-decider-flash-v1.3",
                "files": {
                    "config.json": {
                        "bytes": 1,
                        "sha256": hashlib.sha256(b"x").hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    before_path = list(sys.path)
    output = tmp_path / "out.json"
    rc = parity.main(
        [
            "--model-path",
            str(checkpoint),
            "--output",
            str(output),
            "--device",
            "cpu",
        ]
    )
    assert rc != 0
    assert not marker.exists()
    assert not output.exists()
    assert sys.path == before_path
    assert "verification failed" in capsys.readouterr().err.lower()


def test_parity_exit_code_tracks_tolerance_and_writes_result(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "source" / "src" / "pplx_decider").mkdir(parents=True)
    monkeypatch.setattr(
        parity,
        "verify_checkpoint",
        lambda checkpoint, expected_manifest_sha256=None: [],
    )
    monkeypatch.setattr(
        parity, "compute_reference_scores", lambda checkpoint, device, prompts: [0.5, 0.2, 0.1]
    )
    monkeypatch.setattr(
        parity,
        "compute_cliboaid_scores",
        lambda checkpoint, device: [0.5005, 0.2, 0.1],
    )
    output = tmp_path / "out.json"
    assert (
        parity.main(
            [
                "--model-path",
                str(checkpoint),
                "--output",
                str(output),
                "--device",
                "cpu",
                "--tolerance",
                "0.01",
            ]
        )
        == 0
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["passed"] is True
    assert result["max_abs_diff"] < 0.01

    monkeypatch.setattr(
        parity,
        "compute_cliboaid_scores",
        lambda checkpoint, device: [0.6, 0.2, 0.1],
    )
    assert (
        parity.main(
            [
                "--model-path",
                str(checkpoint),
                "--output",
                str(output),
                "--device",
                "cpu",
                "--tolerance",
                "0.01",
            ]
        )
        == 1
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["passed"] is False
    assert result["max_abs_diff"] > 0.01


def test_reference_module_does_not_mutate_sys_path_or_leave_alias(tmp_path):
    package = tmp_path / "source" / "src" / "pplx_decider"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from .sub import VALUE\n", encoding="utf-8"
    )
    (package / "sub.py").write_text("VALUE = 42\n", encoding="utf-8")
    before = list(sys.path)
    with parity._reference_module(tmp_path / "source" / "src") as module:
        assert module.VALUE == 42
        assert list(sys.path) == before
    assert list(sys.path) == before
    assert not any(
        name == parity.REFERENCE_MODULE_ALIAS
        or name.startswith(parity.REFERENCE_MODULE_ALIAS + ".")
        for name in sys.modules
    )
