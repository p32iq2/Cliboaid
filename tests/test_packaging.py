from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD_ROOT = ROOT / "apps" / "cliboaid-guard"

BUILD_CODE = r"""
import json
import os
import sys

import setuptools.build_meta as build_meta

project_dir, dist_dir = sys.argv[1], sys.argv[2]
os.chdir(project_dir)
sdist = build_meta.build_sdist(dist_dir)
wheel = build_meta.build_wheel(dist_dir)
print(json.dumps({"sdist": sdist, "wheel": wheel}))
"""


def _load_toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _assert_bounded(requirements: list[str], names: tuple[str, ...]) -> None:
    for name in names:
        matches = [
            req for req in requirements if req.lower().startswith(name.lower() + ">=")
            or req.lower().startswith(name.lower() + ">")
            or req.lower().startswith(name.lower() + "=")
            or req.lower() == name.lower()
        ]
        assert matches, f"missing requirement for {name} in {requirements}"
        for req in matches:
            assert "<" in req, f"{name} requirement must have an upper bound: {req}"


def _setuptools_supports_pep639() -> bool:
    import setuptools

    major = int(setuptools.__version__.split(".")[0])
    return major >= 77


def _build_project(project_dir: Path, tmp_path: Path, label: str) -> tuple[Path, Path]:
    if not _setuptools_supports_pep639():
        pytest.skip("setuptools>=77 is required to build PEP 639 metadata")
    work = tmp_path / f"{label}-src"
    dist = tmp_path / f"{label}-dist"
    shutil.copytree(
        project_dir,
        work,
        ignore=shutil.ignore_patterns(
            ".git",
            "__pycache__",
            ".pytest_cache",
            "*.egg-info",
            "build",
            "dist",
            ".venv",
            ".cliboaid-env.toml",
        ),
    )
    result = subprocess.run(
        [sys.executable, "-c", BUILD_CODE, str(work), str(dist)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    sdist = dist / payload["sdist"]
    wheel = dist / payload["wheel"]
    assert sdist.is_file() and wheel.is_file()
    return sdist, wheel


def _tar_names(path: Path) -> set[str]:
    with tarfile.open(path, "r:gz") as archive:
        return set(archive.getnames())


def _wheel_names(path: Path) -> set[str]:
    with zipfile.ZipFile(path) as archive:
        return set(archive.namelist())


def _wheel_file(path: Path, name: str) -> str:
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if member == name:
                return archive.read(member).decode("utf-8")
    raise AssertionError(f"{name} not found in {path}")


def _extract_sdist(path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:gz") as archive:
        top_levels: set[str] = set()
        for member in archive.getmembers():
            parts = Path(member.name).parts
            if not parts:
                continue
            top_levels.add(parts[0])
            relative = Path(*parts[1:])
            if not relative.parts:
                continue
            target = dest / relative
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = archive.extractfile(member)
            assert extracted is not None
            target.write_bytes(extracted.read())
            if member.mode & 0o111:
                target.chmod(target.stat().st_mode | 0o111)
    assert len(top_levels) == 1, top_levels
    return dest


def test_base_install_does_not_require_local_model_dependencies():
    root = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert root["project"]["dependencies"] == []
    assert "pytorch" in root["project"]["optional-dependencies"]

    guard = tomllib.loads(
        (GUARD_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    deps = guard["project"]["dependencies"]
    assert "cliboaid>=0.1.0" in deps
    assert not any("cliboaid[" in dep for dep in deps)
    assert not any("pytorch" in dep for dep in deps)
    blocked_prefixes = (
        "torch",
        "transformers",
        "safetensors",
        "tokenizers",
        "accelerate",
        "pillow",
        "bitsandbytes",
    )
    assert not any(
        dep.lower().startswith(blocked_prefixes) for dep in deps
    )


def test_optional_extras_bounds_and_script_dependencies():
    root = _load_toml(ROOT / "pyproject.toml")
    extras = root["project"]["optional-dependencies"]
    pytorch = extras["pytorch"]
    _assert_bounded(
        pytorch,
        (
            "torch",
            "torchvision",
            "transformers",
            "safetensors",
            "tokenizers",
            "accelerate",
            "pillow",
            "huggingface-hub",
        ),
    )
    assert "transformers>=5.17,<5.18" in pytorch
    assert any(req.startswith("huggingface-hub") for req in pytorch)
    quantization = extras["quantization"]
    _assert_bounded(
        quantization,
        (
            "torch",
            "transformers",
            "safetensors",
            "tokenizers",
            "accelerate",
            "pillow",
            "huggingface-hub",
            "bitsandbytes",
        ),
    )
    assert any(req.startswith("huggingface-hub") for req in extras["download"])
    _assert_bounded(extras["download"], ("huggingface-hub",))
    _assert_bounded(
        extras["parity"],
        (
            "torch",
            "torchvision",
            "transformers",
            "safetensors",
            "tokenizers",
            "accelerate",
            "pillow",
            "huggingface-hub",
        ),
    )
    _assert_bounded(extras["dev"], ("pytest",))

    guard = _load_toml(GUARD_ROOT / "pyproject.toml")
    _assert_bounded(
        guard["project"]["dependencies"],
        ("PySide6-Essentials", "jeepney", "tomli-w"),
    )
    _assert_bounded(
        guard["project"]["optional-dependencies"]["dev"],
        ("pytest", "pytest-qt"),
    )


def test_pep639_license_metadata_and_legal_files():
    for path, project_name in (
        (ROOT / "pyproject.toml", "Cliboaid contributors"),
        (GUARD_ROOT / "pyproject.toml", "Cliboaid Guard contributors"),
    ):
        data = _load_toml(path)
        assert data["project"]["license"] == "Apache-2.0"
        assert data["project"]["license-files"]
        assert "LICENSE" in data["project"]["license-files"]
        assert not isinstance(data["project"]["license"], dict)
        requires = " ".join(data["build-system"]["requires"])
        assert "setuptools>=77" in requires
        license_text = (path.parent / "LICENSE").read_text(encoding="utf-8")
        assert f"Copyright 2026 {project_name}" in license_text
        assert "Apache License" in license_text
        assert "Alibaba Cloud" not in license_text

    root_data = _load_toml(ROOT / "pyproject.toml")
    assert "NOTICE" in root_data["project"]["license-files"]
    assert "THIRD_PARTY_NOTICES" in root_data["project"]["license-files"]
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    third_party = (ROOT / "THIRD_PARTY_NOTICES").read_text(encoding="utf-8")
    for text in (notice, third_party):
        assert "pplx" in text.lower()
        assert "Qwen/Qwen3.5-4B" in text
        assert "Apache" in text
    assert "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a" in third_party
    guard_data = _load_toml(GUARD_ROOT / "pyproject.toml")
    assert "NOTICE" in guard_data["project"]["license-files"]
    assert "THIRD_PARTY_NOTICES" in guard_data["project"]["license-files"]
    guard_notice = (GUARD_ROOT / "NOTICE").read_text(encoding="utf-8")
    guard_third = (GUARD_ROOT / "THIRD_PARTY_NOTICES").read_text(encoding="utf-8")
    assert (GUARD_ROOT / "NOTICE").is_file()
    assert (GUARD_ROOT / "THIRD_PARTY_NOTICES").is_file()
    assert "Qwen/Qwen3.5-4B" in guard_third
    assert "pplx" in guard_third.lower()
    assert "repository root" not in guard_notice
    assert "repository root" not in guard_third


def test_pytest_default_addopts_excludes_integration_and_llama():
    root = _load_toml(ROOT / "pyproject.toml")
    addopts = root["tool"]["pytest"]["ini_options"]["addopts"]
    assert "not integration" in addopts
    assert "not llama" in addopts


def test_root_sdist_and_wheel_artifacts(tmp_path):
    sdist, wheel = _build_project(ROOT, tmp_path, "root")
    tar_names = _tar_names(sdist)
    required_suffixes = (
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_NOTICES",
        "README.md",
        "docs/architecture.md",
        "docs/benchmarks.md",
        "examples/cliboaid.toml",
        "examples/cliboaid-guard-env.toml",
        "benchmarks/benchmark_decision.py",
        "benchmarks/cases.jsonl",
        "benchmarks/results/decision_bf16_vs_int8.json",
        "scripts/download_model.py",
        "scripts/check_reference_parity.py",
        "apps/cliboaid-guard/pyproject.toml",
        "apps/cliboaid-guard/MANIFEST.in",
        "apps/cliboaid-guard/LICENSE",
        "apps/cliboaid-guard/NOTICE",
        "apps/cliboaid-guard/THIRD_PARTY_NOTICES",
        "apps/cliboaid-guard/README.md",
        "apps/cliboaid-guard/docs/privacy.md",
        "apps/cliboaid-guard/docs/testing.md",
        "apps/cliboaid-guard/examples/config.toml",
        "apps/cliboaid-guard/src/cliboaid_guard/__init__.py",
        "apps/cliboaid-guard/src/cliboaid_guard/py.typed",
        "apps/cliboaid-guard/packaging/cliboaid-guard.desktop",
        "apps/cliboaid-guard/packaging/cliboaid-guard.svg",
    )
    for suffix in required_suffixes:
        assert any(
            name == suffix or name.endswith("/" + suffix) for name in tar_names
        ), f"{suffix} missing from root sdist"

    wheel_names = _wheel_names(wheel)
    assert any(name.endswith("cliboaid/py.typed") for name in wheel_names)
    assert any(name.endswith(".dist-info/licenses/LICENSE") for name in wheel_names)
    assert any(name.endswith(".dist-info/licenses/NOTICE") for name in wheel_names)
    assert any(
        name.endswith(".dist-info/licenses/THIRD_PARTY_NOTICES")
        for name in wheel_names
    )
    metadata_names = [n for n in wheel_names if n.endswith(".dist-info/METADATA")]
    assert metadata_names
    metadata = _wheel_file(wheel, metadata_names[0])
    assert "License-Expression: Apache-2.0" in metadata
    assert "License-File: LICENSE" in metadata


def test_guard_sdist_and_wheel_artifacts(tmp_path):
    assert (
        GUARD_ROOT / "src" / "cliboaid_guard" / "py.typed"
    ).is_file(), "Guard core agent must add src/cliboaid_guard/py.typed"
    sdist, wheel = _build_project(GUARD_ROOT, tmp_path, "guard")
    tar_names = _tar_names(sdist)
    for suffix in (
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_NOTICES",
        "README.md",
        "docs/privacy.md",
        "docs/testing.md",
        "examples/config.toml",
        "src/cliboaid_guard/py.typed",
        "packaging/cliboaid-guard.desktop",
        "packaging/cliboaid-guard.svg",
    ):
        assert any(
            name == suffix or name.endswith("/" + suffix) for name in tar_names
        ), f"{suffix} missing from Guard sdist"

    wheel_names = _wheel_names(wheel)
    assert any(name.endswith("cliboaid_guard/__init__.py") for name in wheel_names)
    assert any(name.endswith("cliboaid_guard/__main__.py") for name in wheel_names)
    assert any(name.endswith("cliboaid_guard/py.typed") for name in wheel_names)
    assert any(
        name.endswith(".dist-info/licenses/LICENSE") for name in wheel_names
    )
    assert any(name.endswith(".dist-info/licenses/NOTICE") for name in wheel_names)
    assert any(
        name.endswith(".dist-info/licenses/THIRD_PARTY_NOTICES")
        for name in wheel_names
    )
    assert any("cliboaid-guard.desktop" in name for name in wheel_names)
    assert any("cliboaid-guard.svg" in name for name in wheel_names)
    entry_points = [
        name for name in wheel_names if name.endswith(".dist-info/entry_points.txt")
    ]
    assert entry_points
    assert "cliboaid-guard = cliboaid_guard.__main__:main" in _wheel_file(
        wheel, entry_points[0]
    )
    metadata_names = [n for n in wheel_names if n.endswith(".dist-info/METADATA")]
    assert metadata_names
    metadata = _wheel_file(wheel, metadata_names[0])
    assert "License-Expression: Apache-2.0" in metadata


def test_root_sdist_is_self_contained_and_rebuilds(tmp_path):
    sdist, _wheel = _build_project(ROOT, tmp_path, "root-self-contained")
    extracted = _extract_sdist(sdist, tmp_path / "extracted")
    assert (extracted / "tests" / "test_packaging.py").is_file()
    assert (extracted / "install.sh").is_file()
    assert (extracted / "apps" / "cliboaid-guard" / "pyproject.toml").is_file()
    assert (
        extracted / "apps" / "cliboaid-guard" / "src" / "cliboaid_guard" / "__init__.py"
    ).is_file()
    assert (
        extracted / "apps" / "cliboaid-guard" / "src" / "cliboaid_guard" / "py.typed"
    ).is_file()
    assert (
        extracted / "apps" / "cliboaid-guard" / "packaging" / "cliboaid-guard.desktop"
    ).is_file()
    assert (extracted / "apps" / "cliboaid-guard" / "docs" / "privacy.md").is_file()
    assert (
        extracted / "apps" / "cliboaid-guard" / "examples" / "config.toml"
    ).is_file()

    rebuilt_sdist, rebuilt_wheel = _build_project(extracted, tmp_path, "rebuilt-root")
    guard_sdist, guard_wheel = _build_project(
        extracted / "apps" / "cliboaid-guard", tmp_path, "rebuilt-guard"
    )
    assert rebuilt_sdist.is_file() and rebuilt_wheel.is_file()
    assert guard_sdist.is_file() and guard_wheel.is_file()
    assert any(
        name.endswith("cliboaid/py.typed") for name in _wheel_names(rebuilt_wheel)
    )
    assert any(
        name.endswith("cliboaid_guard/py.typed") for name in _wheel_names(guard_wheel)
    )


def test_base_import_and_local_model_error_without_optional_dependencies():
    code = r"""
import sys

BLOCKED = {
    "torch", "torchvision", "transformers", "safetensors",
    "tokenizers", "accelerate", "PIL", "bitsandbytes",
}

class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(
                f"No module named {fullname!r}", name=fullname
            )
        return None

sys.meta_path.insert(0, Blocker())

import cliboaid

assert "torch" not in sys.modules

remote_cfg = cliboaid.parse_config(
    {
        "decision": {
            "backend": "openai_compatible",
            "server_url": "https://openrouter.ai/api/v1",
            "model": "test/model",
            "api_key": "sk-test",
        }
    }
)
with cliboaid.Detector(remote_cfg) as detector:
    assert detector.config.decision.backend == "openai_compatible"
assert "torch" not in sys.modules

local_cfg = cliboaid.parse_config(
    {"decision": {"backend": "pytorch", "model_path": "/nonexistent/model"}}
)
with cliboaid.Detector(local_cfg) as detector:
    try:
        detector.score("password")
    except cliboaid.MissingDependencyError as exc:
        message = str(exc)
        assert "pytorch" in message, message
        assert "pip install" in message, message
    else:
        raise AssertionError("expected MissingDependencyError")
"""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT / "src") + (
        os.pathsep + existing if existing else ""
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
