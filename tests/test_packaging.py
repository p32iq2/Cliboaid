from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_base_install_does_not_require_local_model_dependencies():
    root = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert root["project"]["dependencies"] == []
    assert "pytorch" in root["project"]["optional-dependencies"]

    guard = tomllib.loads(
        (ROOT / "apps" / "cliboaid-guard" / "pyproject.toml").read_text(
            encoding="utf-8"
        )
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
