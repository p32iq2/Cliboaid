from __future__ import annotations

import pytest

from cliboaid import ConfigError, load_config, parse_config
from cliboaid.config import DEFAULT_DECISION_PROMPTS, DEFAULT_LLM_PROMPTS


def minimal_data(tmp_path):
    return {
        "decision": {
            "model_path": str(tmp_path / "model"),
        }
    }


def test_minimal_config_defaults(tmp_path):
    cfg = parse_config(minimal_data(tmp_path))
    assert cfg.threshold == 0.5
    assert cfg.decision.backend == "pytorch"
    assert cfg.decision.quantization == "none"
    assert cfg.decision.precision == "auto"
    assert cfg.decision.keep_alive is True
    assert cfg.decision.idle_timeout == 300.0
    assert cfg.decision.prompts == DEFAULT_DECISION_PROMPTS
    assert cfg.llm is None


def test_prompt_overrides_merge_with_defaults(tmp_path):
    data = minimal_data(tmp_path)
    data["decision"]["prompts"] = {
        "state_prefix": "INPUT>\n",
        "question": "Is this secret?",
        "yes_when": "yes because secret",
        "no_when": "no because benign",
        "option_line": "{code}) {description}",
    }
    cfg = parse_config(data)
    assert cfg.decision.prompts.state_prefix == "INPUT>\n"
    assert cfg.decision.prompts.question == "Is this secret?"
    assert cfg.decision.prompts.yes_when == "yes because secret"
    assert cfg.decision.prompts.no_when == "no because benign"
    assert cfg.decision.prompts.option_line == "{code}) {description}"
    # Unspecified fields retain defaults.
    assert cfg.decision.prompts.system == DEFAULT_DECISION_PROMPTS.system


def test_llm_disabled_allows_minimal_section(tmp_path):
    data = minimal_data(tmp_path)
    data["llm"] = {"enabled": False}
    cfg = parse_config(data)
    assert cfg.llm is None


def test_llm_present_defaults_and_prompt_overrides(tmp_path):
    data = minimal_data(tmp_path)
    data["llm"] = {
        "server_url": "http://127.0.0.1:8080/",
        "keep_alive": False,
        "idle_timeout": "90s",
        "prompts": {"explain_prefix": "WHY:\n"},
    }
    cfg = parse_config(data)
    assert cfg.llm is not None
    assert cfg.llm.model_path is None
    assert cfg.llm.server_url == "http://127.0.0.1:8080"
    assert cfg.llm.keep_alive is False
    assert cfg.llm.idle_timeout == 90.0
    assert cfg.llm.explain is True
    assert cfg.llm.redact is True
    assert cfg.llm.prompts.explain_prefix == "WHY:\n"
    assert cfg.llm.prompts.redact_prefix == DEFAULT_LLM_PROMPTS.redact_prefix


def test_duration_formats(tmp_path):
    data = minimal_data(tmp_path)
    data["decision"]["idle_timeout"] = "1m30s"
    assert parse_config(data).decision.idle_timeout == 90.0
    data["decision"]["idle_timeout"] = "250ms"
    assert parse_config(data).decision.idle_timeout == pytest.approx(0.25)
    data["decision"]["idle_timeout"] = 12
    assert parse_config(data).decision.idle_timeout == 12.0


def test_invalid_duration_rejected(tmp_path):
    data = minimal_data(tmp_path)
    data["decision"]["idle_timeout"] = "soon"
    with pytest.raises(ConfigError):
        parse_config(data)


def test_relative_paths_resolved_against_config_dir(tmp_path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[decision]\nmodel_path = "models/decider"\n', encoding="utf-8"
    )
    cfg = load_config(cfg_file)
    assert cfg.decision.model_path == str((tmp_path / "models" / "decider").resolve())


def test_unknown_keys_rejected(tmp_path):
    data = minimal_data(tmp_path)
    data["decision"]["mystery"] = 1
    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config(data)


def test_invalid_threshold_rejected(tmp_path):
    data = minimal_data(tmp_path)
    data["policy"] = {"threshold": 1.2}
    with pytest.raises(ConfigError):
        parse_config(data)


def test_invalid_option_template_rejected(tmp_path):
    data = minimal_data(tmp_path)
    data["decision"]["prompts"] = {"option_line": "{bad} {code} {description}"}
    with pytest.raises(ConfigError):
        parse_config(data)


def test_llm_requires_server(tmp_path):
    data = minimal_data(tmp_path)
    data["llm"] = {"enabled": True, "model_path": "model.gguf"}
    with pytest.raises(ConfigError, match="server_binary or llm.server_url"):
        parse_config(data)


def test_int8_requires_gpu(tmp_path):
    data = minimal_data(tmp_path)
    data["decision"].update({"quantization": "int8", "device": "cpu"})
    with pytest.raises(ConfigError, match="GPU"):
        parse_config(data)


def test_llama_cpp_decision_config(tmp_path):
    data = {
        "decision": {
            "backend": "llama_cpp",
            "server_url": "http://127.0.0.1:8080/",
            "timeout": 45,
            "prompts": {
                "chat_system": "SYS",
                "chat_answer_prefix": "ANS>",
            },
        }
    }
    cfg = parse_config(data)
    assert cfg.decision.backend == "llama_cpp"
    assert cfg.decision.model_path is None
    assert cfg.decision.server_url == "http://127.0.0.1:8080"
    assert cfg.decision.timeout == 45.0
    assert cfg.decision.prompts.chat_system == "SYS"
    assert cfg.decision.prompts.chat_answer_prefix == "ANS>"


def test_llama_cpp_decision_requires_server_and_model_with_binary(tmp_path):
    with pytest.raises(ConfigError):
        parse_config({"decision": {"backend": "llama_cpp"}})
    with pytest.raises(ConfigError, match="model_path"):
        parse_config({"decision": {"backend": "llama_cpp", "server_binary": "server"}})


def test_example_config_loads():
    from pathlib import Path

    example = Path(__file__).resolve().parent.parent / "examples" / "cliboaid.toml"
    cfg = load_config(example)
    assert cfg.decision.backend == "pytorch"
    assert cfg.llm is not None
    assert cfg.llm.prompts.explain_prefix
    assert cfg.decision.prompts.chat_system
