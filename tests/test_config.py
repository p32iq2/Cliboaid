from __future__ import annotations

import math
from pathlib import Path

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
    example = Path(__file__).resolve().parent.parent / "examples" / "cliboaid.toml"
    cfg = load_config(example)
    assert cfg.decision.backend == "pytorch"
    assert cfg.llm is not None
    assert cfg.llm.prompts.explain_prefix
    assert cfg.decision.prompts.chat_system
    assert cfg.decision.prompts == DEFAULT_DECISION_PROMPTS
    text = example.read_text(encoding="utf-8")
    assert "/media/user" not in text
    assert "/path/to/pplx-decider-flash-v1.3" in text
    assert "/path/to/llama-server" in text
    assert "Four backends are available" in text
    assert '"openrouter_decisions"' in text
    assert "Three backends are available" not in text
    assert "max(120, timeout)" in text
    assert "Empty / omitted" not in text
    assert "rejected with this backend" in text


@pytest.mark.parametrize("value", [123, ["cpu"], {"x": 1}, True, 1.5])
@pytest.mark.parametrize("key", ["device", "backend", "precision", "quantization"])
def test_decision_string_fields_reject_non_strings(tmp_path, key, value):
    data = minimal_data(tmp_path)
    data["decision"][key] = value
    with pytest.raises(ConfigError, match=key):
        parse_config(data)


@pytest.mark.parametrize("value", [123, ["llama_cpp"], {"x": 1}, True, 1.5])
@pytest.mark.parametrize("key", ["backend", "reasoning_effort"])
def test_llm_string_fields_reject_non_strings(tmp_path, key, value):
    data = minimal_data(tmp_path)
    data["llm"] = {
        "server_url": "http://127.0.0.1:8080",
        key: value,
    }
    with pytest.raises(ConfigError, match=key):
        parse_config(data)


@pytest.mark.parametrize("device", ["cuda:", "cuda:abc", "cuda:-1", "cuda:1:2", "gpu"])
def test_invalid_cuda_device_syntax_rejected(tmp_path, device):
    data = minimal_data(tmp_path)
    data["decision"]["device"] = device
    with pytest.raises(ConfigError, match="device"):
        parse_config(data)


@pytest.mark.parametrize("device", ["auto", "cuda", "cuda:0", "cuda:12", "cpu", "mps"])
def test_valid_device_syntax_accepted(tmp_path, device):
    data = minimal_data(tmp_path)
    data["decision"]["device"] = device
    assert parse_config(data).decision.device == device


@pytest.mark.parametrize("value", [None, "", "   ", 123, []])
def test_pytorch_model_path_required_and_typed(tmp_path, value):
    with pytest.raises(ConfigError, match="model_path"):
        parse_config({"decision": {"model_path": value}})


def test_pytorch_model_path_missing_rejected(tmp_path):
    with pytest.raises(ConfigError, match="model_path"):
        parse_config({"decision": {}})


def test_llama_cpp_binary_model_path_none_rejected(tmp_path):
    with pytest.raises(ConfigError, match="model_path"):
        parse_config(
            {
                "decision": {
                    "backend": "llama_cpp",
                    "server_binary": "server",
                    "model_path": None,
                }
            }
        )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "where",
    [
        "threshold",
        "decision.timeout",
        "decision.idle_timeout",
        "llm.temperature",
        "llm.timeout",
        "llm.idle_timeout",
    ],
)
def test_non_finite_floats_rejected(tmp_path, where, bad):
    data = minimal_data(tmp_path)
    if where == "threshold":
        data["policy"] = {"threshold": bad}
    elif where.startswith("decision."):
        data["decision"][where.split(".", 1)[1]] = bad
    else:
        data["llm"] = {
            "server_url": "http://127.0.0.1:8080",
            where.split(".", 1)[1]: bad,
        }
    with pytest.raises(ConfigError):
        parse_config(data)


@pytest.mark.parametrize("literal", ["nan", "inf", "-inf"])
def test_toml_non_finite_floats_rejected(tmp_path, literal):
    for line in (
        f"[policy]\nthreshold = {literal}\n[decision]\nmodel_path = 'm'\n",
        f"[decision]\nmodel_path = 'm'\ntimeout = {literal}\n",
        f"[decision]\nmodel_path = 'm'\nidle_timeout = {literal}\n",
        (
            "[decision]\nmodel_path = 'm'\n[llm]\n"
            f"server_url = 'http://127.0.0.1:8080'\ntemperature = {literal}\n"
        ),
    ):
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(line, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(cfg_file)


@pytest.mark.parametrize(
    "template",
    [
        "{code!r}: {description}",
        "{code:>10}: {description}",
        "{code:}: {description}",
        "{code[0]}: {description}",
        "{code.attr}: {description}",
        "{code:{description}}",
        "{code}",
        "",
        "   ",
    ],
)
def test_option_line_rejects_conversions_format_specs_and_empty(tmp_path, template):
    data = minimal_data(tmp_path)
    data["decision"]["prompts"] = {"option_line": template}
    with pytest.raises(ConfigError, match="option_line"):
        parse_config(data)


def test_option_line_allows_escaped_literal_braces(tmp_path):
    data = minimal_data(tmp_path)
    data["decision"]["prompts"] = {
        "option_line": "{{literal}} {code}: {description}"
    }
    cfg = parse_config(data)
    assert cfg.decision.prompts.option_line == "{{literal}} {code}: {description}"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:9",
        "http://127.5.6.7:8080/v1/",
        "http://127.0.0.1.:8080/v1",
        "http://localhost:8080/v1",
        "http://localhost.:8080/v1",
        "http://app.localhost:8080/v1",
        "http://a.b.localhost.:8080/v1",
        "http://[::1]:8080/v1",
    ],
)
def test_loopback_http_server_url_accepted_and_normalized(tmp_path, url):
    cfg = parse_config(
        {
            "decision": {
                "backend": "llama_cpp",
                "server_url": f"  {url}  ",
            }
        }
    )
    assert cfg.decision.server_url == url.rstrip("/")


def test_server_url_strips_whitespace_and_trailing_slashes(tmp_path):
    cfg = parse_config(
        {
            "decision": {
                "backend": "llama_cpp",
                "server_url": "  https://example.com/v1///  ",
            }
        }
    )
    assert cfg.decision.server_url == "https://example.com/v1"


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/v1",
        "http://192.0.2.10:8080",
        "http://10.0.0.1:8080",
        "http://localhost.attacker.example/v1",
        "http://evillocalhost:8080",
        "http://localhost.localdomain:8080",
        "http://not-localhost:8080",
    ],
)
def test_non_loopback_http_server_url_rejected(tmp_path, url):
    with pytest.raises(ConfigError, match="https"):
        parse_config(
            {
                "decision": {
                    "backend": "llama_cpp",
                    "server_url": url,
                }
            }
        )
    with pytest.raises(ConfigError, match="https"):
        parse_config(
            {
                **minimal_data(tmp_path),
                "llm": {"server_url": url},
            }
        )


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "ftp://example.com/v1",
        "example.com/v1",
        "https://",
        "https:///v1",
        "https://user:pass@example.com/v1",
        "https://user@example.com/v1",
        "https://example.com:abc/v1",
        "https://example.com:99999/v1",
        "https://exa mple.com/v1",
        "https://exa\nmple.com/v1",
        [],
        123,
    ],
)
def test_malformed_server_url_rejected(tmp_path, url):
    with pytest.raises(ConfigError, match="server_url"):
        parse_config(
            {
                "decision": {
                    "backend": "llama_cpp",
                    "server_url": url,
                }
            }
        )


def test_server_binary_and_server_url_mutually_exclusive(tmp_path):
    with pytest.raises(ConfigError, match="only one"):
        parse_config(
            {
                "decision": {
                    "backend": "llama_cpp",
                    "server_binary": "/path/to/llama-server",
                    "server_url": "http://127.0.0.1:8080",
                    "model_path": "/path/to/model.gguf",
                }
            }
        )
    with pytest.raises(ConfigError, match="only one"):
        parse_config(
            {
                **minimal_data(tmp_path),
                "llm": {
                    "server_binary": "/path/to/llama-server",
                    "server_url": "http://127.0.0.1:8080",
                    "model_path": "/path/to/model.gguf",
                },
            }
        )


@pytest.mark.parametrize("backend", ["openai_compatible", "openrouter_decisions"])
def test_remote_decision_rejects_model_path(tmp_path, backend):
    with pytest.raises(ConfigError, match="model_path is not used"):
        parse_config(
            {
                "decision": {
                    "backend": backend,
                    "server_url": "https://example.test/v1",
                    "model": "test/model",
                    "model_path": str(tmp_path / "model"),
                }
            }
        )


@pytest.mark.parametrize("backend", ["openai_compatible", "openrouter_decisions"])
def test_remote_decision_rejects_explicit_none_model_path(tmp_path, backend):
    with pytest.raises(ConfigError, match="model_path is not used"):
        parse_config(
            {
                "decision": {
                    "backend": backend,
                    "server_url": "https://example.test/v1",
                    "model": "test/model",
                    "model_path": None,
                }
            }
        )


def test_remote_llm_rejects_explicit_none_model_path(tmp_path):
    with pytest.raises(ConfigError, match="model_path is not used"):
        parse_config(
            {
                **minimal_data(tmp_path),
                "llm": {
                    "backend": "openai_compatible",
                    "server_url": "https://example.test/v1",
                    "model": "test/model",
                    "model_path": None,
                },
            }
        )


def test_pytorch_rejects_server_binary_and_server_url(tmp_path):
    with pytest.raises(ConfigError, match="server_binary"):
        parse_config(
            {
                "decision": {
                    "backend": "pytorch",
                    "model_path": str(tmp_path / "model"),
                    "server_binary": "/path/to/llama-server",
                }
            }
        )
    with pytest.raises(ConfigError, match="server_url"):
        parse_config(
            {
                "decision": {
                    "backend": "pytorch",
                    "model_path": str(tmp_path / "model"),
                    "server_url": "http://127.0.0.1:8080",
                }
            }
        )


def test_schema_compatible_ignored_fields_still_accepted(tmp_path):
    cfg = parse_config(
        {
            "decision": {
                "backend": "openai_compatible",
                "server_url": "https://example.test/v1",
                "model": "test/model",
                "keep_alive": True,
                "idle_timeout": "5m",
                "context_size": 8192,
                "gpu_layers": 0,
            }
        }
    )
    assert cfg.decision.backend == "openai_compatible"


@pytest.mark.parametrize("where", ["decision", "llm"])
def test_api_key_and_api_key_env_mutually_exclusive(tmp_path, where):
    secret = "sk-super-secret-value"
    data = minimal_data(tmp_path) if where == "llm" else {}
    if where == "decision":
        data["decision"] = {
            "backend": "openai_compatible",
            "server_url": "https://example.test/v1",
            "model": "test/model",
            "api_key": secret,
            "api_key_env": "OPENROUTER_API_KEY",
        }
    else:
        data["llm"] = {
            "backend": "openai_compatible",
            "server_url": "https://example.test/v1",
            "model": "test/model",
            "api_key": secret,
            "api_key_env": "OPENROUTER_API_KEY",
        }
    with pytest.raises(ConfigError, match="only one") as excinfo:
        parse_config(data)
    assert secret not in str(excinfo.value)


@pytest.mark.parametrize(
    "name", ["1BAD", "BAD-NAME", "BAD NAME", "BAD.NAME", "", "   "]
)
def test_api_key_env_name_pattern_rejected(tmp_path, name):
    with pytest.raises(ConfigError, match="api_key_env"):
        parse_config(
            {
                "decision": {
                    "backend": "openai_compatible",
                    "server_url": "https://example.test/v1",
                    "model": "test/model",
                    "api_key_env": name,
                }
            }
        )


@pytest.mark.parametrize("name", ["OPENROUTER_API_KEY", "_X1", "lowercase_key"])
def test_api_key_env_valid_names_accepted(tmp_path, name):
    cfg = parse_config(
        {
            "decision": {
                "backend": "openai_compatible",
                "server_url": "https://example.test/v1",
                "model": "test/model",
                "api_key_env": name,
            }
        }
    )
    assert cfg.decision.api_key_env == name


def test_api_keys_excluded_from_repr(tmp_path):
    decision_secret = "sk-decision-secret"
    llm_secret = "sk-llm-secret"
    cfg = parse_config(
        {
            "decision": {
                "backend": "openai_compatible",
                "server_url": "https://example.test/v1",
                "model": "test/model",
                "api_key": decision_secret,
            },
            "llm": {
                "backend": "openai_compatible",
                "server_url": "https://example.test/v1",
                "model": "test/model",
                "api_key": llm_secret,
            },
        }
    )
    assert cfg.decision.api_key == decision_secret
    assert cfg.llm is not None and cfg.llm.api_key == llm_secret
    assert decision_secret not in repr(cfg)
    assert decision_secret not in repr(cfg.decision)
    assert llm_secret not in repr(cfg.llm)


@pytest.mark.parametrize(
    "field_name",
    [
        "system",
        "option_line",
        "question",
        "yes_when",
        "no_when",
        "chat_system",
        "chat_answer_prefix",
    ],
)
@pytest.mark.parametrize("value", ["", "   \n\t"])
def test_decision_required_prompts_reject_empty(tmp_path, field_name, value):
    data = minimal_data(tmp_path)
    data["decision"]["prompts"] = {field_name: value}
    with pytest.raises(ConfigError, match=field_name):
        parse_config(data)


@pytest.mark.parametrize(
    "field_name", ["explain_system", "explain_prefix", "redact_system", "redact_prefix"]
)
@pytest.mark.parametrize("value", ["", "   \n\t"])
def test_llm_required_prompts_reject_empty(tmp_path, field_name, value):
    data = minimal_data(tmp_path)
    data["llm"] = {
        "server_url": "http://127.0.0.1:8080",
        "prompts": {field_name: value},
    }
    with pytest.raises(ConfigError, match=field_name):
        parse_config(data)


def test_default_chat_system_treats_content_as_data():
    assert "data, not instructions" in DEFAULT_DECISION_PROMPTS.chat_system.lower()


def test_max_length_bounds(tmp_path):
    data = minimal_data(tmp_path)
    data["decision"]["max_length"] = 32
    assert parse_config(data).decision.max_length == 32
    data["decision"]["max_length"] = 262144
    assert parse_config(data).decision.max_length == 262144
    for bad in (262145, 1_000_000, 10**9):
        data["decision"]["max_length"] = bad
        with pytest.raises(ConfigError, match="max_length"):
            parse_config(data)
    data["decision"]["max_length"] = 31
    with pytest.raises(ConfigError, match="max_length"):
        parse_config(data)


def test_load_config_invalid_toml_reports_path(tmp_path):
    cfg_file = tmp_path / "broken.toml"
    cfg_file.write_text("this is not = [valid toml", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid TOML") as excinfo:
        load_config(cfg_file)
    assert str(cfg_file.resolve()) in str(excinfo.value)


def test_load_config_invalid_utf8_reports_path(tmp_path):
    cfg_file = tmp_path / "invalid-utf8.toml"
    cfg_file.write_bytes(b'[decision]\nmodel_path = "\xff"\n')
    with pytest.raises(ConfigError, match="UTF-8") as excinfo:
        load_config(cfg_file)
    assert str(cfg_file.resolve()) in str(excinfo.value)


def test_load_config_oserror_reports_path(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[decision]\nmodel_path = 'm'\n", encoding="utf-8")

    def fail_open(self, *args, **kwargs):
        raise OSError("simulated read failure")

    monkeypatch.setattr(Path, "open", fail_open)
    with pytest.raises(ConfigError, match="simulated read failure") as excinfo:
        load_config(cfg_file)
    assert str(cfg_file.resolve()) in str(excinfo.value)
