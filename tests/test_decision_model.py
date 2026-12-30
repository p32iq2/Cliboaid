from __future__ import annotations

import json
import string
import sys
import time
import types
from types import SimpleNamespace

import pytest

from cliboaid import (
    BackendError,
    ConfigError,
    DetectorClosedError,
    InputTooLongError,
    MissingDependencyError,
    ModelLoadError,
    parse_config,
)
from cliboaid.config import DEFAULT_DECISION_PROMPTS
from cliboaid.decision import PplxDecisionModel


class FakeEngine:
    instances: list["FakeEngine"] = []
    fail_next = False

    def __init__(self, model_path, *, device, precision, quantization, max_length):
        if FakeEngine.fail_next:
            FakeEngine.fail_next = False
            raise RuntimeError("boom")
        self.args = (model_path, device, precision, quantization, max_length)
        self.closed = False
        self.calls = []
        self.result = 0.75
        FakeEngine.instances.append(self)

    def score(self, content, *, context, prompts):
        self.calls.append((content, context))
        return self.result

    def close(self):
        self.closed = True


def make_model(tmp_path, **overrides):
    cfg = parse_config(
        {
            "decision": {
                "model_path": str(tmp_path / "model"),
                **overrides,
            }
        }
    )
    return PplxDecisionModel(cfg.decision)


def test_empty_input_does_not_load_engine(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path)
    assert model.score("   \n") == 0.0
    assert FakeEngine.instances == []
    model.close()


def test_score_passes_context_and_prompts(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path, precision="bf16", quantization="none", max_length=4096)
    try:
        assert model.score("secret", context="clipboard") == 0.75
    finally:
        model.close()
    inst = FakeEngine.instances[0]
    assert inst.calls == [("secret", "clipboard")]
    assert inst.args[1:] == ("auto", "bf16", "none", 4096)


def test_idle_unload_and_reload(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path, keep_alive=True, idle_timeout=0.05)
    try:
        assert model.score("first") == 0.75
        assert len(FakeEngine.instances) == 1
        assert FakeEngine.instances[0].closed is False
        time.sleep(0.15)
        assert FakeEngine.instances[0].closed is True
        assert model.score("second") == 0.75
        assert len(FakeEngine.instances) == 2
    finally:
        model.close()
    assert FakeEngine.instances[-1].closed is True


def test_keep_alive_false_unloads_after_each_call(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path, keep_alive=False)
    model.score("first")
    assert FakeEngine.instances[0].closed is True
    model.score("second")
    assert len(FakeEngine.instances) == 2
    model.close()


def test_load_failure_can_be_retried(tmp_path, monkeypatch):
    FakeEngine.instances = []
    FakeEngine.fail_next = True
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        model.score("first")
    assert model.score("second") == 0.75
    model.close()


def test_closed_model_rejects_use_without_resurrecting_engine(tmp_path, monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path)
    assert model.score("first") == 0.75
    engine = FakeEngine.instances[0]
    model.close()
    assert model.closed
    assert engine.closed
    for content in ("second", "   \n"):
        with pytest.raises(DetectorClosedError):
            model.score(content)
    assert len(FakeEngine.instances) == 1
    model.close()
    assert len(FakeEngine.instances) == 1


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -0.01, 1.01, True, "0.5"],
)
def test_invalid_engine_score_raises_backend_error(tmp_path, monkeypatch, value):
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FakeEngine)
    model = make_model(tmp_path)
    try:
        assert model.score("first") == 0.75
        FakeEngine.instances[0].result = value
        with pytest.raises(BackendError):
            model.score("second")
    finally:
        model.close()


def test_unload_failure_keeps_retryable_state_and_clears_cache(tmp_path, monkeypatch):
    instances = []
    cache_calls = []

    class FlakyCloseEngine(FakeEngine):
        failures_remaining = 1

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_attempts = 0
            instances.append(self)

        def close(self):
            self.close_attempts += 1
            if type(self).failures_remaining > 0:
                type(self).failures_remaining -= 1
                raise RuntimeError("close failed")
            self.closed = True

    # Keep the shared base class list isolated for other tests.
    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FlakyCloseEngine)
    monkeypatch.setattr(
        "cliboaid.decision._clear_accelerator_cache",
        lambda: cache_calls.append("cleared"),
    )
    model = make_model(tmp_path, keep_alive=True, idle_timeout=0.05)
    try:
        assert model.score("first") == 0.75
        assert len(instances) == 1
        deadline = time.monotonic() + 3.0
        while (
            instances[0].close_attempts < 1 or not cache_calls
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert instances[0].close_attempts == 1
        assert instances[0].closed is False
        assert model._engine is None
        assert instances[0] in model._pending_close
        assert cache_calls
        assert model.score("second") == 0.75
        assert len(instances) == 2
    finally:
        model.close()
    assert instances[0].closed is True
    assert instances[0].close_attempts == 2
    assert instances[-1].closed is True
    assert model._pending_close == []


def test_close_surfaces_unload_failure_and_retries(tmp_path, monkeypatch):
    instances = []
    cache_calls = []

    class FailTwiceEngine(FakeEngine):
        failures_remaining = 2

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_attempts = 0
            instances.append(self)

        def close(self):
            self.close_attempts += 1
            if type(self).failures_remaining > 0:
                type(self).failures_remaining -= 1
                raise RuntimeError("close failed")
            self.closed = True

    FakeEngine.instances = []
    monkeypatch.setattr("cliboaid.decision.PplxEngine", FailTwiceEngine)
    monkeypatch.setattr(
        "cliboaid.decision._clear_accelerator_cache",
        lambda: cache_calls.append("cleared"),
    )
    model = make_model(tmp_path)
    assert model.score("first") == 0.75
    engine = instances[0]

    with pytest.raises(RuntimeError, match="close failed"):
        model.close()
    assert model.closed is True
    with pytest.raises(DetectorClosedError):
        model.score("second")
    assert engine.close_attempts == 1

    with pytest.raises(RuntimeError, match="close failed"):
        model.close()
    assert engine.close_attempts == 2

    model.close()
    assert engine.closed is True
    assert engine.close_attempts == 3
    model.close()
    assert engine.close_attempts == 3
    assert cache_calls
    assert model._pending_close == []


def test_clear_accelerator_cache_calls_mps_empty_cache(monkeypatch):
    import torch

    import cliboaid.decision as decision_module

    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps"))
    decision_module._clear_accelerator_cache()
    assert calls == ["mps"]


def _valid_codes() -> list[str]:
    codes: list[str] = list(string.ascii_uppercase)
    for first in string.ascii_uppercase:
        for second in string.ascii_uppercase:
            if len(codes) >= 255:
                break
            codes.append(first + second)
        if len(codes) >= 255:
            break
    return codes[:255]


def _make_fake_checkpoint(tmp_path):
    from cliboaid import _pplx_engine as engine_module

    checkpoint = tmp_path / "model"
    checkpoint.mkdir(parents=True)
    codes = _valid_codes()
    token_ids = list(range(1, 256))
    joint = dict(engine_module.EXPECTED_JOINT_CONFIG)
    decision_config = {
        "attention_mode": "noncausal_full_attention",
        "pooling": "last",
        "model_type": "qwen3_5",
        "temperature": 1.5,
        "codes": codes,
        "token_ids": token_ids,
    }
    config = {
        "architectures": ["Qwen3_5Model"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "vocab_size": 1000,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 1024,
            "layer_types": ["linear_attention", "full_attention"],
        },
    }
    files = {
        "joint_config.json": joint,
        "decision_config.json": decision_config,
        "config.json": config,
        "processor_config.json": {"processor_class": "Fake"},
        "tokenizer_config.json": {"tokenizer_class": "Fake"},
    }
    for name, data in files.items():
        (checkpoint / name).write_text(json.dumps(data), encoding="utf-8")
    (checkpoint / "tokenizer.json").write_text("{}", encoding="utf-8")
    (checkpoint / "chat_template.jinja").write_text("template", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"")
    (checkpoint / "readout.safetensors").write_bytes(b"")
    return checkpoint, files


def _load_engine_module():
    from cliboaid import _pplx_engine as engine_module

    return engine_module


def _mutate_json(checkpoint, name, mutate):
    path = checkpoint / name
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _fake_loader_environment(monkeypatch, engine_module, checkpoint, token_ids):
    import torch

    codes = _valid_codes()
    token_to_code = dict(zip(token_ids, codes, strict=True))
    token_to_code[engine_module.MARKER] = 999

    class FakeTokenizer:
        all_special_tokens = [engine_module.MARKER, engine_module.SEPARATOR]
        pad_token_id = 0
        chat_template = "template"
        padding_side = "right"

        def encode(self, text, add_special_tokens=False):
            code_map = dict(zip(codes, token_ids, strict=True))
            if text in code_map:
                return [code_map[text]]
            if text == engine_module.MARKER:
                return [999]
            if text == engine_module.SEPARATOR:
                return [998]
            return [1, 2]

        def convert_ids_to_tokens(self, token_id):
            reverse = {token_id: code for code, token_id in zip(codes, token_ids, strict=True)}
            reverse[999] = engine_module.MARKER
            reverse[998] = engine_module.SEPARATOR
            return reverse.get(token_id, "<token>")

    processor = SimpleNamespace(tokenizer=FakeTokenizer())

    class FakeAutoProcessor:
        calls = []

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            cls.calls.append((path, kwargs))
            return processor

    class FakeBackbone:
        def __init__(self):
            self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=64))
            self.language_model = SimpleNamespace(
                register_forward_pre_hook=lambda *args, **kwargs: None
            )

        def requires_grad_(self, value):
            return self

        def eval(self):
            return self

        def to(self, device):
            self.device = device
            return self

    class FakeModel:
        calls = []

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            cls.calls.append((path, kwargs))
            return FakeBackbone()

    def fake_load_file(path):
        return {"weight": torch.zeros((engine_module.MAX_OPTIONS, 64), dtype=torch.float32)}

    monkeypatch.setattr(engine_module, "AutoProcessor", FakeAutoProcessor)
    monkeypatch.setattr(engine_module, "_backbone_class", lambda: FakeModel)
    monkeypatch.setattr(engine_module, "load_file", fake_load_file)
    return FakeAutoProcessor, FakeModel


def test_engine_full_init_passes_safe_loader_flags(tmp_path, monkeypatch):
    import torch

    engine_module = _load_engine_module()
    checkpoint, files = _make_fake_checkpoint(tmp_path)
    token_ids = files["decision_config.json"]["token_ids"]
    fake_processor, fake_model = _fake_loader_environment(
        monkeypatch, engine_module, checkpoint, token_ids
    )
    engine = engine_module.PplxEngine(
        checkpoint, device="cpu", precision="fp32", quantization="none", max_length=256
    )
    try:
        assert engine.temperature == 1.5
        assert engine.codes == _valid_codes()
        assert engine.dtype is torch.float32
        assert len(fake_processor.calls) == 1
        processor_kwargs = fake_processor.calls[0][1]
        assert processor_kwargs["use_safetensors"] is True
        assert processor_kwargs["trust_remote_code"] is False
        assert processor_kwargs["local_files_only"] is True
        assert len(fake_model.calls) == 1
        model_kwargs = fake_model.calls[0][1]
        assert model_kwargs["use_safetensors"] is True
        assert model_kwargs["trust_remote_code"] is False
        assert model_kwargs["local_files_only"] is True
        assert model_kwargs["dtype"] is torch.float32
    finally:
        engine.close()


def test_engine_requires_exact_safetensors_or_valid_index(tmp_path):
    engine_module = _load_engine_module()
    checkpoint, _ = _make_fake_checkpoint(tmp_path)
    (checkpoint / "model.safetensors").unlink()
    (checkpoint / "model-00001-of-00002.safetensors").write_bytes(b"")
    with pytest.raises(ModelLoadError, match="SafeTensors"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    index = {
        "weight_map": {
            "some.weight": "../escape.safetensors",
        }
    }
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    with pytest.raises(ModelLoadError, match="shard filename"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    index = {"weight_map": {"some.weight": "missing.safetensors"}}
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    with pytest.raises(ModelLoadError, match="missing shard"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    (checkpoint / "shard-1.safetensors").write_bytes(b"")
    index = {"weight_map": {"some.weight": "shard-1.safetensors"}}
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    engine_module._validate_weight_files(checkpoint)


def test_engine_validates_present_index_even_with_single_weights_file(tmp_path):
    engine_module = _load_engine_module()
    checkpoint, _ = _make_fake_checkpoint(tmp_path)
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "missing.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ModelLoadError, match="missing shard"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    (checkpoint / "shard-1.safetensors").write_bytes(b"")
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "shard-1.safetensors"}}), encoding="utf-8"
    )
    engine_module._validate_weight_files(checkpoint)


def test_engine_rejects_falsy_unsafe_config_values(tmp_path):
    engine_module = _load_engine_module()
    for key in ("auto_map", "quantization_config"):
        for value in ({}, [], 0, False, None, ""):
            with pytest.raises(ModelLoadError, match=key):
                engine_module._reject_unsafe_config("config.json", {key: value})
            with pytest.raises(ModelLoadError, match=key):
                engine_module._reject_unsafe_config(
                    "config.json", {"text_config": {key: value}}
                )
    checkpoint, _ = _make_fake_checkpoint(tmp_path)
    _mutate_json(
        checkpoint,
        "config.json",
        lambda data: data["text_config"].__setitem__("auto_map", {}),
    )
    with pytest.raises(ModelLoadError, match="auto_map"):
        engine_module.PplxEngine(checkpoint, device="cpu")


def test_engine_rejects_empty_chat_template_file(tmp_path):
    engine_module = _load_engine_module()
    checkpoint, _ = _make_fake_checkpoint(tmp_path / "zero")
    (checkpoint / "chat_template.jinja").write_text("", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="chat template"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "whitespace")
    (checkpoint / "chat_template.jinja").write_text("  \n\t", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="chat template"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "embedded_empty_file")
    (checkpoint / "chat_template.jinja").write_text("", encoding="utf-8")
    _mutate_json(
        checkpoint,
        "tokenizer_config.json",
        lambda data: data.__setitem__("chat_template", "{{ messages }}"),
    )
    tokenizer_config = json.loads(
        (checkpoint / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    with pytest.raises(ModelLoadError, match="chat template"):
        engine_module._validate_chat_template(checkpoint, tokenizer_config)

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "embedded_no_file")
    (checkpoint / "chat_template.jinja").unlink()
    _mutate_json(
        checkpoint,
        "tokenizer_config.json",
        lambda data: data.__setitem__("chat_template", "{{ messages }}"),
    )
    tokenizer_config = json.loads(
        (checkpoint / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    engine_module._validate_chat_template(checkpoint, tokenizer_config)


def test_engine_config_json_validation(tmp_path):
    engine_module = _load_engine_module()

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "notdict")
    (checkpoint / "config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="JSON object"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "automap")
    _mutate_json(
        checkpoint,
        "config.json",
        lambda data: data["text_config"].__setitem__("auto_map", {"X": "remote"}),
    )
    with pytest.raises(ModelLoadError, match="auto_map"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "quant")
    _mutate_json(
        checkpoint,
        "config.json",
        lambda data: data.__setitem__("quantization_config", {"load_in_8bit": True}),
    )
    with pytest.raises(ModelLoadError, match="quantization_config"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    for index, (key, value) in enumerate(
        [
            ("hidden_size", 10**9),
            ("hidden_size", 0),
            ("num_hidden_layers", 10**6),
            ("vocab_size", 10**9),
            ("intermediate_size", -1),
        ]
    ):
        checkpoint, _ = _make_fake_checkpoint(tmp_path / f"dim{index}")
        _mutate_json(
            checkpoint,
            "config.json",
            lambda data, key=key, value=value: data["text_config"].__setitem__(key, value),
        )
        with pytest.raises(ModelLoadError, match=key):
            engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "missingdim")
    _mutate_json(
        checkpoint,
        "config.json",
        lambda data: data["text_config"].pop("vocab_size"),
    )
    with pytest.raises(ModelLoadError, match="vocab_size"):
        engine_module.PplxEngine(checkpoint, device="cpu")


def test_engine_joint_decision_and_template_validation(tmp_path):
    engine_module = _load_engine_module()

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "offset")
    _mutate_json(
        checkpoint,
        "joint_config.json",
        lambda data: data.__setitem__("readout_offset", 1),
    )
    with pytest.raises(ModelLoadError, match="readout_offset"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "booloffset")
    _mutate_json(
        checkpoint,
        "joint_config.json",
        lambda data: data.__setitem__("readout_offset", False),
    )
    with pytest.raises(ModelLoadError, match="readout_offset"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "missingkey")
    _mutate_json(
        checkpoint,
        "joint_config.json",
        lambda data: data.pop("usage"),
    )
    with pytest.raises(ModelLoadError, match="missing key"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "notemp")
    _mutate_json(
        checkpoint,
        "decision_config.json",
        lambda data: data.pop("temperature"),
    )
    with pytest.raises(ModelLoadError, match="temperature"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    for index, value in enumerate([0, -1, float("nan"), "1.0", True]):
        checkpoint, _ = _make_fake_checkpoint(tmp_path / f"badtemp{index}")
        _mutate_json(
            checkpoint,
            "decision_config.json",
            lambda data, value=value: data.__setitem__("temperature", value),
        )
        with pytest.raises(ModelLoadError, match="temperature"):
            engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "mismatch")
    _mutate_json(
        checkpoint,
        "decision_config.json",
        lambda data: data.__setitem__("model_type", "other_model"),
    )
    with pytest.raises(ModelLoadError, match="model_type"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "tokrange")
    _mutate_json(
        checkpoint,
        "decision_config.json",
        lambda data: data["token_ids"].__setitem__(0, 999999),
    )
    with pytest.raises(ModelLoadError, match="vocabulary"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "noprocessor")
    (checkpoint / "processor_config.json").unlink()
    with pytest.raises(ModelLoadError, match="processor_config.json"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "notemplate")
    (checkpoint / "chat_template.jinja").unlink()
    with pytest.raises(ModelLoadError, match="chat template"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, _ = _make_fake_checkpoint(tmp_path / "embeddedtemplate")
    (checkpoint / "chat_template.jinja").unlink()
    _mutate_json(
        checkpoint,
        "tokenizer_config.json",
        lambda data: data.__setitem__("chat_template", "{{ messages }}"),
    )
    engine_module._validate_chat_template(
        checkpoint,
        json.loads((checkpoint / "tokenizer_config.json").read_text(encoding="utf-8")),
    )


def test_engine_wraps_processor_and_readout_errors(tmp_path, monkeypatch):
    import torch

    engine_module = _load_engine_module()
    checkpoint, files = _make_fake_checkpoint(tmp_path / "processor")
    token_ids = files["decision_config.json"]["token_ids"]

    class BrokenProcessor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            raise OSError("bad processor")

    monkeypatch.setattr(engine_module, "AutoProcessor", BrokenProcessor)
    with pytest.raises(ModelLoadError, match="Failed to load processor"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    class MissingProcessor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            raise ImportError("No module named 'PIL'")

    monkeypatch.setattr(engine_module, "AutoProcessor", MissingProcessor)
    with pytest.raises(MissingDependencyError, match="pytorch"):
        engine_module.PplxEngine(checkpoint, device="cpu")

    checkpoint, files = _make_fake_checkpoint(tmp_path / "readout")
    token_ids = files["decision_config.json"]["token_ids"]
    _fake_loader_environment(monkeypatch, engine_module, checkpoint, token_ids)

    def bad_load_file(path):
        raise OSError("corrupt readout")

    monkeypatch.setattr(engine_module, "load_file", bad_load_file)
    with pytest.raises(ModelLoadError, match="readout"):
        engine_module.PplxEngine(checkpoint, device="cpu", precision="fp32")

    monkeypatch.setattr(
        engine_module,
        "load_file",
        lambda path: {"weight": torch.zeros((2, 2), dtype=torch.float32)},
    )
    with pytest.raises(ModelLoadError, match="shape"):
        engine_module.PplxEngine(checkpoint, device="cpu", precision="fp32")


def test_engine_device_precision_quantization_validation(monkeypatch):
    import torch

    engine_module = _load_engine_module()
    for bad in ("cuda:", "cuda:abc", "cudafoo", "gpu", "cuda:-1", ""):
        with pytest.raises(ConfigError):
            engine_module._resolve_device(bad)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ModelLoadError):
        engine_module._resolve_device("cuda")
    with pytest.raises(ModelLoadError):
        engine_module._resolve_device("cuda:0")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert engine_module._resolve_device("cuda") == torch.device("cuda")
    assert engine_module._resolve_device("cuda:1") == torch.device("cuda:1")
    with pytest.raises(ModelLoadError):
        engine_module._resolve_device("cuda:2")

    with pytest.raises(ConfigError):
        engine_module._resolve_dtype("int4", torch.device("cpu"))

    cuda = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert engine_module._resolve_dtype("auto", cuda) is torch.float16
    assert engine_module._resolve_dtype("bf16", cuda) is torch.float16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert engine_module._resolve_dtype("auto", cuda) is torch.bfloat16
    assert engine_module._resolve_dtype("bf16", cuda) is torch.bfloat16
    assert engine_module._resolve_dtype("bf16", torch.device("mps")) is torch.float16

    with pytest.raises(ConfigError):
        engine_module._validate_quantization("int4", cuda, torch.float16)
    with pytest.raises(ConfigError, match="mps"):
        engine_module._validate_quantization("int8", torch.device("mps"), torch.float16)
    with pytest.raises(ConfigError):
        engine_module._validate_quantization("int8", torch.device("cpu"), torch.float16)
    with pytest.raises(ConfigError):
        engine_module._validate_quantization("int8", cuda, torch.float32)
    engine_module._validate_quantization("int8", cuda, torch.float16)
    engine_module._validate_quantization("none", torch.device("cpu"), torch.float32)

    with pytest.raises(ConfigError):
        engine_module._validate_max_length(engine_module.MAX_MAX_LENGTH + 1)
    for bad_length in (0, -1, True, "10"):
        with pytest.raises(ConfigError):
            engine_module._validate_max_length(bad_length)
    assert engine_module._validate_max_length(engine_module.MAX_MAX_LENGTH) == (
        engine_module.MAX_MAX_LENGTH
    )


def test_engine_early_input_caps_before_tokenization():
    engine_module = _load_engine_module()
    engine = object.__new__(engine_module.PplxEngine)
    engine.max_length = 32
    max_chars = 32 * engine_module.MAX_INPUT_CHARS_PER_TOKEN
    with pytest.raises(InputTooLongError):
        engine._encode("a" * (max_chars + 1), None, DEFAULT_DECISION_PROMPTS)
    max_bytes = 32 * engine_module.MAX_INPUT_BYTES_PER_TOKEN
    emoji_count = max_bytes // 4 + 1
    assert emoji_count < max_chars
    with pytest.raises(InputTooLongError):
        engine._encode("😀" * emoji_count, None, DEFAULT_DECISION_PROMPTS)
    with pytest.raises(InputTooLongError):
        engine._check_input_bounds("a" * (max_chars // 2 + 1), "b" * (max_chars // 2 + 1))


def test_engine_escape_handles_context_end_and_special_tokens():
    engine_module = _load_engine_module()
    engine = object.__new__(engine_module.PplxEngine)
    engine._escapes = sorted(
        {
            engine_module.MARKER,
            engine_module.SEPARATOR,
            engine_module.CONTEXT_END,
            "<|custom|>",
        },
        key=len,
        reverse=True,
    )
    escaped = engine._escape(
        engine_module.CONTEXT_END
        + "x"
        + engine_module.MARKER
        + engine_module.SEPARATOR
        + "<|custom|>"
    )
    assert engine_module.CONTEXT_END not in escaped
    assert engine_module.MARKER not in escaped
    assert engine_module.SEPARATOR not in escaped
    assert "<|custom|>" not in escaped
    assert "pplx-decider-context-end" in escaped


def test_engine_context_text_guards_boundary_and_state_alteration():
    engine_module = _load_engine_module()
    engine = object.__new__(engine_module.PplxEngine)
    prompts = DEFAULT_DECISION_PROMPTS
    state = "State:\nsecret"

    class FakeProcessor:
        def __init__(self, transform):
            self.transform = transform

        def apply_chat_template(self, messages, **kwargs):
            text = messages[1]["content"][0]["text"]
            return self.transform(text)

    engine.processor = FakeProcessor(lambda text: "<sys>" + text + "</s>")
    context = engine._context_text(state, prompts)
    assert context == "<sys>" + state
    assert engine_module.CONTEXT_END not in context

    engine.processor = FakeProcessor(lambda text: "<sys>" + state + "</s>")
    with pytest.raises(ModelLoadError, match="boundary"):
        engine._context_text(state, prompts)

    engine.processor = FakeProcessor(
        lambda text: "<sys>" + text + engine_module.CONTEXT_END + "</s>"
    )
    with pytest.raises(ModelLoadError, match="boundary"):
        engine._context_text(state, prompts)

    engine.processor = FakeProcessor(
        lambda text: "<sys>"
        + state.upper()
        + engine_module.CONTEXT_END
        + "</s>"
    )
    with pytest.raises(ModelLoadError, match="altered"):
        engine._context_text(state, prompts)

    class RaisingProcessor:
        def apply_chat_template(self, messages, **kwargs):
            raise ValueError("template broken")

    engine.processor = RaisingProcessor()
    with pytest.raises(ModelLoadError, match="Failed to apply"):
        engine._context_text(state, prompts)


def test_local_model_download_hint_requires_revision(monkeypatch):
    import cliboaid.decision as decision_module

    monkeypatch.setattr(decision_module, "PplxEngine", None)
    monkeypatch.setitem(sys.modules, "cliboaid._pplx_engine", None)
    with pytest.raises(MissingDependencyError) as excinfo:
        decision_module._load_pplx_engine()
    assert "scripts/download_model.py --revision <commit>" in str(excinfo.value)


def test_bitsandbytes_config_missing_module_classification(monkeypatch):
    engine_module = _load_engine_module()

    for missing in ("bitsandbytes", "accelerate"):
        fake_transformers = types.ModuleType("transformers")

        class FakeBitsAndBytesConfig:
            def __init__(self, **kwargs):
                raise ImportError(f"No module named '{missing}'")

        fake_transformers.BitsAndBytesConfig = FakeBitsAndBytesConfig
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        with pytest.raises(MissingDependencyError) as excinfo:
            engine_module._bitsandbytes_config()
        message = str(excinfo.value)
        assert missing in message
        assert "cliboaid[pytorch,quantization]" in message

    fake_transformers = types.ModuleType("transformers")
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with pytest.raises(MissingDependencyError, match="bitsandbytes") as excinfo:
        engine_module._bitsandbytes_config()
    assert "cliboaid[pytorch,quantization]" in str(excinfo.value)


def test_engine_dependency_classification_for_int8(tmp_path, monkeypatch):
    import torch

    engine_module = _load_engine_module()
    monkeypatch.setattr(
        engine_module.importlib.util, "find_spec", lambda name: None
    )
    with pytest.raises(MissingDependencyError) as excinfo:
        engine_module._require_optional_module(
            "bitsandbytes",
            feature="quantization='int8'",
            install_hint=engine_module._QUANTIZATION_INSTALL_HINT,
        )
    assert "cliboaid[pytorch,quantization]" in str(excinfo.value)

    engine = object.__new__(engine_module.PplxEngine)
    engine.checkpoint = tmp_path
    engine.quantization = "int8"
    engine.dtype = torch.float16
    engine.device = torch.device("cpu")
    monkeypatch.setattr(engine_module, "_require_optional_module", lambda *a, **k: None)
    monkeypatch.setattr(engine_module, "_bitsandbytes_config", lambda: object())

    for missing in ("bitsandbytes", "accelerate"):
        class MissingModel:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                raise ImportError(f"No module named '{missing}'")

        monkeypatch.setattr(engine_module, "_backbone_class", lambda cls=MissingModel: cls)
        with pytest.raises(MissingDependencyError) as excinfo:
            engine._load_backbone()
        assert "cliboaid[pytorch,quantization]" in str(excinfo.value)

    class FailingModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            raise OSError("bad weights")

    monkeypatch.setattr(engine_module, "_backbone_class", lambda: FailingModel)
    engine.quantization = "none"
    with pytest.raises(ModelLoadError, match="Failed to load model"):
        engine._load_backbone()

    class ImportFailingModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            raise ImportError("No module named 'torchvision'")

    monkeypatch.setattr(engine_module, "_backbone_class", lambda: ImportFailingModel)
    with pytest.raises(MissingDependencyError, match="pytorch"):
        engine._load_backbone()

    class TransferFailingModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return SimpleNamespace(to=lambda device: (_ for _ in ()).throw(RuntimeError("move failed")))

    monkeypatch.setattr(engine_module, "_backbone_class", lambda: TransferFailingModel)
    with pytest.raises(ModelLoadError, match="move model"):
        engine._load_backbone()

    def raise_import():
        raise ImportError("No module named 'transformers.models.qwen3_5'")

    monkeypatch.setattr(engine_module, "_backbone_class", raise_import)
    with pytest.raises(MissingDependencyError, match="pytorch"):
        engine._load_backbone()
