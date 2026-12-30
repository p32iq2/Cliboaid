"""Self-contained inference engine for pplx-decider protocol v4 (text mode).

Adapted from Perplexity's Apache-2.0 ``pplx_decider`` reference package
(protocol.py / model.py / types.py, revision pinned by the checkpoint's
release-manifest.json). Only the single-question ``noul`` path needed by
Cliboaid is implemented, with all prompt text supplied by configuration.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import string
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoProcessor
from transformers.masking_utils import create_recurrent_attention_mask

from .config import DecisionPrompts
from .errors import (
    ConfigError,
    InputTooLongError,
    MissingDependencyError,
    ModelLoadError,
)

MAX_OPTIONS = 255
MARKER = "<|fim_suffix|>"
SEPARATOR = "<|fim_middle|>"
CONTEXT_END = "\u0000pplx-decider-context-end\u0000"
DEFAULT_MAX_LENGTH = 32768
MAX_MAX_LENGTH = 262144
# Early pre-tokenization caps, expressed per configured token position.
MAX_INPUT_CHARS_PER_TOKEN = 16
MAX_INPUT_BYTES_PER_TOKEN = 32

MAX_HIDDEN_SIZE = 32768
MAX_LAYERS = 512
MAX_VOCAB_SIZE = 1_000_000
MAX_INTERMEDIATE_SIZE = 262144
MAX_ATTENTION_HEADS = 1024
MAX_HEAD_DIM = 1024
MAX_POSITION_EMBEDDINGS = 1_048_576

REQUIRED_FILES = (
    "config.json",
    "decision_config.json",
    "joint_config.json",
    "processor_config.json",
    "readout.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)

EXPECTED_JOINT_CONFIG: dict[str, Any] = {
    "version": 4,
    "template": "joint-chunked-readout-v1",
    "marker": MARKER,
    "readout_offset": 0,
    "max_questions": None,
    "max_length": None,
    "usage": "nonpadding_joint_sequence_including_template_and_image_positions",
    "separator": SEPARATOR,
}

_DIMENSION_BOUNDS: dict[str, tuple[int, int]] = {
    "hidden_size": (1, MAX_HIDDEN_SIZE),
    "intermediate_size": (1, MAX_INTERMEDIATE_SIZE),
    "num_hidden_layers": (1, MAX_LAYERS),
    "num_attention_heads": (1, MAX_ATTENTION_HEADS),
    "num_key_value_heads": (1, MAX_ATTENTION_HEADS),
    "num_heads": (1, MAX_ATTENTION_HEADS),
    "head_dim": (1, MAX_HEAD_DIM),
    "vocab_size": (1, MAX_VOCAB_SIZE),
    "max_position_embeddings": (1, MAX_POSITION_EMBEDDINGS),
    "num_position_embeddings": (1, MAX_POSITION_EMBEDDINGS),
    "linear_conv_kernel_dim": (1, 1024),
    "linear_key_head_dim": (1, MAX_HEAD_DIM),
    "linear_num_key_heads": (1, MAX_ATTENTION_HEADS),
    "linear_num_value_heads": (1, MAX_ATTENTION_HEADS),
    "linear_value_head_dim": (1, MAX_HEAD_DIM),
    "out_hidden_size": (1, MAX_HIDDEN_SIZE),
    "depth": (1, MAX_LAYERS),
    "in_channels": (1, 16),
    "patch_size": (1, 1024),
    "spatial_merge_size": (1, 64),
    "temporal_patch_size": (1, 64),
    "mtp_num_hidden_layers": (0, 64),
}

_CUDA_DEVICE_RE = re.compile(r"cuda(?::(\d+))?")
_PYTORCH_INSTALL_HINT = (
    'pip install "cliboaid[pytorch]" (or pip install -e ".[pytorch]")'
)
_QUANTIZATION_INSTALL_HINT = (
    'pip install "cliboaid[pytorch,quantization]" '
    '(or pip install -e ".[pytorch,quantization]")'
)


def _enable_noncausal_full_attention(text_model: torch.nn.Module) -> None:
    """Make full-attention layers attend to the whole non-padding sequence."""

    def mask_inputs(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Any, Any]:
        if args:
            raise ValueError("The noncausal mask hook requires keyword inputs")
        if kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
            raise ValueError("Noncausal classification does not support a KV cache")
        embeddings = kwargs.get("inputs_embeds")
        if embeddings is None:
            embeddings = module.embed_tokens(kwargs["input_ids"])
        padding = kwargs.get("attention_mask")
        if padding is None:
            padding = torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.bool)
        if isinstance(padding, dict):
            return args, kwargs
        kwargs["attention_mask"] = {
            "full_attention": padding[:, None, None, :].bool(),
            "linear_attention": create_recurrent_attention_mask(
                config=module.config, inputs_embeds=embeddings, attention_mask=padding
            ),
        }
        return args, kwargs

    text_model.register_forward_pre_hook(mask_inputs, with_kwargs=True)


def _resolve_device(preference: str) -> torch.device:
    if not isinstance(preference, str) or not preference:
        raise ConfigError(
            "decision.device must be 'auto', 'cpu', 'mps', 'cuda', or 'cuda:N'"
        )
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "mps":
        mps = getattr(torch.backends, "mps", None)
        if not (mps is not None and mps.is_available()):
            raise ModelLoadError("Requested device 'mps', but MPS is not available")
        return torch.device("mps")
    match = _CUDA_DEVICE_RE.fullmatch(preference)
    if match is not None:
        if not torch.cuda.is_available():
            raise ModelLoadError(f"Requested device {preference!r}, but CUDA/ROCm is not available")
        index_text = match.group(1)
        if index_text is not None:
            index = int(index_text)
            try:
                count = int(torch.cuda.device_count())
            except Exception:
                count = 0
            if count > 0 and index >= count:
                raise ModelLoadError(
                    f"Requested device {preference!r}, but only {count} CUDA device(s) are available"
                )
            try:
                return torch.device(f"cuda:{index}")
            except (RuntimeError, ValueError, AssertionError) as exc:
                raise ConfigError(f"Invalid CUDA device {preference!r}: {exc}") from None
        return torch.device("cuda")
    raise ConfigError(
        f"Unsupported device: {preference!r}; expected 'auto', 'cpu', 'mps', 'cuda', or 'cuda:N'"
    )


def _cuda_supports_bf16() -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def _resolve_dtype(precision: str, device: torch.device) -> torch.dtype:
    if precision not in {"auto", "bf16", "fp16", "fp32"}:
        raise ConfigError("decision.precision must be 'auto', 'bf16', 'fp16', or 'fp32'")
    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        if device.type == "cuda":
            return torch.bfloat16 if _cuda_supports_bf16() else torch.float16
        if device.type == "mps":
            # MPS bfloat16 support varies by OS/PyTorch build; fall back to fp16.
            return torch.float16
        return torch.bfloat16
    if device.type == "cuda":
        return torch.bfloat16 if _cuda_supports_bf16() else torch.float16
    return torch.float32


def _validate_quantization(
    quantization: str, device: torch.device, dtype: torch.dtype
) -> None:
    if quantization not in {"none", "int8"}:
        raise ConfigError("decision.quantization must be 'none' or 'int8'")
    if quantization != "int8":
        return
    if device.type != "cuda":
        raise ConfigError(
            f"decision.quantization='int8' requires a CUDA/ROCm GPU device; "
            f"{device.type!r} is not supported"
        )
    if dtype == torch.float32:
        raise ConfigError(
            "bitsandbytes int8 quantization requires bf16, fp16, or auto precision"
        )


def _validate_max_length(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError("decision.max_length must be an integer")
    if not 1 <= value <= MAX_MAX_LENGTH:
        raise ConfigError(
            f"decision.max_length must be between 1 and {MAX_MAX_LENGTH} (got {value})"
        )
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelLoadError(f"Could not read {path}: {exc}") from None
    if not isinstance(parsed, dict):
        raise ModelLoadError(f"{path} must contain a JSON object")
    return parsed


def _reject_unsafe_config(name: str, data: dict[str, Any]) -> None:
    stack: list[Any] = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if "auto_map" in item:
                raise ModelLoadError(
                    f"{name} contains an unsupported auto_map entry; dynamic/remote code is disabled"
                )
            if "quantization_config" in item:
                raise ModelLoadError(
                    f"{name} contains an unexpected quantization_config; "
                    "configure decision.quantization explicitly"
                )
            stack.extend(
                value for value in item.values() if isinstance(value, (dict, list))
            )
        elif isinstance(item, list):
            stack.extend(value for value in item if isinstance(value, (dict, list)))


def _validate_weight_files(checkpoint: Path) -> None:
    single = checkpoint / "model.safetensors"
    index_path = checkpoint / "model.safetensors.index.json"
    has_single = single.is_file()
    has_index = index_path.is_file()
    if not has_single and not has_index:
        raise ModelLoadError(
            f"Model directory {checkpoint} requires model.safetensors or "
            "model.safetensors.index.json SafeTensors weights"
        )
    if not has_index:
        return
    index_data = _read_json(index_path)
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ModelLoadError(
            f"Invalid SafeTensors index {index_path}: missing non-empty weight_map"
        )
    checkpoint_root = checkpoint.resolve()
    for tensor_name, filename in weight_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ModelLoadError(f"Invalid tensor name in SafeTensors index {index_path}")
        if (
            not isinstance(filename, str)
            or not filename
            or not filename.endswith(".safetensors")
            or Path(filename).is_absolute()
            or len(Path(filename).parts) != 1
            or filename in {".", ".."}
        ):
            raise ModelLoadError(
                f"Invalid SafeTensors shard filename {filename!r} in {index_path}"
            )
        shard = checkpoint / filename
        try:
            shard_resolved = shard.resolve()
        except OSError as exc:
            raise ModelLoadError(f"Could not resolve SafeTensors shard {filename!r}: {exc}") from None
        if shard_resolved.parent != checkpoint_root:
            raise ModelLoadError(
                f"SafeTensors shard {filename!r} escapes the model directory {checkpoint}"
            )
        if not shard_resolved.is_file():
            raise ModelLoadError(
                f"SafeTensors index {index_path} references missing shard {filename!r}"
            )


def _validate_joint_config(protocol: dict[str, Any]) -> None:
    expected_keys = set(EXPECTED_JOINT_CONFIG)
    actual_keys = set(protocol)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ModelLoadError(
            "Unsupported decider checkpoint protocol in joint_config.json: "
            f"missing key(s) {missing}, unexpected key(s) {extra}"
        )
    for key, expected in EXPECTED_JOINT_CONFIG.items():
        actual = protocol[key]
        if key in {"version", "readout_offset"}:
            valid = (
                not isinstance(actual, bool)
                and isinstance(actual, int)
                and actual == expected
            )
        else:
            valid = actual == expected
        if not valid:
            raise ModelLoadError(
                f"Unsupported decider checkpoint protocol: joint_config.json "
                f"{key}={actual!r}, expected {expected!r}"
            )


def _validate_dimension_tree(node: Any, where: str) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            bounds = _DIMENSION_BOUNDS.get(key)
            if bounds is not None:
                minimum, maximum = bounds
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not minimum <= value <= maximum
                ):
                    raise ModelLoadError(
                        f"{where} dimension {key}={value!r} must be an integer in "
                        f"[{minimum}, {maximum}]"
                    )
            if isinstance(value, (dict, list)):
                _validate_dimension_tree(value, where)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                _validate_dimension_tree(item, where)


def _validate_model_config(model_config: dict[str, Any]) -> dict[str, int]:
    architectures = model_config.get("architectures")
    if not isinstance(architectures, list) or "Qwen3_5Model" not in architectures:
        raise ModelLoadError(
            f"Unsupported checkpoint architecture {architectures!r}; "
            "this engine supports Qwen3_5Model"
        )
    if model_config.get("model_type") != "qwen3_5":
        raise ModelLoadError(
            f"Unsupported checkpoint model_type {model_config.get('model_type')!r}; "
            "this engine supports model_type='qwen3_5'"
        )
    _validate_dimension_tree(model_config, "config.json")
    text_config = model_config.get("text_config")
    if not isinstance(text_config, dict):
        raise ModelLoadError("config.json is missing a text_config object")
    text_model_type = text_config.get("model_type")
    if text_model_type is not None and text_model_type != "qwen3_5_text":
        raise ModelLoadError(
            f"Unsupported text_config.model_type {text_model_type!r}; expected 'qwen3_5_text'"
        )
    required: dict[str, tuple[int, int]] = {
        "hidden_size": (1, MAX_HIDDEN_SIZE),
        "num_hidden_layers": (1, MAX_LAYERS),
        "vocab_size": (1, MAX_VOCAB_SIZE),
    }
    validated: dict[str, int] = {}
    for key, (minimum, maximum) in required.items():
        if key not in text_config:
            raise ModelLoadError(f"config.json text_config is missing required dimension {key}")
        value = text_config[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not minimum <= value <= maximum
        ):
            raise ModelLoadError(
                f"config.json text_config dimension {key}={value!r} must be an integer in "
                f"[{minimum}, {maximum}]"
            )
        validated[key] = value
    num_heads = text_config.get("num_attention_heads")
    num_kv_heads = text_config.get("num_key_value_heads")
    if (
        isinstance(num_heads, int)
        and not isinstance(num_heads, bool)
        and isinstance(num_kv_heads, int)
        and not isinstance(num_kv_heads, bool)
        and num_kv_heads > num_heads
    ):
        raise ModelLoadError(
            "config.json text_config num_key_value_heads must not exceed num_attention_heads"
        )
    layer_types = text_config.get("layer_types")
    if layer_types is not None:
        if (
            not isinstance(layer_types, list)
            or len(layer_types) != validated["num_hidden_layers"]
            or not all(isinstance(item, str) for item in layer_types)
        ):
            raise ModelLoadError(
                "config.json text_config.layer_types must list one type per hidden layer"
            )
    return validated


def _validate_decision_config(
    decision_config: dict[str, Any],
    *,
    model_type: str,
    vocab_size: int,
) -> tuple[float, list[str], list[int]]:
    if decision_config.get("attention_mode") != "noncausal_full_attention":
        raise ModelLoadError("Expected a noncausal_full_attention checkpoint")
    if decision_config.get("pooling", "last") != "last":
        raise ModelLoadError("Expected a checkpoint with per-position readouts (pooling='last')")
    decision_model_type = decision_config.get("model_type")
    if not isinstance(decision_model_type, str) or decision_model_type != model_type:
        raise ModelLoadError(
            f"Checkpoint decision_config.json model_type={decision_model_type!r} does not "
            f"match config.json model_type={model_type!r}"
        )
    if "temperature" not in decision_config:
        raise ModelLoadError("decision_config.json is missing required temperature")
    raw_temperature = decision_config["temperature"]
    if isinstance(raw_temperature, bool) or not isinstance(raw_temperature, (int, float)):
        raise ModelLoadError("Checkpoint temperature must be a positive finite number")
    temperature = float(raw_temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ModelLoadError("Checkpoint temperature must be positive and finite")

    codes = decision_config.get("codes")
    token_ids = decision_config.get("token_ids")
    if not isinstance(codes, list) or not isinstance(token_ids, list):
        raise ModelLoadError("Expected 255 answer codes and matching token ids in decision_config.json")
    if len(codes) != MAX_OPTIONS or len(token_ids) != MAX_OPTIONS:
        raise ModelLoadError("Expected 255 answer codes and matching token ids in decision_config.json")
    if not all(
        isinstance(code, str) and code and set(code) <= set(string.ascii_uppercase)
        for code in codes
    ):
        raise ModelLoadError("Unexpected answer codes in checkpoint")
    if not all(
        isinstance(token_id, int)
        and not isinstance(token_id, bool)
        and 0 <= token_id < vocab_size
        for token_id in token_ids
    ):
        raise ModelLoadError(
            "Checkpoint answer token ids must be integers within the model vocabulary"
        )
    return temperature, list(codes), list(token_ids)


def _validate_chat_template(checkpoint: Path, tokenizer_config: dict[str, Any]) -> None:
    template = tokenizer_config.get("chat_template")
    embedded = (
        isinstance(template, str) and bool(template.strip())
    ) or (isinstance(template, list) and bool(template))
    template_file = checkpoint / "chat_template.jinja"
    if template_file.is_file():
        try:
            file_ok = (
                template_file.stat().st_size > 0
                and bool(template_file.read_text(encoding="utf-8").strip())
            )
        except (OSError, UnicodeDecodeError) as exc:
            raise ModelLoadError(
                f"Could not read chat template {template_file}: {exc}"
            ) from None
        if not file_ok:
            # Transformers prefers the standalone template file over an
            # embedded tokenizer_config chat_template, so reject it outright.
            raise ModelLoadError(
                f"Model directory {checkpoint} has an empty chat template file "
                f"{template_file.name}; remove it or make it non-empty"
            )
    elif not embedded:
        raise ModelLoadError(
            f"Model directory {checkpoint} is missing a non-empty chat template "
            "(expected chat_template.jinja or tokenizer_config.json chat_template)"
        )


def _missing_dependency_name(
    exc: BaseException, candidates: set[str]
) -> str | None:
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        name = getattr(current, "name", None)
        if isinstance(current, ModuleNotFoundError) and isinstance(name, str):
            root = name.split(".", 1)[0]
            if root in candidates:
                return root
        text = str(current).lower()
        for candidate in candidates:
            if candidate in text and (
                isinstance(current, (ImportError, ModuleNotFoundError))
                or any(
                    marker in text
                    for marker in (
                        "no module named",
                        "not installed",
                        "requires",
                        "required",
                        "please install",
                        "missing",
                    )
                )
            ):
                return candidate
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
    return None


def _require_optional_module(
    module_name: str, *, feature: str, install_hint: str
) -> None:
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        spec = None
    if spec is None:
        raise MissingDependencyError(
            f"{module_name} is required for {feature}. Install the optional dependencies with: "
            f"{install_hint}"
        )


def _backbone_class() -> Any:
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    except ImportError as exc:
        missing = getattr(exc, "name", None)
        detail = f" (missing module: {missing})" if missing else ""
        raise MissingDependencyError(
            "The local PyTorch decision backend requires transformers>=5.17 with "
            f"Qwen3_5Model support{detail}. Install the optional dependencies with: "
            f"{_PYTORCH_INSTALL_HINT}"
        ) from exc
    return Qwen3_5Model


def _bitsandbytes_config() -> Any:
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise MissingDependencyError(
            "bitsandbytes is required for quantization='int8'. Install the optional "
            f"dependencies with: {_QUANTIZATION_INSTALL_HINT}"
        ) from exc
    try:
        return BitsAndBytesConfig(load_in_8bit=True)
    except Exception as exc:
        missing = _missing_dependency_name(exc, {"bitsandbytes", "accelerate"})
        if missing is not None:
            raise MissingDependencyError(
                f"{missing} is required for quantization='int8'. Install the optional "
                f"dependencies with: {_QUANTIZATION_INSTALL_HINT}"
            ) from exc
        raise ModelLoadError(
            f"Failed to configure bitsandbytes int8 quantization: {type(exc).__name__}: {exc}"
        ) from exc


def _load_processor(checkpoint: Path) -> Any:
    try:
        return AutoProcessor.from_pretrained(
            str(checkpoint),
            use_safetensors=True,
            trust_remote_code=False,
            local_files_only=True,
        )
    except ImportError as exc:
        missing = getattr(exc, "name", None)
        detail = f" (missing module: {missing})" if missing else ""
        raise MissingDependencyError(
            "The local PyTorch decision backend requires optional processor dependencies "
            f"that are not installed{detail}. Install them with: {_PYTORCH_INSTALL_HINT}"
        ) from exc
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load processor from {checkpoint}: {type(exc).__name__}: {exc}"
        ) from exc


def _load_readout_state(path: Path, *, hidden_size: int) -> dict[str, Any]:
    try:
        state = load_file(str(path))
    except ImportError as exc:
        raise MissingDependencyError(
            "The local PyTorch decision backend requires safetensors to load the "
            f"readout head. Install the optional dependencies with: {_PYTORCH_INSTALL_HINT}"
        ) from exc
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load readout weights {path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(state, dict):
        raise ModelLoadError(f"Readout checkpoint {path} did not contain a tensor mapping")
    weight = state.get("weight")
    if not torch.is_tensor(weight):
        raise ModelLoadError(f"Readout checkpoint {path} is missing the 'weight' tensor")
    if tuple(weight.shape) != (MAX_OPTIONS, hidden_size):
        raise ModelLoadError(
            f"Readout weight shape {tuple(weight.shape)} does not match expected "
            f"({MAX_OPTIONS}, {hidden_size})"
        )
    return state


def _escape_replacement(token: str) -> str:
    if token == CONTEXT_END:
        return "\uff3bpplx-decider-context-end\uff3d"
    escaped = token.replace("<", "＜").replace(">", "＞")
    if escaped == token:
        escaped = "＜" + escaped.replace("\u0000", "\ufffd") + "＞"
    return escaped


class PplxEngine:
    """Loaded pplx-decider-flash-v1.3 checkpoint for single-question noul scoring."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "auto",
        precision: str = "auto",
        quantization: str = "none",
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self.checkpoint = Path(model_path).expanduser()
        if not self.checkpoint.is_dir():
            raise ModelLoadError(f"Model directory not found: {self.checkpoint}")
        missing = [name for name in REQUIRED_FILES if not (self.checkpoint / name).is_file()]
        if missing:
            raise ModelLoadError(
                f"Model directory {self.checkpoint} is missing required files: {', '.join(missing)}"
            )
        _validate_weight_files(self.checkpoint)
        self.max_length = _validate_max_length(max_length)
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(precision, self.device)
        _validate_quantization(quantization, self.device, self.dtype)
        self.quantization = quantization

        joint_config = _read_json(self.checkpoint / "joint_config.json")
        _reject_unsafe_config("joint_config.json", joint_config)
        _validate_joint_config(joint_config)
        decision_config = _read_json(self.checkpoint / "decision_config.json")
        _reject_unsafe_config("decision_config.json", decision_config)
        model_config = _read_json(self.checkpoint / "config.json")
        _reject_unsafe_config("config.json", model_config)
        model_dims = _validate_model_config(model_config)
        tokenizer_config = _read_json(self.checkpoint / "tokenizer_config.json")
        _reject_unsafe_config("tokenizer_config.json", tokenizer_config)
        processor_config = _read_json(self.checkpoint / "processor_config.json")
        _reject_unsafe_config("processor_config.json", processor_config)
        _validate_chat_template(self.checkpoint, tokenizer_config)
        self.temperature, self.codes, token_ids = _validate_decision_config(
            decision_config,
            model_type=model_config["model_type"],
            vocab_size=model_dims["vocab_size"],
        )

        torch.backends.cuda.enable_cudnn_sdp(False)
        self.processor = _load_processor(self.checkpoint)
        try:
            self.processor.tokenizer.padding_side = "left"
            tokenizer = self.processor.tokenizer
        except Exception as exc:
            raise ModelLoadError(
                f"Loaded processor from {self.checkpoint} has no usable tokenizer: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        try:
            codes_match = all(
                tokenizer.encode(code, add_special_tokens=False) == [token_id]
                for code, token_id in zip(self.codes, token_ids, strict=True)
            )
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to validate checkpoint tokenizer answer codes: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not codes_match:
            raise ModelLoadError("Checkpoint answer codes differ from its tokenizer")

        self.marker_id = self._single_token(MARKER)
        self.separator_id = self._single_token(SEPARATOR)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        try:
            special_tokens = set(tokenizer.all_special_tokens)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to read tokenizer special tokens: {type(exc).__name__}: {exc}"
            ) from exc
        self._escapes = sorted(
            {*special_tokens, MARKER, SEPARATOR, CONTEXT_END}, key=len, reverse=True
        )

        self.backbone = self._load_backbone()
        try:
            self.backbone.requires_grad_(False).eval()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to initialize loaded model: {type(exc).__name__}: {exc}"
            ) from exc
        try:
            self._enable_noncausal_attention()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to configure noncausal attention: {type(exc).__name__}: {exc}"
            ) from exc

        hidden_size = model_dims["hidden_size"]
        readout_state = _load_readout_state(
            self.checkpoint / "readout.safetensors", hidden_size=hidden_size
        )
        try:
            self.readout = torch.nn.Linear(
                hidden_size, MAX_OPTIONS, bias=False, dtype=self.dtype
            )
            self.readout.load_state_dict(readout_state)
            self.readout.requires_grad_(False).eval().to(self.device)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to initialize readout head on {self.device}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _load_backbone(self) -> torch.nn.Module:
        try:
            model_class = _backbone_class()
        except MissingDependencyError:
            raise
        except ImportError as exc:
            missing = getattr(exc, "name", None)
            detail = f" (missing module: {missing})" if missing else ""
            raise MissingDependencyError(
                "The local PyTorch decision backend requires transformers>=5.17 with "
                f"Qwen3_5Model support{detail}. Install the optional dependencies with: "
                f"{_PYTORCH_INSTALL_HINT}"
            ) from exc
        common_kwargs = {
            "dtype": self.dtype,
            "attn_implementation": "sdpa",
            "use_safetensors": True,
            "trust_remote_code": False,
            "local_files_only": True,
        }
        if self.quantization == "int8":
            _require_optional_module(
                "bitsandbytes",
                feature="quantization='int8'",
                install_hint=_QUANTIZATION_INSTALL_HINT,
            )
            _require_optional_module(
                "accelerate",
                feature="quantization='int8'",
                install_hint=_QUANTIZATION_INSTALL_HINT,
            )
            try:
                quantization_config = _bitsandbytes_config()
            except MissingDependencyError:
                raise
            except ImportError as exc:
                missing = _missing_dependency_name(exc, {"bitsandbytes", "accelerate"})
                name = missing or getattr(exc, "name", None) or "bitsandbytes"
                raise MissingDependencyError(
                    f"{name} is required for quantization='int8'. Install the "
                    f"optional dependencies with: {_QUANTIZATION_INSTALL_HINT}"
                ) from exc
            try:
                model = model_class.from_pretrained(
                    str(self.checkpoint),
                    quantization_config=quantization_config,
                    device_map={"": str(self.device)},
                    **common_kwargs,
                )
            except Exception as exc:
                missing = _missing_dependency_name(exc, {"bitsandbytes", "accelerate"})
                if missing is not None:
                    raise MissingDependencyError(
                        f"{missing} is required for quantization='int8'. Install the "
                        f"optional dependencies with: {_QUANTIZATION_INSTALL_HINT}"
                    ) from exc
                if isinstance(exc, (ImportError, ModuleNotFoundError)):
                    missing_name = getattr(exc, "name", None) or "a required dependency"
                    raise MissingDependencyError(
                        f"{missing_name} is required for quantization='int8'. Install the "
                        f"optional dependencies with: {_QUANTIZATION_INSTALL_HINT}"
                    ) from exc
                raise ModelLoadError(
                    f"Failed to load int8 model: {type(exc).__name__}: {exc}"
                ) from exc
            return model

        try:
            model = model_class.from_pretrained(str(self.checkpoint), **common_kwargs)
        except Exception as exc:
            if isinstance(exc, (ImportError, ModuleNotFoundError)):
                missing_name = getattr(exc, "name", None) or "a required dependency"
                raise MissingDependencyError(
                    f"The local PyTorch decision backend could not import loading "
                    f"dependencies (missing: {missing_name}). Install them with: "
                    f"{_PYTORCH_INSTALL_HINT}"
                ) from exc
            raise ModelLoadError(f"Failed to load model: {type(exc).__name__}: {exc}") from exc
        try:
            return model.to(self.device)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to move model to device {self.device}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _enable_noncausal_attention(self) -> None:
        text_model = self.backbone.language_model
        _enable_noncausal_full_attention(text_model)

    def _single_token(self, token: str) -> int:
        tokenizer = self.processor.tokenizer
        try:
            ids = tokenizer.encode(token, add_special_tokens=False)
            returned = tokenizer.convert_ids_to_tokens(ids[0]) if len(ids) == 1 else None
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to resolve checkpoint token {token!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if len(ids) != 1 or returned != token:
            raise ModelLoadError(f"{token} must be a single tokenizer token")
        return ids[0]

    def _escape(self, value: str) -> str:
        value = value.replace(CONTEXT_END, _escape_replacement(CONTEXT_END))
        for token in self._escapes:
            if not token:
                continue
            value = value.replace(token, _escape_replacement(token))
        return value

    def _state_text(self, content: str, context: str | None, prompts: DecisionPrompts) -> str:
        if context:
            return (
                prompts.state_prefix
                + prompts.context_prefix
                + self._escape(context)
                + prompts.content_prefix
                + self._escape(content)
            )
        return prompts.state_prefix + self._escape(content)

    def _question_text(self, prompts: DecisionPrompts) -> str:
        no_when = self._escape(prompts.no_when or "No / false")
        yes_when = self._escape(prompts.yes_when or "Yes / true")
        options = "\n".join(
            prompts.option_line.format(code=code, description=description)
            for code, description in zip(self.codes[:2], [no_when, yes_when], strict=True)
        )
        question = self._escape(prompts.question or "Choose the best matching option.")
        return prompts.question_prefix + question + prompts.options_prefix + options

    def _context_text(self, state_text: str, prompts: DecisionPrompts) -> str:
        messages = [
            {"role": "system", "content": prompts.system},
            {
                "role": "user",
                "content": [{"type": "text", "text": state_text + CONTEXT_END}],
            },
        ]
        try:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to apply checkpoint chat template: {type(exc).__name__}: {exc}"
            ) from exc
        if text.count(CONTEXT_END) != 1:
            raise ModelLoadError("The tokenizer chat template produced an invalid context boundary")
        cut = text.index(CONTEXT_END)
        if not text[:cut].endswith(state_text):
            raise ModelLoadError("The tokenizer chat template altered the configured state text")
        return text[:cut]

    def _check_input_bounds(self, content: str, context: str | None) -> None:
        total_chars = len(content) + (len(context) if context else 0)
        max_chars = self.max_length * MAX_INPUT_CHARS_PER_TOKEN
        if total_chars > max_chars:
            raise InputTooLongError(
                f"Input is too long before tokenization ({total_chars} characters exceeds "
                f"early cap {max_chars} for max_length={self.max_length})"
            )
        total_bytes = len(content.encode("utf-8")) + (
            len(context.encode("utf-8")) if context else 0
        )
        max_bytes = self.max_length * MAX_INPUT_BYTES_PER_TOKEN
        if total_bytes > max_bytes:
            raise InputTooLongError(
                f"Input is too long before tokenization ({total_bytes} bytes exceeds "
                f"early cap {max_bytes} for max_length={self.max_length})"
            )

    def _encode(
        self, content: str, context: str | None, prompts: DecisionPrompts
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self._check_input_bounds(content, context)
        state_text = self._state_text(content, context, prompts)
        context_text = self._context_text(state_text, prompts)
        inputs = self.processor(text=[context_text], return_tensors="pt")
        context_ids = inputs["input_ids"][0]
        ids = torch.cat(
            [context_ids, torch.tensor([self.separator_id], dtype=context_ids.dtype)]
        )
        mm = inputs.get("mm_token_type_ids")
        mm_ids = None if mm is None else torch.cat([mm[0], mm.new_zeros(1)])
        question = self._question_text(prompts)
        question_ids = torch.tensor(
            [*self.processor.tokenizer.encode(question, add_special_tokens=False), self.marker_id],
            dtype=ids.dtype,
        )
        full_ids = torch.cat([ids, question_ids])
        if int((full_ids == self.marker_id).sum()) != 1 or int(full_ids[-1]) != self.marker_id:
            raise ModelLoadError("Configured question text produced an invalid readout marker")
        if self.max_length is not None and full_ids.numel() > self.max_length:
            raise InputTooLongError(
                f"Input needs {full_ids.numel()} tokens, exceeding max_length={self.max_length}"
            )
        if mm_ids is not None:
            mm_ids = torch.cat([mm_ids, mm_ids.new_zeros(question_ids.numel())])
        return full_ids, mm_ids

    def score(
        self, content: str, *, context: str | None = None, prompts: DecisionPrompts
    ) -> float:
        full_ids, mm_ids = self._encode(content, context, prompts)
        ids = full_ids.unsqueeze(0).to(self.device)
        inputs: dict[str, torch.Tensor] = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
        }
        if mm_ids is not None:
            inputs["mm_token_type_ids"] = mm_ids.unsqueeze(0).to(self.device)
        marker_index = ids.shape[1] - 1
        with torch.inference_mode():
            hidden = self.backbone(**inputs, use_cache=False).last_hidden_state
            logits = self.readout(hidden[0, marker_index]).float().cpu()
        values = logits[:2] / self.temperature
        probability = torch.softmax(values, dim=-1)[1].item()
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ModelLoadError("Model produced a non-finite score")
        return float(probability)

    def close(self) -> None:
        """Release model references (caller may follow with gc.collect/empty_cache)."""
        self.readout = None
        self.backbone = None
        self.processor = None
