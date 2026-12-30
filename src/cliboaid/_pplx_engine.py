"""Self-contained inference engine for pplx-decider protocol v4 (text mode).

Adapted from Perplexity's Apache-2.0 ``pplx_decider`` reference package
(protocol.py / model.py / types.py, revision pinned by the checkpoint's
release-manifest.json). Only the single-question ``noul`` path needed by
Cliboaid is implemented, with all prompt text supplied by configuration.
"""

from __future__ import annotations

import json
import math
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

REQUIRED_FILES = (
    "config.json",
    "decision_config.json",
    "joint_config.json",
    "readout.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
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
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ModelLoadError(f"Requested device {preference!r}, but CUDA/ROCm is not available")
        return torch.device(preference)
    if preference == "mps":
        mps = getattr(torch.backends, "mps", None)
        if not (mps is not None and mps.is_available()):
            raise ModelLoadError("Requested device 'mps', but MPS is not available")
        return torch.device("mps")
    if preference == "cpu":
        return torch.device("cpu")
    raise ConfigError(f"Unsupported device: {preference!r}")


def _resolve_dtype(precision: str, device: torch.device) -> torch.dtype:
    if precision == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[precision]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError(f"Could not read {path}: {exc}") from None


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
        has_weights = any(self.checkpoint.glob("model*.safetensors")) or (
            self.checkpoint / "model.safetensors.index.json"
        ).is_file()
        if not has_weights:
            raise ModelLoadError(f"Model directory {self.checkpoint} has no SafeTensors weights")
        self.max_length = max_length
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(precision, self.device)
        self.quantization = quantization

        if quantization == "int8" and self.device.type != "cuda":
            raise ModelLoadError("bitsandbytes int8 quantization requires a CUDA/ROCm GPU device")
        if quantization == "int8" and self.dtype == torch.float32:
            raise ConfigError("bitsandbytes int8 quantization requires bf16, fp16, or auto precision")

        protocol = _read_json(self.checkpoint / "joint_config.json")
        expected = {
            "version": 4,
            "template": "joint-chunked-readout-v1",
            "marker": MARKER,
            "separator": SEPARATOR,
        }
        for key, value in expected.items():
            if protocol.get(key) != value:
                raise ModelLoadError(
                    f"Unsupported decider checkpoint protocol: joint_config.json {key}={protocol.get(key)!r}, "
                    f"expected {value!r}"
                )

        decision_config = _read_json(self.checkpoint / "decision_config.json")
        if decision_config.get("attention_mode") != "noncausal_full_attention":
            raise ModelLoadError("Expected a noncausal_full_attention checkpoint")
        if decision_config.get("pooling", "last") != "last":
            raise ModelLoadError("Expected a checkpoint with per-position readouts (pooling='last')")
        self.temperature = float(decision_config.get("temperature", 1.0))
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ModelLoadError("Checkpoint temperature must be positive and finite")
        self.codes: list[str] = list(decision_config.get("codes", []))
        token_ids = list(decision_config.get("token_ids", []))
        if len(self.codes) != MAX_OPTIONS or len(token_ids) != MAX_OPTIONS:
            raise ModelLoadError("Expected 255 answer codes and matching token ids in decision_config.json")

        model_config = _read_json(self.checkpoint / "config.json")
        architectures = model_config.get("architectures") or []
        if "Qwen3_5Model" not in architectures or model_config.get("model_type") != "qwen3_5":
            raise ModelLoadError(
                f"Unsupported checkpoint architecture {architectures!r} (model_type="
                f"{model_config.get('model_type')!r}); this engine supports Qwen3_5Model"
            )

        torch.backends.cuda.enable_cudnn_sdp(False)
        self.processor = AutoProcessor.from_pretrained(str(self.checkpoint), local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        tokenizer = self.processor.tokenizer
        if any(
            tokenizer.encode(code, add_special_tokens=False) != [token_id]
            for code, token_id in zip(self.codes, token_ids, strict=True)
        ):
            raise ModelLoadError("Checkpoint answer codes differ from its tokenizer")
        if any(not set(code) <= set(string.ascii_uppercase) for code in self.codes):
            raise ModelLoadError("Unexpected answer codes in checkpoint")

        self.marker_id = self._single_token(MARKER)
        self.separator_id = self._single_token(SEPARATOR)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self._escapes = sorted(
            {*tokenizer.all_special_tokens, MARKER, SEPARATOR}, key=len, reverse=True
        )

        self.backbone = self._load_backbone()
        self.backbone.requires_grad_(False).eval()
        self._enable_noncausal_attention()

        hidden_size = int(self.backbone.config.text_config.hidden_size)
        readout_state = load_file(str(self.checkpoint / "readout.safetensors"))
        self.readout = torch.nn.Linear(hidden_size, MAX_OPTIONS, bias=False, dtype=self.dtype)
        self.readout.load_state_dict(readout_state)
        self.readout.requires_grad_(False).eval().to(self.device)

    def _load_backbone(self) -> torch.nn.Module:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        if self.quantization == "int8":
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:  # pragma: no cover - dependency error path
                raise MissingDependencyError(
                    "bitsandbytes is required for quantization='int8'. Install the "
                    'optional quantization extra: pip install -e ".[pytorch,quantization]" '
                    '(or pip install "cliboaid[quantization]").'
                ) from exc
            try:
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
                model = Qwen3_5Model.from_pretrained(
                    str(self.checkpoint),
                    dtype=self.dtype,
                    attn_implementation="sdpa",
                    quantization_config=quantization_config,
                    device_map={"": str(self.device)},
                    local_files_only=True,
                )
            except Exception as exc:  # noqa: BLE001
                raise ModelLoadError(f"Failed to load int8 model: {type(exc).__name__}: {exc}") from exc
            return model

        try:
            model = Qwen3_5Model.from_pretrained(
                str(self.checkpoint),
                dtype=self.dtype,
                attn_implementation="sdpa",
                local_files_only=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(f"Failed to load model: {type(exc).__name__}: {exc}") from exc
        return model.to(self.device)

    def _enable_noncausal_attention(self) -> None:
        text_model = self.backbone.language_model
        _enable_noncausal_full_attention(text_model)

    def _single_token(self, token: str) -> int:
        tokenizer = self.processor.tokenizer
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != token:
            raise ModelLoadError(f"{token} must be a single tokenizer token")
        return ids[0]

    def _escape(self, value: str) -> str:
        for token in self._escapes:
            value = value.replace(token, token.replace("<", "＜").replace(">", "＞"))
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
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        cut = text.index(CONTEXT_END)
        if not text[:cut].endswith(state_text):
            raise ModelLoadError("The tokenizer chat template altered the configured state text")
        return text[:cut]

    def _encode(
        self, content: str, context: str | None, prompts: DecisionPrompts
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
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
        if not math.isfinite(probability):
            raise ModelLoadError("Model produced a non-finite score")
        return float(probability)

    def close(self) -> None:
        """Release model references (caller may follow with gc.collect/empty_cache)."""
        self.readout = None
        self.backbone = None
        self.processor = None
