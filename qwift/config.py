"""Parsing of Hugging Face ``config.json`` files for Qwen models."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SUPPORTED_MODEL_TYPES = ("qwen2", "qwen3")

# Names in ``architectures`` that can stand in for a missing ``model_type``.
_ARCH_TO_MODEL_TYPE = {
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
}


class ConfigError(ValueError):
    """Raised when a model config is malformed or not supported."""


@dataclass(frozen=True)
class QwenConfig:
    """Architecture hyper-parameters of a dense Qwen2 / Qwen2.5 / Qwen3 model.

    Field names follow the Hugging Face ``config.json`` keys so that a config
    can be compared against ``transformers`` field by field.
    """

    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    attention_bias: bool
    torch_dtype: str | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> QwenConfig:
        model_type = _resolve_model_type(raw)
        heads = _require_int(raw, "num_attention_heads")
        hidden = _require_int(raw, "hidden_size")
        kv_heads = raw.get("num_key_value_heads")
        if kv_heads is None:
            kv_heads = heads
        head_dim = raw.get("head_dim")
        if head_dim is None:
            head_dim = hidden // heads

        return cls(
            model_type=model_type,
            vocab_size=_require_int(raw, "vocab_size"),
            hidden_size=hidden,
            intermediate_size=_require_int(raw, "intermediate_size"),
            num_hidden_layers=_require_int(raw, "num_hidden_layers"),
            num_attention_heads=heads,
            num_key_value_heads=int(kv_heads),
            head_dim=int(head_dim),
            max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            # Qwen2 always has biases on the q/k/v projections; Qwen3 made it a flag.
            attention_bias=bool(raw.get("attention_bias", model_type == "qwen2")),
            torch_dtype=raw.get("torch_dtype") or raw.get("dtype"),
        )

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> QwenConfig:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def _resolve_model_type(raw: Mapping[str, Any]) -> str:
    model_type = raw.get("model_type")
    if model_type is None:
        for arch in raw.get("architectures") or []:
            if arch in _ARCH_TO_MODEL_TYPE:
                model_type = _ARCH_TO_MODEL_TYPE[arch]
                break
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ConfigError(
            f"unsupported model_type {model_type!r}; expected one of {SUPPORTED_MODEL_TYPES}"
        )
    return model_type


def _require_int(raw: Mapping[str, Any], key: str) -> int:
    if key not in raw or raw[key] is None:
        raise ConfigError(f"missing required config field {key!r}")
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"config field {key!r} must be an integer, got {value!r}")
    return value
