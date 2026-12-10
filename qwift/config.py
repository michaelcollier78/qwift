"""Parsing of Hugging Face ``config.json`` files for Qwen models."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# Bytes per element for the dtypes a checkpoint or a KV cache may use.
DTYPE_NBYTES = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "int8": 1,
}

SUPPORTED_MODEL_TYPES = ("qwen2", "qwen3", "qwen2_moe", "qwen3_moe")

# Names in ``architectures`` that can stand in for a missing ``model_type``.
_ARCH_TO_MODEL_TYPE = {
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "Qwen2MoeForCausalLM": "qwen2_moe",
    "Qwen3MoeForCausalLM": "qwen3_moe",
}


class ConfigError(ValueError):
    """Raised when a model config is malformed or not supported."""


@dataclass(frozen=True)
class QwenConfig:
    """Architecture hyper-parameters of a Qwen2 / Qwen2.5 / Qwen3 model.

    Covers the dense models and the sparse MoE variants (``qwen2_moe``,
    ``qwen3_moe``). The MoE fields are zero / empty on dense models.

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
    # Parsed ``rope_scaling``; the scheme name is normalised to ``rope_type``.
    rope_scaling: dict[str, Any] | None = None
    # Sliding-window attention. ``sliding_window`` is the raw value from the
    # config; it only takes effect when ``use_sliding_window`` is true.
    use_sliding_window: bool = False
    sliding_window: int | None = None
    max_window_layers: int = 0
    # Mixture of experts.
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    norm_topk_prob: bool = False
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Whether layer ``layer_idx`` uses a sparse MoE block instead of a dense MLP."""
        self._check_layer(layer_idx)
        return (
            self.is_moe
            and layer_idx not in self.mlp_only_layers
            and (layer_idx + 1) % self.decoder_sparse_step == 0
        )

    def uses_sliding_window(self, layer_idx: int) -> bool:
        """Whether layer ``layer_idx`` attends over a sliding window only.

        Follows the Hugging Face convention: when sliding windows are enabled,
        layers at or above ``max_window_layers`` use them.
        """
        self._check_layer(layer_idx)
        return (
            self.use_sliding_window
            and self.sliding_window is not None
            and layer_idx >= self.max_window_layers
        )

    @property
    def gqa_group_size(self) -> int:
        """Number of query heads that share each key/value head."""
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def q_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def has_qk_norm(self) -> bool:
        """Qwen3 applies RMSNorm to each query/key head before RoPE."""
        return self.model_type.startswith("qwen3")

    def kv_cache_bytes_per_token(self, dtype: str | None = None) -> int:
        """Bytes of K and V cache one token occupies across all layers.

        ``dtype`` defaults to the checkpoint's ``torch_dtype``. Sliding-window
        layers are counted in full, so this is an upper bound for models that
        enable sliding windows.
        """
        return 2 * self.num_hidden_layers * self.kv_size * dtype_nbytes(dtype or self.torch_dtype)

    def kv_cache_bytes(self, num_tokens: int, dtype: str | None = None) -> int:
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        return num_tokens * self.kv_cache_bytes_per_token(dtype)

    def num_parameters(self) -> int:
        """Total parameter count implied by the config (embeddings counted once if tied)."""
        h = self.hidden_size
        attn = h * self.q_size + 2 * h * self.kv_size + self.q_size * h
        if self.attention_bias:
            attn += self.q_size + 2 * self.kv_size
        if self.has_qk_norm:
            attn += 2 * self.head_dim
        dense_mlp = 3 * h * self.intermediate_size

        total = 0
        for i in range(self.num_hidden_layers):
            total += attn + 2 * h  # attention plus the two RMSNorm weights
            if self.is_moe_layer(i):
                total += h * self.num_experts  # router
                total += self.num_experts * 3 * h * self.moe_intermediate_size
                if self.shared_expert_intermediate_size:
                    total += 3 * h * self.shared_expert_intermediate_size
                    total += h  # shared expert gate
            else:
                total += dense_mlp
        total += h  # final norm
        embed = self.vocab_size * h
        total += embed if self.tie_word_embeddings else 2 * embed
        return total

    def _check_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_hidden_layers:
            raise IndexError(f"layer index {layer_idx} out of range")

    def validate(self) -> None:
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
        ):
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be positive, got {getattr(self, name)}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ConfigError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if (
            self.model_type in ("qwen2", "qwen2_moe")
            and self.hidden_size % self.num_attention_heads
        ):
            raise ConfigError(
                f"hidden_size ({self.hidden_size}) is not divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ConfigError(f"head_dim must be even for rotary embeddings, got {self.head_dim}")
        if self.rms_norm_eps <= 0:
            raise ConfigError(f"rms_norm_eps must be positive, got {self.rms_norm_eps}")
        if self.rope_theta <= 0:
            raise ConfigError(f"rope_theta must be positive, got {self.rope_theta}")
        if self.use_sliding_window and not self.sliding_window:
            raise ConfigError("use_sliding_window is set but sliding_window is missing")
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ConfigError(f"sliding_window must be positive, got {self.sliding_window}")
        if self.rope_scaling is not None and "rope_type" not in self.rope_scaling:
            raise ConfigError("rope_scaling must name a scheme via 'rope_type' or 'type'")

        if self.model_type.endswith("_moe") != self.is_moe:
            raise ConfigError(
                f"model_type {self.model_type!r} does not match num_experts={self.num_experts}"
            )
        if self.is_moe:
            if not 0 < self.num_experts_per_tok <= self.num_experts:
                raise ConfigError(
                    f"num_experts_per_tok ({self.num_experts_per_tok}) must be in "
                    f"[1, num_experts={self.num_experts}]"
                )
            if self.moe_intermediate_size <= 0:
                raise ConfigError("moe_intermediate_size is required when num_experts > 0")
            if self.decoder_sparse_step <= 0:
                raise ConfigError("decoder_sparse_step must be positive")
            bad = [i for i in self.mlp_only_layers if not 0 <= i < self.num_hidden_layers]
            if bad:
                raise ConfigError(f"mlp_only_layers has out-of-range entries: {bad}")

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
            head_dim = hidden // heads if heads > 0 else 0

        sliding_window = raw.get("sliding_window")
        num_experts = int(raw.get("num_experts") or 0)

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
            # Qwen2 (incl. MoE) always has biases on the q/k/v projections; Qwen3 made it a flag.
            attention_bias=bool(raw.get("attention_bias", model_type.startswith("qwen2"))),
            torch_dtype=raw.get("torch_dtype") or raw.get("dtype"),
            rope_scaling=_normalize_rope_scaling(raw.get("rope_scaling")),
            use_sliding_window=bool(raw.get("use_sliding_window", False)),
            sliding_window=None if sliding_window is None else int(sliding_window),
            max_window_layers=int(raw.get("max_window_layers") or 0),
            num_experts=num_experts,
            num_experts_per_tok=int(raw.get("num_experts_per_tok") or 0),
            moe_intermediate_size=int(raw.get("moe_intermediate_size") or 0),
            shared_expert_intermediate_size=int(raw.get("shared_expert_intermediate_size") or 0),
            norm_topk_prob=bool(raw.get("norm_topk_prob", False)),
            decoder_sparse_step=int(raw.get("decoder_sparse_step") or 1),
            mlp_only_layers=tuple(int(i) for i in raw.get("mlp_only_layers") or ()),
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


def dtype_nbytes(dtype: str | None) -> int:
    """Size in bytes of one element of ``dtype`` (``"bfloat16"``, ``"torch.float16"``, ...)."""
    if dtype is None:
        raise ConfigError("dtype is not given and the config has no torch_dtype")
    name = dtype.removeprefix("torch.")
    try:
        return DTYPE_NBYTES[name]
    except KeyError:
        raise ConfigError(f"unknown dtype {dtype!r}") from None


def _normalize_rope_scaling(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ConfigError(f"rope_scaling must be an object, got {value!r}")
    out = dict(value)
    # Older configs say "type", newer ones "rope_type".
    if "rope_type" not in out and "type" in out:
        out["rope_type"] = out.pop("type")
    else:
        out.pop("type", None)
    return out


def _require_int(raw: Mapping[str, Any], key: str) -> int:
    if key not in raw or raw[key] is None:
        raise ConfigError(f"missing required config field {key!r}")
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"config field {key!r} must be an integer, got {value!r}")
    return value
