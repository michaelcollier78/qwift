"""Reference (numpy, float32) forward pass for dense Qwen2 / Qwen2.5 / Qwen3 models.

This strings the blocks in :mod:`qwift.layers` together exactly the way
``Qwen2ForCausalLM`` / ``Qwen3ForCausalLM`` do::

    h = embed_tokens[input_ids]
    for each layer:
        h = h + self_attn(input_layernorm(h))
        h = h + mlp(post_attention_layernorm(h))
    logits = lm_head(norm(h))          # lm_head is embed_tokens when tied

It runs one sequence at a time, optionally on top of a
:class:`~qwift.kv_cache.KVCache` (prefill, then one token per step), and computes every
activation in float32. Parameters are read from a :class:`~qwift.weights.Checkpoint`
(BF16 tensors are widened as they are needed, one layer at a time) or from
any mapping of checkpoint names to float arrays. It is slow by design: it is
the yardstick the fast paths get compared against.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from qwift.config import QwenConfig
from qwift.kv_cache import KVCache
from qwift.layers import linear, rms_norm, self_attention, swiglu_mlp
from qwift.rope import rope_cos_sin, rope_inv_freq_for_config
from qwift.safetensors_io import bf16_to_float32


def _widen(arr: np.ndarray, dtype_tag: str | None, name: str) -> np.ndarray:
    if dtype_tag == "BF16":
        return bf16_to_float32(np.asarray(arr))
    if arr.dtype == np.uint16:
        raise TypeError(f"{name}: uint16 array without a BF16 dtype tag; pass float arrays")
    return np.asarray(arr, dtype=np.float32)


def _dtype_tag(weights: Mapping[str, np.ndarray], name: str) -> str | None:
    return (getattr(weights, "dtypes", None) or {}).get(name)


def _float32(weights: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """Read one parameter as float32, widening BF16 bit patterns from a Checkpoint."""
    return _widen(weights[name], _dtype_tag(weights, name), name)


def _module(weights: Mapping[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    """All parameters under ``prefix`` as float32, keyed by the name relative to it."""
    return {
        name[len(prefix) :]: _float32(weights, name) for name in weights if name.startswith(prefix)
    }


def decoder_layer(
    h: np.ndarray,
    weights: Mapping[str, np.ndarray],
    cfg: QwenConfig,
    cos: np.ndarray,
    sin: np.ndarray,
    layer_idx: int,
    kv_cache: KVCache | None = None,
) -> np.ndarray:
    """One pre-norm decoder layer on ``h`` (``[seq, hidden]``).

    ``weights`` uses layer-relative names (``input_layernorm.weight``,
    ``self_attn.q_proj.weight``, ``mlp.gate_proj.weight``, ...).
    """
    if cfg.is_moe_layer(layer_idx):
        raise NotImplementedError(
            f"layer {layer_idx} is a mixture-of-experts layer; the reference forward pass "
            "only covers dense MLPs so far"
        )
    attn = {k[len("self_attn.") :]: v for k, v in weights.items() if k.startswith("self_attn.")}
    x = rms_norm(h, weights["input_layernorm.weight"], cfg.rms_norm_eps)
    h = h + self_attention(x, attn, cfg, cos, sin, layer_idx=layer_idx, kv_cache=kv_cache)
    x = rms_norm(h, weights["post_attention_layernorm.weight"], cfg.rms_norm_eps)
    return h + swiglu_mlp(
        x,
        weights["mlp.gate_proj.weight"],
        weights["mlp.up_proj.weight"],
        weights["mlp.down_proj.weight"],
    )


def hidden_states(
    weights: Mapping[str, np.ndarray],
    cfg: QwenConfig,
    input_ids: np.ndarray,
    kv_cache: KVCache | None = None,
) -> np.ndarray:
    """Final normalised hidden states ``[seq, hidden]`` for a 1-D array of token ids.

    With ``kv_cache`` the ids continue the cached sequence: they get positions
    ``kv_cache.length ..``, attend over the cached keys/values, and are added to
    the cache. For default, linear and YaRN RoPE this matches running the whole
    sequence at once. Dynamic-NTK RoPE recomputes its frequencies from the
    current total length while cached keys keep their old rotation, so past
    ``max_position_embeddings`` it drifts from a full re-run (as in ``transformers``).
    """
    ids = np.asarray(input_ids)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError(f"input_ids must be a non-empty 1-D array, got shape {ids.shape}")
    if not np.issubdtype(ids.dtype, np.integer):
        raise TypeError(f"input_ids must be integers, got {ids.dtype}")
    if ids.min() < 0 or ids.max() >= cfg.vocab_size:
        raise ValueError(
            f"token ids must be in [0, {cfg.vocab_size}), got {ids.min()}..{ids.max()}"
        )

    seq = ids.shape[0]
    start = 0
    if kv_cache is not None:
        if kv_cache.num_layers != cfg.num_hidden_layers:
            raise ValueError(
                f"cache has {kv_cache.num_layers} layers, config has {cfg.num_hidden_layers}"
            )
        kv_cache.check_room(seq)
        start = kv_cache.length
    # Gather only the rows we need instead of widening the whole embedding table.
    name = "model.embed_tokens.weight"
    h = _widen(np.asarray(weights[name][ids]), _dtype_tag(weights, name), name)

    inv_freq, scaling = rope_inv_freq_for_config(cfg, start + seq)
    cos, sin = rope_cos_sin(inv_freq, np.arange(start, start + seq), scaling)
    for i in range(cfg.num_hidden_layers):
        layer = _module(weights, f"model.layers.{i}.")
        h = decoder_layer(h, layer, cfg, cos, sin, i, kv_cache=kv_cache)
    if kv_cache is not None:
        kv_cache.advance(seq)
    return rms_norm(h, _float32(weights, "model.norm.weight"), cfg.rms_norm_eps)


def lm_head(weights: Mapping[str, np.ndarray], cfg: QwenConfig, h: np.ndarray) -> np.ndarray:
    """Project final hidden states to logits (through the embedding matrix when tied)."""
    head = "model.embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight"
    return linear(h, _float32(weights, head))


def forward(
    weights: Mapping[str, np.ndarray],
    cfg: QwenConfig,
    input_ids: np.ndarray,
    kv_cache: KVCache | None = None,
) -> np.ndarray:
    """Logits ``[seq, vocab_size]`` (float32) for every position of ``input_ids``.

    See :func:`hidden_states` for what ``kv_cache`` does.
    """
    return lm_head(weights, cfg, hidden_states(weights, cfg, input_ids, kv_cache))
