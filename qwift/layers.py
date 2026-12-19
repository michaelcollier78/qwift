"""Reference (numpy, float32) building blocks of the Qwen decoder layer.

These favour being obviously correct over being fast: they follow the
Hugging Face ``transformers`` modelling code operation for operation so the
optimised paths have something trustworthy to be compared against.

Conventions:

* Linear weights are ``[out_features, in_features]``, as stored in the
  checkpoint, so ``y = x @ W.T + b``.
* Activations are computed in float32 regardless of the input dtype.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from qwift.config import QwenConfig
from qwift.rope import apply_rope

if TYPE_CHECKING:
    from qwift.kv_cache import KVCache


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """``x @ weight.T + bias`` with ``weight`` laid out ``[out, in]``."""
    y = np.asarray(x, dtype=np.float32) @ np.asarray(weight, dtype=np.float32).T
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """RMSNorm over the last axis: ``weight * x / sqrt(mean(x**2) + eps)``.

    Matches ``Qwen2RMSNorm`` / ``Qwen3RMSNorm``: the statistics are taken in
    float32 and there is no mean subtraction and no bias.
    """
    x = np.asarray(x, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    if weight.shape != x.shape[-1:]:
        raise ValueError(f"rms_norm weight shape {weight.shape} does not match input {x.shape}")
    variance = np.mean(np.square(x), axis=-1, keepdims=True)
    return weight * (x / np.sqrt(variance + np.float32(eps)))


def silu(x: np.ndarray) -> np.ndarray:
    """``x * sigmoid(x)``, written via tanh so large negative inputs do not overflow."""
    x = np.asarray(x, dtype=np.float32)
    return x * (np.float32(0.5) * (np.float32(1.0) + np.tanh(np.float32(0.5) * x)))


def swiglu_mlp(
    x: np.ndarray, gate_proj: np.ndarray, up_proj: np.ndarray, down_proj: np.ndarray
) -> np.ndarray:
    """Qwen MLP: ``down_proj(silu(gate_proj(x)) * up_proj(x))``, all without bias.

    ``gate_proj`` and ``up_proj`` are ``[intermediate, hidden]``; ``down_proj``
    is ``[hidden, intermediate]``. The same function serves dense layers, each
    MoE expert and the shared expert.
    """
    return linear(silu(linear(x, gate_proj)) * linear(x, up_proj), down_proj)


def gqa_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float | None = None,
    causal: bool = True,
    sliding_window: int | None = None,
) -> np.ndarray:
    """Grouped-query softmax attention for one sequence.

    ``q`` is ``[q_len, num_heads, head_dim]``; ``k`` and ``v`` are
    ``[kv_len, num_kv_heads, head_dim]`` and the queries are taken to be the
    last ``q_len`` positions of the key sequence (so a single decode step is
    ``q_len == 1``). Query head ``h`` reads key/value head
    ``h // (num_heads // num_kv_heads)``, as ``repeat_kv`` does in
    ``transformers``. With ``sliding_window = w`` a query at position ``i``
    sees keys ``j`` with ``i - w < j <= i``. Returns ``[q_len, num_heads, head_dim]``.
    """
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    q_len, num_heads, head_dim = q.shape
    kv_len, num_kv_heads, _ = k.shape
    if k.shape != v.shape or k.shape[-1] != head_dim:
        raise ValueError(f"incompatible shapes q={q.shape} k={k.shape} v={v.shape}")
    if num_heads % num_kv_heads:
        raise ValueError(f"{num_heads} query heads is not a multiple of {num_kv_heads} kv heads")
    if q_len > kv_len:
        raise ValueError(f"q_len {q_len} is longer than kv_len {kv_len}")
    if scale is None:
        scale = head_dim**-0.5

    group = num_heads // num_kv_heads
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scores = np.einsum("qhd,khd->hqk", q, k) * np.float32(scale)

    q_pos = np.arange(kv_len - q_len, kv_len)[:, None]
    k_pos = np.arange(kv_len)[None, :]
    allowed = np.ones((q_len, kv_len), dtype=bool)
    if causal:
        allowed &= k_pos <= q_pos
    if sliding_window is not None:
        allowed &= k_pos > q_pos - sliding_window
    scores = np.where(allowed, scores, -np.inf)

    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", probs, v).astype(np.float32)


def self_attention(
    x: np.ndarray,
    weights: Mapping[str, np.ndarray],
    cfg: QwenConfig,
    cos: np.ndarray,
    sin: np.ndarray,
    layer_idx: int = 0,
    kv_cache: KVCache | None = None,
) -> np.ndarray:
    """Full Qwen2/Qwen3 attention block for ``x`` of shape ``[seq, hidden]``.

    ``weights`` holds float arrays under the module-relative checkpoint names
    (``q_proj.weight``, ``q_proj.bias``, ``q_norm.weight``, ...). Qwen2 adds
    biases to q/k/v (``attention_bias``); Qwen3 instead RMS-normalises each
    query and key head over ``head_dim`` before the rotary embedding.
    ``cos``/``sin`` come from :func:`qwift.rope.rope_cos_sin` for the
    positions of ``x``. With ``kv_cache`` the rotated keys and values of ``x``
    are appended to the cache for ``layer_idx`` and the queries attend over
    every cached position (the caller advances the cache after the last layer).
    """
    seq = x.shape[0]
    d = cfg.head_dim

    def proj(name: str) -> np.ndarray:
        return linear(x, weights[f"{name}.weight"], weights.get(f"{name}.bias"))

    q = proj("q_proj").reshape(seq, cfg.num_attention_heads, d)
    k = proj("k_proj").reshape(seq, cfg.num_key_value_heads, d)
    v = proj("v_proj").reshape(seq, cfg.num_key_value_heads, d)
    if cfg.has_qk_norm:
        q = rms_norm(q, weights["q_norm.weight"], cfg.rms_norm_eps)
        k = rms_norm(k, weights["k_norm.weight"], cfg.rms_norm_eps)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    if kv_cache is not None:
        k, v = kv_cache.update(layer_idx, k, v)

    window = cfg.sliding_window if cfg.uses_sliding_window(layer_idx) else None
    out = gqa_attention(q, k, v, scale=d**-0.5, sliding_window=window)
    return linear(out.reshape(seq, cfg.q_size), weights["o_proj.weight"])
