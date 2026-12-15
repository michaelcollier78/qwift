"""Rotary position embeddings, including the ``rope_scaling`` variants Qwen uses.

The inverse-frequency formulas follow ``transformers``'
``modeling_rope_utils.py`` (``default``, ``linear``, ``dynamic`` and
``yarn``) and are computed in float32 like the reference. Rotation uses the
"rotate half" layout of the Hugging Face checkpoints: dimension ``i`` is
paired with ``i + head_dim // 2``, not with ``i + 1``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from qwift.config import QwenConfig

SUPPORTED_ROPE_TYPES = ("default", "linear", "dynamic", "yarn")


def _default_inv_freq(base: float, dim: int) -> np.ndarray:
    exponents = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    return (np.float32(1.0) / (np.float32(base) ** exponents)).astype(np.float32)


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """YaRN attention temperature, ``0.1 * mscale * ln(scale) + 1`` (1 for ``scale <= 1``)."""
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_inv_freq(
    base: float, dim: int, params: Mapping[str, Any], max_position_embeddings: int
) -> tuple[np.ndarray, float]:
    original_max = params.get("original_max_position_embeddings") or max_position_embeddings
    factor = params.get("factor")
    if factor is None:
        factor = max_position_embeddings / original_max

    attention_factor = params.get("attention_factor")
    if attention_factor is None:
        mscale, mscale_all_dim = params.get("mscale"), params.get("mscale_all_dim")
        if mscale and mscale_all_dim:
            attention_factor = yarn_get_mscale(factor, mscale) / yarn_get_mscale(
                factor, mscale_all_dim
            )
        else:
            attention_factor = yarn_get_mscale(factor)

    beta_fast = params.get("beta_fast") or 32
    beta_slow = params.get("beta_slow") or 1

    def correction_dim(num_rotations: float) -> float:
        # Dimension index whose wavelength fits `num_rotations` times in the original context.
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if params.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001  # avoid dividing by zero in the ramp

    pos_freqs = np.float32(base) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    extrapolation = np.float32(1.0) / pos_freqs
    interpolation = np.float32(1.0) / (np.float32(factor) * pos_freqs)
    ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / (high - low), 0, 1)
    # Weight 1 keeps the original (extrapolated) frequency: the fast-rotating dims.
    extrapolation_weight = (1 - ramp).astype(np.float32)
    inv_freq = interpolation * (1 - extrapolation_weight) + extrapolation * extrapolation_weight
    return inv_freq.astype(np.float32), float(attention_factor)


def rope_inv_freq(
    head_dim: int,
    rope_theta: float,
    max_position_embeddings: int,
    rope_scaling: Mapping[str, Any] | None = None,
    seq_len: int | None = None,
) -> tuple[np.ndarray, float]:
    """Inverse frequencies (``[head_dim // 2]``, float32) and the cos/sin scale.

    ``seq_len`` only matters for ``dynamic`` (NTK-aware) scaling, where the
    base grows once the sequence is longer than ``max_position_embeddings``.
    ``transformers`` caches the largest length seen so far and only resets
    below the original length; this function is stateless and uses
    ``seq_len`` as given, which agrees whenever lengths only grow (decode).
    """
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    params = dict(rope_scaling or {})
    rope_type = params.get("rope_type", params.get("type", "default"))

    if rope_type == "default":
        return _default_inv_freq(rope_theta, head_dim), 1.0
    if rope_type == "linear":
        inv_freq = _default_inv_freq(rope_theta, head_dim) / np.float32(params["factor"])
        return inv_freq.astype(np.float32), 1.0
    if rope_type == "dynamic":
        factor = params["factor"]
        seq_len = max(seq_len or 0, max_position_embeddings)
        base = rope_theta * ((factor * seq_len / max_position_embeddings) - (factor - 1)) ** (
            head_dim / (head_dim - 2)
        )
        return _default_inv_freq(base, head_dim), 1.0
    if rope_type == "yarn":
        return _yarn_inv_freq(rope_theta, head_dim, params, max_position_embeddings)
    raise NotImplementedError(
        f"rope_type {rope_type!r} is not supported yet; expected one of {SUPPORTED_ROPE_TYPES}"
    )


def rope_inv_freq_for_config(
    cfg: QwenConfig, seq_len: int | None = None
) -> tuple[np.ndarray, float]:
    """:func:`rope_inv_freq` with the parameters taken from a parsed config."""
    return rope_inv_freq(
        cfg.head_dim, cfg.rope_theta, cfg.max_position_embeddings, cfg.rope_scaling, seq_len
    )


def rope_cos_sin(
    inv_freq: np.ndarray, positions: np.ndarray, attention_scaling: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """``cos`` and ``sin`` tables of shape ``[*positions.shape, head_dim]``.

    Each frequency appears twice (``concat(freqs, freqs)``) to match the
    rotate-half layout; YaRN's ``attention_scaling`` is folded in here.
    """
    freqs = np.asarray(positions, dtype=np.float32)[..., None] * np.asarray(inv_freq, np.float32)
    emb = np.concatenate([freqs, freqs], axis=-1)
    scale = np.float32(attention_scaling)
    return np.cos(emb) * scale, np.sin(emb) * scale


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotate ``x`` (``[seq, heads, head_dim]``) by ``cos``/``sin`` (``[seq, head_dim]``)."""
    x = np.asarray(x, dtype=np.float32)
    cos, sin = cos[:, None, :], sin[:, None, :]
    return x * cos + rotate_half(x) * sin
