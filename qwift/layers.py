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

import numpy as np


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
