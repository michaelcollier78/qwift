"""Greedy decoding on the reference model with a contiguous KV cache.

Prefill the prompt in one pass, then feed back one token per step. Only the
last position goes through the LM head. This is still the slow float32 path;
it exists so that sampling, batching and the fast kernels have a decode loop
whose output is known to be right.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from qwift.config import QwenConfig
from qwift.kv_cache import KVCache
from qwift.model import hidden_states, lm_head


def greedy_generate(
    weights: Mapping[str, np.ndarray],
    cfg: QwenConfig,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    *,
    eos_token_id: int | Iterable[int] | None = None,
    kv_cache: KVCache | None = None,
) -> np.ndarray:
    """Return up to ``max_new_tokens`` greedily chosen token ids after ``prompt_ids``.

    Generation stops early after emitting any id in ``eos_token_id`` (the EOS
    token is included in the output). Ties in the logits go to the lowest id,
    as ``argmax`` does in ``transformers``. A cache sized for the prompt plus
    ``max_new_tokens`` is allocated unless one is passed in; a passed cache must
    be empty.
    """
    prompt = np.asarray(prompt_ids)
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    if prompt.ndim != 1 or prompt.size == 0:
        raise ValueError(f"prompt_ids must be a non-empty 1-D array, got shape {prompt.shape}")
    if eos_token_id is None:
        stop: set[int] = set()
    elif isinstance(eos_token_id, (int, np.integer)):
        stop = {int(eos_token_id)}
    else:
        stop = {int(t) for t in eos_token_id}

    if kv_cache is None:
        # The last generated token never needs to go back through the model.
        kv_cache = KVCache(cfg, max_len=prompt.size + max(max_new_tokens - 1, 0))
    elif kv_cache.length != 0:
        raise ValueError(f"kv_cache must be empty, it holds {kv_cache.length} tokens")

    out: list[int] = []
    step_input = prompt
    while len(out) < max_new_tokens:
        h = hidden_states(weights, cfg, step_input, kv_cache)
        token = int(np.argmax(lm_head(weights, cfg, h[-1:])[0]))
        out.append(token)
        if token in stop:
            break
        step_input = np.array([token], dtype=prompt.dtype)
    return np.array(out, dtype=np.int64)
