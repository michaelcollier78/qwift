"""Decoding on the reference model with a contiguous KV cache.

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
from qwift.paged_cache import PagedSequence
from qwift.sampling import SamplingParams, make_rng, sample_from_logits


def _start_cache(
    kv_cache: KVCache | PagedSequence | None,
    cfg: QwenConfig,
    prompt: np.ndarray,
    max_new_tokens: int,
) -> tuple[KVCache | PagedSequence, np.ndarray]:
    """Pick the cache for a decode loop and the ids for its prefill pass.

    A passed contiguous cache must be empty. A passed paged sequence may hold
    the prompt already (created with BlockPool.new_sequence), possibly with
    full prefix blocks reused, in which case only the prompt tokens that are
    not computed yet go through prefill.
    """
    if kv_cache is None:
        # The last generated token never needs to go back through the model.
        return KVCache(cfg, max_len=prompt.size + max(max_new_tokens - 1, 0)), prompt
    if isinstance(kv_cache, PagedSequence):
        ids = [int(t) for t in prompt]
        if kv_cache.num_tokens == 0:
            kv_cache.append(prompt, reuse_prefix=True)
        elif kv_cache.token_ids != ids:
            raise ValueError("paged sequence must be empty or hold exactly the prompt tokens")
        if kv_cache.length >= prompt.size:
            raise ValueError("paged sequence has already computed the whole prompt")
        return kv_cache, kv_cache.pending_ids().astype(prompt.dtype)
    if kv_cache.length != 0:
        raise ValueError(f"kv_cache must be empty, it holds {kv_cache.length} tokens")
    return kv_cache, prompt


def _next_step(kv_cache: KVCache | PagedSequence, token: int, dtype: np.dtype) -> np.ndarray:
    """Input for the next decode step; paged sequences must know the token id first."""
    if isinstance(kv_cache, PagedSequence):
        kv_cache.append([token])
    return np.array([token], dtype=dtype)


def greedy_generate(
    weights: Mapping[str, np.ndarray],
    cfg: QwenConfig,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    *,
    eos_token_id: int | Iterable[int] | None = None,
    kv_cache: KVCache | PagedSequence | None = None,
) -> np.ndarray:
    """Return up to ``max_new_tokens`` greedily chosen token ids after ``prompt_ids``.

    Generation stops early after emitting any id in ``eos_token_id`` (the EOS
    token is included in the output). Ties in the logits go to the lowest id,
    as ``argmax`` does in ``transformers``. A cache sized for the prompt plus
    ``max_new_tokens`` is allocated unless one is passed in; a passed cache must
    be empty. A paged sequence can be passed instead; it may already hold the
    prompt, with prefix blocks reused.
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

    kv_cache, step_input = _start_cache(kv_cache, cfg, prompt, max_new_tokens)

    out: list[int] = []
    while len(out) < max_new_tokens:
        h = hidden_states(weights, cfg, step_input, kv_cache)
        token = int(np.argmax(lm_head(weights, cfg, h[-1:])[0]))
        out.append(token)
        if token in stop:
            break
        step_input = _next_step(kv_cache, token, prompt.dtype)
    return np.array(out, dtype=np.int64)


def _stop_ids(eos_token_id: int | Iterable[int] | None) -> set[int]:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, (int, np.integer)):
        return {int(eos_token_id)}
    return {int(t) for t in eos_token_id}


def generate(
    weights: Mapping[str, np.ndarray],
    cfg: QwenConfig,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    params: SamplingParams | None = None,
    *,
    eos_token_id: int | Iterable[int] | None = None,
    kv_cache: KVCache | PagedSequence | None = None,
) -> np.ndarray:
    """Return up to max_new_tokens token ids after prompt_ids, sampled under params.

    params=None or SamplingParams(temperature=0) is greedy and gives exactly the
    same tokens as greedy_generate (unless a repetition penalty is set, which is
    applied before the argmax). Otherwise each step draws from the logits after
    repetition penalty, temperature, top-k and top-p. The repetition penalty
    looks at the prompt and the tokens generated so far.

    The same seed reproduces the same output for the same prompt and params.
    Stopping on EOS works as in greedy_generate: the EOS token is included.
    """
    params = SamplingParams(temperature=0.0) if params is None else params
    if not isinstance(params, SamplingParams):
        raise TypeError(f"params must be a SamplingParams, got {type(params).__name__}")
    if params.greedy and params.repetition_penalty == 1.0:
        return greedy_generate(
            weights, cfg, prompt_ids, max_new_tokens, eos_token_id=eos_token_id, kv_cache=kv_cache
        )

    prompt = np.asarray(prompt_ids)
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    if prompt.ndim != 1 or prompt.size == 0:
        raise ValueError(f"prompt_ids must be a non-empty 1-D array, got shape {prompt.shape}")
    stop = _stop_ids(eos_token_id)

    kv_cache, step_input = _start_cache(kv_cache, cfg, prompt, max_new_tokens)

    rng = make_rng(params.seed)
    seen = [int(t) for t in prompt]
    out: list[int] = []
    while len(out) < max_new_tokens:
        h = hidden_states(weights, cfg, step_input, kv_cache)
        logits = lm_head(weights, cfg, h[-1:])[0]
        token = sample_from_logits(logits, params, rng, np.array(seen, dtype=np.int64))
        out.append(token)
        seen.append(token)
        if token in stop:
            break
        step_input = _next_step(kv_cache, token, prompt.dtype)
    return np.array(out, dtype=np.int64)
