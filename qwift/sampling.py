"""Logit processing and token sampling for generation.

The processors follow the order and semantics of transformers generate():
repetition penalty first, then temperature, top-k and top-p, then a draw from
the softmax. Everything is float64 numpy so the filtered distribution can be
checked exactly against a reference.

temperature == 0 means greedy decoding (argmax, lowest id on ties), which is
how transformers documents the limit even though it asks for do_sample=False
instead.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

# transformers.GenerationConfig defaults for the fields SamplingParams covers.
# They apply when generation_config.json leaves a field out or sets it to null.
_HF_DEFAULTS: dict[str, Any] = {
    "temperature": 1.0,
    "top_k": 50,
    "top_p": 1.0,
    "repetition_penalty": 1.0,
}


@dataclass(frozen=True)
class SamplingParams:
    """Sampling settings for qwift.generate.generate.

    Defaults sample from the unmodified distribution. temperature=0 selects
    greedy decoding; top_k=0 and top_p=1.0 disable those filters;
    repetition_penalty=1.0 disables the penalty (above 1 discourages repeats,
    below 1 encourages them). seed makes a run reproducible.
    """

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        t = self.temperature
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t) or t < 0:
            raise ValueError(f"temperature must be a finite number >= 0, got {t!r}")
        k = self.top_k
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError(f"top_k must be a non-negative int, got {k!r}")
        p = self.top_p
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
            raise ValueError(f"top_p must be in [0, 1], got {p!r}")
        r = self.repetition_penalty
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not np.isfinite(r) or r <= 0:
            raise ValueError(f"repetition_penalty must be a finite number > 0, got {r!r}")
        s = self.seed
        if s is not None and (isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0):
            raise ValueError(f"seed must be a non-negative int or None, got {s!r}")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0

    @classmethod
    def from_generation_config(cls, gen_cfg: Mapping[str, Any], **overrides: Any) -> SamplingParams:
        """Build params from a parsed ``generation_config.json`` the way transformers reads it.

        ``do_sample`` false (also its default when missing) means greedy decoding:
        temperature becomes 0, while ``repetition_penalty`` still applies, as it does
        in transformers' greedy search. Missing or null fields take transformers'
        defaults, notably ``top_k=50``, not 0; an explicit ``top_k`` of 0 still
        disables the filter. Keyword ``overrides`` (any SamplingParams field, e.g.
        ``seed=0`` or ``temperature=0``) are applied last and win over the file.
        """
        if not isinstance(gen_cfg, Mapping):
            raise TypeError(f"gen_cfg must be a mapping, got {type(gen_cfg).__name__}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise TypeError(f"unknown SamplingParams fields: {', '.join(unknown)}")
        values = {
            name: default if gen_cfg.get(name) is None else gen_cfg[name]
            for name, default in _HF_DEFAULTS.items()
        }
        do_sample = gen_cfg.get("do_sample")
        if do_sample is not None and not isinstance(do_sample, bool):
            raise ValueError(f"do_sample must be a bool, got {do_sample!r}")
        if not do_sample:
            values["temperature"] = 0.0
        return replace(cls(**values), **overrides)

    @classmethod
    def from_pretrained(cls, path: str | os.PathLike[str], **overrides: Any) -> SamplingParams:
        """Read ``generation_config.json`` from a model directory (or the file itself).

        A model directory without the file gives transformers' defaults, i.e.
        greedy decoding, plus ``overrides``.
        """
        path = Path(path)
        file = path / "generation_config.json" if path.is_dir() else path
        if path.is_dir() and not file.is_file():
            return cls.from_generation_config({}, **overrides)
        with open(file, encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"{file} must hold a JSON object")
        return cls.from_generation_config(raw, **overrides)


def apply_repetition_penalty(
    logits: np.ndarray, seen_ids: np.ndarray, penalty: float
) -> np.ndarray:
    """Penalise tokens that already appear in seen_ids (prompt + generated).

    Each distinct token is penalised once: positive logits are divided by
    penalty and negative ones multiplied by it, as in
    transformers.RepetitionPenaltyLogitsProcessor.
    """
    out = np.array(logits, dtype=np.float64, copy=True)
    if penalty == 1.0:
        return out
    seen = np.unique(np.asarray(seen_ids, dtype=np.int64))
    seen = seen[(seen >= 0) & (seen < out.shape[-1])]
    vals = out[seen]
    out[seen] = np.where(vals < 0, vals * penalty, vals / penalty)
    return out


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0 here, got {temperature!r}")
    return np.asarray(logits, dtype=np.float64) / temperature


def apply_top_k(logits: np.ndarray, top_k: int) -> np.ndarray:
    """Keep the top_k highest logits; ties at the k-th value are all kept."""
    out = np.array(logits, dtype=np.float64, copy=True)
    if top_k == 0 or top_k >= out.shape[-1]:
        return out
    kth = np.partition(out, out.shape[-1] - top_k)[out.shape[-1] - top_k]
    out[out < kth] = -np.inf
    return out


def apply_top_p(logits: np.ndarray, top_p: float) -> np.ndarray:
    """Keep the smallest set of most likely tokens whose probability reaches top_p.

    Matches transformers.TopPLogitsWarper: tokens are removed while the
    cumulative probability of them and everything less likely is <= 1 - top_p,
    and the most likely token is always kept.
    """
    out = np.array(logits, dtype=np.float64, copy=True)
    if top_p >= 1.0:
        return out
    order = np.argsort(out, kind="stable")  # ascending
    sorted_logits = out[order]
    finite = np.isfinite(sorted_logits)
    probs = np.zeros_like(sorted_logits)
    if finite.any():
        z = sorted_logits[finite] - sorted_logits[finite].max()
        e = np.exp(z)
        probs[finite] = e / e.sum()
    cumulative = np.cumsum(probs)
    remove_sorted = cumulative <= (1.0 - top_p)
    remove_sorted[-1] = False
    remove = np.zeros_like(remove_sorted)
    remove[order] = remove_sorted
    out[remove] = -np.inf
    return out


def process_logits(
    logits: np.ndarray, params: SamplingParams, seen_ids: np.ndarray | None = None
) -> np.ndarray:
    """Apply repetition penalty, temperature, top-k and top-p, in that order."""
    out = np.asarray(logits, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"logits must be 1-D, got shape {out.shape}")
    if seen_ids is not None:
        out = apply_repetition_penalty(out, seen_ids, params.repetition_penalty)
    else:
        out = np.array(out, copy=True)
    if params.greedy:
        return out
    out = apply_temperature(out, params.temperature)
    out = apply_top_k(out, params.top_k)
    return apply_top_p(out, params.top_p)


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    """Softmax over 1-D logits; -inf entries get probability 0."""
    x = np.asarray(logits, dtype=np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        raise ValueError("all logits are -inf")
    probs = np.zeros_like(x)
    z = x[finite] - x[finite].max()
    e = np.exp(z)
    probs[finite] = e / e.sum()
    return probs


def make_rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def sample_from_logits(
    logits: np.ndarray,
    params: SamplingParams,
    rng: np.random.Generator,
    seen_ids: np.ndarray | None = None,
) -> int:
    """Pick the next token id from raw model logits under params."""
    processed = process_logits(logits, params, seen_ids)
    if params.greedy:
        return int(np.argmax(processed))
    probs = logits_to_probs(processed)
    return int(rng.choice(probs.shape[-1], p=probs))
