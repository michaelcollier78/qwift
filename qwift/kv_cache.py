"""A simple contiguous KV cache for the reference model.

One preallocated float32 buffer per layer for keys and one for values, each
``[max_len, num_key_value_heads, head_dim]``. Keys are stored *after* the
rotary embedding (and Qwen3's QK-norm), so a decode step only has to rotate the
new token. There is no paging and no eviction: sliding-window layers still keep
every position and rely on the attention mask. The paged cache in Phase 2
replaces this; it exists so the decode loop has something correct to run on.
"""

from __future__ import annotations

import numpy as np

from qwift.config import QwenConfig


class KVCache:
    """Contiguous per-layer key/value storage for one sequence.

    A forward pass over ``n`` new tokens calls :meth:`update` once per layer
    (which writes at positions ``length .. length + n`` and returns everything
    up to there) and then :meth:`advance` once, after the last layer. If a
    pass fails part way, ``length`` is untouched and the half-written slots
    are simply overwritten by the next attempt.
    """

    def __init__(self, cfg: QwenConfig, max_len: int) -> None:
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")
        shape = (cfg.num_hidden_layers, max_len, cfg.num_key_value_heads, cfg.head_dim)
        self.max_len = max_len
        self.length = 0
        self.k = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)

    @property
    def num_layers(self) -> int:
        return self.k.shape[0]

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes

    def check_room(self, n: int) -> None:
        if self.length + n > self.max_len:
            raise ValueError(
                f"KV cache full: {self.length} cached + {n} new tokens > max_len {self.max_len}"
            )

    def update(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Store ``k``/``v`` (``[n, kv_heads, head_dim]``) for the pending tokens of
        one layer and return the keys/values for all positions so far."""
        n = k.shape[0]
        if k.shape != v.shape or k.shape[1:] != self.k.shape[2:]:
            raise ValueError(f"expected [n, {self.k.shape[2]}, {self.k.shape[3]}], got {k.shape}")
        self.check_room(n)
        end = self.length + n
        self.k[layer_idx, self.length : end] = k
        self.v[layer_idx, self.length : end] = v
        return self.k[layer_idx, :end], self.v[layer_idx, :end]

    def advance(self, n: int) -> None:
        self.check_room(n)
        self.length += n

    def reset(self) -> None:
        self.length = 0
