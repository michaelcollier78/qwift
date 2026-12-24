"""Paged KV cache: fixed-size blocks, a block allocator and prefix reuse.

Instead of one contiguous buffer per sequence, keys and values live in a pool
of fixed-size physical blocks (``block_size`` token slots each). Every sequence
keeps a *block table* that maps its logical block ``i`` (positions
``i * block_size .. (i + 1) * block_size``) to a physical block in the pool.
Sequences do not reserve one contiguous range for their maximum length, and
blocks can be shared between sequences.

Storage is float32, laid out ``[num_layers, num_blocks, block_size,
num_key_value_heads, head_dim]`` for keys and the same for values, as in the
contiguous :class:`~qwift.kv_cache.KVCache`.

Allocator
    Every physical block has a reference count. A block with count 0 is either
    on the free list or cached: it still holds the K/V of a full block that a
    sequence computed earlier. Allocation takes from the free list first and
    otherwise evicts the least recently released cached block. When nothing
    can be freed, :class:`OutOfBlocksError` is raised and no sequence is left
    half allocated.

Prefix reuse
    A full block is content-addressed by the hash of the previous full block's
    hash and the ``block_size`` token ids it holds, so two sequences share a
    block only when their whole prefix up to the end of that block is
    identical. :meth:`BlockPool.new_sequence` looks up the full blocks of a
    prompt and reuses the cached K/V of every hit. The last prompt token is
    never reused, because its hidden state is needed to pick the first
    generated token. A full block is registered for reuse once its last
    position has been computed.

Copy-on-write
    Partial blocks are never shared through the prefix cache, but
    :meth:`PagedSequence.fork` shares every block of a sequence, including a
    partial tail. Before writing into a block whose reference count is above
    1, the sequence copies it to a fresh private block. Writes only touch
    positions at or after the computed length, so only one block can need a
    copy per pass.

A :class:`PagedSequence` plugs into :func:`qwift.model.forward` and
:func:`qwift.model.hidden_states` wherever a ``KVCache`` is accepted. Its
``length`` is the number of positions whose K/V are computed; the tokens at
``length ..`` are fed in next. Token ids must be known before the forward pass
so full blocks can be hashed, which is why tokens are added with
:meth:`PagedSequence.append` before they are computed.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Iterable

import numpy as np

from qwift.config import QwenConfig

# Prefix-cache key: (hash of the previous full block or None, token ids in this block).
BlockKey = tuple[bytes | None, tuple[int, ...]]


class OutOfBlocksError(RuntimeError):
    """The block pool has no free or evictable block left."""


def _block_hash(parent: bytes | None, tokens: tuple[int, ...]) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    if parent is not None:
        h.update(parent)
    h.update(np.asarray(tokens, dtype=np.int64).tobytes())
    return h.digest()


def _as_ids(token_ids: Iterable[int] | np.ndarray) -> list[int]:
    arr = np.asarray(token_ids)
    if arr.ndim != 1:
        raise ValueError(f"token ids must be 1-D, got shape {arr.shape}")
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"token ids must be integers, got {arr.dtype}")
    return [int(t) for t in arr]


class BlockPool:
    """Physical K/V block storage, allocator and prefix cache shared by sequences."""

    def __init__(
        self,
        cfg: QwenConfig,
        num_blocks: int,
        block_size: int = 16,
        *,
        enable_prefix_caching: bool = True,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.cfg = cfg
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        shape = (
            cfg.num_hidden_layers,
            num_blocks,
            block_size,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
        self.k = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)

        self._ref = [0] * num_blocks
        self._free: list[int] = list(reversed(range(num_blocks)))
        # Cached blocks with ref count 0, least recently released first.
        self._evictable: OrderedDict[int, None] = OrderedDict()
        self._key: list[BlockKey | None] = [None] * num_blocks
        self._cached: dict[BlockKey, int] = {}

    # --- properties ---------------------------------------------------------

    @property
    def num_layers(self) -> int:
        return self.k.shape[0]

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes

    @property
    def num_free_blocks(self) -> int:
        """Blocks that can be allocated, including evictable cached blocks."""
        return len(self._free) + len(self._evictable)

    @property
    def num_cached_blocks(self) -> int:
        """Full blocks registered for prefix reuse, referenced or not."""
        return len(self._cached)

    def ref_count(self, block: int) -> int:
        return self._ref[block]

    # --- allocation ---------------------------------------------------------

    def _allocate(self) -> int:
        if self._free:
            block = self._free.pop()
        elif self._evictable:
            block, _ = self._evictable.popitem(last=False)
            self._forget(block)
        else:
            raise OutOfBlocksError(
                f"out of KV cache blocks: all {self.num_blocks} blocks are in use"
            )
        self._ref[block] = 1
        self._key[block] = None
        return block

    def _incref(self, block: int) -> None:
        if self._ref[block] == 0:
            del self._evictable[block]
        self._ref[block] += 1

    def _decref(self, block: int) -> None:
        if self._ref[block] <= 0:
            raise RuntimeError(f"block {block} freed too many times")
        self._ref[block] -= 1
        if self._ref[block] == 0:
            if self._key[block] is not None:
                self._evictable[block] = None
            else:
                self._free.append(block)

    def _forget(self, block: int) -> None:
        key = self._key[block]
        if key is not None and self._cached.get(key) == block:
            del self._cached[key]
        self._key[block] = None

    def _register(self, block: int, key: BlockKey) -> None:
        """Make a full, computed block findable by content for prefix reuse."""
        if not self.enable_prefix_caching or self._key[block] is not None or key in self._cached:
            # A key that is already cached elsewhere (e.g. after copy-on-write)
            # keeps its first block; the duplicate is simply not registered.
            return
        self._cached[key] = block
        self._key[block] = key

    def _copy_block(self, src: int) -> int:
        dst = self._allocate()
        self.k[:, dst] = self.k[:, src]
        self.v[:, dst] = self.v[:, src]
        return dst

    # --- sequences ----------------------------------------------------------

    def new_sequence(
        self, token_ids: Iterable[int] | np.ndarray, *, reuse_prefix: bool = True
    ) -> PagedSequence:
        """Create a sequence holding ``token_ids`` (none of them computed yet,
        except for reused prefix blocks).

        With prefix caching enabled, full blocks at the start of ``token_ids``
        that match cached blocks are shared instead of allocated, and the
        sequence's ``length`` starts after them, so only ``token_ids[length:]``
        has to go through the model. At least the last token is always left to
        compute. Raises :class:`OutOfBlocksError` if the pool cannot hold the
        sequence; nothing is allocated in that case.
        """
        seq = PagedSequence(self)
        seq.append(token_ids, reuse_prefix=reuse_prefix)
        return seq

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)


class PagedSequence:
    """One sequence's block table and token ids inside a :class:`BlockPool`.

    Use :meth:`BlockPool.new_sequence` or :meth:`fork` to create one. Call
    :meth:`free` when the sequence is finished so its blocks can be reused;
    full blocks stay in the prefix cache until they are evicted.
    """

    def __init__(self, pool: BlockPool) -> None:
        self.pool = pool
        self.block_table: list[int] = []
        self.token_ids: list[int] = []
        self.length = 0
        self.num_prefix_tokens = 0
        self.freed = False
        self._in_pass = False

    # --- KVCache-compatible interface ---------------------------------------

    @property
    def num_layers(self) -> int:
        return self.pool.num_layers

    @property
    def max_len(self) -> int:
        """Token slots in the blocks currently held by this sequence."""
        return len(self.block_table) * self.pool.block_size

    @property
    def num_tokens(self) -> int:
        """Tokens appended so far, computed or not."""
        return len(self.token_ids)

    def _check_alive(self) -> None:
        if self.freed:
            raise ValueError("sequence has been freed")

    def check_room(self, n: int) -> None:
        self._check_alive()
        if self.length + n > self.num_tokens:
            raise ValueError(
                f"paged sequence holds {self.num_tokens} tokens, {self.length} computed; "
                f"{n} new tokens need append() first"
            )

    def update(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Store ``k``/``v`` (``[n, kv_heads, head_dim]``) for the pending tokens of
        one layer and return the keys/values for all positions so far."""
        pool = self.pool
        n = k.shape[0]
        if k.shape != v.shape or k.shape[1:] != pool.k.shape[3:]:
            raise ValueError(f"expected [n, {pool.k.shape[3]}, {pool.k.shape[4]}], got {k.shape}")
        self.check_room(n)
        bs = pool.block_size
        end = self.length + n
        if n > 0 and not self._in_pass:
            # Once per pass, before any layer writes: copy every shared block
            # this pass writes into.
            first, last = self.length // bs, (end - 1) // bs
            shared = [b for b in range(first, last + 1) if pool.ref_count(self.block_table[b]) > 1]
            if len(shared) > pool.num_free_blocks:
                raise OutOfBlocksError(
                    f"out of KV cache blocks: copy-on-write needs {len(shared)}, "
                    f"{pool.num_free_blocks} free of {pool.num_blocks}"
                )
            for b in shared:
                self._ensure_private(b)
        self._in_pass = True
        for pos in range(self.length, end):
            block = self.block_table[pos // bs]
            pool.k[layer_idx, block, pos % bs] = k[pos - self.length]
            pool.v[layer_idx, block, pos % bs] = v[pos - self.length]
        return self.gather(layer_idx, end)

    def advance(self, n: int) -> None:
        self.check_room(n)
        self.length += n
        self._in_pass = False
        self._register_full_blocks()

    def reset(self) -> None:
        """Drop the sequence's tokens and blocks but keep it usable."""
        self._release_blocks()
        self.token_ids = []
        self.length = 0
        self.num_prefix_tokens = 0
        self.freed = False

    # --- lifecycle ----------------------------------------------------------

    def append(self, token_ids: Iterable[int] | np.ndarray, *, reuse_prefix: bool = False) -> None:
        """Add tokens that will be computed by the next forward passes.

        ``reuse_prefix`` only has an effect on an empty sequence and is used by
        :meth:`BlockPool.new_sequence`.
        """
        self._check_alive()
        ids = _as_ids(token_ids)
        if not ids:
            return
        pool = self.pool
        bs = pool.block_size
        start = self.num_tokens
        new_total = start + len(ids)

        shared: list[int] = []
        if reuse_prefix and start == 0 and pool.enable_prefix_caching:
            parent: bytes | None = None
            # Never reuse the last token: its logits pick the next token.
            for b in range((new_total - 1) // bs):
                chunk = tuple(ids[b * bs : (b + 1) * bs])
                hit = pool._cached.get((parent, chunk))
                if hit is None:
                    break
                shared.append(hit)
                parent = _block_hash(parent, chunk)

        kept = len(self.block_table) + len(shared)
        fresh_needed = max(pool.blocks_needed(new_total) - kept, 0)
        # Cached hits with ref count 0 are counted as free, but sharing them
        # takes them off the evictable list.
        reclaimable = pool.num_free_blocks - sum(pool.ref_count(b) == 0 for b in shared)
        if fresh_needed > reclaimable:
            raise OutOfBlocksError(
                f"out of KV cache blocks: need {fresh_needed}, "
                f"{reclaimable} free of {pool.num_blocks}"
            )
        for hit in shared:
            pool._incref(hit)
        self.block_table.extend(shared)
        for _ in range(fresh_needed):
            self.block_table.append(pool._allocate())
        self.token_ids.extend(ids)
        if reuse_prefix and start == 0:
            self.length = len(shared) * bs
            self.num_prefix_tokens = self.length

    def next_inputs(self, token_ids: Iterable[int] | np.ndarray) -> np.ndarray:
        """Append ``token_ids`` and return the ids the next forward pass takes.

        Those are all appended tokens that are not computed yet. When full
        prefix blocks were reused this starts before ``token_ids``.
        """
        self.append(token_ids)
        return self.pending_ids()

    def pending_ids(self) -> np.ndarray:
        """Token ids that are appended but not computed yet (int64)."""
        return np.array(self.token_ids[self.length :], dtype=np.int64)

    def fork(self) -> PagedSequence:
        """A copy that shares all blocks with this sequence (copy-on-write).

        Both sequences must be between forward passes (not inside one).
        """
        self._check_alive()
        if self._in_pass:
            raise ValueError("cannot fork a sequence in the middle of a forward pass")
        child = PagedSequence(self.pool)
        for block in self.block_table:
            self.pool._incref(block)
        child.block_table = list(self.block_table)
        child.token_ids = list(self.token_ids)
        child.length = self.length
        child.num_prefix_tokens = self.num_prefix_tokens
        return child

    def free(self) -> None:
        """Release this sequence's references. Full blocks stay cached for reuse."""
        if self.freed:
            return
        self._release_blocks()
        self.freed = True

    def _release_blocks(self) -> None:
        for block in self.block_table:
            self.pool._decref(block)
        self.block_table = []
        self._in_pass = False

    def _ensure_private(self, b: int) -> None:
        """Copy-on-write logical block ``b`` if another sequence holds it too."""
        pool = self.pool
        if b >= len(self.block_table):
            return
        block = self.block_table[b]
        if pool.ref_count(block) > 1:
            new_block = pool._copy_block(block)
            pool._decref(block)
            self.block_table[b] = new_block

    def _register_full_blocks(self) -> None:
        pool = self.pool
        if not pool.enable_prefix_caching:
            return
        bs = pool.block_size
        parent: bytes | None = None
        for b in range(self.length // bs):
            chunk = tuple(self.token_ids[b * bs : (b + 1) * bs])
            pool._register(self.block_table[b], (parent, chunk))
            parent = _block_hash(parent, chunk)

    # --- reading ------------------------------------------------------------

    def gather(self, layer_idx: int, end: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Contiguous keys and values ``[end, kv_heads, head_dim]`` for one layer.

        ``end`` defaults to the computed length. The reference attention wants
        contiguous K/V, so this is how paged storage reaches it.
        """
        self._check_alive()
        pool = self.pool
        end = self.length if end is None else end
        if end < 0 or end > self.max_len:
            raise ValueError(f"end must be in [0, {self.max_len}], got {end}")
        bs = pool.block_size
        shape = (end, pool.k.shape[3], pool.k.shape[4])
        k = np.empty(shape, dtype=np.float32)
        v = np.empty(shape, dtype=np.float32)
        for start in range(0, end, bs):
            block = self.block_table[start // bs]
            take = min(bs, end - start)
            k[start : start + take] = pool.k[layer_idx, block, :take]
            v[start : start + take] = pool.v[layer_idx, block, :take]
        return k, v
