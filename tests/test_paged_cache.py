import numpy as np
import pytest
from test_kv_cache import QWEN3, tiny_weights

from qwift.config import QwenConfig
from qwift.model import hidden_states
from qwift.paged_cache import BlockPool, OutOfBlocksError, PagedSequence

CFG = QwenConfig.from_dict(QWEN3)


def fill(seq, n_layers=None):
    """Pretend a forward pass: write recognisable K/V for the pending tokens."""
    pool = seq.pool
    pending = seq.num_tokens - seq.length
    n_layers = pool.num_layers if n_layers is None else n_layers
    base = np.array(seq.token_ids[seq.length :], dtype=np.float32)
    for layer in range(n_layers):
        k = np.zeros((pending, CFG.num_key_value_heads, CFG.head_dim), dtype=np.float32)
        k[..., 0] = base[:, None] + 100 * layer
        seq.update(layer, k, -k)
    seq.advance(pending)


def stored_tokens(seq, layer=0):
    k, _ = seq.gather(layer)
    return (k[:, 0, 0] - 100 * layer).astype(int).tolist()


def make_pool(num_blocks=16, block_size=4, **kw):
    return BlockPool(CFG, num_blocks=num_blocks, block_size=block_size, **kw)


# --- allocator --------------------------------------------------------------


def test_pool_layout_matches_config():
    pool = make_pool(num_blocks=5, block_size=4)
    assert pool.k.shape == (2, 5, 4, 2, 16)
    assert pool.k.dtype == np.float32
    assert pool.num_free_blocks == 5
    for bad in ({"num_blocks": 0}, {"block_size": 0}):
        with pytest.raises(ValueError):
            BlockPool(CFG, **{"num_blocks": 4, "block_size": 4, **bad})


def test_blocks_are_allocated_as_tokens_cross_boundaries():
    pool = make_pool(block_size=4)
    seq = pool.new_sequence([1, 2, 3])
    assert len(seq.block_table) == 1 and seq.max_len == 4
    seq.append([4])
    assert len(seq.block_table) == 1
    seq.append([5])
    assert len(seq.block_table) == 2
    assert pool.num_free_blocks == 14


def test_free_returns_blocks_and_is_idempotent():
    pool = make_pool()
    seq = pool.new_sequence(range(9))
    assert pool.num_free_blocks == 13
    seq.free()
    seq.free()
    assert pool.num_free_blocks == 16
    with pytest.raises(ValueError, match="freed"):
        seq.append([1])


def test_out_of_blocks_leaves_pool_unchanged():
    pool = make_pool(num_blocks=3, block_size=4)
    a = pool.new_sequence(range(8))  # 2 blocks
    with pytest.raises(OutOfBlocksError, match="out of KV cache blocks"):
        pool.new_sequence(range(8))  # needs 2, only 1 free
    assert pool.num_free_blocks == 1
    b = pool.new_sequence([1])
    with pytest.raises(OutOfBlocksError):
        a.append(range(20))
    assert a.num_tokens == 8 and len(a.block_table) == 2
    b.free()


def test_forward_without_append_is_rejected():
    pool = make_pool()
    seq = pool.new_sequence([1, 2])
    fill(seq)
    with pytest.raises(ValueError, match="append"):
        hidden_states(tiny_weights(CFG), CFG, np.array([3]), seq)
    assert seq.length == 2


# --- prefix cache -----------------------------------------------------------


def test_full_blocks_are_shared_by_identical_prefixes():
    pool = make_pool(block_size=4)
    prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13]
    a = pool.new_sequence(prompt)
    assert a.length == 0
    fill(a)
    assert pool.num_cached_blocks == 2
    a_table = list(a.block_table)
    a.free()
    # Both full blocks are cached but unreferenced, so still counted as free.
    assert pool.num_free_blocks == 16

    b = pool.new_sequence(prompt + [20, 21])
    assert b.num_prefix_tokens == 8 and b.length == 8
    assert b.block_table[:2] == a_table[:2]
    assert all(pool.ref_count(x) == 1 for x in b.block_table[:2])
    assert stored_tokens(b) == prompt[:8]
    np.testing.assert_array_equal(b.pending_ids(), [13, 20, 21])
    assert len(b.block_table) == 3


def test_last_prompt_token_is_never_reused():
    pool = make_pool(block_size=4)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]  # exactly two full blocks
    a = pool.new_sequence(prompt)
    fill(a)
    b = pool.new_sequence(prompt)
    # Only the first block is reused; the second holds the last token.
    assert b.length == 4
    assert b.block_table[1] != a.block_table[1]


def test_prefix_chain_requires_the_same_earlier_blocks():
    pool = make_pool(block_size=4)
    a = pool.new_sequence([1, 2, 3, 4, 5, 6, 7, 8, 9])
    fill(a)
    # Same second block [5, 6, 7, 8] but a different first block: no reuse.
    b = pool.new_sequence([9, 9, 9, 9, 5, 6, 7, 8, 1])
    assert b.length == 0
    # Same first block, different second: only the first is reused.
    c = pool.new_sequence([1, 2, 3, 4, 5, 6, 7, 0, 1])
    assert c.length == 4


def test_partial_tail_blocks_are_not_shared():
    pool = make_pool(block_size=4)
    a = pool.new_sequence([1, 2, 3, 4, 5, 6])
    fill(a)
    assert pool.num_cached_blocks == 1
    b = pool.new_sequence([1, 2, 3, 4, 5, 6])
    assert b.length == 4
    assert b.block_table[1] != a.block_table[1]


def test_disabled_prefix_caching():
    pool = make_pool(block_size=4, enable_prefix_caching=False)
    a = pool.new_sequence([1, 2, 3, 4, 5])
    fill(a)
    assert pool.num_cached_blocks == 0
    a.free()
    assert pool.num_free_blocks == 16
    assert pool.new_sequence([1, 2, 3, 4, 5]).length == 0


def test_lru_eviction_of_unreferenced_cached_blocks():
    pool = make_pool(num_blocks=3, block_size=2)
    a = pool.new_sequence([1, 2, 3])
    fill(a)
    a.free()  # block [1, 2] cached
    b = pool.new_sequence([7, 8, 9])
    fill(b)
    b.free()  # block [7, 8] cached
    c = pool.new_sequence([4, 5, 6])
    fill(c)
    c.free()  # needs blocks: evicts [1, 2], the least recently released
    assert pool.num_cached_blocks == 2
    assert (None, (1, 2)) not in pool._cached
    assert (None, (7, 8)) in pool._cached and (None, (4, 5)) in pool._cached

    hit = pool.new_sequence([7, 8, 9])
    assert hit.length == 2
    hit.free()
    miss = pool.new_sequence([1, 2, 3])
    assert miss.length == 0


def test_referenced_cached_blocks_are_not_evicted():
    pool = make_pool(num_blocks=2, block_size=2)
    a = pool.new_sequence([1, 2, 3])
    fill(a)  # holds 2 blocks, first one cached
    with pytest.raises(OutOfBlocksError):
        pool.new_sequence([1, 2, 3])
    assert a.block_table[0] in a.block_table
    # The cached block is still intact for a.
    assert stored_tokens(a) == [1, 2, 3]


def test_reuse_does_not_count_cached_hit_as_free_for_the_rest():
    pool = make_pool(num_blocks=2, block_size=2)
    a = pool.new_sequence([1, 2, 3])
    fill(a)
    a.free()  # 1 cached block + 1 free
    assert pool.num_free_blocks == 2
    with pytest.raises(OutOfBlocksError):
        pool.new_sequence([1, 2, 3, 4, 5, 6])  # hit takes one block, 2 more needed
    seq = pool.new_sequence([1, 2, 3])
    assert seq.length == 2 and pool.num_free_blocks == 0


# --- fork and copy-on-write -------------------------------------------------


def test_fork_shares_blocks_until_a_write():
    pool = make_pool(block_size=4)
    a = pool.new_sequence([1, 2, 3, 4, 5, 6])
    fill(a)
    b = a.fork()
    assert b.block_table == a.block_table and b.length == a.length
    assert all(pool.ref_count(x) == 2 for x in a.block_table)
    free_before = pool.num_free_blocks

    a.append([7])
    fill(a)
    # The partial tail was shared, so a copied it; b still sees the old content.
    assert a.block_table[0] == b.block_table[0]
    assert a.block_table[1] != b.block_table[1]
    assert pool.ref_count(b.block_table[1]) == 1
    assert pool.num_free_blocks == free_before - 1
    assert stored_tokens(a) == [1, 2, 3, 4, 5, 6, 7]
    assert stored_tokens(b) == [1, 2, 3, 4, 5, 6]
    for layer in range(pool.num_layers):
        assert stored_tokens(a, layer) == [1, 2, 3, 4, 5, 6, 7]


def test_fork_at_block_boundary_needs_no_copy():
    pool = make_pool(block_size=4)
    a = pool.new_sequence([1, 2, 3, 4])
    fill(a)
    b = a.fork()
    b.append([9, 10])
    fill(b)
    assert len(b.block_table) == 2 and b.block_table[0] == a.block_table[0]
    assert pool.ref_count(a.block_table[0]) == 2
    assert stored_tokens(b) == [1, 2, 3, 4, 9, 10]


def test_copy_on_write_across_several_blocks_in_one_pass():
    pool = make_pool(block_size=2)
    a = pool.new_sequence([1, 2, 3])
    fill(a)
    a.append([4, 5, 6, 7])  # allocate later blocks before forking
    b = a.fork()
    fill(b)  # writes positions 3..6, touching blocks 1, 2 and 3
    assert b.block_table[0] == a.block_table[0]
    assert all(x != y for x, y in zip(a.block_table[1:], b.block_table[1:], strict=True))
    assert stored_tokens(b) == [1, 2, 3, 4, 5, 6, 7]
    assert a.length == 3 and stored_tokens(a) == [1, 2, 3]
    fill(a)
    assert stored_tokens(a) == [1, 2, 3, 4, 5, 6, 7]


def test_copy_on_write_out_of_blocks():
    pool = make_pool(num_blocks=2, block_size=4)
    a = pool.new_sequence([1, 2, 3])
    fill(a)
    b = a.fork()  # both blocks of the pool? a uses 1
    assert pool.num_free_blocks == 1
    c = b.fork()
    assert pool.num_free_blocks == 1
    b.append([4])
    fill(b)  # copies the shared block into the last free one
    c.append([5])
    with pytest.raises(OutOfBlocksError, match="copy-on-write"):
        fill(c)
    assert stored_tokens(a) == [1, 2, 3]
    assert stored_tokens(b) == [1, 2, 3, 4]


def test_freeing_one_fork_keeps_the_other_alive():
    pool = make_pool(block_size=4)
    a = pool.new_sequence([1, 2, 3, 4, 5])
    fill(a)
    b = a.fork()
    a.free()
    assert stored_tokens(b) == [1, 2, 3, 4, 5]
    assert pool.ref_count(b.block_table[0]) == 1
    b.free()
    assert pool.num_free_blocks == 16


def test_reset_releases_blocks():
    pool = make_pool(block_size=4)
    a = pool.new_sequence([1, 2, 3, 4, 5])
    fill(a)
    a.reset()
    assert a.length == 0 and a.num_tokens == 0 and pool.num_free_blocks == 16
    a.append([6])
    assert isinstance(a, PagedSequence)
