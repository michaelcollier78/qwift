import numpy as np
import pytest
from test_kv_cache import CONFIGS, IDS, QWEN3, tiny_weights

from qwift.config import QwenConfig
from qwift.generate import generate, greedy_generate
from qwift.kv_cache import KVCache
from qwift.model import forward
from qwift.paged_cache import BlockPool, PagedSequence
from qwift.sampling import SamplingParams

NAMES = ["qwen2-swa", "qwen3", "qwen3-yarn"]


def run_paged(w, cfg, seq, ids):
    """Append ids to seq and run the forward pass on whatever is not computed."""
    pending = seq.next_inputs(ids)
    return forward(w, cfg, pending, kv_cache=seq)


@pytest.mark.parametrize("raw", CONFIGS, ids=NAMES)
@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
@pytest.mark.parametrize("chunks", [[12], [5, 1, 1, 1, 1, 1, 1, 1], [1] * 12, [3, 4, 5]])
def test_paged_forward_matches_contiguous_cache(raw, block_size, chunks):
    cfg = QwenConfig.from_dict(raw)
    w = tiny_weights(cfg)
    contiguous = KVCache(cfg, max_len=len(IDS))
    pool = BlockPool(cfg, num_blocks=32, block_size=block_size)
    seq = pool.new_sequence([])
    pos = 0
    for n in chunks:
        want = forward(w, cfg, IDS[pos : pos + n], kv_cache=contiguous)
        got = run_paged(w, cfg, seq, IDS[pos : pos + n])
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
        pos += n
        assert seq.length == contiguous.length == pos
    for layer in range(cfg.num_hidden_layers):
        k, v = seq.gather(layer)
        np.testing.assert_array_equal(k, contiguous.k[layer, :pos])
        np.testing.assert_array_equal(v, contiguous.v[layer, :pos])


@pytest.mark.parametrize("raw", CONFIGS, ids=NAMES)
@pytest.mark.parametrize("block_size", [2, 4])
def test_paged_greedy_decode_matches_contiguous(raw, block_size):
    cfg = QwenConfig.from_dict(raw)
    w = {k: v * 2.5 for k, v in tiny_weights(cfg, seed=7).items()}
    prompt = IDS[:7]
    want = greedy_generate(w, cfg, prompt, 12)
    pool = BlockPool(cfg, num_blocks=16, block_size=block_size)
    seq = pool.new_sequence(prompt)
    got = greedy_generate(w, cfg, prompt, 12, kv_cache=seq)
    np.testing.assert_array_equal(got, want)
    # Everything but the last generated token went through the model.
    assert seq.length == len(prompt) + 11
    # The loop appends the last token it feeds back, which is never computed.
    assert seq.token_ids == list(prompt) + [int(t) for t in want]


@pytest.mark.parametrize("block_size", [1, 3, 8])
def test_paged_sampling_matches_contiguous_with_same_seed(block_size):
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=7)
    prompt = IDS[:6]
    params = SamplingParams(temperature=0.9, top_k=5, top_p=0.9, repetition_penalty=1.1, seed=11)
    want = generate(w, cfg, prompt, 14, params)
    pool = BlockPool(cfg, num_blocks=32, block_size=block_size)
    got = generate(w, cfg, prompt, 14, params, kv_cache=pool.new_sequence([]))
    np.testing.assert_array_equal(got, want)


def test_shared_prefix_prefill_matches_full_prefill():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=3)
    pool = BlockPool(cfg, num_blocks=32, block_size=4)
    system = [3, 17, 0, 42, 8, 8, 25, 11]  # two full blocks
    first = np.array(system + [47, 5])
    a = pool.new_sequence(first)
    run_paged(w, cfg, a, [])
    a.free()

    for tail in ([30, 2, 1], [47], [5, 30, 2, 1, 9, 4]):
        prompt = np.array(system + tail)
        b = pool.new_sequence(prompt)
        assert b.num_prefix_tokens == 8
        got = run_paged(w, cfg, b, [])
        want = forward(w, cfg, prompt)
        assert got.shape[0] == len(prompt) - 8
        np.testing.assert_allclose(got, want[8:], rtol=1e-6, atol=1e-6)
        b.free()


def test_shared_prefix_decode_matches_contiguous_and_diverging_forks():
    cfg = QwenConfig.from_dict(QWEN3)
    w = {k: v * 2.5 for k, v in tiny_weights(cfg, seed=7).items()}
    pool = BlockPool(cfg, num_blocks=64, block_size=3)
    system = [3, 17, 0, 42, 8, 8]
    warm = np.array(system + [25])
    a = pool.new_sequence(warm)
    greedy_generate(w, cfg, warm, 3, kv_cache=a)
    a.free()

    prompt = np.array(system + [11, 47, 5])
    want = greedy_generate(w, cfg, prompt, 10)
    b = pool.new_sequence(prompt)
    assert b.num_prefix_tokens == 6
    got = greedy_generate(w, cfg, prompt, 10, kv_cache=b)
    np.testing.assert_array_equal(got, want)

    # Two continuations of b: one keeps greedy, one is forced to another token.
    c = b.fork()
    d = b.fork()
    forced = (int(want[-1]) + 1) % cfg.vocab_size
    c.append([int(want[-1])])
    d.append([forced])
    logits_c = forward(w, cfg, c.pending_ids(), kv_cache=c)[-1]
    logits_d = forward(w, cfg, d.pending_ids(), kv_cache=d)[-1]
    full_c = np.array(c.token_ids)
    full_d = np.array(d.token_ids)
    np.testing.assert_allclose(logits_c, forward(w, cfg, full_c)[-1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(logits_d, forward(w, cfg, full_d)[-1], rtol=1e-4, atol=1e-4)
    assert not np.allclose(logits_c, logits_d, atol=1e-4)


def test_interleaved_sequences_share_the_pool_correctly():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=5)
    pool = BlockPool(cfg, num_blocks=32, block_size=4)
    prompts = [IDS[:5], IDS[2:11], IDS[:5]]
    seqs = [pool.new_sequence(p) for p in prompts[:2]]
    outs = [[] for _ in prompts]
    for step in range(6):
        if step == 1:
            # Created after the first sequence's prefill, so it can share its prefix.
            seqs.append(pool.new_sequence(prompts[2]))
        for i, seq in enumerate(seqs):
            if not outs[i]:
                outs[i].append(run_paged(w, cfg, seq, [])[-1])
            else:
                tok = int(np.argmax(outs[i][-1]))
                outs[i].append(run_paged(w, cfg, seq, [tok])[-1])
    for i, p in enumerate(prompts):
        ref = KVCache(cfg, max_len=32)
        want = [forward(w, cfg, p, kv_cache=ref)[-1]]
        for _ in range(5):
            want.append(forward(w, cfg, [int(np.argmax(want[-1]))], kv_cache=ref)[-1])
        np.testing.assert_allclose(
            np.array(outs[i]), np.array(want[: len(outs[i])]), rtol=1e-5, atol=1e-5
        )  # third joins one step late
    # The third prompt repeats the first, but the first sequence still holds
    # its blocks, so the prefix is shared by reference counting.
    assert seqs[2].num_prefix_tokens == 4
    assert seqs[2].block_table[0] == seqs[0].block_table[0]
    assert pool.ref_count(seqs[0].block_table[0]) == 2


def test_paged_sequence_input_checks():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg)
    pool = BlockPool(cfg, num_blocks=8, block_size=4)
    with pytest.raises(ValueError, match="prompt tokens"):
        greedy_generate(w, cfg, IDS[:4], 2, kv_cache=pool.new_sequence(IDS[:3]))
    seq = pool.new_sequence(IDS[:4])
    run_paged(w, cfg, seq, [])
    with pytest.raises(ValueError, match="already computed"):
        greedy_generate(w, cfg, IDS[:4], 2, kv_cache=seq)
    assert isinstance(seq, PagedSequence)
