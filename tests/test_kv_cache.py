import numpy as np
import pytest

from qwift.config import QwenConfig
from qwift.kv_cache import KVCache
from qwift.model import forward
from qwift.weights import expected_weight_shapes

BASE = {
    "vocab_size": 48,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
}
QWEN2_SWA = {
    **BASE,
    "model_type": "qwen2",
    "tie_word_embeddings": True,
    "use_sliding_window": True,
    "sliding_window": 4,
    "max_window_layers": 1,
}
QWEN3 = {**BASE, "model_type": "qwen3", "head_dim": 16, "tie_word_embeddings": False}
QWEN3_YARN = {
    **QWEN3,
    "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 16},
}
CONFIGS = [QWEN2_SWA, QWEN3, QWEN3_YARN]
IDS = np.array([3, 17, 0, 42, 8, 8, 25, 11, 47, 5, 30, 2])


def tiny_weights(cfg, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in expected_weight_shapes(cfg).items():
        scale = 0.1 if name.endswith("norm.weight") else 0.2
        base = 1.0 if name.endswith("norm.weight") else 0.0
        out[name] = (base + scale * rng.standard_normal(shape)).astype(np.float32)
    return out


@pytest.mark.parametrize("raw", CONFIGS, ids=["qwen2-swa", "qwen3", "qwen3-yarn"])
@pytest.mark.parametrize("chunks", [[12], [5, 1, 1, 1, 1, 1, 1, 1], [1] * 12, [3, 4, 5]])
def test_cached_chunks_match_full_forward(raw, chunks):
    cfg = QwenConfig.from_dict(raw)
    w = tiny_weights(cfg)
    full = forward(w, cfg, IDS)

    cache = KVCache(cfg, max_len=len(IDS))
    pieces, pos = [], 0
    for n in chunks:
        pieces.append(forward(w, cfg, IDS[pos : pos + n], kv_cache=cache))
        pos += n
        assert cache.length == pos
    np.testing.assert_allclose(np.concatenate(pieces), full, rtol=1e-5, atol=1e-5)


def test_sliding_window_actually_masks_cached_keys():
    # The window (4) is shorter than the sequence, so a decode step that ignored
    # the mask on cached keys would disagree with the full forward pass.
    cfg = QwenConfig.from_dict(QWEN2_SWA)
    w = tiny_weights(cfg, seed=3)
    no_window = QwenConfig.from_dict({**QWEN2_SWA, "use_sliding_window": False})
    assert not np.allclose(forward(w, cfg, IDS)[-1], forward(w, no_window, IDS)[-1], atol=1e-4)

    cache = KVCache(cfg, max_len=len(IDS))
    forward(w, cfg, IDS[:-1], kv_cache=cache)
    last = forward(w, cfg, IDS[-1:], kv_cache=cache)
    np.testing.assert_allclose(last[0], forward(w, cfg, IDS)[-1], rtol=1e-5, atol=1e-5)


def test_cache_shapes_and_bytes():
    cfg = QwenConfig.from_dict(QWEN3)
    cache = KVCache(cfg, max_len=20)
    assert cache.k.shape == (2, 20, 2, 16)
    assert cache.nbytes == cfg.kv_cache_bytes(20, "float32")


def test_cache_overflow_leaves_length_unchanged():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg)
    cache = KVCache(cfg, max_len=6)
    forward(w, cfg, IDS[:4], kv_cache=cache)
    with pytest.raises(ValueError, match="KV cache full"):
        forward(w, cfg, IDS[4:7], kv_cache=cache)
    assert cache.length == 4
    # Still usable after the failed call.
    out = forward(w, cfg, IDS[4:6], kv_cache=cache)
    np.testing.assert_allclose(out, forward(w, cfg, IDS[:6])[4:], rtol=1e-5, atol=1e-5)


def test_cache_layer_mismatch_rejected():
    cfg = QwenConfig.from_dict(QWEN3)
    other = QwenConfig.from_dict({**QWEN3, "num_hidden_layers": 3})
    with pytest.raises(ValueError, match="layers"):
        forward(tiny_weights(cfg), cfg, IDS[:2], kv_cache=KVCache(other, max_len=8))


def test_reset_starts_a_new_sequence():
    cfg = QwenConfig.from_dict(QWEN2_SWA)
    w = tiny_weights(cfg)
    cache = KVCache(cfg, max_len=12)
    forward(w, cfg, IDS[:7], kv_cache=cache)
    cache.reset()
    np.testing.assert_allclose(
        forward(w, cfg, IDS[7:], kv_cache=cache), forward(w, cfg, IDS[7:]), rtol=1e-5, atol=1e-5
    )
