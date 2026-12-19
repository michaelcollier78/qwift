import numpy as np
import pytest
from test_kv_cache import CONFIGS, QWEN3, tiny_weights

from qwift.config import QwenConfig
from qwift.generate import greedy_generate
from qwift.kv_cache import KVCache
from qwift.model import forward
from qwift.safetensors_io import bf16_to_float32, float32_to_bf16, save_file
from qwift.weights import load_checkpoint

PROMPT = np.array([3, 17, 0, 42, 8])


def greedy_by_recompute(w, cfg, prompt, n):
    """Greedy decoding with no cache: re-run the whole sequence every step."""
    seq = list(prompt)
    for _ in range(n):
        seq.append(int(np.argmax(forward(w, cfg, np.array(seq))[-1])))
    return np.array(seq[len(prompt) :])


@pytest.mark.parametrize("raw", CONFIGS, ids=["qwen2-swa", "qwen3", "qwen3-yarn"])
def test_greedy_matches_full_recompute(raw):
    cfg = QwenConfig.from_dict(raw)
    # Larger weights make the argmax decisive, so float noise can't flip a token.
    w = {k: v * 2.5 for k, v in tiny_weights(cfg, seed=7).items()}
    got = greedy_generate(w, cfg, PROMPT, 10)
    np.testing.assert_array_equal(got, greedy_by_recompute(w, cfg, PROMPT, 10))
    assert got.dtype == np.int64 and got.shape == (10,)


def test_stops_after_eos_and_includes_it():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=7)
    full = greedy_generate(w, cfg, PROMPT, 8)
    eos = int(full[3])
    first = int(np.flatnonzero(full == eos)[0])
    got = greedy_generate(w, cfg, PROMPT, 8, eos_token_id=[999, eos])
    np.testing.assert_array_equal(got, full[: first + 1])


def test_zero_new_tokens_and_bad_inputs():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg)
    assert greedy_generate(w, cfg, PROMPT, 0).shape == (0,)
    with pytest.raises(ValueError):
        greedy_generate(w, cfg, PROMPT, -1)
    with pytest.raises(ValueError):
        greedy_generate(w, cfg, np.array([], dtype=np.int64), 3)


def test_passed_cache_must_be_empty_and_fits_exactly():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg)
    cache = KVCache(cfg, max_len=len(PROMPT) + 3)
    greedy_generate(w, cfg, PROMPT, 4, kv_cache=cache)
    assert cache.length == len(PROMPT) + 3
    with pytest.raises(ValueError, match="empty"):
        greedy_generate(w, cfg, PROMPT, 1, kv_cache=cache)


def test_bf16_checkpoint_decodes_like_widened_weights(tmp_path):
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=11)
    bf16 = {k: float32_to_bf16(v) for k, v in w.items()}
    save_file({k: ("BF16", v) for k, v in bf16.items()}, tmp_path / "model.safetensors")
    ckpt = load_checkpoint(tmp_path, cfg)
    widened = {k: bf16_to_float32(v) for k, v in bf16.items()}
    np.testing.assert_array_equal(
        greedy_generate(ckpt, cfg, PROMPT, 6), greedy_generate(widened, cfg, PROMPT, 6)
    )
