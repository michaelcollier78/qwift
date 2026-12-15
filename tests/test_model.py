import numpy as np
import pytest

from qwift.config import QwenConfig
from qwift.layers import linear, rms_norm, self_attention, swiglu_mlp
from qwift.model import decoder_layer, forward, hidden_states
from qwift.rope import rope_cos_sin, rope_inv_freq_for_config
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

QWEN2 = {
    **BASE,
    "model_type": "qwen2",
    "tie_word_embeddings": True,
    "use_sliding_window": True,
    "sliding_window": 4,
    "max_window_layers": 1,
}
QWEN3 = {**BASE, "model_type": "qwen3", "head_dim": 16, "tie_word_embeddings": False}

IDS = np.array([3, 17, 0, 42, 8, 8, 25, 11, 47, 5])


def tiny_weights(cfg, seed):
    """Deterministic float32 weights: norms near 1, everything else N(0, 0.2^2)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in expected_weight_shapes(cfg).items():
        if name.endswith("norm.weight"):
            out[name] = (1.0 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        else:
            out[name] = (0.2 * rng.standard_normal(shape)).astype(np.float32)
    return out


def _layer(weights, i):
    p = f"model.layers.{i}."
    return {k[len(p) :]: v for k, v in weights.items() if k.startswith(p)}


@pytest.mark.parametrize("raw", [QWEN2, QWEN3], ids=["qwen2", "qwen3"])
def test_forward_matches_hand_composition(raw):
    cfg = QwenConfig.from_dict(raw)
    w = tiny_weights(cfg, 0)
    seq = len(IDS)
    inv, scale = rope_inv_freq_for_config(cfg, seq)
    cos, sin = rope_cos_sin(inv, np.arange(seq), scale)

    h = w["model.embed_tokens.weight"][IDS]
    for i in range(cfg.num_hidden_layers):
        lw = _layer(w, i)
        attn = {k[len("self_attn.") :]: v for k, v in lw.items() if k.startswith("self_attn.")}
        x = rms_norm(h, lw["input_layernorm.weight"], cfg.rms_norm_eps)
        h = h + self_attention(x, attn, cfg, cos, sin, layer_idx=i)
        x = rms_norm(h, lw["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        mlp = [lw[f"mlp.{n}_proj.weight"] for n in ("gate", "up", "down")]
        h = h + swiglu_mlp(x, *mlp)
    h = rms_norm(h, w["model.norm.weight"], cfg.rms_norm_eps)
    head = w["model.embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight"]
    want = linear(h, head)

    logits = forward(w, cfg, IDS)
    assert logits.shape == (seq, cfg.vocab_size)
    assert logits.dtype == np.float32
    np.testing.assert_allclose(logits, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("raw", [QWEN2, QWEN3], ids=["qwen2", "qwen3"])
def test_forward_is_causal(raw):
    # Logits for a prefix must not depend on the tokens that follow it.
    cfg = QwenConfig.from_dict(raw)
    w = tiny_weights(cfg, 1)
    full = forward(w, cfg, IDS)
    prefix = forward(w, cfg, IDS[:6])
    np.testing.assert_allclose(prefix, full[:6], rtol=1e-5, atol=1e-5)
    other = forward(w, cfg, np.concatenate([IDS[:6], [1, 2, 3]]))
    np.testing.assert_allclose(other[:6], full[:6], rtol=1e-5, atol=1e-5)


def test_tied_head_uses_embedding_and_ignores_stray_lm_head():
    cfg = QwenConfig.from_dict(QWEN2)
    w = tiny_weights(cfg, 2)
    base = forward(w, cfg, IDS)
    w["lm_head.weight"] = np.zeros((cfg.vocab_size, cfg.hidden_size), np.float32)
    np.testing.assert_array_equal(forward(w, cfg, IDS), base)


def test_untied_head_is_used():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, 2)
    h = hidden_states(w, cfg, IDS)
    np.testing.assert_allclose(
        forward(w, cfg, IDS), h @ w["lm_head.weight"].T, rtol=1e-6, atol=1e-6
    )


def test_sliding_window_only_on_upper_layers():
    cfg = QwenConfig.from_dict(QWEN2)
    no_window = QwenConfig.from_dict({**QWEN2, "use_sliding_window": False})
    w = tiny_weights(cfg, 3)
    a, b = forward(w, cfg, IDS), forward(w, no_window, IDS)
    # Positions inside the 4-token window see the same keys either way.
    np.testing.assert_allclose(a[:4], b[:4], rtol=1e-5, atol=1e-5)
    assert np.abs(a[4:] - b[4:]).max() > 1e-3


def test_decoder_layer_rejects_moe_layers():
    raw = {
        **QWEN3,
        "model_type": "qwen3_moe",
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 8,
    }
    cfg = QwenConfig.from_dict(raw)
    h = np.zeros((2, cfg.hidden_size), np.float32)
    cos = sin = np.zeros((2, cfg.head_dim), np.float32)
    with pytest.raises(NotImplementedError, match="mixture-of-experts"):
        decoder_layer(h, {}, cfg, cos, sin, 0)


@pytest.mark.parametrize(
    "ids, err",
    [
        (np.array([], dtype=np.int64), ValueError),
        (np.array([[1, 2]]), ValueError),
        (np.array([1.0, 2.0]), TypeError),
        (np.array([1, 48]), ValueError),
        (np.array([-1, 2]), ValueError),
    ],
)
def test_bad_input_ids(ids, err):
    cfg = QwenConfig.from_dict(QWEN3)
    with pytest.raises(err):
        forward(tiny_weights(cfg, 0), cfg, ids)
