import numpy as np
import pytest

from qwift.config import QwenConfig
from qwift.layers import gqa_attention, linear, rms_norm, self_attention, silu, swiglu_mlp
from qwift.rope import apply_rope, rope_cos_sin, rope_inv_freq_for_config
from qwift.weights import expected_weight_shapes


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_linear_uses_out_in_layout(rng):
    x = rng.standard_normal((3, 5)).astype(np.float32)
    w = rng.standard_normal((7, 5)).astype(np.float32)
    b = rng.standard_normal(7).astype(np.float32)
    y = linear(x, w, b)
    assert y.shape == (3, 7)
    np.testing.assert_allclose(y[1, 2], x[1] @ w[2] + b[2], rtol=1e-6)


def test_rms_norm_matches_definition(rng):
    x = rng.standard_normal((2, 3, 8)).astype(np.float32)
    w = rng.standard_normal(8).astype(np.float32)
    eps = 1e-6
    want = w * x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps)
    np.testing.assert_allclose(rms_norm(x, w, eps), want, rtol=1e-5, atol=1e-6)


def test_rms_norm_unit_weight_gives_unit_rms(rng):
    x = 100.0 * rng.standard_normal((4, 16)).astype(np.float32)
    y = rms_norm(x, np.ones(16, np.float32), 1e-6)
    np.testing.assert_allclose(np.sqrt((y**2).mean(-1)), 1.0, rtol=1e-5)


def test_rms_norm_is_scale_invariant_and_eps_guards_zero(rng):
    x = rng.standard_normal((3, 8)).astype(np.float32)
    w = np.ones(8, np.float32)
    np.testing.assert_allclose(rms_norm(5.0 * x, w, 1e-12), rms_norm(x, w, 1e-12), rtol=1e-5)
    assert np.all(rms_norm(np.zeros((2, 8)), w, 1e-6) == 0.0)


def test_rms_norm_upcasts_half_inputs(rng):
    x = rng.standard_normal((2, 8)).astype(np.float16)
    y = rms_norm(x, np.ones(8, np.float16), 1e-6)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y, rms_norm(x.astype(np.float32), np.ones(8), 1e-6))


def test_rms_norm_rejects_wrong_weight_shape():
    with pytest.raises(ValueError, match="weight shape"):
        rms_norm(np.zeros((2, 8)), np.ones(4), 1e-6)


def test_silu_values_and_extremes():
    x = np.array([-1000.0, -2.0, 0.0, 1.0, 1000.0], np.float32)
    with np.errstate(all="raise"):
        y = silu(x)
    want = np.array([0.0, -2.0 / (1 + np.exp(2.0)), 0.0, 1.0 / (1 + np.exp(-1.0)), 1000.0])
    np.testing.assert_allclose(y, want, rtol=1e-6, atol=1e-6)


def test_swiglu_mlp_matches_elementwise_definition(rng):
    hidden, inter = 6, 10
    x = rng.standard_normal((4, hidden)).astype(np.float32)
    gate = rng.standard_normal((inter, hidden)).astype(np.float32)
    up = rng.standard_normal((inter, hidden)).astype(np.float32)
    down = rng.standard_normal((hidden, inter)).astype(np.float32)
    y = swiglu_mlp(x, gate, up, down)
    assert y.shape == (4, hidden)

    g = x.astype(np.float64) @ gate.T
    want = ((g / (1 + np.exp(-g))) * (x @ up.T)) @ down.T
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-5)


def naive_attention(q, k, v, allowed):
    """Loop-per-head reference with an explicit boolean mask [q_len, kv_len]."""
    q_len, heads, d = q.shape
    group = heads // k.shape[1]
    out = np.zeros_like(q, dtype=np.float64)
    for h in range(heads):
        s = (q[:, h].astype(np.float64) @ k[:, h // group].T) / np.sqrt(d)
        s = np.where(allowed, s, -np.inf)
        p = np.exp(s - s.max(-1, keepdims=True))
        out[:, h] = (p / p.sum(-1, keepdims=True)) @ v[:, h // group]
    return out


def test_gqa_attention_matches_naive_causal(rng):
    q = rng.standard_normal((5, 4, 8)).astype(np.float32)
    k = rng.standard_normal((5, 2, 8)).astype(np.float32)
    v = rng.standard_normal((5, 2, 8)).astype(np.float32)
    allowed = np.tril(np.ones((5, 5), bool))
    np.testing.assert_allclose(
        gqa_attention(q, k, v), naive_attention(q, k, v, allowed), rtol=1e-5, atol=1e-6
    )


def test_gqa_equals_mha_with_repeated_kv_heads(rng):
    q = rng.standard_normal((4, 6, 8)).astype(np.float32)
    k = rng.standard_normal((4, 2, 8)).astype(np.float32)
    v = rng.standard_normal((4, 2, 8)).astype(np.float32)
    # Heads 0-2 share kv head 0, heads 3-5 share kv head 1.
    k_full, v_full = k[:, [0, 0, 0, 1, 1, 1]], v[:, [0, 0, 0, 1, 1, 1]]
    np.testing.assert_allclose(gqa_attention(q, k, v), gqa_attention(q, k_full, v_full), rtol=1e-6)


def test_causal_attention_ignores_future_tokens(rng):
    q = rng.standard_normal((6, 2, 4)).astype(np.float32)
    k = rng.standard_normal((6, 1, 4)).astype(np.float32)
    v = rng.standard_normal((6, 1, 4)).astype(np.float32)
    full = gqa_attention(q, k, v)
    k2, v2 = k.copy(), v.copy()
    k2[4:] += 10.0
    v2[4:] -= 10.0
    np.testing.assert_allclose(gqa_attention(q, k2, v2)[:4], full[:4], rtol=1e-6)
    np.testing.assert_allclose(full[0], np.repeat(v[0], 2, axis=0), rtol=1e-6)


def test_decode_step_matches_last_row_of_prefill(rng):
    q = rng.standard_normal((7, 4, 8)).astype(np.float32)
    k = rng.standard_normal((7, 2, 8)).astype(np.float32)
    v = rng.standard_normal((7, 2, 8)).astype(np.float32)
    np.testing.assert_allclose(
        gqa_attention(q[-1:], k, v), gqa_attention(q, k, v)[-1:], rtol=1e-5, atol=1e-6
    )


def test_sliding_window_mask(rng):
    q = rng.standard_normal((8, 2, 4)).astype(np.float32)
    k = rng.standard_normal((8, 2, 4)).astype(np.float32)
    v = rng.standard_normal((8, 2, 4)).astype(np.float32)
    i = np.arange(8)
    allowed = (i[None] <= i[:, None]) & (i[None] > i[:, None] - 3)
    np.testing.assert_allclose(
        gqa_attention(q, k, v, sliding_window=3),
        naive_attention(q, k, v, allowed),
        rtol=1e-5,
        atol=1e-6,
    )


def test_gqa_attention_shape_errors():
    with pytest.raises(ValueError, match="multiple"):
        gqa_attention(np.zeros((2, 3, 4)), np.zeros((2, 2, 4)), np.zeros((2, 2, 4)))
    with pytest.raises(ValueError, match="longer"):
        gqa_attention(np.zeros((3, 2, 4)), np.zeros((2, 2, 4)), np.zeros((2, 2, 4)))


def tiny_cfg(**overrides):
    raw = {
        "model_type": "qwen3",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    raw.update(overrides)
    return QwenConfig.from_dict(raw)


def random_attn_weights(rng, cfg):
    shapes = expected_weight_shapes(cfg)
    prefix = "model.layers.0.self_attn."
    return {
        name.removeprefix(prefix): (0.3 * rng.standard_normal(shape)).astype(np.float32)
        for name, shape in shapes.items()
        if name.startswith(prefix)
    }


def manual_self_attention(x, w, cfg, cos, sin, window=None):
    """Spelled-out version of self_attention built from the tested pieces."""
    seq, d = x.shape[0], cfg.head_dim
    q = (x @ w["q_proj.weight"].T + w.get("q_proj.bias", 0)).reshape(seq, -1, d)
    k = (x @ w["k_proj.weight"].T + w.get("k_proj.bias", 0)).reshape(seq, -1, d)
    v = (x @ w["v_proj.weight"].T + w.get("v_proj.bias", 0)).reshape(seq, -1, d)
    if "q_norm.weight" in w:
        q = rms_norm(q, w["q_norm.weight"], cfg.rms_norm_eps)
        k = rms_norm(k, w["k_norm.weight"], cfg.rms_norm_eps)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    i = np.arange(seq)
    allowed = i[None] <= i[:, None]
    if window:
        allowed &= i[None] > i[:, None] - window
    return naive_attention(q, k, v, allowed).reshape(seq, -1) @ w["o_proj.weight"].T


def test_qwen3_self_attention_applies_per_head_qk_norm(rng):
    cfg = tiny_cfg()
    w = random_attn_weights(rng, cfg)
    assert {"q_norm.weight", "k_norm.weight"} <= set(w)
    x = rng.standard_normal((5, cfg.hidden_size)).astype(np.float32)
    cos, sin = rope_cos_sin(rope_inv_freq_for_config(cfg)[0], np.arange(5))
    out = self_attention(x, w, cfg, cos, sin)
    assert out.shape == (5, cfg.hidden_size)
    np.testing.assert_allclose(
        out, manual_self_attention(x, w, cfg, cos, sin), rtol=1e-4, atol=1e-5
    )

    # The norm acts on each head separately: rescaling one head's q projection rows
    # leaves the output unchanged.
    w2 = dict(w)
    w2["q_proj.weight"] = w["q_proj.weight"].copy()
    w2["q_proj.weight"][: cfg.head_dim] *= 7.0
    np.testing.assert_allclose(self_attention(x, w2, cfg, cos, sin), out, rtol=1e-4, atol=1e-5)


def test_qwen2_self_attention_bias_and_sliding_window(rng):
    cfg = tiny_cfg(
        model_type="qwen2",
        head_dim=None,
        hidden_size=32,
        use_sliding_window=True,
        sliding_window=3,
        max_window_layers=1,
    )
    assert cfg.attention_bias and not cfg.has_qk_norm
    w = random_attn_weights(rng, cfg)
    assert "q_proj.bias" in w and "q_norm.weight" not in w
    x = rng.standard_normal((6, cfg.hidden_size)).astype(np.float32)
    cos, sin = rope_cos_sin(rope_inv_freq_for_config(cfg)[0], np.arange(6))
    full = self_attention(x, w, cfg, cos, sin, layer_idx=0)
    windowed = self_attention(x, w, cfg, cos, sin, layer_idx=1)
    np.testing.assert_allclose(
        full, manual_self_attention(x, w, cfg, cos, sin), rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        windowed, manual_self_attention(x, w, cfg, cos, sin, window=3), rtol=1e-4, atol=1e-5
    )
    # Inside the window both agree; past it they differ.
    np.testing.assert_allclose(windowed[:3], full[:3], rtol=1e-5, atol=1e-6)
    assert not np.allclose(windowed[3:], full[3:])
