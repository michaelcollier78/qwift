import numpy as np
import pytest

from qwift.config import QwenConfig
from qwift.layers import linear, rms_norm, self_attention, swiglu_mlp
from qwift.model import decoder_layer, forward, hidden_states
from qwift.rope import rope_cos_sin, rope_inv_freq_for_config
from qwift.safetensors_io import bf16_to_float32, float32_to_bf16, save_file
from qwift.weights import expected_weight_shapes, load_checkpoint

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
QWEN3_YARN = {
    **QWEN3,
    "tie_word_embeddings": True,
    "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 16},
}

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


# Reference values from transformers 5.27.1 (Qwen2ForCausalLM / Qwen3ForCausalLM,
# eager attention, float32 on CPU) loaded with tiny_weights(cfg, seed) and run on
# IDS. qwift matched them to within 2.3e-6 on logits of magnitude ~4. Pinned here
# so the check runs without torch.
GOLDEN = {
    "qwen2": (
        QWEN2,
        0,
        [0.7864109, 0.29557, -0.3571162, 0.3213466, 2.574016, -0.02403375, 1.896234, -0.6365128],
        [42, 42, 42, 40, 1, 1, 34, 6, 35, 12],
    ),
    "qwen3": (
        QWEN3,
        1,
        [-0.2263679, -1.25515, -1.667664, 0.699138, 1.448987, 0.9715271, -1.444191, 0.05878702],
        [25, 25, 25, 25, 40, 40, 40, 40, 40, 46],
    ),
    "qwen3_yarn": (
        QWEN3_YARN,
        2,
        [0.3361707, 0.6460535, 0.9869587, -3.097787, -0.588981, 0.6971126, -1.458104, 2.410665],
        [18, 14, 17, 47, 20, 36, 13, 15, 13, 7],
    ),
}


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_logits_match_transformers(case):
    raw, seed, last_row, argmax = GOLDEN[case]
    cfg = QwenConfig.from_dict(raw)
    logits = forward(tiny_weights(cfg, seed), cfg, IDS)
    np.testing.assert_allclose(logits[-1, :8], last_row, rtol=1e-5, atol=2e-5)
    assert logits.argmax(-1).tolist() == argmax


def test_bf16_checkpoint_end_to_end(tmp_path):
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, 4)
    bits = {name: float32_to_bf16(arr) for name, arr in w.items()}
    save_file({name: ("BF16", b) for name, b in bits.items()}, tmp_path / "model.safetensors")
    ckpt = load_checkpoint(tmp_path, cfg)

    # Same numbers as running on the bf16-rounded weights directly.
    rounded = {name: bf16_to_float32(b) for name, b in bits.items()}
    np.testing.assert_array_equal(forward(ckpt, cfg, IDS), forward(rounded, cfg, IDS))
    # And close to the float32 original: bf16 keeps ~3 significant digits.
    np.testing.assert_allclose(forward(ckpt, cfg, IDS), forward(w, cfg, IDS), atol=0.1)


def test_raw_bf16_bits_without_tag_are_rejected():
    cfg = QwenConfig.from_dict(QWEN3)
    w = {name: float32_to_bf16(arr) for name, arr in tiny_weights(cfg, 0).items()}
    with pytest.raises(TypeError, match="BF16"):
        forward(w, cfg, IDS)
