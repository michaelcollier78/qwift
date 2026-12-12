import math

import numpy as np
import pytest

from qwift.config import QwenConfig
from qwift.rope import (
    apply_rope,
    rope_cos_sin,
    rope_inv_freq,
    rope_inv_freq_for_config,
    rotate_half,
    yarn_get_mscale,
)

# Reference values from transformers 5.27.1 (ROPE_INIT_FUNCTIONS) for
# head_dim=16, rope_theta=10000, max_position_embeddings=128.
HF_YARN_INV_FREQ = [
    1.0, 0.237170815, 0.049999997, 0.00790569466,
    0.00249999994, 0.000790569466, 0.000250000012, 7.90569466e-05,
]  # fmt: skip
HF_DYNAMIC_256_INV_FREQ = [
    1.0, 0.270296127, 0.0730599985, 0.0197478328,
    0.00533776265, 0.00144277664, 0.000389976922, 0.000105409257,
]  # fmt: skip


def default_inv_freq(dim, base):
    return 1.0 / base ** (np.arange(0, dim, 2) / dim)


def test_default_inv_freq():
    inv, scale = rope_inv_freq(16, 10000.0, 128)
    assert inv.dtype == np.float32 and inv.shape == (8,)
    assert scale == 1.0
    np.testing.assert_allclose(inv, default_inv_freq(16, 10000.0), rtol=1e-6)


def test_legacy_type_key_is_accepted():
    a, _ = rope_inv_freq(16, 10000.0, 128, {"type": "linear", "factor": 2.0})
    b, _ = rope_inv_freq(16, 10000.0, 128, {"rope_type": "linear", "factor": 2.0})
    np.testing.assert_array_equal(a, b)


def test_linear_divides_every_frequency():
    inv, scale = rope_inv_freq(16, 10000.0, 128, {"rope_type": "linear", "factor": 4.0})
    np.testing.assert_allclose(inv, default_inv_freq(16, 10000.0) / 4.0, rtol=1e-6)
    assert scale == 1.0


def test_dynamic_is_default_within_trained_length():
    rs = {"rope_type": "dynamic", "factor": 2.0}
    for seq_len in (None, 1, 128):
        inv, _ = rope_inv_freq(16, 10000.0, 128, rs, seq_len)
        np.testing.assert_allclose(inv, default_inv_freq(16, 10000.0), rtol=1e-6)


def test_dynamic_grows_base_past_trained_length():
    inv, scale = rope_inv_freq(16, 10000.0, 128, {"rope_type": "dynamic", "factor": 2.0}, 256)
    np.testing.assert_allclose(inv, HF_DYNAMIC_256_INV_FREQ, rtol=1e-6)
    base = 10000.0 * (2.0 * 256 / 128 - 1.0) ** (16 / 14)
    np.testing.assert_allclose(inv, default_inv_freq(16, base), rtol=1e-6)
    assert scale == 1.0


def test_yarn_matches_transformers():
    rs = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64}
    inv, scale = rope_inv_freq(16, 10000.0, 128, rs)
    np.testing.assert_allclose(inv, HF_YARN_INV_FREQ, rtol=1e-6)
    assert scale == pytest.approx(0.1 * math.log(4.0) + 1.0)


def test_yarn_keeps_fast_dims_and_interpolates_slow_dims():
    # Qwen2.5 / Qwen3 long-context setting.
    rs = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
    inv, _ = rope_inv_freq(128, 1e6, 32768, rs)
    ref = default_inv_freq(128, 1e6)
    np.testing.assert_allclose(inv[:8], ref[:8], rtol=1e-6)
    np.testing.assert_allclose(inv[-8:], ref[-8:] / 4.0, rtol=1e-6)
    ratio = ref / inv
    assert np.all(np.diff(ratio) >= -1e-6) and ratio.min() >= 1 - 1e-6


def test_yarn_optional_fields():
    base = {"rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 64}
    _, scale = rope_inv_freq(16, 10000.0, 512, {**base, "attention_factor": 1.25})
    assert scale == 1.25
    _, scale = rope_inv_freq(16, 10000.0, 512, {**base, "mscale": 1.0, "mscale_all_dim": 0.5})
    assert scale == pytest.approx(yarn_get_mscale(8.0, 1.0) / yarn_get_mscale(8.0, 0.5))
    # Without an explicit factor it is implied by the two context lengths.
    implied = {"rope_type": "yarn", "original_max_position_embeddings": 64}
    a, _ = rope_inv_freq(16, 10000.0, 512, implied)
    b, _ = rope_inv_freq(16, 10000.0, 512, base)
    np.testing.assert_array_equal(a, b)
    assert yarn_get_mscale(0.5) == 1.0


def test_unsupported_rope_type():
    with pytest.raises(NotImplementedError, match="longrope"):
        rope_inv_freq(16, 10000.0, 128, {"rope_type": "longrope"})


def test_for_config_reads_rope_fields():
    cfg = QwenConfig.from_dict(
        {
            "model_type": "qwen3",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "rope_theta": 500.0,
            "rope_scaling": {"type": "linear", "factor": 2.0},
        }
    )
    inv, _ = rope_inv_freq_for_config(cfg)
    np.testing.assert_allclose(inv, default_inv_freq(8, 500.0) / 2.0, rtol=1e-6)


def test_cos_sin_layout_and_scale():
    inv, _ = rope_inv_freq(8, 10000.0, 64)
    cos, sin = rope_cos_sin(inv, np.arange(5), attention_scaling=2.0)
    assert cos.shape == sin.shape == (5, 8)
    np.testing.assert_array_equal(cos[:, :4], cos[:, 4:])
    np.testing.assert_allclose(cos[0], 2.0)
    np.testing.assert_allclose(sin[3, 1], 2.0 * np.sin(3 * inv[1]), rtol=1e-6)


def test_rotate_half_pairs_i_with_i_plus_half():
    np.testing.assert_array_equal(rotate_half(np.arange(1.0, 5.0)), [-3.0, -4.0, 1.0, 2.0])


def test_apply_rope_rotates_pairs():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((6, 3, 8)).astype(np.float32)
    inv, _ = rope_inv_freq(8, 10000.0, 64)
    cos, sin = rope_cos_sin(inv, np.arange(6))
    y = apply_rope(x, cos, sin)
    # Position 0 is the identity, and rotation preserves the norm of each pair.
    np.testing.assert_allclose(y[0], x[0], rtol=1e-6)
    np.testing.assert_allclose(
        y[..., :4] ** 2 + y[..., 4:] ** 2, x[..., :4] ** 2 + x[..., 4:] ** 2, rtol=1e-5
    )
    # Explicit 2-D rotation for one pair.
    t, h, i = 4, 1, 2
    angle = t * inv[i]
    a, b = x[t, h, i], x[t, h, i + 4]
    np.testing.assert_allclose(
        [y[t, h, i], y[t, h, i + 4]],
        [a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)],
        rtol=1e-5,
    )


def test_attention_scores_depend_only_on_relative_position():
    rng = np.random.default_rng(1)
    q = rng.standard_normal((1, 1, 16)).astype(np.float32)
    k = rng.standard_normal((1, 1, 16)).astype(np.float32)
    inv, _ = rope_inv_freq(16, 10000.0, 128)

    def score(pq, pk):
        cq, sq = rope_cos_sin(inv, np.array([pq]))
        ck, sk = rope_cos_sin(inv, np.array([pk]))
        return float((apply_rope(q, cq, sq) * apply_rope(k, ck, sk)).sum())

    assert score(7, 3) == pytest.approx(score(54, 50), rel=1e-4)
