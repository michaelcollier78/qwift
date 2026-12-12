import numpy as np
import pytest

from qwift.layers import linear, rms_norm, silu, swiglu_mlp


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
