import json
import math

import numpy as np
import pytest
from test_config import QWEN2_MOE, QWEN3_0_6B, QWEN3_30B_A3B, QWEN25_0_5B

from qwift.config import QwenConfig
from qwift.safetensors_io import bf16_to_float32, float32_to_bf16, save_file
from qwift.weights import (
    WeightsError,
    checkpoint_files,
    expected_weight_shapes,
    load_checkpoint,
)

TINY_QWEN3 = {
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
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}

TINY_QWEN2_MOE = {
    "model_type": "qwen2_moe",
    "vocab_size": 32,
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 8,
    "shared_expert_intermediate_size": 12,
    "mlp_only_layers": [0],
}


def _random_weights(cfg, seed=0):
    rng = np.random.default_rng(seed)
    return {
        name: rng.standard_normal(shape).astype(np.float32)
        for name, shape in expected_weight_shapes(cfg).items()
    }


@pytest.mark.parametrize("raw", [QWEN25_0_5B, QWEN3_0_6B, QWEN3_30B_A3B, QWEN2_MOE])
def test_shape_table_matches_parameter_count(raw):
    cfg = QwenConfig.from_dict(raw)
    total = sum(math.prod(s) for s in expected_weight_shapes(cfg).values())
    assert total == cfg.num_parameters()


def test_shape_table_names():
    shapes = expected_weight_shapes(QwenConfig.from_dict(QWEN25_0_5B))
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (896, 896)
    assert shapes["model.layers.0.self_attn.k_proj.bias"] == (128,)
    assert shapes["model.layers.23.mlp.down_proj.weight"] == (896, 4864)
    assert "lm_head.weight" not in shapes
    assert not any("q_norm" in n for n in shapes)

    shapes = expected_weight_shapes(QwenConfig.from_dict(QWEN3_0_6B))
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (2048, 1024)
    assert shapes["model.layers.0.self_attn.o_proj.weight"] == (1024, 2048)
    assert shapes["model.layers.0.self_attn.q_norm.weight"] == (128,)
    assert not any(n.endswith("proj.bias") for n in shapes)


def test_shape_table_moe_layout():
    cfg = QwenConfig.from_dict(TINY_QWEN2_MOE)
    shapes = expected_weight_shapes(cfg)
    # Layer 0 is listed in mlp_only_layers, so it keeps a dense MLP.
    assert shapes["model.layers.0.mlp.gate_proj.weight"] == (24, 16)
    assert "model.layers.0.mlp.gate.weight" not in shapes
    assert shapes["model.layers.1.mlp.gate.weight"] == (4, 16)
    assert shapes["model.layers.1.mlp.experts.3.down_proj.weight"] == (16, 8)
    assert shapes["model.layers.1.mlp.shared_expert.up_proj.weight"] == (12, 16)
    assert shapes["model.layers.1.mlp.shared_expert_gate.weight"] == (1, 16)
    assert shapes["lm_head.weight"] == (32, 16)


def test_load_single_file(tmp_path):
    cfg = QwenConfig.from_dict(TINY_QWEN3)
    weights = _random_weights(cfg)
    save_file(weights, tmp_path / "model.safetensors")
    ckpt = load_checkpoint(tmp_path, cfg)
    assert set(ckpt) == set(weights)
    for name, arr in weights.items():
        np.testing.assert_array_equal(ckpt[name], arr)
    assert set(ckpt.dtypes.values()) == {"F32"}


def test_load_bf16(tmp_path):
    cfg = QwenConfig.from_dict(TINY_QWEN3)
    weights = _random_weights(cfg)
    save_file({n: ("BF16", float32_to_bf16(a)) for n, a in weights.items()}, tmp_path / "m.st")
    ckpt = load_checkpoint(tmp_path / "m.st", cfg)
    name = "model.layers.1.mlp.up_proj.weight"
    assert ckpt.dtypes[name] == "BF16"
    np.testing.assert_allclose(bf16_to_float32(ckpt[name]), weights[name], rtol=2**-8)


def _save_sharded(tmp_path, weights, n_shards=3):
    names = sorted(weights)
    weight_map = {}
    for k in range(n_shards):
        shard = f"model-{k + 1:05d}-of-{n_shards:05d}.safetensors"
        part = names[k::n_shards]
        save_file({n: weights[n] for n in part}, tmp_path / shard)
        weight_map.update(dict.fromkeys(part, shard))
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))


def test_load_sharded_moe(tmp_path):
    cfg = QwenConfig.from_dict(TINY_QWEN2_MOE)
    weights = _random_weights(cfg)
    _save_sharded(tmp_path, weights)
    files = checkpoint_files(tmp_path)
    assert len(set(files.values())) == 3
    ckpt = load_checkpoint(tmp_path, cfg)
    assert len(ckpt) == len(weights)
    name = "model.layers.1.mlp.experts.2.gate_proj.weight"
    np.testing.assert_array_equal(ckpt[name], weights[name])


def test_index_preferred_over_single_file(tmp_path):
    cfg = QwenConfig.from_dict(TINY_QWEN3)
    weights = _random_weights(cfg)
    _save_sharded(tmp_path, weights, n_shards=2)
    save_file({"stale": np.zeros(1, dtype=np.float32)}, tmp_path / "model.safetensors")
    assert "stale" not in checkpoint_files(tmp_path)


def test_missing_shard_file(tmp_path):
    cfg = QwenConfig.from_dict(TINY_QWEN3)
    _save_sharded(tmp_path, _random_weights(cfg), n_shards=2)
    (tmp_path / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(WeightsError, match="missing shard"):
        load_checkpoint(tmp_path, cfg)


def test_index_entry_not_in_shard(tmp_path):
    cfg = QwenConfig.from_dict(TINY_QWEN3)
    _save_sharded(tmp_path, _random_weights(cfg), n_shards=2)
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["model.norm.weight"] = "model-00001-of-00002.safetensors"
    index["weight_map"]["model.layers.0.input_layernorm.weight"] = (
        "model-00002-of-00002.safetensors"
    )
    index_path.write_text(json.dumps(index))
    with pytest.raises(WeightsError, match="does not contain"):
        load_checkpoint(tmp_path, cfg)


def test_empty_directory(tmp_path):
    with pytest.raises(WeightsError, match="no model.safetensors"):
        checkpoint_files(tmp_path)


def test_reports_all_mismatches(tmp_path):
    cfg = QwenConfig.from_dict(TINY_QWEN3)
    weights = _random_weights(cfg)
    del weights["model.layers.1.self_attn.k_norm.weight"]
    weights["model.layers.0.mlp.down_proj.weight"] = np.zeros((16, 25), dtype=np.float32)
    weights["model.layers.0.self_attn.q_proj.bias"] = np.zeros(32, dtype=np.float32)
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(WeightsError) as exc:
        load_checkpoint(tmp_path, cfg)
    msg = str(exc.value)
    assert "missing tensor model.layers.1.self_attn.k_norm.weight" in msg
    assert "unexpected tensor model.layers.0.self_attn.q_proj.bias" in msg
    assert "down_proj.weight: shape [16, 25], expected [16, 24]" in msg


def test_tied_checkpoint_with_stored_lm_head(tmp_path):
    # Qwen3-0.6B ships lm_head.weight even though tie_word_embeddings is true.
    cfg = QwenConfig.from_dict(TINY_QWEN3)
    weights = _random_weights(cfg)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"].copy()
    save_file(weights, tmp_path / "model.safetensors")
    ckpt = load_checkpoint(tmp_path, cfg)
    assert "lm_head.weight" not in ckpt

    weights["lm_head.weight"] = np.zeros((31, 16), dtype=np.float32)
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(WeightsError, match="lm_head.weight: shape"):
        load_checkpoint(tmp_path, cfg)


def test_untied_requires_lm_head(tmp_path):
    cfg = QwenConfig.from_dict({**TINY_QWEN3, "tie_word_embeddings": False})
    weights = _random_weights(QwenConfig.from_dict(TINY_QWEN3))
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(WeightsError, match="missing tensor lm_head.weight"):
        load_checkpoint(tmp_path, cfg)


def test_rotary_inv_freq_buffers_are_ignored(tmp_path):
    cfg = QwenConfig.from_dict(TINY_QWEN3)
    weights = _random_weights(cfg)
    weights["model.layers.0.self_attn.rotary_emb.inv_freq"] = np.ones(4, dtype=np.float32)
    save_file(weights, tmp_path / "model.safetensors")
    ckpt = load_checkpoint(tmp_path, cfg)
    assert not any("inv_freq" in n for n in ckpt)
