import json

import pytest

from qwift.config import ConfigError, QwenConfig, dtype_nbytes

# Trimmed copies of the published configs; only fields qwift reads are kept.
QWEN25_0_5B = {
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 896,
    "intermediate_size": 4864,
    "max_position_embeddings": 32768,
    "model_type": "qwen2",
    "num_attention_heads": 14,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "vocab_size": 151936,
}

QWEN3_0_6B = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "head_dim": 128,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "max_position_embeddings": 40960,
    "model_type": "qwen3",
    "num_attention_heads": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "vocab_size": 151936,
}


def test_qwen25_dense():
    cfg = QwenConfig.from_dict(QWEN25_0_5B)
    assert cfg.model_type == "qwen2"
    assert cfg.hidden_size == 896
    assert cfg.num_attention_heads == 14
    assert cfg.num_key_value_heads == 2
    # Qwen2 has no head_dim key: it is hidden_size / num_attention_heads.
    assert cfg.head_dim == 64
    assert cfg.attention_bias is True
    assert cfg.tie_word_embeddings is True
    assert cfg.torch_dtype == "bfloat16"


def test_qwen3_dense_explicit_head_dim():
    cfg = QwenConfig.from_dict(QWEN3_0_6B)
    assert cfg.model_type == "qwen3"
    # head_dim is decoupled from hidden_size in Qwen3 (16 * 128 != 1024).
    assert cfg.head_dim == 128
    assert cfg.num_attention_heads * cfg.head_dim != cfg.hidden_size
    assert cfg.attention_bias is False
    assert cfg.rope_theta == 1_000_000.0


def test_missing_kv_heads_defaults_to_mha():
    raw = {k: v for k, v in QWEN25_0_5B.items() if k != "num_key_value_heads"}
    assert QwenConfig.from_dict(raw).num_key_value_heads == 14


def test_model_type_from_architectures():
    raw = {k: v for k, v in QWEN25_0_5B.items() if k != "model_type"}
    assert QwenConfig.from_dict(raw).model_type == "qwen2"


def test_unsupported_model_type():
    with pytest.raises(ConfigError, match="unsupported model_type"):
        QwenConfig.from_dict({**QWEN25_0_5B, "model_type": "llama"})


def test_missing_required_field():
    raw = {k: v for k, v in QWEN25_0_5B.items() if k != "hidden_size"}
    with pytest.raises(ConfigError, match="hidden_size"):
        QwenConfig.from_dict(raw)


def test_from_json_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(QWEN3_0_6B))
    assert QwenConfig.from_json_file(path) == QwenConfig.from_dict(QWEN3_0_6B)


QWEN3_30B_A3B = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "attention_bias": False,
    "decoder_sparse_step": 1,
    "head_dim": 128,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "max_position_embeddings": 40960,
    "mlp_only_layers": [],
    "model_type": "qwen3_moe",
    "moe_intermediate_size": 768,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 48,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "use_sliding_window": False,
    "vocab_size": 151936,
}

QWEN2_MOE = {
    "architectures": ["Qwen2MoeForCausalLM"],
    "decoder_sparse_step": 1,
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "max_position_embeddings": 131072,
    "max_window_layers": 28,
    "model_type": "qwen2_moe",
    "moe_intermediate_size": 2560,
    "norm_topk_prob": False,
    "num_attention_heads": 28,
    "num_experts": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "shared_expert_intermediate_size": 20480,
    "sliding_window": 131072,
    "tie_word_embeddings": False,
    "use_sliding_window": False,
    "vocab_size": 151936,
}


def test_qwen3_moe_fields():
    cfg = QwenConfig.from_dict(QWEN3_30B_A3B)
    assert cfg.is_moe
    assert cfg.num_experts == 128
    assert cfg.num_experts_per_tok == 8
    assert cfg.moe_intermediate_size == 768
    assert cfg.norm_topk_prob is True
    assert cfg.shared_expert_intermediate_size == 0
    assert all(cfg.is_moe_layer(i) for i in range(cfg.num_hidden_layers))


def test_qwen2_moe_shared_expert():
    cfg = QwenConfig.from_dict(QWEN2_MOE)
    assert cfg.shared_expert_intermediate_size == 20480
    assert cfg.attention_bias is True


def test_dense_model_is_not_moe():
    cfg = QwenConfig.from_dict(QWEN3_0_6B)
    assert not cfg.is_moe
    assert not cfg.is_moe_layer(0)


def test_moe_layer_pattern():
    raw = {**QWEN3_30B_A3B, "decoder_sparse_step": 2, "mlp_only_layers": [1, 47]}
    cfg = QwenConfig.from_dict(raw)
    # Sparse every second layer (1, 3, 5, ...), minus the explicit dense ones.
    assert not cfg.is_moe_layer(0)
    assert not cfg.is_moe_layer(1)
    assert cfg.is_moe_layer(3)
    assert not cfg.is_moe_layer(47)
    with pytest.raises(IndexError):
        cfg.is_moe_layer(48)


def test_top_k_larger_than_experts_rejected():
    with pytest.raises(ConfigError, match="num_experts_per_tok"):
        QwenConfig.from_dict({**QWEN3_30B_A3B, "num_experts_per_tok": 129})


def test_moe_requires_expert_size():
    raw = {k: v for k, v in QWEN3_30B_A3B.items() if k != "moe_intermediate_size"}
    with pytest.raises(ConfigError, match="moe_intermediate_size"):
        QwenConfig.from_dict(raw)


def test_moe_model_type_without_experts_rejected():
    raw = {k: v for k, v in QWEN3_30B_A3B.items() if k != "num_experts"}
    with pytest.raises(ConfigError, match="num_experts"):
        QwenConfig.from_dict(raw)


def test_kv_heads_must_divide_heads():
    with pytest.raises(ConfigError, match="multiple of"):
        QwenConfig.from_dict({**QWEN25_0_5B, "num_key_value_heads": 3})


def test_qwen2_hidden_size_must_divide_heads():
    with pytest.raises(ConfigError, match="not divisible"):
        QwenConfig.from_dict({**QWEN25_0_5B, "hidden_size": 900})


def test_nonpositive_values_rejected():
    with pytest.raises(ConfigError, match="num_hidden_layers"):
        QwenConfig.from_dict({**QWEN25_0_5B, "num_hidden_layers": 0})
    with pytest.raises(ConfigError, match="rms_norm_eps"):
        QwenConfig.from_dict({**QWEN25_0_5B, "rms_norm_eps": 0})
    with pytest.raises(ConfigError, match="num_attention_heads"):
        QwenConfig.from_dict({**QWEN25_0_5B, "num_attention_heads": 0})


def test_non_integer_field_rejected():
    with pytest.raises(ConfigError, match="must be an integer"):
        QwenConfig.from_dict({**QWEN25_0_5B, "vocab_size": "151936"})


def test_rope_scaling_type_key_is_normalised():
    old = QwenConfig.from_dict(
        {
            **QWEN25_0_5B,
            "rope_scaling": {
                "type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
            },
        }
    )
    new = QwenConfig.from_dict(
        {
            **QWEN25_0_5B,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
            },
        }
    )
    assert old.rope_scaling == new.rope_scaling
    assert old.rope_scaling["rope_type"] == "yarn"
    assert "type" not in old.rope_scaling


def test_rope_scaling_defaults_to_none():
    assert QwenConfig.from_dict(QWEN25_0_5B).rope_scaling is None


def test_rope_scaling_without_scheme_rejected():
    with pytest.raises(ConfigError, match="rope_scaling"):
        QwenConfig.from_dict({**QWEN25_0_5B, "rope_scaling": {"factor": 2.0}})


def test_sliding_window_disabled_by_default():
    # Qwen2.5 ships a sliding_window value but leaves it switched off.
    cfg = QwenConfig.from_dict({**QWEN25_0_5B, "sliding_window": 131072, "max_window_layers": 24})
    assert cfg.sliding_window == 131072
    assert not any(cfg.uses_sliding_window(i) for i in range(cfg.num_hidden_layers))


def test_sliding_window_layers():
    cfg = QwenConfig.from_dict(
        {**QWEN25_0_5B, "use_sliding_window": True, "sliding_window": 4096, "max_window_layers": 20}
    )
    assert [i for i in range(24) if cfg.uses_sliding_window(i)] == [20, 21, 22, 23]


def test_sliding_window_enabled_without_size_rejected():
    with pytest.raises(ConfigError, match="sliding_window"):
        QwenConfig.from_dict({**QWEN25_0_5B, "use_sliding_window": True})


def test_gqa_group_size():
    assert QwenConfig.from_dict(QWEN25_0_5B).gqa_group_size == 7
    assert QwenConfig.from_dict(QWEN3_0_6B).gqa_group_size == 2
    assert QwenConfig.from_dict(QWEN3_30B_A3B).gqa_group_size == 8


def test_projection_sizes():
    cfg = QwenConfig.from_dict(QWEN3_0_6B)
    assert cfg.q_size == 16 * 128
    assert cfg.kv_size == 8 * 128


def test_kv_cache_bytes_per_token():
    cfg = QwenConfig.from_dict(QWEN25_0_5B)
    # 2 (K and V) * 24 layers * (2 kv heads * 64) * 2 bytes (bf16)
    assert cfg.kv_cache_bytes_per_token() == 2 * 24 * 128 * 2 == 12288
    assert cfg.kv_cache_bytes_per_token("float32") == 2 * cfg.kv_cache_bytes_per_token()
    assert cfg.kv_cache_bytes_per_token("torch.float16") == 12288
    assert cfg.kv_cache_bytes_per_token("int8") == 6144


def test_kv_cache_bytes_for_context():
    cfg = QwenConfig.from_dict(QWEN3_30B_A3B)
    # 2 * 48 layers * (4 * 128) * 2 bytes = 96 KiB per token
    assert cfg.kv_cache_bytes_per_token("bfloat16") == 98304
    assert cfg.kv_cache_bytes(4096, "bfloat16") == 4096 * 98304
    assert cfg.kv_cache_bytes(0, "bfloat16") == 0
    with pytest.raises(ValueError):
        cfg.kv_cache_bytes(-1, "bfloat16")


def test_kv_cache_dtype_required_when_config_has_none():
    raw = {k: v for k, v in QWEN25_0_5B.items() if k != "torch_dtype"}
    cfg = QwenConfig.from_dict(raw)
    with pytest.raises(ConfigError, match="dtype"):
        cfg.kv_cache_bytes_per_token()
    assert cfg.kv_cache_bytes_per_token("bfloat16") == 12288


def test_dtype_nbytes():
    assert dtype_nbytes("float32") == 4
    assert dtype_nbytes("torch.bfloat16") == 2
    assert dtype_nbytes("float8_e4m3fn") == 1
    with pytest.raises(ConfigError, match="unknown dtype"):
        dtype_nbytes("float64x")


# Unique parameter counts, checked against the safetensors totals on the Hub.
# Qwen2.5-0.5B and Qwen3-30B-A3B match the Hub total exactly. The Qwen3-0.6B
# checkpoint stores an lm_head.weight copy even though tie_word_embeddings is
# true, so the Hub reports 751,632,384 = 596,049,920 + vocab_size * hidden_size.
def test_num_parameters_dense():
    assert QwenConfig.from_dict(QWEN25_0_5B).num_parameters() == 494_032_768
    assert QwenConfig.from_dict(QWEN3_0_6B).num_parameters() == 596_049_920


def test_num_parameters_qwen3_0_6b_stored_lm_head():
    cfg = QwenConfig.from_dict(QWEN3_0_6B)
    stored = cfg.num_parameters() + cfg.vocab_size * cfg.hidden_size
    assert stored == 751_632_384


def test_num_parameters_untied_adds_lm_head():
    tied = QwenConfig.from_dict(QWEN3_0_6B)
    untied = QwenConfig.from_dict({**QWEN3_0_6B, "tie_word_embeddings": False})
    assert untied.num_parameters() - tied.num_parameters() == tied.vocab_size * tied.hidden_size


def test_num_parameters_moe():
    assert QwenConfig.from_dict(QWEN3_30B_A3B).num_parameters() == 30_532_122_624


def test_qk_norm_only_on_qwen3():
    assert QwenConfig.from_dict(QWEN3_0_6B).has_qk_norm
    assert QwenConfig.from_dict(QWEN3_30B_A3B).has_qk_norm
    assert not QwenConfig.from_dict(QWEN25_0_5B).has_qk_norm
