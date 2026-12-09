import json

import pytest

from qwift.config import ConfigError, QwenConfig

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
