import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest

tokenizers = pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from qwift.tokenizer import (  # noqa: E402
    TextTokenizer,
    generate_text,
    greedy_generate_text,
    load_tokenizer,
)

CORPUS = [
    "hello world",
    "hello there world foo bar",
    "bar foo baz",
    "the quick brown fox jumps over the lazy dog",
] * 4


def write_tokenizer(d):
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<|endoftext|>", "<|im_end|>", "<|im_start|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS, trainer)
    tok.save(str(d / "tokenizer.json"))
    return tok


def write_json(path, obj):
    path.write_text(json.dumps(obj))


@pytest.fixture
def model_dir(tmp_path):
    write_tokenizer(tmp_path)
    return tmp_path


def test_encode_decode_roundtrip(model_dir):
    tok = load_tokenizer(model_dir)
    assert isinstance(tok, TextTokenizer)
    ids = tok.encode("hello world foo")
    assert ids.dtype == np.int64 and ids.ndim == 1 and ids.size >= 3
    assert tok.decode(ids) == "hello world foo"
    assert tok.decode(ids.tolist()) == "hello world foo"
    assert tok.decode([]) == ""
    # Passing the tokenizer.json itself works too.
    assert load_tokenizer(model_dir / "tokenizer.json").encode("hello").tolist() == (
        tok.encode("hello").tolist()
    )


def test_special_tokens_kept_or_skipped(model_dir):
    tok = load_tokenizer(model_dir)
    end = tok.token_to_id("<|endoftext|>")
    ids = np.concatenate([tok.encode("hello world"), [end]])
    assert tok.decode(ids).endswith("<|endoftext|>")
    assert tok.decode(ids, skip_special_tokens=True) == "hello world"
    assert tok.vocab_size > 256


def test_eos_int_and_list(model_dir):
    tok = load_tokenizer(model_dir)
    end, im_end = tok.token_to_id("<|endoftext|>"), tok.token_to_id("<|im_end|>")

    write_json(model_dir / "generation_config.json", {"eos_token_id": end})
    assert load_tokenizer(model_dir).eos_token_ids == (end,)

    write_json(
        model_dir / "generation_config.json",
        {"eos_token_id": [im_end, end, im_end], "bos_token_id": end, "pad_token_id": end},
    )
    got = load_tokenizer(model_dir)
    assert got.eos_token_ids == (im_end, end)
    assert got.bos_token_id == end and got.pad_token_id == end


def test_fallback_to_tokenizer_config(model_dir):
    tok = load_tokenizer(model_dir)
    write_json(
        model_dir / "tokenizer_config.json",
        {
            "eos_token": "<|im_end|>",
            "pad_token": {"content": "<|endoftext|>", "lstrip": False},
            "bos_token": None,
        },
    )
    got = load_tokenizer(model_dir)
    assert got.eos_token_ids == (tok.token_to_id("<|im_end|>"),)
    assert got.pad_token_id == tok.token_to_id("<|endoftext|>")
    assert got.bos_token_id is None

    # generation_config.json wins over tokenizer_config.json when it has the id.
    write_json(model_dir / "generation_config.json", {"eos_token_id": 7})
    assert load_tokenizer(model_dir).eos_token_ids == (7,)


def test_no_special_ids_anywhere(model_dir):
    got = load_tokenizer(model_dir)
    assert got.eos_token_ids == () and got.bos_token_id is None and got.pad_token_id is None


@pytest.mark.parametrize("bad", ["<eos>", True, ["a"], 1.5])
def test_bad_eos_rejected(model_dir, bad):
    write_json(model_dir / "generation_config.json", {"eos_token_id": bad})
    with pytest.raises(ValueError):
        load_tokenizer(model_dir)


def test_bad_inputs(model_dir, tmp_path_factory):
    tok = load_tokenizer(model_dir)
    with pytest.raises(TypeError):
        tok.encode(b"bytes")
    with pytest.raises(ValueError, match="1-D"):
        tok.decode(np.zeros((2, 2), dtype=np.int64))
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        load_tokenizer(tmp_path_factory.mktemp("empty"))


def test_import_qwift_without_tokenizers_and_clear_error(model_dir):
    code = textwrap.dedent(
        f"""
        import sys
        sys.modules["tokenizers"] = None  # makes "import tokenizers" raise ImportError
        import qwift
        import qwift.tokenizer
        assert "load_tokenizer" in dir(qwift)
        try:
            qwift.load_tokenizer({str(model_dir)!r})
        except ImportError as exc:
            assert "pip install 'qwift[tokenizer]'" in str(exc), exc
        else:
            raise AssertionError("expected ImportError")
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_greedy_generate_text_end_to_end(model_dir):
    from test_kv_cache import tiny_weights

    from qwift.config import QwenConfig

    write_json(model_dir / "generation_config.json", {"eos_token_id": [1, 2]})
    tok = load_tokenizer(model_dir)
    cfg = QwenConfig.from_dict(
        {
            "model_type": "qwen3",
            "vocab_size": tok.vocab_size,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": True,
        }
    )
    w = tiny_weights(cfg, seed=5)
    text = greedy_generate_text(w, cfg, tok, "hello world", 6)
    assert isinstance(text, str)

    from qwift.generate import greedy_generate

    ids = greedy_generate(w, cfg, tok.encode("hello world"), 6, eos_token_id=tok.eos_token_ids)
    assert text == tok.decode(ids, skip_special_tokens=True)
    with pytest.raises(ValueError, match="no tokens"):
        greedy_generate_text(w, cfg, tok, "", 3)


def tiny_model(tok):
    from test_kv_cache import tiny_weights

    from qwift.config import QwenConfig

    cfg = QwenConfig.from_dict(
        {
            "model_type": "qwen3",
            "vocab_size": tok.vocab_size,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": True,
        }
    )
    return tiny_weights(cfg, seed=5), cfg


def test_generate_text_greedy_matches_greedy_generate_text(model_dir):
    from qwift.sampling import SamplingParams

    write_json(model_dir / "generation_config.json", {"eos_token_id": [1, 2]})
    tok = load_tokenizer(model_dir)
    w, cfg = tiny_model(tok)
    expected = greedy_generate_text(w, cfg, tok, "hello world", 8)
    assert generate_text(w, cfg, tok, "hello world", 8) == expected
    assert generate_text(w, cfg, tok, "hello world", 8, SamplingParams(temperature=0)) == expected
    with pytest.raises(ValueError, match="no tokens"):
        generate_text(w, cfg, tok, "", 3)


def test_generate_text_samples_with_checkpoint_defaults(model_dir):
    from qwift.generate import generate
    from qwift.sampling import SamplingParams

    write_json(
        model_dir / "generation_config.json",
        {"eos_token_id": [1, 2], "do_sample": True, "temperature": 1.5, "top_k": 0},
    )
    tok = load_tokenizer(model_dir)
    w, cfg = tiny_model(tok)
    params = SamplingParams.from_pretrained(model_dir, seed=11)
    assert params == SamplingParams(temperature=1.5, top_k=0, seed=11)

    text = generate_text(w, cfg, tok, "hello world", 10, params)
    ids = generate(w, cfg, tok.encode("hello world"), 10, params, eos_token_id=tok.eos_token_ids)
    assert text == tok.decode(ids, skip_special_tokens=True)
    assert generate_text(w, cfg, tok, "hello world", 10, params) == text
    # Different seeds should not all collapse to one continuation at temperature 1.5.
    others = {
        generate_text(
            w, cfg, tok, "hello world", 10, SamplingParams.from_pretrained(model_dir, seed=s)
        )
        for s in range(5)
    }
    assert len(others) > 1
