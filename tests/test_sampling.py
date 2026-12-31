import numpy as np
import pytest
from test_kv_cache import CONFIGS, QWEN3, tiny_weights

from qwift.config import QwenConfig
from qwift.generate import generate, greedy_generate
from qwift.kv_cache import KVCache
from qwift.sampling import (
    SamplingParams,
    apply_repetition_penalty,
    apply_temperature,
    apply_top_k,
    apply_top_p,
    logits_to_probs,
    process_logits,
)

PROMPT = np.array([3, 17, 0, 42, 8])


def kept(logits):
    return set(np.flatnonzero(np.isfinite(logits)).tolist())


# --- processors -----------------------------------------------------------


def test_repetition_penalty_sign_and_once_per_token():
    logits = np.array([2.0, -1.0, 0.5, -3.0, 1.0])
    seen = np.array([0, 1, 1, 0, 4])  # token 1 appears twice
    out = apply_repetition_penalty(logits, seen, 2.0)
    np.testing.assert_allclose(out, [1.0, -2.0, 0.5, -3.0, 0.5])
    # penalty below 1 rewards repeats
    out = apply_repetition_penalty(logits, seen, 0.5)
    np.testing.assert_allclose(out, [4.0, -0.5, 0.5, -3.0, 2.0])
    # penalty 1 is a no-op and the input is never modified
    np.testing.assert_array_equal(apply_repetition_penalty(logits, seen, 1.0), logits)
    assert logits[0] == 2.0


def test_repetition_penalty_ignores_out_of_range_ids():
    logits = np.array([1.0, 1.0])
    out = apply_repetition_penalty(logits, np.array([-1, 5]), 2.0)
    np.testing.assert_array_equal(out, logits)


def test_temperature_scales_logits():
    logits = np.array([1.0, 2.0, -4.0])
    np.testing.assert_allclose(apply_temperature(logits, 0.5), [2.0, 4.0, -8.0])
    with pytest.raises(ValueError):
        apply_temperature(logits, 0.0)


def test_top_k_keeps_k_and_ties():
    logits = np.array([0.1, 3.0, 2.0, 2.0, -1.0])
    assert kept(apply_top_k(logits, 1)) == {1}
    # 2.0 is tied at the boundary for k=2, so both are kept, as in transformers.
    assert kept(apply_top_k(logits, 2)) == {1, 2, 3}
    assert kept(apply_top_k(logits, 0)) == {0, 1, 2, 3, 4}
    assert kept(apply_top_k(logits, 10)) == {0, 1, 2, 3, 4}


def test_top_p_keeps_smallest_nucleus_and_always_the_top_token():
    # probabilities about [0.6439, 0.2369, 0.0871, 0.0321]
    logits = np.log(np.array([0.6439, 0.2369, 0.0871, 0.0321]))
    assert kept(apply_top_p(logits, 0.5)) == {0}
    assert kept(apply_top_p(logits, 0.7)) == {0, 1}
    assert kept(apply_top_p(logits, 0.9)) == {0, 1, 2}
    assert kept(apply_top_p(logits, 0.99)) == {0, 1, 2, 3}
    assert kept(apply_top_p(logits, 1.0)) == {0, 1, 2, 3}
    assert kept(apply_top_p(logits, 0.0)) == {0}


def test_processor_order_is_penalty_temperature_top_k_top_p():
    logits = np.array([3.0, 2.5, 2.0, 1.0, 0.0])
    params = SamplingParams(temperature=0.5, top_k=3, top_p=0.9, repetition_penalty=2.0)
    seen = np.array([0])
    manual = apply_repetition_penalty(logits, seen, 2.0)
    manual = apply_temperature(manual, 0.5)
    manual = apply_top_k(manual, 3)
    manual = apply_top_p(manual, 0.9)
    np.testing.assert_array_equal(process_logits(logits, params, seen), manual)


def test_greedy_processing_only_applies_penalty():
    logits = np.array([3.0, 2.5, 2.0])
    params = SamplingParams(temperature=0.0, top_k=1, repetition_penalty=2.0)
    np.testing.assert_array_equal(
        process_logits(logits, params, np.array([0])),
        apply_repetition_penalty(logits, np.array([0]), 2.0),
    )


def test_probs_zero_where_filtered():
    probs = logits_to_probs(np.array([1.0, -np.inf, 1.0]))
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.5])
    with pytest.raises(ValueError):
        logits_to_probs(np.array([-np.inf, -np.inf]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -0.1},
        {"temperature": float("nan")},
        {"temperature": True},
        {"top_k": -1},
        {"top_k": 1.5},
        {"top_p": 1.1},
        {"top_p": -0.01},
        {"repetition_penalty": 0.0},
        {"repetition_penalty": -1.0},
        {"seed": -1},
        {"seed": 1.5},
    ],
)
def test_bad_params_rejected(kwargs):
    with pytest.raises(ValueError):
        SamplingParams(**kwargs)


# --- decode loop ----------------------------------------------------------


@pytest.mark.parametrize("raw", CONFIGS, ids=["qwen2-swa", "qwen3", "qwen3-yarn"])
def test_temperature_zero_matches_greedy(raw):
    cfg = QwenConfig.from_dict(raw)
    w = {k: v * 2.5 for k, v in tiny_weights(cfg, seed=7).items()}
    expected = greedy_generate(w, cfg, PROMPT, 10)
    np.testing.assert_array_equal(generate(w, cfg, PROMPT, 10), expected)
    np.testing.assert_array_equal(
        generate(w, cfg, PROMPT, 10, SamplingParams(temperature=0.0, seed=3)), expected
    )


def test_top_k_one_is_greedy_even_with_temperature():
    cfg = QwenConfig.from_dict(QWEN3)
    w = {k: v * 2.5 for k, v in tiny_weights(cfg, seed=7).items()}
    got = generate(w, cfg, PROMPT, 10, SamplingParams(temperature=1.5, top_k=1, seed=0))
    np.testing.assert_array_equal(got, greedy_generate(w, cfg, PROMPT, 10))


def test_same_seed_reproduces_and_seeds_differ():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=7)
    params = SamplingParams(temperature=1.0, seed=123)
    a = generate(w, cfg, PROMPT, 16, params)
    b = generate(w, cfg, PROMPT, 16, params)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.int64 and a.shape == (16,)
    others = [
        generate(w, cfg, PROMPT, 16, SamplingParams(temperature=1.0, seed=s)) for s in range(6)
    ]
    assert any(not np.array_equal(o, a) for o in others)


def test_sampled_tokens_respect_top_k():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=7)
    from qwift.model import forward

    logits = forward(w, cfg, PROMPT)[-1]
    allowed = kept(apply_top_k(logits, 3))
    for seed in range(20):
        first = generate(w, cfg, PROMPT, 1, SamplingParams(top_k=3, seed=seed))
        assert int(first[0]) in allowed


def test_repetition_penalty_with_greedy_changes_repeats():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=7)
    plain = generate(w, cfg, PROMPT, 12, SamplingParams(temperature=0.0))
    # A huge penalty forbids any token already in the prompt or output, so no
    # generated token may repeat an earlier one (unless the vocab runs out).
    penalised = generate(
        w, cfg, PROMPT, 12, SamplingParams(temperature=0.0, repetition_penalty=1e6)
    )
    history = list(PROMPT)
    for t in penalised:
        assert int(t) not in history
        history.append(int(t))
    assert not np.array_equal(plain, penalised) or len(set(plain.tolist())) == len(plain)


def test_stops_on_eos():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg, seed=7)
    params = SamplingParams(temperature=0.8, seed=5)
    full = generate(w, cfg, PROMPT, 8, params)
    eos = int(full[3])
    first = int(np.flatnonzero(full == eos)[0])
    got = generate(w, cfg, PROMPT, 8, params, eos_token_id=[eos])
    np.testing.assert_array_equal(got, full[: first + 1])


def test_bad_inputs():
    cfg = QwenConfig.from_dict(QWEN3)
    w = tiny_weights(cfg)
    assert generate(w, cfg, PROMPT, 0, SamplingParams(seed=1)).shape == (0,)
    with pytest.raises(ValueError):
        generate(w, cfg, PROMPT, -1, SamplingParams(seed=1))
    with pytest.raises(ValueError):
        generate(w, cfg, np.array([], dtype=np.int64), 2, SamplingParams(seed=1))
    with pytest.raises(TypeError):
        generate(w, cfg, PROMPT, 2, {"temperature": 0.5})
    cache = KVCache(cfg, max_len=len(PROMPT) + 2)
    generate(w, cfg, PROMPT, 3, SamplingParams(seed=1), kv_cache=cache)
    with pytest.raises(ValueError, match="empty"):
        generate(w, cfg, PROMPT, 1, SamplingParams(seed=1), kv_cache=cache)


# --- generation_config.json -------------------------------------------------

# Shipped generation_config.json of Qwen2.5-7B-Instruct (sampling fields only).
QWEN25_INSTRUCT = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.05,
    "eos_token_id": [151645, 151643],
}


def test_from_generation_config_reads_sampling_fields():
    p = SamplingParams.from_generation_config(QWEN25_INSTRUCT)
    assert p == SamplingParams(temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.05)
    assert not p.greedy


def test_from_generation_config_uses_transformers_defaults():
    p = SamplingParams.from_generation_config({"do_sample": True})
    assert p == SamplingParams(temperature=1.0, top_k=50, top_p=1.0, repetition_penalty=1.0)
    nulls = {"do_sample": True, "temperature": None, "top_k": None, "top_p": None}
    assert SamplingParams.from_generation_config(nulls) == p
    # top_k=0 is an explicit "no filter", not a missing value
    assert SamplingParams.from_generation_config({"do_sample": True, "top_k": 0}).top_k == 0


@pytest.mark.parametrize("do_sample", [False, None, "missing"])
def test_from_generation_config_without_do_sample_is_greedy(do_sample):
    cfg = {k: v for k, v in QWEN25_INSTRUCT.items() if k != "do_sample"}
    if do_sample != "missing":
        cfg["do_sample"] = do_sample
    p = SamplingParams.from_generation_config(cfg)
    assert p.greedy
    # transformers applies the repetition penalty in greedy search too
    assert p.repetition_penalty == 1.05


def test_from_generation_config_overrides_win():
    p = SamplingParams.from_generation_config(QWEN25_INSTRUCT, seed=3, top_k=0)
    assert (p.seed, p.top_k, p.temperature) == (3, 0, 0.7)
    greedy = SamplingParams.from_generation_config(QWEN25_INSTRUCT, temperature=0)
    assert greedy.greedy
    sampled = SamplingParams.from_generation_config({}, temperature=0.5)
    assert sampled.temperature == 0.5 and sampled.top_k == 50


def test_from_generation_config_rejects_bad_input():
    with pytest.raises(TypeError, match="unknown SamplingParams fields: max_new_tokens"):
        SamplingParams.from_generation_config({}, max_new_tokens=5)
    with pytest.raises(ValueError, match="do_sample"):
        SamplingParams.from_generation_config({"do_sample": "yes"})
    with pytest.raises(ValueError, match="top_p"):
        SamplingParams.from_generation_config({"do_sample": True, "top_p": 1.5})
    with pytest.raises(TypeError, match="mapping"):
        SamplingParams.from_generation_config([("do_sample", True)])


def test_from_pretrained_dir_file_and_missing(tmp_path):
    import json

    assert SamplingParams.from_pretrained(tmp_path) == SamplingParams.from_generation_config({})
    assert SamplingParams.from_pretrained(tmp_path, seed=1).seed == 1
    (tmp_path / "generation_config.json").write_text(json.dumps(QWEN25_INSTRUCT))
    from_dir = SamplingParams.from_pretrained(tmp_path)
    from_file = SamplingParams.from_pretrained(tmp_path / "generation_config.json")
    assert from_dir == from_file == SamplingParams.from_generation_config(QWEN25_INSTRUCT)
    (tmp_path / "bad.json").write_text("[1, 2]")
    with pytest.raises(ValueError, match="JSON object"):
        SamplingParams.from_pretrained(tmp_path / "bad.json")
    with pytest.raises(FileNotFoundError):
        SamplingParams.from_pretrained(tmp_path / "nope.json")
