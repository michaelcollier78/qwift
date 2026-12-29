import numpy as np
import pytest
from test_kv_cache import IDS, QWEN3, tiny_weights

from qwift.config import QwenConfig
from qwift.generate import generate, greedy_generate
from qwift.paged_cache import BlockPool
from qwift.sampling import SamplingParams
from qwift.scheduler import (
    Engine,
    FinishReason,
    RequestStatus,
    RequestTooLongError,
    SchedulerConfig,
)

SAMPLED = SamplingParams(temperature=0.9, top_k=6, top_p=0.9, repetition_penalty=1.1, seed=5)


def setup(num_blocks=64, block_size=4, config=None, eos_token_id=None, seed=7):
    cfg = QwenConfig.from_dict(QWEN3)
    w = {k: v * 2.5 for k, v in tiny_weights(cfg, seed=seed).items()}
    pool = BlockPool(cfg, num_blocks=num_blocks, block_size=block_size)
    return w, cfg, pool, Engine(w, cfg, pool, config, eos_token_id=eos_token_id)


def prompt(n, offset=0):
    return np.array([int(IDS[(i + offset) % len(IDS)]) for i in range(n)])


def outputs(engine):
    return {rid: list(r.output_ids) for rid, r in engine.requests.items()}


def test_single_request_matches_greedy_generate():
    w, cfg, pool, engine = setup()
    p = prompt(7)
    req = engine.add_request(p, 10)
    engine.run()
    assert req.status is RequestStatus.FINISHED
    assert req.finish_reason is FinishReason.LENGTH
    np.testing.assert_array_equal(req.output_ids, greedy_generate(w, cfg, p, 10))
    assert pool.num_free_blocks == pool.num_blocks


def test_mixed_arrivals_match_single_sequence_generation():
    w, cfg, pool, engine = setup(config=SchedulerConfig(max_running_seqs=4, max_tokens_per_step=16))
    specs = {
        "a": (prompt(5), 9, None),
        "b": (prompt(3, 2), 6, SAMPLED),
        "c": (prompt(8, 4), 7, SamplingParams(temperature=0.7, seed=3)),
        "d": (prompt(2, 1), 5, None),
    }
    arrivals = {0: ["a", "b"], 2: ["c"], 4: ["d"]}
    mixed_steps = 0
    step = 0
    while True:
        for rid in arrivals.get(step, []):
            p, n, params = specs[rid]
            engine.add_request(p, n, params, request_id=rid)
        if not engine.has_unfinished and step > 4:
            break
        out = engine.step()
        kinds = {item.is_prefill for item in out.scheduled}
        mixed_steps += kinds == {True, False}
        step += 1
        assert step < 200
    assert mixed_steps > 0
    for rid, (p, n, params) in specs.items():
        want = (
            generate(w, cfg, p, n, params) if params is not None else greedy_generate(w, cfg, p, n)
        )
        np.testing.assert_array_equal(engine.requests[rid].output_ids, want)
        assert engine.requests[rid].finish_reason is FinishReason.LENGTH


def test_seeded_sampling_is_independent_of_batching():
    w, cfg, _, engine = setup(config=SchedulerConfig(max_running_seqs=3))
    params = [SamplingParams(temperature=1.0, seed=s) for s in (1, 2, 3)]
    prompts = [prompt(4), prompt(6, 3), prompt(2, 5)]
    for i, (p, prm) in enumerate(zip(prompts, params, strict=True)):
        engine.add_request(p, 8, prm, request_id=str(i))
    engine.run()
    for i, (p, prm) in enumerate(zip(prompts, params, strict=True)):
        np.testing.assert_array_equal(
            engine.requests[str(i)].output_ids, generate(w, cfg, p, 8, prm)
        )


POOL_CASES = [(6, 4), (5, 3), (8, 2), (4, 4)]


def run_tight(num_blocks, block_size, config=None):
    w, cfg, pool, engine = setup(num_blocks=num_blocks, block_size=block_size, config=config)
    specs = [
        ("a", prompt(6), 10, None),
        ("b", prompt(5, 3), 9, SAMPLED),
        ("c", prompt(7, 1), 8, None),
    ]
    for rid, p, n, params in specs:
        engine.add_request(p, n, params, request_id=rid)
    preempted = []
    steps = 0
    while engine.has_unfinished:
        out = engine.step()
        preempted += out.preempted
        steps += 1
        assert steps < 500
        assert len(engine.scheduler.running) <= (config or SchedulerConfig()).max_running_seqs
    return w, cfg, pool, engine, specs, preempted


def test_tight_pool_preempts_and_recovers_identical_outputs():
    total_preemptions = 0
    for num_blocks, block_size in POOL_CASES:
        w, cfg, pool, engine, specs, preempted = run_tight(num_blocks, block_size)
        total_preemptions += len(preempted)
        for rid, p, n, params in specs:
            req = engine.requests[rid]
            want = (
                generate(w, cfg, p, n, params)
                if params is not None
                else greedy_generate(w, cfg, p, n)
            )
            np.testing.assert_array_equal(req.output_ids, want)
            assert req.finished
        assert pool.num_free_blocks == pool.num_blocks
    assert total_preemptions > 0


def test_preemption_evicts_most_recently_admitted_and_requeues_in_front():
    _, _, _, engine = setup(num_blocks=6, block_size=4)
    a = engine.add_request(prompt(6), 10, request_id="a")
    b = engine.add_request(prompt(5, 3), 9, request_id="b")
    seen_preempted_status = False
    while engine.has_unfinished:
        out = engine.step()
        if out.preempted:
            # b was admitted after a, so b is the victim.
            assert out.preempted == ["b"]
            if b.status is RequestStatus.PREEMPTED:
                seen_preempted_status = True
                assert engine.scheduler.waiting[0] is b
    assert seen_preempted_status
    assert a.num_preemptions == 0
    assert b.num_preemptions > 0


def test_shared_prefix_reuse_across_scheduled_requests():
    w, cfg, pool, engine = setup(num_blocks=32, block_size=4)
    system = [3, 17, 0, 42, 8, 8, 25, 11]
    warm = np.array(system + [47])
    engine.add_request(warm, 4, request_id="warm")
    engine.run()
    assert pool.num_cached_blocks >= 2

    prompts = {"x": np.array(system + [5, 30]), "y": np.array(system + [2])}
    for rid, p in prompts.items():
        engine.add_request(p, 6, request_id=rid)
    reused = {}
    while engine.has_unfinished:
        engine.step()
        for rid in prompts:
            seq = engine.requests[rid].seq
            if seq is not None and rid not in reused:
                reused[rid] = seq.num_prefix_tokens
    assert reused == {"x": 8, "y": 8}
    for rid, p in prompts.items():
        np.testing.assert_array_equal(
            engine.requests[rid].output_ids, greedy_generate(w, cfg, p, 6)
        )


def test_eos_and_stop_token_ids():
    w, cfg, _, probe = setup()
    p = prompt(5)
    full = greedy_generate(w, cfg, p, 12)
    eos = int(full[3])
    _, _, _, engine = setup(eos_token_id=eos)
    req = engine.add_request(p, 12, request_id="eos")
    other = int(full[5])
    req2 = engine.add_request(prompt(5), 12, request_id="stop", stop_token_ids=[other])
    engine.run()
    want = greedy_generate(w, cfg, p, 12, eos_token_id=eos)
    np.testing.assert_array_equal(req.output_ids, want)
    assert req.output_ids[-1] == eos
    assert req.finish_reason is FinishReason.EOS
    idx = list(full).index(other)
    np.testing.assert_array_equal(req2.output_ids, full[: idx + 1])
    assert req2.finish_reason is FinishReason.STOP


def test_eos_takes_precedence_over_stop():
    w, cfg, _, probe = setup()
    p = prompt(5)
    first = int(greedy_generate(w, cfg, p, 1)[0])
    _, _, _, engine = setup(eos_token_id=[first])
    req = engine.add_request(p, 5, stop_token_ids=first)
    engine.run()
    assert req.output_ids == [first]
    assert req.finish_reason is FinishReason.EOS


def test_zero_max_new_tokens_finishes_immediately():
    _, _, pool, engine = setup()
    req = engine.add_request(prompt(3), 0)
    assert req.finished
    assert req.finish_reason is FinishReason.LENGTH
    assert req.output_ids == []
    assert not engine.has_unfinished
    out = engine.step()
    assert out.scheduled == [] and out.new_tokens == {}
    assert out.finished == [req]  # reported once, by the next step
    assert engine.step().finished == []
    assert pool.num_free_blocks == pool.num_blocks


def test_step_on_idle_engine_and_after_all_finished():
    _, _, _, engine = setup()
    assert engine.step().scheduled == []
    engine.add_request(prompt(3), 2)
    engine.run()
    out = engine.step()
    assert out.scheduled == [] and out.num_tokens == 0


def test_request_exceeding_pool_capacity_is_rejected():
    _, _, _, engine = setup(num_blocks=3, block_size=4)
    # 9 prompt tokens + 3 fed-back tokens need 3 blocks: fits exactly.
    engine.add_request(prompt(9), 4, request_id="fits")
    with pytest.raises(RequestTooLongError, match="KV cache blocks"):
        engine.add_request(prompt(9), 5, request_id="too-long")
    with pytest.raises(RequestTooLongError):
        engine.add_request(prompt(13), 1, request_id="long-prompt")
    # A single generated token is never fed back, so the prompt alone decides.
    engine.add_request(prompt(12), 1, request_id="one-token")
    engine.run()
    assert all(r.finished for r in engine.requests.values())


def test_invalid_requests():
    _, _, _, engine = setup()
    with pytest.raises(ValueError, match="non-empty"):
        engine.add_request([], 3)
    with pytest.raises(ValueError, match="non-negative"):
        engine.add_request(prompt(2), -1)
    engine.add_request(prompt(2), 1, request_id="dup")
    with pytest.raises(ValueError, match="already in use"):
        engine.add_request(prompt(2), 1, request_id="dup")
    with pytest.raises(TypeError):
        engine.add_request(prompt(2), 1, params="greedy")
    with pytest.raises(ValueError):
        SchedulerConfig(max_running_seqs=0)
    with pytest.raises(ValueError):
        SchedulerConfig(max_tokens_per_step=0)


def test_max_running_seqs_is_enforced():
    _, _, _, engine = setup(config=SchedulerConfig(max_running_seqs=2))
    for i in range(5):
        engine.add_request(prompt(3, i), 6, request_id=str(i))
    peak = 0
    while engine.has_unfinished:
        engine.step()
        peak = max(peak, len(engine.scheduler.running))
        assert len(engine.scheduler.running) <= 2
    assert peak == 2


def test_token_budget_is_enforced_and_mixes_prefill_with_decode():
    w, cfg, _, engine = setup(config=SchedulerConfig(max_tokens_per_step=6))
    engine.add_request(prompt(4), 6, request_id="a")
    engine.add_request(prompt(3, 2), 6, request_id="b")
    steps = []
    step = 0
    while engine.has_unfinished or step < 3:
        if step == 3:
            engine.add_request(prompt(5, 4), 4, request_id="late")
        steps.append(engine.step())
        step += 1
        assert step < 100
    assert all(s.num_tokens <= 6 for s in steps)
    # "a" and "b" prefill 7 tokens, so the first step cannot finish both prefills.
    assert steps[0].num_tokens == 6
    late = [s for s in steps if any(i.request_id == "late" and i.is_prefill for i in s.scheduled)]
    assert any(any(not i.is_prefill for i in s.scheduled) for s in late)
    for rid, p, n in [("a", prompt(4), 6), ("b", prompt(3, 2), 6), ("late", prompt(5, 4), 4)]:
        np.testing.assert_array_equal(
            engine.requests[rid].output_ids, greedy_generate(w, cfg, p, n)
        )


def test_budget_smaller_than_prompt_still_makes_progress():
    w, cfg, _, engine = setup(config=SchedulerConfig(max_tokens_per_step=2))
    p = prompt(9)
    req = engine.add_request(p, 4)
    outs = []
    while engine.has_unfinished:
        outs.append(engine.step())
    assert outs[0].num_tokens == 2
    np.testing.assert_array_equal(req.output_ids, greedy_generate(w, cfg, p, 4))


def test_public_exports():
    import qwift

    for name in [
        "Engine",
        "FinishReason",
        "Request",
        "RequestStatus",
        "RequestTooLongError",
        "SchedulerConfig",
        "StepOutput",
    ]:
        assert getattr(qwift, name) is not None
        assert name in dir(qwift)


# --- per-step token deltas and abort -------------------------------------------


def collect_deltas(engine, max_steps=500):
    deltas, preempted = {}, 0
    for _ in range(max_steps):
        if not engine.has_unfinished:
            break
        out = engine.step()
        preempted += len(out.preempted)
        for rid, toks in out.new_tokens.items():
            assert len(toks) == 1  # one sampled token per request per step
            deltas.setdefault(rid, []).extend(toks)
    return deltas, preempted


def test_new_tokens_rebuild_outputs_even_with_preemption():
    w, cfg, pool, engine = setup(num_blocks=9, block_size=2)
    for i in range(3):
        engine.add_request(prompt(5, i), 8, SAMPLED if i == 1 else None, request_id=f"r{i}")
    deltas, preempted = collect_deltas(engine)
    assert preempted > 0
    assert deltas == outputs(engine)
    np.testing.assert_array_equal(deltas["r0"], greedy_generate(w, cfg, prompt(5, 0), 8))
    np.testing.assert_array_equal(deltas["r1"], generate(w, cfg, prompt(5, 1), 8, SAMPLED))


def test_abort_running_request_frees_blocks_and_keeps_tokens():
    w, cfg, pool, engine = setup(num_blocks=32, block_size=4)
    a = engine.add_request(prompt(6), 20, request_id="a")
    b = engine.add_request(prompt(5, 3), 6, request_id="b")
    for _ in range(4):
        engine.step()
    assert a.status is RequestStatus.RUNNING and len(a.output_ids) == 4
    kept = list(a.output_ids)
    free_before = pool.num_free_blocks

    assert engine.abort("a") is True
    assert a.finished and a.finish_reason is FinishReason.ABORT
    assert a.seq is None and a.output_ids == kept
    assert pool.num_free_blocks > free_before
    assert engine.abort("a") is False

    out = engine.step()
    assert out.finished[0] is a
    assert "a" not in out.new_tokens and "a" not in [s.request_id for s in out.scheduled]
    engine.run()
    np.testing.assert_array_equal(b.output_ids, greedy_generate(w, cfg, prompt(5, 3), 6))
    assert pool.num_free_blocks == pool.num_blocks


def test_abort_waiting_and_preempted_requests():
    w, cfg, pool, engine = setup(config=SchedulerConfig(max_running_seqs=1))
    engine.add_request(prompt(4), 3, request_id="a")
    waiting = engine.add_request(prompt(4, 1), 3, request_id="b")
    engine.step()
    assert waiting.status is RequestStatus.WAITING
    assert engine.abort("b")
    assert waiting not in engine.scheduler.waiting and waiting.output_ids == []
    engine.run()
    assert engine.get_request("a").finish_reason is FinishReason.LENGTH

    w, cfg, pool, engine = setup(num_blocks=9, block_size=2)
    for i in range(3):
        engine.add_request(prompt(5, i), 8, request_id=f"r{i}")
    victim = None
    for _ in range(100):
        out = engine.step()
        if out.preempted:
            victim = engine.get_request(out.preempted[0])
            break
    assert victim is not None and victim.status is RequestStatus.PREEMPTED
    assert engine.abort(victim.request_id)
    assert victim not in engine.scheduler.waiting and victim.finish_reason is FinishReason.ABORT
    engine.run()
    for r in engine.requests.values():
        if r is not victim:
            np.testing.assert_array_equal(
                r.output_ids, greedy_generate(w, cfg, np.array(r.prompt_ids), 8)
            )
    assert pool.num_free_blocks == pool.num_blocks


def test_abort_everything_and_unknown_id():
    _, _, pool, engine = setup()
    engine.add_request(prompt(3), 5, request_id="a")
    engine.add_request(prompt(3, 1), 5, request_id="b")
    engine.step()
    assert engine.abort("a") and engine.abort("b")
    assert not engine.has_unfinished
    assert [r.request_id for r in engine.run()] == ["a", "b"]
    assert pool.num_free_blocks == pool.num_blocks
    with pytest.raises(KeyError):
        engine.abort("nope")
