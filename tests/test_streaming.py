import numpy as np
import pytest
from test_scheduler import SAMPLED, prompt, setup

from qwift.generate import generate, greedy_generate
from qwift.scheduler import FinishReason, SchedulerConfig
from qwift.streaming import IncrementalDetokenizer, RequestOutput, stream


class ByteDecoder:
    """Token id i is byte i, decoded the way byte-level BPE decoders do."""

    def decode(self, ids, *, skip_special_tokens=False):
        ids = [int(i) for i in ids]
        if skip_special_tokens:
            ids = [i for i in ids if i != 0]
        return bytes(ids).decode("utf-8", errors="replace")


class SmallVocabDecoder(ByteDecoder):
    """Maps the tiny test model's 48 ids onto bytes, including partial UTF-8 sequences."""

    TABLE = list(b"abc de\n") + list("é世🙂".encode()) * 3 + list(b"xyz")

    def decode(self, ids, *, skip_special_tokens=False):
        return bytes(self.TABLE[int(i) % len(self.TABLE)] for i in ids).decode(
            "utf-8", errors="replace"
        )


def by_request(outputs):
    grouped = {}
    for o in outputs:
        grouped.setdefault(o.request_id, []).append(o)
    return grouped


def check_one_finished_event(grouped):
    for rid, outs in grouped.items():
        assert [o.finished for o in outs].count(True) == 1, rid
        assert outs[-1].finished, rid


# --- IncrementalDetokenizer ----------------------------------------------------

TEXT = "héllo wörld 世界 🙂 naïve café, done."


def test_detokenizer_never_emits_partial_characters():
    ids = list(TEXT.encode())
    detok = IncrementalDetokenizer(ByteDecoder())
    pieces = [detok.push([i]) for i in ids]
    assert all("\ufffd" not in p for p in pieces)
    assert "".join(pieces) + detok.flush() == TEXT
    assert detok.text == TEXT and detok.token_ids == ids
    # The 4-byte emoji only shows up once its last byte arrives.
    start = len(TEXT[: TEXT.index("🙂")].encode())
    assert pieces[start : start + 3] == ["", "", ""] and pieces[start + 3] == "🙂"


@pytest.mark.parametrize("seed", range(5))
def test_detokenizer_random_chunks_match_full_decode(seed):
    rng = np.random.default_rng(seed)
    ids = list(TEXT.encode()) * 2
    detok = IncrementalDetokenizer(ByteDecoder())
    out, pos = [], 0
    while pos < len(ids):
        n = int(rng.integers(1, 5))
        out.append(detok.push(np.array(ids[pos : pos + n])))
        pos += n
    out.append(detok.flush())
    assert "".join(out) == TEXT * 2


def test_detokenizer_flush_and_invalid_bytes():
    detok = IncrementalDetokenizer(ByteDecoder())
    assert detok.push(list(b"ab")) == "ab"
    assert detok.push([0xE4, 0xB8]) == ""  # held back: 3-byte character, 2 bytes so far
    assert detok.flush() == "\ufffd"  # an incomplete character at the very end
    assert detok.text == ByteDecoder().decode(list(b"ab") + [0xE4, 0xB8])

    # A stray continuation byte followed by text is emitted, like a full decode.
    ids = [0xA9] + list(b"ok") + [0xC3, 0xA9]
    detok = IncrementalDetokenizer(ByteDecoder())
    assert "".join(detok.push([i]) for i in ids) + detok.flush() == ByteDecoder().decode(ids)


def test_detokenizer_skip_special_tokens():
    ids = list(b"hi") + [0] + list("é".encode()) + [0]
    detok = IncrementalDetokenizer(ByteDecoder(), skip_special_tokens=True)
    assert "".join(detok.push([i]) for i in ids) + detok.flush() == "hié"
    detok = IncrementalDetokenizer(ByteDecoder())
    assert "".join(detok.push([i]) for i in ids) + detok.flush() == "hi\x00é\x00"


def test_detokenizer_with_byte_level_bpe(tmp_path):
    pytest.importorskip("tokenizers")
    from test_tokenizer import write_tokenizer

    from qwift.tokenizer import load_tokenizer

    write_tokenizer(tmp_path)
    tok = load_tokenizer(tmp_path)
    text = "hello wörld 世界 🙂 the quick fox"
    ids = tok.encode(text).tolist()
    assert len(ids) > len(text.split())  # non-ASCII falls back to byte tokens
    detok = IncrementalDetokenizer(tok)
    pieces = [detok.push([i]) for i in ids]
    assert all("\ufffd" not in p for p in pieces)
    assert "".join(pieces) + detok.flush() == tok.decode(ids) == text


# --- stream() ------------------------------------------------------------------


def test_stream_tokens_match_generation_under_preemption():
    w, cfg, pool, engine = setup(num_blocks=9, block_size=2)
    params = {"r0": None, "r1": SAMPLED, "r2": None}
    for i, rid in enumerate(params):
        engine.add_request(prompt(5, i), 8, params[rid], request_id=rid)
    outs = list(stream(engine))
    assert all(isinstance(o, RequestOutput) for o in outs)
    assert sum(r.num_preemptions for r in engine.requests.values()) > 0
    grouped = by_request(outs)
    check_one_finished_event(grouped)
    for rid, group in grouped.items():
        toks = [t for o in group for t in o.new_token_ids]
        assert toks == engine.get_request(rid).output_ids
        assert [o.num_output_tokens for o in group] == list(range(1, len(toks) + 1))
        assert group[-1].finish_reason is FinishReason.LENGTH
        assert all(o.text_delta == "" for o in group)
    np.testing.assert_array_equal(
        engine.get_request("r1").output_ids, generate(w, cfg, prompt(5, 1), 8, SAMPLED)
    )
    assert pool.num_free_blocks == pool.num_blocks


def test_requests_added_while_streaming_are_picked_up():
    w, cfg, pool, engine = setup(config=SchedulerConfig(max_running_seqs=2))
    engine.add_request(prompt(4), 6, request_id="a")
    seen = []
    for o in stream(engine):
        seen.append(o.request_id)
        if o.request_id == "a" and o.num_output_tokens == 2:
            engine.add_request(prompt(6, 2), 4, request_id="late")
    assert seen.count("late") == 4 and seen.count("a") == 6
    np.testing.assert_array_equal(
        engine.get_request("late").output_ids, greedy_generate(w, cfg, prompt(6, 2), 4)
    )


def test_abort_while_streaming_reports_exactly_once():
    _, _, pool, engine = setup()
    for rid in "abc":
        engine.add_request(prompt(4, ord(rid)), 10, request_id=rid)
    outs = []
    for o in stream(engine):
        outs.append(o)
        if o.request_id == "a" and o.num_output_tokens == 3:
            engine.abort("b")  # b may still have a token from this step to report
        if o.request_id == "c" and o.num_output_tokens == 5:
            engine.abort("c")  # the last output so far was not marked finished
    grouped = by_request(outs)
    check_one_finished_event(grouped)
    assert grouped["a"][-1].finish_reason is FinishReason.LENGTH
    for rid in "bc":
        last = grouped[rid][-1]
        assert last.finish_reason is FinishReason.ABORT
        assert sum(len(o.new_token_ids) for o in grouped[rid]) == len(
            engine.get_request(rid).output_ids
        )
    assert grouped["c"][-1].new_token_ids == ()
    assert pool.num_free_blocks == pool.num_blocks


def test_abort_of_last_request_and_zero_token_requests_are_reported():
    _, _, _, engine = setup()
    engine.add_request(prompt(3), 0, request_id="empty")
    engine.add_request(prompt(3), 10, request_id="a")
    outs = []
    for o in stream(engine):
        outs.append(o)
        if o.request_id == "a" and not o.finished:
            engine.abort("a")
    assert outs[0] == RequestOutput("empty", (), 0, True, FinishReason.LENGTH)
    assert outs[-1].request_id == "a" and outs[-1].finished
    assert outs[-1].finish_reason is FinishReason.ABORT
    assert len(outs) == 3


def test_stream_eos_and_max_steps():
    w, cfg, _, engine = setup()
    ref = greedy_generate(w, cfg, prompt(5), 6)
    _, _, _, engine = setup(eos_token_id=int(ref[2]))
    engine.add_request(prompt(5), 6, request_id="a")
    outs = list(stream(engine))
    assert [o.new_token_ids[0] for o in outs] == list(ref[: len(outs)])
    assert outs[-1].finish_reason is FinishReason.EOS and len(outs) <= 3

    _, _, _, engine = setup()
    engine.add_request(prompt(5), 6)
    with pytest.raises(RuntimeError, match="unfinished after 2 steps"):
        list(stream(engine, max_steps=2))


def test_stream_text_matches_full_decode():
    # Random weights emit invalid UTF-8 too, so only the joined text is checked.
    _, _, _, engine = setup(num_blocks=12, block_size=2, eos_token_id=None)
    dec = SmallVocabDecoder()
    for i in range(3):
        engine.add_request(prompt(4, i), 12, SAMPLED if i else None, request_id=f"r{i}")
    grouped = by_request(stream(engine, tokenizer=dec))
    check_one_finished_event(grouped)
    for rid, group in grouped.items():
        text = "".join(o.text_delta for o in group)
        assert text == dec.decode(engine.get_request(rid).output_ids)


def test_public_exports():
    import qwift

    for name in ["IncrementalDetokenizer", "RequestOutput", "stream"]:
        assert getattr(qwift, name) is not None
        assert name in dir(qwift)
