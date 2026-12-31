"""Streaming generation on top of the step-based engine.

:func:`stream` drives an :class:`~qwift.scheduler.Engine` and yields a
:class:`RequestOutput` for every request that produced tokens in a step, as
soon as the step has run. Each request gets exactly one output with
``finished=True``, and it is the last output for that request. Requests can be
added or aborted while iterating; new ones are picked up by the next step.

Text is streamed with :class:`IncrementalDetokenizer`. Qwen's byte-level BPE
can split one UTF-8 character across several tokens, so decoding token by
token would produce replacement characters. The detokenizer only decodes the
tokens since the last complete piece of text and holds output back while it
ends in an incomplete character.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from qwift.scheduler import Engine, FinishReason, Request

_REPLACEMENT = "\ufffd"


class Decoder(Protocol):
    """Anything that turns token ids into text, such as :class:`qwift.tokenizer.TextTokenizer`."""

    def decode(
        self, ids: Iterable[int] | np.ndarray, *, skip_special_tokens: bool = False
    ) -> str: ...


class IncrementalDetokenizer:
    """Turn a growing list of token ids into text deltas.

    :meth:`push` returns the new text that is safe to show, possibly ``""`` while
    a character is still incomplete. :meth:`flush` returns whatever is left once
    no more tokens will come. Joining every returned piece gives the same text
    as decoding all the ids at once.
    """

    def __init__(self, tokenizer: Decoder, *, skip_special_tokens: bool = False) -> None:
        self._tok = tokenizer
        self._skip = skip_special_tokens
        self._ids: list[int] = []
        # Text has been emitted for _ids[:_read]. _ids[_prefix:_read] is the last
        # emitted piece, decoded again as context for the next one.
        self._prefix = 0
        self._read = 0
        self.text = ""

    @property
    def token_ids(self) -> list[int]:
        return list(self._ids)

    def _decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=self._skip) if ids else ""

    def _delta(self) -> str:
        prefix_text = self._decode(self._ids[self._prefix : self._read])
        new_text = self._decode(self._ids[self._prefix :])
        return new_text[len(prefix_text) :] if len(new_text) > len(prefix_text) else ""

    def push(self, token_ids: Iterable[int] | np.ndarray) -> str:
        """Add tokens and return the text they complete."""
        self._ids.extend(int(i) for i in np.asarray(list(token_ids), dtype=np.int64).reshape(-1))
        delta = self._delta()
        if not delta or delta.endswith(_REPLACEMENT):
            return ""
        self._prefix, self._read = self._read, len(self._ids)
        self.text += delta
        return delta

    def flush(self) -> str:
        """Return the text still held back (an incomplete character decodes as U+FFFD)."""
        delta = self._delta()
        self._prefix = self._read = len(self._ids)
        self.text += delta
        return delta


@dataclass(frozen=True)
class RequestOutput:
    """New output of one request.

    ``new_token_ids`` are the tokens generated since the previous output for this
    request, ``num_output_tokens`` is how many it has generated in total, and
    ``text_delta`` is the matching text when :func:`stream` got a tokenizer.
    """

    request_id: str
    new_token_ids: tuple[int, ...]
    num_output_tokens: int
    finished: bool
    finish_reason: FinishReason | None
    text_delta: str = ""


def stream(
    engine: Engine,
    *,
    tokenizer: Decoder | None = None,
    skip_special_tokens: bool = False,
    max_steps: int | None = None,
) -> Iterator[RequestOutput]:
    """Step ``engine`` until no request is left, yielding outputs as they are produced.

    Within a step, requests that finished between steps (aborted, or added
    with ``max_new_tokens=0``) come first, then requests in the order they
    sampled. With a ``tokenizer``, every output carries its ``text_delta`` and the
    finished output also flushes the text held back for that request.
    Raises ``RuntimeError`` after ``max_steps`` steps with requests unfinished.
    """
    detoks: dict[str, IncrementalDetokenizer] = {}
    done: set[str] = set()

    def output(req: Request, new_ids: list[int]) -> RequestOutput:
        text = ""
        if tokenizer is not None:
            detok = detoks.get(req.request_id)
            if detok is None:
                detok = detoks[req.request_id] = IncrementalDetokenizer(
                    tokenizer, skip_special_tokens=skip_special_tokens
                )
            text = detok.push(new_ids)
            if req.finished:
                text += detok.flush()
                del detoks[req.request_id]
        if req.finished:
            done.add(req.request_id)
        return RequestOutput(
            request_id=req.request_id,
            new_token_ids=tuple(new_ids),
            num_output_tokens=len(req.output_ids),
            finished=req.finished,
            finish_reason=req.finish_reason,
            text_delta=text,
        )

    steps = 0
    # A request aborted after the last running one finished is only reported
    # by one more step, so keep going until that report is out too.
    while engine.has_unfinished or engine.has_unreported_finished:
        out = engine.checked_step(steps, max_steps)
        steps += 1
        for req in out.finished:
            if req.request_id not in out.new_tokens and req.request_id not in done:
                yield output(req, [])
        for rid, new_ids in out.new_tokens.items():
            if rid not in done:
                yield output(engine.get_request(rid), new_ids)
