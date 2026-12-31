"""Continuous batching scheduler and step-based engine on the paged KV cache.

Requests arrive at any time and are served together. Every call to
:meth:`Engine.step` runs one scheduling step: the scheduler picks which running
sequences decode one token and which waiting sequences start (or restart)
their prefill, the engine runs the model for each of them, samples one new
token for every sequence that has caught up with its tokens, and frees the
blocks of sequences that finished.

Lifecycle
    A request starts ``WAITING``. When it is admitted it becomes ``RUNNING``
    and gets a :class:`~qwift.paged_cache.PagedSequence`. When it stops it is
    ``FINISHED`` with a :class:`FinishReason`: ``EOS`` (a token from the
    engine's ``eos_token_id``), ``STOP`` (a token from the request's
    ``stop_token_ids``), ``LENGTH`` (``max_new_tokens`` reached) or ``ABORT``
    (:meth:`Engine.abort` was called). A running request that loses its blocks
    to preemption becomes ``PREEMPTED`` and waits to be admitted again.

Scheduling
    Running sequences go first, oldest admission first, so that work already
    started makes progress. Each takes as many of its pending tokens as the
    step's token budget (``max_tokens_per_step``) still allows; a decode takes
    one token, a restarted prefill may take many. Then waiting requests are
    admitted in queue order while there is room under ``max_running_seqs``,
    budget left and blocks for their tokens, and their prefill shares the same
    step. A prefill that does not fit in the remaining budget is split across
    steps. If the budget is smaller than every pending piece of work, the
    first sequence still runs, so a small budget cannot stall the engine.

Preemption
    Blocks are allocated on demand as sequences grow. When a sequence needs a
    block and the pool has none, the most recently admitted running sequence
    is preempted: its blocks are released (full blocks stay cached for prefix
    reuse) and it goes back to the front of the waiting queue. Its generated
    tokens are kept, so when it is admitted again it re-prefills prompt plus
    generated tokens, reusing cached prefix blocks where it can. If the only
    running sequence cannot get a block, the request can never finish and
    :class:`RequestTooLongError` is raised.

Each request samples with its own ``numpy`` generator seeded from its
``SamplingParams.seed``, and draws once per generated token, so its output is
the same as :func:`qwift.generate.generate` with the same seed, no matter how
it was batched or how often it was preempted.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from qwift.config import QwenConfig
from qwift.model import hidden_states, lm_head
from qwift.paged_cache import BlockPool, OutOfBlocksError, PagedSequence
from qwift.sampling import SamplingParams, make_rng, sample_from_logits


class RequestStatus(Enum):
    """Where a request is in its lifecycle."""

    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"


class FinishReason(Enum):
    """Why a request stopped generating."""

    EOS = "eos"
    STOP = "stop"
    LENGTH = "length"
    ABORT = "abort"


class RequestTooLongError(ValueError):
    """A request needs more KV cache blocks than the pool has, even on its own."""


def _id_set(ids: int | Iterable[int] | None) -> set[int]:
    if ids is None:
        return set()
    if isinstance(ids, (int, np.integer)):
        return {int(ids)}
    return {int(t) for t in ids}


def _prompt_ids(prompt_ids: Iterable[int] | np.ndarray) -> list[int]:
    arr = np.asarray(prompt_ids)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"prompt_ids must be a non-empty 1-D array, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"prompt_ids must be integers, got {arr.dtype}")
    return [int(t) for t in arr]


@dataclass
class Request:
    """One generation request and its state inside the engine.

    ``output_ids`` holds the tokens generated so far (the prompt is not
    included). ``num_preemptions`` counts how often the request was preempted.
    """

    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    sampling_params: SamplingParams
    stop_token_ids: frozenset[int] = frozenset()
    status: RequestStatus = RequestStatus.WAITING
    finish_reason: FinishReason | None = None
    output_ids: list[int] = field(default_factory=list)
    num_preemptions: int = 0
    seq: PagedSequence | None = field(default=None, repr=False)
    rng: np.random.Generator = field(default_factory=make_rng, repr=False)
    arrival: int = field(default=0, repr=False)
    admitted_at: int = field(default=-1, repr=False)

    @property
    def finished(self) -> bool:
        return self.status is RequestStatus.FINISHED

    @property
    def token_ids(self) -> list[int]:
        """Prompt followed by the tokens generated so far."""
        return self.prompt_ids + self.output_ids


@dataclass(frozen=True)
class SchedulerConfig:
    """Limits applied in every scheduling step.

    ``max_running_seqs`` caps how many sequences hold blocks at once.
    ``max_tokens_per_step`` is the token budget of one step, counted over the
    tokens that go through the model (prefill and decode together).
    """

    max_running_seqs: int = 8
    max_tokens_per_step: int = 256

    def __post_init__(self) -> None:
        if self.max_running_seqs <= 0:
            raise ValueError(f"max_running_seqs must be positive, got {self.max_running_seqs}")
        if self.max_tokens_per_step <= 0:
            raise ValueError(
                f"max_tokens_per_step must be positive, got {self.max_tokens_per_step}"
            )


@dataclass(frozen=True)
class ScheduledItem:
    """Work on one request in a step: ``num_tokens`` pending tokens go through the model."""

    request_id: str
    num_tokens: int
    is_prefill: bool


@dataclass
class StepOutput:
    """What one engine step did.

    ``scheduled`` lists the work in execution order and ``num_tokens`` is the
    total number of tokens that went through the model. ``new_tokens`` maps
    each request that generated tokens in this step to those tokens, in the
    order the requests sampled them. ``finished`` holds the requests that
    finished since the previous step, in the order they finished: requests that
    were aborted or added with ``max_new_tokens=0`` between steps come first,
    then the ones that finished while the step ran. ``preempted`` holds the ids
    of requests preempted in this step.
    """

    scheduled: list[ScheduledItem] = field(default_factory=list)
    num_tokens: int = 0
    new_tokens: dict[str, list[int]] = field(default_factory=dict)
    finished: list[Request] = field(default_factory=list)
    preempted: list[str] = field(default_factory=list)


class Scheduler:
    """Waiting queue, running set and the prefill/decode mixing policy."""

    def __init__(self, pool: BlockPool, config: SchedulerConfig | None = None) -> None:
        self.pool = pool
        self.config = config if config is not None else SchedulerConfig()
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self._admissions = 0

    @property
    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def add(self, request: Request) -> None:
        self.waiting.append(request)

    def schedule(self) -> list[tuple[Request, int]]:
        """Pick the work for one step: ``(request, num_tokens)`` pairs in execution order."""
        budget = self.config.max_tokens_per_step
        plan: list[tuple[Request, int]] = []

        for req in sorted(self.running, key=lambda r: r.admitted_at):
            if budget <= 0:
                break
            assert req.seq is not None
            pending = req.seq.num_tokens - req.seq.length
            take = min(pending, budget)
            if take > 0:
                plan.append((req, take))
                budget -= take

        while self.waiting and len(self.running) < self.config.max_running_seqs:
            if budget <= 0 and plan:
                break
            req = self.waiting[0]
            try:
                seq = self.pool.new_sequence(req.token_ids)
            except OutOfBlocksError:
                # Running sequences may free blocks later; try again next step.
                break
            self.waiting.popleft()
            req.seq = seq
            req.status = RequestStatus.RUNNING
            req.admitted_at = self._admissions
            self._admissions += 1
            self.running.append(req)
            pending = seq.num_tokens - seq.length
            take = min(pending, budget) if (budget > 0 or plan) else pending
            if take > 0:
                plan.append((req, take))
                budget -= take
        return plan

    def preempt(self, victim: Request) -> None:
        """Release ``victim``'s blocks and put it back at the front of the waiting queue."""
        if victim.seq is not None:
            victim.seq.free()
            victim.seq = None
        self.running.remove(victim)
        victim.status = RequestStatus.PREEMPTED
        victim.num_preemptions += 1
        self.waiting.appendleft(victim)

    def newest_running(self, exclude: Request | None = None) -> Request | None:
        """The most recently admitted running request other than ``exclude``."""
        others = [r for r in self.running if r is not exclude]
        if not others:
            return None
        return max(others, key=lambda r: r.admitted_at)

    def finish(self, request: Request, reason: FinishReason) -> None:
        """Mark ``request`` finished, wherever it is, and release its blocks."""
        if request.seq is not None:
            request.seq.free()
            request.seq = None
        if request in self.running:
            self.running.remove(request)
        elif request in self.waiting:
            self.waiting.remove(request)
        request.status = RequestStatus.FINISHED
        request.finish_reason = reason


class Engine:
    """Step-based driver: schedules requests, runs the model and samples tokens.

    ``eos_token_id`` (one id or several) ends any request; a request can add
    its own ``stop_token_ids``. Both kinds of stop token are part of the output.
    """

    def __init__(
        self,
        weights: Mapping[str, np.ndarray],
        cfg: QwenConfig,
        pool: BlockPool,
        config: SchedulerConfig | None = None,
        *,
        eos_token_id: int | Iterable[int] | None = None,
    ) -> None:
        self.weights = weights
        self.cfg = cfg
        self.pool = pool
        self.scheduler = Scheduler(pool, config)
        self.eos_token_ids = _id_set(eos_token_id)
        self.requests: dict[str, Request] = {}
        self._arrivals = 0
        self._auto_id = 0
        # Requests that finished between steps; reported by the next step.
        self._finished_between_steps: list[Request] = []

    # --- requests -----------------------------------------------------------

    def add_request(
        self,
        prompt_ids: Iterable[int] | np.ndarray,
        max_new_tokens: int,
        params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        stop_token_ids: int | Iterable[int] | None = None,
    ) -> Request:
        """Queue a request and return it. ``params=None`` means greedy decoding.

        Raises :class:`RequestTooLongError` if the prompt plus the tokens the
        request may feed back cannot fit in an empty pool.
        """
        prompt = _prompt_ids(prompt_ids)
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
        if params is None:
            params = SamplingParams(temperature=0.0)
        if not isinstance(params, SamplingParams):
            raise TypeError(f"params must be a SamplingParams, got {type(params).__name__}")
        if request_id is None:
            while f"req-{self._auto_id}" in self.requests:
                self._auto_id += 1
            request_id = f"req-{self._auto_id}"
        if request_id in self.requests:
            raise ValueError(f"request id {request_id!r} is already in use")

        # The last generated token is never fed back, so at most
        # len(prompt) + max_new_tokens - 1 tokens ever occupy blocks.
        needed_tokens = len(prompt) + max(max_new_tokens - 1, 0)
        needed_blocks = self.pool.blocks_needed(needed_tokens)
        if max_new_tokens > 0 and needed_blocks > self.pool.num_blocks:
            raise RequestTooLongError(
                f"request {request_id!r} needs {needed_blocks} KV cache blocks for "
                f"{needed_tokens} tokens, but the pool has only {self.pool.num_blocks}"
            )

        req = Request(
            request_id=request_id,
            prompt_ids=prompt,
            max_new_tokens=max_new_tokens,
            sampling_params=params,
            stop_token_ids=frozenset(_id_set(stop_token_ids)),
            rng=make_rng(params.seed),
            arrival=self._arrivals,
        )
        self._arrivals += 1
        self.requests[request_id] = req
        if max_new_tokens == 0:
            req.status = RequestStatus.FINISHED
            req.finish_reason = FinishReason.LENGTH
            self._finished_between_steps.append(req)
        else:
            self.scheduler.add(req)
        return req

    def get_request(self, request_id: str) -> Request:
        return self.requests[request_id]

    def abort(self, request_id: str) -> bool:
        """Stop a request now and free its blocks.

        Works for waiting, preempted and running requests; the tokens generated
        so far stay in ``output_ids`` and the request finishes with
        :attr:`FinishReason.ABORT`. It is reported in the ``finished`` list of
        the next :meth:`step`. Returns False if the request had already
        finished. Raises ``KeyError`` for an unknown id.
        """
        req = self.requests[request_id]
        if req.finished:
            return False
        self.scheduler.finish(req, FinishReason.ABORT)
        self._finished_between_steps.append(req)
        return True

    @property
    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished

    # --- execution ----------------------------------------------------------

    def step(self) -> StepOutput:
        """Run one scheduling step and return what it did."""
        out = StepOutput(finished=self._finished_between_steps)
        self._finished_between_steps = []
        plan = self.scheduler.schedule()
        for req, num_tokens in plan:
            if req.status is not RequestStatus.RUNNING:
                continue  # preempted earlier in this step
            assert req.seq is not None
            is_prefill = num_tokens > 1 or not req.output_ids
            if not self._run_model(req, num_tokens, out):
                continue
            out.scheduled.append(ScheduledItem(req.request_id, num_tokens, is_prefill))
            out.num_tokens += num_tokens
            if req.seq.length < req.seq.num_tokens:
                continue  # prefill split across steps, nothing to sample yet
            self._sample(req, out)
        return out

    @property
    def has_unreported_finished(self) -> bool:
        """True if a request finished between steps and the next step has yet to report it."""
        return bool(self._finished_between_steps)

    def checked_step(self, steps_done: int = 0, max_steps: int | None = None) -> StepOutput:
        """Run :meth:`step`, raising ``RuntimeError`` when no further progress is possible.

        Raises if ``steps_done`` already reached ``max_steps``, or if the step
        left requests waiting with nothing running and nothing computed.
        """
        if max_steps is not None and steps_done >= max_steps:
            raise RuntimeError(f"requests still unfinished after {max_steps} steps")
        before = self._progress()
        out = self.step()
        if self.has_unfinished and self._progress() == before and not self.scheduler.running:
            waiting = [r.request_id for r in self.scheduler.waiting]
            raise RuntimeError(f"no progress possible for waiting requests {waiting}")
        return out

    def run(self, max_steps: int | None = None) -> list[Request]:
        """Step until every request has finished; return all requests in arrival order."""
        steps = 0
        while self.has_unfinished:
            self.checked_step(steps, max_steps)
            steps += 1
        return sorted(self.requests.values(), key=lambda r: r.arrival)

    def _progress(self) -> tuple[int, int]:
        computed = sum(r.seq.length for r in self.scheduler.running if r.seq is not None)
        generated = sum(len(r.output_ids) for r in self.requests.values())
        return computed, generated

    def _run_model(self, req: Request, num_tokens: int, out: StepOutput) -> bool:
        """Forward ``num_tokens`` pending tokens; handle preemption on copy-on-write OOM."""
        while True:
            seq = req.seq
            assert seq is not None
            ids = seq.pending_ids()[:num_tokens]
            try:
                h = hidden_states(self.weights, self.cfg, ids, seq)
            except OutOfBlocksError:
                if not self._preempt_for(req, out):
                    return False
                if req.seq is None:
                    return False
                # The request itself may have been kept while another was
                # preempted; if it was preempted and re-admitted, start over.
                num_tokens = min(num_tokens, req.seq.num_tokens - req.seq.length)
                continue
            self._last_hidden = h[-1:]
            return True

    def _preempt_for(self, req: Request, out: StepOutput) -> bool:
        """Make room for ``req`` by preemption. Returns False if ``req`` itself was preempted.

        Raises :class:`RequestTooLongError` if ``req`` is the only running request.
        """
        victim = self.scheduler.newest_running(exclude=req)
        if victim is None:
            if req in self.scheduler.running:
                self.scheduler.preempt(req)
                out.preempted.append(req.request_id)
            raise RequestTooLongError(
                f"request {req.request_id!r} cannot grow its KV cache: it is the only "
                f"running sequence and the pool of {self.pool.num_blocks} blocks is full"
            )
        self.scheduler.preempt(victim)
        out.preempted.append(victim.request_id)
        return True

    def _sample(self, req: Request, out: StepOutput) -> None:
        logits = lm_head(self.weights, self.cfg, self._last_hidden)[0]
        seen = np.array(req.token_ids, dtype=np.int64)
        token = sample_from_logits(logits, req.sampling_params, req.rng, seen)
        req.output_ids.append(token)
        out.new_tokens.setdefault(req.request_id, []).append(token)

        if token in self.eos_token_ids:
            self._finish(req, FinishReason.EOS, out)
            return
        if token in req.stop_token_ids:
            self._finish(req, FinishReason.STOP, out)
            return
        if len(req.output_ids) >= req.max_new_tokens:
            self._finish(req, FinishReason.LENGTH, out)
            return

        while True:
            assert req.seq is not None
            try:
                req.seq.append([token])
                return
            except OutOfBlocksError:
                victim = self.scheduler.newest_running()
                assert victim is not None
                if victim is req and len(self.scheduler.running) == 1:
                    self.scheduler.preempt(req)
                    out.preempted.append(req.request_id)
                    raise RequestTooLongError(
                        f"request {req.request_id!r} cannot grow its KV cache: it is the only "
                        f"running sequence and the pool of {self.pool.num_blocks} blocks is full"
                    ) from None
                self.scheduler.preempt(victim)
                out.preempted.append(victim.request_id)
                if victim is req:
                    return

    def _finish(self, req: Request, reason: FinishReason, out: StepOutput) -> None:
        self.scheduler.finish(req, reason)
        out.finished.append(req)
