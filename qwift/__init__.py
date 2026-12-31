"""qwift: fast inference for open-weight LLMs, starting with Qwen."""

from typing import Any

__version__ = "0.0.1"

__all__ = [
    "Engine",
    "FinishReason",
    "IncrementalDetokenizer",
    "Request",
    "RequestOutput",
    "RequestStatus",
    "RequestTooLongError",
    "ScheduledItem",
    "SchedulerConfig",
    "StepOutput",
    "TextTokenizer",
    "generate_text",
    "greedy_generate_text",
    "load_tokenizer",
    "stream",
]

_TOKENIZER_EXPORTS = frozenset(
    {"TextTokenizer", "generate_text", "greedy_generate_text", "load_tokenizer"}
)
_STREAMING_EXPORTS = frozenset({"IncrementalDetokenizer", "RequestOutput", "stream"})
_SCHEDULER_EXPORTS = frozenset(__all__) - _TOKENIZER_EXPORTS - _STREAMING_EXPORTS


def __getattr__(name: str) -> Any:
    # Imported lazily so that `import qwift` never pulls in the optional
    # `tokenizers` package or the generation stack for callers that only
    # need config or weight loading.
    if name in _TOKENIZER_EXPORTS:
        from qwift import tokenizer

        return getattr(tokenizer, name)
    if name in _STREAMING_EXPORTS:
        from qwift import streaming

        return getattr(streaming, name)
    if name in _SCHEDULER_EXPORTS:
        from qwift import scheduler

        return getattr(scheduler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _TOKENIZER_EXPORTS | _SCHEDULER_EXPORTS | _STREAMING_EXPORTS)
