"""qwift: fast inference for open-weight LLMs, starting with Qwen."""

from typing import Any

__version__ = "0.0.1"

__all__ = ["TextTokenizer", "greedy_generate_text", "load_tokenizer"]

_TOKENIZER_EXPORTS = frozenset(__all__)


def __getattr__(name: str) -> Any:
    # Imported lazily so that `import qwift` never pulls in the optional
    # `tokenizers` package or the generation stack for callers that only
    # need config or weight loading.
    if name in _TOKENIZER_EXPORTS:
        from qwift import tokenizer

        return getattr(tokenizer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _TOKENIZER_EXPORTS)
