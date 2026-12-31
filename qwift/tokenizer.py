"""Text tokenizer on top of Hugging Face ``tokenizers``.

Loads the ``tokenizer.json`` shipped with Qwen checkpoints and the special token
ids from ``generation_config.json`` (falling back to ``tokenizer_config.json``),
and exposes a small encode/decode API that returns numpy id arrays, which is
what :func:`qwift.generate.greedy_generate` takes. Chat templates are not
handled here.

``tokenizers`` is an optional dependency (``pip install 'qwift[tokenizer]'``);
this module imports fine without it and only raises when a tokenizer is loaded.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qwift.config import QwenConfig
from qwift.generate import generate, greedy_generate
from qwift.sampling import SamplingParams


def _import_tokenizers():
    try:
        return importlib.import_module("tokenizers")
    except ImportError as exc:
        raise ImportError(
            "qwift's tokenizer needs the 'tokenizers' package, which is not installed. "
            "Install it with: pip install 'qwift[tokenizer]'"
        ) from exc


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _as_ids(value: Any) -> tuple[int, ...]:
    """Normalise an eos/bos/pad id that may be an int, a list of ints or missing."""
    if value is None:
        return ()
    if isinstance(value, bool):
        raise ValueError(f"token id must be an int, got {value!r}")
    if isinstance(value, int):
        return (value,)
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, dict)):
        ids: list[int] = []
        for v in value:
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(f"token ids must be ints, got {v!r}")
            if v not in ids:
                ids.append(v)
        return tuple(ids)
    raise ValueError(f"token id must be an int or a list of ints, got {value!r}")


def _token_content(value: Any) -> str | None:
    """A token in tokenizer_config.json is a plain string or {'content': ...}."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


@dataclass(frozen=True)
class TextTokenizer:
    """A loaded tokenizer plus the special ids used for generation."""

    _tok: Any
    eos_token_ids: tuple[int, ...] = ()
    bos_token_id: int | None = None
    pad_token_id: int | None = None

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size(with_added_tokens=True)

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> np.ndarray:
        """Encode ``text`` to a 1-D int64 array of token ids.

        Special tokens are not added by default, matching what Qwen tokenizers do
        for plain prompts (they have no BOS). Pass ``add_special_tokens=True`` if
        the tokenizer's post-processor adds any.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        ids = self._tok.encode(text, add_special_tokens=add_special_tokens).ids
        return np.array(ids, dtype=np.int64)

    def decode(self, ids: Iterable[int] | np.ndarray, *, skip_special_tokens: bool = False) -> str:
        """Decode token ids (a list, tuple or 1-D array) back to text."""
        arr = np.asarray(ids if isinstance(ids, np.ndarray) else list(ids))
        if arr.size == 0:
            return ""
        if arr.ndim != 1:
            raise ValueError(f"ids must be 1-D, got shape {arr.shape}")
        return self._tok.decode([int(i) for i in arr], skip_special_tokens=skip_special_tokens)


def load_tokenizer(path: str | Path) -> TextTokenizer:
    """Load a tokenizer from a model directory (or the ``tokenizer.json`` itself).

    EOS ids come from ``generation_config.json`` when it exists (``eos_token_id``
    may be an int or a list of ints), otherwise from the ``eos_token`` string in
    ``tokenizer_config.json`` looked up in the vocabulary. BOS and pad ids follow
    the same rule and stay ``None`` when neither file names them.
    """
    tokenizers = _import_tokenizers()
    path = Path(path)
    tok_file = path if path.is_file() else path / "tokenizer.json"
    if not tok_file.is_file():
        raise FileNotFoundError(f"no tokenizer.json at {path}")
    model_dir = tok_file.parent
    tok = tokenizers.Tokenizer.from_file(str(tok_file))

    gen_cfg: dict[str, Any] = {}
    if (model_dir / "generation_config.json").is_file():
        gen_cfg = _read_json(model_dir / "generation_config.json")
    tok_cfg: dict[str, Any] = {}
    if (model_dir / "tokenizer_config.json").is_file():
        tok_cfg = _read_json(model_dir / "tokenizer_config.json")

    def resolve(name: str) -> tuple[int, ...]:
        ids = _as_ids(gen_cfg.get(f"{name}_token_id"))
        if ids:
            return ids
        content = _token_content(tok_cfg.get(f"{name}_token"))
        if content is None:
            return ()
        tid = tok.token_to_id(content)
        return () if tid is None else (tid,)

    bos = resolve("bos")
    pad = resolve("pad")
    return TextTokenizer(
        tok,
        eos_token_ids=resolve("eos"),
        bos_token_id=bos[0] if bos else None,
        pad_token_id=pad[0] if pad else None,
    )


def greedy_generate_text(
    weights,
    cfg: QwenConfig,
    tokenizer: TextTokenizer,
    prompt: str,
    max_new_tokens: int,
    *,
    skip_special_tokens: bool = True,
) -> str:
    """Encode ``prompt``, run :func:`greedy_generate` with the tokenizer's EOS ids,
    and decode only the newly generated tokens."""
    prompt_ids = tokenizer.encode(prompt)
    if prompt_ids.size == 0:
        raise ValueError("prompt encodes to no tokens")
    out = greedy_generate(
        weights,
        cfg,
        prompt_ids,
        max_new_tokens,
        eos_token_id=tokenizer.eos_token_ids or None,
    )
    return tokenizer.decode(out, skip_special_tokens=skip_special_tokens)


def generate_text(
    weights,
    cfg: QwenConfig,
    tokenizer: TextTokenizer,
    prompt: str,
    max_new_tokens: int,
    params: SamplingParams | None = None,
    *,
    skip_special_tokens: bool = True,
) -> str:
    """Encode ``prompt``, run :func:`qwift.generate.generate` under ``params`` with the
    tokenizer's EOS ids, and decode only the newly generated tokens.

    ``params=None`` is greedy, giving the same text as :func:`greedy_generate_text`.
    Use :meth:`SamplingParams.from_pretrained` on the model directory to sample
    with the checkpoint's own generation defaults.
    """
    prompt_ids = tokenizer.encode(prompt)
    if prompt_ids.size == 0:
        raise ValueError("prompt encodes to no tokens")
    out = generate(
        weights,
        cfg,
        prompt_ids,
        max_new_tokens,
        params,
        eos_token_id=tokenizer.eos_token_ids or None,
    )
    return tokenizer.decode(out, skip_special_tokens=skip_special_tokens)
