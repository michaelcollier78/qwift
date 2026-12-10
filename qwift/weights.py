"""Locate, index and validate Qwen safetensors checkpoints.

Weights keep their Hugging Face names (``model.layers.0.self_attn.q_proj.weight``
and so on); :func:`expected_weight_shapes` is the single table that says which
names a config implies and what shape each one must have. Everything else in
qwift maps from these names.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np

from qwift.config import QwenConfig
from qwift.safetensors_io import SafetensorsFile

SINGLE_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"

# Buffers some exporters write that are not parameters; recomputed at load time.
_IGNORED_SUFFIXES = (".rotary_emb.inv_freq",)


class WeightsError(ValueError):
    """Raised when a checkpoint does not match its config or cannot be read."""


def expected_weight_shapes(cfg: QwenConfig) -> dict[str, tuple[int, ...]]:
    """Every parameter name the config implies, mapped to its shape.

    Linear weights are ``[out_features, in_features]`` as stored by PyTorch.
    ``lm_head.weight`` is omitted when embeddings are tied. The element counts
    sum to :meth:`QwenConfig.num_parameters`.
    """
    h = cfg.hidden_size
    shapes: dict[str, tuple[int, ...]] = {"model.embed_tokens.weight": (cfg.vocab_size, h)}
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        shapes[p + "input_layernorm.weight"] = (h,)
        shapes[p + "post_attention_layernorm.weight"] = (h,)

        a = p + "self_attn."
        shapes[a + "q_proj.weight"] = (cfg.q_size, h)
        shapes[a + "k_proj.weight"] = (cfg.kv_size, h)
        shapes[a + "v_proj.weight"] = (cfg.kv_size, h)
        shapes[a + "o_proj.weight"] = (h, cfg.q_size)
        if cfg.attention_bias:
            shapes[a + "q_proj.bias"] = (cfg.q_size,)
            shapes[a + "k_proj.bias"] = (cfg.kv_size,)
            shapes[a + "v_proj.bias"] = (cfg.kv_size,)
        if cfg.has_qk_norm:
            shapes[a + "q_norm.weight"] = (cfg.head_dim,)
            shapes[a + "k_norm.weight"] = (cfg.head_dim,)

        m = p + "mlp."
        if cfg.is_moe_layer(i):
            shapes[m + "gate.weight"] = (cfg.num_experts, h)
            for e in range(cfg.num_experts):
                _swiglu(shapes, f"{m}experts.{e}.", h, cfg.moe_intermediate_size)
            if cfg.shared_expert_intermediate_size:
                _swiglu(shapes, m + "shared_expert.", h, cfg.shared_expert_intermediate_size)
                shapes[m + "shared_expert_gate.weight"] = (1, h)
        else:
            _swiglu(shapes, m, h, cfg.intermediate_size)
    shapes["model.norm.weight"] = (h,)
    if not cfg.tie_word_embeddings:
        shapes["lm_head.weight"] = (cfg.vocab_size, h)
    return shapes


def _swiglu(shapes: dict[str, tuple[int, ...]], prefix: str, h: int, inter: int) -> None:
    shapes[prefix + "gate_proj.weight"] = (inter, h)
    shapes[prefix + "up_proj.weight"] = (inter, h)
    shapes[prefix + "down_proj.weight"] = (h, inter)


def checkpoint_files(path: str | os.PathLike) -> dict[str, str]:
    """Map each tensor name in a checkpoint to the file that holds it.

    ``path`` is a model directory (with ``model.safetensors`` or
    ``model.safetensors.index.json``), a single ``.safetensors`` file, or an
    index json file.
    """
    path = os.fspath(path)
    if os.path.isdir(path):
        index = os.path.join(path, INDEX_FILE)
        single = os.path.join(path, SINGLE_FILE)
        if os.path.isfile(index):
            path = index
        elif os.path.isfile(single):
            path = single
        else:
            raise WeightsError(f"{path}: no {SINGLE_FILE} or {INDEX_FILE}")

    if path.endswith(".json"):
        with open(path) as f:
            try:
                weight_map = json.load(f)["weight_map"]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                raise WeightsError(f"{path}: not a safetensors index file") from e
        root = os.path.dirname(path)
        files = {name: os.path.join(root, shard) for name, shard in weight_map.items()}
        missing = sorted({f for f in files.values() if not os.path.isfile(f)})
        if missing:
            raise WeightsError(f"{path}: missing shard file(s): {', '.join(missing)}")
        return files

    if not os.path.isfile(path):
        raise WeightsError(f"{path}: no such file")
    return dict.fromkeys(SafetensorsFile(path).tensors, path)


@dataclass
class Checkpoint(Mapping[str, np.ndarray]):
    """Validated, lazily read view of a checkpoint's parameters.

    Keys are exactly :func:`expected_weight_shapes` for the config. Arrays are
    memory-mapped and read-only; BF16 tensors come back as ``uint16`` bits
    (see :func:`qwift.safetensors_io.bf16_to_float32`).
    """

    config: QwenConfig
    files: dict[str, str]
    dtypes: dict[str, str] = field(default_factory=dict)
    _open: dict[str, SafetensorsFile] = field(default_factory=dict, repr=False)

    def _file(self, path: str) -> SafetensorsFile:
        if path not in self._open:
            self._open[path] = SafetensorsFile(path)
        return self._open[path]

    def __getitem__(self, name: str) -> np.ndarray:
        return self._file(self.files[name])[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.files)

    def __len__(self) -> int:
        return len(self.files)


def load_checkpoint(path: str | os.PathLike, cfg: QwenConfig) -> Checkpoint:
    """Index a checkpoint and check it against ``cfg`` without reading tensor data.

    Raises :class:`WeightsError` listing every missing, unexpected or misshapen
    tensor. With tied embeddings a stored ``lm_head.weight`` (Qwen3-0.6B ships
    one) is accepted if its shape is right and then dropped.
    """
    files = checkpoint_files(path)
    expected = expected_weight_shapes(cfg)

    ckpt = Checkpoint(config=cfg, files={})
    found: dict[str, tuple[tuple[int, ...], str]] = {}
    for name, file in files.items():
        info = ckpt._file(file).tensors.get(name)
        if info is None:
            raise WeightsError(f"{file}: index lists {name!r} but the file does not contain it")
        found[name] = (info.shape, info.dtype)

    problems: list[str] = []
    tied_head = "lm_head.weight" if cfg.tie_word_embeddings else None
    for name, (shape, _) in found.items():
        if name.endswith(_IGNORED_SUFFIXES):
            continue
        want = expected.get(name)
        if name == tied_head:
            want = (cfg.vocab_size, cfg.hidden_size)
        if want is None:
            problems.append(f"unexpected tensor {name}")
        elif shape != want:
            problems.append(f"{name}: shape {list(shape)}, expected {list(want)}")
    problems += [f"missing tensor {name}" for name in expected if name not in found]
    if problems:
        shown = problems[:20]
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise WeightsError("checkpoint does not match config:\n  " + "\n  ".join(shown) + more)

    ckpt.files = {name: files[name] for name in expected}
    ckpt.dtypes = {name: found[name][1] for name in expected}
    return ckpt
