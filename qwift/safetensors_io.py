"""Minimal, dependency-free reader (and test writer) for the safetensors format.

Layout of a ``.safetensors`` file:

* 8 bytes: little-endian ``u64`` length ``N`` of the JSON header
* ``N`` bytes: UTF-8 JSON mapping tensor name -> ``{"dtype", "shape", "data_offsets"}``
  plus an optional ``"__metadata__"`` string-to-string mapping
* the raw tensor bytes; ``data_offsets`` are ``[begin, end)`` relative to the
  start of this byte buffer

Tensors are memory-mapped, so opening a multi-GB checkpoint is cheap and only
the tensors that are actually read get paged in. numpy has no bfloat16, so BF16
tensors are exposed as ``uint16`` bit patterns; use :func:`bf16_to_float32` to
widen them.
"""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

# safetensors dtype tag -> numpy dtype used to view the raw bytes.
ST_DTYPES: dict[str, np.dtype] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "F8_E4M3": np.dtype("u1"),
    "F8_E5M2": np.dtype("u1"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("?"),
}

# Bytes per element for each tag (independent of the numpy view dtype).
ST_NBYTES = {tag: dt.itemsize for tag, dt in ST_DTYPES.items()}

# Hard cap on the header size; the reference implementation uses 100 MB.
MAX_HEADER_BYTES = 100 * 1024 * 1024


class SafetensorsError(ValueError):
    """Raised when a safetensors file is malformed or uses an unsupported dtype."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def read_header(path: str | os.PathLike) -> tuple[dict[str, TensorInfo], dict[str, str], int]:
    """Parse the header of ``path``.

    Returns ``(tensors, metadata, data_start)`` where ``data_start`` is the file
    offset of the tensor byte buffer.
    """
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise SafetensorsError(f"{path}: file too short for a safetensors header")
        (n,) = struct.unpack("<Q", prefix)
        if n > MAX_HEADER_BYTES or 8 + n > file_size:
            raise SafetensorsError(f"{path}: invalid header length {n}")
        try:
            raw = json.loads(f.read(n).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise SafetensorsError(f"{path}: header is not valid JSON: {e}") from e
    if not isinstance(raw, dict):
        raise SafetensorsError(f"{path}: header must be a JSON object")

    data_start = 8 + n
    data_size = file_size - data_start
    metadata = raw.pop("__metadata__", None) or {}
    tensors: dict[str, TensorInfo] = {}
    for name, entry in raw.items():
        try:
            dtype = entry["dtype"]
            shape = tuple(int(d) for d in entry["shape"])
            begin, end = (int(x) for x in entry["data_offsets"])
        except (KeyError, TypeError, ValueError) as e:
            raise SafetensorsError(f"{path}: bad header entry for {name!r}") from e
        if dtype not in ST_DTYPES:
            raise SafetensorsError(f"{path}: tensor {name!r} has unsupported dtype {dtype}")
        if any(d < 0 for d in shape):
            raise SafetensorsError(f"{path}: tensor {name!r} has negative dimension")
        info = TensorInfo(name, dtype, shape, begin, end)
        if not 0 <= begin <= end <= data_size:
            raise SafetensorsError(f"{path}: tensor {name!r} data_offsets out of range")
        if info.nbytes != info.numel * ST_NBYTES[dtype]:
            raise SafetensorsError(
                f"{path}: tensor {name!r} has {info.nbytes} bytes, "
                f"expected {info.numel * ST_NBYTES[dtype]} for {dtype}{list(shape)}"
            )
        tensors[name] = info
    return tensors, dict(metadata), data_start


class SafetensorsFile(Mapping[str, np.ndarray]):
    """Read-only, memory-mapped view of one safetensors file.

    Indexing returns a numpy array that aliases the file (no copy). The arrays
    are read-only; call ``.copy()`` if a writable array is needed.
    """

    def __init__(self, path: str | os.PathLike):
        self.path = os.fspath(path)
        self.tensors, self.metadata, self._data_start = read_header(self.path)
        self._mmap: np.memmap | None = None

    def _buffer(self) -> np.ndarray:
        if self._mmap is None:
            size = os.path.getsize(self.path) - self._data_start
            if size == 0:
                return np.empty(0, dtype=np.uint8)
            self._mmap = np.memmap(
                self.path, dtype=np.uint8, mode="r", offset=self._data_start, shape=(size,)
            )
        return self._mmap

    def __getitem__(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        raw = self._buffer()[info.begin : info.end]
        return raw.view(ST_DTYPES[info.dtype]).reshape(info.shape)

    def __iter__(self) -> Iterator[str]:
        return iter(self.tensors)

    def __len__(self) -> int:
        return len(self.tensors)


def bf16_to_float32(bits: np.ndarray) -> np.ndarray:
    """Widen bfloat16 bit patterns (``uint16``) to ``float32`` exactly."""
    if bits.dtype != np.uint16:
        raise TypeError(f"expected uint16 bfloat16 bits, got {bits.dtype}")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def float32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round ``float32`` values to bfloat16 bit patterns (round to nearest even)."""
    x = np.array(x, dtype=np.float32)  # C-contiguous copy, keeps 0-d shapes
    u = x.view(np.uint32)
    rounded = u + (np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1)))
    # Keep NaNs as quiet NaNs instead of letting the rounding carry into infinity.
    quiet_nan = (u >> 16) | np.uint32(0x0040)
    return np.asarray(np.where(np.isnan(x), quiet_nan, rounded >> 16).astype(np.uint16))


_NP_TO_TAG = {
    np.dtype("float64"): "F64",
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
    np.dtype("int16"): "I16",
    np.dtype("int8"): "I8",
    np.dtype("uint8"): "U8",
    np.dtype("bool"): "BOOL",
}


def save_file(
    tensors: Mapping[str, np.ndarray | tuple[str, np.ndarray]],
    path: str | os.PathLike,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Write ``tensors`` to ``path`` in safetensors format.

    Values are numpy arrays, or ``(dtype_tag, array)`` pairs to force a tag
    (e.g. ``("BF16", uint16_bits)``). Mainly used to build test fixtures.
    """
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blobs = []
    offset = 0
    for name in sorted(tensors):
        value = tensors[name]
        if isinstance(value, tuple):
            tag, arr = value
        else:
            arr = np.asarray(value)
            if arr.dtype not in _NP_TO_TAG:
                raise SafetensorsError(f"cannot infer safetensors dtype for {arr.dtype}")
            tag = _NP_TO_TAG[arr.dtype]
        # tobytes() always emits C order; avoid ascontiguousarray, which turns 0-d into 1-d.
        arr = np.asarray(arr)
        if arr.dtype.itemsize != ST_NBYTES[tag]:
            raise SafetensorsError(f"{name}: array itemsize does not match dtype {tag}")
        data = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {
            "dtype": tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)  # keep the data buffer 8-byte aligned
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for blob in blobs:
            f.write(blob)
