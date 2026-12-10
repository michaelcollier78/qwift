import json
import struct

import numpy as np
import pytest

from qwift.safetensors_io import (
    SafetensorsError,
    SafetensorsFile,
    bf16_to_float32,
    float32_to_bf16,
    read_header,
    save_file,
)


def _write_raw(path, header, data=b""):
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def test_roundtrip_dtypes(tmp_path):
    rng = np.random.default_rng(0)
    tensors = {
        "a.f32": rng.standard_normal((3, 4)).astype(np.float32),
        "b.f16": rng.standard_normal((5,)).astype(np.float16),
        "c.i64": np.arange(6, dtype=np.int64).reshape(2, 3),
        "d.scalar": np.array(2.5, dtype=np.float32),
        "e.empty": np.zeros((0, 7), dtype=np.float32),
    }
    path = tmp_path / "m.safetensors"
    save_file(tensors, path, metadata={"format": "pt"})
    f = SafetensorsFile(path)
    assert set(f) == set(tensors)
    assert f.metadata == {"format": "pt"}
    for name, arr in tensors.items():
        got = f[name]
        assert got.dtype == arr.dtype
        assert got.shape == arr.shape
        np.testing.assert_array_equal(got, arr)
    assert not f["a.f32"].flags.writeable


def test_data_buffer_is_aligned(tmp_path):
    path = tmp_path / "m.safetensors"
    save_file({"x": np.ones(3, dtype=np.float32)}, path)
    _, _, data_start = read_header(path)
    assert data_start % 8 == 0


def test_bf16_roundtrip(tmp_path):
    x = np.array([0.0, 1.0, -2.5, 3.140625, 1e-3, 65504.0], dtype=np.float32)
    bits = float32_to_bf16(x)
    path = tmp_path / "bf16.safetensors"
    save_file({"w": ("BF16", bits)}, path)
    f = SafetensorsFile(path)
    assert f.tensors["w"].dtype == "BF16"
    back = bf16_to_float32(f["w"])
    # bfloat16 keeps 8 significand bits: relative error <= 2**-9.
    np.testing.assert_allclose(back, x, rtol=2**-9)
    # Values that are exactly representable survive unchanged.
    np.testing.assert_array_equal(back[:4], x[:4])


def test_bf16_rounds_to_nearest_even():
    # 1 + 2**-8 is halfway between bf16 neighbours 1.0 and 1 + 2**-7: ties to even (1.0).
    # 1 + 3 * 2**-8 is halfway between 1 + 2**-7 and 1 + 2**-6: ties to even (1 + 2**-6).
    x = np.array([1 + 2**-8, 1 + 3 * 2**-8], dtype=np.float32)
    np.testing.assert_array_equal(bf16_to_float32(float32_to_bf16(x)), [1.0, 1 + 2**-6])


def test_bf16_nan_and_inf():
    x = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
    back = bf16_to_float32(float32_to_bf16(x))
    assert np.isnan(back[0])
    assert back[1] == np.inf and back[2] == -np.inf


def test_bf16_to_float32_rejects_other_dtypes():
    with pytest.raises(TypeError):
        bf16_to_float32(np.zeros(2, dtype=np.float16))


def test_rejects_truncated_file(tmp_path):
    path = tmp_path / "short.safetensors"
    path.write_bytes(b"\x01\x02")
    with pytest.raises(SafetensorsError, match="too short"):
        read_header(path)


def test_rejects_header_longer_than_file(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(struct.pack("<Q", 1000) + b"{}")
    with pytest.raises(SafetensorsError, match="invalid header length"):
        read_header(path)


def test_rejects_offsets_past_end(tmp_path):
    path = tmp_path / "bad.safetensors"
    _write_raw(path, {"x": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}, b"\0" * 8)
    with pytest.raises(SafetensorsError, match="out of range"):
        read_header(path)


def test_rejects_size_mismatch(tmp_path):
    path = tmp_path / "bad.safetensors"
    _write_raw(path, {"x": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}, b"\0" * 8)
    with pytest.raises(SafetensorsError, match="expected 12"):
        read_header(path)


def test_rejects_unknown_dtype(tmp_path):
    path = tmp_path / "bad.safetensors"
    _write_raw(path, {"x": {"dtype": "C64", "shape": [1], "data_offsets": [0, 8]}}, b"\0" * 8)
    with pytest.raises(SafetensorsError, match="unsupported dtype"):
        read_header(path)


def test_bf16_scalar_keeps_shape():
    assert float32_to_bf16(np.float32(1.0)).shape == ()
