from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_binaries
from ternkern import native, weights


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header, blob, off = {}, b"", 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        blob += data
        off += len(data)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


def bf16(values: np.ndarray) -> bytes:
    return (values.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


def test_reader_and_mlx_dequantize(tmp_path: Path) -> None:
    # One row of 16 weights, 4-bit codes 0..15, two groups of 8 with their own scale and bias.
    codes = np.arange(16, dtype=np.uint32)
    words = [
        int(sum(int(c) << (4 * j) for j, c in enumerate(codes[i * 8 : i * 8 + 8])))
        for i in range(2)
    ]
    packed = np.array([words], dtype="<u4")
    scales = np.array([[0.5, 2.0]], dtype=np.float32)
    biases = np.array([[-1.0, 1.0]], dtype=np.float32)
    path = tmp_path / "m.safetensors"
    write_safetensors(
        path,
        {
            "l.weight": ("U32", [1, 2], packed.tobytes()),
            "l.scales": ("BF16", [1, 2], bf16(scales)),
            "l.biases": ("F16", [1, 2], biases.astype("<f2").tobytes()),
        },
    )
    st = weights.SafeTensors(path)
    assert st.names() == ["l.biases", "l.scales", "l.weight"]
    w = weights.dequantize_mlx(st, "l", bits=4, group=8)
    expect = np.concatenate([codes[:8] * 0.5 - 1.0, codes[8:] * 2.0 + 1.0]).astype(np.float32)
    np.testing.assert_allclose(w[0], expect)


def test_absmean_per_tensor() -> None:
    w = np.array([[0.1, -0.1, 1.0, -1.0, 0.3, 0.0, 2.0, -0.2]], dtype=np.float32)
    codes, scales = weights.absmean_ternarize(w)
    gamma = np.abs(w).mean()
    assert np.array_equal(codes[0], np.clip(np.rint(w[0] / gamma), -1, 1).astype(np.int8))
    assert scales.shape == (1, 0)  # 8 columns: no whole 256 block


def test_absmean_block_scales_and_density() -> None:
    rng = np.random.default_rng(0)
    w = rng.standard_normal((4, 512)).astype(np.float32)
    codes, scales = weights.absmean_ternarize(w, block=256)
    assert scales.shape == (4, 2)
    assert set(np.unique(codes)) <= {-1, 0, 1}
    # A Gaussian has P(|w| < 0.5 * E|w|) = about 0.31.
    assert 0.25 < float((codes == 0).mean()) < 0.37
    st = weights.tensor_stats("m", "model.layers.0.mlp.up_proj", codes, "block256")
    assert st.kind == "mlp.up_proj"
    assert st.row_density_min <= st.zero_density <= st.row_density_max


def test_write_matrix_rejects_bad_scales(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="256"):
        weights.write_matrix(
            tmp_path / "x.tern", np.zeros((2, 256), np.int8), np.zeros((2, 2), np.float32)
        )


@needs_binaries
@pytest.mark.toolchain
def test_cpp_reads_exported_matrix(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    codes = rng.integers(-1, 2, size=(32, 512)).astype(np.int8)
    scales = np.full((32, 2), 0.02, dtype=np.float32)
    path = native.BUILD_DIR / "test_tmp_matrix.tern"
    weights.write_matrix(path, codes, scales)
    try:
        rows = native.run_rows(
            [
                "gemv",
                "--input",
                str(path),
                "--kernels",
                "bitcos_scalar",
                "--threads",
                "1",
                "--modes",
                "hot",
                "--rounds",
                "1",
                "--iters",
                "1",
                "--warmup",
                "0",
            ]
        )
    finally:
        path.unlink()
    assert rows[0]["rows"] == 32
    assert rows[0]["cols"] == 512
    assert rows[0]["zero_density"] == pytest.approx(float((codes == 0).mean()), abs=1e-6)
