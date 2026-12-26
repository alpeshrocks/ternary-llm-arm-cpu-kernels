"""Reads MLX 4-bit Qwen2.5 weights from the local Hugging Face cache and ternarizes them.

The result is a post-hoc ternarized matrix, not a trained ternary model: it gives a
realistic spread of magnitudes and zero densities, nothing about model quality.
Only numpy is needed; the safetensors layout is an 8-byte header length, a JSON header
and raw little-endian tensors.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
MLX_MODELS = {
    "qwen2.5-0.5b": "models--mlx-community--Qwen2.5-0.5B-Instruct-4bit",
    "qwen2.5-1.5b": "models--mlx-community--Qwen2.5-1.5B-Instruct-4bit",
}
LINEAR_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_DTYPES: dict[str, np.dtype[Any]] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "U32": np.dtype("<u4"),
    "U8": np.dtype("u1"),
    "I8": np.dtype("i1"),
}


def model_dir(name: str) -> Path | None:
    """Snapshot folder of a cached model, or None when it is not on this machine."""
    folder = HF_HUB / MLX_MODELS[name] / "snapshots"
    if not folder.is_dir():
        return None
    for snap in sorted(folder.iterdir()):
        if (snap / "model.safetensors").exists():
            return snap
    return None


class SafeTensors:
    def __init__(self, path: Path) -> None:
        self.path = path
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header: dict[str, Any] = json.loads(f.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def names(self) -> list[str]:
        return sorted(self.header)

    def raw(self, name: str) -> NDArray[Any]:
        info = self.header[name]
        dtype = _DTYPES[info["dtype"]]
        start, end = info["data_offsets"]
        count = (end - start) // dtype.itemsize
        arr = np.fromfile(self.path, dtype=dtype, count=count, offset=self.base + start)
        return arr.reshape(info["shape"])

    def float32(self, name: str) -> NDArray[np.float32]:
        info = self.header[name]
        arr = self.raw(name)
        if info["dtype"] == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        return arr.astype(np.float32)


def dequantize_mlx(st: SafeTensors, module: str, bits: int, group: int) -> NDArray[np.float32]:
    """MLX affine quantization: w = scale * q + bias per group, codes packed LSB-first in u32."""
    packed = st.raw(module + ".weight")
    scales = st.float32(module + ".scales")
    biases = st.float32(module + ".biases")
    per_word = 32 // bits
    mask = (1 << bits) - 1
    shifts = (np.arange(per_word, dtype=np.uint32) * bits).astype(np.uint32)
    q = (packed[..., None] >> shifts) & np.uint32(mask)
    q = q.reshape(packed.shape[0], packed.shape[1] * per_word).astype(np.float32)
    rows, cols = q.shape
    qg = q.reshape(rows, cols // group, group)
    w = qg * scales[..., None] + biases[..., None]
    return cast(NDArray[np.float32], w.reshape(rows, cols).astype(np.float32))


def absmean_ternarize(
    w: NDArray[np.float32], block: int | None = None
) -> tuple[NDArray[np.int8], NDArray[np.float32]]:
    """BitNet b1.58 rule: gamma = mean |W|, codes = clip(round(W / gamma), -1, 1).

    With `block=None` gamma is one number per tensor, as in BitNet. With a block length,
    gamma is computed per run of `block` weights along each row (a finer variant).
    Returns codes and the gamma for every 256-weight block of every row.
    """
    rows, cols = w.shape
    eps = np.float32(1e-5)
    if block is None:
        gamma = np.full((rows, 1), np.abs(w).mean(dtype=np.float64), dtype=np.float32)
        expand = np.repeat(gamma, cols, axis=1)
    else:
        if cols % block:
            raise ValueError("cols must be a multiple of the block length")
        g = np.abs(w.reshape(rows, cols // block, block)).mean(axis=2, dtype=np.float64)
        gamma = g.astype(np.float32)
        expand = np.repeat(gamma, block, axis=1)
    codes = np.clip(np.rint(w / (expand + eps)), -1, 1).astype(np.int8)
    if cols % 256:
        scales = np.zeros((rows, 0), dtype=np.float32)
    else:
        scales = expand.reshape(rows, cols // 256, 256)[:, :, 0].astype(np.float32)
    return codes, scales


@dataclass(frozen=True)
class TensorStats:
    model: str
    name: str
    kind: str
    rows: int
    cols: int
    rule: str
    zero_density: float
    row_density_min: float
    row_density_max: float
    nnz_per_row: list[int]


def tensor_stats(model: str, name: str, codes: NDArray[np.int8], rule: str) -> TensorStats:
    rows, cols = codes.shape
    nnz = np.count_nonzero(codes, axis=1)
    dens = 1.0 - nnz / cols
    kind = next((s for s in LINEAR_SUFFIXES if name.endswith(s)), "other")
    return TensorStats(
        model=model,
        name=name,
        kind=kind,
        rows=rows,
        cols=cols,
        rule=rule,
        zero_density=float(1.0 - nnz.sum() / codes.size),
        row_density_min=float(dens.min()),
        row_density_max=float(dens.max()),
        nnz_per_row=[int(v) for v in nnz],
    )


def write_matrix(path: Path, codes: NDArray[np.int8], scales: NDArray[np.float32]) -> None:
    """File read by `ternbench gemv --input`: magic, rows, cols, int8 codes, float32 scales."""
    rows, cols = codes.shape
    if cols % 256 or scales.shape != (rows, cols // 256):
        raise ValueError("cols must be a multiple of 256 with one scale per 256-weight block")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"TERN1\0\0\0")
        f.write(struct.pack("<QQ", rows, cols))
        f.write(np.ascontiguousarray(codes, dtype=np.int8).tobytes())
        f.write(np.ascontiguousarray(scales, dtype="<f4").tobytes())


def linear_modules(st: SafeTensors) -> list[str]:
    mods = {n.rsplit(".", 1)[0] for n in st.names() if n.endswith(".scales")}
    return sorted(m for m in mods if m.endswith(LINEAR_SUFFIXES))


def quant_config(snapshot: Path) -> tuple[int, int]:
    cfg = json.loads((snapshot / "config.json").read_text())
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    return int(q.get("bits", 4)), int(q.get("group_size", 64))
