"""Exact storage cost of each format, mirrored from the C++ encoders.

The C++ `info` command reports the bytes it really allocates; tests check that these
formulas give the same numbers, so the Python side can price real matrices quickly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

QK = 256
Q40 = 32
TQ2_BLOCK_BYTES = 66
TQ1_BLOCK_BYTES = 54
Q40_BLOCK_BYTES = 18
BITMAP_BYTES = QK // 8
SCALE_BYTES = 2
ROW_OFFSET_BYTES = 4
GUARD_BYTES = 8

FORMATS = ("tq2", "tq1", "bitcos", "q4_0")


@dataclass(frozen=True)
class Cost:
    format: str
    total_bytes: int
    bpw_total: float
    bpw_symbols: float


def _check(rows: int, cols: int) -> None:
    if rows <= 0 or cols <= 0 or cols % QK:
        raise ValueError("rows must be positive and cols a positive multiple of 256")


def tq2_bytes(rows: int, cols: int) -> int:
    _check(rows, cols)
    return rows * (cols // QK) * TQ2_BLOCK_BYTES


def tq1_bytes(rows: int, cols: int) -> int:
    _check(rows, cols)
    return rows * (cols // QK) * TQ1_BLOCK_BYTES


def q4_0_bytes(rows: int, cols: int) -> int:
    _check(rows, cols)
    return rows * (cols // Q40) * Q40_BLOCK_BYTES


def bitcos_bytes(cols: int, nnz_per_row: Sequence[int]) -> int:
    rows = len(nnz_per_row)
    _check(rows, cols)
    nb = cols // QK
    if any(n < 0 or n > cols for n in nnz_per_row):
        raise ValueError("non-zero count per row must lie in [0, cols]")
    body = sum(nb * (SCALE_BYTES + BITMAP_BYTES) + (n + 7) // 8 for n in nnz_per_row)
    return body + GUARD_BYTES + rows * ROW_OFFSET_BYTES


def costs(cols: int, nnz_per_row: Sequence[int]) -> list[Cost]:
    rows = len(nnz_per_row)
    weights = rows * cols
    nnz = sum(nnz_per_row)
    out = []
    for fmt, total, symbols in (
        ("tq2", tq2_bytes(rows, cols), 2 * weights),
        ("tq1", tq1_bytes(rows, cols), weights // QK * 52 * 8),
        ("bitcos", bitcos_bytes(cols, nnz_per_row), weights + nnz),
        ("q4_0", q4_0_bytes(rows, cols), 4 * weights),
    ):
        out.append(Cost(fmt, total, total * 8 / weights, symbols / weights))
    return out


def bitcos_bpw_symbols(zero_density: float) -> float:
    """The paper's headline cost: one presence bit per weight plus one sign bit per non-zero."""
    if not 0.0 <= zero_density <= 1.0:
        raise ValueError("zero density must be in [0, 1]")
    return 2.0 - zero_density


def bitcos_bpw_expected(zero_density: float, cols: int) -> float:
    """Expected total cost per weight with this repository's metadata, for i.i.d. zeros.

    Scales add 16/256 bits, the row offset 32/cols, and rounding each row's signs up to a
    whole byte about 3.5/cols on average. The 8 guard bytes per matrix are ignored here.
    """
    return bitcos_bpw_symbols(zero_density) + 16 / QK + (32 + 3.5) / cols


def break_even_density(cols: int, other_bpw_total: float) -> float:
    """Zero density above which BITCOS stores fewer bytes than a fixed-cost format."""
    return 2.0 + 16 / QK + (32 + 3.5) / cols - other_bpw_total
