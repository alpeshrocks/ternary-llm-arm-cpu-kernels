"""Shared fixtures. Tests that need the built C++ binaries are marked `toolchain`."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from typing import Any

import pytest

from ternkern.native import BUILD_DIR

HAVE_BINARIES = (BUILD_DIR / "ternbench").exists() and (BUILD_DIR / "test_kernels").exists()
HAVE_CXX = shutil.which("c++") is not None

needs_binaries = pytest.mark.skipif(not HAVE_BINARIES, reason="run `make build` first")
needs_cxx = pytest.mark.skipif(not HAVE_CXX, reason="needs a C++ compiler")


def gemv_rows(
    *,
    shapes: dict[str, tuple[int, int]],
    densities: tuple[float, ...],
    runs: tuple[str, ...] = ("a",),
    rounds: int = 3,
    kernels: tuple[str, ...] = ("tq2_neon", "tq1_neon", "bitcos_neon", "q4_0_neon"),
    threads: tuple[int, ...] = (1, 4),
    modes: tuple[str, ...] = ("hot", "stream"),
    time_ns: Callable[[str, float, int, str, int], float] | None = None,
) -> list[dict[str, Any]]:
    """Synthetic timing rows in the C++ schema, for testing the report only."""
    base = {
        "tq2_neon": 100.0,
        "tq1_neon": 150.0,
        "bitcos_neon": 400.0,
        "q4_0_neon": 160.0,
        "bitcos_neon_gather": 380.0,
        "bitcos_neon_pdeplut": 450.0,
    }
    bpw = {"tq2_neon": 2.0625, "tq1_neon": 1.6875, "q4_0_neon": 4.5}
    out = []
    for shape, (r, c) in shapes.items():
        for d in densities:
            for run in runs:
                for rnd in range(rounds):
                    for k in kernels:
                        for t in threads:
                            for m in modes:
                                ns = (
                                    time_ns(k, d, t, m, rnd)
                                    if time_ns
                                    else base[k] * 1000 / t * (1 + 0.01 * rnd)
                                )
                                b = bpw.get(k, 2.0625 - d)
                                out.append(
                                    {
                                        "kind": "gemv",
                                        "job": f"{run}|{shape}|{d:.2f}",
                                        "run": run,
                                        "shape": shape,
                                        "rows": r,
                                        "cols": c,
                                        "target_density": d,
                                        "zero_density": d,
                                        "kernel": k,
                                        "format": k.split("_")[0],
                                        "threads": t,
                                        "mode": m,
                                        "round": rnd,
                                        "iters": 25,
                                        "median_ns": ns,
                                        "weight_bytes": int(r * c * b / 8),
                                        "loadavg_1m": 12.5,
                                        "hardware": "test",
                                    }
                                )
    return out
