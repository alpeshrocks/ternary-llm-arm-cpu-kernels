"""Small statistics helpers: medians, paired speed ratios and bootstrap intervals.

Timing on a shared laptop drifts with whatever else runs, so kernels are compared within
the same round (seconds apart) and only the ratio is summarised across rounds.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

CellKey = tuple[
    str, str, float, int, str
]  # shape, run-independent: (shape, tag, density, threads, mode)


def median(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("median of nothing")
    return float(statistics.median(xs))


def bootstrap_ci(
    xs: Sequence[float],
    stat: Callable[[Sequence[float]], float] = median,
    reps: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval. Deterministic for a given seed."""
    if not xs:
        raise ValueError("interval of nothing")
    if len(xs) == 1:
        return (xs[0], xs[0])
    rng = random.Random(seed)
    n = len(xs)
    boots = sorted(stat([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(reps))
    lo = boots[int((alpha / 2) * reps)]
    hi = boots[min(reps - 1, int((1 - alpha / 2) * reps))]
    return (lo, hi)


@dataclass(frozen=True)
class Ratio:
    n: int
    median: float
    lo: float
    hi: float
    min: float
    max: float


def summarize_ratios(xs: Sequence[float], seed: int = 0) -> Ratio | None:
    if not xs:
        return None
    lo, hi = bootstrap_ci(xs, seed=seed)
    return Ratio(len(xs), median(xs), lo, hi, min(xs), max(xs))


def round_table(rows: Iterable[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, float]]:
    """Group timing rows by (shape, density, threads, mode, run, round) -> kernel -> median ns."""
    out: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    for r in rows:
        key = (
            r["shape"],
            round(float(r["target_density"]), 4),
            int(r["threads"]),
            r["mode"],
            r.get("run", ""),
            int(r["round"]),
        )
        out[key][r["kernel"]] = float(r["median_ns"])
    return out


def paired_speedups(
    rows: Iterable[dict[str, Any]],
    *,
    baseline: str,
    candidate: str,
    shape: str,
    density: float,
    threads: int,
    mode: str,
) -> list[float]:
    """baseline time / candidate time for every round that timed both. Above 1 means the
    candidate is faster."""
    out = []
    for key, kernels in round_table(rows).items():
        if key[:4] != (shape, round(density, 4), threads, mode):
            continue
        if baseline in kernels and candidate in kernels:
            out.append(kernels[baseline] / kernels[candidate])
    return out


def cell_medians(
    rows: Iterable[dict[str, Any]], *, shape: str, density: float, threads: int, mode: str
) -> dict[str, float]:
    """Median over rounds of each kernel's per-round median time, in nanoseconds."""
    per: dict[str, list[float]] = defaultdict(list)
    for key, kernels in round_table(rows).items():
        if key[:4] == (shape, round(density, 4), threads, mode):
            for k, v in kernels.items():
                per[k].append(v)
    return {k: median(v) for k, v in per.items()}
