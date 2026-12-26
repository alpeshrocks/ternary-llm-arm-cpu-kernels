from __future__ import annotations

import pytest

from conftest import gemv_rows
from ternkern import stats


def test_bootstrap_is_deterministic_and_brackets_the_median() -> None:
    xs = [1.0, 1.1, 0.9, 1.05, 0.95, 1.2, 0.8]
    a = stats.bootstrap_ci(xs, seed=3)
    assert a == stats.bootstrap_ci(xs, seed=3)
    assert a[0] <= stats.median(xs) <= a[1]


def test_single_value_interval() -> None:
    assert stats.bootstrap_ci([2.0]) == (2.0, 2.0)
    with pytest.raises(ValueError, match="nothing"):
        stats.median([])


def test_paired_speedups_pair_within_rounds() -> None:
    rows = gemv_rows(shapes={"s": (256, 256)}, densities=(0.4,), rounds=4)
    xs = stats.paired_speedups(
        rows,
        baseline="tq1_neon",
        candidate="bitcos_neon",
        shape="s",
        density=0.4,
        threads=4,
        mode="stream",
    )
    assert len(xs) == 4
    assert all(x == pytest.approx(150 / 400) for x in xs)
    r = stats.summarize_ratios(xs)
    assert r is not None
    assert r.n == 4
    assert r.lo <= r.median <= r.hi


def test_cell_medians() -> None:
    rows = gemv_rows(shapes={"s": (256, 256)}, densities=(0.4,), rounds=3)
    cell = stats.cell_medians(rows, shape="s", density=0.4, threads=1, mode="hot")
    assert cell["tq2_neon"] == pytest.approx(100_000 * 1.01)
    assert stats.summarize_ratios([]) is None
