from __future__ import annotations

import pytest

from conftest import needs_binaries
from ternkern import accounting, native


def test_fixed_formats() -> None:
    assert accounting.tq2_bytes(10, 512) == 10 * 2 * 66
    assert accounting.tq1_bytes(10, 512) == 10 * 2 * 54
    assert accounting.q4_0_bytes(10, 512) == 10 * 16 * 18


def test_bitcos_bytes_counts_every_part() -> None:
    # 2 rows of 256: scales 2, bitmap 32 each; signs ceil(nnz/8); 8 guard; 4 per row offset.
    assert accounting.bitcos_bytes(256, [0, 9]) == 2 * 34 + 0 + 2 + 8 + 8


def test_costs_match_symbol_rule() -> None:
    nnz = [154] * 4  # 256 - 154 = 102 zeros per row
    c = {x.format: x for x in accounting.costs(256, nnz)}
    z = 102 / 256
    assert c["bitcos"].bpw_symbols == pytest.approx(2 - z)
    assert c["tq1"].bpw_symbols == pytest.approx(1.625)
    assert c["tq2"].bpw_total == pytest.approx(2.0625)
    assert c["q4_0"].bpw_total == pytest.approx(4.5)


def test_break_even_near_paper_value() -> None:
    # Codes alone break even with five-trit at 2 - z = 1.625, z = 0.375; metadata moves it up.
    be = accounting.break_even_density(2560, 1.6875)
    assert 0.375 < be < 0.40
    assert accounting.bitcos_bpw_expected(be, 2560) == pytest.approx(1.6875)


@pytest.mark.parametrize("bad", [(0, 256), (4, 100)])
def test_shape_checks(bad: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="multiple of 256"):
        accounting.tq2_bytes(*bad)


def test_density_range() -> None:
    with pytest.raises(ValueError, match="zero density"):
        accounting.bitcos_bpw_symbols(1.5)


@needs_binaries
@pytest.mark.toolchain
@pytest.mark.parametrize("density", [0.0, 0.3, 0.6, 1.0])
def test_python_formulas_match_cpp_bytes(density: float) -> None:
    rows = native.run_rows(["info", "--rows", "37", "--cols", "768", "--density", str(density)])
    by = {r["format"]: r for r in rows}
    assert by["tq2"]["total_bytes"] == accounting.tq2_bytes(37, 768)
    assert by["tq1"]["total_bytes"] == accounting.tq1_bytes(37, 768)
    assert by["q4_0"]["total_bytes"] == accounting.q4_0_bytes(37, 768)
    nnz_total = round((1 - by["bitcos"]["zero_density"]) * 37 * 768)
    assert by["bitcos"]["symbol_bits"] == 37 * 768 + nnz_total
    scales_and_index = by["bitcos"]["scale_bytes"] + by["bitcos"]["index_bytes"]
    assert scales_and_index == 37 * 3 * 2 + 37 * 4
