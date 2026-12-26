from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from conftest import gemv_rows
from ternkern import accounting, report, suites


def accounting_rows() -> list[dict[str, Any]]:
    out = []
    for shape, (r, c) in suites.SHAPES.items():
        for d in (0.30, 0.375, 0.40, 0.50):
            nnz = [round((1 - d) * c)] * r
            for cost in accounting.costs(c, nnz):
                out.append(
                    {
                        "kind": "accounting",
                        "shape": shape,
                        "format": cost.format,
                        "target_density": d,
                        "zero_density": 1 - nnz[0] / c,
                        "bpw_total": cost.bpw_total,
                        "bpw_symbols": cost.bpw_symbols,
                    }
                )
    return out


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def results_dir(tmp_path: Path, complete: bool, colab: bool = False) -> Path:
    res = tmp_path / "results"
    shapes = (
        suites.SHAPES if complete else {"attn_qo_2560x2560": suites.SHAPES["attn_qo_2560x2560"]}
    )
    dens = suites.DENSITIES if complete else suites.DENSITIES[:2]
    write(
        res / "gemv_sweep.jsonl",
        gemv_rows(
            shapes=shapes, densities=dens, runs=("a", "b"), rounds=2, kernels=suites.SIMD_KERNELS
        ),
    )
    write(res / "accounting.jsonl", accounting_rows())
    if complete:
        write(
            res / "bandwidth.jsonl",
            [
                {"threads": t, "gbps": 50.0 + t, "loadavg_1m": 9.0}
                for t in (1, 4, 8)
                for _ in range(3)
            ],
        )
        write(
            res / "instruction_counts.jsonl",
            [
                {
                    "kernel": k,
                    "target": "arm64-neon",
                    "dynamic_per_256": n * 8,
                    "per_32_weights": float(n),
                }
                for k, n in (
                    ("tq2_neon", 7),
                    ("tq1_neon", 13),
                    ("bitcos_neon", 67),
                    ("bitcos_neon_gather", 61),
                )
            ],
        )
    if colab:
        rows = gemv_rows(
            shapes={"ffn_up_6912x2560": (6912, 2560)},
            densities=(0.4,),
            rounds=3,
            kernels=("tq2_avx2", "tq1_avx2", "bitcos_avx2", "q4_0_avx2"),
            threads=(1, 2),
            modes=("stream",),
            time_ns=lambda k, d, t, m, r: {
                "tq2_avx2": 100.0,
                "tq1_avx2": 130.0,
                "bitcos_avx2": 120.0,
                "q4_0_avx2": 150.0,
            }[k],
        )
        rows.append(
            {
                "kind": "checkpoint_density",
                "checkpoint": "microsoft/bitnet-b1.58-2B-4T",
                "tensors": 210,
                "zero_density": 0.4219,
                "invalid_codes": 0,
                "hardware": "colab-cpu",
            }
        )
        write(res / "colab" / "colab_rows.jsonl", rows)
    return res


README_TEXT = "# x\n\nintro\n\n<!-- results:begin -->\nold\n<!-- results:end -->\n\nrest\n"


def run_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: bool) -> str:
    res = results_dir(tmp_path, **kw)
    readme = tmp_path / "README.md"
    readme.write_text(README_TEXT)
    monkeypatch.setattr(report, "ROOFLINE_SVG", tmp_path / "roofline.svg")
    report.write_all(res, readme)
    text = readme.read_text()
    assert text.startswith("# x\n\nintro")
    assert text.rstrip().endswith("rest")
    assert (res / "RESULTS.md").exists()
    return text


def test_complete_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = run_report(tmp_path, monkeypatch, complete=True)
    block = text.split(report.BEGIN)[1].split(report.END)[0]
    speed = block.split("Decode matvec")[1].split("Where BITCOS")[0]
    assert report.NOT_RUN not in speed
    # Fixture BITCOS gather (380) against five-trit (150): ratio 150/380.
    assert f"{150 / 380:.2f}" in speed
    assert "none in 0.30 to 0.60" in block
    assert "67 instructions" not in block  # findings use the leanest variant, 61
    assert "61 instructions per 32 weights" in block
    assert (tmp_path / "roofline.svg").read_text().startswith("<svg")
    assert "Colab" in block
    assert report.NOT_RUN in block.split("### Colab")[1]


def test_partial_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = run_report(tmp_path, monkeypatch, complete=False)
    block = text.split(report.BEGIN)[1].split(report.END)[0]
    speed = block.split("Decode matvec")[1].split("Where BITCOS")[0]
    assert speed.count(report.NOT_RUN) == 7 * 8  # main shape not run at any density
    assert "none so far (2 of 7 densities run)" in block
    assert "Roofline: not yet run" in block
    assert not (tmp_path / "roofline.svg").exists()
    full = (tmp_path / "results" / "RESULTS.md").read_text()
    assert "attn_qo_2560x2560, 4 thread(s), weights from DRAM" in full


def test_colab_rows_fill_their_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = run_report(tmp_path, monkeypatch, complete=True, colab=True)
    colab = text.split("### Colab")[1].split("Conditions:")[0]
    assert "0.4219" in colab
    assert report.NOT_RUN not in colab
    assert f"{130 / 120:.2f}" in colab


def test_empty_results(tmp_path: Path) -> None:
    d = report.load(tmp_path / "nothing")
    block = report.readme_block(d)
    assert "Results: not yet run." in block
    assert report.conditions(d) == "Timing sweep: not yet run."


def test_replace_block_needs_markers() -> None:
    with pytest.raises(ValueError, match="markers"):
        report.replace_block("no markers", "x")
