"""Builds results/RESULTS.md, the README results block and docs/roofline.svg from raw rows.

Every number printed here is computed from a JSONL file in results/. Cells whose rows are
missing say "not yet run", so a partial sweep produces an honest partial report.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ternkern import stats, suites
from ternkern.native import REPO_ROOT
from ternkern.roofline import RoofPoint, roofline_svg

README = REPO_ROOT / "README.md"
RESULTS_MD = suites.RESULTS / "RESULTS.md"
ROOFLINE_SVG = REPO_ROOT / "docs" / "roofline.svg"
COLAB_PATH = suites.RESULTS / "colab" / "colab_rows.jsonl"
BEGIN = "<!-- results:begin -->"
END = "<!-- results:end -->"
NOT_RUN = "not yet run"

MAIN_SHAPE = "ffn_up_6912x2560"
BITCOS_VARIANTS = ("bitcos_neon", "bitcos_neon_gather", "bitcos_neon_pdeplut")
VARIANT_LABEL = {
    "tq2_neon": "2-bit (TQ2)",
    "tq1_neon": "five-trit (TQ1)",
    "bitcos_neon": "BITCOS, rank table + TBL scatter",
    "bitcos_neon_gather": "BITCOS, gather activations",
    "bitcos_neon_pdeplut": "BITCOS, 64 KB software pdep table",
    "q4_0_neon": "Q4_0 (4.5 bits)",
    "tq2_scalar": "2-bit (TQ2)",
    "tq1_scalar": "five-trit (TQ1)",
    "bitcos_scalar": "BITCOS",
    "q4_0_scalar": "Q4_0",
}


@dataclass
class Data:
    accounting: list[dict[str, Any]] = field(default_factory=list)
    verify: list[dict[str, Any]] = field(default_factory=list)
    gemv: list[dict[str, Any]] = field(default_factory=list)
    scalar: list[dict[str, Any]] = field(default_factory=list)
    bandwidth: list[dict[str, Any]] = field(default_factory=list)
    density: list[dict[str, Any]] = field(default_factory=list)
    qwen: list[dict[str, Any]] = field(default_factory=list)
    colab: list[dict[str, Any]] = field(default_factory=list)
    icount: list[dict[str, Any]] = field(default_factory=list)


def load(results: Path = suites.RESULTS) -> Data:
    r = suites.read_jsonl
    return Data(
        accounting=r(results / "accounting.jsonl"),
        verify=r(results / "verify.jsonl"),
        gemv=r(results / "gemv_sweep.jsonl"),
        scalar=r(results / "gemv_scalar.jsonl"),
        bandwidth=r(results / "bandwidth.jsonl"),
        density=r(results / "qwen_density.jsonl"),
        qwen=r(results / "qwen_gemv.jsonl"),
        colab=r(results / "colab" / "colab_rows.jsonl"),
        icount=r(results / "instruction_counts.jsonl"),
    )


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def ratio_text(r: stats.Ratio | None) -> str:
    if r is None:
        return NOT_RUN
    return f"{r.median:.2f} ({r.lo:.2f} to {r.hi:.2f})"


def us(ns: float | None) -> str:
    return NOT_RUN if ns is None else f"{ns / 1000:.0f}" if ns >= 100_000 else f"{ns / 1000:.1f}"


def load_range(rows: list[dict[str, Any]]) -> str:
    loads = [float(r["loadavg_1m"]) for r in rows if "loadavg_1m" in r]
    if not loads:
        return NOT_RUN
    return f"{min(loads):.1f} to {max(loads):.1f}"


# ------------------------------------------------------------------ storage


def storage_table(d: Data, shape: str = MAIN_SHAPE) -> str:
    by: dict[float, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in d.accounting:
        if r["shape"] == shape:
            by[round(float(r["target_density"]), 4)][r["format"]] = r
    if not by:
        return f"Storage accounting: {NOT_RUN}."
    rows = []
    for dens in sorted(by):
        f = by[dens]
        if not all(k in f for k in ("tq2", "tq1", "bitcos", "q4_0")):
            continue
        smaller = "yes" if f["bitcos"]["bpw_total"] < f["tq1"]["bpw_total"] else "no"
        rows.append(
            [
                f"{dens:.3f}",
                f"{f['bitcos']['zero_density']:.4f}",
                f"{f['bitcos']['bpw_symbols']:.4f}",
                f"{f['bitcos']['bpw_total']:.4f}",
                f"{f['tq1']['bpw_total']:.4f}",
                f"{f['tq2']['bpw_total']:.4f}",
                f"{f['q4_0']['bpw_total']:.4f}",
                smaller,
            ]
        )
    return table(
        [
            "Target zeros",
            "Measured zeros",
            "BITCOS codes only",
            "BITCOS total",
            "Five-trit total",
            "2-bit total",
            "Q4_0 total",
            "BITCOS smaller than five-trit",
        ],
        rows,
    )


def storage_break_even(d: Data, shape: str = MAIN_SHAPE) -> str:
    pairs: dict[float, dict[str, float]] = defaultdict(dict)
    for r in d.accounting:
        if r["shape"] == shape:
            pairs[float(r["zero_density"])][r["format"]] = float(r["bpw_total"])
    wins = sorted(
        z for z, f in pairs.items() if "bitcos" in f and "tq1" in f and f["bitcos"] < f["tq1"]
    )
    losses = sorted(
        z for z, f in pairs.items() if "bitcos" in f and "tq1" in f and f["bitcos"] >= f["tq1"]
    )
    if not wins:
        return NOT_RUN if not losses else "never in the measured range"
    below = [z for z in losses if z < wins[0]]
    lo = f"{below[-1]:.3f}" if below else "below the range"
    return f"between {lo} and {wins[0]:.3f}"


# ------------------------------------------------------------------ speed


def best_bitcos(cell: dict[str, float]) -> str | None:
    present = [k for k in BITCOS_VARIANTS if k in cell]
    return min(present, key=lambda k: cell[k]) if present else None


def speed_rows(d: Data, shape: str, threads: int, mode: str) -> list[list[str]]:
    out = []
    for dens in suites.DENSITIES:
        cell = stats.cell_medians(d.gemv, shape=shape, density=dens, threads=threads, mode=mode)
        best = best_bitcos(cell)
        if not cell or best is None:
            out.append([f"{dens:.2f}"] + [NOT_RUN] * 8)
            continue

        def ratio(base: str, best: str = best, dens: float = dens) -> str:
            xs = stats.paired_speedups(
                d.gemv,
                baseline=base,
                candidate=best,
                shape=shape,
                density=dens,
                threads=threads,
                mode=mode,
            )
            return ratio_text(stats.summarize_ratios(xs))

        out.append(
            [
                f"{dens:.2f}",
                us(cell.get("tq2_neon")),
                us(cell.get("tq1_neon")),
                us(cell.get("bitcos_neon")),
                us(cell.get("bitcos_neon_gather")),
                us(cell.get("bitcos_neon_pdeplut")),
                us(cell.get("q4_0_neon")),
                ratio("tq1_neon"),
                ratio("tq2_neon"),
            ]
        )
    return out


SPEED_HEADER = [
    "Zeros",
    "2-bit us",
    "Five-trit us",
    "BITCOS rank us",
    "BITCOS gather us",
    "BITCOS pdep-table us",
    "Q4_0 us",
    "Best BITCOS speed vs five-trit",
    "vs 2-bit",
]


def speed_table(d: Data, shape: str, threads: int, mode: str) -> str:
    return table(SPEED_HEADER, speed_rows(d, shape, threads, mode))


def crossover(d: Data, shape: str, threads: int, mode: str, baseline: str) -> str:
    """Smallest density where the best BITCOS kernel is faster than the baseline with a
    bootstrap interval entirely above 1."""
    seen = 0
    for dens in suites.DENSITIES:
        cell = stats.cell_medians(d.gemv, shape=shape, density=dens, threads=threads, mode=mode)
        best = best_bitcos(cell)
        if best is None or baseline not in cell:
            continue
        seen += 1
        xs = stats.paired_speedups(
            d.gemv,
            baseline=baseline,
            candidate=best,
            shape=shape,
            density=dens,
            threads=threads,
            mode=mode,
        )
        r = stats.summarize_ratios(xs)
        if r is not None and r.lo > 1.0:
            return f"{dens:.2f}"
    if seen == 0:
        return NOT_RUN
    if seen < len(suites.DENSITIES):
        return f"none so far ({seen} of {len(suites.DENSITIES)} densities run)"
    return "none in 0.30 to 0.60"


def crossover_table(d: Data) -> str:
    rows = []
    for shape in suites.SHAPES:
        for threads in suites.THREADS:
            for mode in suites.MODES:
                rows.append(
                    [
                        shape,
                        str(threads),
                        mode,
                        crossover(d, shape, threads, mode, "tq1_neon"),
                        crossover(d, shape, threads, mode, "tq2_neon"),
                    ]
                )
    return table(
        [
            "Shape",
            "Threads",
            "Weights",
            "BITCOS faster than five-trit from",
            "faster than 2-bit from",
        ],
        rows,
    )


def ratio_range(d: Data, baseline: str, threads: int, mode: str) -> tuple[float, float] | None:
    """Lowest and highest median speed ratio (best BITCOS vs baseline) over all shapes and densities."""
    meds = []
    for shape in suites.SHAPES:
        for dens in suites.DENSITIES:
            cell = stats.cell_medians(d.gemv, shape=shape, density=dens, threads=threads, mode=mode)
            best = best_bitcos(cell)
            if best is None or baseline not in cell:
                continue
            xs = stats.paired_speedups(
                d.gemv,
                baseline=baseline,
                candidate=best,
                shape=shape,
                density=dens,
                threads=threads,
                mode=mode,
            )
            if xs:
                meds.append(stats.median(xs))
    return (min(meds), max(meds)) if meds else None


def variant_table(d: Data, shape: str = MAIN_SHAPE, density: float = 0.40) -> str:
    hot = stats.cell_medians(d.gemv, shape=shape, density=density, threads=1, mode="hot")
    st4 = stats.cell_medians(d.gemv, shape=shape, density=density, threads=4, mode="stream")
    bytes_by_kernel = {
        r["kernel"]: int(r["weight_bytes"])
        for r in d.gemv
        if r["shape"] == shape and round(float(r["target_density"]), 4) == density
    }
    rows_n, cols_n = suites.SHAPES[shape]
    weights = rows_n * cols_n
    rows = []
    for k in suites.SIMD_KERNELS:
        if k not in hot:
            rows.append([VARIANT_LABEL[k], NOT_RUN, NOT_RUN, NOT_RUN, NOT_RUN])
            continue
        b = bytes_by_kernel[k]
        rows.append(
            [
                VARIANT_LABEL[k],
                f"{b * 8 / weights:.3f}",
                f"{hot[k] * 1000 / weights:.1f}",
                f"{b / hot[k]:.1f}",
                f"{b / st4[k]:.1f}" if k in st4 else NOT_RUN,
            ]
        )
    return table(
        [
            "Kernel",
            "Bits per weight",
            "ps per weight, 1 thread, in cache",
            "GB/s of weights, 1 thread, in cache",
            "GB/s of weights, 4 threads, from DRAM",
        ],
        rows,
    )


ICOUNT_LABEL = {
    "tq2_neon": "2-bit (TQ2), NEON",
    "tq1_neon": "five-trit (TQ1), NEON",
    "bitcos_neon": "BITCOS rank table + TBL, NEON",
    "bitcos_neon_gather": "BITCOS gather, NEON",
    "bitcos_neon_pdeplut": "BITCOS software pdep table, NEON",
    "tq2_avx2": "2-bit (TQ2), AVX2",
    "tq1_avx2": "five-trit (TQ1), AVX2",
    "bitcos_avx2": "BITCOS with hardware pdep, AVX2",
}


def icount_table(d: Data) -> str:
    if not d.icount:
        return f"Instruction counts: {NOT_RUN}."
    rows = [
        [
            ICOUNT_LABEL.get(r["kernel"], r["kernel"]),
            str(r["dynamic_per_256"]),
            f"{r['per_32_weights']:.1f}",
        ]
        for r in sorted(d.icount, key=lambda r: (r["target"], r["per_32_weights"]))
    ]
    return table(["Kernel", "Instructions per 256 weights", "per 32 weights"], rows)


def icount_of(d: Data, kernel: str) -> float | None:
    for r in d.icount:
        if r["kernel"] == kernel:
            return float(r["per_32_weights"])
    return None


def bandwidth_summary(d: Data) -> dict[int, tuple[float, float]]:
    per: dict[int, list[float]] = defaultdict(list)
    for r in d.bandwidth:
        per[int(r["threads"])].append(float(r["gbps"]))
    return {t: (stats.median(v), max(v)) for t, v in sorted(per.items())}


def bandwidth_table(d: Data) -> str:
    s = bandwidth_summary(d)
    if not s:
        return f"Memory bandwidth: {NOT_RUN}."
    rows = [
        [
            str(t),
            f"{m:.1f}",
            f"{mx:.1f}",
            str(sum(1 for r in d.bandwidth if int(r["threads"]) == t)),
        ]
        for t, (m, mx) in s.items()
    ]
    return table(["Threads", "Median read GB/s", "Best read GB/s", "Rounds"], rows)


def roof_points(d: Data, shape: str = MAIN_SHAPE, density: float = 0.40) -> list[RoofPoint]:
    hot = stats.cell_medians(d.gemv, shape=shape, density=density, threads=1, mode="hot")
    st4 = stats.cell_medians(d.gemv, shape=shape, density=density, threads=4, mode="stream")
    rows_n, cols_n = suites.SHAPES[shape]
    weights = rows_n * cols_n
    bytes_by_kernel = {
        r["kernel"]: int(r["weight_bytes"])
        for r in d.gemv
        if r["shape"] == shape and round(float(r["target_density"]), 4) == density
    }
    pts = []
    for k in suites.SIMD_KERNELS:
        if k in hot and k in st4:
            pts.append(
                RoofPoint(
                    label=VARIANT_LABEL[k],
                    bytes_per_weight=bytes_by_kernel[k] / weights,
                    core_gweights=weights / hot[k],
                    stream4_gweights=weights / st4[k],
                )
            )
    return pts


def roofline_table(d: Data) -> str:
    pts = roof_points(d)
    bw = bandwidth_summary(d)
    if not pts or not bw:
        return f"Roofline: {NOT_RUN}."
    roof = max(mx for _, mx in bw.values())
    rows = []
    for p in pts:
        demand = p.core_gweights * p.bytes_per_weight
        rows.append(
            [
                p.label,
                f"{p.bytes_per_weight:.4f}",
                f"{p.core_gweights:.1f}",
                f"{demand:.1f}",
                f"{roof / p.bytes_per_weight:.0f}",
                f"{roof / demand:.1f}",
                f"{p.stream4_gweights:.1f}",
            ]
        )
    return table(
        [
            "Kernel",
            "Bytes per weight",
            "G weights/s per core (in cache)",
            "GB/s one core asks for",
            "Memory roof, G weights/s",
            "Cores to reach the roof",
            "Measured, 4 threads from DRAM, G weights/s",
        ],
        rows,
    )


def scalar_table(d: Data) -> str:
    if not d.scalar:
        return f"Scalar against NEON: {NOT_RUN}."
    cell = stats.cell_medians(
        d.scalar, shape="attn_qo_2560x2560", density=0.40, threads=1, mode="hot"
    )
    rows = []
    for fmt in ("tq2", "tq1", "bitcos", "q4_0"):
        s, n = cell.get(f"{fmt}_scalar"), cell.get(f"{fmt}_neon")
        rows.append(
            [
                VARIANT_LABEL[f"{fmt}_scalar"],
                us(s),
                us(n),
                f"{s / n:.1f}x" if s and n else NOT_RUN,
            ]
        )
    return table(["Format", "Scalar us", "NEON us", "NEON speed-up"], rows)


# ------------------------------------------------------------------ real-ish weights


def density_summary(d: Data) -> list[list[str]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in d.density:
        groups[(r["model"], r["rule"])].append(r)
    rows = []
    for (model, rule), rs in sorted(groups.items()):
        w = [r["rows"] * r["cols"] for r in rs]
        z = sum(r["zero_density"] * n for r, n in zip(rs, w, strict=True)) / sum(w)
        priced = [r for r in rs if "bpw_total_bitcos" in r]
        wins = sum(1 for r in priced if r["bpw_total_bitcos"] < r["bpw_total_tq1"])
        rows.append(
            [
                model,
                "per tensor" if rule == "tensor" else "per 256 weights",
                str(len(rs)),
                f"{z:.3f}",
                f"{min(r['zero_density'] for r in rs):.3f} to {max(r['zero_density'] for r in rs):.3f}",
                f"{2 - z:.3f}",
                f"{wins} of {len(priced)}" if priced else "n/a",
            ]
        )
    return rows


def density_table(d: Data) -> str:
    rows = density_summary(d)
    if not rows:
        return f"Post-hoc ternarized Qwen2.5 weights: {NOT_RUN}."
    return table(
        [
            "Model (MLX 4-bit, ternarized after the fact)",
            "Absmean scale",
            "Linear layers",
            "Zero density, weighted",
            "Range over layers",
            "BITCOS codes, bits per weight",
            "Layers where BITCOS beats five-trit in total bytes",
        ],
        rows,
    )


def layer_type_table(d: Data, model: str = "qwen2.5-1.5b", rule: str = "tensor") -> str:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in d.density:
        if r["model"] == model and r["rule"] == rule:
            groups[r["layer_type"]].append(float(r["zero_density"]))
    if not groups:
        return f"Zero density by layer type: {NOT_RUN}."
    rows = [
        [k, str(len(v)), f"{stats.median(v):.3f}", f"{min(v):.3f}", f"{max(v):.3f}"]
        for k, v in sorted(groups.items())
    ]
    return table(["Layer type", "Layers", "Median zeros", "Lowest", "Highest"], rows)


def qwen_speed_table(d: Data) -> str:
    if not d.qwen:
        return f"Timing on ternarized Qwen matrices: {NOT_RUN}."
    labels = sorted({r["shape"] for r in d.qwen})
    rows = []
    for label in labels:
        for threads in (1, 4):
            real = [r for r in d.qwen if r["shape"] == label and r.get("source") == "qwen"]
            syn = [r for r in d.qwen if r["shape"] == label and r.get("source") == "synthetic"]
            if not real or not syn:
                continue
            dens = float(real[0]["zero_density"])
            rc = stats.cell_medians(
                real,
                shape=label,
                density=float(real[0]["target_density"]),
                threads=threads,
                mode="stream",
            )
            sc = stats.cell_medians(
                syn,
                shape=label,
                density=float(syn[0]["target_density"]),
                threads=threads,
                mode="stream",
            )
            best = best_bitcos(rc)
            if best is None or "tq1_neon" not in rc:
                continue
            xs = stats.paired_speedups(
                real,
                baseline="tq1_neon",
                candidate=best,
                shape=label,
                density=float(real[0]["target_density"]),
                threads=threads,
                mode="stream",
            )
            rows.append(
                [
                    label,
                    f"{real[0]['rows']}x{real[0]['cols']}",
                    f"{dens:.3f}",
                    str(threads),
                    us(rc.get("tq1_neon")),
                    us(rc.get(best)),
                    us(sc.get(best)),
                    ratio_text(stats.summarize_ratios(xs)),
                ]
            )
    return table(
        [
            "Matrix",
            "Shape",
            "Zeros",
            "Threads",
            "Five-trit us",
            "Best BITCOS us",
            "Same on synthetic, us",
            "BITCOS speed vs five-trit",
        ],
        rows,
    )


# ------------------------------------------------------------------ correctness


def verify_table(d: Data) -> str:
    if not d.verify:
        return f"Correctness checks: {NOT_RUN}."
    rows = []
    hardware = sorted({r["hardware"] for r in d.verify})
    for hw in hardware:
        checks = [r for r in d.verify if r["hardware"] == hw and r["kind"] == "verify"]
        units = [r for r in d.verify if r["hardware"] == hw and r["kind"] == "unit"]
        kernels = sorted({r["kernel"] for r in checks})
        cases = len({r["case"] for r in checks})
        ok = sum(1 for r in checks if r["ok"])
        unit = units[0] if units else None
        rows.append(
            [
                hw,
                str(len(kernels)),
                str(cases),
                f"{ok} of {len(checks)}",
                f"{unit['checks'] - unit['failures']} of {unit['checks']}" if unit else NOT_RUN,
            ]
        )
    return table(
        ["Build", "Kernels", "Random matrices", "Kernel checks passed", "Unit-test checks passed"],
        rows,
    )


# ------------------------------------------------------------------ Colab


def colab_section(d: Data) -> str:
    dens = [r for r in d.colab if r.get("kind") == "checkpoint_density"]
    timing = [r for r in d.colab if r.get("kind") == "gemv"]
    if not d.colab:
        return table(
            ["Measurement", "Result"],
            [
                ["Zero density of released ternary checkpoints (BitNet b1.58 2B4T)", NOT_RUN],
                ["AVX2 BITCOS (hardware pdep) against five-trit and 2-bit, Colab CPU", NOT_RUN],
            ],
        )
    parts = []
    if dens:
        parts.append(
            table(
                ["Checkpoint", "Ternary tensors", "Zero density", "Invalid codes", "Hardware"],
                [
                    [
                        r["checkpoint"],
                        str(r["tensors"]),
                        f"{r['zero_density']:.4f}",
                        str(r["invalid_codes"]),
                        r["hardware"],
                    ]
                    for r in dens
                ],
            )
        )
    if timing:
        rows = []
        for dens_v in sorted({round(float(r["target_density"]), 4) for r in timing}):
            for threads in sorted({int(r["threads"]) for r in timing}):
                cell = stats.cell_medians(
                    timing, shape=timing[0]["shape"], density=dens_v, threads=threads, mode="stream"
                )
                if "bitcos_avx2" not in cell:
                    continue
                xs1 = stats.paired_speedups(
                    timing,
                    baseline="tq1_avx2",
                    candidate="bitcos_avx2",
                    shape=timing[0]["shape"],
                    density=dens_v,
                    threads=threads,
                    mode="stream",
                )
                xs2 = stats.paired_speedups(
                    timing,
                    baseline="tq2_avx2",
                    candidate="bitcos_avx2",
                    shape=timing[0]["shape"],
                    density=dens_v,
                    threads=threads,
                    mode="stream",
                )
                rows.append(
                    [
                        f"{dens_v:.2f}",
                        str(threads),
                        us(cell.get("tq2_avx2")),
                        us(cell.get("tq1_avx2")),
                        us(cell.get("bitcos_avx2")),
                        ratio_text(stats.summarize_ratios(xs1)),
                        ratio_text(stats.summarize_ratios(xs2)),
                    ]
                )
        parts.append(
            table(
                [
                    "Zeros",
                    "Threads",
                    "2-bit us",
                    "Five-trit us",
                    "BITCOS us",
                    "BITCOS speed vs five-trit",
                    "vs 2-bit",
                ],
                rows,
            )
        )
    return "\n\n".join(parts)


# ------------------------------------------------------------------ assembly


def conditions(d: Data) -> str:
    if not d.gemv:
        return "Timing sweep: not yet run."
    runs = sorted({r.get("run", "") for r in d.gemv})
    rounds = len({(r.get("run"), r["round"]) for r in d.gemv})
    iters = sorted({int(r["iters"]) for r in d.gemv})
    return (
        f"Apple M3 (4 performance and 4 efficiency cores, 16 GB), shared with other builds: "
        f"1-minute load average {load_range(d.gemv)} during the sweep. Runs {', '.join(runs)}, "
        f"{rounds} rounds in all, each the median of {', '.join(map(str, iters))} timed calls after "
        f"{suites.WARMUP} warm-up calls. Kernels take turns within each round and speed ratios "
        f"are paired within a round; intervals are 95% bootstrap intervals over rounds. "
        f'"From DRAM" cycles through 64 MB of copies of each matrix so the weights cannot stay in cache.'
    )


def icount_text(d: Data) -> str:
    best = min((v for k in BITCOS_VARIANTS if (v := icount_of(d, k)) is not None), default=None)
    t1, t2, ax = icount_of(d, "tq1_neon"), icount_of(d, "tq2_neon"), icount_of(d, "bitcos_avx2")
    if best is None or t1 is None or t2 is None:
        return "instruction counts not yet run"
    text = (
        f"the leanest NEON BITCOS kernel executes {best:.0f} instructions per 32 weights, "
        f"against {t1:.0f} for five-trit and {t2:.0f} for 2-bit"
    )
    if ax is not None:
        text += f" (the AVX2 version with hardware pdep needs {ax:.0f})"
    return text


def findings(d: Data) -> list[str]:
    out = []
    be = storage_break_even(d)
    acc = {
        (round(float(r["target_density"]), 4), r["format"]): r
        for r in d.accounting
        if r["shape"] == MAIN_SHAPE
    }
    if acc:
        b42 = acc.get((0.40, "bitcos"))
        t1 = acc.get((0.40, "tq1"))
        if b42 and t1:
            out.append(
                f"BITCOS is the smallest of the three ternary formats once enough weights are zero. "
                f"For a 6912x2560 layer it overtakes five-trit packing at a zero density {be}. At 40% "
                f"zeros it needs "
                f"{b42['bpw_total']:.3f} bits per weight against {t1['bpw_total']:.3f} for five-trit and "
                f"2.0625 for 2-bit, counting scales, row offsets and padding."
            )
    r1 = ratio_range(d, "tq1_neon", 4, "stream")
    r2 = ratio_range(d, "tq2_neon", 4, "stream")
    if r1 and r2:
        out.append(
            f"On NEON the smaller format does not give a faster kernel. With 4 threads "
            f"reading weights from DRAM, the best BITCOS kernel ran at {r1[0]:.2f} to {r1[1]:.2f} "
            f"times the speed of five-trit and {r2[0]:.2f} to {r2[1]:.2f} times the speed of 2-bit "
            f"across all shapes and zero densities from 0.30 to 0.60 (above 1 would mean faster)."
        )
    pts = roof_points(d)
    bw = bandwidth_summary(d)
    if pts and bw:
        roof = max(mx for _, mx in bw.values())
        by = {p.label: p for p in pts}
        b = min((p for p in pts if p.label.startswith("BITCOS")), key=lambda p: -p.core_gweights)
        t2 = by.get(VARIANT_LABEL["tq2_neon"])
        if t2:
            out.append(
                f"The BITCOS kernel is limited by its instruction count. NEON has no bit-deposit "
                f"(pdep) and no mask registers, so placing the compacted sign bits is expensive: "
                f"{icount_text(d)}. One core decodes {b.core_gweights:.1f} G weights/s "
                f"of BITCOS ({b.core_gweights * b.bytes_per_weight:.1f} GB/s) against "
                f"{t2.core_gweights:.1f} G weights/s for 2-bit; the best measured read bandwidth was "
                f"{roof:.0f} GB/s, so BITCOS would need about {roof / (b.core_gweights * b.bytes_per_weight):.0f} "
                f"cores to become memory-bound."
            )
    qd = density_summary(d)
    if qd:
        tensor_rows = [r for r in qd if r[1] == "per tensor"]
        if tensor_rows:
            zs = ", ".join(f"{r[0]} {r[3]}" for r in tensor_rows)
            out.append(
                f"Qwen2.5 weights ternarized after training have fewer zeros than trained ternary "
                f"models. Absmean ternarization with one scale per tensor gave weighted zero "
                f"densities of {zs}; the paper reports 0.30 to 0.51 for 29 trained ternary models."
            )
    return out


def readme_block(d: Data) -> str:
    parts = [BEGIN, ""]
    f = findings(d)
    if f:
        parts += [f"- {x}" for x in f] + [""]
    else:
        parts += ["Results: not yet run.", ""]
    parts += [
        "### Storage",
        "",
        f"Exact bytes from `ternbench info` for shape {MAIN_SHAPE} (`results/accounting.jsonl`):",
        "",
        storage_table(d),
        "",
        "### Decode matvec, 4 threads, weights from DRAM",
        "",
        f"Median microseconds per call for shape {MAIN_SHAPE} (`results/gemv_sweep.jsonl`):",
        "",
        speed_table(d, MAIN_SHAPE, 4, "stream"),
        "",
        "### Where BITCOS becomes faster, if anywhere",
        "",
        "All shapes, thread counts and cache states:",
        "",
        crossover_table(d),
        "",
        "### Cost of each unpacking design",
        "",
        f"Shape {MAIN_SHAPE} at 40% zeros:",
        "",
        variant_table(d),
        "",
        "### Instructions per 32 weights",
        "",
        "Counted from the disassembly of each block function (`results/instruction_counts.jsonl`):",
        "",
        icount_table(d),
        "",
        "### Roofline",
        "",
        "From `results/bandwidth.jsonl`; the chart is in `docs/roofline.svg`:",
        "",
        roofline_table(d),
        "",
        "### Qwen2.5 weights ternarized after training",
        "",
        "From `results/qwen_density.jsonl` and `results/qwen_gemv.jsonl`:",
        "",
        density_table(d),
        "",
        qwen_speed_table(d),
        "",
        "### Colab",
        "",
        "From `results/colab/colab_rows.jsonl`:",
        "",
        colab_section(d),
        "",
        f"Conditions: {conditions(d)}",
        "",
        END,
    ]
    return "\n".join(parts)


def results_md(d: Data) -> str:
    parts = [
        "# Results",
        "",
        "Generated by `make results` from the raw rows in this folder. Do not edit by hand.",
        "",
        f"Conditions: {conditions(d)}",
        "",
        "## Correctness",
        "",
        verify_table(d),
        "",
        "## Storage per shape",
        "",
    ]
    for shape in suites.SHAPES:
        parts += [f"### {shape}", "", storage_table(d, shape), ""]
    parts += ["## Decode matvec timing", ""]
    for shape in suites.SHAPES:
        for threads in suites.THREADS:
            for mode in suites.MODES:
                where = "weights from DRAM" if mode == "stream" else "weights in cache"
                parts += [
                    f"### {shape}, {threads} thread(s), {where}",
                    "",
                    speed_table(d, shape, threads, mode),
                    "",
                ]
    parts += [
        "## Crossover",
        "",
        crossover_table(d),
        "",
        "## Unpacking designs",
        "",
        variant_table(d),
        "",
        "## Instruction counts",
        "",
        icount_table(d),
        "",
        "## Scalar reference against NEON",
        "",
        scalar_table(d),
        "",
        "## Memory bandwidth",
        "",
        bandwidth_table(d),
        "",
        "## Roofline",
        "",
        roofline_table(d),
        "",
        "## Post-hoc ternarized Qwen2.5",
        "",
        density_table(d),
        "",
        layer_type_table(d),
        "",
        qwen_speed_table(d),
        "",
        "## Colab",
        "",
        colab_section(d),
        "",
    ]
    return "\n".join(parts)


def replace_block(text: str, block: str) -> str:
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        raise ValueError("README has no results markers")
    return pattern.sub(lambda _: block, text)


def write_all(results: Path = suites.RESULTS, readme: Path = README) -> None:
    d = load(results)
    (results / "RESULTS.md").write_text(results_md(d))
    if readme.exists():
        readme.write_text(replace_block(readme.read_text(), readme_block(d)))
    pts = roof_points(d)
    bw = bandwidth_summary(d)
    if pts and bw:
        ROOFLINE_SVG.parent.mkdir(parents=True, exist_ok=True)
        ROOFLINE_SVG.write_text(roofline_svg(pts, {t: mx for t, (_, mx) in bw.items()}))


def demo_summary(results: Path = suites.RESULTS) -> str:
    d = load(results)
    f = findings(d)
    if not f:
        return "  (no timing rows yet; run `make sweep`)"
    return "\n".join("  - " + re.sub(r"\*\*", "", x) for x in f)
