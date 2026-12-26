"""Command line entry point: `uv run ternkern <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from typing import Any

from ternkern import native, suites

ACCOUNTING_PATH = suites.RESULTS / "accounting.jsonl"
VERIFY_PATH = suites.RESULTS / "verify.jsonl"
ACCOUNTING_DENSITIES = (0.30, 0.35, 0.375, 0.40, 0.45, 0.50, 0.55, 0.60)


def cmd_accounting() -> int:
    """Exact bytes of every format at each zero density and shape (fast, no timing)."""
    rows: list[dict[str, Any]] = []
    for shape, (r, c) in suites.SHAPES.items():
        for i, d in enumerate(ACCOUNTING_DENSITIES):
            out = native.run_rows(
                ["info", "--rows", str(r), "--cols", str(c), "--density", str(d), "--seed", str(i)]
            )
            rows += [{"kind": "accounting", "shape": shape, **o} for o in out]
    ACCOUNTING_PATH.unlink(missing_ok=True)
    suites.append_rows(ACCOUNTING_PATH, rows)
    print(f"wrote {len(rows)} rows to {ACCOUNTING_PATH.relative_to(native.REPO_ROOT)}")
    return 0


def _unit(binary: str, hardware: str, prefix: list[str]) -> dict[str, Any]:
    path = native.BUILD_DIR / binary
    proc = subprocess.run([*prefix, str(path)], capture_output=True, text=True, check=False)
    rows = native.parse_rows(proc.stdout)
    summary = rows[-1] if rows else {"checks": 0, "failures": -1}
    return {
        "kind": "unit",
        "binary": binary,
        "hardware": hardware,
        "exit": proc.returncode,
        **summary,
    }


def cmd_verify(cases: int) -> int:
    """Every SIMD kernel against its scalar reference on random shapes and densities."""
    rows: list[dict[str, Any]] = []
    targets: list[tuple[str, str, str, list[str]]] = [
        ("ternbench", "test_kernels", suites.HARDWARE, [])
    ]
    if (native.BUILD_DIR / "ternbench_x86").exists():
        targets.append(("ternbench_x86", "test_kernels_x86", "x86_64-avx2-rosetta2", []))
    failed = 0
    for bench, unit, hardware, prefix in targets:
        out = native.run_rows(
            ["verify", "--cases", str(cases), "--seed", "2026"],
            allow_failure=True,
            binary_name=bench,
        )
        rows += [{"kind": "verify", "hardware": hardware, **o} for o in out]
        failed += sum(1 for o in out if not o.get("ok"))
        if (native.BUILD_DIR / unit).exists():
            u = _unit(unit, hardware, prefix)
            rows.append(u)
            failed += 0 if u["exit"] == 0 else 1
    VERIFY_PATH.unlink(missing_ok=True)
    suites.append_rows(VERIFY_PATH, rows)
    print(
        f"wrote {len(rows)} rows to {VERIFY_PATH.relative_to(native.REPO_ROOT)}; failures: {failed}"
    )
    return 0 if failed == 0 else 1


def cmd_suite(names: str, direct: bool) -> int:
    """Run one or more suites (comma-separated) in a single queue ticket."""
    chosen = [suites.SUITES[n] for n in names.split(",")]
    if direct:
        for suite in chosen:
            n = suites.run_direct(suite)
            print(f"{suite.name}: ran {n} jobs")
        return 0
    left = suites.run_queued(chosen)
    print(f"{names}: {len(left)} jobs still missing")
    return 0 if not left else 1


def cmd_ternarize(direct: bool) -> int:
    if not direct:
        queue = native.Queue.default(max_minutes=8)
        cmd = queue.wrap(["uv", "run", "--no-sync", "ternkern", "ternarize", "--direct"])
        return subprocess.run(cmd, check=False, cwd=native.REPO_ROOT).returncode
    from ternkern import ternarize

    n = ternarize.run()
    print(f"wrote {n} density rows")
    return 0


def cmd_icount() -> int:
    from ternkern import icount

    rows: list[dict[str, Any]] = []
    for target in icount.TARGETS:
        rows += icount.rows(icount.compile_and_count(target))
    path = suites.RESULTS / "instruction_counts.jsonl"
    path.unlink(missing_ok=True)
    suites.append_rows(path, rows)
    print(f"wrote {len(rows)} rows to {path.relative_to(native.REPO_ROOT)}")
    return 0


def cmd_report() -> int:
    from ternkern import report

    report.write_all()
    print("updated results/RESULTS.md, README.md and docs/roofline.svg")
    return 0


def cmd_demo() -> int:
    from ternkern import report

    print("Storage per weight for a 6912 x 2560 ternary matrix with 42% zeros")
    print("(42.19% is the zero density the paper reports for BitNet b1.58 2B4T):\n")
    for row in native.run_rows(["info", "--rows", "6912", "--cols", "2560", "--density", "0.4219"]):
        print(
            f"  {row['format']:7s} {row['bpw_total']:.4f} bits/weight in total, "
            f"{row['bpw_symbols']:.4f} for the codes alone"
        )
    print("\nCorrectness: every kernel against its scalar reference on 20 random matrices")
    out = native.run_rows(["verify", "--cases", "20", "--seed", "1"], allow_failure=True)
    ok = sum(1 for r in out if r["ok"])
    print(f"  {ok} of {len(out)} kernel checks passed (ternary kernels must match bit for bit)")
    print("\nStored timing results (results/*.jsonl, made by `make sweep`):\n")
    print(report.demo_summary())
    return 0 if ok == len(out) else 1


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="ternkern", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("accounting", help="exact bits per weight for every format")
    v = sub.add_parser("verify", help="SIMD kernels against scalar references")
    v.add_argument("--cases", type=int, default=200)
    s = sub.add_parser("suite", help="run one timing suite through the shared queue")
    s.add_argument("name", help="suite name(s), comma-separated: " + ", ".join(suites.SUITES))
    s.add_argument("--direct", action="store_true", help="run here (used inside a queue ticket)")
    sub.add_parser("sweep", help="run every timing suite through the shared queue")
    t = sub.add_parser("ternarize", help="post-hoc ternarize the local MLX Qwen2.5 weights")
    t.add_argument("--direct", action="store_true")
    sub.add_parser("icount", help="instructions per 32 weights, counted from disassembly")
    sub.add_parser("report", help="rebuild RESULTS.md, README tables and the roofline chart")
    sub.add_parser("demo", help="offline demo: storage, correctness, stored results")
    sub.add_parser("status", help="show which timing jobs are done")
    a = p.parse_args(argv)
    try:
        if a.cmd == "accounting":
            return cmd_accounting()
        if a.cmd == "verify":
            return cmd_verify(a.cases)
        if a.cmd == "suite":
            return cmd_suite(a.name, a.direct)
        if a.cmd == "sweep":
            return cmd_suite("bandwidth,sweep-a,scalar,sweep-b,qwen", False)
        if a.cmd == "ternarize":
            return cmd_ternarize(a.direct)
        if a.cmd == "icount":
            return cmd_icount()
        if a.cmd == "report":
            return cmd_report()
        if a.cmd == "demo":
            return cmd_demo()
        if a.cmd == "status":
            status = {n: len(suites.missing_jobs(s)) for n, s in suites.SUITES.items()}
            print(json.dumps({"missing_jobs": status}, indent=2))
            return 0
    except native.NativeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
