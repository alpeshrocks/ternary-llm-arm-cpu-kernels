"""Timing suites: which `ternbench` jobs to run, where their rows go, and how to resume.

Each suite appends one complete job at a time to its JSONL file, so a run that is stopped
(usage limit, queue time limit) loses at most the job in progress. Re-running a suite skips
every job whose rows are already on disk.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ternkern.native import REPO_ROOT, Queue, run_rows

log = logging.getLogger(__name__)

RESULTS = REPO_ROOT / "results"
QWEN_DIR = REPO_ROOT / "build" / "qwen"
HARDWARE = "apple-m3-local"

# Layer shapes of BitNet b1.58 2B4T (hidden 2560, FFN 6912): rows are outputs, cols the
# reduction length, so a decode step computes rows dot products of length cols.
SHAPES: dict[str, tuple[int, int]] = {
    "attn_qo_2560x2560": (2560, 2560),
    "ffn_up_6912x2560": (6912, 2560),
    "ffn_down_2560x6912": (2560, 6912),
}
DENSITIES = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
SIMD_KERNELS = (
    "tq2_neon",
    "tq1_neon",
    "bitcos_neon",
    "bitcos_neon_gather",
    "bitcos_neon_pdeplut",
    "q4_0_neon",
)
THREADS = (1, 4)
MODES = ("hot", "stream")
ROUNDS = 5
ITERS = 25
WARMUP = 5
RUNS = ("a", "b")


@dataclass(frozen=True)
class Job:
    suite: str
    key: str
    args: tuple[str, ...]
    expected_rows: int
    meta: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class Suite:
    name: str
    path: Path
    jobs: Callable[[], list[Job]]


def _gemv_args(
    *,
    shape: str,
    rows: int,
    cols: int,
    density: float,
    kernels: tuple[str, ...],
    threads: tuple[int, ...],
    modes: tuple[str, ...],
    rounds: int,
    iters: int,
    seed: int,
    tag: str,
    input_path: Path | None = None,
) -> tuple[str, ...]:
    args = [
        "gemv",
        "--shape",
        shape,
        "--density",
        f"{density:.4f}",
        "--kernels",
        ",".join(kernels),
        "--threads",
        ",".join(str(t) for t in threads),
        "--modes",
        ",".join(modes),
        "--rounds",
        str(rounds),
        "--iters",
        str(iters),
        "--warmup",
        str(WARMUP),
        "--pool-mb",
        "64",
        "--seed",
        str(seed),
        "--tag",
        tag,
    ]
    if input_path is None:
        args += ["--rows", str(rows), "--cols", str(cols)]
    else:
        args += ["--input", str(input_path.relative_to(REPO_ROOT))]
    return tuple(args)


def sweep_jobs(run: str) -> list[Job]:
    jobs = []
    for si, (shape, (rows, cols)) in enumerate(SHAPES.items()):
        for di, density in enumerate(DENSITIES):
            seed = 1000 * (RUNS.index(run) + 1) + 100 * si + di
            jobs.append(
                Job(
                    suite=f"sweep-{run}",
                    key=f"{run}|{shape}|{density:.2f}",
                    args=_gemv_args(
                        shape=shape,
                        rows=rows,
                        cols=cols,
                        density=density,
                        kernels=SIMD_KERNELS,
                        threads=THREADS,
                        modes=MODES,
                        rounds=ROUNDS,
                        iters=ITERS,
                        seed=seed,
                        tag=f"sweep-{run}",
                    ),
                    expected_rows=ROUNDS * len(SIMD_KERNELS) * len(THREADS) * len(MODES),
                    meta={"run": run},
                )
            )
    return jobs


SCALAR_KERNELS = (
    "tq2_scalar",
    "tq1_scalar",
    "bitcos_scalar",
    "q4_0_scalar",
    "tq2_neon",
    "tq1_neon",
    "bitcos_neon",
    "q4_0_neon",
)


def scalar_jobs() -> list[Job]:
    rows, cols = SHAPES["attn_qo_2560x2560"]
    return [
        Job(
            suite="scalar",
            key="scalar|attn_qo_2560x2560|0.40",
            args=_gemv_args(
                shape="attn_qo_2560x2560",
                rows=rows,
                cols=cols,
                density=0.40,
                kernels=SCALAR_KERNELS,
                threads=(1,),
                modes=("hot",),
                rounds=3,
                iters=10,
                seed=77,
                tag="scalar",
            ),
            expected_rows=3 * len(SCALAR_KERNELS),
            meta={"run": "scalar"},
        )
    ]


def bandwidth_jobs() -> list[Job]:
    return [
        Job(
            suite="bandwidth",
            key=f"bandwidth|{run}",
            args=("bandwidth", "--mb", "256", "--threads", "1,4,8", "--rounds", "5"),
            expected_rows=15,
            meta={"run": run},
        )
        for run in RUNS
    ]


QWEN_KERNELS = ("tq2_neon", "tq1_neon", "bitcos_neon", "bitcos_neon_gather", "q4_0_neon")


def qwen_jobs() -> list[Job]:
    """Real-ish matrices exported by `ternkern ternarize`, each paired with a synthetic matrix
    of the same shape and zero density, timed in the same job."""
    index = QWEN_DIR / "index.json"
    if not index.exists():
        return []
    jobs = []
    entries: list[dict[str, Any]] = json.loads(index.read_text())
    for i, e in enumerate(entries):
        for source in ("qwen", "synthetic"):
            path = REPO_ROOT / e["file"] if source == "qwen" else None
            jobs.append(
                Job(
                    suite="qwen",
                    key=f"qwen|{e['label']}|{source}",
                    args=_gemv_args(
                        shape=e["label"],
                        rows=e["rows"],
                        cols=e["cols"],
                        density=e["zero_density"],
                        kernels=QWEN_KERNELS,
                        threads=(1, 4),
                        modes=("stream",),
                        rounds=5,
                        iters=ITERS,
                        seed=500 + i,
                        tag=f"qwen-{source}",
                        input_path=path,
                    ),
                    expected_rows=5 * len(QWEN_KERNELS) * 2,
                    meta={"run": "qwen", "source": source},
                )
            )
    return jobs


SUITES: dict[str, Suite] = {
    "sweep-a": Suite("sweep-a", RESULTS / "gemv_sweep.jsonl", lambda: sweep_jobs("a")),
    "sweep-b": Suite("sweep-b", RESULTS / "gemv_sweep.jsonl", lambda: sweep_jobs("b")),
    "scalar": Suite("scalar", RESULTS / "gemv_scalar.jsonl", scalar_jobs),
    "bandwidth": Suite("bandwidth", RESULTS / "bandwidth.jsonl", bandwidth_jobs),
    "qwen": Suite("qwen", RESULTS / "qwen_gemv.jsonl", qwen_jobs),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def completed_keys(path: Path, jobs: list[Job]) -> set[str]:
    counts = Counter(r.get("job") for r in read_jsonl(path))
    return {j.key for j in jobs if counts.get(j.key, 0) >= j.expected_rows}


def missing_jobs(suite: Suite) -> list[Job]:
    jobs = suite.jobs()
    done = completed_keys(suite.path, jobs)
    return [j for j in jobs if j.key not in done]


def annotate(rows: list[dict[str, Any]], job: Job, kind: str) -> list[dict[str, Any]]:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    return [
        {
            "kind": kind,
            "job": job.key,
            **job.meta,
            **r,
            "hardware": HARDWARE,
            "shared_host": True,
            "recorded_at": stamp,
        }
        for r in rows
    ]


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def run_direct(suite: Suite) -> int:
    """Run every missing job of a suite in this process. Called inside a queue ticket."""
    done = 0
    for job in missing_jobs(suite):
        rows = run_rows(job.args)
        if len(rows) != job.expected_rows:
            raise RuntimeError(f"{job.key}: expected {job.expected_rows} rows, got {len(rows)}")
        kind = "bandwidth" if job.args[0] == "bandwidth" else "gemv"
        # Remove a partial copy of this job before appending the complete one.
        existing = [r for r in read_jsonl(suite.path) if r.get("job") != job.key]
        if len(existing) != len(read_jsonl(suite.path)):
            suite.path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in existing))
        append_rows(suite.path, annotate(rows, job, kind))
        log.info("%s: wrote %d rows", job.key, len(rows))
        done += 1
    return done


def run_queued(chosen: list[Suite], attempts: int = 3, max_minutes: float = 8.0) -> list[Job]:
    """Submit the missing jobs of these suites as one queue ticket, again if the ticket hit
    its time limit, until none remain or attempts run out."""

    def missing() -> list[Job]:
        return [j for s in chosen for j in missing_jobs(s)]

    for _ in range(attempts):
        left = missing()
        if not left:
            return []
        names = ",".join(s.name for s in chosen if missing_jobs(s))
        queue = Queue.default(max_minutes=max_minutes)
        cmd = queue.wrap(["uv", "run", "--no-sync", "ternkern", "suite", names, "--direct"])
        log.info("submitting %d jobs of %s", len(left), names)
        subprocess.run(cmd, check=False, cwd=REPO_ROOT)
    return missing()
