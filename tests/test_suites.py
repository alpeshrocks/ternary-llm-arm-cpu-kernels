from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ternkern import suites


def test_sweep_plan_covers_every_shape_and_density() -> None:
    jobs = suites.sweep_jobs("a")
    assert len(jobs) == len(suites.SHAPES) * len(suites.DENSITIES)
    assert len({j.key for j in jobs}) == len(jobs)
    j = jobs[0]
    assert j.expected_rows == suites.ROUNDS * len(suites.SIMD_KERNELS) * 2 * 2
    assert "--rows" in j.args
    assert j.args[0] == "gemv"
    # Runs a and b use different random matrices.
    assert jobs[0].args != suites.sweep_jobs("b")[0].args


def test_qwen_jobs_need_the_export_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(suites, "QWEN_DIR", tmp_path)
    assert suites.qwen_jobs() == []
    monkeypatch.setattr(suites, "REPO_ROOT", tmp_path)
    (tmp_path / "m.tern").write_bytes(b"")
    (tmp_path / "index.json").write_text(
        json.dumps(
            [{"label": "m", "file": "m.tern", "rows": 256, "cols": 256, "zero_density": 0.31}]
        )
    )
    jobs = suites.qwen_jobs()
    assert [j.meta["source"] for j in jobs] == ["qwen", "synthetic"]
    assert "--input" in jobs[0].args
    assert "--rows" in jobs[1].args


def fake_suite(tmp_path: Path, n_jobs: int = 3, rows_per_job: int = 2) -> suites.Suite:
    def jobs() -> list[suites.Job]:
        return [
            suites.Job("fake", f"k{i}", ("gemv", f"--i{i}"), rows_per_job, {"run": "t"})
            for i in range(n_jobs)
        ]

    return suites.Suite("fake", tmp_path / "rows.jsonl", jobs)


def test_resume_skips_complete_jobs_and_replaces_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    suite = fake_suite(tmp_path)
    # k0 complete, k1 partial (1 of 2 rows), k2 missing.
    suites.append_rows(suite.path, [{"job": "k0"}, {"job": "k0"}, {"job": "k1"}])
    assert [j.key for j in suites.missing_jobs(suite)] == ["k1", "k2"]
    calls: list[tuple[str, ...]] = []

    def fake_run(args: tuple[str, ...], **_: Any) -> list[dict[str, Any]]:
        calls.append(args)
        return [{"median_ns": 1.0}, {"median_ns": 2.0}]

    monkeypatch.setattr(suites, "run_rows", fake_run)
    assert suites.run_direct(suite) == 2
    rows = suites.read_jsonl(suite.path)
    assert [r["job"] for r in rows].count("k1") == 2
    assert all(
        r["hardware"] == suites.HARDWARE and r["shared_host"] for r in rows if r["job"] != "k0"
    )
    assert suites.missing_jobs(suite) == []
    assert suites.run_direct(suite) == 0  # nothing left to redo
    assert len(calls) == 2


def test_wrong_row_count_is_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    suite = fake_suite(tmp_path, n_jobs=1)
    monkeypatch.setattr(suites, "run_rows", lambda *_a, **_k: [{"x": 1}])
    with pytest.raises(RuntimeError, match="expected 2 rows"):
        suites.run_direct(suite)
    assert not suite.path.exists()


def test_run_queued_resubmits_until_done(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    suite = fake_suite(tmp_path, n_jobs=2)
    monkeypatch.setenv("TERNKERN_QUEUE", "off")
    submitted: list[list[str]] = []

    def fake_subprocess(cmd: list[str], **_: Any) -> None:
        submitted.append(cmd)
        # Each ticket finishes one job, as if the time limit stopped it.
        key = suites.missing_jobs(suite)[0].key
        suites.append_rows(suite.path, [{"job": key}, {"job": key}])

    monkeypatch.setattr(suites.subprocess, "run", fake_subprocess)
    assert suites.run_queued([suite], attempts=3) == []
    assert len(submitted) == 2
    assert submitted[0][-3:] == ["suite", "fake", "--direct"]
