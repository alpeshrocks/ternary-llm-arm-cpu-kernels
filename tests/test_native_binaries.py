"""End-to-end checks of the C++ binaries and the offline demo."""

from __future__ import annotations

import subprocess

import pytest

from conftest import needs_binaries
from ternkern import cli, native

pytestmark = [needs_binaries, pytest.mark.toolchain]


def test_cpp_unit_tests_pass() -> None:
    proc = subprocess.run([str(native.BUILD_DIR / "test_kernels")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    (summary,) = native.parse_rows(proc.stdout)
    assert summary["failures"] == 0
    assert summary["checks"] > 100_000


def test_every_kernel_matches_its_scalar_reference() -> None:
    rows = native.run_rows(["verify", "--cases", "12", "--seed", "99"])
    assert rows
    assert all(r["ok"] for r in rows)
    assert all(r["bitwise"] for r in rows if r["bitwise_required"])
    assert all(r["same_ternary_outputs"] for r in rows)


def test_info_reports_bitcos_below_five_trit_at_high_density() -> None:
    rows = {
        r["format"]: r
        for r in native.run_rows(["info", "--rows", "64", "--cols", "2560", "--density", "0.5"])
    }
    assert rows["bitcos"]["bpw_total"] < rows["tq1"]["bpw_total"] < rows["tq2"]["bpw_total"]


def test_bad_arguments_fail_cleanly() -> None:
    with pytest.raises(native.NativeError, match="multiple of 256"):
        native.run_rows(["info", "--rows", "4", "--cols", "100"])


def test_demo_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "bits/weight" in out
    assert "kernel checks passed" in out
