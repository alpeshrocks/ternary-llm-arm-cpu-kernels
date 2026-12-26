from __future__ import annotations

from pathlib import Path

import pytest

from ternkern import native


def test_parse_rows_reads_json_lines() -> None:
    rows = native.parse_rows('{"a": 1}\n\n{"b": 2}\n')
    assert rows == [{"a": 1}, {"b": 2}]


@pytest.mark.parametrize("text", ["not json", "[1, 2]"])
def test_parse_rows_rejects_other_output(text: str) -> None:
    with pytest.raises(native.NativeError):
        native.parse_rows(text)


def test_queue_wraps_an_argument_vector(tmp_path: Path) -> None:
    q = native.Queue(tmp_path / "heavy.py", "heavy", 8.0)
    cmd = q.wrap(["build/ternbench", "gemv", "--shape", "a b"])
    assert cmd[:2] == ["python3", str(tmp_path / "heavy.py")]
    assert cmd[cmd.index("--name") + 1] == native.REPO_NAME
    assert cmd[-4:] == ["build/ternbench", "gemv", "--shape", "a b"]


def test_queue_off_runs_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERNKERN_QUEUE", "off")
    q = native.Queue.default()
    assert q.path is None
    assert q.wrap(["x"]) == ["x"]


def test_queue_defaults_to_sibling_build_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TERNKERN_QUEUE", raising=False)
    q = native.Queue.default()
    expected = native.REPO_ROOT.parent / "build-queue" / "heavy.py"
    assert q.path == (expected if expected.exists() else None)


def test_missing_binary_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(native, "BUILD_DIR", tmp_path)
    monkeypatch.setattr(native, "REPO_ROOT", tmp_path.parent)
    with pytest.raises(native.NativeError, match="make build"):
        native.binary()
