"""Runs the C++ binary and, for timing work, routes it through the machine's shared job queue.

The queue matters because several builds share one laptop: a timing run that overlaps a
model load measures the other job, not the kernel.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_NAME = "ternary-llm-arm-cpu-kernels"
BUILD_DIR = REPO_ROOT / "build"


class NativeError(RuntimeError):
    """The binary failed or printed something that is not a JSON row."""


def binary(name: str = "ternbench") -> Path:
    path = BUILD_DIR / name
    if not path.exists():
        raise NativeError(f"{path.relative_to(REPO_ROOT)} is missing; run `make build` first")
    return path


@dataclass(frozen=True)
class Queue:
    """Where the shared queue lives. `path=None` runs commands directly."""

    path: Path | None
    lane: str = "heavy"
    max_minutes: float = 8.0

    @classmethod
    def default(cls, max_minutes: float = 8.0, lane: str = "heavy") -> Queue:
        env = os.environ.get("TERNKERN_QUEUE")
        if env == "off":
            return cls(None, lane, max_minutes)
        path = Path(env) if env else REPO_ROOT.parent / "build-queue" / "heavy.py"
        return cls(path if path.exists() else None, lane, max_minutes)

    def wrap(self, cmd: Sequence[str]) -> list[str]:
        if self.path is None:
            return list(cmd)
        return [
            "python3",
            str(self.path),
            "--lane",
            self.lane,
            "--name",
            REPO_NAME,
            "--max-minutes",
            str(self.max_minutes),
            "--",
            *cmd,
        ]


def parse_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise NativeError(f"not a JSON row: {line[:120]}") from exc
        if not isinstance(obj, dict):
            raise NativeError(f"not a JSON object: {line[:120]}")
        rows.append(obj)
    return rows


def run_rows(
    args: Sequence[str],
    *,
    queue: Queue | None = None,
    allow_failure: bool = False,
    binary_name: str = "ternbench",
) -> list[dict[str, Any]]:
    """Run the binary with an argument vector (never a shell string) and parse its rows."""
    cmd = [str(binary(binary_name)), *args]
    if queue is not None:
        cmd = queue.wrap(cmd)
    log.debug("running %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=REPO_ROOT)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0 and not allow_failure:
        raise NativeError(f"{cmd[0]} exited with {proc.returncode}: {proc.stderr.strip()[-300:]}")
    return parse_rows(proc.stdout)
