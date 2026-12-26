from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_cxx
from ternkern import notebook


def test_notebook_embeds_every_source_verbatim(tmp_path: Path) -> None:
    nb = notebook.build_notebook()
    cells = notebook.code_cells(nb)
    scope: dict[str, object] = {"WORK": tmp_path}
    exec(cells[1], scope)  # the sources cell only needs WORK
    for name in notebook.CPP_FILES:
        assert (tmp_path / name).read_text() == (notebook.CPP_DIR / name).read_text()
    assert notebook.OUTPUT_NAME in cells[-1] or "colab_rows.jsonl" in cells[0]


def test_committed_notebook_is_current() -> None:
    on_disk = json.loads(notebook.NOTEBOOK_PATH.read_text())
    assert on_disk == json.loads(json.dumps(notebook.build_notebook()))


def packed_checkpoint(path: Path) -> float:
    """A fake packed ternary checkpoint: codes = weight + 1, four per byte."""
    rng = np.random.default_rng(5)
    codes = rng.choice([0, 1, 2], p=[0.3, 0.4, 0.3], size=(64, 4)).astype(np.uint8)
    packed = (codes[:, 0] | codes[:, 1] << 2 | codes[:, 2] << 4 | codes[:, 3] << 6).astype(np.uint8)
    data = packed.tobytes()
    header = json.dumps(
        {
            "layer.weight": {"dtype": "U8", "shape": [64], "data_offsets": [0, len(data)]},
            "layer.weight_scale": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [len(data), len(data) + 4],
            },
        }
    ).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + data + struct.pack("<f", 1.0))
    return float((codes == 1).mean())


@needs_cxx
@pytest.mark.toolchain
def test_notebook_runs_end_to_end_locally(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs every cell with tiny settings. On Apple Silicon the x86-64 build runs under Rosetta 2."""
    on_mac_arm = platform.machine() == "arm64" and platform.system() == "Darwin"
    if on_mac_arm and subprocess.run(["arch", "-x86_64", "/usr/bin/true"], check=False).returncode:
        pytest.skip("Rosetta 2 is not installed")
    ckpt = tmp_path / "ckpt.safetensors"
    expected = packed_checkpoint(ckpt)
    cxx = (
        "c++ -arch x86_64"
        if platform.machine() == "arm64" and platform.system() == "Darwin"
        else "c++"
    )
    env = {
        "TERNKERN_NB_WORK": str(tmp_path / "work"),
        "TERNKERN_NB_CXX": cxx,
        "TERNKERN_NB_THREADS": "1",
        "TERNKERN_NB_ROUNDS": "1",
        "TERNKERN_NB_ITERS": "2",
        "TERNKERN_NB_VERIFY": "3",
        "TERNKERN_NB_SHAPE": "tiny,32,512",
        "TERNKERN_NB_DENSITIES": "0.4",
        "TERNKERN_NB_BW_MB": "4",
        "TERNKERN_NB_CHECKPOINTS": str(ckpt),
        "TERNKERN_NB_OUTPUT": str(tmp_path / "out.jsonl"),
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    scope: dict[str, object] = {}
    for cell in notebook.code_cells(notebook.build_notebook()):
        exec(cell, scope)
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    kinds = {r["kind"] for r in rows}
    assert kinds == {"verify", "bandwidth", "gemv", "checkpoint_density"}
    assert all(r["hardware"] == "colab-cpu" for r in rows)
    assert all(r["ok"] for r in rows if r["kind"] == "verify")
    dens = next(r for r in rows if r["kind"] == "checkpoint_density")
    assert dens["zero_density"] == pytest.approx(expected)
    assert dens["invalid_codes"] == 0
    assert os.environ["TERNKERN_NB_SHAPE"] == "tiny,32,512"
