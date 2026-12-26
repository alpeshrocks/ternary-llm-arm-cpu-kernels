"""Generates the self-contained Colab notebook from the C++ sources in src/cpp.

The repository is not public, so the notebook carries every source file inline. It runs on
a Colab CPU runtime (no GPU): it builds the AVX2 kernels, checks them against the scalar
references, times them, and measures the zero density of released ternary checkpoints.
Its cells are plain Python (no shell magics) so the tests can execute them locally.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ternkern.native import REPO_ROOT

CPP_DIR = REPO_ROOT / "src" / "cpp"
CPP_FILES = (
    "common.hpp",
    "formats.hpp",
    "formats.cpp",
    "kernels.hpp",
    "kernels_scalar.cpp",
    "kernels_neon.cpp",
    "kernels_avx2.cpp",
    "threadpool.hpp",
    "main.cpp",
)
OUTPUT_NAME = "colab_rows.jsonl"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_avx2_bitnet.ipynb"

INTRO = """# BITCOS ternary kernels on a Colab CPU (AVX2) and zero density of released checkpoints

Companion to the `ternary-llm-arm-cpu-kernels` repository. Use a **CPU runtime**; no GPU
is needed. Expected time: about 10 to 15 minutes (most of it the 1.2 GB checkpoint download).

1. Writes the repository's C++ sources (embedded below) and builds them with AVX2 and BMI2.
2. Checks every AVX2 kernel against its scalar reference on random matrices.
3. Times 2-bit, five-trit, BITCOS (with the hardware `pdep` instruction) and Q4_0 decode
   matvec on the BitNet b1.58 2B4T FFN shape over zero densities 0.30 to 0.60.
4. Downloads `microsoft/bitnet-b1.58-2B-4T` and counts how many of its ternary weights are zero.

The last cell writes every row to `colab_rows.jsonl`. Copy that file into the repository at
`results/colab/colab_rows.jsonl` and run `make results`.
"""

CONFIG = """# Settings. The repository's tests run this notebook locally with smaller values.
import json, os, platform, subprocess, sys, time
from pathlib import Path

WORK = Path(os.environ.get("TERNKERN_NB_WORK", "/content/ternkern"))
CXX = os.environ.get("TERNKERN_NB_CXX", "g++").split()
_shape = os.environ.get("TERNKERN_NB_SHAPE", "ffn_up_6912x2560,6912,2560").split(",")
SHAPE = (_shape[0], int(_shape[1]), int(_shape[2]))
DENSITIES = [float(d) for d in os.environ.get(
    "TERNKERN_NB_DENSITIES", "0.30,0.35,0.40,0.45,0.50,0.55,0.60").split(",")]
BANDWIDTH_MB = os.environ.get("TERNKERN_NB_BW_MB", "256")
THREADS = os.environ.get("TERNKERN_NB_THREADS", "1,2")
ROUNDS = int(os.environ.get("TERNKERN_NB_ROUNDS", "5"))
ITERS = int(os.environ.get("TERNKERN_NB_ITERS", "25"))
VERIFY_CASES = int(os.environ.get("TERNKERN_NB_VERIFY", "100"))
CHECKPOINTS = [c for c in os.environ.get(
    "TERNKERN_NB_CHECKPOINTS", "microsoft/bitnet-b1.58-2B-4T").split(",") if c]
OUTPUT = Path(os.environ.get("TERNKERN_NB_OUTPUT", "colab_rows.jsonl"))
HARDWARE = "colab-cpu"
ROWS = []
WORK.mkdir(parents=True, exist_ok=True)
"""

BUILD = """# Build the AVX2 binary.
cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout if platform.system() == "Linux" else platform.processor()
print(cpu[:1500])
srcs = [str(WORK / n) for n in FILES if n.endswith(".cpp")]
flags = ["-std=c++20", "-O3", "-ffp-contract=off", "-pthread", "-mavx2", "-mbmi2", "-mfma", "-mf16c", "-mpopcnt"]
subprocess.run([*CXX, *flags, f"-I{WORK}", *srcs, "-o", str(WORK / "ternbench")], check=True)
BIN = str(WORK / "ternbench")
print(subprocess.run([BIN, "kernels"], capture_output=True, text=True, check=True).stdout)
cpu_model = next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("Model name")), platform.processor())

def run_rows(args):
    out = subprocess.run([BIN, *args], capture_output=True, text=True)
    if out.returncode not in (0, 1):
        raise RuntimeError(out.stderr)
    return [json.loads(l) for l in out.stdout.splitlines() if l.strip()]

def add(rows, kind, **extra):
    for r in rows:
        ROWS.append({"kind": kind, **extra, **r, "hardware": HARDWARE, "cpu": cpu_model, "shared_host": True})
"""

VERIFY = """# Correctness: every kernel against its scalar reference, ternary kernels bit for bit.
rows = run_rows(["verify", "--cases", str(VERIFY_CASES), "--seed", "2026"])
add(rows, "verify")
print(sum(r["ok"] for r in rows), "of", len(rows), "kernel checks passed")
"""

TIMING = """# Memory bandwidth, then decode matvec timing (weights cycled through 64 MB of copies).
add(run_rows(["bandwidth", "--mb", BANDWIDTH_MB, "--threads", THREADS, "--rounds", "5"]), "bandwidth", run="colab")
name, rows_n, cols_n = SHAPE
for i, d in enumerate(DENSITIES):
    rows = run_rows(["gemv", "--shape", name, "--rows", str(rows_n), "--cols", str(cols_n),
                     "--density", f"{d:.4f}", "--kernels", "tq2_avx2,tq1_avx2,bitcos_avx2,q4_0_avx2",
                     "--threads", THREADS, "--modes", "stream", "--rounds", str(ROUNDS),
                     "--iters", str(ITERS), "--warmup", "5", "--pool-mb", "64",
                     "--seed", str(9000 + i), "--tag", "colab"])
    add(rows, "gemv", run="colab", job=f"colab|{name}|{d:.2f}")
    print(f"density {d:.2f}: {len(rows)} rows")
"""

DENSITY = """# Zero density of released ternary checkpoints. Packed BitNet weights hold four 2-bit codes
# per byte, each code = weight + 1, so a zero weight is the code 1 wherever it sits.
import numpy as np, struct

def safetensors_u8(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    for name, info in header.items():
        if info["dtype"] == "U8" and name.endswith(".weight"):
            s, e = info["data_offsets"]
            yield name, np.fromfile(path, dtype=np.uint8, count=e - s, offset=8 + n + s)

for repo in CHECKPOINTS:
    try:
        if Path(repo).is_file():  # a local file, used by the repository's tests
            path = repo
        else:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo, "model.safetensors")
    except Exception as exc:
        ROWS.append({"kind": "checkpoint_density", "checkpoint": repo, "error": str(exc)[:300], "hardware": HARDWARE})
        print(repo, "skipped:", exc)
        continue
    counts = np.zeros(4, dtype=np.int64)
    tensors = 0
    for name, arr in safetensors_u8(path):
        tensors += 1
        for k in range(4):
            counts += np.bincount((arr >> (2 * k)) & 3, minlength=4)
    total = int(counts.sum())
    ROWS.append({"kind": "checkpoint_density", "checkpoint": repo, "tensors": tensors,
                 "total_weights": total, "zero_density": float(counts[1] / total) if total else 0.0,
                 "minus_one": int(counts[0]), "plus_one": int(counts[2]),
                 "invalid_codes": int(counts[3]), "hardware": HARDWARE})
    print(repo, ROWS[-1])
"""

SAVE = """# Raw rows for the repository: copy this file to results/colab/colab_rows.jsonl
with OUTPUT.open("w") as f:
    for r in ROWS:
        f.write(json.dumps(r, sort_keys=True) + "\\n")
print(len(ROWS), "rows written to", OUTPUT)
"""


def _code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _markdown(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def sources_cell(cpp_dir: Path = CPP_DIR) -> str:
    files = {name: (cpp_dir / name).read_text() for name in CPP_FILES}
    lines = [
        "# The repository's C++ sources, written out verbatim (generated by",
        "# scripts/build_colab_notebook.py; do not edit here).",
        f"FILES = {json.dumps(files, indent=0)}",
        "for name, text in FILES.items():",
        "    (WORK / name).write_text(text)",
        'print(len(FILES), "source files written to", WORK)',
    ]
    return "\n".join(lines) + "\n"


def build_notebook(cpp_dir: Path = CPP_DIR) -> dict[str, Any]:
    cells = [
        _markdown(INTRO),
        _code(CONFIG),
        _code(sources_cell(cpp_dir)),
        _code(BUILD),
        _code(VERIFY),
        _code(TIMING),
        _code(DENSITY),
        _code(SAVE),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def code_cells(nb: dict[str, Any]) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def write(path: Path = NOTEBOOK_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_notebook(), indent=1) + "\n")
    return path
