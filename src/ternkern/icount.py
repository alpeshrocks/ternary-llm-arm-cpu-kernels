"""Counts the machine instructions each kernel spends per 32 weights, from disassembly.

`src/cpp/probe.cpp` wraps each per-block function (256 weights) in a non-inlined probe.
The probes are branch-free except for the 8-step loop of the BITCOS kernels, so the dynamic
count is the instructions outside the loop plus 8 times the loop body. A count is
independent of machine load, unlike a timing.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from ternkern.native import BUILD_DIR, REPO_ROOT

PROBE_SRC = REPO_ROOT / "src" / "cpp" / "probe.cpp"
FLAGS = ["-std=c++20", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Isrc/cpp"]
TARGETS = {
    "arm64-neon": [],
    "x86_64-avx2": ["-arch", "x86_64", "-march=haswell"],
}
BLOCK_STEPS = 8  # 32-weight steps per 256-weight block in the BITCOS kernels
_ADDR = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$")
_SYM = re.compile(r"^[0-9a-f]+ <_?(tern_probe_\w+)>:")


@dataclass(frozen=True)
class Count:
    target: str
    kernel: str
    static: int
    loop_body: int
    dynamic_per_block: int

    @property
    def per_32_weights(self) -> float:
        return self.dynamic_per_block / (256 / 32)


def parse_disassembly(text: str, target: str) -> list[Count]:
    """Split `objdump -d` output into probes and count each one's instructions."""
    funcs: dict[str, list[tuple[int, str, str]]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = _SYM.match(line)
        if m:
            current = m.group(1)
            funcs[current] = []
            continue
        if current is None:
            continue
        a = _ADDR.match(line)
        if a:
            funcs[current].append((int(a.group(1), 16), a.group(2), a.group(3)))
        elif not line.strip():
            current = None
    out = []
    for name, insns in funcs.items():
        addrs = [i[0] for i in insns]
        body = 0
        for addr, op, args in insns:
            is_branch = op.startswith(("b.", "cbz", "cbnz", "tbz", "tbnz")) or (
                op.startswith("j") and op != "jmp"
            )
            if not is_branch:
                continue
            t = re.search(r"0x([0-9a-f]+)", args)
            if t is None:
                continue
            target_addr = int(t.group(1), 16)
            if target_addr < addr and target_addr in addrs:
                body = addrs.index(addr) - addrs.index(target_addr) + 1
        static = len(insns)
        steps = BLOCK_STEPS if body else 1
        dynamic = static - body + body * steps
        out.append(Count(target, name.removeprefix("tern_probe_"), static, body, dynamic))
    return sorted(out, key=lambda c: c.kernel)


def compile_and_count(target: str) -> list[Count]:
    obj = BUILD_DIR / f"probe_{target}.o"
    BUILD_DIR.mkdir(exist_ok=True)
    cxx = shutil.which("c++") or "c++"
    subprocess.run(
        [cxx, *TARGETS[target], *FLAGS, "-c", str(PROBE_SRC), "-o", str(obj)],
        check=True,
        cwd=REPO_ROOT,
    )
    dis = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", str(obj)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return parse_disassembly(dis, target)


def rows(counts: list[Count]) -> list[dict[str, Any]]:
    return [
        {
            "kind": "icount",
            "target": c.target,
            "kernel": c.kernel,
            "static": c.static,
            "loop_body": c.loop_body,
            "dynamic_per_256": c.dynamic_per_block,
            "per_32_weights": round(c.per_32_weights, 2),
        }
        for c in counts
    ]
