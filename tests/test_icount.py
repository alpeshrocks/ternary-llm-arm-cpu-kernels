from __future__ import annotations

import pytest

from conftest import needs_cxx
from ternkern import icount

ARM = """
build/probe.o:\tfile format mach-o arm64

Disassembly of section __TEXT,__text:

0000000000000000 <_tern_probe_tq2_neon>:
       0:      \tmovi.2d\tv0, #0000000000000000
       4:      \tsdot.4s\tv0, v1, v2
       8:      \tret

000000000000000c <_tern_probe_bitcos_neon>:
       c:      \tmov\tx8, #0x0
      10:      \tldr\tw12, [x0, x8]
      14:      \tadd\tx8, x8, #0x4
      18:      \tcmp\tx8, #0x20
      1c:      \tb.ne\t0x10 <_tern_probe_bitcos_neon+0x4>
      20:      \tret
"""

X86 = """
0000000000000000 <_tern_probe_bitcos_avx2>:
       0: \tvpxor\t%xmm0, %xmm0, %xmm0
       4: \tpdepl\t%eax, %ecx, %edx
       8: \tretq
"""


def test_parse_counts_loop_bodies_eight_times() -> None:
    counts = {c.kernel: c for c in icount.parse_disassembly(ARM, "arm64-neon")}
    assert counts["tq2_neon"].dynamic_per_block == 3
    b = counts["bitcos_neon"]
    assert (b.static, b.loop_body) == (6, 4)
    assert b.dynamic_per_block == 2 + 4 * 8
    assert b.per_32_weights == pytest.approx(34 / 8)


def test_parse_x86() -> None:
    (c,) = icount.parse_disassembly(X86, "x86_64-avx2")
    assert (c.kernel, c.dynamic_per_block, c.loop_body) == ("bitcos_avx2", 3, 0)


@needs_cxx
@pytest.mark.toolchain
def test_real_probe_counts_order_formats() -> None:
    counts = {c.kernel: c.per_32_weights for c in icount.compile_and_count("arm64-neon")}
    assert counts["tq2_neon"] < counts["tq1_neon"] < counts["bitcos_neon"]
    assert set(icount.rows(icount.compile_and_count("arm64-neon"))[0]) >= {
        "kernel",
        "per_32_weights",
    }
