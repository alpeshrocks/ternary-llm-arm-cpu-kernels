"""A small hand-written SVG roofline: weights per second against bytes per weight.

A matvec that reads b bytes per weight from memory with bandwidth B cannot exceed B / b
weights per second. Each kernel is drawn twice: its per-core rate with weights in cache
(an upper bound set by instructions) and its measured 4-thread rate from DRAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class RoofPoint:
    label: str
    bytes_per_weight: float
    core_gweights: float  # 1 thread, weights in cache
    stream4_gweights: float  # 4 threads, weights from DRAM


COLORS = ("#1f5fa8", "#c4572a", "#2e8540", "#7a4fa3", "#9a6b00", "#555555")
W, H = 760, 440
LEFT, RIGHT, TOP, BOTTOM = 70, 250, 30, 60


def _log_scale(v: float, lo: float, hi: float, a: float, b: float) -> float:
    return a + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (b - a)


def roofline_svg(points: list[RoofPoint], bandwidth_gbps: dict[int, float]) -> str:
    if not points or not bandwidth_gbps:
        raise ValueError("need points and at least one bandwidth")
    xlo, xhi = 0.1, 1.0
    ys = [p.core_gweights for p in points] + [p.stream4_gweights for p in points]
    ys += [bw / xlo for bw in bandwidth_gbps.values()] + [
        bw / xhi for bw in bandwidth_gbps.values()
    ]
    ylo = 10 ** math.floor(math.log10(min(ys)))
    yhi = 10 ** math.ceil(math.log10(max(ys)))

    def x(v: float) -> float:
        return _log_scale(v, xlo, xhi, LEFT, W - RIGHT)

    def y(v: float) -> float:
        return _log_scale(v, ylo, yhi, H - BOTTOM, TOP)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<line x1="{LEFT}" y1="{H - BOTTOM}" x2="{W - RIGHT}" y2="{H - BOTTOM}" stroke="#333"/>',
        f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{H - BOTTOM}" stroke="#333"/>',
    ]
    for v in (0.1, 0.2, 0.3, 0.5, 1.0):
        out.append(f'<text x="{x(v):.1f}" y="{H - BOTTOM + 16}" text-anchor="middle">{v:g}</text>')
    exp = math.log10(ylo)
    while exp <= math.log10(yhi) + 1e-9:
        v = 10**exp
        out.append(f'<text x="{LEFT - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
        out.append(
            f'<line x1="{LEFT}" y1="{y(v):.1f}" x2="{W - RIGHT}" y2="{y(v):.1f}" stroke="#eee"/>'
        )
        exp += 1
    out.append(
        f'<text x="{(LEFT + W - RIGHT) / 2}" y="{H - 18}" text-anchor="middle">bytes per weight (log)</text>'
    )
    out.append(
        f'<text x="18" y="{(TOP + H - BOTTOM) / 2}" text-anchor="middle" '
        f'transform="rotate(-90 18 {(TOP + H - BOTTOM) / 2})">G weights per second (log)</text>'
    )
    for threads, bw in sorted(bandwidth_gbps.items()):
        out.append(
            f'<line x1="{x(xlo):.1f}" y1="{y(bw / xlo):.1f}" x2="{x(xhi):.1f}" y2="{y(bw / xhi):.1f}" '
            f'stroke="#999" stroke-dasharray="5,4"/>'
        )
        out.append(
            f'<text x="{x(xhi) - 4:.1f}" y="{y(bw / xhi) - 6:.1f}" text-anchor="end" fill="#666">'
            f"read roof, {threads} threads: {bw:.0f} GB/s</text>"
        )
    for i, p in enumerate(points):
        c = COLORS[i % len(COLORS)]
        cx = x(p.bytes_per_weight)
        out.append(
            f'<circle cx="{cx:.1f}" cy="{y(p.core_gweights):.1f}" r="5" fill="none" stroke="{c}" stroke-width="2"/>'
        )
        out.append(f'<circle cx="{cx:.1f}" cy="{y(p.stream4_gweights):.1f}" r="5" fill="{c}"/>')
        ly = TOP + 10 + i * 20
        out.append(f'<circle cx="{W - RIGHT + 20}" cy="{ly}" r="5" fill="{c}"/>')
        out.append(f'<text x="{W - RIGHT + 30}" y="{ly + 4}">{escape(p.label)}</text>')
    ly = TOP + 20 + len(points) * 20
    out.append(
        f'<circle cx="{W - RIGHT + 20}" cy="{ly}" r="5" fill="none" stroke="#333" stroke-width="2"/>'
    )
    out.append(f'<text x="{W - RIGHT + 30}" y="{ly + 4}">1 core, in cache</text>')
    out.append(f'<circle cx="{W - RIGHT + 20}" cy="{ly + 20}" r="5" fill="#333"/>')
    out.append(f'<text x="{W - RIGHT + 30}" y="{ly + 24}">4 threads, from DRAM</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
