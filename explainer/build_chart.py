#!/usr/bin/env python3
"""Write explainer/results.svg, the static result chart under the README GIF.

Two panels over sequence length N (log scales): peak GPU memory and time per
second-order step, for the four methods of Table 1 (d = 64, A100). Lines and
filled dots are this reproduction; rings are the paper; an x marks the N where
a method ran out of memory. It reads explainer/data.js, which build_data.py
generates from results/, so the chart never holds a number by hand.

    python3 explainer/build_chart.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results.svg"

# The explainer's palette (style.css), validated as a categorical set on the dark #1c1c1c surface.
METHODS = [("math-sdpa", "PyTorch math", "#d97706"), ("hvp-m", "HVP-M", "#8b5cf6"),
           ("hvp-s", "HVP-S", "#ec4899"), ("bob", "FlashBoB", "#0d9488")]
INK, GRAPHITE, RULE, PAPER = "#ececec", "#a3a3a3", "#404040", "#1c1c1c"
FONT = "-apple-system, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"


def load() -> dict:
    text = (HERE / "data.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def panel(s: list[str], data: dict, ox: float, title: str, key: str, paper_key: str, scale: float,
          ticks: list[float], unit: str) -> None:
    w, h, top = 370, 240, 148
    ns = data["lengths"]
    lo, hi = math.log2(ns[0]) - 0.4, math.log2(ns[-1]) + 0.2  # pad so the first point clears the y labels
    ylo, yhi = math.log10(ticks[0]), math.log10(ticks[-1])
    px = lambda n: ox + (math.log2(n) - lo) / (hi - lo) * w  # noqa: E731
    py = lambda v: top + h - (math.log10(v) - ylo) / (yhi - ylo) * h  # noqa: E731
    s.append(f'<text x="{ox}" y="{top - 16}" font-size="16" font-weight="650" fill="{INK}">{title}</text>')
    for t in ticks:
        s.append(f'<line x1="{ox}" x2="{ox + w}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="{RULE}"/>')
        s.append(f'<text x="{ox - 8}" y="{py(t) + 5:.1f}" font-size="13" text-anchor="end" fill="{GRAPHITE}">'
                 f'{t:g}{unit}</text>')
    for n in ns:
        s.append(f'<text x="{px(n):.1f}" y="{top + h + 20}" font-size="13" text-anchor="middle" fill="{GRAPHITE}">'
                 f'{n // 1024}k</text>' if n >= 1024 else
                 f'<text x="{px(n):.1f}" y="{top + h + 20}" font-size="13" text-anchor="middle" fill="{GRAPHITE}">{n}</text>')
    s.append(f'<text x="{ox + w / 2}" y="{top + h + 42}" font-size="13" text-anchor="middle" fill="{GRAPHITE}">'
             'sequence length N</text>')
    for method, _, color in METHODS:
        cells = [c for c in data["cells"] if c["method"] == method]
        ok = [c for c in cells if c["status"] == "ok"]
        pts = " ".join(f"{px(c['n']):.1f},{py(c[key] * scale):.1f}" for c in ok)
        s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        for c in cells:
            if c.get(paper_key) is not None:
                s.append(f'<circle cx="{px(c["n"]):.1f}" cy="{py(c[paper_key] * scale):.1f}" r="6" fill="none" '
                         f'stroke="{color}" stroke-width="1.5" opacity="0.8"/>')
        for c in ok:
            s.append(f'<circle cx="{px(c["n"]):.1f}" cy="{py(c[key] * scale):.1f}" r="4" fill="{color}" '
                     f'stroke="{PAPER}" stroke-width="1.5"/>')
        oom = next((c for c in cells if c["status"] == "oom"), None)
        if oom:
            cx, cy = px(oom["n"]), top + 8
            s.append(f'<path d="M{cx - 6:.1f},{cy - 6} L{cx + 6:.1f},{cy + 6} M{cx + 6:.1f},{cy - 6} L{cx - 6:.1f},{cy + 6}" '
                     f'stroke="{color}" stroke-width="2.5"/>')


def main() -> int:
    data = load()
    W, H = 960, 470
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="{FONT}" role="img" aria-labelledby="t d">',
         '<title id="t">Table 1 (d = 64), reproduced on an A100</title>',
         '<desc id="d">Peak GPU memory and time per second-order attention step against sequence length, for PyTorch '
         'math, HVP-M, HVP-S, and FlashBoB: measured points and lines, the paper as rings, and out-of-memory marks.</desc>',
         f'<rect width="{W}" height="{H}" fill="#1c1c1c"/>',
         f'<text x="40" y="44" font-size="24" font-weight="700" fill="{INK}">Table 1 (d = 64), reproduced on an A100</text>',
         f'<text x="40" y="70" font-size="15" fill="{GRAPHITE}">Batch 4, 12 heads, causal, BF16. Filled dots and lines: '
         'our run. Rings: the paper. Both axes are logarithmic.</text>']
    lx = 40
    for _, label, color in METHODS:
        s.append(f'<circle cx="{lx + 6}" cy="88" r="5" fill="{color}"/>')
        s.append(f'<text x="{lx + 18}" y="93" font-size="15" fill="{INK}">{label}</text>')
        lx += 30 + 9 * len(label) + 20
    s.append(f'<circle cx="{lx + 6}" cy="88" r="6" fill="none" stroke="{GRAPHITE}" stroke-width="1.5"/>')
    s.append(f'<text x="{lx + 18}" y="93" font-size="15" fill="{INK}">paper</text>')
    lx += 90
    s.append(f'<path d="M{lx},{82} L{lx + 12},{94} M{lx + 12},{82} L{lx},{94}" stroke="{GRAPHITE}" stroke-width="2.5"/>')
    s.append(f'<text x="{lx + 20}" y="93" font-size="15" fill="{INK}">out of memory</text>')
    panel(s, data, 100, "Peak GPU memory", "mib", "paperMib", 1 / 1024, [0.1, 1, 10, 100], " GB")
    panel(s, data, 560, "Time per step", "ms", "paperMs", 1, [1, 10, 100, 1000], " ms")
    s.append(f'<text x="40" y="{H - 14}" font-size="13" fill="{GRAPHITE}">GB here is GiB (MiB / 1024), as in the '
             'paper. Source: results/nvidia_a100_sxm4_80gb.json; see REPORT.md.</text>')
    s.append("</svg>")
    OUT.write_text("\n".join(s) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(HERE.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
