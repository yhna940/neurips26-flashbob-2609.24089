"""The scene behind explainer/hero.gif, drawn with Manim (Community Edition).

Part 1 shows what each method keeps in GPU memory for the second backward of
attention: PyTorch's math path stores the N x N attention matrix (and several
derivatives of it); FlashBoB rebuilds small tiles on chip and keeps two
numbers per row (alpha and E in the authors' kernels). Part 2 is the measured
peak memory of one second-order step on the A100 80GB as N doubles, from
data.js: PyTorch math runs out of memory at N = 8,192, FlashBoB reaches
32,768. Part 3 is the measured result at N = 4,096.

Render with explainer/render_hero.sh, which runs Manim in Docker and converts
the video to hero.gif.
"""

from __future__ import annotations

import json
from pathlib import Path

from manim import (DOWN, LEFT, RIGHT, UP, Create, DashedLine, FadeIn, FadeOut, LaggedStartMap, Line,
                   Rectangle, Scene, Square, Text, Transform, VGroup, Write)

BG = "#1c1c1c"
TEAL = "#14b8a6"     # FlashBoB
YELLOW = "#fbbf24"   # PyTorch math
RED = "#ef4444"      # out of memory
GRAY = "#9ca3af"
LABEL = "#e5e5e5"
FONT = "DejaVu Sans"

HERE = Path(__file__).resolve().parent


def load() -> dict:
    text = (HERE / "data.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def txt(s: str, size: float = 24, color: str = LABEL, weight: str = "NORMAL") -> Text:
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


def tri_grid(n: int, cell: float, color: str) -> VGroup:
    """A causal (lower-triangular) grid of n x n tiles, rows top to bottom."""
    tiles = VGroup()
    for r in range(n):
        for c in range(r + 1):
            t = Square(side_length=cell * 0.86, stroke_color=color, stroke_width=1.5, fill_opacity=0)
            t.move_to([c * cell, -r * cell, 0])
            t.rc = (r, c)
            tiles.add(t)
    return tiles


class Hero(Scene):
    def construct(self):
        self.camera.background_color = BG
        data = load()
        cells = {(c["method"], c["n"]): c for c in data["cells"]}
        ns = data["lengths"]
        gb = lambda mib: mib / 1024  # noqa: E731  (GiB, as the paper's "GB")

        # ---- 1. What each method keeps.
        title = txt("Differentiating attention twice: what stays in memory?", 30, "#ffffff", "BOLD").to_edge(UP, buff=0.4)
        B, CELL = 8, 0.34
        left = tri_grid(B, CELL, GRAY).move_to([-3.6, -0.35, 0])
        right = tri_grid(B, CELL, GRAY).move_to([1.6, -0.35, 0])
        l_name = txt("PyTorch math", 26, YELLOW, "BOLD").next_to(left, UP, buff=0.35)
        r_name = txt("FlashBoB", 26, TEAL, "BOLD").next_to(right, UP, buff=0.35)
        pairs = VGroup(*[
            VGroup(*[Square(side_length=0.2, stroke_color=GRAY, stroke_width=1.5) for _ in range(2)]).arrange(RIGHT, buff=0.06)
            .move_to([right.get_right()[0] + 0.55, right[0].get_y() - r * CELL, 0])
            for r in range(B)
        ])
        pair_label = txt("α, E", 20, GRAY).next_to(pairs, UP, buff=0.18)
        chip = Square(side_length=1.0, stroke_color=LABEL, stroke_width=1.5).move_to([5.6, 0.6, 0])
        chip_label = txt("on chip", 20, GRAY).next_to(chip, UP, buff=0.15)
        chip_tile = Square(side_length=CELL * 0.86 * 1.6, stroke_width=0, fill_color=TEAL, fill_opacity=0).move_to(chip)
        l_note = txt("stores the N × N matrix", 22, LABEL).next_to(left, DOWN, buff=0.4)
        r_note = txt("keeps 2 numbers per row", 22, LABEL).next_to(VGroup(right, pairs), DOWN, buff=0.4)

        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(VGroup(left, right, l_name, r_name, pairs, pair_label, chip, chip_label)), run_time=0.8)
        # PyTorch fills the whole matrix and keeps it; FlashBoB sweeps tiles through the chip, row by row.
        self.play(LaggedStartMap(lambda t: t.animate.set_fill(YELLOW, 0.75).set_stroke(YELLOW), left, lag_ratio=0.04),
                  run_time=2.2)
        self.play(FadeIn(l_note), run_time=0.4)
        hi = None
        for r in range(B):
            row = [t for t in right if t.rc[0] == r]
            for t in row:
                anims = [t.animate.set_fill(TEAL, 0.9).set_stroke(TEAL), chip_tile.animate.set_fill(TEAL, 0.9)]
                if hi is not None:
                    anims.append(hi.animate.set_fill(TEAL, 0).set_stroke(GRAY))
                self.play(*anims, run_time=0.045)
                hi = t
            self.play(pairs[r].animate.set_fill(TEAL, 0.9).set_stroke(TEAL), run_time=0.12)
        self.play(hi.animate.set_fill(TEAL, 0).set_stroke(GRAY), chip_tile.animate.set_fill(TEAL, 0),
                  FadeIn(r_note), run_time=0.4)
        self.wait(1.2)

        # ---- 2. What that means as N grows (measured, A100 80GB).
        self.play(FadeOut(VGroup(left, right, l_name, r_name, pairs, pair_label, chip, chip_label, chip_tile,
                                 l_note, r_note)),
                  Transform(title, txt("Peak memory of one second-order step, A100 80GB", 30, "#ffffff", "BOLD")
                            .to_edge(UP, buff=0.4)), run_time=0.8)
        base, top, cap = -2.75, 1.85, 80.0
        unit = (top - base) / cap
        xs = [-5.2 + i * 1.45 for i in range(len(ns))]
        axis = Line([-6.1, base, 0], [6.3, base, 0], stroke_color=GRAY, stroke_width=2)
        wall = DashedLine([-6.1, top, 0], [6.3, top, 0], stroke_color=RED, stroke_width=2, dash_length=0.12)
        wall_label = txt("80 GB: all of the GPU's memory", 20, RED).next_to(wall, UP, buff=0.08).to_edge(RIGHT, buff=0.5)
        n_labels = VGroup(*[txt(f"{n:,}", 18, GRAY).move_to([x, base - 0.28, 0]) for n, x in zip(ns, xs)])
        n_title = txt("sequence length N", 18, GRAY).next_to(n_labels, DOWN, buff=0.12)
        legend = VGroup(
            VGroup(Square(0.22, fill_color=YELLOW, fill_opacity=0.9, stroke_width=0), txt("PyTorch math", 20)).arrange(RIGHT, buff=0.12),
            VGroup(Square(0.22, fill_color=TEAL, fill_opacity=0.9, stroke_width=0), txt("FlashBoB", 20)).arrange(RIGHT, buff=0.12),
        ).arrange(RIGHT, buff=0.5).next_to(title, DOWN, buff=0.3).to_edge(LEFT, buff=0.6)
        self.play(Create(axis), Create(wall), FadeIn(wall_label), FadeIn(n_labels), FadeIn(n_title), FadeIn(legend),
                  run_time=0.8)

        def bar(x: float, h: float, color: str) -> Rectangle:
            return Rectangle(width=0.5, height=max(h, 0.02), stroke_width=0, fill_color=color, fill_opacity=0.9) \
                .move_to([x, base, 0], aligned_edge=DOWN)

        for i, (n, x) in enumerate(zip(ns, xs)):
            mc, bc = cells.get(("math-sdpa", n), {"status": "absent"}), cells[("bob", n)]
            b_bar = bar(x + 0.28, gb(bc["mib"]) * unit, TEAL)
            b_val = txt(f"{gb(bc['mib']):.1f}", 16, TEAL).next_to(b_bar, UP, buff=0.06)
            anims = [FadeIn(b_bar, shift=UP * 0.1), FadeIn(b_val)]
            if mc["status"] == "ok":
                m_bar = bar(x - 0.28, gb(mc["mib"]) * unit, YELLOW)
                m_val = txt(f"{gb(mc['mib']):.1f}", 16, YELLOW).next_to(m_bar, UP, buff=0.06)
                anims += [FadeIn(m_bar, shift=UP * 0.1), FadeIn(m_val)]
                self.play(*anims, run_time=0.55)
            elif mc["status"] == "oom":  # the first OOM; larger N were not run
                # The bar that would be needed runs into the wall: show it hit, then turn into an X.
                m_bar = bar(x - 0.28, top - base + 0.35, RED)
                self.play(*anims, FadeIn(m_bar, shift=UP * 0.4), run_time=0.6)
                cross = VGroup(Line([-0.25, -0.25, 0], [0.25, 0.25, 0]), Line([-0.25, 0.25, 0], [0.25, -0.25, 0])) \
                    .set_stroke(RED, 6).move_to([x - 0.28, base + 0.45, 0])
                oom = txt("out of memory", 18, RED, "BOLD").next_to(cross, UP, buff=0.15).shift(RIGHT * 0.45)
                self.play(FadeOut(m_bar), FadeIn(cross), FadeIn(oom), run_time=0.5)
                self.wait(0.5)
            else:
                self.play(*anims, run_time=0.55)
        self.wait(0.8)

        # ---- 3. The measured result.
        m4, b4 = cells[("math-sdpa", 4096)], cells[("bob", 4096)]
        b_last = cells[("bob", ns[-1])]
        result = VGroup(
            txt(f"At N = 4,096: {gb(b4['mib']):.1f} GB instead of {gb(m4['mib']):.1f} GB, "
                f"and {m4['ms'] / b4['ms']:.0f}× faster.", 26, "#ffffff", "BOLD"),
            txt(f"FlashBoB runs to N = {ns[-1]:,} in {gb(b_last['mib']):.1f} GB. Exact, not approximated.", 22, LABEL),
        ).arrange(DOWN, buff=0.18).move_to([0, 0.75, 0])
        panel = Rectangle(width=result.width + 0.6, height=result.height + 0.45, stroke_width=0,
                          fill_color=BG, fill_opacity=0.92).move_to(result)
        self.play(FadeIn(panel), FadeIn(result, shift=UP * 0.15), run_time=0.8)
        self.wait(3)
