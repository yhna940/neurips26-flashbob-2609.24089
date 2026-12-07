"""The explainer's figure videos, drawn with Manim (Community Edition).

Mech        what each method keeps for one second-order step: PyTorch math
            fills and keeps the N x N tiles; FlashBoB's pass 1 sweeps each row
            of tiles on chip into alpha, E and the Q and dO gradients, and
            pass 2 sweeps each column into the K and V gradients
            (row_pass_body and col_pass_body in the authors' kernels/common.py).
TwoNumbers  why two numbers per row are enough, on one sample row of six
            entries: softmax couples a row only through row sums, D in the
            first backward and alpha and E in the second.

Render with explainer/render_media.sh.
"""

from __future__ import annotations

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Create, FadeIn, FadeOut, FadeTransform, LaggedStartMap, Line, Rectangle,
                   RoundedRectangle, Scene, Square, VGroup, Write)

from mstyle import BG, FLASHBOB, GRAY, GREEN, LABEL, MATH, MATHSDPA, PANEL, WHITE, txt


def tri_grid(n: int, cell: float) -> VGroup:
    """A causal (lower-triangular) grid of tiles; tile.rc = (row, column)."""
    tiles = VGroup()
    for r in range(n):
        for c in range(r + 1):
            t = Square(side_length=cell * 0.86, stroke_color=GRAY, stroke_width=1.5, fill_opacity=0)
            t.move_to([c * cell, -r * cell, 0])
            t.rc = (r, c)
            tiles.add(t)
    return tiles


class Mech(Scene):
    def construct(self):
        self.camera.background_color = BG
        B, CELL = 8, 0.5
        title = txt("One second-order attention step, tile by tile", 28, WHITE, "BOLD").to_edge(UP, buff=0.35)
        grid = tri_grid(B, CELL).move_to([-2.6, -0.35, 0])
        cols = txt("key blocks", 17, GRAY).next_to(grid, UP, buff=0.15)
        rows = txt("query blocks", 17, GRAY).rotate(np.pi / 2).next_to(grid, LEFT, buff=0.15)
        meter = Rectangle(width=0.6, height=4.0, stroke_color=LABEL, stroke_width=1.5).move_to([6.05, -0.6, 0])
        meter_lab = txt("kept in\nGPU memory", 16, GRAY).next_to(meter, DOWN, buff=0.12)

        def level(h: float, color: str) -> Rectangle:
            return Rectangle(width=0.5, height=max(h, 0.02), stroke_width=0, fill_color=color, fill_opacity=0.9) \
                .move_to(meter.get_bottom() + UP * 0.05, aligned_edge=DOWN)

        fill = level(0.02, MATHSDPA)
        name = txt("PyTorch math", 24, MATHSDPA, "BOLD").move_to([1.9, 2.35, 0], aligned_edge=LEFT)
        note = txt("builds every tile of the attention\nmatrix and keeps it for the\nsecond backward", 18, LABEL) \
            .next_to(name, DOWN, buff=0.2, aligned_edge=LEFT)
        self.play(Write(title), FadeIn(VGroup(grid, cols, rows, meter, meter_lab, fill)), run_time=1.0)
        self.play(FadeIn(name), FadeIn(note), run_time=0.5)
        steps = len(grid)
        anims = []
        for i, t in enumerate(grid):
            anims.append(t.animate.set_fill(MATHSDPA, 0.8).set_stroke(MATHSDPA))
        self.play(LaggedStartMap(lambda a: a, anims, lag_ratio=0.12),
                  fill.animate.become(level(3.9, MATHSDPA)), run_time=2.4)
        size = txt("N × N", 20, MATHSDPA, "BOLD").next_to(meter, LEFT, buff=0.15).align_to(meter, DOWN)
        self.play(FadeIn(size), run_time=0.3)
        self.wait(1.2)

        # FlashBoB: reset, then the two passes.
        name2 = txt("FlashBoB", 24, FLASHBOB, "BOLD").move_to(name, aligned_edge=LEFT)
        chip = Square(side_length=0.9, stroke_color=LABEL, stroke_width=1.5).move_to([2.6, -0.6, 0])
        chip_lab = txt("on chip", 17, GRAY).next_to(chip, UP, buff=0.12)
        chip_tile = Square(side_length=0.55, stroke_width=0, fill_color=FLASHBOB, fill_opacity=0).move_to(chip)
        pairs = VGroup(*[VGroup(*[Square(side_length=0.2, stroke_color=GRAY, stroke_width=1.2) for _ in range(2)])
                         .arrange(RIGHT, buff=0.05).move_to([grid.get_right()[0] + 0.45, grid[0].get_y() - r * CELL, 0])
                         for r in range(B)])
        pair_lab = txt("α, E", 15, GRAY).next_to(pairs, UP, buff=0.12)
        qd = VGroup(*[Rectangle(width=0.55, height=0.16, stroke_color=GRAY, stroke_width=1.2)
                      .next_to(pairs[r], RIGHT, buff=0.15) for r in range(B)])
        qd_lab = txt("Q, dO", 15, GRAY).next_to(qd, UP, buff=0.12)
        kv = VGroup(*[Rectangle(width=0.16, height=0.3, stroke_color=GRAY, stroke_width=1.2)
                      .move_to([grid[0].get_x() + c * CELL, grid.get_bottom()[1] - 0.35, 0]) for c in range(B)])
        kv_lab = txt("K, V grads", 17, GRAY).next_to(kv, DOWN, buff=0.1)
        self.play(FadeOut(VGroup(name, note, size)),
                  *[t.animate.set_fill(MATHSDPA, 0).set_stroke(GRAY) for t in grid],
                  fill.animate.become(level(0.02, FLASHBOB)), run_time=0.7)
        p1 = txt("pass 1: sweep each row,\nsum it into α and E", 18, LABEL).next_to(name2, DOWN, buff=0.2, aligned_edge=LEFT)
        self.play(FadeIn(VGroup(name2, chip, chip_lab, chip_tile, pairs, pair_lab, qd, qd_lab, kv, kv_lab, p1)),
                  run_time=0.6)
        by_rc = {t.rc: t for t in grid}

        def visit(t, last):
            anims = [t.animate.set_fill(FLASHBOB, 0.9).set_stroke(FLASHBOB), chip_tile.animate.set_fill(FLASHBOB, 0.9)]
            if last is not None:
                anims.append(last.animate.set_fill(FLASHBOB, 0).set_stroke(GRAY))
            self.play(*anims, run_time=0.05)
            return t

        last = None
        for r in range(B):
            for c in range(r + 1):
                last = visit(by_rc[(r, c)], last)
            self.play(pairs[r].animate.set_fill(FLASHBOB, 0.9).set_stroke(FLASHBOB),
                      qd[r].animate.set_fill(FLASHBOB, 0.9).set_stroke(FLASHBOB), run_time=0.1)
        p2 = txt("pass 2: sweep each column,\nuse α and E to finish\nthe K and V gradients", 18, LABEL) \
            .move_to(p1, aligned_edge=UP + LEFT)
        self.play(FadeTransform(p1, p2), run_time=0.4)
        for c in range(B):
            for r in range(c, B):
                last = visit(by_rc[(r, c)], last)
            self.play(kv[c].animate.set_fill(FLASHBOB, 0.9).set_stroke(FLASHBOB), run_time=0.1)
        self.play(last.animate.set_fill(FLASHBOB, 0).set_stroke(GRAY), chip_tile.animate.set_fill(FLASHBOB, 0),
                  fill.animate.become(level(0.18, FLASHBOB)), run_time=0.4)
        end = txt("2 numbers\nper row", 18, FLASHBOB, "BOLD").next_to(meter, LEFT, buff=0.15).align_to(meter, DOWN)
        tail = txt("Nothing of size N × N is stored, so memory grows linearly with N.", 20, LABEL).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(end), FadeIn(tail), run_time=0.5)
        self.wait(3)


class TwoNumbers(Scene):
    """Bars are one row's entries; every sum over the row is drawn as lines into one number."""

    def construct(self):
        self.camera.background_color = BG
        rng = np.random.default_rng(7)
        s = rng.normal(0, 1, 6)
        P = np.exp(s) / np.exp(s).sum()           # one row of softmax probabilities
        dP = rng.normal(0, 1, 6)                  # gradient reaching P
        D = float((P * dP).sum())
        F = rng.normal(0, 1, 6)                   # gradient reaching dS in the second backward
        C = rng.normal(0, 0.5, 6)                 # from the incoming gradient for dV
        alpha = float((P * F).sum())
        Pbar = C + F * (dP - D) - alpha * dP      # gradient reaching P (Pbar_mn in col_pass_body)
        E = float((P * Pbar).sum())

        X = [-4.2 + i * 0.95 for i in range(6)]
        title = txt("Why two numbers per row are enough", 28, WHITE, "BOLD").to_edge(UP, buff=0.35)
        self.play(Write(title), run_time=0.8)

        def bars(vals, y, color, label, scale=0.9):
            g = VGroup(*[Rectangle(width=0.5, height=max(abs(v) * scale, 0.03), stroke_width=0, fill_color=color,
                                   fill_opacity=0.85).move_to([x, y, 0], aligned_edge=DOWN if v >= 0 else UP)
                         for x, v in zip(X, vals)])
            base = Line([X[0] - 0.4, y, 0], [X[-1] + 0.4, y, 0], stroke_color="#404040", stroke_width=1.5)
            lab = txt(label, 18, color).move_to([-6.9, y + 0.15, 0], aligned_edge=LEFT)
            return VGroup(base, g, lab)

        def fan_in(rows: list[VGroup], node_pos, node_text, color):
            node = RoundedRectangle(width=3.0, height=0.62, corner_radius=0.1, stroke_color=color, stroke_width=2,
                                    fill_color=PANEL, fill_opacity=1).move_to(node_pos)
            label = txt(node_text, 19, color).move_to(node)
            lines = VGroup(*[Line(b.get_top() if b.get_y() >= r[0].get_y() else b.get_bottom(), node.get_left(),
                                  stroke_color=color, stroke_width=1.2, stroke_opacity=0.6)
                             for r in rows for b in r[1]])
            return lines, VGroup(node, label)

        # First backward: the row meets in one sum, D.
        h1 = txt("First backward:  dS = P · (dP − D)", 22, MATH).move_to([0, 2.55, 0])
        rP = bars(P, 1.25, FLASHBOB, "P (softmax row)", 2.4)
        rdP = bars(dP, -0.35, GRAY, "dP", 0.55)
        self.play(FadeIn(h1), FadeIn(rP), FadeIn(rdP), run_time=0.8)
        lines, node = fan_in([rP, rdP], [3.3, 0.45, 0], f"D = Σ P·dP = {D:.3f}", MATH)
        self.play(Create(lines), FadeIn(node), run_time=1.0)
        n1 = txt("Every entry uses only its own P, dP and this one row number.", 19, LABEL).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(n1), run_time=0.4)
        self.wait(1.6)
        self.play(FadeOut(VGroup(lines, node, rdP, n1, h1)), run_time=0.5)

        # Second backward: two row sums, alpha and E.
        h2 = txt("Second backward: going back through that formula", 22, MATH).move_to([0, 2.55, 0])
        rF = bars(F, -0.35, GRAY, "F (gradient for dS)", 0.55)
        self.play(FadeIn(h2), FadeIn(rF), run_time=0.6)
        l_a, n_a = fan_in([rP, rF], [3.3, 0.85, 0], f"α = Σ P·F = {alpha:.3f}", FLASHBOB)
        self.play(Create(l_a), FadeIn(n_a), run_time=1.0)
        na = txt("α: the gradient into D, one number\nbecause D was one sum", 16, GRAY).next_to(n_a, DOWN, buff=0.1)
        self.play(FadeIn(na), run_time=0.4)
        self.wait(1.0)
        rPb = bars(Pbar, -2.0, GRAY, "P̄ (gradient for P)", 0.55)
        self.play(FadeOut(l_a), FadeIn(rPb), run_time=0.5)
        l_e, n_e = fan_in([rP, rPb], [3.3, -1.15, 0], f"E = Σ P·P̄ = {E:.3f}", FLASHBOB)
        self.play(Create(l_e), FadeIn(n_e), run_time=1.0)
        ne = txt("E: back through the softmax itself", 16, GRAY).next_to(n_e, DOWN, buff=0.1)
        self.play(FadeIn(ne), run_time=0.4)
        self.wait(1.0)
        tail = VGroup(txt("Every other term uses one entry alone. With α and E per row,", 20, LABEL),
                      txt("any tile can be finished on its own: 2N numbers instead of N × N.", 20, GREEN)) \
            .arrange(DOWN, buff=0.08).to_edge(DOWN, buff=0.25)
        self.play(FadeOut(l_e), FadeIn(tail), run_time=0.6)
        self.wait(3)
