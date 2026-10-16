"""Scene 3 — GeoShapley / XGeoML: ML kernels + post-hoc explanation, and why it is slow."""

import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403


class S3MLExplain(LCMIScene):
    def construct(self):
        self.title_card("03", "GeoShapley / XGeoML", "ML kernels — explained after the fact")

        # --- black-box model --------------------------------------------------
        box = RoundedRectangle(width=3.4, height=2.2, corner_radius=0.15, color=FG, stroke_width=2,
                               fill_color="#111111", fill_opacity=1)
        box_t = VGroup(T("ML model", 32, FG, weight=BOLD), T("XGBoost · RF · NN", 22, MUTED)).arrange(DOWN, buff=0.15).move_to(box)
        model = VGroup(box, box_t).shift(UP * 0.6)
        ins = VGroup(*[T(s, 26, c) for s, c in [("x₁", CYAN), ("x₂", AMBER), ("x₃", VIOLET), ("(u, v)", GOOD)]])
        ins.arrange(DOWN, buff=0.35).next_to(box, LEFT, buff=1.6)
        arrows_in = VGroup(*[Arrow(t.get_right(), box.get_left(), buff=0.15, stroke_width=2.5, color=MUTED) for t in ins])
        out = T("ŷ", 34, FG).next_to(box, RIGHT, buff=1.4)
        arrow_out = Arrow(box.get_right(), out.get_left(), buff=0.15, stroke_width=2.5, color=MUTED)

        self.play(FadeIn(model, scale=0.9))
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in ins], lag_ratio=0.15), LaggedStart(*[GrowArrow(a) for a in arrows_in], lag_ratio=0.15))
        self.play(GrowArrow(arrow_out), FadeIn(out))
        self.say("Location enters as a feature: ML learns nonlinear, spatially varying effects ✓", wait=1.4)

        # --- post-hoc Shapley: coalitions per location ------------------------
        players = ["x₁", "x₂", "x₃", "GEO"]
        p = len(players)
        tiles = VGroup()
        for size in range(p + 1):
            row = VGroup()
            for comb in combinations(range(p), size):
                sq = VGroup(*[
                    Square(0.16, stroke_width=0, fill_opacity=1,
                           fill_color=([CYAN, AMBER, VIOLET, GOOD][m] if m in comb else DIM))
                    for m in range(p)
                ]).arrange(RIGHT, buff=0.03)
                row.add(SurroundingRectangle(sq, buff=0.05, color=MUTED, stroke_width=1).add(sq))
            row.arrange(RIGHT, buff=0.15)
            tiles.add(row)
        tiles.arrange(DOWN, buff=0.18).move_to(RIGHT * 2.8 + DOWN * 0.4)
        tiles_lbl = T(f"per location: 2^{p} = {2 ** p} coalitions", 22, MUTED).next_to(tiles, UP, buff=0.25)

        self.play(VGroup(model, ins, arrows_in, arrow_out, out).animate.scale(0.7).to_edge(LEFT, buff=0.4).shift(UP * 0.6))
        self.say("But the explanation comes afterwards: Shapley values for every location")
        self.play(FadeIn(tiles_lbl))
        flat = [t for row in tiles for t in row]
        self.play(LaggedStart(*[FadeIn(t, scale=0.6) for t in flat], lag_ratio=0.08), run_time=1.8)
        calls = T("each coalition → many model calls over background samples", 22, AMBER).next_to(tiles, DOWN, buff=0.3)
        if calls.get_right()[0] > 6.8:
            calls.shift(LEFT * (calls.get_right()[0] - 6.8))
        self.play(FadeIn(calls))
        self.play(LaggedStart(*[Indicate(t, color=AMBER, scale_factor=1.15) for t in flat], lag_ratio=0.05), run_time=2.0)
        f_cost = F(
            r"\text{cost} \;\propto\; n \times 2^{p+1} \times \text{(model calls)}",
            "cost ∝ n × 2^(p+1) × (model calls)",
            34,
        ).to_edge(UP, buff=0.45)
        self.play(Write(f_cost))
        self.wait(1)

        # --- scaling bars ------------------------------------------------------
        self.play(FadeOut(VGroup(model, ins, arrows_in, arrow_out, out, tiles, tiles_lbl, calls)), f_cost.animate.scale(0.75).to_corner(UL, buff=0.4))
        base = Line(LEFT * 4.5, RIGHT * 4.5, color=MUTED, stroke_width=2).shift(DOWN * 2.3)
        self.play(Create(base))
        ns = ["10³", "10⁴", "10⁵", "10⁶"]
        heights = [0.04, 0.4, 4.0, 40.0]  # cost ∝ n (relative); the last bar leaves the screen
        bars = VGroup()
        labels = VGroup()
        for k, (lab, h) in enumerate(zip(ns, heights)):
            x = -3.3 + k * 2.2
            bar = Rectangle(width=1.0, height=h, stroke_width=0, fill_color=AMBER if k < 3 else BAD, fill_opacity=0.9)
            bar.move_to([x, base.get_y() + h / 2, 0])
            bars.add(bar)
            labels.add(T(f"n = {lab}", 24, FG).next_to([x, base.get_y(), 0], DOWN, buff=0.2))
        self.play(FadeIn(labels))
        for k in range(3):
            self.play(GrowFromEdge(bars[k], DOWN), run_time=0.6)
        self.play(GrowFromEdge(bars[3], DOWN), run_time=1.2)
        off = VGroup(Arrow(DOWN * 0.1, UP * 0.9, color=BAD, stroke_width=5), T("×10 again … and again", 24, BAD)).arrange(RIGHT, buff=0.2)
        off.next_to(bars[3], LEFT, buff=0.3).to_edge(UP, buff=1.4)
        self.play(FadeIn(off))
        note = T("relative cost (illustrative), linear in n before any extra growth of the background set", 18, MUTED)
        note.next_to(labels, DOWN, buff=0.2)
        self.play(FadeIn(note))
        self.say("Post-hoc explanation is the bottleneck: infeasible at millions of points", color=BAD, wait=1.8)

        # --- the pivot --------------------------------------------------------
        self.play(*[FadeOut(m) for m in [base, bars, labels, off, note, f_cost, self.caption]])
        self.caption = None
        q = VGroup(
            T("Do we need to explain a black box at all?", 34, FG, weight=BOLD),
            T("Or can we measure local dependence directly —", 28, MUTED),
            T("with information theory.", 34, AMBER, weight=BOLD),
        ).arrange(DOWN, buff=0.3)
        self.play(Write(q[0]))
        self.play(FadeIn(q[1], shift=UP * 0.15))
        self.play(FadeIn(q[2], scale=1.1))
        self.wait(2)
        self.clear_all()
