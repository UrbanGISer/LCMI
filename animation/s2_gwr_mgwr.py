"""Scene 2 — GWR / MGWR: local, but the kernel is linear."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403


class S2GWR(LCMIScene):
    def construct(self):
        d = toy()
        N, X, B, nn_idx = d["N"], d["X"], d["B"], d["nn_idx"]
        rng = np.random.default_rng(11)

        self.title_card("02", "GWR / MGWR", "Local regressions — with a linear kernel")

        # --- map of locations (dimmed) --------------------------------------
        grid = CellGrid(np.zeros((N, N)), lambda v: ManimColor(DIM), side=4.6).shift(LEFT * 3.3 + DOWN * 0.1)
        self.play(FadeIn(grid, lag_ratio=0.002), run_time=1.0)

        axes = Axes(
            x_range=[-3, 3, 1], y_range=[-3, 3, 1], x_length=4.6, y_length=4.0,
            axis_config={"include_tip": False, "color": MUTED, "stroke_width": 1.5},
        ).shift(RIGHT * 3.2 + DOWN * 0.1)
        xl = T("x₂", 22, MUTED).next_to(axes.x_axis, RIGHT, buff=0.1)
        yl = T("y (partial)", 22, MUTED).next_to(axes.y_axis, UP, buff=0.1)
        self.play(Create(axes), FadeIn(xl), FadeIn(yl))

        def neighbourhood(r, c):
            i = r * N + c
            idx = nn_idx[i]
            focal = Square(grid.step * 1.1, stroke_width=0, fill_color=AMBER, fill_opacity=1).move_to(grid.cell(r, c))
            cells = VGroup(*[
                Square(grid.step * 0.88, stroke_width=0, fill_color=AMBER, fill_opacity=0.45).move_to(grid.cell_i(m))
                for m in idx[1:]
            ])
            radius = max(np.linalg.norm(grid.cell_i(m).get_center() - grid.cell(r, c).get_center()) for m in idx) + grid.step * 0.5
            ring = Circle(radius=radius, color=AMBER, stroke_width=2).move_to(grid.cell(r, c))
            # local data: x2 vs partial y, true shape is tanh scaled by β2 at this location
            x = np.clip(X[idx, 1], -2.9, 2.9)
            amp = 1.25
            yv = np.clip(B[i, 1] * amp * np.tanh(1.5 * x) + 0.3 * rng.normal(size=len(x)), -2.9, 2.9)
            dots = VGroup(*[Dot(axes.c2p(a, b), radius=0.04, color=FG) for a, b in zip(x, yv)])
            slope, icpt = np.polyfit(x, yv, 1)
            t_lim = 3.0 if abs(slope) < 1e-9 else min(3.0, (2.95 - abs(icpt)) / abs(slope))
            line = Line(axes.c2p(-t_lim, icpt - slope * t_lim), axes.c2p(t_lim, icpt + slope * t_lim), color=BAD, stroke_width=4)
            truth = axes.plot(lambda t: B[i, 1] * amp * np.tanh(1.5 * t), x_range=[-3, 3], color=GOOD, stroke_width=4)
            truth = DashedVMobject(truth, num_dashes=40)
            return VGroup(ring, cells, focal), dots, line, truth, slope

        # --- focal location 1 (inside the hotspot) ----------------------------
        hood, dots, line, truth, s1 = neighbourhood(*FOCAL_RC)
        self.play(FadeIn(hood[2], scale=1.6))
        self.play(Create(hood[0]), FadeIn(hood[1], lag_ratio=0.01), run_time=1.2)
        self.say("GWR: around each location i, fit a weighted regression on its neighbours")
        self.play(LaggedStart(*[GrowFromCenter(p) for p in dots], lag_ratio=0.01), run_time=1.0)
        f_gwr = F(
            r"\hat\beta(u_i,v_i) = (X^\top W_i X)^{-1} X^\top W_i\, y",
            "β̂(uᵢ,vᵢ) = (XᵀWᵢX)⁻¹ XᵀWᵢ y",
            32,
        ).to_edge(UP, buff=0.45)
        self.play(Write(f_gwr))
        self.play(Create(line), run_time=0.8)
        slope_txt = T(f"β̂ = {s1:.2f}", 24, BAD).next_to(axes, UP, buff=0.05).align_to(axes, RIGHT)
        self.play(FadeIn(slope_txt))
        self.wait(0.6)

        # --- the kernel is linear -------------------------------------------
        self.play(Create(truth), run_time=1.0)
        lbl_true = T("true f(x): saturating", 20, GOOD).next_to(axes, DOWN, buff=0.15).align_to(axes, LEFT)
        lbl_fit = T("GWR fit: straight line", 20, BAD).next_to(lbl_true, RIGHT, buff=0.4)
        self.play(FadeIn(lbl_true), FadeIn(lbl_fit))
        self.say("The local model is still y = Xβ: a straight line can't bend", color=BAD, wait=1.4)

        # --- move to another location ----------------------------------------
        hood2, dots2, line2, truth2, s2 = neighbourhood(N - 5, N - 6)
        slope_txt2 = T(f"β̂ = {s2:.2f}", 24, BAD).move_to(slope_txt)
        self.play(
            Transform(hood, hood2), Transform(dots, dots2), Transform(line, line2),
            Transform(truth, truth2), Transform(slope_txt, slope_txt2), run_time=1.6,
        )
        self.say("Slope changes over space ✓ — functional form fixed to linear ✗", wait=1.4)

        # --- MGWR: one bandwidth per variable --------------------------------
        self.play(FadeOut(VGroup(dots, line, truth, slope_txt, lbl_true, lbl_fit)), FadeOut(hood[1]))
        centre = hood[2].get_center()
        rings = VGroup(*[
            Circle(radius=rad, color=VAR_COLORS[j], stroke_width=2.5).move_to(centre)
            for j, rad in enumerate([0.55, 1.05, 1.7])
        ])
        rlabels = VGroup(*[
            T(f"bw{['₁', '₂', '₃'][j]}", 20, VAR_COLORS[j]).next_to(rings[j], UR, buff=-0.15) for j in range(3)
        ])
        f_mgwr = F(
            r"y_i = \sum_j \beta_j^{(bw_j)}(u_i,v_i)\, x_{ij}",
            "yᵢ = Σⱼ βⱼ^(bwⱼ)(uᵢ,vᵢ) · xᵢⱼ",
            32,
        ).move_to(f_gwr)
        self.play(ReplacementTransform(hood[0], rings[2]), FadeIn(rings[:2]), FadeIn(rlabels), TransformMatchingShapes(f_gwr, f_mgwr))
        self.say("MGWR: each variable gets its own bandwidth (scale) — still linear in xⱼ", wait=1.2)

        # --- cost ------------------------------------------------------------
        self.play(FadeOut(axes), FadeOut(xl), FadeOut(yl))
        cost = VGroup(
            T("n local fits × weights over n points  →  ~ O(n²) per bandwidth", 24),
            T("MGWR: × back-fitting iterations × bandwidth search", 24, MUTED),
            T("Linear kernel: can't see thresholds, saturation, U-shapes", 24, BAD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).shift(RIGHT * 3.0)
        for line_ in cost:
            line_.scale_to_fit_width(min(line_.width, 6.2))
        self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.2) for c in cost], lag_ratio=0.5), run_time=2.0)
        self.wait(2)
        self.clear_all()
