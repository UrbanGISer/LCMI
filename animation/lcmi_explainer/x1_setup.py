"""X1 — The Case-1 benchmark: β maps and nonlinear shapes."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcommon import *  # noqa: E402,F403


class X1Setup(LCMIExplainer):
    def construct(self):
        d = load()
        N, X, B = d["N"], d["X"], d["B"]

        with self.beat("setup_intro"):
            big = T("LCMI", 96, AMBER, weight=BOLD)
            full = T("Local Conditional Mutual Information", 36, FG)
            sub = T("mapping spatially varying effects — at the scale of millions", 24, MUTED)
            VGroup(big, full, sub).arrange(DOWN, buff=0.35).shift(UP * 0.4)
            self.play(Write(big), run_time=1.2)
            self.play(FadeIn(full, shift=UP * 0.2))
            self.play(FadeIn(sub))
        self.play(FadeOut(VGroup(big, full, sub)))

        # three covariate maps (pure noise)
        with self.beat("setup_grid"):
            xs = Group(*[
                map_panel(to_map(X[:, j], N), f"X{SUBS_IDX[j]} ~ N(0, 1)", VAR_COLORS[j], kind="div", vmax=2.5)
                for j in range(3)
            ]).arrange(RIGHT, buff=0.6).shift(UP * 0.3)
            n_lbl = T("100 × 100 grid  ·  n = 10 000 locations", 26, FG).next_to(xs, DOWN, buff=0.35)
            self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in xs], lag_ratio=0.25), run_time=1.6)
            self.play(Write(n_lbl))

        # true β surfaces
        with self.beat("setup_beta"):
            names = ["gradient", "hotspot", "checkerboard"]
            bs = Group(*[
                map_panel(to_map(B[:, j], N), f"β{SUBS_IDX[j]}(u,v): {names[j]}", VAR_COLORS[j], kind="seq", vmin=0)
                for j in range(3)
            ]).arrange(RIGHT, buff=0.6).move_to(xs)
            self.play(*[FadeTransform(xs[j][q], bs[j][q]) for j in range(3) for q in range(2)], FadeOut(n_lbl), run_time=1.6)

        # nonlinear shapes
        with self.beat("setup_shape"):
            funcs = [(lambda t: t, "linear: x"), (lambda t: np.sin(np.pi * t), "sine: sin(πx)"), (lambda t: t ** 2 / 2 - 1, "parabola: x²")]
            curves = VGroup()
            for j, (fn, lab) in enumerate(funcs):
                ax = Axes(x_range=[-2, 2], y_range=[-2, 2], x_length=2.2, y_length=1.2,
                          axis_config={"include_tip": False, "include_ticks": False, "color": DIM, "stroke_width": 1})
                g = ax.plot(fn, x_range=[-2, 2], color=VAR_COLORS[j], stroke_width=3)
                curves.add(VGroup(ax, g, T(lab, 18, MUTED).next_to(ax, DOWN, buff=0.06)))
            for j in range(3):
                curves[j].next_to(bs[j], DOWN, buff=0.25)
            f_y = F(
                r"y = \beta_1(u,v)\,X_1 + \beta_2(u,v)\,\sin(\pi X_2) + \beta_3(u,v)\,X_3^2 + \varepsilon",
                "y = β₁(u,v)·X₁ + β₂(u,v)·sin(πX₂) + β₃(u,v)·X₃² + ε",
                34,
            ).to_edge(UP, buff=0.35)
            self.play(*group_anim(bs, lambda g: g.shift(UP * 0.35)), Write(f_y))
            for j in range(3):
                curves[j].shift(UP * 0.35)
            self.play(LaggedStart(*[Create(c[1]) for c in curves], lag_ratio=0.3),
                      *[FadeIn(VGroup(c[0], c[2])) for c in curves], run_time=1.8)

        with self.beat("setup_question"):
            self.play(FadeOut(curves), FadeOut(f_y), *group_anim(bs, lambda g: g.scale(0.75).shift(UP * 0.6)))
            q = VGroup(
                T("Where — and how strongly — does each variable matter?", 32, FG, weight=BOLD),
                T("without assuming the shape in advance", 26, AMBER),
            ).arrange(DOWN, buff=0.25).next_to(bs, DOWN, buff=0.5)
            self.play(Write(q[0]))
            self.play(FadeIn(q[1], shift=UP * 0.15))
        self.clear_all()
