"""Scene 4 — From MI to CMI to local CMI (LCMI)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403


class S4MICMI(LCMIScene):
    def construct(self):
        d = toy()
        N, S = d["N"], d["S"]

        self.title_card("04", "Mutual information → conditional MI → local CMI")

        # --- MI as overlap of uncertainty -------------------------------------
        cy = Circle(radius=1.5, color=FG, stroke_width=2.5).shift(LEFT * 0.85)
        cx = Circle(radius=1.5, color=AMBER, stroke_width=2.5).shift(RIGHT * 0.85)
        venn = VGroup(cy, cx).shift(LEFT * 3 + UP * 0.2)
        ly = T("H(Y)", 26, FG).next_to(cy, UP, buff=0.1).shift(LEFT * 0.4)
        lx = T("H(X)", 26, AMBER).next_to(cx, UP, buff=0.1).shift(RIGHT * 0.4)
        self.play(Create(cy), FadeIn(ly))
        self.play(Create(cx), FadeIn(lx))
        inter = Intersection(cy, cx, color=AMBER, fill_opacity=0.55, stroke_width=0)
        self.play(FadeIn(inter))
        f_mi = F(r"I(X;Y) = H(Y) - H(Y\mid X)", "I(X;Y) = H(Y) − H(Y | X)", 36).next_to(venn, RIGHT, buff=0.9).shift(UP * 0.9)
        self.play(Write(f_mi))
        self.say("MI: how much knowing X reduces uncertainty about Y")

        # --- MI sees any dependence; correlation does not ---------------------
        rng = np.random.default_rng(0)
        x = rng.normal(size=600)
        e = rng.normal(size=600)
        cases = [("linear", x + 0.5 * e), ("U-shaped", x ** 2 + 0.5 * e), ("independent", e)]
        panels = VGroup()
        for name, yy in cases:
            ax = Axes(x_range=[-3, 3], y_range=[yy.min(), yy.max()], x_length=1.9, y_length=1.5,
                      axis_config={"include_tip": False, "include_ticks": False, "color": DIM, "stroke_width": 1})
            sub = rng.choice(len(x), 160, replace=False)
            pts = VGroup(*[Dot(ax.c2p(np.clip(x[s], -3, 3), yy[s]), radius=0.022, color=FG) for s in sub])
            r = np.corrcoef(x, yy)[0, 1]
            mi = ksg_mi(x, yy)
            stats = VGroup(
                T(name, 20, MUTED),
                T(f"Pearson r = {r:+.2f}", 18, FG),
                T(f"MI = {mi:.2f}", 18, AMBER),
            ).arrange(DOWN, buff=0.08)
            panels.add(VGroup(VGroup(ax, pts), stats).arrange(DOWN, buff=0.15))
        panels.arrange(RIGHT, buff=0.45)
        panels.scale_to_fit_width(min(panels.width, 6.2)).move_to([3.6, -0.9, 0])
        self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in panels], lag_ratio=0.3), run_time=1.8)
        self.play(Indicate(panels[1][1], color=AMBER))
        self.say("No functional form assumed: U-shape has r ≈ 0 but high MI", color=AMBER, wait=1.6)
        self.play(FadeOut(panels))

        # --- CMI: condition on the other variables Z --------------------------
        cz = Circle(radius=1.5, color=CYAN, stroke_width=2.5).move_to(venn.get_center() + DOWN * 1.35)
        lz = T("H(Z)  other covariates", 22, CYAN).next_to(cz, DOWN, buff=0.1)
        self.play(VGroup(venn, ly, lx, inter).animate.shift(UP * 0.5))
        cz.shift(UP * 0.5)
        lz.shift(UP * 0.5)
        self.play(Create(cz), FadeIn(lz))
        cmi_region = Difference(Intersection(cy, cx), cz, color=AMBER, fill_opacity=0.85, stroke_width=0)
        shared = Intersection(Intersection(cy, cx), cz, color=CYAN, fill_opacity=0.25, stroke_width=0)
        self.play(ReplacementTransform(inter, cmi_region), FadeIn(shared))
        f_cmi = F(r"I(X;Y\mid Z) = H(Y\mid Z) - H(Y\mid X,Z)", "I(X;Y | Z) = H(Y | Z) − H(Y | X, Z)", 34).move_to(f_mi, aligned_edge=LEFT)
        self.play(TransformMatchingShapes(f_mi, f_cmi))
        self.say("CMI: what X tells about Y beyond what Z already explains")
        self.play(Indicate(cmi_region, color=AMBER, scale_factor=1.05))
        self.wait(0.8)

        # --- LCMI: estimate it in every neighbourhood -------------------------
        f_lcmi = F(
            r"\mathrm{LCMI}_j(i) = I\big(X_j;Y \mid Z\big)\Big|_{\mathcal{N}(i)}",
            "LCMIⱼ(i) = I(Xⱼ; Y | Z) within neighbourhood N(i)",
            34,
        ).next_to(f_cmi, DOWN, buff=0.4, aligned_edge=LEFT)
        if f_lcmi.get_right()[0] > 6.9:
            f_lcmi.shift(LEFT * (f_lcmi.get_right()[0] - 6.9))
        self.play(Write(f_lcmi))
        # final layout: formula on top, map on the left; the Venn shrinks into the focal cell
        grid = CellGrid(as_map(S[:, 1], N), seq_color(0, S[:, 1].max()), side=4.4).move_to(LEFT * 3.4 + DOWN * 0.45)
        venn_all = VGroup(venn, ly, lx, cz, lz, cmi_region, shared)
        target_cell = grid.cell(*FOCAL_RC)
        self.play(
            venn_all.animate.scale(0.1).move_to(target_cell), FadeOut(f_cmi),
            f_lcmi.animate.to_edge(UP, buff=0.45).set_x(0), run_time=1.4,
        )
        self.play(FadeOut(venn_all), FadeIn(grid, lag_ratio=0.003), run_time=2.2)
        lab = T("local CMI of x₂ — the hotspot appears", 22, AMBER).next_to(grid, RIGHT, buff=0.4)
        self.play(FadeIn(lab))
        self.say("One CMI per location → a map of where xⱼ matters", wait=1.2)

        # --- two challenges / two steps ----------------------------------------
        self.play(FadeOut(lab))
        steps = VGroup(
            VGroup(T("Step 1", 26, AMBER, weight=BOLD), T("local CMI surfaces  Sⱼ(i)", 26)).arrange(RIGHT, buff=0.3),
            VGroup(T("   ·  ridge residuals → small neighbourhoods, many Z", 22, MUTED)),
            VGroup(T("   ·  KSG estimator → continuous, nonlinear data", 22, MUTED)),
            VGroup(T("Step 2", 26, AMBER, weight=BOLD), T("reconstruct effects  Sⱼ ⊙ Gⱼ", 26)).arrange(RIGHT, buff=0.3),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(grid, RIGHT, buff=0.5)
        if steps.get_right()[0] > 6.9:
            steps.scale_to_fit_width(6.9 - steps.get_left()[0])
        self.play(LaggedStart(*[FadeIn(s, shift=RIGHT * 0.2) for s in steps], lag_ratio=0.4), run_time=2.2)
        self.say("rLCMI = two steps", wait=2.0)
        self.clear_all()
