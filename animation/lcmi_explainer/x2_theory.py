"""X2 — Theory: MI → CMI → LCMI."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcommon import *  # noqa: E402,F403


class X2Theory(LCMIExplainer):
    def construct(self):
        d = load()
        N, X, Y, S = d["N"], d["X"], d["Y"], d["S"]
        self.title_card("02", "MI → CMI → LCMI", "Measuring dependence without a model")

        # --- MI ---------------------------------------------------------------
        cy = Circle(radius=1.4, color=FG, stroke_width=2.5).shift(LEFT * 0.8)
        cx = Circle(radius=1.4, color=AMBER, stroke_width=2.5).shift(RIGHT * 0.8)
        venn = VGroup(cy, cx).move_to(LEFT * 3.6 + UP * 0.5)
        ly = T("H(Y)", 24).next_to(cy, UP, buff=0.08).shift(LEFT * 0.4)
        lx = T("H(X)", 24, AMBER).next_to(cx, UP, buff=0.08).shift(RIGHT * 0.4)
        inter = Intersection(cy, cx, color=AMBER, fill_opacity=0.55, stroke_width=0)
        f_mi = F(r"I(X;Y) = H(Y) - H(Y\mid X)", "I(X;Y) = H(Y) − H(Y | X)", 34).move_to(RIGHT * 2.8 + UP * 2.4)
        with self.beat("mi_venn"):
            self.play(Create(cy), FadeIn(ly))
            self.play(Create(cx), FadeIn(lx))
            self.play(FadeIn(inter), Write(f_mi))

        # --- any functional form (real Case-1 data, global KSG on standardised values)
        with self.beat("mi_forms"):
            rng = np.random.default_rng(4)
            sub = rng.choice(d["n"], 350, replace=False)
            ys = (Y - Y.mean()) / Y.std()
            panels = VGroup()
            for j in range(3):
                xj = X[:, j]
                ax = Axes(x_range=[-3, 3], y_range=[-3, 3], x_length=1.9, y_length=1.6,
                          axis_config={"include_tip": False, "include_ticks": False, "color": DIM, "stroke_width": 1})
                pts = VGroup(*[Dot(ax.c2p(np.clip(xj[s], -2.9, 2.9), np.clip(ys[s], -2.9, 2.9)), radius=0.018, color=VAR_COLORS[j]) for s in sub])
                r = np.corrcoef(xj, Y)[0, 1]
                mi = lcmi_ksg((xj - xj.mean()) / xj.std(), ys, 6)[0]
                stats = VGroup(T(f"X{SUBS_IDX[j]} vs y", 20, VAR_COLORS[j]), T(f"Pearson r = {r:+.2f}", 18), T(f"MI = {mi:.2f} nats", 18, AMBER)).arrange(DOWN, buff=0.06)
                panels.add(VGroup(VGroup(ax, pts), stats).arrange(DOWN, buff=0.12))
            panels.arrange(RIGHT, buff=0.4).move_to(RIGHT * 2.8 + DOWN * 0.5)
            self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in panels], lag_ratio=0.3), run_time=1.8)
            self.play(Circumscribe(panels[2], color=AMBER, time_width=0.6), run_time=1.4)
        self.play(FadeOut(panels))

        # --- CMI -----------------------------------------------------------------
        with self.beat("cmi"):
            self.play(VGroup(venn, ly, lx, inter).animate.shift(UP * 0.4))
            cz = Circle(radius=1.4, color=CYAN, stroke_width=2.5).move_to(venn.get_center() + DOWN * 1.3)
            lz = T("H(Z): the other covariates", 20, CYAN).next_to(cz, DOWN, buff=0.08)
            self.play(Create(cz), FadeIn(lz))
            region = Difference(Intersection(cy, cx), cz, color=AMBER, fill_opacity=0.85, stroke_width=0)
            shared = Intersection(Intersection(cy, cx), cz, color=CYAN, fill_opacity=0.25, stroke_width=0)
            f_cmi = F(r"I(X;Y\mid Z) = H(Y\mid Z) - H(Y\mid X,Z)", "I(X;Y | Z) = H(Y | Z) − H(Y | X, Z)", 32).move_to(f_mi)
            self.play(ReplacementTransform(inter, region), FadeIn(shared), TransformMatchingShapes(f_mi, f_cmi))
            self.play(Indicate(region, color=AMBER, scale_factor=1.05))

        # --- LCMI ------------------------------------------------------------------
        with self.beat("lcmi_def"):
            f_l = F(
                r"\mathrm{LCMI}_j(i) = I\big(X_j;\,Y \mid X_{-j}\big)\ \text{within}\ \mathcal{N}_{bw}(i)",
                "LCMIⱼ(i) = I(Xⱼ; Y | X₋ⱼ)  within  N_bw(i)",
                32,
            ).next_to(f_cmi, DOWN, buff=0.35)
            if f_l.get_right()[0] > 6.9:
                f_l.shift(LEFT * (f_l.get_right()[0] - 6.9))
            self.play(Write(f_l))
            base = tile_image(np.zeros((N, N)), height=3.2, kind="seq", vmin=0, vmax=1).move_to(RIGHT * 2.8 + DOWN * 1.4)
            r0, c0 = FOCAL
            centre = cell_center(base, r0, c0, N)
            ring = Circle(radius=base.width / N * 6.3, color=AMBER, stroke_width=2.5).move_to(centre)
            dot = Square(base.width / N * 1.2, stroke_width=0, fill_color=AMBER, fill_opacity=1).move_to(centre)
            self.play(FadeIn(base), VGroup(venn, ly, lx, cz, lz, region, shared).animate.scale(0.75).shift(LEFT * 0.3))
            self.play(GrowFromCenter(dot), Create(ring))
            hood = T("bw nearest neighbours of i", 20, AMBER).next_to(base, LEFT, buff=0.25).align_to(base, UP)
            self.play(FadeIn(hood))

        with self.beat("lcmi_map"):
            s2 = tile_image(to_map(S[:, 1], N), height=3.2, kind="seq", vmin=0).move_to(base)
            self.play(FadeIn(s2), FadeOut(base), FadeOut(dot), FadeOut(ring), run_time=1.6)
            lab = T("S₂(i): local CMI of X₂", 22, AMBER).next_to(s2, LEFT, buff=0.25).align_to(s2, UP)
            self.play(FadeTransform(hood, lab))
            ing = VGroup(
                T("① ridge partialling", 24, CYAN),
                T("② KSG estimator", 24, VIOLET),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).next_to(lab, DOWN, buff=0.4, aligned_edge=RIGHT)
            self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in ing], lag_ratio=0.4))
        self.clear_all()
