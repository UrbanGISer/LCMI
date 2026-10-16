"""X4 — The KSG estimator on the focal neighbourhood's residuals."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcommon import *  # noqa: E402,F403


class X4KSG(LCMIExplainer):
    def construct(self):
        d = load()
        N, X, Y, S = d["N"], d["X"], d["Y"], d["S"]
        j = 1
        bw, k = int(d["bw_sel"][j]), int(d["k_sel"][j])
        r0, c0 = FOCAL
        i0 = rc_to_index(r0, c0, N)
        idx = neighbourhood(d, i0, bw)
        Z = X[idx][:, [0, 2]].astype(float)
        xr = lcmi_resid(X[idx, j].astype(float), Z)
        yr = lcmi_resid(Y[idx].astype(float), Z)
        mi, eps, cx, cy = lcmi_ksg(xr, yr, k)
        n_pts = len(xr)

        self.title_card("04", "Ingredient ② · The KSG estimator", "Mutual information from nearest-neighbour counts")

        lim = float(np.ceil(max(np.abs(xr).max(), np.abs(yr).max()) + 0.2))
        size = 5.4
        axes = Axes(x_range=[-lim, lim], y_range=[-lim, lim], x_length=size, y_length=size,
                    axis_config={"include_tip": False, "include_ticks": False, "color": MUTED, "stroke_width": 1.2})
        axes.to_edge(LEFT, buff=0.6).shift(UP * 0.15)
        unit = size / (2 * lim)
        dots = VGroup(*[Dot(axes.c2p(a, b), radius=0.045, color=FG) for a, b in zip(xr, yr)])
        xl = T("X̃₂", 22, AMBER).next_to(axes.x_axis, RIGHT, buff=0.08)
        yl = T("Ỹ", 22).next_to(axes.y_axis, UP, buff=0.08)

        with self.beat("ksg_why"):
            self.play(Create(axes), FadeIn(xl), FadeIn(yl))
            self.play(LaggedStart(*[GrowFromCenter(p) for p in dots], lag_ratio=0.008), run_time=1.2)
            nlab = T(f"N = {n_pts} residual pairs", 24).next_to(axes, RIGHT, buff=0.8).align_to(axes, UP)
            no = VGroup(T("✗ histograms", 22, BAD), T("✗ kernel densities", 22, BAD), T("✓ neighbour distances", 22, GOOD))
            no.arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(nlab, DOWN, buff=0.3, aligned_edge=LEFT)
            self.play(FadeIn(nlab))
            self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.15) for t in no], lag_ratio=0.35))

        def parts(p):
            P = axes.c2p(xr[p], yr[p])
            e = eps[p]
            box = Square(2 * e * unit, color=AMBER, stroke_width=2.5).move_to(P)
            vs = Rectangle(width=2 * e * unit, height=size, stroke_width=0, fill_color=CYAN, fill_opacity=0.17).move_to([P[0], axes.get_center()[1], 0])
            hs = Rectangle(width=size, height=2 * e * unit, stroke_width=0, fill_color=VIOLET, fill_opacity=0.17).move_to([axes.get_center()[0], P[1], 0])
            dist = np.maximum(np.abs(xr - xr[p]), np.abs(yr - yr[p]))
            near = list(np.argsort(dist)[1:k + 1])
            return box, vs, hs, near

        order = np.argsort(np.hypot(xr, yr))
        p = int(order[n_pts // 3])
        box, vs, hs, near = parts(p)
        panel = VGroup(T(f"k = {k}", 26, AMBER), T(f"nₓ = {cx[p]}", 26, CYAN), T(f"n_y = {cy[p]}", 26, VIOLET))
        panel.arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(axes, RIGHT, buff=0.8).shift(UP * 0.4)

        with self.beat("ksg_eps"):
            self.play(FadeOut(VGroup(nlab, no)))
            self.play(dots[p].animate.set_color(AMBER).scale(2.0))
            self.play(FadeIn(panel[0]))
            self.play(LaggedStart(*[dots[q].animate.set_color(AMBER) for q in near], lag_ratio=0.08), run_time=1.0)
            self.play(Create(box))
            e_lbl = T("2ε", 20, AMBER).next_to(box, UP, buff=0.05)
            self.play(FadeIn(e_lbl))

        with self.beat("ksg_count"):
            self.play(FadeIn(vs))
            in_x = [q for q in range(n_pts) if q != p and abs(xr[q] - xr[p]) <= eps[p]]
            self.play(LaggedStart(*[Indicate(dots[q], color=CYAN, scale_factor=1.6) for q in in_x], lag_ratio=0.03), run_time=1.0)
            self.play(FadeIn(panel[1]))
            self.play(FadeIn(hs))
            in_y = [q for q in range(n_pts) if q != p and abs(yr[q] - yr[p]) <= eps[p]]
            self.play(LaggedStart(*[Indicate(dots[q], color=VIOLET, scale_factor=1.6) for q in in_y], lag_ratio=0.03), run_time=1.0)
            self.play(FadeIn(panel[2]))

        with self.beat("ksg_formula"):
            f = F(
                r"\hat I = \psi(k) + \psi(N) - \big\langle \psi(n_x+1) + \psi(n_y+1) \big\rangle",
                "Î = ψ(k) + ψ(N) − ⟨ ψ(nₓ+1) + ψ(n_y+1) ⟩",
                30,
            ).to_edge(UP, buff=0.4).shift(RIGHT * 2.0)
            self.play(Write(f))
            # sweep two more points quickly
            cur = VGroup(box, vs, hs, e_lbl)
            prev = [p] + near
            for q in [int(order[int(n_pts * 0.6)]), int(order[int(n_pts * 0.85)])]:
                b2, v2, h2, near2 = parts(q)
                self.play(*[dots[m].animate.set_color(FG).scale(0.5 if m == prev[0] else 1) for m in prev], run_time=0.3)
                self.play(
                    dots[q].animate.set_color(AMBER).scale(2.0), *[dots[m].animate.set_color(AMBER) for m in near2],
                    Transform(cur, VGroup(b2, v2, h2, T("2ε", 20, AMBER).next_to(b2, UP, buff=0.05))),
                    Transform(panel[1], T(f"nₓ = {cx[q]}", 26, CYAN).move_to(panel[1], aligned_edge=LEFT)),
                    Transform(panel[2], T(f"n_y = {cy[q]}", 26, VIOLET).move_to(panel[2], aligned_edge=LEFT)),
                    run_time=0.9,
                )
                prev = [q] + near2
            avg = T(f"average over all N = {n_pts} points", 20, MUTED).next_to(panel, DOWN, buff=0.35, aligned_edge=LEFT)
            self.play(FadeIn(avg))

        with self.beat("ksg_value"):
            val = T(f"Î = {mi:.3f} nats  →  S₂(i)", 30, AMBER, weight=BOLD).next_to(avg, DOWN, buff=0.35, aligned_edge=LEFT)
            self.play(Write(val))
            self.play(FadeOut(VGroup(axes, xl, yl, dots, cur, panel, avg, f)))
            img = tile_image(to_map(S[:, j], N), height=4.6, kind="seq", vmin=0).move_to(LEFT * 2.2 + DOWN * 0.1)
            target = cell_center(img, r0, c0, N)
            mark = Square(img.width / N * 2.2, color=FG, stroke_width=2.5).move_to(target)
            self.play(val.animate.scale(0.55).next_to(target, UP + RIGHT, buff=0.15))
            self.play(FadeIn(img), Create(mark), run_time=1.4)
            lab = T("S₂: local CMI surface of X₂", 24, AMBER).next_to(img, RIGHT, buff=0.5)
            self.play(FadeIn(lab))
        self.clear_all()
