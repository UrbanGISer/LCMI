"""Scene 6 — Step 1b: the KSG estimator, then the local CMI surfaces."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403


class S6KSG(LCMIScene):
    def construct(self):
        d = toy()
        N, X, y, nn_idx, S, B, k = d["N"], d["X"], d["y"], d["nn_idx"], d["S"], d["B"], d["k"]
        j = 1
        i0 = FOCAL_RC[0] * N + FOCAL_RC[1]
        idx = nn_idx[i0]
        Z_cols = [c for c in range(3) if c != j]

        self.title_card("06", "Step 1b · KSG estimator", "Mutual information from nearest-neighbour counts")

        # residuals of the focal neighbourhood, standardised (as inside ksg_parts)
        xr = ridge_resid(X[idx, j], X[idx][:, Z_cols])
        yr = ridge_resid(y[idx], X[idx][:, Z_cols])
        xr = (xr - xr.mean()) / xr.std()
        yr = (yr - yr.mean()) / yr.std()
        mi, eps, nx, ny = ksg_parts(xr, yr, k)
        n_pts = len(xr)

        lim = float(np.ceil(max(np.abs(xr).max(), np.abs(yr).max()) + 0.2))
        axes = Axes(x_range=[-lim, lim, 1], y_range=[-lim, lim, 1], x_length=5.4, y_length=5.4,
                    axis_config={"include_tip": False, "color": MUTED, "stroke_width": 1.2, "include_ticks": False})
        axes.to_edge(LEFT, buff=0.6).shift(DOWN * 0.15)
        unit = 5.4 / (2 * lim)
        xl = T("x̃₂", 22, AMBER).next_to(axes.x_axis, RIGHT, buff=0.08)
        yl = T("Ỹ", 22).next_to(axes.y_axis, UP, buff=0.08)
        dots = VGroup(*[Dot(axes.c2p(a, b), radius=0.05, color=FG) for a, b in zip(xr, yr)])
        self.play(Create(axes), FadeIn(xl), FadeIn(yl))
        self.play(LaggedStart(*[GrowFromCenter(p) for p in dots], lag_ratio=0.01), run_time=1.0)
        self.say(f"Residuals from step 1a: N = {n_pts} points in the neighbourhood of i")

        f_ksg = F(
            r"\hat I = \psi(k) + \psi(N) - \big\langle \psi(n_x+1) + \psi(n_y+1) \big\rangle",
            "Î = ψ(k) + ψ(N) − ⟨ ψ(nₓ+1) + ψ(n_y+1) ⟩",
            30,
        ).to_edge(UP, buff=0.4).shift(RIGHT * 2.2)

        panel = VGroup(
            T(f"k = {k}", 26, AMBER),
            T("nₓ = –", 26, CYAN),
            T("n_y = –", 26, VIOLET),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(axes, RIGHT, buff=1.0).align_to(axes, UP).shift(DOWN * 0.6)

        def show_point(p):
            P = axes.c2p(xr[p], yr[p])
            e = eps[p]
            box = Square(2 * e * unit, color=AMBER, stroke_width=2.5).move_to(P)
            vstrip = Rectangle(width=2 * e * unit, height=5.4, stroke_width=0, fill_color=CYAN, fill_opacity=0.16).move_to([P[0], axes.get_center()[1], 0])
            hstrip = Rectangle(width=5.4, height=2 * e * unit, stroke_width=0, fill_color=VIOLET, fill_opacity=0.16).move_to([axes.get_center()[0], P[1], 0])
            dist = np.maximum(np.abs(xr - xr[p]), np.abs(yr - yr[p]))
            in_box = [q for q in np.argsort(dist)[1:k + 1]]
            in_x = [q for q in range(n_pts) if q != p and abs(xr[q] - xr[p]) < e]
            in_y = [q for q in range(n_pts) if q != p and abs(yr[q] - yr[p]) < e]
            return box, vstrip, hstrip, in_box, in_x, in_y

        # pick three representative points (central, medium, outer)
        order = np.argsort(np.hypot(xr, yr))
        picks = [order[n_pts // 4], order[n_pts // 2], order[int(n_pts * 0.85)]]

        # --- first point, step by step --------------------------------------------
        p = picks[0]
        box, vstrip, hstrip, in_box, in_x, in_y = show_point(p)
        self.play(dots[p].animate.set_color(AMBER).scale(1.8))
        self.say("1 · find the k-th nearest neighbour in the joint (max-norm) space → distance ε")
        self.play(FadeIn(panel[0]))
        self.play(LaggedStart(*[dots[q].animate.set_color(AMBER) for q in in_box], lag_ratio=0.1), run_time=1.0)
        self.play(Create(box))
        eps_lbl = T("2ε", 20, AMBER).next_to(box, UP, buff=0.05)
        self.play(FadeIn(eps_lbl))
        self.wait(0.6)

        self.say("2 · count points closer than ε along x alone (nₓ) and along y alone (n_y)")
        self.play(FadeIn(vstrip))
        self.play(LaggedStart(*[Indicate(dots[q], color=CYAN, scale_factor=1.6) for q in in_x], lag_ratio=0.05), run_time=1.0)
        nx_t = T(f"nₓ = {len(in_x)}", 26, CYAN).move_to(panel[1], aligned_edge=LEFT)
        self.play(FadeIn(nx_t))
        self.play(FadeIn(hstrip))
        self.play(LaggedStart(*[Indicate(dots[q], color=VIOLET, scale_factor=1.6) for q in in_y], lag_ratio=0.05), run_time=1.0)
        ny_t = T(f"n_y = {len(in_y)}", 26, VIOLET).move_to(panel[2], aligned_edge=LEFT)
        self.play(FadeIn(ny_t))
        self.say("Dependence ⇒ joint neighbours are close, but marginal strips are crowded → small nₓ, n_y relative to N")
        self.play(Write(f_ksg))
        self.wait(1.0)

        # --- two more points, quickly -----------------------------------------------
        cur = VGroup(box, vstrip, hstrip, eps_lbl)
        prev_highlight = [p] + in_box
        for p in picks[1:]:
            box2, v2, h2, in_box2, in_x2, in_y2 = show_point(p)
            self.play(*[dots[q].animate.set_color(FG).scale(1 / 1.8 if q == prev_highlight[0] else 1) for q in prev_highlight], run_time=0.3)
            self.play(
                dots[p].animate.set_color(AMBER).scale(1.8),
                *[dots[q].animate.set_color(AMBER) for q in in_box2],
                Transform(cur, VGroup(box2, v2, h2, T("2ε", 20, AMBER).next_to(box2, UP, buff=0.05))),
                Transform(nx_t, T(f"nₓ = {len(in_x2)}", 26, CYAN).move_to(panel[1], aligned_edge=LEFT)),
                Transform(ny_t, T(f"n_y = {len(in_y2)}", 26, VIOLET).move_to(panel[2], aligned_edge=LEFT)),
                run_time=1.0,
            )
            prev_highlight = [p] + in_box2
            self.wait(0.4)

        avg = T("… repeat for every point, average", 22, MUTED).next_to(panel, DOWN, buff=0.4, aligned_edge=LEFT)
        val = T(f"Î = {max(mi, 0):.3f}  →  S₂(i)", 30, AMBER, weight=BOLD).next_to(avg, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(FadeIn(avg))
        self.play(Write(val))
        why = VGroup(
            T("✓ no bins, no density estimate", 22, GOOD),
            T("✓ adapts to local scale; low bias at small N", 22, GOOD),
            T("✓ k chosen per variable (search over k)", 22, GOOD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(val, DOWN, buff=0.4, aligned_edge=LEFT)
        self.play(LaggedStart(*[FadeIn(w, shift=RIGHT * 0.15) for w in why], lag_ratio=0.3))
        self.wait(1.6)

        # --- value flies into the map; all locations fill in --------------------------
        self.play(FadeOut(VGroup(axes, xl, yl, dots, cur, panel[0], nx_t, ny_t, avg, why, f_ksg)), FadeOut(self.caption))
        self.caption = None
        smax = S.max(0)
        grid = CellGrid(as_map(S[:, j], N), seq_color(0, smax[j]), side=4.6).move_to(LEFT * 2.2 + DOWN * 0.2)
        frame = grid_frame(grid)
        self.play(Create(frame))
        cell = grid.cell(*FOCAL_RC)
        self.play(val.animate.scale(0.5).next_to(cell, UP, buff=0.1))
        grid.set_fill(opacity=0)
        self.add(grid)
        self.play(cell.animate.set_fill(opacity=1), FadeOut(val))
        others = [grid[m] for m in np.random.default_rng(1).permutation(len(grid)) if grid[m] is not cell]
        self.play(LaggedStart(*[c.animate.set_fill(opacity=1) for c in others], lag_ratio=0.004), run_time=2.5)
        lab = T("S₂ = local CMI surface of x₂", 24, AMBER).next_to(grid, RIGHT, buff=0.5)
        self.play(FadeIn(lab))
        self.say("Same procedure at every location, for every variable", wait=1.0)

        # --- all three surfaces vs. the truth ---------------------------------------------
        self.play(FadeOut(lab), FadeOut(frame))
        tops, bots = VGroup(), VGroup()
        for q in range(3):
            g_s = CellGrid(as_map(S[:, q], N), seq_color(0, smax[q]), side=2.4)
            g_b = CellGrid(as_map(B[:, q], N), seq_color(0, B[:, q].max()), side=2.4)
            r = np.corrcoef(S[:, q], B[:, q])[0, 1]
            tops.add(VGroup(T(f"S{['₁', '₂', '₃'][q]} (LCMI)", 22, VAR_COLORS[q]), g_s).arrange(DOWN, buff=0.12))
            bots.add(VGroup(g_b, T(f"true β{['₁', '₂', '₃'][q]}   r = {r:.2f}", 20, MUTED)).arrange(DOWN, buff=0.12))
        tops.arrange(RIGHT, buff=0.6)
        bots.arrange(RIGHT, buff=0.6)
        VGroup(tops, bots).arrange(DOWN, buff=0.3).move_to(UP * 0.15)
        self.play(ReplacementTransform(grid, tops[1][1]), run_time=1.0)
        self.play(FadeIn(tops[1][0]), FadeIn(tops[0]), FadeIn(tops[2]))
        self.play(FadeIn(bots, shift=UP * 0.2))
        self.say("Step 1 output: where each variable matters — recovered without fitting a model", color=AMBER, wait=2.0)
        self.clear_all()
