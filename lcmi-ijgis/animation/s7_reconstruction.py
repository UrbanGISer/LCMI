"""Scene 7 — Step 2: reconstruct the effect, H = (S / S̄) ⊙ G, then ŷ = ȳ_N + Hα."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403

SUB = ["₁", "₂", "₃"]


def converge(scene, sources, target, run_time=1.2):
    """Copies of the source grids slide onto the target, which then appears."""
    copies = [s.copy() for s in sources]
    scene.play(*[c.animate.move_to(target).set_opacity(0.6) for c in copies], run_time=run_time)
    scene.play(FadeIn(target), *[FadeOut(c) for c in copies], run_time=0.6)


class S7Reconstruction(LCMIScene):
    def construct(self):
        d = toy()
        N, X, S, G, H, B = d["N"], d["X"], d["S"], d["G"], d["H"], d["B"]
        y, y_hat, y_local, alpha = d["y"], d["y_hat"], d["y_local"], d["alpha"]
        j = 1

        self.title_card("07", "Step 2 · Reconstruction", "Strength from S, shape from G")

        # --- A. G: the global shape of f_j ----------------------------------------
        xg, yg = d["curves"][j]
        Yr = d["partial"][j]
        lim_y = float(np.quantile(np.abs(Yr), 0.99))
        axes = Axes(x_range=[-3, 3, 1], y_range=[-lim_y, lim_y, 1], x_length=5.2, y_length=4.2,
                    axis_config={"include_tip": False, "include_ticks": False, "color": MUTED, "stroke_width": 1.2})
        axes.to_edge(LEFT, buff=0.6).shift(DOWN * 0.2)
        xl = T("x₂", 22, AMBER).next_to(axes.x_axis, RIGHT, buff=0.08)
        yl = T("partial residual of y", 20, MUTED).next_to(axes.y_axis, UP, buff=0.08)
        sub = np.random.default_rng(2).choice(len(Yr), 260, replace=False)
        pts = VGroup(*[
            Dot(axes.c2p(np.clip(X[s, j], -3, 3), np.clip(Yr[s], -lim_y, lim_y)), radius=0.025, color=MUTED) for s in sub
        ])
        curve = axes.plot_line_graph(xg, yg, add_vertex_dots=False, line_color=AMBER, stroke_width=4)
        self.play(Create(axes), FadeIn(xl), FadeIn(yl))
        self.play(FadeIn(pts, lag_ratio=0.005), run_time=1.0)
        self.say("Global partial residual of y on x₂ (other x removed), smoothed by LOWESS")
        self.play(Create(curve), run_time=1.4)
        g_lbl = T("G₂(x): how x₂ acts (shape)", 24, AMBER).next_to(axes, DOWN, buff=0.2)
        self.play(FadeIn(g_lbl))

        gmax = float(np.quantile(np.abs(G[:, j]), 0.98))
        dcol = div_color(gmax)
        g_grid = CellGrid(as_map(G[:, j], N), dcol, side=3.8).to_edge(RIGHT, buff=0.9).shift(DOWN * 0.2)
        # a few locations look their value up on the curve
        probes = VGroup()
        probe_ids = [0, 40, 101, 260, 333]
        for m in probe_ids:
            xv = float(np.clip(X[m, j], xg[0], xg[-1]))
            gv = float(np.interp(xv, xg, yg))
            v_line = DashedLine(axes.c2p(xv, -lim_y), axes.c2p(xv, gv), color=FG, stroke_width=1.5)
            dot = Dot(axes.c2p(xv, gv), radius=0.06, color=AMBER)
            arr = Arrow(dot.get_center(), g_grid.cell_i(m).get_center(), buff=0.05, stroke_width=1.5, color=MUTED,
                        max_tip_length_to_length_ratio=0.04)
            probes.add(VGroup(v_line, dot, arr))
        self.play(LaggedStart(*[Create(p[0]) for p in probes], lag_ratio=0.2), run_time=1.0)
        self.play(*[FadeIn(p[1], scale=1.5) for p in probes])
        g_grid.set_fill(opacity=0)
        self.add(g_grid)
        self.play(LaggedStart(*[GrowArrow(p[2]) for p in probes], lag_ratio=0.15),
                  *[g_grid.cell_i(m).animate.set_fill(opacity=1) for m in probe_ids])
        self.play(FadeOut(VGroup(*[p[2] for p in probes])))
        self.play(LaggedStart(*[c.animate.set_fill(opacity=1) for c in g_grid], lag_ratio=0.002), run_time=1.6)
        g_note = T("Gᵢ₂ = G₂(xᵢ₂): shape only — no spatial pattern yet", 22, MUTED).next_to(g_grid, DOWN, buff=0.2)
        self.play(FadeIn(g_note))
        self.wait(1.0)

        # --- B. H = (S/S̄) ⊙ G --------------------------------------------------------
        self.play(FadeOut(VGroup(axes, xl, yl, pts, curve, g_lbl, g_note, *[VGroup(p[0], p[1]) for p in probes])))
        s_norm = S[:, j] / S[:, j].mean()
        side = 3.0
        s_grid = CellGrid(as_map(s_norm, N), seq_color(0, s_norm.max()), side=side)
        h_grid = CellGrid(as_map(H[:, j], N), div_color(float(np.quantile(np.abs(H[:, j]), 0.99))), side=side)
        op1, op2 = T("⊙", 48), T("=", 48)
        row = VGroup(s_grid, op1, g_grid.copy().scale_to_fit_width(side), op2, h_grid).arrange(RIGHT, buff=0.35).shift(UP * 0.2)
        heads = VGroup(
            T(f"S{SUB[j]} / S̄{SUB[j]}", 24, AMBER).next_to(row[0], UP, buff=0.15),
            T(f"G{SUB[j]}", 24, AMBER).next_to(row[2], UP, buff=0.15),
            T(f"H{SUB[j]}", 24, FG).next_to(row[4], UP, buff=0.15),
        )
        roles = VGroup(
            T("where it matters", 20, MUTED).next_to(row[0], DOWN, buff=0.15),
            T("how it acts", 20, MUTED).next_to(row[2], DOWN, buff=0.15),
            T("local effect signal", 20, MUTED).next_to(row[4], DOWN, buff=0.15),
        )
        self.play(Transform(g_grid, row[2]), run_time=1.0)
        self.remove(g_grid)
        self.add(row[2])
        self.play(FadeIn(s_grid, lag_ratio=0.002), FadeIn(heads[:2]), FadeIn(roles[:2]), run_time=1.2)
        self.play(FadeIn(op1), FadeIn(op2))
        converge(self, [row[0], row[2]], h_grid)
        self.play(FadeIn(heads[2]), FadeIn(roles[2]))
        f_h = F(r"H_{ij} = \frac{S_j(i)}{\bar S_j}\; G_j(x_{ij})", "Hᵢⱼ = ( Sⱼ(i) / S̄ⱼ ) · Gⱼ(xᵢⱼ)", 34).to_edge(UP, buff=0.45)
        self.play(Write(f_h))

        # one cell inside the hotspot vs one outside
        hi = int(np.argmax(s_norm * np.abs(G[:, j])))
        lo = int(np.argmin(s_norm + 10 * (np.abs(G[:, j]) < 0.5 * np.abs(G[hi, j]))))
        boxes = VGroup()
        for m, col in [(hi, AMBER), (lo, CYAN)]:
            for g in (row[0], row[2], row[4]):
                boxes.add(Square(g.step * 1.6, color=col, stroke_width=2.5).move_to(g.cell_i(m)))
        self.play(LaggedStart(*[Create(b) for b in boxes], lag_ratio=0.1))
        eq_hi = T(f"{s_norm[hi]:.1f} × {G[hi, j]:+.2f} = {H[hi, j]:+.2f}", 24, AMBER)
        eq_lo = T(f"{s_norm[lo]:.1f} × {G[lo, j]:+.2f} = {H[lo, j]:+.2f}", 24, CYAN)
        VGroup(eq_hi, eq_lo).arrange(RIGHT, buff=1.2).next_to(roles, DOWN, buff=0.35)
        self.play(FadeIn(eq_hi), FadeIn(eq_lo))
        self.say("Same x-response, scaled up where CMI is high and switched off where it is ~0", wait=1.8)

        # --- C. all variables, one global α ------------------------------------------
        self.play(FadeOut(VGroup(boxes, eq_hi, eq_lo, row[0], row[1], row[2], row[3], heads[:2], roles, f_h)), FadeOut(heads[2]))
        hq = [float(np.quantile(np.abs(H[:, q]), 0.99)) for q in range(3)]
        targets = VGroup(*[CellGrid(as_map(H[:, q], N), div_color(hq[q]), side=2.2) for q in range(3)]).arrange(DOWN, buff=0.25)
        targets.to_edge(LEFT, buff=0.9)
        hlabels = VGroup(*[T(f"H{SUB[q]}", 22, VAR_COLORS[q]).next_to(targets[q], LEFT, buff=0.15) for q in range(3)])
        self.play(Transform(h_grid, targets[j]), FadeIn(hlabels[j]))
        self.remove(h_grid)
        self.add(targets[j])
        self.play(*[FadeIn(targets[q], lag_ratio=0.002) for q in range(3) if q != j], *[FadeIn(hlabels[q]) for q in range(3) if q != j])

        alpha_tiles = VGroup(*[
            VGroup(Square(0.6, stroke_width=1.5, color=VAR_COLORS[q], fill_color=VAR_COLORS[q], fill_opacity=0.25),
                   T(f"{alpha[q]:.2f}", 20, FG))
            for q in range(3)
        ])
        for q, t in enumerate(alpha_tiles):
            t[1].move_to(t[0])
            t.next_to(targets[q], RIGHT, buff=0.5)
        a_lbl = T("α", 26, MUTED).next_to(alpha_tiles, UP, buff=0.15)
        self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.3) for t in alpha_tiles], lag_ratio=0.2), FadeIn(a_lbl))
        f_y = F(
            r"\hat y_i = \bar y_{\mathcal N(i)} + \sum_j \alpha_j H_{ij}",
            "ŷᵢ = ȳ_N(i) + Σⱼ αⱼ Hᵢⱼ",
            36,
        ).to_edge(UP, buff=0.4).shift(RIGHT * 1.5)
        self.play(Write(f_y))
        self.say("α is one least-squares fit with p coefficients — it only aligns units")

        yv = float(np.quantile(np.abs(y), 0.98))
        ycol = div_color(yv)
        yhat_grid = CellGrid(as_map(y_hat, N), ycol, side=3.0).move_to(RIGHT * 1.9 + DOWN * 0.3)
        y_grid = CellGrid(as_map(y, N), ycol, side=3.0).move_to(RIGHT * 5.3 + DOWN * 0.3)
        converge(self, list(targets), yhat_grid, run_time=1.4)
        lbl_hat = T("ŷ (LCMI)", 22, AMBER).next_to(yhat_grid, UP, buff=0.15)
        self.play(FadeIn(lbl_hat))
        self.play(FadeIn(y_grid, lag_ratio=0.002), FadeIn(T("y (observed)", 22, MUTED).next_to(y_grid, UP, buff=0.15)))
        r2 = T(f"R² = {d['r2']:.2f}", 30, GOOD, weight=BOLD).next_to(VGroup(yhat_grid, y_grid), DOWN, buff=0.3)
        self.play(Write(r2))
        self.wait(1.6)

        # --- D. optional local β via CMI-weighted WLS --------------------------------
        self.clear_all()
        f_w = F(
            r"w_{ik} = \underbrace{e^{-d_{ik}^2/2h^2}}_{\text{distance}} \cdot \underbrace{\bar S(k)}_{\text{local CMI}}",
            "wᵢₖ = exp(−dᵢₖ² / 2h²)  ·  S̄(k)      (distance × local CMI)",
            34,
        ).to_edge(UP, buff=0.45)
        f_b = F(
            r"\hat\beta_i = \arg\min_\beta \sum_{k\in\mathcal N(i)} w_{ik}\big(y_k - \beta_0 - \textstyle\sum_j \beta_j G_{kj}\big)^2",
            "β̂ᵢ = argmin Σₖ wᵢₖ ( yₖ − β₀ − Σⱼ βⱼ Gₖⱼ )²",
            30,
        ).next_to(f_w, DOWN, buff=0.3)
        self.play(Write(f_w))
        self.play(Write(f_b))
        self.say("Optional: local coefficients by WLS on G, weighted by distance × CMI")
        bw = d["beta_wls"]
        cols = VGroup()
        for q in range(3):
            g_hat = CellGrid(as_map(bw[:, q], N), seq_color(np.quantile(bw[:, q], 0.02), np.quantile(bw[:, q], 0.98)), side=1.9)
            g_true = CellGrid(as_map(B[:, q], N), seq_color(0, B[:, q].max()), side=1.9)
            r = np.corrcoef(bw[:, q], B[:, q])[0, 1]
            cols.add(VGroup(
                T(f"β̂{SUB[q]} WLS", 20, VAR_COLORS[q]), g_hat, g_true, T(f"true β{SUB[q]}   r = {r:.2f}", 18, MUTED),
            ).arrange(DOWN, buff=0.12))
        cols.arrange(RIGHT, buff=0.7).next_to(f_b, DOWN, buff=0.3)
        if cols.get_bottom()[1] < -3.2:
            cols.scale_to_fit_height(cols.height - (-3.2 - cols.get_bottom()[1])).next_to(f_b, DOWN, buff=0.3)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cols], lag_ratio=0.25), run_time=2.0)
        self.wait(2.0)

        # --- summary ----------------------------------------------------------------
        self.clear_all()
        summary = VGroup(
            T("rLCMI", 52, AMBER, weight=BOLD),
            T("Step 1  ridge residuals + KSG  →  local CMI surfaces Sⱼ", 28),
            T("Step 2  Hⱼ = (Sⱼ / S̄ⱼ) ⊙ Gⱼ,   ŷ = ȳ_N + Hα", 28),
            T("S: where it matters   ·   G: how it acts   ·   α: units", 26, MUTED),
            T("local work only (k neighbours per location) → scales to millions", 26, GOOD),
        ).arrange(DOWN, buff=0.35)
        for t in summary[1:]:
            if t.width > config.frame_width - 1:
                t.scale_to_fit_width(config.frame_width - 1)
        self.play(Write(summary[0]))
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.15) for t in summary[1:]], lag_ratio=0.4), run_time=2.4)
        self.wait(3)
        self.clear_all()
