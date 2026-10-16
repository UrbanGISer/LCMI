"""Scene 5 — Step 1a: ridge residuals (partialling out Z in small neighbourhoods)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403


def tile_matrix(M: np.ndarray, color_fn, cell: float = 0.22, gap: float = 0.03) -> VGroup:
    """Rows × cols of coloured tiles (row 0 at the top)."""
    rows = VGroup()
    for r in range(M.shape[0]):
        row = VGroup(*[
            Square(cell, stroke_width=0, fill_opacity=1, fill_color=color_fn(M[r, c])) for c in range(M.shape[1])
        ]).arrange(RIGHT, buff=gap)
        rows.add(row)
    return rows.arrange(DOWN, buff=gap)


class S5Ridge(LCMIScene):
    def construct(self):
        d = toy()
        N, X, y, nn_idx, bw = d["N"], d["X"], d["y"], d["nn_idx"], d["bw"]
        j = 1
        i0 = FOCAL_RC[0] * N + FOCAL_RC[1]
        idx = nn_idx[i0]

        self.title_card("05", "Step 1a · Ridge residuals", "Remove Z first — even when the neighbourhood is tiny")

        # --- neighbourhood on the map ------------------------------------------
        grid = CellGrid(np.zeros((N, N)), lambda v: ManimColor(DIM), side=3.6).to_edge(LEFT, buff=0.5).shift(DOWN * 0.2)
        nb = VGroup(*[
            Square(grid.step * 0.88, stroke_width=0, fill_color=AMBER, fill_opacity=0.55).move_to(grid.cell_i(m)) for m in idx[1:]
        ])
        focal = Square(grid.step * 1.1, stroke_width=0, fill_color=AMBER, fill_opacity=1).move_to(grid.cell_i(i0))
        self.play(FadeIn(grid, lag_ratio=0.002), run_time=0.8)
        self.play(FadeIn(focal, scale=1.5), FadeIn(nb, lag_ratio=0.01), run_time=1.0)
        k_lbl = T(f"k = {bw} nearest neighbours of i", 22, AMBER).next_to(grid, DOWN, buff=0.2)
        self.play(FadeIn(k_lbl))

        # --- neighbourhood data matrix [Y | Xj | Z] ----------------------------
        show = 12
        Z_cols = [c for c in range(3) if c != j]
        D = np.c_[y[idx[:show]], X[idx[:show], j], X[idx[:show]][:, Z_cols]]
        dcol = div_color(2.5)
        mats = VGroup(*[tile_matrix(D[:, [c]], dcol) for c in range(D.shape[1])]).arrange(RIGHT, buff=0.18)
        heads = VGroup(*[T(h, 20, col) for h, col in [("Y", FG), ("x₂", AMBER), ("Z₁", CYAN), ("Z₂", VIOLET)]])
        for h, m in zip(heads, mats):
            h.next_to(m, UP, buff=0.12)
        dots = T("⋮", 26, MUTED).next_to(mats, DOWN, buff=0.08)
        data = VGroup(mats, heads, dots).move_to(RIGHT * 0.2 + DOWN * 0.2)
        arrow = Arrow(grid.get_right(), data.get_left(), buff=0.3, color=MUTED, stroke_width=2.5)
        self.play(GrowArrow(arrow), LaggedStart(*[FadeIn(m, shift=LEFT * 0.2) for m in mats], lag_ratio=0.15), FadeIn(heads), FadeIn(dots))

        f_res = VGroup(
            F(r"\tilde Y = Y - Z\hat\beta", "Ỹ = Y − Zβ̂", 34),
            F(r"\tilde X_j = X_j - Z\hat\gamma", "X̃ⱼ = Xⱼ − Zγ̂", 34),
            F(r"I(X_j;Y\mid Z)\;\approx\; I(\tilde X_j;\tilde Y)", "I(Xⱼ; Y | Z) ≈ I(X̃ⱼ; Ỹ)", 34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).to_edge(RIGHT, buff=0.5).shift(UP * 0.4)
        self.say("Condition on Z by partialling it out of both Y and xⱼ inside the neighbourhood")
        self.play(Write(f_res[0]), Write(f_res[1]))
        self.play(Write(f_res[2]))
        self.wait(1.2)

        # --- the problem: few rows, many columns -----------------------------
        self.play(FadeOut(VGroup(grid, nb, focal, k_lbl, arrow, data, f_res)))
        self.say("Real data: many covariates, small (adaptive) neighbourhoods", color=BAD)
        rng = np.random.default_rng(5)
        k_s, m_s = 10, 12
        common_f = rng.normal(size=(k_s, 1))
        Zs = 0.8 * common_f + 0.6 * rng.normal(size=(k_s, m_s))
        Zs = (Zs - Zs.mean(0)) / Zs.std(0)
        Zm = np.c_[np.ones(k_s), Zs]
        wide = tile_matrix(Zm, div_color(2.5), cell=0.2).shift(LEFT * 4.3 + UP * 0.3)
        w_lbl = VGroup(T(f"Z: k = {k_s} rows", 20, MUTED), T(f"{m_s}+1 columns", 20, MUTED)).arrange(DOWN, buff=0.06).next_to(wide, DOWN, buff=0.2)
        self.play(FadeIn(wide, lag_ratio=0.01), FadeIn(w_lbl))

        ZtZ = Zm.T @ Zm
        gram = tile_matrix(ZtZ, div_color(np.abs(ZtZ).max()), cell=0.2).shift(LEFT * 0.6 + UP * 0.3)
        g_lbl = T("ZᵀZ", 24, FG).next_to(gram, UP, buff=0.15)
        self.play(TransformFromCopy(wide, gram), FadeIn(g_lbl), run_time=1.2)

        # eigenvalues of ZᵀZ (intercept excluded from the penalty, so show the slope block)
        ev = np.sort(np.linalg.eigvalsh(ZtZ))[::-1]
        bars_ax = Line(ORIGIN, RIGHT * 4.2, color=MUTED, stroke_width=1.5).shift(RIGHT * 2.0 + DOWN * 1.2)
        floor = 1e-2  # log-scale floor: anything below shows as a zero stub
        top = np.log10(ev.max() / floor)
        bw_ = 4.2 / len(ev)

        def h_of(v):
            return max(2.6 * np.log10(max(v, floor) / floor) / top, 0.04)

        def eig_bars(vals, colors):
            return VGroup(*[
                Rectangle(width=bw_ * 0.75, height=h_of(v), stroke_width=0, fill_opacity=0.9, fill_color=c)
                .move_to(bars_ax.get_left() + RIGHT * (bw_ * (q + 0.5)) + UP * h_of(v) / 2)
                for q, (v, c) in enumerate(zip(vals, colors))
            ])

        tiny = ev < 1e-8 * ev.max()
        bars0 = eig_bars(ev, [BAD if t else FG for t in tiny])
        e_lbl = T("eigenvalues of ZᵀZ (log scale)", 20, MUTED).next_to(bars_ax, DOWN, buff=0.15)
        self.play(Create(bars_ax), FadeIn(e_lbl), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars0], lag_ratio=0.05))
        zero_lbl = T(f"{int(tiny.sum())} eigenvalues = 0", 22, BAD).next_to(bars0, UP, buff=0.25).align_to(bars_ax, RIGHT)
        self.play(FadeIn(zero_lbl), Flash(bars0[-1], color=BAD))
        sing = T("k < m + 1  →  ZᵀZ singular: β̂ not unique / unstable", 24, BAD).to_edge(UP, buff=0.5)
        self.play(Write(sing))
        self.play(gram.animate.set_opacity(0.35), run_time=0.3)
        self.play(gram.animate.set_opacity(1.0), run_time=0.3)
        self.wait(0.8)

        # --- the fix: + λR -----------------------------------------------------
        lam = 1.0
        diag = VGroup(*[
            SurroundingRectangle(gram[q][q], buff=0.02, color=GOOD, stroke_width=2.5) for q in range(1, Zm.shape[1])
        ])
        f_ridge = F(
            r"\hat\beta = (Z^\top Z + \lambda R)^{-1} Z^\top Y,\quad R=\mathrm{diag}(0,1,\dots,1)",
            "β̂ = (ZᵀZ + λR)⁻¹ ZᵀY,   R = diag(0, 1, …, 1)",
            32,
        ).to_edge(UP, buff=0.5)
        self.play(FadeOut(sing), Write(f_ridge))
        self.play(LaggedStart(*[Create(b) for b in diag], lag_ratio=0.05), run_time=1.0)
        ev_r = np.sort(np.linalg.eigvalsh(ZtZ + lam * np.diag(np.r_[0.0, np.ones(m_s)])))[::-1]
        bars1 = eig_bars(ev_r, [GOOD] * len(ev_r))
        ok_lbl = T("every eigenvalue ≥ λ → invertible", 22, GOOD).move_to(zero_lbl, aligned_edge=RIGHT)
        self.play(Transform(bars0, bars1), FadeTransform(zero_lbl, ok_lbl), run_time=1.2)
        self.say("Ridge: a small penalty on slopes only (intercept free) keeps every local solve stable", color=GOOD, wait=1.6)

        # --- residuals for the real neighbourhood → next step ----------------
        self.play(FadeOut(VGroup(wide, w_lbl, gram, g_lbl, diag, bars0, bars_ax, e_lbl, ok_lbl)))
        Yr = ridge_resid(y[idx], X[idx][:, Z_cols])
        Xr = ridge_resid(X[idx, j], X[idx][:, Z_cols])
        rc = div_color(2.0)
        col_y = tile_matrix(Yr[:show, None], rc, cell=0.26)
        col_x = tile_matrix(Xr[:show, None], rc, cell=0.26)
        res = VGroup(col_y, col_x).arrange(RIGHT, buff=0.3)
        res_h = VGroup(T("Ỹ", 24), T("x̃₂", 24, AMBER))
        for h, c in zip(res_h, res):
            h.next_to(c, UP, buff=0.12)
        res_all = VGroup(res, res_h).move_to(LEFT * 2.5 + DOWN * 0.3)
        nxt = VGroup(Arrow(LEFT, RIGHT, color=AMBER), T("KSG estimator (next)", 26, AMBER)).arrange(RIGHT, buff=0.2).next_to(res_all, RIGHT, buff=0.6)
        self.play(FadeIn(res_all, shift=UP * 0.2))
        self.play(FadeIn(nxt, shift=RIGHT * 0.2))
        self.wait(0.8)

        # --- batched over all n neighbourhoods ---------------------------------
        self.play(FadeOut(VGroup(res_all, nxt, f_ridge)))
        stack = VGroup()
        for s in range(14):
            card = RoundedRectangle(width=1.5, height=2.0, corner_radius=0.06, stroke_width=1.5,
                                    color=AMBER if s == 13 else MUTED, fill_color="#0E0E0E", fill_opacity=1)
            card.shift(RIGHT * 0.18 * s + UP * 0.1 * s)
            stack.add(card)
        stack.move_to(LEFT * 2.6)
        st_lbl = T("n neighbourhoods", 22, MUTED).next_to(stack, DOWN, buff=0.25)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in stack], lag_ratio=0.06), FadeIn(st_lbl), run_time=1.2)
        txt = VGroup(
            T("one batched tensor solve", 28, FG, weight=BOLD),
            T("(n × (m+1) × (m+1)), processed in chunks", 22, MUTED),
            T("each location only touches its k neighbours", 22, AMBER),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).next_to(stack, RIGHT, buff=1.0)
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in txt], lag_ratio=0.4))
        self.say("Cost grows with n · k — no n × n weight matrix", wait=2.0)
        self.clear_all()
