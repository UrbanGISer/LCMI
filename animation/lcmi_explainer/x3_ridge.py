"""X3 — Ridge partialling inside one neighbourhood (real Case-1 data)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcommon import *  # noqa: E402,F403


def tile_col(vals, color_fn, cell=0.2, gap=0.03):
    return VGroup(*[Square(cell, stroke_width=0, fill_opacity=1, fill_color=color_fn(v)) for v in vals]).arrange(DOWN, buff=gap)


def scatter(xv, yv, color, size=3.0, lim=3.0):
    ax = Axes(x_range=[-lim, lim], y_range=[-lim, lim], x_length=size, y_length=size,
              axis_config={"include_tip": False, "include_ticks": False, "color": MUTED, "stroke_width": 1})
    pts = VGroup(*[Dot(ax.c2p(np.clip(a, -lim * 0.97, lim * 0.97), np.clip(b, -lim * 0.97, lim * 0.97)), radius=0.035, color=color)
                   for a, b in zip(xv, yv)])
    return ax, pts


class X3Ridge(LCMIExplainer):
    def construct(self):
        d = load()
        N, X, Y, B = d["N"], d["X"], d["Y"], d["B"]
        j = 1
        bw = int(d["bw_sel"][j])
        lam = float(d["ridge_lambda"])
        r0, c0 = FOCAL
        i0 = rc_to_index(r0, c0, N)
        idx = neighbourhood(d, i0, bw)
        Z = X[idx][:, [0, 2]].astype(float)
        xr = lcmi_resid(X[idx, j].astype(float), Z, lam)
        yr = lcmi_resid(Y[idx].astype(float), Z, lam)

        self.title_card("03", "Ingredient ① · Ridge partialling", "Condition on Z by removing it — stably")

        # --- the neighbourhood ------------------------------------------------------
        with self.beat("ridge_hood"):
            img = tile_image(to_map(B[:, j], N), height=4.2, kind="seq", vmin=0).to_edge(LEFT, buff=0.6).shift(DOWN * 0.1)
            img.set_opacity(0.35)
            step = img.width / N
            cells = VGroup()
            for m in idx[1:]:
                rr, cc = N - 1 - m // N, m % N
                cells.add(Square(step * 0.9, stroke_width=0, fill_color=AMBER, fill_opacity=0.8).move_to(cell_center(img, rr, cc, N)))
            focal = Square(step * 1.6, stroke_width=0, fill_color=FG, fill_opacity=1).move_to(cell_center(img, r0, c0, N))
            lab = T("β₂ hotspot (faded)", 18, MUTED).next_to(img, UP, buff=0.1)
            self.play(FadeIn(img), FadeIn(lab))
            self.play(GrowFromCenter(focal))
            self.play(LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.01), run_time=1.4)
            k_lbl = T(f"bw = {bw} neighbours  (+ i itself)", 22, AMBER).next_to(img, DOWN, buff=0.2)
            self.play(FadeIn(k_lbl))

        # --- partial out Z -----------------------------------------------------------
        with self.beat("ridge_partial"):
            show = 12
            dcol = div_color(2.5)
            raw_y = (Y[idx[:show]] - Y[idx].mean()) / Y[idx].std()
            cols = [raw_y, X[idx[:show], j], X[idx[:show], 0], X[idx[:show], 2]]
            heads = [("Y", FG), ("X₂", AMBER), ("X₁", CYAN), ("X₃", VIOLET)]
            mat = VGroup(*[tile_col(c, dcol) for c in cols]).arrange(RIGHT, buff=0.16)
            hl = VGroup(*[T(h, 20, col).next_to(mc, UP, buff=0.1) for (h, col), mc in zip(heads, mat)])
            zbr = T("Z", 22, CYAN).next_to(VGroup(hl[2], hl[3]), UP, buff=0.12)
            dots = T("⋮", 24, MUTED).next_to(mat, DOWN, buff=0.06)
            data = VGroup(mat, hl, zbr, dots).move_to(LEFT * 0.4 + UP * 0.2)
            arrow = Arrow(img.get_right(), data.get_left(), buff=0.25, color=MUTED, stroke_width=2.5)
            self.play(GrowArrow(arrow), FadeIn(data, shift=LEFT * 0.2))
            eqs = VGroup(
                F(r"\tilde Y = Y - Z\hat\beta", "Ỹ = Y − Zβ̂", 32),
                F(r"\tilde X_2 = X_2 - Z\hat\gamma", "X̃₂ = X₂ − Zγ̂", 32),
                F(r"I(X_2;Y\mid Z)\ \rightarrow\ I(\tilde X_2;\tilde Y)", "I(X₂; Y | Z)  →  I(X̃₂; Ỹ)", 32),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).to_edge(RIGHT, buff=0.5).shift(UP * 0.6)
            self.play(Write(eqs[0]), Write(eqs[1]))
            self.play(Write(eqs[2]))

        # --- the ridge penalty -----------------------------------------------------------
        with self.beat("ridge_penalty"):
            f_r = F(
                r"\hat\beta = (Z^\top Z + \lambda R)^{-1} Z^\top Y,\quad R = \mathrm{diag}(0,1,\dots,1),\quad \lambda = 10^{-4}",
                "β̂ = (ZᵀZ + λR)⁻¹ ZᵀY,   R = diag(0, 1, …, 1),   λ = 10⁻⁴",
                30,
            ).to_edge(UP, buff=0.4)
            self.play(Write(f_r))
            warn = VGroup(
                T("many covariates, few neighbours", 22, BAD),
                T("→ ZᵀZ ill-conditioned / singular", 22, BAD),
                T("+ λ on slopes (not intercept)", 22, GOOD),
                T("→ every local solve stable", 22, GOOD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).next_to(eqs, DOWN, buff=0.45, aligned_edge=LEFT)
            warn.shift(LEFT * max(0.0, warn.get_right()[0] - 6.8))
            self.play(FadeIn(warn[:2], shift=UP * 0.1))
            self.play(FadeIn(warn[2:], shift=UP * 0.1))

        # --- before / after scatter ------------------------------------------------------
        with self.beat("ridge_effect"):
            self.play(FadeOut(VGroup(data, arrow, eqs, warn, f_r, cells, focal, k_lbl, lab)), FadeOut(img))
            xs_raw = (X[idx, j] - X[idx, j].mean()) / X[idx, j].std()
            ys_raw = (Y[idx] - Y[idx].mean()) / Y[idx].std()
            ax1, p1 = scatter(xs_raw, ys_raw, MUTED)
            ax2, p2 = scatter(xr, yr, AMBER)
            mi1 = lcmi_ksg(xs_raw, ys_raw, int(d["k_sel"][j]))[0]
            mi2 = lcmi_ksg(xr, yr, int(d["k_sel"][j]))[0]
            g1 = VGroup(T("raw:  X₂ vs Y", 24, MUTED), VGroup(ax1, p1), T(f"MI = {mi1:.3f} nats", 22, MUTED)).arrange(DOWN, buff=0.15)
            g2 = VGroup(T("partialled:  X̃₂ vs Ỹ", 24, AMBER), VGroup(ax2, p2), T(f"MI = {mi2:.3f} nats", 22, AMBER)).arrange(DOWN, buff=0.15)
            VGroup(g1, g2).arrange(RIGHT, buff=1.6).shift(UP * 0.2)
            arr = Arrow(g1.get_right(), g2.get_left(), buff=0.25, color=MUTED)
            self.play(FadeIn(g1))
            self.play(GrowArrow(arr), FadeIn(g2[0]), Create(ax2))
            self.play(TransformFromCopy(p1, p2), run_time=1.6)
            self.play(FadeIn(g2[2]))

        # --- batched ---------------------------------------------------------------------------
        with self.beat("ridge_batch"):
            self.play(FadeOut(VGroup(g1, g2, arr)))
            stack = VGroup()
            for s in range(16):
                card = RoundedRectangle(width=1.4, height=1.9, corner_radius=0.06, stroke_width=1.4,
                                        color=AMBER if s == 15 else MUTED, fill_color="#0E0E0E", fill_opacity=1)
                stack.add(card.shift(RIGHT * 0.16 * s + UP * 0.09 * s))
            stack.move_to(LEFT * 3.0 + UP * 0.2)
            st = T("n = 10 000 neighbourhoods", 22, MUTED).next_to(stack, DOWN, buff=0.25)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in stack], lag_ratio=0.05), FadeIn(st), run_time=1.4)
            txt = VGroup(
                T("one batched tensor solve", 30, FG, weight=BOLD),
                T(f"n × (bw+1) × (p−1) → chunks of 2 000", 22, MUTED),
                T("cost ∝ n · bw   (never n²)", 26, GOOD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).next_to(stack, RIGHT, buff=1.0)
            self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in txt], lag_ratio=0.4))
        self.clear_all()
