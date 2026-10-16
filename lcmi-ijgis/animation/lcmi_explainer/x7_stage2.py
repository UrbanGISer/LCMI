"""X7 — Stage 2: LOWESS shape G, H = (S/S̄)⊙G, global α, then CMI-weighted local WLS."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcommon import *  # noqa: E402,F403


def lowess_at(x, y, x0, frac=0.25):
    """One evaluation of lcmi._lowess_curve: tricube-weighted line on the nearest frac·n points."""
    n = len(x)
    h = max(int(n * frac), 5)
    idx = np.argpartition(np.abs(x - x0), h - 1)[:h]
    dl = np.abs(x[idx] - x0)
    w = (1 - (dl / (dl.max() + 1e-8)) ** 3) ** 3
    sw = np.sqrt(w)
    A = np.c_[sw, x[idx] * sw]
    b = np.linalg.lstsq(A, y[idx] * sw, rcond=None)[0]
    return b[0] + b[1] * x0, b[1], float(dl.max())


class X7Stage2(LCMIExplainer):
    def construct(self):
        d = load()
        N, X, S, G, H, B = d["N"], d["X"], d["S"], d["G"], d["H"], d["B"]
        alpha, Yr = d["alpha"], d["y_resid"]
        j = 1
        xj, yj = X[:, j].astype(float), Yr[:, j].astype(float)

        self.title_card("07", "Stage 2 · Reconstruction", "shape from LOWESS, strength from CMI")

        lim_y = 3.0
        axes = Axes(x_range=[-3.6, 3.6, 1], y_range=[-lim_y, lim_y, 1], x_length=6.8, y_length=4.2,
                    axis_config={"include_tip": False, "include_ticks": False, "color": MUTED, "stroke_width": 1.2})
        axes.shift(LEFT * 2.2 + DOWN * 0.15)
        xl = T("X₂", 22, AMBER).next_to(axes.x_axis, RIGHT, buff=0.08)
        yl = T("partial residual of y (X₁, X₃ removed)", 20, MUTED).next_to(axes.y_axis, UP, buff=0.08)
        sub = np.random.default_rng(3).choice(d["n"], 900, replace=False)
        pts = VGroup(*[Dot(axes.c2p(np.clip(xj[s], -3.5, 3.5), np.clip(yj[s], -2.9, 2.9)), radius=0.017, color=MUTED) for s in sub])

        with self.beat("s2_partial"):
            self.play(Create(axes), FadeIn(xl), FadeIn(yl))
            self.play(FadeIn(pts, lag_ratio=0.002), run_time=1.6)

        # --- LOWESS: sliding tricube window -----------------------------------------------------
        with self.beat("s2_lowess"):
            info = VGroup(
                T("window: 25 % of the data", 22, CYAN),
                T("weights: tricube (1 − |d|³)³", 22, CYAN),
                T("fit: weighted straight line", 22, CYAN),
                T("keep: its value at the centre", 22, AMBER),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).next_to(axes, RIGHT, buff=0.5).shift(UP * 0.6)
            self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.15) for t in info], lag_ratio=0.25), run_time=1.2)
            xt = ValueTracker(float(np.quantile(xj, 0.005)))

            def window():
                x0 = xt.get_value()
                y0, slope, half = lowess_at(xj, yj, x0)
                left, right = max(x0 - half, -3.6), min(x0 + half, 3.6)
                band = Rectangle(width=axes.c2p(right, 0)[0] - axes.c2p(left, 0)[0], height=axes.y_length,
                                 stroke_width=0, fill_color=CYAN, fill_opacity=0.12)
                band.move_to([(axes.c2p(left, 0)[0] + axes.c2p(right, 0)[0]) / 2, axes.get_center()[1], 0])
                xa, xb = x0 - half * 0.8, x0 + half * 0.8
                seg = Line(axes.c2p(xa, np.clip(y0 + slope * (xa - x0), -lim_y, lim_y)),
                           axes.c2p(xb, np.clip(y0 + slope * (xb - x0), -lim_y, lim_y)), color=CYAN, stroke_width=3)
                dot = Dot(axes.c2p(x0, y0), radius=0.07, color=AMBER)
                return VGroup(band, seg, dot)

            win = always_redraw(window)
            self.add(win)
            trace = TracedPath(lambda: win[2].get_center(), stroke_color=AMBER, stroke_width=4)
            self.add(trace)
            self.play(xt.animate.set_value(float(np.quantile(xj, 0.995))), run_time=7.0, rate_func=linear)
            self.remove(win)
            keep = np.abs(d["pdp_x"][j]) <= 3.55
            g_curve = axes.plot_line_graph(d["pdp_x"][j][keep], np.clip(d["pdp_y"][j][keep], -lim_y, lim_y), add_vertex_dots=False, line_color=AMBER, stroke_width=4)
            self.play(FadeOut(trace), FadeIn(g_curve))
            g_lab = T("G₂(x): global response curve", 24, AMBER).next_to(axes, DOWN, buff=0.2)
            self.play(FadeIn(g_lab))

        # --- H = (S/S̄) ⊙ G ---------------------------------------------------------------------
        with self.beat("s2_h"):
            self.play(FadeOut(VGroup(axes, xl, yl, pts, info, g_curve, g_lab)))
            s_norm = S[:, j] / S[:, j].mean()
            hh = 2.9
            im_s = tile_image(to_map(s_norm, N), height=hh, kind="seq", vmin=0)
            im_g = tile_image(to_map(G[:, j], N), height=hh, kind="div", vmax=float(np.quantile(np.abs(G[:, j]), 0.98)))
            im_h = tile_image(to_map(H[:, j], N), height=hh, kind="div", vmax=float(np.quantile(np.abs(H[:, j]), 0.99)))
            ops = [T("⊙", 48), T("=", 48)]
            row = Group(im_s, ops[0], im_g, ops[1], im_h).arrange(RIGHT, buff=0.35).shift(UP * 0.2)
            heads = VGroup(
                T("S₂ / S̄₂", 24, AMBER).next_to(im_s, UP, buff=0.12),
                T("G₂(X₂)", 24, AMBER).next_to(im_g, UP, buff=0.12),
                T("H₂", 24, FG).next_to(im_h, UP, buff=0.12),
            )
            roles = VGroup(
                T("where: strength", 20, MUTED).next_to(im_s, DOWN, buff=0.12),
                T("how: shape", 20, MUTED).next_to(im_g, DOWN, buff=0.12),
                T("local effect signal", 20, MUTED).next_to(im_h, DOWN, buff=0.12),
            )
            f_h = F(r"H_{ij} = \frac{S_j(i)}{\bar S_j}\,G_j(x_{ij})", "Hᵢⱼ = ( Sⱼ(i) / S̄ⱼ ) · Gⱼ(xᵢⱼ)", 34).to_edge(UP, buff=0.4)
            self.play(FadeIn(im_s), FadeIn(heads[0]), FadeIn(roles[0]))
            self.play(FadeIn(im_g), FadeIn(heads[1]), FadeIn(roles[1]), FadeIn(ops[0]))
            self.play(FadeIn(ops[1]), FadeIn(im_h, shift=LEFT * 0.3), FadeIn(heads[2]), FadeIn(roles[2]), Write(f_h))

        # --- global α → ŷ -------------------------------------------------------------------------
        with self.beat("s2_alpha"):
            self.play(FadeOut(Group(im_s, im_g, ops[0], ops[1], heads[:2], roles, f_h)), FadeOut(heads[2]))
            smalls = Group(*[tile_image(to_map(H[:, v], N), height=1.75, kind="div", vmax=float(np.quantile(np.abs(H[:, v]), 0.99))) for v in range(3)])
            smalls.arrange(DOWN, buff=0.22).to_edge(LEFT, buff=1.0)
            self.play(ReplacementTransform(im_h, smalls[1]))
            self.play(FadeIn(smalls[0]), FadeIn(smalls[2]))
            hl = VGroup(*[T(f"H{SUBS_IDX[v]}", 22, VAR_COLORS[v]).next_to(smalls[v], LEFT, buff=0.15) for v in range(3)])
            al = VGroup()
            for v in range(3):
                box = Square(0.62, color=VAR_COLORS[v], stroke_width=1.5, fill_color=VAR_COLORS[v], fill_opacity=0.2)
                al.add(VGroup(box, T(f"{alpha[v]:.2f}", 20).move_to(box)).next_to(smalls[v], RIGHT, buff=0.35))
            a_lab = T("α", 26, MUTED).next_to(al, UP, buff=0.12)
            self.play(FadeIn(hl), LaggedStart(*[FadeIn(a, shift=LEFT * 0.2) for a in al], lag_ratio=0.2), FadeIn(a_lab))
            f_y = F(r"\hat y_i = \bar y_{\mathcal N(i)} + \sum_j \alpha_j H_{ij}", "ŷᵢ = ȳ_N(i) + Σⱼ αⱼ Hᵢⱼ", 34).to_edge(UP, buff=0.4).shift(RIGHT * 1.5)
            self.play(Write(f_y))
            yv = float(np.quantile(np.abs(d["Y"]), 0.98))
            im_hat = tile_image(to_map(d["y_hat"], N), height=3.0, kind="div", vmax=yv).move_to(RIGHT * 1.9 + DOWN * 0.3)
            im_y = tile_image(to_map(d["Y"], N), height=3.0, kind="div", vmax=yv).move_to(RIGHT * 5.3 + DOWN * 0.3)
            self.play(FadeIn(im_hat), FadeIn(T("ŷ (baseline)", 22, AMBER).next_to(im_hat, UP, buff=0.12)))
            self.play(FadeIn(im_y), FadeIn(T("y (observed)", 22, MUTED).next_to(im_y, UP, buff=0.12)))
            r2 = T(f"R² = {float(d['r2']):.3f}", 30, GOOD, weight=BOLD).next_to(Group(im_hat, im_y), DOWN, buff=0.3)
            self.play(Write(r2))
        self.clear_all()

        # --- local β by CMI-weighted WLS on LOWESS features -----------------------------------
        with self.beat("s2_wls"):
            f_w = F(
                r"w_{ik} = \underbrace{e^{-d_{ik}^2/2h^2}}_{\text{distance}}\cdot\underbrace{\bar S(k)}_{\text{local CMI}}",
                "wᵢₖ = exp(−dᵢₖ²/2h²) · S̄(k)     (distance × local CMI)",
                32,
            ).to_edge(UP, buff=0.4)
            f_b = F(
                r"\hat\beta_i = \arg\min_\beta \sum_{k\in\mathcal N(i)} w_{ik}\Big(y_k - \beta_0 - \sum_j \beta_j\, G^{raw}_j(x_{kj})\Big)^2",
                "β̂ᵢ = argmin Σₖ wᵢₖ ( yₖ − β₀ − Σⱼ βⱼ G_raw,ⱼ(xₖⱼ) )²",
                30,
            ).next_to(f_w, DOWN, buff=0.3)
            self.play(Write(f_w))
            # visual: neighbours of a focal location, brightness = weight
            r0, c0 = FOCAL
            i0 = rc_to_index(r0, c0, N)
            bw = int(max(d["bw_sel"]))
            idx = neighbourhood(d, i0, bw)[1:]
            coords = np.c_[d["u"], d["v"]]
            dist = np.hypot(*(coords[idx] - coords[i0]).T)
            h_bw = np.sqrt(float(np.median(d["bw_sel"])) / (np.pi * d["n"]))
            w = np.exp(-dist ** 2 / (2 * h_bw ** 2)) * (S[idx].mean(1) + 1e-6)
            w = w / w.max()
            # zoomed 17×17 window around the focal location: brightness = WLS weight
            half = 8
            wmap = np.zeros((2 * half + 1, 2 * half + 1))
            for m, ww in zip(idx, w):
                rr, cc = N - 1 - m // N - r0 + half, m % N - c0 + half
                if 0 <= rr <= 2 * half and 0 <= cc <= 2 * half:
                    wmap[rr, cc] = ww
            win = CellGrid(wmap, lambda v: interpolate_color(ManimColor(DIM), ManimColor(AMBER), float(v)), side=3.4)
            win.move_to(LEFT * 3.0 + DOWN * 1.35)
            focal = Square(win.step * 0.9, stroke_width=0, fill_color=FG, fill_opacity=1).move_to(win.cell(half, half))
            wlab = T("neighbours of i, brightness = weight", 20, AMBER).next_to(win, UP, buff=0.12)
            grp = VGroup(win, focal, wlab)
            self.play(FadeIn(win, lag_ratio=0.004), FadeIn(focal), FadeIn(wlab), run_time=1.4)
            self.play(Write(f_b))
            feat = VGroup(
                T("features: G_raw = LOWESS of raw-scale", 22, MUTED),
                T("partial residuals → units of y", 22, MUTED),
                T("one weighted fit per location", 22, FG),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(win, RIGHT, buff=0.8)
            self.play(FadeIn(feat))

        with self.beat("s2_result"):
            self.play(FadeOut(VGroup(grp, feat, f_b)), f_w.animate.scale(0.8).to_edge(UP, buff=0.3))
            bwls = d["beta_wls"]
            cols = Group()
            for v in range(3):
                g_hat = tile_image(to_map(bwls[:, v], N), height=2.0, kind="seq",
                                   vmin=float(np.quantile(bwls[:, v], 0.01)), vmax=float(np.quantile(bwls[:, v], 0.99)))
                g_true = tile_image(to_map(B[:, v], N), height=2.0, kind="seq", vmin=0)
                r = np.corrcoef(bwls[:, v], B[:, v])[0, 1]
                cols.add(Group(T(f"β̂{SUBS_IDX[v]} (LCMI)", 20, VAR_COLORS[v]), g_hat, g_true, T(f"true β{SUBS_IDX[v]}   r = {r:.3f}", 19, FG)).arrange(DOWN, buff=0.12))
            cols.arrange(RIGHT, buff=0.6).shift(DOWN * 0.25 + LEFT * 1.3)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cols], lag_ratio=0.25), run_time=1.8)
            steps = T("+ global scale correction  + CMI-weighted smoothing", 20, MUTED).next_to(f_w, DOWN, buff=0.15)
            self.play(FadeIn(steps))
            r2w = VGroup(T("R²", 30, GOOD, weight=BOLD), T(f"{float(d['r2']):.3f} → {float(d['r2_wls']):.3f}", 28, GOOD, weight=BOLD)).arrange(DOWN, buff=0.15)
            r2w.next_to(cols, RIGHT, buff=0.5)
            self.play(Write(r2w))
        self.clear_all()
