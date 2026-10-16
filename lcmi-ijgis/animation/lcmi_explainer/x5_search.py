"""X5 — Data-driven choice of k (KSG) and bw (neighbourhood size): the evaluation rules."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcommon import *  # noqa: E402,F403


def probe_mi(d, j, bw, k, probes):
    """lcmi._score_bw: local MI at the probe locations for one candidate bandwidth."""
    from scipy.spatial import cKDTree

    coords = np.c_[d["u"], d["v"]]
    _, nn = cKDTree(coords).query(coords[probes], k=bw + 1)
    zc = [c for c in range(3) if c != j]
    out = []
    for idx in nn:
        Z = d["X"][idx][:, zc].astype(float)
        xr = lcmi_resid(d["X"][idx, j].astype(float), Z)
        yr = lcmi_resid(d["Y"][idx].astype(float), Z)
        out.append(lcmi_ksg(xr, yr, k)[0])
    return np.array(out)


def golden_replay(scores: dict, coarse: list):
    """Replay lcmi._search_bw's refinement on the recorded scores → list of (lo, hi, c1, c2)."""
    best = max(coarse, key=lambda b: scores[b])
    lo, hi = max(15, best - 60), best + 60
    steps = []
    for _ in range(4):
        c1 = max(15, int(round(hi - 0.618 * (hi - lo))))
        c2 = max(15, int(round(lo + 0.618 * (hi - lo))))
        steps.append((lo, hi, c1, c2))
        if scores.get(c1, -1) >= scores.get(c2, -1):
            hi = c2
        else:
            lo = c1
    return steps


class X5Search(LCMIExplainer):
    def construct(self):
        d = load()
        N, S = d["N"], d["S"]
        k_cand, k_scores = d["k_cand"], d["k_scores"]
        bw_cand, bw_scores = d["bw_cand"], d["bw_scores"]
        k_sel, bw_sel = d["k_sel"], d["bw_sel"]
        j = 1

        self.title_card("05", "Choosing k and bw", "Two evaluation rules, one per hyperparameter")

        with self.beat("search_intro"):
            cards = VGroup()
            for name, desc, col in [("k", "KSG neighbour count", VIOLET), ("bw", "neighbourhood size", CYAN)]:
                box = RoundedRectangle(width=4.6, height=1.6, corner_radius=0.12, color=col, stroke_width=2)
                txt = VGroup(T(name, 44, col, weight=BOLD), T(desc, 22, MUTED)).arrange(DOWN, buff=0.12).move_to(box)
                cards.add(VGroup(box, txt))
            cards.arrange(RIGHT, buff=0.8).shift(UP * 0.3)
            per = T("selected separately for X₁, X₂, X₃", 24, FG).next_to(cards, DOWN, buff=0.5)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.3))
            self.play(FadeIn(per))

        # --- k: maximise global MI of the ridge residuals --------------------------------
        with self.beat("search_k"):
            self.play(FadeOut(VGroup(cards, per)))
            rule = F(r"k^{*} = \arg\max_{k\in\{4,\dots,12\}}\ \hat I_{KSG}(\tilde X_j;\tilde Y;\,k)",
                     "k* = argmax over k ∈ {4,…,12} of global KSG MI(X̃ⱼ; Ỹ)", 32).to_edge(UP, buff=0.4)
            self.play(Write(rule))
            panels = VGroup()
            for v in range(3):
                sc = k_scores[:, v]
                lo, hi = sc.min(), sc.max()
                bars = VGroup()
                for q, kv in enumerate(k_cand):
                    h = 0.25 + 1.9 * (sc[q] - lo) / max(hi - lo, 1e-12)
                    sel = int(kv) == int(k_sel[v])
                    bar = Rectangle(width=0.42, height=h, stroke_width=0, fill_opacity=0.95,
                                    fill_color=VAR_COLORS[v] if sel else DIM)
                    bars.add(bar)
                bars.arrange(RIGHT, buff=0.12, aligned_edge=DOWN)
                ticks = VGroup(*[T(str(int(kv)), 18, MUTED).next_to(b, DOWN, buff=0.08) for kv, b in zip(k_cand, bars)])
                head = T(f"X{SUBS_IDX[v]}   →  k = {int(k_sel[v])}", 24, VAR_COLORS[v]).next_to(bars, UP, buff=0.25)
                rng_lbl = T(f"{lo:.3f} … {hi:.3f}", 16, MUTED).next_to(ticks, DOWN, buff=0.1)
                panels.add(VGroup(head, bars, ticks, rng_lbl))
            panels.arrange(RIGHT, buff=1.0, aligned_edge=DOWN).shift(DOWN * 0.3)
            zoom = T("bar heights zoomed to each variable's score range", 18, MUTED).next_to(panels, DOWN, buff=0.25)
            for pnl in panels:
                self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in pnl[1]], lag_ratio=0.1), FadeIn(pnl[2]), FadeIn(pnl[3]), run_time=0.8)
                self.play(FadeIn(pnl[0], shift=DOWN * 0.1), run_time=0.4)
            self.play(FadeIn(zoom))

        # --- bw: probes -------------------------------------------------------------------------
        probes = np.random.default_rng(int(42 + j)).choice(d["n"], size=120, replace=False)
        with self.beat("search_probes"):
            self.play(FadeOut(VGroup(panels, zoom, rule)))
            img = tile_image(to_map(S[:, j], N), height=4.4, kind="seq", vmin=0).to_edge(LEFT, buff=0.7).shift(DOWN * 0.1)
            img.set_opacity(0.4)
            step = img.width / N
            pdots = VGroup(*[
                Dot(cell_center(img, N - 1 - m // N, m % N, N), radius=0.045, color=FG) for m in probes
            ])
            self.play(FadeIn(img))
            self.play(LaggedStart(*[GrowFromCenter(p) for p in pdots], lag_ratio=0.01), run_time=1.2)
            plab = T("120 random probe locations (X₂)", 22, FG).next_to(img, UP, buff=0.12)
            self.play(FadeIn(plab))
            rings = VGroup()
            for p in pdots[:6]:
                rings.add(Circle(radius=step * np.sqrt(30 / np.pi), color=CYAN, stroke_width=1.5).move_to(p))
            self.play(Create(rings))
            for bwv in (60, 90, 122):
                self.play(*[r.animate.scale_to_fit_width(2 * step * np.sqrt(bwv / np.pi)) for r in rings], run_time=0.5)

        # --- bw: the scoring rule (strips of probe MI per candidate) ------------------------------
        with self.beat("search_rule"):
            show_bw = [30, 60, 90, 122]
            vals = {b: probe_mi(d, j, b, int(k_sel[j]), probes) for b in show_bw}
            ymax = float(np.quantile(np.concatenate(list(vals.values())), 0.99)) * 1.1
            ax = Axes(x_range=[15, 140, 15], y_range=[0, ymax, ymax / 4], x_length=6.0, y_length=3.8,
                      axis_config={"include_tip": False, "color": MUTED, "stroke_width": 1.2, "include_ticks": False})
            ax.to_edge(RIGHT, buff=0.5).shift(DOWN * 0.3)
            xlab = T("bw", 22, MUTED).next_to(ax.x_axis, RIGHT, buff=0.1)
            ylab = T("local MI at probes", 20, MUTED).next_to(ax.y_axis, UP, buff=0.1)
            f_s = F(r"\mathrm{score}(bw) = \overline{I} - 0.15\,\mathrm{sd}(I)", "score(bw) = mean(I) − 0.15 · sd(I)", 32).to_edge(UP, buff=0.4).shift(RIGHT * 2.0)
            self.play(Create(ax), FadeIn(xlab), FadeIn(ylab), FadeOut(rings))
            rng = np.random.default_rng(0)
            strips = VGroup()
            marks = VGroup()
            for b in show_bw:
                v = vals[b]
                jit = rng.uniform(-3.5, 3.5, len(v))
                strips.add(VGroup(*[Dot(ax.c2p(b + jj, min(vv, ymax)), radius=0.025, color=CYAN, fill_opacity=0.6) for vv, jj in zip(v, jit)]))
                mu, sd = v.mean(), v.std()
                sc = mu - 0.15 * sd
                bar = Line(ax.c2p(b, max(mu - sd, 0)), ax.c2p(b, min(mu + sd, ymax)), color=FG, stroke_width=2)
                mean_m = Line(ax.c2p(b - 5, mu), ax.c2p(b + 5, mu), color=FG, stroke_width=3)
                score_m = Dot(ax.c2p(b, sc), radius=0.07, color=AMBER)
                marks.add(VGroup(bar, mean_m, score_m))
            self.play(LaggedStart(*[FadeIn(s, lag_ratio=0.01) for s in strips], lag_ratio=0.3), run_time=1.6)
            self.play(Write(f_s))
            self.play(LaggedStart(*[FadeIn(m) for m in marks], lag_ratio=0.25), run_time=1.2)
            legend = VGroup(
                VGroup(Line(LEFT * 0.2, RIGHT * 0.2, color=FG, stroke_width=3), T("mean ± sd", 18, MUTED)).arrange(RIGHT, buff=0.1),
                VGroup(Dot(radius=0.07, color=AMBER), T("score", 18, AMBER)).arrange(RIGHT, buff=0.1),
            ).arrange(RIGHT, buff=0.4).next_to(ax, DOWN, buff=0.2)
            self.play(FadeIn(legend))

        # --- bw: coarse grid + golden-section refinement (recorded scores) -----------------------
        with self.beat("search_golden"):
            self.play(FadeOut(VGroup(strips, marks, legend, ylab, pdots, plab)), FadeOut(img))
            sc_map = {int(b): float(s) for b, s in zip(bw_cand, bw_scores[:, j])}
            smin, smax = min(sc_map.values()), max(sc_map.values())
            ax2 = Axes(x_range=[15, 160, 15], y_range=[smin - 0.1 * (smax - smin), smax + 0.15 * (smax - smin), 1],
                       x_length=7.5, y_length=3.6,
                       axis_config={"include_tip": False, "color": MUTED, "stroke_width": 1.2, "include_ticks": False})
            ax2.move_to(LEFT * 1.6 + DOWN * 0.4)
            ylab2 = T("score (X₂)", 20, MUTED).next_to(ax2.y_axis, UP, buff=0.1)
            self.play(ReplacementTransform(ax, ax2), xlab.animate.next_to(ax2.x_axis, RIGHT, buff=0.1), FadeIn(ylab2))
            coarse = [30, 60, 90]
            cdots = VGroup(*[Dot(ax2.c2p(b, sc_map[b]), radius=0.08, color=FG) for b in coarse])
            clabs = VGroup(*[T(str(b), 18, MUTED).next_to(ax2.c2p(b, ax2.y_range[0]), DOWN, buff=0.1) for b in coarse])
            g_lbl = T("coarse grid", 22, FG).next_to(ax2, UP, buff=0.35)
            self.play(FadeIn(g_lbl), LaggedStart(*[GrowFromCenter(c) for c in cdots], lag_ratio=0.3), FadeIn(clabs))
            steps = golden_replay(sc_map, coarse)
            y_br = ax2.y_range[0] + 0.04 * (ax2.y_range[1] - ax2.y_range[0])
            bracket = None
            g2 = T("golden-section refinement", 22, AMBER).move_to(g_lbl, aligned_edge=LEFT)
            self.play(FadeTransform(g_lbl, g2))
            for lo, hi, c1, c2 in steps:
                new_br = Line(ax2.c2p(lo, y_br), ax2.c2p(min(hi, 158), y_br), color=AMBER, stroke_width=6)
                pts = VGroup(*[Dot(ax2.c2p(c, sc_map[c]), radius=0.07, color=AMBER) for c in (c1, c2) if c in sc_map])
                if bracket is None:
                    bracket = new_br
                    self.play(Create(bracket), FadeIn(pts), run_time=0.6)
                else:
                    self.play(Transform(bracket, new_br), FadeIn(pts), run_time=0.6)
            best = int(bw_sel[j])
            star = Star(n=5, outer_radius=0.18, color=GOOD, fill_opacity=1).move_to(ax2.c2p(best, sc_map[best]))
            self.play(GrowFromCenter(star))
            table = VGroup(
                T("selected", 22, MUTED),
                *[T(f"X{SUBS_IDX[v]}:  k = {int(k_sel[v])},  bw = {int(bw_sel[v])}", 24, VAR_COLORS[v]) for v in range(3)],
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(ax2, RIGHT, buff=0.6)
            self.play(FadeIn(table, shift=LEFT * 0.2))
        self.clear_all()
