"""X8 — Accuracy vs. GWR / MGWR / GeoShapley, run time at 10⁴, and scaling to 10⁶."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcommon import *  # noqa: E402,F403
from common import _ramp  # noqa: E402


def r_color(r: float):
    return _ramp(["#2A1414", "#7C2D12", "#B45309", "#FACC15", "#5BD17A"], (max(r, 0.0)) ** 2)


class X8Benchmark(LCMIExplainer):
    def construct(self):
        self.title_card("08", "Accuracy and scale", "Case 1 benchmark, then one million points")
        models = BENCH["models"]
        P = BENCH["pearson"]

        # --- accuracy table ---------------------------------------------------------------------
        cw, ch = 1.45, 0.72
        head = VGroup(*[T(t, 22, MUTED) for t in ["", "r(β₁)", "r(β₂)", "r(β₃)", "R²"]])
        rows = VGroup()
        for m, name in enumerate(models):
            cells = VGroup(T(name, 24, AMBER if name == "LCMI" else FG, weight=BOLD if name == "LCMI" else NORMAL))
            for v in range(3):
                r = P[m][v]
                box = Rectangle(width=cw * 0.92, height=ch * 0.85, stroke_width=0, fill_color=r_color(r), fill_opacity=1)
                cells.add(VGroup(box, T(f"{r:+.3f}".replace("+", " ").replace("-0.000", " 0.000"), 22, "#0B0B0B" if r > 0.6 else FG).move_to(box)))
            cells.add(T(f"{BENCH['r2'][m]:.3f}", 22, FG))
            rows.add(cells)
        grid = VGroup(head, *rows)
        for ri, row in enumerate(grid):
            for ci, cell in enumerate(row):
                if ci == 0:
                    cell.move_to([-2.0, 1.5 - ri * ch, 0], aligned_edge=RIGHT)
                else:
                    cell.move_to([-0.9 + (ci - 1) * cw, 1.5 - ri * ch, 0])
        grid.shift(UP * 0.1)
        note = T("Pearson r between estimated and true coefficient surfaces · n = 10 000", 18, MUTED).next_to(grid, DOWN, buff=0.25)

        with self.beat("bench_r"):
            self.play(FadeIn(head))
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.2), FadeIn(note), run_time=1.6)
            box_lin = SurroundingRectangle(VGroup(rows[2][1], rows[3][1]), color=GOOD, buff=0.05)
            box_nl = SurroundingRectangle(VGroup(rows[2][2], rows[3][3]), color=BAD, buff=0.05)
            self.play(Create(box_lin))
            self.play(Create(box_nl))

        with self.beat("bench_geo"):
            self.play(FadeOut(box_lin), FadeOut(box_nl))
            box_geo = SurroundingRectangle(rows[1], color=BAD, buff=0.06)
            box_l = SurroundingRectangle(rows[0], color=GOOD, buff=0.06)
            self.play(Create(box_geo))
            self.play(Create(box_l))

        # --- time at n = 10^4 (log bars) -----------------------------------------------------------
        with self.beat("bench_time"):
            self.play(FadeOut(VGroup(grid, note, box_geo, box_l)))
            t = BENCH["time_10k"]
            order = [0, 2, 1, 3]
            unit = 2.2  # inches per decade
            bars = VGroup()
            for q, m in enumerate(order):
                length = unit * (np.log10(t[m]) + 0.3)
                bar = Rectangle(width=length, height=0.55, stroke_width=0, fill_color=AMBER if m == 0 else MUTED, fill_opacity=0.95)
                bar.move_to([-3.6 + length / 2, 1.3 - q * 0.85, 0])
                name = T(models[m], 24, AMBER if m == 0 else FG).next_to(bar, LEFT, buff=0.2).align_to([-3.8, 0, 0], RIGHT)
                val = T(human_time(t[m]) if t[m] >= 120 else f"{t[m]:.1f} s", 22, FG).next_to(bar, RIGHT, buff=0.15)
                bars.add(VGroup(bar, name, val))
            ttl = T("run time at n = 10 000 (log scale)", 22, MUTED).to_edge(UP, buff=0.5)
            self.play(FadeIn(ttl))
            for b in bars:
                self.play(GrowFromEdge(b[0], LEFT), FadeIn(b[1]), run_time=0.6)
                self.play(FadeIn(b[2]), run_time=0.3)

        # --- scaling to 10^6 (log–log) --------------------------------------------------------------
        with self.beat("bench_scale"):
            self.play(FadeOut(VGroup(bars, ttl)))
            ax = Axes(x_range=[2.5, 6.2, 1], y_range=[0, 7.2, 1], x_length=8.4, y_length=4.2,
                      axis_config={"include_tip": False, "color": MUTED, "stroke_width": 1.2, "include_ticks": True})
            ax.shift(UP * 0.3 + LEFT * 0.6)
            xt = VGroup(*[T(f"10{s}", 20, MUTED).next_to(ax.c2p(e, 0), DOWN, buff=0.15) for e, s in [(3, "³"), (4, "⁴"), (5, "⁵"), (6, "⁶")]])
            yticks = [(0, "1 s"), (np.log10(60), "1 min"), (np.log10(3600), "1 h"), (np.log10(86400), "1 day"), (np.log10(30 * 86400), "1 month")]
            yt = VGroup(*[T(lbl, 18, MUTED).next_to(ax.c2p(2.5, e), LEFT, buff=0.12) for e, lbl in yticks])
            grid_l = VGroup(*[DashedLine(ax.c2p(2.5, e), ax.c2p(6.2, e), color=DIM, stroke_width=1) for e, _ in yticks[1:]])
            xlab = T("n (observations)", 20, MUTED).next_to(ax.x_axis, RIGHT, buff=0.3)
            self.play(Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(grid_l), FadeIn(xlab))
            pts = [ax.c2p(np.log10(n), np.log10(s)) for n, s in zip(SCALING["n"], SCALING["seconds"])]
            dots = VGroup(*[Dot(p, radius=0.07, color=AMBER) for p in pts])
            line = VMobject(color=AMBER, stroke_width=4).set_points_as_corners(pts)
            self.play(Create(line), LaggedStart(*[GrowFromCenter(dd) for dd in dots], lag_ratio=0.15), run_time=2.0)
            lab = T(f"LCMI, measured · 10⁶ in {SCALING['seconds'][-1]:.0f} s ≈ {SCALING['seconds'][-1] / 60:.0f} min", 22, AMBER)
            lab.move_to(ax.c2p(3.6, 3.5), aligned_edge=LEFT)
            ref = T("single core (n_jobs = 1), Google Colab", 18, MUTED).next_to(lab, DOWN, buff=0.08, aligned_edge=LEFT)
            self.play(FadeIn(lab), FadeIn(ref))

        with self.beat("bench_extrap"):
            curves = VGroup()
            for m, name, col in [(1, "GeoShapley", VIOLET), (2, "GWR", CYAN), (3, "MGWR", BAD)]:
                t4 = BENCH["time_10k"][m]
                t6 = EXTRAP_1M[name]
                p4 = ax.c2p(4, np.log10(t4))
                p6 = ax.c2p(6, np.log10(t6))
                d4 = Dot(p4, radius=0.07, color=col)
                ln = DashedLine(p4, p6, color=col, stroke_width=3)
                d6 = Dot(p6, radius=0.07, color=col, fill_opacity=0.0, stroke_width=2.5, stroke_color=col)
                tl = T(f"{name} ≈ {human_time(t6)}", 20, col).next_to(d6, RIGHT, buff=0.12)
                curves.add(VGroup(d4, ln, d6, tl))
            for c in curves:
                self.play(GrowFromCenter(c[0]), Create(c[1]), run_time=0.7)
                self.play(FadeIn(c[2]), FadeIn(c[3]), run_time=0.4)
            warn = T("dashed: extrapolated from n = 10⁴ (GWR, MGWR ∝ n²; GeoShapley ∝ n) — not measured", 18, MUTED).to_edge(UP, buff=0.35)
            self.play(FadeIn(warn))

        with self.beat("bench_close"):
            self.play(*[FadeOut(m) for m in self.mobjects if m is not self._sub_mob])
            summary = VGroup(
                T("LCMI", 64, AMBER, weight=BOLD),
                T("Stage 1  ridge partialling + KSG → local CMI surfaces", 26),
                T("Stage 2  LOWESS shape × CMI strength → interpretable effects", 26),
                T("r ≥ 0.99 on all three surfaces · 10⁶ points in ~21 min on one core", 24, GOOD),
            ).arrange(DOWN, buff=0.35).shift(UP * 0.3)
            self.play(Write(summary[0]))
            self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.15) for s in summary[1:]], lag_ratio=0.4), run_time=2.0)
        self.wait(1.5)
        self.clear_all()
