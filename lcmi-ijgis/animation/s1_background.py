"""Scene 1 — Background: spatially varying effects, and why scale matters."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403


class S1Background(LCMIScene):
    def construct(self):
        d = toy()
        N, B = d["N"], d["B"]

        self.title_card("01", "Spatially varying effects", "Same variable, different effect in different places")

        # --- global model: one β for the whole map --------------------------
        b1 = as_map(B[:, 0], N)
        cmap = seq_color(B[:, 0].min(), B[:, 0].max())
        glob = CellGrid(np.full((N, N), b1.mean()), cmap, side=4.2).shift(LEFT * 2.6 + DOWN * 0.2)
        frame = grid_frame(glob)
        f_glob = F(r"y = \beta_0 + \beta\,x", "y = β₀ + β·x", 40).next_to(glob, RIGHT, buff=0.9).shift(UP * 0.6)
        lab_glob = T("Global regression: one β everywhere", 24, MUTED).next_to(f_glob, DOWN, buff=0.35, aligned_edge=LEFT)

        self.play(FadeIn(glob, lag_ratio=0.002), Create(frame), run_time=1.6)
        self.play(Write(f_glob), FadeIn(lab_glob))
        self.wait(1)

        # --- reality: β varies over space ------------------------------------
        local = CellGrid(b1, cmap, side=4.2).move_to(glob)
        f_loc = F(
            r"y_i = \beta_0(u_i,v_i) + \beta(u_i,v_i)\,x_i",
            "yᵢ = β₀(uᵢ,vᵢ) + β(uᵢ,vᵢ)·xᵢ",
            36,
        ).move_to(f_glob, aligned_edge=LEFT)
        lab_loc = T("Reality: β(u, v) changes across space", 24, AMBER).move_to(lab_glob, aligned_edge=LEFT)
        self.play(Transform(glob, local), run_time=2.0)
        self.play(TransformMatchingShapes(f_glob, f_loc), FadeTransform(lab_glob, lab_loc))

        # two probes: west vs east
        probes = VGroup()
        for c, side in [(2, LEFT), (N - 3, RIGHT)]:
            r = N // 2
            cell = glob.cell(r, c)
            box = Square(glob.step * 1.6, color=FG if side is LEFT else "#000000", stroke_width=3).move_to(cell)
            txt = T(f"β = {b1[r, c]:.1f}", 22).next_to(box, UP, buff=0.12)
            txt.add_background_rectangle(color="#000000", opacity=0.85, buff=0.06)
            probes.add(VGroup(box, txt))
        self.play(LaggedStart(*[Create(p[0]) for p in probes], lag_ratio=0.4))
        self.play(*[FadeIn(p[1], shift=UP * 0.1) for p in probes])
        self.say("A one-unit change in x is worth more in the east than in the west", wait=1.6)
        self.play(FadeOut(probes), FadeOut(f_loc), FadeOut(lab_loc))

        # --- three effects: strength varies AND the shape can be nonlinear --
        names = [("β₁(u,v)", "gradient", "f₁: linear"), ("β₂(u,v)", "hotspot", "f₂: saturating"), ("β₃(u,v)", "north–south", "f₃: U-shaped")]
        maps = VGroup()
        for j in range(3):
            g = CellGrid(as_map(B[:, j], N), seq_color(0, B[:, j].max()), side=3.0)
            head = T(names[j][0], 26, VAR_COLORS[j])
            sub = T(f"{names[j][1]}  ·  {names[j][2]}", 20, MUTED)
            maps.add(VGroup(head, g, sub).arrange(DOWN, buff=0.2))
        maps.arrange(RIGHT, buff=0.6).shift(UP * 0.25)
        self.play(FadeOut(frame), ReplacementTransform(glob, maps[0][1]), run_time=1.2)
        self.play(FadeIn(maps[0][0]), FadeIn(maps[0][2]), FadeIn(maps[1:], lag_ratio=0.15), run_time=1.5)
        f_all = F(
            r"y_i = \sum_j \beta_j(u_i,v_i)\, f_j(x_{ij}) + \varepsilon_i",
            "yᵢ = Σⱼ βⱼ(uᵢ,vᵢ) · fⱼ(xᵢⱼ) + εᵢ",
            34,
        ).next_to(maps, UP, buff=0.35)
        self.play(Write(f_all))
        self.say("Effects vary in strength over space — and each can be nonlinear", wait=2.0)

        # --- scale: n grows to millions -------------------------------------
        self.play(FadeOut(maps[1:]), FadeOut(maps[0][0]), FadeOut(maps[0][2]), FadeOut(f_all), run_time=0.6)
        small = maps[0][1]
        self.play(small.animate.scale(1.3).move_to(LEFT * 2.8), run_time=0.8)

        rng = np.random.default_rng(3)
        M = 56
        uu, vv = np.meshgrid(np.linspace(0, 1, M), np.linspace(1, 0, M))
        dense_vals = 0.3 + 1.5 * uu + 0.25 * rng.normal(size=(M, M))
        dense = CellGrid(dense_vals, seq_color(0.2, 1.9), side=small.width, gap=0.18).move_to(RIGHT * 2.8)
        arrow = Arrow(small.get_right(), dense.get_left(), buff=0.3, color=MUTED, stroke_width=3)
        n_small = T(f"n = {d['n']}", 24, MUTED).next_to(small, DOWN, buff=0.2)
        n_big = T("n = 10⁶ +", 30, AMBER, weight=BOLD).next_to(dense, DOWN, buff=0.2)
        self.play(FadeIn(n_small), GrowArrow(arrow))
        self.play(FadeIn(dense, lag_ratio=0.0005), run_time=2.0)
        self.play(Write(n_big))
        self.say("Real data: parcels, houses, mobile traces, pixels — millions of locations", wait=1.5)

        q = VGroup(
            T("How do we detect and map βⱼ(u, v)", 34, FG, weight=BOLD),
            T("— nonlinear, interpretable, and fast at n ≥ 10⁶ ?", 30, AMBER),
        ).arrange(DOWN, buff=0.25)
        self.play(*[FadeOut(m) for m in [small, dense, arrow, n_small, n_big, self.caption]])
        self.caption = None
        self.play(Write(q[0]), run_time=1.2)
        self.play(FadeIn(q[1], shift=UP * 0.2))
        self.wait(2)
        self.clear_all()
