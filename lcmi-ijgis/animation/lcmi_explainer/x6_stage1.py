"""X6 — Stage 1 result: the three local CMI surfaces vs. the true β."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcommon import *  # noqa: E402,F403


class X6Stage1(LCMIExplainer):
    def construct(self):
        d = load()
        N, S, B = d["N"], d["S"], d["B"]
        self.title_card("06", "Stage 1 · Local CMI surfaces", "ridge partialling + KSG at every location")

        h = 2.3
        s_imgs = Group(*[tile_image(to_map(S[:, v], N), height=h, kind="seq", vmin=0) for v in range(3)]).arrange(RIGHT, buff=0.8)
        s_imgs.move_to(UP * 1.45)
        s_labs = VGroup(*[T(f"S{SUBS_IDX[v]}  (k={int(d['k_sel'][v])}, bw={int(d['bw_sel'][v])})", 20, VAR_COLORS[v]).next_to(s_imgs[v], UP, buff=0.1) for v in range(3)])

        with self.beat("s1_run"):
            covers = VGroup(*[
                Rectangle(width=im.width + 0.02, height=im.height + 0.02, stroke_width=0, fill_color="#000000", fill_opacity=1).move_to(im)
                for im in s_imgs
            ])
            self.add(s_imgs, covers)
            self.play(FadeIn(s_labs))
            # scan line sweeping north → south as locations are processed
            self.play(*[c.animate.stretch_to_fit_height(0.001, about_edge=DOWN) for c in covers], run_time=2.6, rate_func=linear)
            self.remove(covers)
            t_lbl = T(f"n = 10 000 · fit incl. search ≈ {float(d['fit_seconds']):.0f} s (one core, this laptop)", 20, MUTED).next_to(s_imgs, DOWN, buff=0.2)
            self.play(FadeIn(t_lbl))

        with self.beat("s1_compare"):
            b_imgs = Group(*[tile_image(to_map(B[:, v], N), height=1.9, kind="seq", vmin=0) for v in range(3)])
            for v in range(3):
                b_imgs[v].next_to(s_imgs[v], DOWN, buff=0.45)
            rs = [np.corrcoef(S[:, v], B[:, v])[0, 1] for v in range(3)]
            b_labs = VGroup(*[T(f"true β{SUBS_IDX[v]}   r = {rs[v]:.3f}", 20, MUTED).next_to(b_imgs[v], DOWN, buff=0.1) for v in range(3)])
            self.play(FadeOut(t_lbl))
            self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in b_imgs], lag_ratio=0.25), run_time=1.4)
            self.play(LaggedStart(*[Write(b) for b in b_labs], lag_ratio=0.25))

        with self.beat("s1_units"):
            self.play(FadeOut(b_imgs), FadeOut(b_labs))
            notes = VGroup(
                VGroup(T("units:", 24, MUTED), T("nats of information", 24, FG)).arrange(RIGHT, buff=0.2),
                VGroup(T("✓", 28, GOOD), T("where each variable matters", 24, FG)).arrange(RIGHT, buff=0.2),
                VGroup(T("✗", 28, BAD), T("how it acts (shape)", 24, MUTED)).arrange(RIGHT, buff=0.2),
                VGroup(T("✗", 28, BAD), T("by how much (units of y)", 24, MUTED)).arrange(RIGHT, buff=0.2),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).next_to(s_imgs, DOWN, buff=0.4)
            self.play(LaggedStart(*[FadeIn(nn, shift=RIGHT * 0.15) for nn in notes], lag_ratio=0.35), run_time=1.6)
            nxt = T("→ Stage 2", 30, AMBER, weight=BOLD).next_to(notes, RIGHT, buff=0.8)
            self.play(FadeIn(nxt, shift=RIGHT * 0.2))
        self.clear_all()
