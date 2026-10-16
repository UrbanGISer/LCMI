"""
credits.py — cover and back-cover scenes shared by both videos.

    CoverOverview   — opening card of the rLCMI overview
    CoverExplainer  — opening card of the LCMI explainer
    BackCover       — closing card of both videos

Narration (with TTS-friendly spoken forms) is in CREDITS below; tts.py voices it into audio/credits/.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403

AUTHOR = "Lingbo Liu"
AFFIL = "HKUST-GZ  |  Harvard CGA"
LAB = "PlaceXAI Lab"
URL = "PLACE-X.AI"
EMAIL = "lingboliu@hkust-gz.edu.cn"

_BY = ("By Lingbo Liu, from H K U S T Guangzhou and the Harvard Center for Geographic Analysis, "
       "at Place X A I Lab.")
CREDITS = {
    "cover_overview": (
        "rLCMI: mapping spatially varying effects at the scale of millions. Lingbo Liu · HKUST-GZ | Harvard CGA · PlaceXAI Lab",
        "R L C M I: mapping spatially varying effects at the scale of millions. " + _BY,
    ),
    "cover_explainer": (
        "Local Conditional Mutual Information, explained. Lingbo Liu · HKUST-GZ | Harvard CGA · PlaceXAI Lab",
        "Local Conditional Mutual Information, explained. " + _BY,
    ),
    "back": (
        "Thank you for watching. PLACE-X.AI · lingboliu@hkust-gz.edu.cn",
        "Thank you for watching. To learn more, visit Place X dot A I, "
        "or email Lingbo Liu, at lingboliu at H K U S T dash G Z, dot E D U, dot C N.",
    ),
}


def tile_band(cols=44, rows=3, seed=1, side=0.16, gap=0.05):
    """A strip of square tiles coloured like a hotspot surface — the visual motif of both videos."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, cols)
    vals = np.exp(-((u - 0.5) ** 2) / 0.05)[None, :] * np.ones((rows, 1)) + 0.15 * rng.normal(size=(rows, cols))
    cmap = seq_color(-0.1, 1.05)
    band = VGroup(*[
        Square(side, stroke_width=0, fill_opacity=1, fill_color=cmap(vals[r, c])).move_to([(c - (cols - 1) / 2) * (side + gap), -r * (side + gap), 0])
        for r in range(rows) for c in range(cols)
    ])
    return band


def author_block(scale=1.0):
    name = T(AUTHOR, 40 * scale, FG, weight=BOLD)
    affil = T(AFFIL, 26 * scale, MUTED)
    lab = VGroup(T(LAB, 26 * scale, CYAN), T("·", 26 * scale, MUTED), T(URL, 26 * scale, CYAN, weight=BOLD)).arrange(RIGHT, buff=0.2)
    mail = T(EMAIL, 22 * scale, MUTED)
    return VGroup(name, affil, lab, mail).arrange(DOWN, buff=0.18)


class CreditsScene(LCMIScene):
    narration = CREDITS
    audio_dir = os.path.join(HERE_COMMON, "audio", "credits")
    subs_dir = os.path.join(HERE_COMMON, "subs")

    def cover(self, key, kicker, title, subtitle, title_color=AMBER):
        band_top = tile_band(seed=3).to_edge(UP, buff=0.55)
        band_bot = tile_band(seed=7, rows=2).to_edge(DOWN, buff=0.55)
        k = T(kicker, 22, MUTED)
        t = T(title, 76 if len(title) < 10 else 54, title_color, weight=BOLD)
        s = T(subtitle, 28, FG)
        head = VGroup(k, t, s).arrange(DOWN, buff=0.25)
        bar = Line(LEFT * 0.8, RIGHT * 0.8, color=AMBER, stroke_width=3)
        who = author_block()
        VGroup(head, bar, who).arrange(DOWN, buff=0.45).move_to(DOWN * 0.05)
        with self.beat(key, subtitle=False):
            self.play(LaggedStart(*[FadeIn(sq, scale=0.5) for sq in band_top], lag_ratio=0.01),
                      LaggedStart(*[FadeIn(sq, scale=0.5) for sq in band_bot], lag_ratio=0.01), run_time=1.6)
            self.play(FadeIn(k, shift=UP * 0.1), Write(t), run_time=1.2)
            self.play(FadeIn(s, shift=UP * 0.1), Create(bar), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.12) for m in who], lag_ratio=0.25), run_time=1.6)
        self.wait(0.6)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)


class CoverOverview(CreditsScene):
    def construct(self):
        self.cover("cover_overview", "Spatially varying effects · information theory", "rLCMI",
                   "Mapping spatially varying effects at the scale of millions")


class CoverExplainer(CreditsScene):
    def construct(self):
        self.cover("cover_explainer", "rLCMI · method explainer", "LCMI",
                   "Local Conditional Mutual Information, explained")


class BackCover(CreditsScene):
    def construct(self):
        band = tile_band(seed=5).to_edge(UP, buff=0.7)
        thanks = T("Thank you", 60, AMBER, weight=BOLD)
        who = author_block(1.1)
        VGroup(thanks, who).arrange(DOWN, buff=0.6).move_to(DOWN * 0.2)
        foot = T("Animations made with Manim · narration: Microsoft Edge neural TTS", 16, MUTED).to_edge(DOWN, buff=0.35)
        with self.beat("back", subtitle=False):
            self.play(LaggedStart(*[FadeIn(sq, scale=0.5) for sq in band], lag_ratio=0.01), run_time=1.2)
            self.play(Write(thanks), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.12) for m in who], lag_ratio=0.25), run_time=1.6)
            self.play(Indicate(who[2], color=CYAN, scale_factor=1.08), FadeIn(foot), run_time=1.2)
        self.wait(2.0)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=1.0)
