"""
common.py — shared style, helpers and toy data for the rLCMI explainer animation.

Every scene file does `from common import *`, so this module sets the global
Manim config (black background), the colour palette, a few layout helpers and a
small, self-contained LCMI implementation used to drive the visuals with real
numbers (ridge residuals + KSG + S ⊙ G reconstruction, mirroring lcmi.py).

Formulas use LaTeX (MathTex) when a `latex` binary is on PATH; otherwise they
fall back to plain Unicode text so everything still renders without TeX.
Force the fallback with the environment variable LCMI_NO_LATEX=1.
"""

from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from manim import *  # noqa: F401,F403

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
config.background_color = "#000000"

FG = "#E8E8E8"
MUTED = "#8A8A8A"
DIM = "#262626"
AMBER = "#F5B83D"
CYAN = "#3CC8E0"
VIOLET = "#B38CFF"
GOOD = "#5BD17A"
BAD = "#FF5A5F"
VAR_COLORS = [CYAN, AMBER, VIOLET]

SANS = "Segoe UI"
MATH_FONT = "Cambria Math"

HAS_LATEX = shutil.which("latex") is not None and os.environ.get("LCMI_NO_LATEX") != "1"

# sequential (dark → bright) for strengths / CMI; diverging through near-black for signed values
SEQ_STOPS = ["#14141C", "#1E3A8A", "#0EA5A4", "#FACC15", "#FFF4D0"]
DIV_STOPS = ["#38BDF8", "#155E75", "#1C1C1C", "#9A3412", "#FB923C"]


def _ramp(stops, t: float) -> ManimColor:
    t = float(np.clip(t, 0.0, 1.0)) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return interpolate_color(ManimColor(stops[i]), ManimColor(stops[i + 1]), t - i)


def seq_color(vmin: float, vmax: float):
    span = max(vmax - vmin, 1e-12)
    return lambda v: _ramp(SEQ_STOPS, (v - vmin) / span)


def div_color(vmax: float):
    vmax = max(abs(vmax), 1e-12)
    return lambda v: _ramp(DIV_STOPS, 0.5 + 0.5 * v / vmax)


# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------
def T(text: str, size: float = 28, color=FG, **kw) -> Text:
    return Text(text, font=SANS, font_size=size, color=color, **kw)


def F(tex: str, plain: str, size: float = 36, color=FG) -> Mobject:
    """Formula: LaTeX if available, otherwise a Unicode text fallback."""
    if HAS_LATEX:
        m = MathTex(tex, font_size=size, color=color)
    else:
        m = Text(plain, font=MATH_FONT, font_size=size * 0.85, color=color)
    if m.width > config.frame_width - 1.0:
        m.scale_to_fit_width(config.frame_width - 1.0)
    return m


# ----------------------------------------------------------------------------
# Square-cell grid ("map" of n locations)
# ----------------------------------------------------------------------------
class CellGrid(VGroup):
    """values[r, c] -> coloured square; row 0 is the top (north) row."""

    def __init__(self, values: np.ndarray, color_fn, side: float = 3.0, gap: float = 0.12, opacity: float = 1.0):
        super().__init__()
        values = np.asarray(values, dtype=float)
        self.n_r, self.n_c = values.shape
        self.step = side / max(self.n_r, self.n_c)
        s = self.step * (1.0 - gap)
        for r in range(self.n_r):
            for c in range(self.n_c):
                sq = Square(side_length=s, stroke_width=0, fill_color=color_fn(values[r, c]), fill_opacity=opacity)
                sq.move_to([(c - (self.n_c - 1) / 2) * self.step, ((self.n_r - 1) / 2 - r) * self.step, 0])
                self.add(sq)

    def cell(self, r: int, c: int) -> Square:
        return self[r * self.n_c + c]

    def cell_i(self, i: int) -> Square:
        return self[i]


def grid_frame(grid: CellGrid, color=MUTED) -> Rectangle:
    return SurroundingRectangle(grid, buff=0.06, color=color, stroke_width=1.2)


# ----------------------------------------------------------------------------
# Narration: subtitles + TTS audio, timed per line
# ----------------------------------------------------------------------------
HERE_COMMON = os.path.dirname(os.path.abspath(__file__))
WPM = 150
SUBS_ON = os.environ.get("LCMI_SUBS", "1") != "0"
AUDIO_ON = os.environ.get("LCMI_AUDIO", "1") != "0"


def display_text(entry) -> str:
    """Narration entries are either a string or (display text, spoken text)."""
    return entry[0] if isinstance(entry, tuple) else entry


@lru_cache(maxsize=None)
def audio_durations(audio_dir: str) -> dict:
    import json

    path = os.path.join(audio_dir, "durations.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ----------------------------------------------------------------------------
# Scene base class
# ----------------------------------------------------------------------------
class LCMIScene(Scene):
    """
    Base scene. Subclasses set `narration` (key → text) and `audio_dir` (folder with <key>.mp3 and
    durations.json from tts.py). Then:

      * `with self.beat(key):`  — the animations inside last at least as long as the line;
      * `self.say(key)`         — starts a line; the next line (or clear_all) waits for it to finish.

    Each line is shown as a subtitle, its audio clip starts at the same moment, and the timings are
    written to subs/<Scene>.srt next to the scene file.
    """

    caption: Mobject | None = None
    narration: dict = {}
    audio_dir: str | None = None
    subs_dir: str = os.path.join(HERE_COMMON, "subs")
    line_pad: float = 0.45

    def setup(self):
        self._subs: list[tuple[float, float, str]] = []
        self._sub_mob = None
        self._pending = None  # (t0, needed seconds, text)

    # --- narration ---------------------------------------------------------------
    def line_seconds(self, key: str) -> float:
        dur = audio_durations(self.audio_dir).get(key) if self.audio_dir else None
        if dur is not None and AUDIO_ON:
            return float(dur)
        return len(display_text(self.narration[key]).split()) / WPM * 60.0

    def _subtitle(self, text: str):
        import textwrap

        lines = textwrap.wrap(text, 96)
        group = VGroup(*[T(line, 19, "#CFCFCF") for line in lines]).arrange(DOWN, buff=0.07)
        group.to_edge(DOWN, buff=0.18)
        bg = BackgroundRectangle(group, color="#000000", fill_opacity=0.75, buff=0.08)
        return VGroup(bg, group)

    def end_subtitles(self):
        if self._sub_mob is not None:
            self.remove_foreground_mobject(self._sub_mob)
            self.remove(self._sub_mob)
            self._sub_mob = None
            self.caption = None

    def start_line(self, key: str, subtitle: bool = True):
        self.finish_line()
        text = display_text(self.narration[key])
        t0 = self.time
        self.end_subtitles()
        if SUBS_ON and subtitle:
            self._sub_mob = self._subtitle(text)
            self.add_foreground_mobject(self._sub_mob)
            self.caption = self._sub_mob
        clip = os.path.join(self.audio_dir, f"{key}.mp3") if self.audio_dir else None
        if AUDIO_ON and clip and os.path.exists(clip):
            self.add_sound(clip)
        self._pending = (t0, self.line_seconds(key) + self.line_pad, text)

    def finish_line(self):
        if self._pending is None:
            return
        t0, need, text = self._pending
        self._pending = None
        spent = self.time - t0
        if spent < need:
            self.wait(need - spent)
        self._subs.append((t0, self.time, text))

    @contextmanager
    def beat(self, key: str, subtitle: bool = True):
        self.start_line(key, subtitle)
        yield
        self.finish_line()

    def tear_down(self):
        if not self._subs:
            return
        os.makedirs(self.subs_dir, exist_ok=True)
        with open(os.path.join(self.subs_dir, f"{type(self).__name__}.srt"), "w", encoding="utf-8") as f:
            for i, (a, b, text) in enumerate(self._subs, 1):
                f.write(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{text}\n\n")

    def title_card(self, num: str, title: str, subtitle: str | None = None):
        tag = T(num, 26, AMBER)
        head = T(title, 46, FG, weight=BOLD)
        if head.width > config.frame_width - 1.5:
            head.scale_to_fit_width(config.frame_width - 1.5)
        group = VGroup(tag, head).arrange(DOWN, buff=0.25)
        if subtitle:
            group.add(T(subtitle, 26, MUTED))
            group.arrange(DOWN, buff=0.25)
        bar = Line(LEFT * 0.6, RIGHT * 0.6, color=AMBER, stroke_width=3).next_to(group, DOWN, buff=0.35)
        self.play(FadeIn(tag, shift=UP * 0.2), Write(head), run_time=1.0)
        if subtitle:
            self.play(FadeIn(group[2]), run_time=0.6)
        self.play(Create(bar), run_time=0.4)
        self.wait(1.2)
        self.play(FadeOut(group), FadeOut(bar), run_time=0.6)

    def header(self, text: str) -> Text:
        h = T(text, 26, MUTED).to_corner(UL, buff=0.4)
        return h

    def say(self, text: str, color=FG, run_time: float = 0.6, wait: float = 1.0):
        if text in self.narration:  # narrated line: subtitle + audio, timed by start/finish_line
            self.start_line(text)
            return
        new = T(text, 26, color).to_edge(DOWN, buff=0.35)
        if new.width > config.frame_width - 1:
            new.scale_to_fit_width(config.frame_width - 1)
        if self.caption is None:
            self.play(FadeIn(new, shift=UP * 0.15), run_time=run_time)
        else:
            self.play(FadeOut(self.caption, shift=UP * 0.15), FadeIn(new, shift=UP * 0.15), run_time=run_time)
        self.caption = new
        if wait:
            self.wait(wait)

    def clear_all(self, run_time: float = 0.7):
        self.finish_line()
        self.end_subtitles()
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=run_time)
        self.caption = None


# ----------------------------------------------------------------------------
# Small LCMI implementation (mirrors lcmi.py, simplified for the toy example).
# Pure numpy on purpose: the toy sizes are tiny, so brute-force neighbours are fine.
# ----------------------------------------------------------------------------
_EULER = 0.5772156649015329


def digamma_int(m):
    """ψ(m) for positive integers: -γ + Σ_{i<m} 1/i."""
    m = np.asarray(m, dtype=int)
    table = np.r_[0.0, np.cumsum(1.0 / np.arange(1, max(int(m.max()), 1) + 1))] - _EULER
    return table[m - 1]


def knn(points: np.ndarray, k: int, p=2):
    """Brute-force k nearest neighbours (self included at position 0)."""
    diff = np.abs(points[:, None, :] - points[None, :, :])
    d = diff.max(-1) if p == np.inf else np.sqrt((diff ** 2).sum(-1))
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(d, idx, 1), idx

def ridge_resid(target: np.ndarray, Z: np.ndarray, lam: float = 1e-4) -> np.ndarray:
    """Residual of target ~ [1, Z]; L2 penalty on slopes only (intercept free)."""
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Zm = np.c_[np.ones(len(target)), Zs]
    R = np.eye(Zm.shape[1])
    R[0, 0] = 0.0
    b = np.linalg.solve(Zm.T @ Zm + lam * R + 1e-12 * np.eye(Zm.shape[1]), Zm.T @ target)
    return target - Zm @ b


def ksg_parts(x: np.ndarray, y: np.ndarray, k: int = 6):
    """KSG (algorithm 1). Returns (mi, eps, nx, ny) on standardised inputs."""
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    n = len(x)
    xy = np.c_[x, y]
    d, _ = knn(xy, k + 1, p=np.inf)
    eps = d[:, k]
    xs, ys = np.sort(x), np.sort(y)
    nx = np.searchsorted(xs, x + eps, "left") - np.searchsorted(xs, x - eps, "right") - 1
    ny = np.searchsorted(ys, y + eps, "left") - np.searchsorted(ys, y - eps, "right") - 1
    nx, ny = np.maximum(nx, 0), np.maximum(ny, 0)
    mi = digamma_int(k) + digamma_int(n) - np.mean(digamma_int(nx + 1) + digamma_int(ny + 1))
    return float(mi), eps, nx, ny


def ksg_mi(x, y, k: int = 6) -> float:
    return ksg_parts(np.asarray(x, float), np.asarray(y, float), k)[0]


def local_linear_smooth(x: np.ndarray, y: np.ndarray, n_pts: int = 120, frac: float = 0.25):
    """LOWESS-like local-linear smoother with a Gaussian kernel."""
    xg = np.linspace(np.quantile(x, 0.01), np.quantile(x, 0.99), n_pts)
    h = frac * (x.max() - x.min()) / 2.0
    yg = np.empty(n_pts)
    for t, x0 in enumerate(xg):
        w = np.exp(-0.5 * ((x - x0) / h) ** 2)
        A = np.c_[np.ones_like(x), x - x0]
        AtW = A.T * w
        yg[t] = np.linalg.solve(AtW @ A + 1e-9 * np.eye(2), AtW @ y)[0]
    return xg, yg


@lru_cache(maxsize=None)
def toy(N: int = 24, bw: int = 60, k: int = 6, seed: int = 7) -> dict:
    """
    Toy spatial data on an N×N grid:  y = Σ_j β_j(u,v) · f_j(x_j) + ε
      β1: west→east gradient, f1 linear
      β2: hotspot,            f2 saturating (tanh)
      β3: north–south step,   f3 U-shaped
    Then runs the two LCMI steps and returns everything the scenes need.
    """
    rng = np.random.default_rng(seed)
    n = N * N
    rr, cc = np.divmod(np.arange(n), N)
    u, v = cc / (N - 1), 1.0 - rr / (N - 1)
    X = rng.normal(size=(n, 3))

    B = np.c_[
        0.3 + 1.5 * u,
        1.9 * np.exp(-((u - 0.35) ** 2 + (v - 0.62) ** 2) / 0.05),
        1.4 / (1.0 + np.exp(-(v - 0.5) * 12.0)),
    ]
    Fx = np.c_[X[:, 0], np.tanh(1.5 * X[:, 1]), (X[:, 2] ** 2 - 1.0) / np.sqrt(2.0)]
    y = (B * Fx).sum(1) + 0.3 * rng.normal(size=n)

    coords = np.c_[u, v]
    d_all, nn_idx = knn(coords, bw + 1)

    # ---- Step 1: local CMI surfaces (ridge residuals + KSG) ----
    S = np.zeros((n, 3))
    for j in range(3):
        Zcols = [c for c in range(3) if c != j]
        for i in range(n):
            idx = nn_idx[i]
            Yr = ridge_resid(y[idx], X[idx][:, Zcols])
            Xr = ridge_resid(X[idx, j], X[idx][:, Zcols])
            S[i, j] = ksg_mi(Xr, Yr, k)
    S = np.maximum(S, 0.0)

    # ---- Step 2: reconstruction  H = (S / mean S) ⊙ G,  y ≈ ȳ_N + H α ----
    G = np.zeros((n, 3))
    curves = []
    partial = []
    for j in range(3):
        Zcols = [c for c in range(3) if c != j]
        Yr = ridge_resid(y, X[:, Zcols])
        xg, yg = local_linear_smooth(X[:, j], Yr)
        G[:, j] = np.interp(X[:, j], xg, yg)
        curves.append((xg, yg))
        partial.append(Yr)
    S_bar = S.mean(0)
    S_bar[S_bar < 1e-12] = 1.0
    H = (S / S_bar) * G
    y_local = np.array([y[idx[1:]].mean() for idx in nn_idx])
    alpha = np.linalg.lstsq(H, y - y_local, rcond=None)[0]
    y_hat = y_local + H @ alpha
    r2 = 1.0 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2)

    # ---- optional local WLS β (weights = distance kernel × local CMI) ----
    idx_all = nn_idx
    bw_dist = np.sqrt(bw / (np.pi * n))
    beta_wls = np.zeros((n, 3))
    for i in range(n):
        idx, d = idx_all[i, 1:], d_all[i, 1:]
        w = np.exp(-(d ** 2) / (2 * bw_dist ** 2)) * (S[idx].mean(1) + 1e-6)
        w /= w.sum()
        A = np.c_[np.ones(len(idx)), G[idx]]
        AtW = A.T * w
        beta_wls[i] = np.linalg.solve(AtW @ A + 1e-8 * np.eye(4), AtW @ y[idx])[1:]

    return dict(
        N=N, n=n, bw=bw, k=k, u=u, v=v, X=X, B=B, Fx=Fx, y=y, nn_idx=nn_idx,
        S=S, G=G, H=H, curves=curves, partial=partial, alpha=alpha,
        y_local=y_local, y_hat=y_hat, r2=float(r2), beta_wls=beta_wls,
    )


def as_map(vec: np.ndarray, N: int) -> np.ndarray:
    return np.asarray(vec).reshape(N, N)


# focal location used in scenes 2, 5, 6 (inside the β2 hotspot)
FOCAL_RC = (8, 8)


# ----------------------------------------------------------------------------
# The rLCMI overview (s1–s7): narration from overview_script.py, clips from audio/overview/
# ----------------------------------------------------------------------------
from overview_script import NARRATION as _OVERVIEW_NARRATION  # noqa: E402


class OverviewScene(LCMIScene):
    narration = _OVERVIEW_NARRATION
    audio_dir = os.path.join(HERE_COMMON, "audio", "overview")
    subs_dir = os.path.join(HERE_COMMON, "subs")
