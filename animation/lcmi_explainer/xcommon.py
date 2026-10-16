"""
xcommon.py — shared helpers for the LCMI explainer (reuses the style in ../common.py).

  * load(): the cached real LCMI fit on Case-1 (data/case1_fit.npz, from precompute.py)
  * tile_image(): a 100×100 map as a crisp raster of square tiles (cheap to render)
  * LCMIExplainer.beat(key): times each beat to its narration and writes an .srt file
  * BENCH: model-comparison and run-time numbers used in scene 8
"""

from __future__ import annotations

import os
import sys
import textwrap
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

from common import *  # noqa: E402,F401,F403  (style, T, F, CellGrid, LCMIScene, ridge_resid, ksg_parts …)
from script import NARRATION, seconds  # noqa: E402

SUBS_ON = os.environ.get("LCMI_SUBS", "1") != "0"
SUBS_DIR = os.path.join(HERE, "subs")
VAR = ["X1", "X2", "X3"]
SUBS_IDX = ["₁", "₂", "₃"]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load() -> dict:
    z = np.load(os.path.join(HERE, "data", "case1_fit.npz"))
    d = {k: z[k] for k in z.files}
    d["n"] = len(d["Y"])
    d["N"] = int(d["grid"])
    return d


def to_map(vec: np.ndarray, N: int) -> np.ndarray:
    """Grid vector (row = v index, increasing north) → 2-D array with north at the top."""
    return np.flipud(np.asarray(vec, dtype=float).reshape(N, N))


def rc_to_index(r: int, c: int, N: int) -> int:
    """Display (row from top, col) → data index."""
    return (N - 1 - r) * N + c


def _ramp_array(stops, t: np.ndarray) -> np.ndarray:
    cols = np.array([ManimColor(s).to_rgb() for s in stops])
    t = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return cols[i] * (1 - f) + cols[i + 1] * f


def tile_image(values: np.ndarray, height: float = 3.0, kind: str = "seq", vmin=None, vmax=None,
               px: int = 4, gap: int = 0) -> ImageMobject:
    """2-D array → ImageMobject of square tiles (gap > 0 adds black seams; keep 0 for 100×100 maps to avoid moiré)."""
    v = np.asarray(values, dtype=float)
    if kind == "seq":
        lo = np.nanmin(v) if vmin is None else vmin
        hi = np.nanmax(v) if vmax is None else vmax
        rgb = _ramp_array(SEQ_STOPS, (v - lo) / max(hi - lo, 1e-12))
    else:
        m = np.nanmax(np.abs(v)) if vmax is None else vmax
        rgb = _ramp_array(DIV_STOPS, 0.5 + 0.5 * v / max(m, 1e-12))
    r, c = v.shape
    img = np.zeros((r * px, c * px, 3))
    for a in range(px - gap):
        for b in range(px - gap):
            img[a::px, b::px] = rgb
    mob = ImageMobject((img * 255).astype(np.uint8))
    mob.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    mob.height = height
    return mob


def cell_center(img: ImageMobject, r: int, c: int, N: int) -> np.ndarray:
    step = img.width / N
    return img.get_corner(UL) + np.array([(c + 0.5) * step, -(r + 0.5) * step, 0])


def _leaves(m):
    if type(m) is Group:
        for sm in m.submobjects:
            yield from _leaves(sm)
    else:
        yield m


def group_anim(group, fn, **kw):
    """Animate a Group holding images (Group itself can't interpolate): per-element Transforms."""
    target = group.copy()
    fn(target)
    return [Transform(a, b, **kw) for a, b in zip(_leaves(group), _leaves(target))]


def map_panel(values, title: str, color=FG, height=2.6, **kw) -> Group:
    img = tile_image(values, height=height, **kw)
    lab = T(title, 22, color).next_to(img, UP, buff=0.12)
    return Group(lab, img)


# ----------------------------------------------------------------------------
# Exact ports of the lcmi.py numerics used on screen
# ----------------------------------------------------------------------------
def lcmi_resid(target: np.ndarray, Z: np.ndarray, lam: float = 1e-4) -> np.ndarray:
    """lcmi._batch_ols_resid for one neighbourhood: standardise, ridge on [1, Z], standardised residual."""
    t = (target - target.mean()) / (target.std() + 1e-7)
    Zn = (Z - Z.mean(0)) / (Z.std(0) + 1e-7)
    D = np.c_[np.ones(len(t)), Zn]
    R = np.eye(D.shape[1])
    R[0, 0] = 0.0
    b = np.linalg.solve(D.T @ D + lam * R + 1e-12 * np.eye(D.shape[1]), D.T @ t)
    r = t - D @ b
    return r / (r.std() + 1e-7)


def lcmi_ksg(x: np.ndarray, y: np.ndarray, k: int):
    """lcmi._mi_ksg_sorted, also returning eps and the marginal counts."""
    from scipy.special import digamma
    from scipy.spatial import cKDTree

    n = len(x)
    xy = np.c_[x, y]
    d, _ = cKDTree(xy).query(xy, k=k + 1, p=np.inf)
    eps = d[:, k] + 1e-12
    xs, ys = np.sort(x), np.sort(y)
    cx = np.maximum(np.searchsorted(xs, x + eps, "right") - np.searchsorted(xs, x - eps, "left") - 1, 0)
    cy = np.maximum(np.searchsorted(ys, y + eps, "right") - np.searchsorted(ys, y - eps, "left") - 1, 0)
    mi = max(0.0, float(digamma(k) + digamma(n) - np.mean(digamma(cx + 1.0) + digamma(cy + 1.0))))
    return mi, eps, cx, cy


def neighbourhood(d: dict, i: int, bw: int) -> np.ndarray:
    """Indices of the bw nearest locations to i (self first), as lcmi builds nn_idx."""
    coords = np.c_[d["u"], d["v"]]
    dist = np.hypot(*(coords - coords[i]).T)
    return np.argsort(dist, kind="stable")[: bw + 1]


# focal location for scenes 3–4: inside the β2 hotspot (display row, col)
FOCAL = (44, 57)


# ----------------------------------------------------------------------------
# Benchmark numbers (scene 8)
# ----------------------------------------------------------------------------
# lcmi-ijgis/results/lcmi_case1_comparison_table.csv — Case 1, n = 10 000
BENCH = {
    "models": ["LCMI", "GeoShapley", "GWR", "MGWR"],
    "r2": [0.954, 0.944, 0.655, 0.721],
    "pearson": [  # β1, β2, β3 (LCMI = WLS surfaces, GeoShapley = get_svc(gwr))
        [0.998, 0.993, 0.991],
        [0.986, 0.329, -0.000],
        [0.986, 0.066, -0.080],
        [0.995, 0.064, -0.027],
    ],
    "time_10k": [9.149, 77.457, 30.974, 795.634],
}
# lcmi-ijgis/LCMI_Google_Colab_Loop_1M.ipynb — single core (n_jobs=1), total time incl. local β
SCALING = {
    "n": [400, 2_500, 10_000, 40_000, 250_000, 1_000_000],
    "seconds": [4.00, 5.62, 13.28, 54.77, 296.39, 1287.18],
}
# Extrapolation from n = 10^4 to 10^6 (NOT measured): GWR / MGWR ∝ n², GeoShapley ∝ n
EXTRAP_1M = {
    "GeoShapley": BENCH["time_10k"][1] * 100,
    "GWR": BENCH["time_10k"][2] * 100 ** 2,
    "MGWR": BENCH["time_10k"][3] * 100 ** 2,
}


def human_time(s: float) -> str:
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    if s < 3 * 86400:
        return f"{s / 3600:.1f} h"
    if s < 60 * 86400:
        return f"{s / 86400:.1f} days"
    return f"{s / 86400 / 30:.0f} months"


# ----------------------------------------------------------------------------
# Scene base: narration-timed beats + subtitles
# ----------------------------------------------------------------------------
def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class LCMIExplainer(LCMIScene):
    def setup(self):
        self._subs: list[tuple[float, float, str]] = []
        self._sub_mob = None

    def subtitle(self, text: str):
        lines = textwrap.wrap(text, 96)
        group = VGroup(*[T(line, 19, "#CFCFCF") for line in lines]).arrange(DOWN, buff=0.07)
        group.to_edge(DOWN, buff=0.18)
        bg = BackgroundRectangle(group, color="#000000", fill_opacity=0.75, buff=0.08)
        return VGroup(bg, group)

    @contextmanager
    def beat(self, key: str, pad: float = 0.5):
        """Animations inside last at least as long as the narration for `key`."""
        text = NARRATION[key]
        t0 = self.time
        if SUBS_ON:
            if self._sub_mob is not None:
                self.remove(self._sub_mob)
            self._sub_mob = self.subtitle(text)
            self.add_foreground_mobject(self._sub_mob)
        yield
        need = seconds(key) + pad
        spent = self.time - t0
        if spent < need:
            self.wait(need - spent)
        self._subs.append((t0, self.time, text))

    def end_subtitles(self):
        if self._sub_mob is not None:
            self.remove_foreground_mobject(self._sub_mob)
            self.remove(self._sub_mob)
            self._sub_mob = None

    def tear_down(self):
        os.makedirs(SUBS_DIR, exist_ok=True)
        path = os.path.join(SUBS_DIR, f"{type(self).__name__}.srt")
        with open(path, "w", encoding="utf-8") as f:
            for i, (a, b, text) in enumerate(self._subs, 1):
                f.write(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{text}\n\n")

    def clear_all(self, run_time: float = 0.7):
        self.end_subtitles()
        super().clear_all(run_time)
