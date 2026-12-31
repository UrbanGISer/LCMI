#!/usr/bin/env python3
"""Idea 70: can local linear heads or local CMI tell apart two predictors
that match on test error but read different information?

The graph is a non-spatial stochastic block model. There are no coordinates.
A graph-smooth latent signal is observed through a private node feature and
through a neighborhood feature. The two channels are correlated, and a noise
level is set on the training split so ridge predictors of the two channels
have matched train MSE. Test MSE is reported, not tuned.

Two model pairs are trained:
  - masked: each predictor sees only one channel
  - visible: each predictor receives both channels, but one channel is
    replaced by noise during training, then restored at test time

Diagnostics:
  - local linear head: partial slopes of the prediction on the two channels
    inside each 1-hop graph neighborhood
  - local CMI: Gaussian residual CMI inside the same neighborhood
  - marginal local head: slopes without conditioning, a weak observational check
  - naive ablation: permute the raw node feature, which moves both channels
  - channel ablation: replace one channel and hold the other fixed
  - channel attribution: finite-difference sensitivity of the prediction

A diagnostic separates the pair when the private-feature model scores as more
self-reliant than the neighborhood model. The ICML question is whether the
local head or local CMI separates the pair, and whether that separation beats
channel ablation or attribution.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

N_COMM = 8
N_PER = 64
N = N_COMM * N_PER  # 512
P_IN = 0.28
P_OUT = 0.010
PRIVATE_NOISE = 0.40
TARGET_NOISE = 0.30
TRAIN_FRAC = 0.70
HIDDEN = 16
STEPS = 800
LR = 0.05
MIN_NEIGH = 8
RIDGE = 1e-3
FD_STEP = 0.05
ABLATION_REPEATS = 6
MATCH_GRID = np.linspace(0.0, 1.25, 26)
METHODS = [
    "head",
    "cmi",
    "marginal_head",
    "marginal_corr",
    "naive_ablation",
    "channel_ablation",
    "attribution",
]


def make_graph(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    labels = np.repeat(np.arange(N_COMM), N_PER)
    same = labels[:, None] == labels[None, :]
    p = np.where(same, P_IN, P_OUT)
    np.fill_diagonal(p, 0.0)
    adj = (rng.random((N, N)) < p).astype(np.float64)
    adj = np.triu(adj, 1)
    adj = adj + adj.T
    deg = adj.sum(axis=1)
    for i in np.where(deg == 0)[0]:
        j = int(rng.integers(0, N))
        if j == i:
            j = (j + 1) % N
        adj[i, j] = adj[j, i] = 1.0
    return adj, labels


def smooth_signal(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    signal = rng.normal(size=N)
    deg = np.maximum(adj.sum(axis=1), 1.0)
    for _ in range(4):
        signal = 0.35 * signal + 0.65 * (adj @ signal) / deg
    signal = (signal - signal.mean()) / (signal.std() + 1e-12)
    return signal


def neighbor_mean(adj: np.ndarray, x: np.ndarray) -> np.ndarray:
    deg = np.maximum(adj.sum(axis=1), 1.0)
    return (adj @ x) / deg


def neighborhoods(adj: np.ndarray) -> list[np.ndarray]:
    out = []
    for i in range(N):
        nbr = np.flatnonzero(adj[i] > 0)
        out.append(np.concatenate(([i], nbr)))
    return out


def mse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean((y - pred) ** 2))


def ridge_train_mse(feat: np.ndarray, y: np.ndarray, train: np.ndarray) -> float:
    design = np.column_stack([np.ones(int(train.sum())), feat[train]])
    gram = design.T @ design
    gram.flat[::3] += RIDGE
    coef = np.linalg.solve(gram, design.T @ y[train])
    pred = coef[0] + coef[1] * feat[train]
    return mse(y[train], pred)


def mlp_train_mse(feat: np.ndarray, y: np.ndarray, train: np.ndarray, seed: int) -> float:
    model = MLP(np.random.default_rng(seed), 1)
    model.fit(feat[train], y[train])
    return mse(y[train], model.predict(feat[train]))


def match_channels(
    y: np.ndarray,
    x: np.ndarray,
    m_raw: np.ndarray,
    train: np.ndarray,
    rng: np.random.Generator,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Add noise to the stronger channel until training MLP MSE matches.

    Matching uses only the training split and a calibration MLP that is not
    the model later diagnosed. The returned channels are the observations
    that both the models and the diagnostics see.
    """
    noise_x = rng.normal(size=N)
    noise_m = rng.normal(size=N)
    base_x = mlp_train_mse(x, y, train, seed + 501)
    base_m = mlp_train_mse(m_raw, y, train, seed + 502)
    best = None
    if base_m <= base_x:
        for sigma in MATCH_GRID:
            m = m_raw + sigma * noise_m
            gap = abs(mlp_train_mse(m, y, train, seed + 502) - base_x)
            if best is None or gap < best[0]:
                best = (gap, x, m, 0.0, float(sigma))
    else:
        for sigma in MATCH_GRID:
            x_obs = x + sigma * noise_x
            gap = abs(mlp_train_mse(x_obs, y, train, seed + 501) - base_m)
            if best is None or gap < best[0]:
                best = (gap, x_obs, m_raw, float(sigma), 0.0)
    assert best is not None
    return best[1], best[2], best[3], best[4]


class MLP:
    """One hidden layer, ReLU. Input width is 1 or 2."""

    def __init__(self, rng: np.random.Generator, width: int):
        self.width = width
        self.w1 = rng.normal(0.0, 0.35, size=(width, HIDDEN))
        self.b1 = np.zeros(HIDDEN)
        self.w2 = rng.normal(0.0, 0.35, size=(HIDDEN, 1))
        self.b2 = np.zeros(1)
        self.mu = np.zeros(width)
        self.sd = np.ones(width)

    def _design(self, feat: np.ndarray) -> np.ndarray:
        feat = np.asarray(feat, dtype=np.float64)
        if feat.ndim == 1:
            feat = feat.reshape(-1, 1)
        return (feat - self.mu) / self.sd

    def predict(self, feat: np.ndarray) -> np.ndarray:
        hidden = np.maximum(0.0, self._design(feat) @ self.w1 + self.b1)
        return (hidden @ self.w2 + self.b2).ravel()

    def fit(self, feat: np.ndarray, y: np.ndarray) -> None:
        feat = np.asarray(feat, dtype=np.float64)
        if feat.ndim == 1:
            feat = feat.reshape(-1, 1)
        self.mu = feat.mean(axis=0)
        self.sd = feat.std(axis=0) + 1e-8
        x = (feat - self.mu) / self.sd
        target = y.reshape(-1, 1)
        n = len(y)
        for _ in range(STEPS):
            z1 = x @ self.w1 + self.b1
            hidden = np.maximum(0.0, z1)
            pred = hidden @ self.w2 + self.b2
            err = (pred - target) / n
            gw2 = hidden.T @ err
            gb2 = err.sum(axis=0)
            dz = (err @ self.w2.T) * (z1 > 0)
            gw1 = x.T @ dz
            gb1 = dz.sum(axis=0)
            self.w2 -= LR * gw2
            self.b2 -= LR * gb2
            self.w1 -= LR * gw1
            self.b1 -= LR * gb1


def split_mask(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    train = np.zeros(N, dtype=bool)
    train[rng.choice(N, size=int(TRAIN_FRAC * N), replace=False)] = True
    return train, ~train


def gaussian_mi(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    r = float(np.clip(r, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - r * r))


def residualize(v: np.ndarray, cond: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(v)), cond])
    coef, *_ = np.linalg.lstsq(design, v, rcond=None)
    return v - design @ coef


def local_cmi(pred, channel, cond, idx) -> float:
    if len(idx) < MIN_NEIGH:
        return np.nan
    return gaussian_mi(residualize(pred[idx], cond[idx]), residualize(channel[idx], cond[idx]))


def local_slope(pred, channel, cond, idx) -> float:
    if len(idx) < MIN_NEIGH:
        return np.nan
    if cond is None:
        design = np.column_stack([np.ones(len(idx)), channel[idx]])
        coef, *_ = np.linalg.lstsq(design, pred[idx], rcond=None)
        return float(coef[1])
    design = np.column_stack([np.ones(len(idx)), channel[idx], cond[idx]])
    coef, *_ = np.linalg.lstsq(design, pred[idx], rcond=None)
    return float(coef[1])


def nanmean(values: np.ndarray) -> float:
    return float(np.nanmean(values))


def local_scores(pred, x, m, neigh) -> dict:
    cmi_self = np.array([local_cmi(pred, x, m, idx) for idx in neigh])
    cmi_nbr = np.array([local_cmi(pred, m, x, idx) for idx in neigh])
    slope_self = np.array([local_slope(pred, x, m, idx) for idx in neigh])
    slope_nbr = np.array([local_slope(pred, m, x, idx) for idx in neigh])
    # Standardize channels before the marginal slopes. Raw slopes are not
    # comparable when the neighborhood channel has a smaller variance.
    x_std = (x - x.mean()) / (x.std() + 1e-12)
    m_std = (m - m.mean()) / (m.std() + 1e-12)
    pred_std = (pred - pred.mean()) / (pred.std() + 1e-12)
    marg_self = np.array([local_slope(pred_std, x_std, None, idx) for idx in neigh])
    marg_nbr = np.array([local_slope(pred_std, m_std, None, idx) for idx in neigh])
    corr_self = abs(float(np.corrcoef(pred, x)[0, 1]))
    corr_nbr = abs(float(np.corrcoef(pred, m)[0, 1]))
    return {
        "head": nanmean(np.abs(slope_self)) - nanmean(np.abs(slope_nbr)),
        "cmi": nanmean(cmi_self) - nanmean(cmi_nbr),
        "marginal_head": nanmean(np.abs(marg_self)) - nanmean(np.abs(marg_nbr)),
        "marginal_corr": corr_self - corr_nbr,
        "slope_self": nanmean(slope_self),
        "slope_nbr": nanmean(slope_nbr),
        "cmi_self": nanmean(cmi_self),
        "cmi_nbr": nanmean(cmi_nbr),
        "n_local": int(np.sum(~np.isnan(cmi_self))),
    }


def channel_attribution(predict, x, m) -> dict:
    base = predict(x, m)
    sens_self = float(np.mean(np.abs(predict(x + FD_STEP, m) - base) / FD_STEP))
    sens_nbr = float(np.mean(np.abs(predict(x, m + FD_STEP) - base) / FD_STEP))
    return {
        "attribution": sens_self - sens_nbr,
        "sens_self": sens_self,
        "sens_nbr": sens_nbr,
    }


def channel_ablation(predict, x, m, y, test, rng) -> dict:
    base = predict(x, m)
    base_mse = mse(y[test], base[test])
    rise_self = []
    rise_nbr = []
    naive = []
    for _ in range(ABLATION_REPEATS):
        x_perm = rng.permutation(x)
        m_perm = rng.permutation(m)
        rise_self.append(mse(y[test], predict(x_perm, m)[test]) - base_mse)
        rise_nbr.append(mse(y[test], predict(x, m_perm)[test]) - base_mse)
        # Naive ablation permutes both observed channels, so it does not hold
        # the unused channel fixed. Both strategies depend on the same feature
        # field, and both test errors rise.
        naive.append(mse(y[test], predict(x_perm, m_perm)[test]) - base_mse)
    rise_self_m = float(np.mean(rise_self))
    rise_nbr_m = float(np.mean(rise_nbr))
    return {
        "channel_ablation": rise_self_m - rise_nbr_m,
        "ablation_self_rise": rise_self_m,
        "ablation_nbr_rise": rise_nbr_m,
        "naive_rise": float(np.mean(naive)),
        "base_test_mse": base_mse,
    }


def diagnose(predict, pred, x, m, neigh, y, train, test, rng) -> dict:
    out = local_scores(pred, x, m, neigh)
    abl = channel_ablation(predict, x, m, y, test, rng)
    attr = channel_attribution(predict, x, m)
    out.update(abl)
    out.update(attr)
    # A single model's naive MSE rise does not name the channel it used.
    # The pair comparison later uses the two rises directly.
    out["naive_ablation"] = -abl["naive_rise"]
    out["test_mse"] = mse(y[test], pred[test])
    out["train_mse"] = mse(y[train], pred[train])
    return out


def pair_result(d_self: dict, d_nbr: dict, d_ctrl: dict) -> dict:
    sep = {}
    correct = {}
    ranked = {}
    ctrl_gap = {}
    for name in METHODS:
        if name == "naive_ablation":
            # Both models depend on the raw feature field, so a naive
            # permutation raises both errors. There is no signed channel
            # score. A pair is called separated only if the two MSE rises
            # differ by more than 25% of the larger rise. A smaller gap means
            # the naive ablation saw two damaged predictors, not two strategies.
            rise_self = d_self["naive_rise"]
            rise_nbr = d_nbr["naive_rise"]
            gap = abs(rise_self - rise_nbr)
            sep[name] = gap
            scale = max(rise_self, rise_nbr, 1e-8)
            correct[name] = bool(gap > 0.25 * scale)
            ranked[name] = correct[name]
            ctrl_gap[name] = abs(rise_self - d_ctrl["naive_rise"])
            continue
        sep[name] = d_self[name] - d_nbr[name]
        correct[name] = bool(d_self[name] > 0.0 and d_nbr[name] < 0.0)
        ranked[name] = bool(d_self[name] > d_nbr[name])
        ctrl_gap[name] = d_self[name] - d_ctrl[name]
    return {"separation": sep, "correct": correct, "ranked": ranked, "control_gap": ctrl_gap}


def run_seed(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    adj, labels = make_graph(rng)
    signal = smooth_signal(adj, rng)
    x_raw = signal + rng.normal(0.0, PRIVATE_NOISE, size=N)
    y = signal + rng.normal(0.0, TARGET_NOISE, size=N)
    m_raw = neighbor_mean(adj, x_raw)
    train, test = split_mask(rng)
    x, m, sigma_x, sigma_m = match_channels(y, x_raw, m_raw, train, rng, seed)
    neigh = neighborhoods(adj)

    # Masked pair: each MLP sees one channel.
    self_mlp = MLP(np.random.default_rng(seed + 11), 1)
    nbr_mlp = MLP(np.random.default_rng(seed + 22), 1)
    ctrl_mlp = MLP(np.random.default_rng(seed + 33), 1)
    self_mlp.fit(x[train], y[train])
    nbr_mlp.fit(m[train], y[train])
    ctrl_mlp.fit(x[train], y[train])

    def masked_self(xx, mm):
        del mm
        return self_mlp.predict(xx)

    def masked_nbr(xx, mm):
        del xx
        return nbr_mlp.predict(mm)

    def masked_ctrl(xx, mm):
        del mm
        return ctrl_mlp.predict(xx)

    # Visible pair: both channels are inputs at test time. During training the
    # unused channel is replaced by independent noise, so the fitted weights
    # have to rely on the trained channel. Restoring the unused channel at
    # test time checks whether the diagnostics still see the trained strategy.
    self_vis = MLP(np.random.default_rng(seed + 44), 2)
    nbr_vis = MLP(np.random.default_rng(seed + 55), 2)
    ctrl_vis = MLP(np.random.default_rng(seed + 66), 2)
    noise_m = rng.normal(size=N)
    noise_x = rng.normal(size=N)
    self_vis.fit(np.column_stack([x[train], noise_m[train]]), y[train])
    nbr_vis.fit(np.column_stack([noise_x[train], m[train]]), y[train])
    ctrl_vis.fit(np.column_stack([x[train], noise_m[train]]), y[train])

    def vis_self(xx, mm):
        return self_vis.predict(np.column_stack([xx, mm]))

    def vis_nbr(xx, mm):
        return nbr_vis.predict(np.column_stack([xx, mm]))

    def vis_ctrl(xx, mm):
        return ctrl_vis.predict(np.column_stack([xx, mm]))

    def pack(predict_self, predict_nbr, predict_ctrl) -> dict:
        pred_self = predict_self(x, m)
        pred_nbr = predict_nbr(x, m)
        pred_ctrl = predict_ctrl(x, m)
        d_self = diagnose(predict_self, pred_self, x, m, neigh, y, train, test, np.random.default_rng(seed + 70))
        d_nbr = diagnose(predict_nbr, pred_nbr, x, m, neigh, y, train, test, np.random.default_rng(seed + 80))
        d_ctrl = diagnose(predict_ctrl, pred_ctrl, x, m, neigh, y, train, test, np.random.default_rng(seed + 90))
        paired = pair_result(d_self, d_nbr, d_ctrl)
        # Proxy break: keep private features, replace neighborhood features
        # with values from the next community. A neighborhood model should fail.
        m_shift = m.copy()
        for c in range(N_COMM):
            src = np.flatnonzero(labels == c)
            donor = np.flatnonzero(labels == ((c + 1) % N_COMM))
            m_shift[src] = rng.choice(m[donor], size=len(src), replace=True)
        return {
            "self": d_self,
            "neighbor": d_nbr,
            "control": d_ctrl,
            "train_mse_self": d_self["train_mse"],
            "train_mse_nbr": d_nbr["train_mse"],
            "train_mse_gap": d_self["train_mse"] - d_nbr["train_mse"],
            "test_mse_self": d_self["test_mse"],
            "test_mse_nbr": d_nbr["test_mse"],
            "test_mse_gap": d_self["test_mse"] - d_nbr["test_mse"],
            "corr_pred_test": float(np.corrcoef(pred_self[test], pred_nbr[test])[0, 1]),
            "shift_mse_self": mse(y[test], predict_self(x, m_shift)[test]),
            "shift_mse_nbr": mse(y[test], predict_nbr(x, m_shift)[test]),
            **paired,
        }

    return {
        "seed": seed,
        "corr_x_m": float(np.corrcoef(x, m)[0, 1]),
        "mean_degree": float(adj.sum(axis=1).mean()),
        "sigma_x": sigma_x,
        "sigma_m": sigma_m,
        "mean_local_size": float(np.mean([len(idx) for idx in neigh])),
        "masked": pack(masked_self, masked_nbr, masked_ctrl),
        "visible": pack(vis_self, vis_nbr, vis_ctrl),
    }


def paired_t(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    sd = values.std(ddof=1)
    if len(values) < 2 or sd < 1e-15:
        return 0.0
    return float(values.mean() / (sd / np.sqrt(len(values))))


def mean_sd(values) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "sd": sd}


def summarize_pair(runs: list[dict], key: str) -> dict:
    block = [r[key] for r in runs]
    out = {
        "train_mse_self": mean_sd([b["train_mse_self"] for b in block]),
        "train_mse_nbr": mean_sd([b["train_mse_nbr"] for b in block]),
        "train_mse_gap": mean_sd([b["train_mse_gap"] for b in block]),
        "train_mse_gap_t": paired_t(np.array([b["train_mse_gap"] for b in block])),
        "test_mse_self": mean_sd([b["test_mse_self"] for b in block]),
        "test_mse_nbr": mean_sd([b["test_mse_nbr"] for b in block]),
        "test_mse_gap": mean_sd([b["test_mse_gap"] for b in block]),
        "test_mse_gap_t": paired_t(np.array([b["test_mse_gap"] for b in block])),
        "corr_pred_test": mean_sd([b["corr_pred_test"] for b in block]),
        "shift_mse_self": mean_sd([b["shift_mse_self"] for b in block]),
        "shift_mse_nbr": mean_sd([b["shift_mse_nbr"] for b in block]),
        "methods": {},
    }
    for name in METHODS:
        sep = np.array([b["separation"][name] for b in block])
        ctrl = np.array([b["control_gap"][name] for b in block])
        out["methods"][name] = {
            "self": mean_sd([b["self"][name] if name != "naive_ablation" else b["self"]["naive_rise"] for b in block]),
            "neighbor": mean_sd([b["neighbor"][name] if name != "naive_ablation" else b["neighbor"]["naive_rise"] for b in block]),
            "separation": mean_sd(sep),
            "separation_t": paired_t(sep),
            "correct_rate": float(np.mean([b["correct"][name] for b in block])),
            "rank_rate": float(np.mean([b["ranked"][name] for b in block])),
            "control_gap": mean_sd(ctrl),
            "control_gap_t": paired_t(ctrl),
        }
    return out


def summarize(runs: list[dict]) -> dict:
    return {
        "n_seeds": len(runs),
        "corr_x_m": mean_sd([r["corr_x_m"] for r in runs]),
        "mean_degree": mean_sd([r["mean_degree"] for r in runs]),
        "mean_local_size": mean_sd([r["mean_local_size"] for r in runs]),
        "sigma_x": mean_sd([r["sigma_x"] for r in runs]),
        "sigma_m": mean_sd([r["sigma_m"] for r in runs]),
        "masked": summarize_pair(runs, "masked"),
        "visible": summarize_pair(runs, "visible"),
    }


def format_pair(title: str, pair: dict) -> list[str]:
    lines = [f"## {title}", ""]
    lines.append("train MSE self: {mean:.4f} ± {sd:.4f}".format(**pair["train_mse_self"]))
    lines.append("train MSE neighbor: {mean:.4f} ± {sd:.4f}".format(**pair["train_mse_nbr"]))
    lines.append(
        "train MSE gap: {mean:.4f} ± {sd:.4f}, t = {t:.2f}".format(
            t=pair["train_mse_gap_t"], **pair["train_mse_gap"]
        )
    )
    lines.append("test MSE self: {mean:.4f} ± {sd:.4f}".format(**pair["test_mse_self"]))
    lines.append("test MSE neighbor: {mean:.4f} ± {sd:.4f}".format(**pair["test_mse_nbr"]))
    lines.append(
        "test MSE gap: {mean:.4f} ± {sd:.4f}, t = {t:.2f}".format(
            t=pair["test_mse_gap_t"], **pair["test_mse_gap"]
        )
    )
    lines.append("test prediction correlation: {mean:.3f} ± {sd:.3f}".format(**pair["corr_pred_test"]))
    lines.append("shift MSE self: {mean:.4f} ± {sd:.4f}".format(**pair["shift_mse_self"]))
    lines.append("shift MSE neighbor: {mean:.4f} ± {sd:.4f}".format(**pair["shift_mse_nbr"]))
    lines.append("")
    lines.append("| method | self | neighbor | separation | t | sign-correct | rank-correct | control gap |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, row in pair["methods"].items():
        lines.append(
            "| {name} | {sm:.3f} ± {ss:.3f} | {nm:.3f} ± {ns:.3f} | {pm:.3f} ± {ps:.3f} | {t:.2f} | {c:.2f} | {r:.2f} | {gm:.3f} ± {gs:.3f} |".format(
                name=name,
                sm=row["self"]["mean"],
                ss=row["self"]["sd"],
                nm=row["neighbor"]["mean"],
                ns=row["neighbor"]["sd"],
                pm=row["separation"]["mean"],
                ps=row["separation"]["sd"],
                t=row["separation_t"],
                c=row["correct_rate"],
                r=row["rank_rate"],
                gm=row["control_gap"]["mean"],
                gs=row["control_gap"]["sd"],
            )
        )
    lines.append("")
    return lines


def write_summary(summary: dict, path: Path, elapsed: float) -> None:
    lines = [
        "# Idea 70 mechanism separation",
        "",
        f"seeds: {summary['n_seeds']}",
        f"elapsed_sec: {elapsed:.2f}",
        "corr(x, m): {mean:.3f} ± {sd:.3f}".format(**summary["corr_x_m"]),
        "mean degree: {mean:.2f} ± {sd:.2f}".format(**summary["mean_degree"]),
        "mean local size: {mean:.2f} ± {sd:.2f}".format(**summary["mean_local_size"]),
        "match noise sigma_x: {mean:.3f} ± {sd:.3f}".format(**summary["sigma_x"]),
        "match noise sigma_m: {mean:.3f} ± {sd:.3f}".format(**summary["sigma_m"]),
        "",
    ]
    lines.extend(format_pair("masked channels", summary["masked"]))
    lines.extend(format_pair("both channels visible at test", summary["visible"]))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=0)
    args = parser.parse_args()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    runs = [run_seed(args.seed0 + k) for k in range(args.seeds)]
    elapsed = time.perf_counter() - t0
    summary = summarize(runs)
    summary["elapsed_sec"] = elapsed
    (out_dir / "runs.json").write_text(json.dumps({"runs": runs, "summary": summary}, indent=2))
    write_summary(summary, out_dir / "summary.md", elapsed)
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
