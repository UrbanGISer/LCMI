#!/usr/bin/env python3
"""Idea 45: what a GNN learns, uses, and explains.

Non-spatial stochastic block model. No coordinates.

Three quantities, kept separate:
  learn  — local CMI of the label with a feature, given the other features
  use    — on-manifold residual intervention on the trained prediction
  explain — attribution, mean ablation, and shuffle ablation

Local CMI and a local linear head are scored against the same use target.
A disagreement regime trains the GNN to react when a tied copy of the
signal is broken, then evaluates explanations on graphs where the copy
still agrees with the signal.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


FEATURES_ALIGNED = ("sig", "proxy", "noise")
FEATURES_TIED = ("sig", "proxy", "noise", "tie")


def set_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def sbm_graph(rng: np.random.Generator, n_comm: int = 8, size: int = 64,
              p_in: float = 0.28, p_out: float = 0.012):
    n = n_comm * size
    comm = np.repeat(np.arange(n_comm), size)
    same = comm[:, None] == comm[None, :]
    p = np.where(same, p_in, p_out)
    upper = rng.random((n, n)) < p
    upper = np.triu(upper, k=1)
    adj = upper | upper.T
    np.fill_diagonal(adj, False)
    # Keep the graph usable if a node is isolated.
    deg = adj.sum(1)
    for i in np.flatnonzero(deg == 0):
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        adj[i, j] = adj[j, i] = True
    return adj.astype(np.float64), comm


def neighbor_mean(adj: np.ndarray, h: np.ndarray) -> np.ndarray:
    deg = adj.sum(1, keepdims=True)
    deg = np.maximum(deg, 1.0)
    return (adj @ h) / deg


def diffuse(adj: np.ndarray, rng: np.random.Generator, steps: int = 4) -> np.ndarray:
    signal = rng.normal(size=adj.shape[0])
    for _ in range(steps):
        signal = 0.45 * signal + 0.55 * neighbor_mean(adj, signal[:, None])[:, 0]
    signal = (signal - signal.mean()) / (signal.std() + 1e-8)
    return signal


def make_graph(rng: np.random.Generator, tied: bool, corrupt_frac: float, proxy_noise_only: bool = False):
    adj, comm = sbm_graph(rng)
    signal = diffuse(adj, rng)
    n = signal.shape[0]
    sig = signal + 0.35 * rng.normal(size=n)
    if proxy_noise_only:
        proxy = rng.normal(size=n)
    else:
        proxy = signal + 0.85 * rng.normal(size=n)
    noise = rng.normal(size=n)
    y = signal + 0.25 * rng.normal(size=n)
    cols = {"sig": sig, "proxy": proxy, "noise": noise}
    corrupt = np.zeros(n, dtype=bool)
    if tied:
        tie = sig + 0.04 * rng.normal(size=n)
        if corrupt_frac > 0:
            corrupt = rng.random(n) < corrupt_frac
            tie = tie.copy()
            y = y.copy()
            tie[corrupt] = rng.normal(size=int(corrupt.sum()))
            # When the copy disagrees, the label follows the opposite sign.
            y[corrupt] = -signal[corrupt] + 0.25 * rng.normal(size=int(corrupt.sum()))
        cols["tie"] = tie
    names = FEATURES_TIED if tied else FEATURES_ALIGNED
    x = np.column_stack([cols[name] for name in names])
    return {
        "adj": adj,
        "comm": comm,
        "signal": signal,
        "x": x,
        "y": y,
        "names": names,
        "corrupt": corrupt,
    }


def standardize_fit(x: np.ndarray):
    mean = x.mean(0)
    std = x.std(0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def apply_standard(x, mean, std):
    return (x - mean) / std


class GNN:
    """Two-layer mean-aggregation GNN with ReLU, trained by Adam."""

    def __init__(self, d_in: int, hidden: int, rng: np.random.Generator):
        scale1 = np.sqrt(2.0 / d_in)
        scale2 = np.sqrt(2.0 / hidden)
        self.p = {
            "w1s": rng.normal(0, scale1, size=(d_in, hidden)),
            "w1n": rng.normal(0, scale1, size=(d_in, hidden)),
            "b1": np.zeros(hidden),
            "w2s": rng.normal(0, scale2, size=(hidden, hidden)),
            "w2n": rng.normal(0, scale2, size=(hidden, hidden)),
            "b2": np.zeros(hidden),
            "w3": rng.normal(0, scale2, size=(hidden, 1)),
            "b3": np.zeros(1),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, adj, x, cache=False):
        p = self.p
        mx = neighbor_mean(adj, x)
        z1 = x @ p["w1s"] + mx @ p["w1n"] + p["b1"]
        h1 = np.maximum(z1, 0.0)
        mh = neighbor_mean(adj, h1)
        z2 = h1 @ p["w2s"] + mh @ p["w2n"] + p["b2"]
        h2 = np.maximum(z2, 0.0)
        pred = (h2 @ p["w3"] + p["b3"])[:, 0]
        if not cache:
            return pred
        return pred, (x, mx, z1, h1, mh, z2, h2)

    def loss_and_grads(self, adj, x, y, mask):
        pred, (x, mx, z1, h1, mh, z2, h2) = self.forward(adj, x, cache=True)
        err = pred - y
        n_lab = max(int(mask.sum()), 1)
        loss = float(np.mean(err[mask] ** 2))
        dpred = np.zeros_like(pred)
        dpred[mask] = 2.0 * err[mask] / n_lab
        p = self.p
        g = {}
        g["w3"] = h2.T @ dpred[:, None]
        g["b3"] = np.array([dpred.sum()])
        dh2 = dpred[:, None] @ p["w3"].T
        dz2 = dh2 * (z2 > 0)
        g["w2s"] = h1.T @ dz2
        g["b2"] = dz2.sum(0)
        g["w2n"] = mh.T @ dz2
        dmh = dz2 @ p["w2n"].T
        # mh = D^{-1} A h1, A symmetric
        deg = np.maximum(adj.sum(1, keepdims=True), 1.0)
        dh1 = dz2 @ p["w2s"].T + adj @ (dmh / deg)
        dz1 = dh1 * (z1 > 0)
        g["w1s"] = x.T @ dz1
        g["b1"] = dz1.sum(0)
        g["w1n"] = mx.T @ dz1
        return loss, g

    def step(self, grads, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * mhat / (np.sqrt(vhat) + eps)


def train_gnn(adj, x, y, rng, hidden=32, epochs=350, lr=0.02):
    model = GNN(x.shape[1], hidden, rng)
    mask = np.ones(len(y), dtype=bool)
    for _ in range(epochs):
        _, grads = model.loss_and_grads(adj, x, y, mask)
        model.step(grads, lr=lr)
    return model


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def ridge_predict_other(x: np.ndarray, j: int, lam: float = 1e-2) -> np.ndarray:
    """Predict column j from the other columns. Used by residual intervention."""
    others = np.delete(x, j, axis=1)
    design = np.column_stack([np.ones(len(x)), others])
    xtx = design.T @ design
    xtx.flat[:: xtx.shape[0] + 1] += lam
    xtx[0, 0] -= lam
    coef = np.linalg.solve(xtx, design.T @ x[:, j])
    return design @ coef


def residual_intervention(model, adj, x, j):
    """Remove on-manifold residual variation of feature j; keep the rest fixed."""
    base = model.forward(adj, x)
    x_cf = x.copy()
    x_cf[:, j] = ridge_predict_other(x, j)
    alt = model.forward(adj, x_cf)
    return mse(base, alt)


def mean_ablation(model, adj, x, j):
    base = model.forward(adj, x)
    x_ab = x.copy()
    x_ab[:, j] = x[:, j].mean()
    alt = model.forward(adj, x_ab)
    return mse(base, alt)


def shuffle_ablation(model, adj, x, j, rng):
    base = model.forward(adj, x)
    x_ab = x.copy()
    x_ab[:, j] = rng.permutation(x[:, j])
    alt = model.forward(adj, x_ab)
    return mse(base, alt)


def attribution(model, adj, x, step=0.05):
    """Channel sensitivity: mean absolute prediction change after shifting one feature."""
    scores = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        xp = x.copy()
        xm = x.copy()
        xp[:, j] += step
        xm[:, j] -= step
        plus = model.forward(adj, xp)
        minus = model.forward(adj, xm)
        deriv = (plus - minus) / (2.0 * step)
        scores[j] = float(np.mean(np.abs(deriv)))
    return scores


def own_attribution(model, adj, x, rng, n_nodes=64, step=0.05):
    """Per-node finite difference: only the scored node's own feature is moved."""
    n = len(x)
    idx = rng.choice(n, size=min(n_nodes, n), replace=False)
    scores = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        total = 0.0
        for i in idx:
            xp = x.copy()
            xm = x.copy()
            xp[i, j] += step
            xm[i, j] -= step
            plus = model.forward(adj, xp)[i]
            minus = model.forward(adj, xm)[i]
            total += abs(plus - minus) / (2.0 * step)
        scores[j] = total / len(idx)
    return scores


def closed_neighborhoods(adj: np.ndarray):
    n = adj.shape[0]
    neigh = []
    for i in range(n):
        idx = np.flatnonzero(adj[i] > 0)
        idx = np.concatenate([[i], idx])
        neigh.append(idx)
    return neigh


def ridge_coef(x, y, lam=0.05):
    design = np.column_stack([np.ones(len(x)), x])
    xtx = design.T @ design
    xtx.flat[:: xtx.shape[0] + 1] += lam
    xtx[0, 0] -= lam
    return np.linalg.solve(xtx, design.T @ y)


def residualize(target, design, lam=0.05):
    coef = ridge_coef(design, target, lam=lam)
    fitted = np.column_stack([np.ones(len(design)), design]) @ coef
    return target - fitted


def gaussian_cmi(a, b, cond, lam=0.05):
    if cond is None or cond.size == 0:
        ra, rb = a - a.mean(), b - b.mean()
    else:
        ra = residualize(a, cond, lam=lam)
        rb = residualize(b, cond, lam=lam)
    sa, sb = ra.std(), rb.std()
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    r = float(np.mean((ra / sa) * (rb / sb)))
    r = float(np.clip(r, -0.999, 0.999))
    return float(-0.5 * np.log(1.0 - r * r))


def local_scores(adj, x, target):
    """Mean local partial CMI, marginal local MI, and absolute local partial slope."""
    neigh = closed_neighborhoods(adj)
    d = x.shape[1]
    cmi = np.zeros(d)
    marg = np.zeros(d)
    slope = np.zeros(d)
    used = 0
    for idx in neigh:
        if len(idx) < d + 4:
            continue
        xl = x[idx]
        yl = target[idx]
        mu = xl.mean(0)
        sd = xl.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        xs = (xl - mu) / sd
        for j in range(d):
            others = np.delete(xs, j, axis=1)
            cmi[j] += gaussian_cmi(yl, xs[:, j], others)
            marg[j] += gaussian_cmi(yl, xs[:, j], None)
        coef = ridge_coef(xs, yl, lam=0.08)
        slope += np.abs(coef[1:])
        used += 1
    if used == 0:
        return cmi, marg, slope, 0
    return cmi / used, marg / used, slope / used, used


def rank_corr(score, target):
    if np.std(score) < 1e-12 or np.std(target) < 1e-12:
        return 0.0
    rs = np.argsort(np.argsort(score))
    rt = np.argsort(np.argsort(target))
    return float(np.corrcoef(rs, rt)[0, 1])


def top_feature(score, names):
    return names[int(np.argmax(score))]


def leftover_cmi(adj, x, pred, keep):
    """Local CMI of the prediction with the full feature vector, given kept features."""
    neigh = closed_neighborhoods(adj)
    vals = []
    for idx in neigh:
        if len(idx) < x.shape[1] + 4:
            continue
        xl = x[idx]
        yl = pred[idx]
        # Residualize prediction and each omitted feature on the kept set,
        # then take the max omitted CMI as leftover dependence.
        kept = xl[:, keep] if len(keep) else np.zeros((len(idx), 0))
        omitted = [j for j in range(x.shape[1]) if j not in keep]
        if not omitted:
            vals.append(0.0)
            continue
        best = 0.0
        for j in omitted:
            cond = kept if kept.shape[1] else None
            best = max(best, gaussian_cmi(yl, xl[:, j], cond))
        vals.append(best)
    return float(np.mean(vals)) if vals else 0.0


def sufficiency_mse(model, adj, x, keep):
    """Keep selected features, replace the others by their mean. Prediction change."""
    base = model.forward(adj, x)
    xs = x.copy()
    for j in range(x.shape[1]):
        if j not in keep:
            xs[:, j] = x[:, j].mean()
    alt = model.forward(adj, xs)
    return mse(base, alt)


def run_regime(seed, tied, corrupt_frac, epochs, withhold_proxy=False):
    rng = set_seed(seed)
    train = make_graph(
        rng, tied=tied, corrupt_frac=corrupt_frac, proxy_noise_only=withhold_proxy
    )
    # Evaluation restores a correlated proxy, and never breaks the tied copy.
    ev = make_graph(rng, tied=tied, corrupt_frac=0.0, proxy_noise_only=False)
    mean, std = standardize_fit(train["x"])
    x_tr = apply_standard(train["x"], mean, std)
    x_ev = apply_standard(ev["x"], mean, std)
    y_mean, y_std = float(train["y"].mean()), float(train["y"].std() + 1e-8)
    y_tr = (train["y"] - y_mean) / y_std
    y_ev = (ev["y"] - y_mean) / y_std

    model = train_gnn(train["adj"], x_tr, y_tr, rng, epochs=epochs)
    pred_tr = model.forward(train["adj"], x_tr)
    pred = model.forward(ev["adj"], x_ev)
    names = list(ev["names"])

    use = np.array([residual_intervention(model, ev["adj"], x_ev, j) for j in range(x_ev.shape[1])])
    abl = np.array([mean_ablation(model, ev["adj"], x_ev, j) for j in range(x_ev.shape[1])])
    shuf = np.array([
        shuffle_ablation(model, ev["adj"], x_ev, j, np.random.default_rng(seed + 1000 + j))
        for j in range(x_ev.shape[1])
    ])
    attr = attribution(model, ev["adj"], x_ev)
    own = own_attribution(model, ev["adj"], x_ev, np.random.default_rng(seed + 77))
    cmi_model, marg_model, slope, n_win = local_scores(ev["adj"], x_ev, pred)
    cmi_data, marg_data, _, _ = local_scores(ev["adj"], x_ev, y_ev)

    methods = {
        "local_cmi": cmi_model,
        "local_head": slope,
        "marginal_cmi": marg_model,
        "attribution": attr,
        "own_attribution": own,
        "mean_ablation": abl,
        "shuffle_ablation": shuf,
        "data_cmi": cmi_data,
        "data_marginal": marg_data,
    }
    out = {
        "seed": seed,
        "tied": tied,
        "names": names,
        "train_mse": mse(pred_tr, y_tr),
        "eval_mse": mse(pred, y_ev),
        "eval_corr_pred_signal": float(np.corrcoef(pred, ev["signal"])[0, 1]),
        "mean_degree": float(ev["adj"].sum(1).mean()),
        "local_windows": int(n_win),
        "use": use.tolist(),
        "methods": {k: v.tolist() for k, v in methods.items()},
        "rank_corr_vs_use": {k: rank_corr(v, use) for k, v in methods.items()},
        "rank_corr_vs_ablation": {k: rank_corr(v, abl) for k, v in methods.items()},
        "top_vs_use": {k: top_feature(v, names) == top_feature(use, names) for k, v in methods.items()},
        "top_vs_ablation": {k: top_feature(v, names) == top_feature(abl, names) for k, v in methods.items()},
        "top": {k: top_feature(v, names) for k, v in methods.items()},
        "top_use": top_feature(use, names),
        "top_ablation": top_feature(abl, names),
        "proxy_signal_corr": float(np.corrcoef(ev["x"][:, names.index("proxy")], ev["signal"])[0, 1]),
        "withhold_proxy": withhold_proxy,
    }

    # Break the tie on the evaluation graph and measure the prediction change.
    if tied:
        j_tie = names.index("tie")
        x_break = x_ev.copy()
        # Shift the standardized tie by 2 training-scale units.
        x_break[:, j_tie] = x_ev[:, j_tie] + 2.0
        pred_break = model.forward(ev["adj"], x_break)
        out["tie_break_pred_mse"] = mse(pred, pred_break)
        # Residual intervention already recorded as use[tie].

    # Faithfulness: explanation that keeps the top attribution feature vs the top use feature.
    keep_attr = [int(np.argmax(own))]
    keep_use = [int(np.argmax(abl))]
    keep_cmi = [int(np.argmax(cmi_model))]
    out["faithfulness"] = {
        "own_attr_top": {
            "feature": names[keep_attr[0]],
            "leftover_cmi": leftover_cmi(ev["adj"], x_ev, pred, keep_attr),
            "sufficiency_mse": sufficiency_mse(model, ev["adj"], x_ev, keep_attr),
        },
        "ablation_top": {
            "feature": names[keep_use[0]],
            "leftover_cmi": leftover_cmi(ev["adj"], x_ev, pred, keep_use),
            "sufficiency_mse": sufficiency_mse(model, ev["adj"], x_ev, keep_use),
        },
        "cmi_top": {
            "feature": names[keep_cmi[0]],
            "leftover_cmi": leftover_cmi(ev["adj"], x_ev, pred, keep_cmi),
            "sufficiency_mse": sufficiency_mse(model, ev["adj"], x_ev, keep_cmi),
        },
    }
    return out


def summarize(rows, method_names):
    summary = {}
    for key in ("train_mse", "eval_mse", "eval_corr_pred_signal", "mean_degree"):
        vals = np.array([r[key] for r in rows], dtype=float)
        summary[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0)}
    vals = np.array([r["proxy_signal_corr"] for r in rows], dtype=float)
    summary["proxy_signal_corr"] = {
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0),
    }
    if "tie_break_pred_mse" in rows[0]:
        vals = np.array([r["tie_break_pred_mse"] for r in rows], dtype=float)
        summary["tie_break_pred_mse"] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0),
        }
    names = rows[0]["names"]
    summary["use"] = {}
    for j, name in enumerate(names):
        vals = np.array([r["use"][j] for r in rows], dtype=float)
        summary["use"][name] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0)}
    summary["methods"] = {}
    for method in method_names:
        summary["methods"][method] = {"feature": {}, "rank_corr": {}, "top_match": {}}
        rc = np.array([r["rank_corr_vs_ablation"][method] for r in rows], dtype=float)
        tm = np.array([r["top_vs_ablation"][method] for r in rows], dtype=float)
        rc_use = np.array([r["rank_corr_vs_use"][method] for r in rows], dtype=float)
        tm_use = np.array([r["top_vs_use"][method] for r in rows], dtype=float)
        summary["methods"][method]["rank_corr"] = {
            "mean": float(rc.mean()),
            "std": float(rc.std(ddof=1) if len(rc) > 1 else 0.0),
        }
        summary["methods"][method]["top_match"] = {
            "mean": float(tm.mean()),
            "count": int(tm.sum()),
            "n": int(len(tm)),
        }
        summary["methods"][method]["rank_corr_vs_residual"] = {
            "mean": float(rc_use.mean()),
            "std": float(rc_use.std(ddof=1) if len(rc_use) > 1 else 0.0),
        }
        summary["methods"][method]["top_match_residual"] = {
            "mean": float(tm_use.mean()),
            "count": int(tm_use.sum()),
            "n": int(len(tm_use)),
        }
        for j, name in enumerate(names):
            vals = np.array([r["methods"][method][j] for r in rows], dtype=float)
            summary["methods"][method]["feature"][name] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0),
            }
    # Paired rank-corr difference: local method minus baseline.
    summary["paired"] = {}
    for local in ("local_cmi", "local_head"):
        for base in ("attribution", "own_attribution", "mean_ablation", "shuffle_ablation"):
            diff = np.array([
                r["rank_corr_vs_ablation"][local] - r["rank_corr_vs_ablation"][base] for r in rows
            ], dtype=float)
            sd = float(diff.std(ddof=1) if len(diff) > 1 else 0.0)
            tstat = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 1e-12 else 0.0
            summary["paired"][f"{local}_minus_{base}"] = {
                "mean": float(diff.mean()),
                "std": sd,
                "t": tstat,
            }
    return summary


def fmt(block):
    return f"{block['mean']:.4f} ± {block['std']:.4f}"


def write_summary(path, payload):
    lines = []
    lines.append("# Idea 45 experiment summary")
    lines.append("")
    lines.append(f"seeds: {payload['seeds']}")
    lines.append(f"seconds: {payload['seconds']:.1f}")
    lines.append("")
    for regime in ("aligned", "withheld", "disagree"):
        block = payload[regime]
        lines.append(f"## {regime}")
        lines.append("")
        lines.append(f"- train MSE: {fmt(block['train_mse'])}")
        lines.append(f"- eval MSE: {fmt(block['eval_mse'])}")
        lines.append(f"- eval corr(pred, signal): {fmt(block['eval_corr_pred_signal'])}")
        lines.append(f"- mean degree: {fmt(block['mean_degree'])}")
        lines.append(f"- eval corr(proxy, signal): {fmt(block['proxy_signal_corr'])}")
        if "tie_break_pred_mse" in block:
            lines.append(f"- tie-break prediction MSE: {fmt(block['tie_break_pred_mse'])}")
        lines.append("- residual-intervention use:")
        for name, stats in block["use"].items():
            lines.append(f"  - {name}: {fmt(stats)}")
        lines.append("")
        lines.append("| method | rank corr vs ablation | top match ablation | top match residual |")
        lines.append("|---|---:|---:|---:|")
        for method, stats in block["methods"].items():
            rc = stats["rank_corr"]
            tm = stats["top_match"]
            tr = stats["top_match_residual"]
            lines.append(
                f"| {method} | {rc['mean']:.3f} ± {rc['std']:.3f} | {tm['count']}/{tm['n']} | {tr['count']}/{tr['n']} |"
            )
        lines.append("")
        for method, stats in block["methods"].items():
            bits = ", ".join(f"{n} {fmt(v)}" for n, v in stats["feature"].items())
            lines.append(f"- {method}: {bits}")
        lines.append("")
        for key, stats in block["paired"].items():
            lines.append(f"- {key}: {stats['mean']:.3f} ± {stats['std']:.3f}, t = {stats['t']:.2f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    aligned = []
    withheld = []
    disagree = []
    for seed in range(args.seeds):
        aligned.append(run_regime(10_000 + seed, tied=False, corrupt_frac=0.0, epochs=args.epochs))
        withheld.append(run_regime(
            30_000 + seed, tied=False, corrupt_frac=0.0, epochs=args.epochs, withhold_proxy=True
        ))
        disagree.append(run_regime(20_000 + seed, tied=True, corrupt_frac=0.30, epochs=args.epochs))
        print(
            f"seed {seed}: aligned MSE {aligned[-1]['eval_mse']:.3f} "
            f"abl {aligned[-1]['top_ablation']} cmi {aligned[-1]['top']['local_cmi']}; "
            f"withheld proxy-corr {withheld[-1]['proxy_signal_corr']:.2f} "
            f"data {withheld[-1]['top']['data_marginal']} "
            f"abl {withheld[-1]['top_ablation']}; "
            f"disagree MSE {disagree[-1]['eval_mse']:.3f} "
            f"abl {disagree[-1]['top_ablation']} "
            f"attr {disagree[-1]['top']['attribution']} "
            f"own {disagree[-1]['top']['own_attribution']} "
            f"cmi {disagree[-1]['top']['local_cmi']} "
            f"head {disagree[-1]['top']['local_head']}",
            flush=True,
        )
    seconds = time.time() - t0
    method_names = [
        "local_cmi", "local_head", "marginal_cmi", "attribution", "own_attribution",
        "mean_ablation", "shuffle_ablation", "data_cmi", "data_marginal",
    ]
    payload = {
        "seeds": args.seeds,
        "epochs": args.epochs,
        "seconds": seconds,
        "aligned": summarize(aligned, method_names),
        "withheld": summarize(withheld, method_names),
        "disagree": summarize(disagree, method_names),
        "aligned_runs": aligned,
        "withheld_runs": withheld,
        "disagree_runs": disagree,
    }
    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2))
    write_summary(out_dir / "summary.md", payload)
    print(f"wrote {out_dir} in {seconds:.1f}s")


if __name__ == "__main__":
    main()
