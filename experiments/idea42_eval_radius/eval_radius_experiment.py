#!/usr/bin/env python3
"""Idea 42 follow-up: does a pointwise dependence radius make held-out
evaluation more reliable than random folds and a fixed buffer?

Non-spatial stochastic block model. No coordinates.

The predictor is fit once on a fixed training set. Evaluation protocols only
change which held-out nodes are scored. Held-out MSE is compared with a known
population risk measured on independent graphs. This separates evaluation
optimism from the loss of training neighbors.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

N_COMM = 8
COMM_SIZE = 80
N = N_COMM * COMM_SIZE
P_IN = 0.042
P_OUT = 0.0003
HEAD_HOP = 3
KNN_K = 8
MIN_TRAIN = 6
HEAD_RIDGE = 1e-3
HOP_MAX = 3
TRAIN_FRAC = 0.22
N_POP = 16
WINDOW_HOP = 3
N_FOLDS = 5


def sbm(rng: np.random.Generator):
    labels = np.repeat(np.arange(N_COMM), COMM_SIZE)
    same = labels[:, None] == labels[None, :]
    prob = np.where(same, P_IN, P_OUT)
    tri = np.triu(rng.random((N, N)) < prob, 1)
    adj = tri | tri.T
    deg = adj.sum(1)
    for i in np.where(deg == 0)[0]:
        cand = np.where((labels == labels[i]) & (np.arange(N) != i))[0]
        j = int(rng.choice(cand))
        adj[i, j] = adj[j, i] = True
    for c in range(N_COMM):
        i = c * COMM_SIZE
        j = ((c + 1) % N_COMM) * COMM_SIZE
        adj[i, j] = adj[j, i] = True
    # Join remaining components. Prefer a same-community attachment.
    parent = np.arange(N)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    rows, cols = np.where(np.triu(adj, 1))
    for a, b in zip(rows, cols):
        union(int(a), int(b))
    roots = {}
    for i in range(N):
        roots.setdefault(find(i), []).append(i)
    comps = list(roots.values())
    while len(comps) > 1:
        a = comps[0][0]
        attached = False
        for k in range(1, len(comps)):
            same = [j for j in comps[k] if labels[j] == labels[a]]
            b = same[0] if same else comps[k][0]
            adj[a, b] = adj[b, a] = True
            comps[0].extend(comps[k])
            comps.pop(k)
            attached = True
            break
        if not attached:
            break
    return adj, labels


def hop_distances(adj: np.ndarray, cap: int = 12) -> np.ndarray:
    dist = np.full((N, N), 99, dtype=np.int16)
    np.fill_diagonal(dist, 0)
    reach = np.eye(N, dtype=bool)
    frontier = adj.copy()
    dist[adj] = 1
    reach |= adj
    step = adj.astype(np.int32)
    for h in range(2, cap + 1):
        frontier = (frontier.astype(np.int32) @ step) > 0
        new = frontier & ~reach
        if not np.any(new):
            break
        dist[new] = h
        reach |= frontier
    return dist


def diffuse(adj: np.ndarray, x: np.ndarray, steps: int) -> np.ndarray:
    deg = adj.sum(1).astype(np.float64)
    deg[deg == 0] = 1.0
    out = np.asarray(x, dtype=np.float64).copy()
    for _ in range(steps):
        out = 0.25 * out + 0.75 * (adj @ out) / deg
    sd = float(out.std())
    if sd < 1e-12:
        return out * 0.0
    return (out - out.mean()) / sd


def make_graph_data(rng: np.random.Generator, regime: str):
    adj, labels = sbm(rng)
    dist = hop_distances(adj)
    if regime == "hetero":
        long = labels >= (N_COMM // 2)
    elif regime == "homo_long":
        long = np.ones(N, dtype=bool)
    elif regime == "homo_short":
        long = np.zeros(N, dtype=bool)
    elif regime == "iid":
        long = np.zeros(N, dtype=bool)
    else:
        raise ValueError(regime)

    # Constant slope: held-out error then reflects dependence leakage,
    # not a coefficient shift across held-out communities.
    beta = np.ones(N, dtype=np.float64)
    raw_u = rng.normal(size=N)
    raw_e = rng.normal(size=N)
    raw_s = rng.normal(size=N)
    if regime == "iid":
        u = (raw_u - raw_u.mean()) / (raw_u.std() + 1e-12)
        e = 0.40 * raw_e
        smooth = np.zeros(N)
    else:
        u = np.where(long, diffuse(adj, raw_u, 4), diffuse(adj, raw_u, 1))
        e = 0.40 * raw_e
        smooth = np.where(long, 1.15, 0.70) * np.where(
            long, diffuse(adj, raw_s, 4), diffuse(adj, raw_s, 1)
        )
    z = u + rng.normal(scale=0.20, size=N)
    x = 0.80 * u + rng.normal(scale=0.60, size=N)
    y = beta * x + 1.2 * z + 0.5 * z * z + smooth + e
    return {
        "adj": adj,
        "labels": labels,
        "dist": dist,
        "z": z,
        "x": x,
        "y": y,
        "beta": beta,
        "long": long,
        "mean_degree": float(adj.sum(1).mean()),
    }


def ridge_coef(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    xtx = X.T @ X + np.diag([0.0, HEAD_RIDGE, HEAD_RIDGE])
    try:
        return np.linalg.solve(xtx, X.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_fixed_predictor(dist, x, z, y, train):
    """Local linear head fit once on the fixed training set.

    Each node is predicted from its own (x, z) using a ridge fit on training
    nodes in the hop window. If that window has too few training nodes, the
    head uses the K nearest training nodes. Test labels are never used.
    """
    train_idx = np.where(train)[0]
    yhat = np.empty(N, dtype=np.float64)
    nloc = np.zeros(N, dtype=np.int16)
    Xg = np.column_stack([np.ones(train_idx.size), x[train_idx], z[train_idx]])
    gcoef = ridge_coef(Xg, y[train_idx])
    for i in range(N):
        near = train & (dist[i] <= HEAD_HOP) & (dist[i] > 0)
        ids = np.where(near)[0]
        if ids.size < MIN_TRAIN:
            d = dist[i, train_idx].astype(np.int32)
            if train[i]:
                d = d.copy()
                d[train_idx == i] = 99
            k = min(KNN_K, train_idx.size if not train[i] else max(train_idx.size - 1, 1))
            order = np.lexsort((train_idx, d))
            ids = train_idx[order[:k]]
        nloc[i] = ids.size
        if ids.size < 3:
            coef = gcoef
        else:
            X = np.column_stack([np.ones(ids.size), x[ids], z[ids]])
            coef = ridge_coef(X, y[ids])
        yhat[i] = float(coef[0] + coef[1] * x[i] + coef[2] * z[i])
    return yhat, nloc


def nearest_train_dist(dist, train):
    d = dist[:, train]
    if d.size == 0:
        return np.full(N, 99, dtype=np.int16)
    return d.min(axis=1)


def gaussian_cmi(rho: float) -> float:
    rho = float(np.clip(rho, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - rho * rho))


def pair_corr(dist, resid, hop, mask=None):
    ii, jj = np.where(np.triu(dist == hop, 1))
    if mask is not None:
        keep = mask[ii] & mask[jj]
        ii, jj = ii[keep], jj[keep]
    if ii.size < 8:
        return 0.0
    a = resid[ii]
    b = resid[jj]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def window_pair_index(dist, node_mask, window_hop=WINDOW_HOP):
    """Hop-pair indices inside each local window. Built once per graph."""
    idx_all = np.where(node_mask)[0]
    pairs = []
    for i in range(N):
        win = idx_all[dist[i, idx_all] <= window_hop]
        row = []
        if win.size >= 8:
            sub = dist[np.ix_(win, win)]
            for h in range(1, HOP_MAX + 1):
                ii, jj = np.where(np.triu(sub == h, 1))
                row.append((win[ii], win[jj]))
        else:
            for _ in range(HOP_MAX):
                row.append((np.zeros(0, dtype=int), np.zeros(0, dtype=int)))
        pairs.append(row)
    return pairs


def local_residual_cmi(dist, resid, node_mask, window_hop=WINDOW_HOP, pairs=None):
    if pairs is None:
        pairs = window_pair_index(dist, node_mask, window_hop)
    cmi = np.zeros((N, HOP_MAX))
    for i in range(N):
        for h in range(1, HOP_MAX + 1):
            ii, jj = pairs[i][h - 1]
            if ii.size < 6:
                continue
            a = resid[ii]
            b = resid[jj]
            if a.std() < 1e-12 or b.std() < 1e-12:
                rho = 0.0
            else:
                rho = float(np.corrcoef(a, b)[0, 1])
            cmi[i, h - 1] = gaussian_cmi(rho)
    return cmi


def radius_from_cmi(cmi_row, thresh):
    r = 0
    while r < HOP_MAX and np.any(cmi_row[r:] > thresh):
        r += 1
    return r


def global_radius(dist, resid, mask, thresh):
    cmi = np.array(
        [gaussian_cmi(pair_corr(dist, resid, h, mask=mask)) for h in range(1, HOP_MAX + 1)]
    )
    return radius_from_cmi(cmi, thresh), cmi


def permutation_threshold(dist, resid, mask, rng, n_perm=4, pairs=None):
    vals = []
    resid_perm = resid.copy()
    idx = np.where(mask)[0]
    if pairs is None:
        pairs = window_pair_index(dist, mask, WINDOW_HOP)
    for _ in range(n_perm):
        resid_perm[idx] = rng.permutation(resid[idx])
        cmi = local_residual_cmi(dist, resid_perm, mask, window_hop=WINDOW_HOP, pairs=pairs)
        vals.append(cmi.ravel())
    vals = np.concatenate(vals)
    return float(max(np.quantile(vals, 0.95), 1e-4))


def crossfit_residuals(x, z, y, folds):
    """Cross-fitted residuals used only to read the dependence radius.

    The scored predictor is still the fixed local linear head fit on the
    held-in training nodes. Radius estimation uses labels, as residual-range
    buffers already do, and does not refit that scored head.
    """
    resid = np.empty(N, dtype=np.float64)
    Xall = np.column_stack([np.ones(N), x, z, z ** 2])
    for f in range(N_FOLDS):
        tr = folds != f
        te = folds == f
        X = Xall[tr]
        xtx = X.T @ X + np.diag([0.0, HEAD_RIDGE, HEAD_RIDGE, HEAD_RIDGE])
        try:
            coef = np.linalg.solve(xtx, X.T @ y[tr])
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(X, y[tr], rcond=None)[0]
        resid[te] = y[te] - Xall[te] @ coef
    return resid


def score_mask(se, mask):
    n = int(mask.sum())
    if n == 0:
        return {"mse": float("nan"), "n": 0, "coverage": 0.0}
    return {"mse": float(se[mask].mean()), "n": n, "coverage": float(n)}


def protocol_masks(test, nd, r_global, r_adapt, r_oracle):
    masks = {
        "random": test.copy(),
        "neighbor_excl": test & (nd > 1),
        "hblock1": test & (nd > 1),
        "hblock2": test & (nd > 2),
        "fixed1": test & (nd > 1),
        "fixed2": test & (nd > 2),
        "fixed3": test & (nd > 3),
        "global_range": test & (nd > r_global),
        "adaptive": test & (nd > r_adapt),
        "oracle": test & (nd > r_oracle),
    }
    return masks


def evaluate_split(data, train, rng):
    dist, x, z, y = data["dist"], data["x"], data["z"], data["y"]
    long = data["long"]
    test = ~train
    yhat, nloc = fit_fixed_predictor(dist, x, z, y, train)
    se = (y - yhat) ** 2
    nd = nearest_train_dist(dist, train)

    folds = rng.integers(0, N_FOLDS, size=N)
    resid = crossfit_residuals(x, z, y, folds)
    node_mask = np.ones(N, dtype=bool)
    pairs = window_pair_index(dist, node_mask, WINDOW_HOP)
    thresh = permutation_threshold(dist, resid, node_mask, rng, pairs=pairs)
    cmi = local_residual_cmi(dist, resid, node_mask, window_hop=WINDOW_HOP, pairs=pairs)
    r_adapt = np.array([radius_from_cmi(cmi[i], thresh) for i in range(N)], dtype=np.int16)
    r_global, global_cmi = global_radius(dist, resid, node_mask, thresh)
    r_oracle = np.where(long, 2, 1).astype(np.int16)
    if data.get("regime") == "iid":
        r_oracle = np.zeros(N, dtype=np.int16)
    elif data.get("regime") == "homo_short":
        r_oracle = np.ones(N, dtype=np.int16)
    elif data.get("regime") == "homo_long":
        r_oracle = np.full(N, 2, dtype=np.int16)

    masks = protocol_masks(test, nd, r_global, r_adapt, r_oracle)
    n_test = int(test.sum())
    methods = {}
    for name, mask in masks.items():
        item = score_mask(se, mask)
        item["coverage"] = float(item["n"] / n_test) if n_test else 0.0
        if np.any(mask & ~long):
            item["mse_short"] = float(se[mask & ~long].mean())
        if np.any(mask & long):
            item["mse_long"] = float(se[mask & long].mean())
        methods[name] = item

    # Community-block analogue of spatial block masking. This uses a different
    # training set, so it is a blocked baseline, not a re-score of the same fit.
    labels = data["labels"]
    train_b = labels < (N_COMM // 2)
    yhat_b, nloc_b = fit_fixed_predictor(dist, x, z, y, train_b)
    se_b = (y - yhat_b) ** 2
    methods["community_block"] = {
        "mse": float(se_b[~train_b].mean()),
        "n": int((~train_b).sum()),
        "coverage": 1.0,
        "nloc": float(nloc_b[~train_b].mean()),
    }

    rho = {
        f"rho_h{h}": pair_corr(dist, resid, h) for h in range(1, HOP_MAX + 1)
    }
    return {
        "methods": methods,
        "n_test": n_test,
        "n_train": int(train.sum()),
        "nd_mean": float(nd[test].mean()),
        "nloc_test": float(nloc[test].mean()),
        "thresh": thresh,
        "r_global": int(r_global),
        "global_cmi": [float(v) for v in global_cmi],
        "r_adapt_mean": float(r_adapt.mean()),
        "r_adapt_short": float(r_adapt[~long].mean()) if (~long).any() else None,
        "r_adapt_long": float(r_adapt[long].mean()) if long.any() else None,
        "cmi_short": [float(cmi[~long, h].mean()) for h in range(HOP_MAX)] if (~long).any() else None,
        "cmi_long": [float(cmi[long, h].mean()) for h in range(HOP_MAX)] if long.any() else None,
        "rho": rho,
        "se_random": float(se[test].mean()),
    }


def draw_train(rng):
    train = rng.random(N) < TRAIN_FRAC
    if train.sum() < 40:
        train[:40] = True
    if (~train).sum() < 40:
        train[-40:] = False
    return train


def population_risk(regime: str, seed0: int, n_pop: int):
    """Known risks on independent graphs with the same DGP and train fraction."""
    acc = {
        "random": [],
        "neighbor_excl": [],
        "hblock2": [],
        "fixed1": [],
        "fixed2": [],
        "fixed3": [],
        "oracle": [],
        "community_block": [],
        "oracle_n": [],
        "fixed2_n": [],
    }
    rho_h = {1: [], 2: [], 3: []}
    for s in range(n_pop):
        rng = np.random.default_rng(seed0 + s)
        data = make_graph_data(rng, regime)
        data["regime"] = regime
        train = draw_train(rng)
        row = evaluate_split(data, train, rng)
        for key in ("random", "neighbor_excl", "hblock2", "fixed1", "fixed2", "fixed3", "oracle", "community_block"):
            acc[key].append(row["methods"][key]["mse"])
        acc["oracle_n"].append(row["methods"]["oracle"]["n"])
        acc["fixed2_n"].append(row["methods"]["fixed2"]["n"])
        for h in (1, 2, 3):
            rho_h[h].append(row["rho"][f"rho_h{h}"])
    out = {k: float(np.nanmean(v)) for k, v in acc.items()}
    out["n_pop"] = n_pop
    out["rho"] = {f"h{h}": float(np.mean(rho_h[h])) for h in (1, 2, 3)}
    return out


def run_eval_seed(seed: int, regime: str):
    rng = np.random.default_rng(seed)
    data = make_graph_data(rng, regime)
    data["regime"] = regime
    train = draw_train(rng)
    row = evaluate_split(data, train, rng)
    window_same = float(
        np.mean(
            [
                np.mean(data["labels"][data["dist"][i] <= 2] == data["labels"][i])
                for i in range(N)
            ]
        )
    )
    row.update(
        {
            "seed": seed,
            "regime": regime,
            "mean_degree": data["mean_degree"],
            "window_purity": window_same,
        }
    )
    return row


def paired_t(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = d.size
    if n < 2 or np.allclose(np.nanstd(d, ddof=1), 0):
        return float(np.nanmean(d)), float("nan")
    t = float(np.nanmean(d) / (np.nanstd(d, ddof=1) / np.sqrt(n)))
    return float(np.nanmean(d)), t


def summarize(rows, pop):
    methods = list(rows[0]["methods"].keys())
    r_star = pop["oracle"]
    summary = {
        "n_seeds": len(rows),
        "regime": rows[0]["regime"],
        "r_star_oracle": r_star,
        "r_star_random": pop["random"],
        "r_star_block": pop["community_block"],
        "r_star_fixed1": pop["fixed1"],
        "r_star_fixed2": pop["fixed2"],
        "pop": pop,
        "methods": {},
    }
    for m in methods:
        mses = np.array([row["methods"][m]["mse"] for row in rows], dtype=np.float64)
        covs = np.array([row["methods"][m]["coverage"] for row in rows], dtype=np.float64)
        ns = np.array([row["methods"][m]["n"] for row in rows], dtype=np.float64)
        # Optimism: population risk minus held-out MSE. Positive = held-out looks too good.
        opt = r_star - mses
        cal = np.abs(mses - r_star)
        summary["methods"][m] = {
            "mse_mean": float(np.nanmean(mses)),
            "mse_sd": float(np.nanstd(mses, ddof=1)) if len(rows) > 1 else 0.0,
            "coverage_mean": float(np.nanmean(covs)),
            "n_mean": float(np.nanmean(ns)),
            "optimism_mean": float(np.nanmean(opt)),
            "calib_abs_mean": float(np.nanmean(cal)),
        }
        if "mse_short" in rows[0]["methods"][m]:
            summary["methods"][m]["mse_short"] = float(
                np.nanmean([row["methods"][m].get("mse_short", np.nan) for row in rows])
            )
        if "mse_long" in rows[0]["methods"][m]:
            summary["methods"][m]["mse_long"] = float(
                np.nanmean([row["methods"][m].get("mse_long", np.nan) for row in rows])
            )

    adapt_mse = [row["methods"]["adaptive"]["mse"] for row in rows]
    adapt_cal = [abs(row["methods"]["adaptive"]["mse"] - r_star) for row in rows]
    adapt_opt = [r_star - row["methods"]["adaptive"]["mse"] for row in rows]
    for base in ("random", "neighbor_excl", "fixed1", "fixed2", "fixed3", "global_range", "oracle", "community_block"):
        delta, tstat = paired_t(adapt_mse, [row["methods"][base]["mse"] for row in rows])
        summary[f"adaptive_minus_{base}_mse"] = {"delta": delta, "t": tstat}
        delta, tstat = paired_t(adapt_cal, [abs(row["methods"][base]["mse"] - r_star) for row in rows])
        summary[f"adaptive_minus_{base}_calib"] = {"delta": delta, "t": tstat}
        delta, tstat = paired_t(adapt_opt, [r_star - row["methods"][base]["mse"] for row in rows])
        summary[f"adaptive_minus_{base}_opt"] = {"delta": delta, "t": tstat}

    rand_opt = [r_star - row["methods"]["random"]["mse"] for row in rows]
    summary["random_optimism_vs_rstar"] = {
        "mean": float(np.mean(rand_opt)),
        "t": paired_t(rand_opt, np.zeros(len(rows)))[1],
    }
    summary["r_adapt_mean"] = float(np.mean([row["r_adapt_mean"] for row in rows]))
    short_vals = [row["r_adapt_short"] for row in rows if row["r_adapt_short"] is not None]
    long_vals = [row["r_adapt_long"] for row in rows if row["r_adapt_long"] is not None]
    summary["r_adapt_short"] = float(np.mean(short_vals)) if short_vals else None
    summary["r_adapt_long"] = float(np.mean(long_vals)) if long_vals else None
    summary["r_global_mean"] = float(np.mean([row["r_global"] for row in rows]))
    summary["mean_degree"] = float(np.mean([row["mean_degree"] for row in rows]))
    summary["window_purity"] = float(np.mean([row["window_purity"] for row in rows]))
    summary["nloc_test"] = float(np.mean([row["nloc_test"] for row in rows]))
    summary["nd_mean"] = float(np.mean([row["nd_mean"] for row in rows]))
    return summary


def write_markdown(path: Path, summaries, elapsed):
    lines = [
        "# Idea 42 evaluation-radius summary",
        "",
        f"CPU seconds: {elapsed:.1f}",
        "",
        "R* is the oracle-radius held-out MSE of the same fixed local linear head on independent graphs.",
        "Optimism = R* − held-out MSE. Positive means the held-out score is too optimistic.",
        "",
    ]
    for summary in summaries:
        lines.append(f"## regime `{summary['regime']}` ({summary['n_seeds']} seeds)")
        lines.append("")
        lines.append(
            f"mean degree {summary['mean_degree']:.2f}, "
            f"hop-2 window purity {summary['window_purity']:.3f}, "
            f"adaptive radius mean {summary['r_adapt_mean']:.2f}, "
            f"global radius mean {summary['r_global_mean']:.2f}, "
            f"R* oracle {summary['r_star_oracle']:.3f}, "
            f"R*_random {summary['r_star_random']:.3f}, "
            f"R*_block {summary['r_star_block']:.3f}"
        )
        lines.append("")
        lines.append("| method | held-out MSE | coverage | n | optimism vs R* | abs calib |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, m in summary["methods"].items():
            lines.append(
                f"| {name} | {m['mse_mean']:.3f} ± {m['mse_sd']:.3f} | "
                f"{m['coverage_mean']:.3f} | {m['n_mean']:.1f} | "
                f"{m['optimism_mean']:+.3f} | {m['calib_abs_mean']:.3f} |"
            )
        lines.append("")
        for key in (
            "adaptive_minus_random_mse",
            "adaptive_minus_fixed1_mse",
            "adaptive_minus_fixed2_mse",
            "adaptive_minus_global_range_mse",
            "adaptive_minus_random_calib",
            "adaptive_minus_fixed1_calib",
            "adaptive_minus_fixed2_calib",
            "adaptive_minus_global_range_calib",
        ):
            item = summary[key]
            lines.append(f"- {key}: delta {item['delta']:+.3f}, t {item['t']:.2f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=42100)
    parser.add_argument("--pop", type=int, default=N_POP)
    parser.add_argument("--pop-seed0", type=int, default=88000)
    parser.add_argument("--regimes", default="hetero,homo_short,homo_long,iid")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    all_rows = []
    summaries = []
    pops = {}
    for regime in [r.strip() for r in args.regimes.split(",") if r.strip()]:
        print(f"population risk `{regime}` ({args.pop} graphs)", flush=True)
        pop_offset = {"hetero": 0, "homo_short": 1000, "homo_long": 2000, "iid": 3000}[regime]
        pop = population_risk(regime, args.pop_seed0 + pop_offset, args.pop)
        pops[regime] = pop
        print(
            f"  R*_oracle {pop['oracle']:.3f}  R*_random {pop['random']:.3f}  "
            f"R*_block {pop['community_block']:.3f}  rho {pop['rho']}",
            flush=True,
        )
        rows = []
        for s in range(args.seeds):
            row = run_eval_seed(args.seed0 + s, regime)
            rows.append(row)
            m = row["methods"]
            print(
                f"{regime} seed {row['seed']} "
                f"rand {m['random']['mse']:.3f} "
                f"nb {m['neighbor_excl']['mse']:.3f} "
                f"fix2 {m['fixed2']['mse']:.3f} "
                f"glob {m['global_range']['mse']:.3f} "
                f"adap {m['adaptive']['mse']:.3f} "
                f"covA {m['adaptive']['coverage']:.2f} "
                f"rA {row['r_adapt_mean']:.2f} rG {row['r_global']}",
                flush=True,
            )
        summaries.append(summarize(rows, pop))
        all_rows.extend(rows)
    elapsed = time.time() - t0
    payload = {"elapsed_sec": elapsed, "summaries": summaries, "pops": pops, "runs": all_rows}
    (args.out / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(args.out / "summary.md", summaries, elapsed)
    print(f"elapsed {elapsed:.1f}s")
    print((args.out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
