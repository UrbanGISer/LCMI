#!/usr/bin/env python3
"""Idea 77: automated selection of local specifications for interpretation.

Non-spatial block graph. Each node has a local linear head. A specification
is a neighborhood size, a conditioning set, and a ridge penalty.

The automatic selector is trained on simulated graphs, where the true local
slope is known, and then applied to held-out graphs using only meta-features.
It is compared with a fixed linear head and with selection by held-out
prediction error. An oracle that sees the true slope is an upper bound, not
a method.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


K_GRID = (12, 24, 48, 96, 192)
FORMS = ("marginal", "linear", "quad")
RIDGES = (0.05, 2.0)
FIXED_SPEC = ("linear", 48, 0.05)

REGIMES = (
    "aligned",
    "flip",
    "confound_weak",
    "confound_strong",
    "quad",
    "smooth",
)


def spec_key(form: str, k: int, ridge: float) -> str:
    return f"{form}|k={k}|lam={ridge:g}"


def all_specs() -> list[tuple[str, int, float]]:
    return [(form, k, ridge) for form in FORMS for k in K_GRID for ridge in RIDGES]


def build_sbm(rng: np.random.Generator, n_comm: int, n_per: int, p_in: float, p_out: float, ring: bool):
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    # Dense blocks via vectorized sampling. Ring graphs keep adjacent
    # communities more connected so a smooth coefficient field is visible
    # in graph distance.
    adj = [[] for _ in range(n)]
    for c in range(n_comm):
        nodes = np.flatnonzero(comm == c)
        for i_idx, i in enumerate(nodes):
            for j in nodes[i_idx + 1 :]:
                if rng.random() < p_in:
                    adj[i].append(int(j))
                    adj[j].append(int(i))
        for d in range(c + 1, n_comm):
            if ring:
                dist = min(d - c, n_comm - (d - c))
                p = p_out * (3.0 if dist == 1 else 0.35)
            else:
                p = p_out
            other = np.flatnonzero(comm == d)
            # Sample a fixed expected number of cross edges, then place them.
            n_cross = rng.binomial(len(nodes) * len(other), min(p, 1.0))
            if n_cross == 0:
                continue
            ii = rng.choice(nodes, size=n_cross, replace=True)
            jj = rng.choice(other, size=n_cross, replace=True)
            for a, b in zip(ii, jj):
                if a == b:
                    continue
                adj[int(a)].append(int(b))
                adj[int(b)].append(int(a))
    # Drop duplicate neighbors created by the cross-edge sampler.
    adj = [np.unique(np.asarray(nb, dtype=np.int32)) for nb in adj]
    # Ensure no isolated node: attach it to a same-community neighbor.
    for i in range(n):
        if adj[i].size == 0:
            mates = np.flatnonzero(comm == comm[i])
            mates = mates[mates != i]
            j = int(rng.choice(mates))
            adj[i] = np.array([j], dtype=np.int32)
            adj[j] = np.unique(np.append(adj[j], i)).astype(np.int32)
    return adj, comm


def all_pairs_distance(adj: list[np.ndarray]) -> np.ndarray:
    n = len(adj)
    dist = np.full((n, n), 10**6, dtype=np.int32)
    for s in range(n):
        dist[s, s] = 0
        frontier = [s]
        head = 0
        while head < len(frontier):
            u = frontier[head]
            head += 1
            du = dist[s, u]
            for v in adj[u]:
                if dist[s, v] > du + 1:
                    dist[s, v] = du + 1
                    frontier.append(int(v))
    return dist


def neighbor_order(dist: np.ndarray, fit_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For every node, fit-set nodes ordered by graph distance, then a seeded tie break."""
    n = dist.shape[0]
    tie = rng.random((n, fit_idx.size))
    # distance primary, tie secondary
    keys = dist[:, fit_idx].astype(np.float64) + tie * 1e-3
    order = np.argsort(keys, axis=1)
    return fit_idx[order]


def make_data(rng: np.random.Generator, regime: str, n_comm: int, n_per: int):
    ring = regime == "smooth"
    # Dense communities: a small graph neighborhood stays inside one block,
    # so the local linear head can recover the block slope. A large
    # neighborhood crosses blocks and mixes slopes.
    p_in = 0.72
    p_out = 0.006 if not ring else 0.012
    adj, comm = build_sbm(rng, n_comm, n_per, p_in, p_out, ring=ring)
    n = comm.size
    z = rng.normal(size=n)
    noise_x = rng.normal(size=n)
    if regime in ("confound_weak", "confound_strong", "quad"):
        # Moderate correlation: the partial slope stays estimable, and
        # omitting z still shifts the coefficient of x.
        x = 0.62 * z + 0.78 * noise_x
    else:
        x = noise_x
    beta = np.zeros(n)
    if regime == "aligned":
        beta[:] = 1.2
    elif regime == "flip":
        beta[:] = np.where(comm % 2 == 0, 1.4, -1.4)
    elif regime == "smooth":
        beta_c = 1.3 * np.cos(2.0 * np.pi * np.arange(n_comm) / n_comm)
        beta[:] = beta_c[comm]
    elif regime in ("confound_weak", "confound_strong", "quad"):
        beta[:] = np.where(comm % 2 == 0, 1.3, -1.3)
    else:
        raise ValueError(regime)

    eps = rng.normal(scale=0.7, size=n)
    if regime == "confound_weak":
        # z shifts the slope of x, but x already proxies z, so the
        # prediction gain from conditioning can be small.
        y = beta * x + 0.85 * z + eps
    elif regime == "confound_strong":
        y = beta * x + 1.80 * z + eps
    elif regime == "quad":
        y = beta * x + 1.35 * (z**2 - 1.0) + eps
    else:
        y = beta * x + 0.45 * z + eps
    return {
        "adj": adj,
        "comm": comm,
        "x": x,
        "z": z,
        "y": y,
        "beta": beta,
        "regime": regime,
    }


def design_matrix(form: str, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    ones = np.ones((x.size, 1))
    if form == "marginal":
        return np.column_stack([ones, x])
    if form == "linear":
        return np.column_stack([ones, x, z])
    if form == "quad":
        return np.column_stack([ones, x, z, z**2])
    raise ValueError(form)


def fit_local(
    form: str,
    k: int,
    ridge: float,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    order: np.ndarray,
    query_idx: np.ndarray,
):
    """Return driver slope, prediction, and a slope-variance estimate at query nodes."""
    k_use = min(k, order.shape[1])
    slopes = np.empty(query_idx.size)
    preds = np.empty(query_idx.size)
    slope_var = np.empty(query_idx.size)
    # Column of the driver x is always index 1.
    driver_col = 1
    for t, i in enumerate(query_idx):
        nb = order[i, :k_use]
        # A fit node that is its own nearest fit neighbor would leak its label
        # into its own prediction. Drop self from the neighborhood.
        nb = nb[nb != i]
        if nb.size < 6:
            nb = order[i, : max(k_use, 8)]
            nb = nb[nb != i]
        Xi = design_matrix(form, x[nb], z[nb])
        yi = y[nb]
        p = Xi.shape[1]
        xtx = Xi.T @ Xi
        pen = np.eye(p) * ridge
        pen[0, 0] = 0.0
        try:
            beta = np.linalg.solve(xtx + pen + 1e-8 * np.eye(p), Xi.T @ yi)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(Xi, yi, rcond=None)[0]
        resid = yi - Xi @ beta
        dof = max(nb.size - p, 1)
        sigma2 = float(resid @ resid) / dof
        try:
            cov = sigma2 * np.linalg.inv(xtx + pen + 1e-8 * np.eye(p))
            slope_var[t] = max(float(cov[driver_col, driver_col]), 1e-8)
        except np.linalg.LinAlgError:
            slope_var[t] = 1e3
        slopes[t] = float(beta[driver_col])
        xi = design_matrix(form, x[i : i + 1], z[i : i + 1])
        preds[t] = float(np.asarray(xi @ beta).reshape(-1)[0])
    return slopes, preds, slope_var


def evaluate_specs(data, fit_idx, query_sets, rng):
    dist = all_pairs_distance(data["adj"])
    order = neighbor_order(dist, fit_idx, rng)
    specs = all_specs()
    out = {}
    for form, k, ridge in specs:
        record = {}
        for name, idx in query_sets.items():
            slopes, preds, slope_var = fit_local(
                form, k, ridge, data["x"], data["z"], data["y"], order, idx
            )
            record[name] = {
                "slopes": slopes,
                "preds": preds,
                "slope_var": slope_var,
                "pred_mse": float(np.mean((preds - data["y"][idx]) ** 2)),
                "slope_rmse": float(np.sqrt(np.mean((slopes - data["beta"][idx]) ** 2))),
                "sign_acc": float(np.mean(np.sign(slopes) == np.sign(data["beta"][idx]))),
            }
        out[spec_key(form, k, ridge)] = record
    return out, dist


def meta_features(data, fit_idx, select_idx, spec_table) -> np.ndarray:
    x, z, y = data["x"], data["z"], data["y"]
    # Features use fit and select labels only. True slopes are not used.
    xf, zf, yf = x[fit_idx], z[fit_idx], y[fit_idx]
    def corr(a, b):
        if a.std() < 1e-8 or b.std() < 1e-8:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    # Global partial slope of x after linear z, and after quadratic z.
    def partial_slope(cols):
        X = np.column_stack([np.ones(fit_idx.size), *cols])
        beta = np.linalg.lstsq(X, yf, rcond=None)[0]
        resid = yf - X @ beta
        return float(beta[1]), float(np.mean(resid**2))

    slope_lin, mse_lin = partial_slope([xf, zf])
    slope_quad, mse_quad = partial_slope([xf, zf, zf**2])
    slope_marg, mse_marg = partial_slope([xf])

    k_small, k_mid, k_large = K_GRID[0], K_GRID[2], K_GRID[-1]
    small = spec_table[spec_key("linear", k_small, 0.05)]["select"]["slopes"]
    large = spec_table[spec_key("linear", k_large, 0.05)]["select"]["slopes"]
    marg_small = spec_table[spec_key("marginal", k_mid, 0.05)]["select"]["slopes"]
    lin_small = spec_table[spec_key("linear", k_mid, 0.05)]["select"]["slopes"]
    quad_small = spec_table[spec_key("quad", k_mid, 0.05)]["select"]["slopes"]

    pred_small = spec_table[spec_key("linear", k_small, 0.05)]["select"]["pred_mse"]
    pred_large = spec_table[spec_key("linear", k_large, 0.05)]["select"]["pred_mse"]
    pred_marg = spec_table[spec_key("marginal", k_mid, 0.05)]["select"]["pred_mse"]
    pred_lin = spec_table[spec_key("linear", k_mid, 0.05)]["select"]["pred_mse"]
    pred_quad = spec_table[spec_key("quad", k_mid, 0.05)]["select"]["pred_mse"]

    feats = np.array(
        [
            corr(xf, zf),
            corr(xf, yf),
            corr(zf, yf),
            corr(zf**2, yf),
            slope_marg,
            slope_lin,
            slope_quad,
            mse_marg,
            mse_lin,
            mse_quad,
            mse_marg - mse_lin,
            mse_lin - mse_quad,
            float(np.std(small)),
            float(np.std(large)),
            float(np.mean(np.abs(small - large))),
            float(np.mean(np.sign(small) != np.sign(large))),
            float(np.mean(np.abs(marg_small - lin_small))),
            float(np.mean(np.abs(lin_small - quad_small))),
            pred_small,
            pred_large,
            pred_small - pred_large,
            pred_marg - pred_lin,
            pred_lin - pred_quad,
            float(np.mean(y[select_idx] ** 2)),
            float(len(fit_idx)),
        ],
        dtype=float,
    )
    return feats


def split_indices(n: int, rng: np.random.Generator):
    """Development nodes fit every local head. Select nodes choose the spec.
    Outer nodes are scored only after the spec is frozen.
    """
    idx = rng.permutation(n)
    n_outer = int(round(0.30 * n))
    outer_idx = np.sort(idx[:n_outer])
    dev_idx = np.sort(idx[n_outer:])
    n_sel = int(round(0.40 * dev_idx.size))
    # Select nodes are a subset of development nodes. Their labels are not
    # used when predicting themselves, and outer labels are never used.
    select_idx = np.sort(dev_idx[:n_sel])
    return dev_idx, select_idx, outer_idx


def run_graph(seed: int, regime: str, n_comm: int, n_per: int, shuffle_y: bool = False):
    rng = np.random.default_rng(seed)
    data = make_data(rng, regime, n_comm, n_per)
    if shuffle_y:
        data["y"] = rng.permutation(data["y"])
        data["beta"] = np.zeros_like(data["beta"])
    n = data["y"].size
    fit_idx, select_idx, eval_idx = split_indices(n, rng)
    spec_table, _ = evaluate_specs(
        data,
        fit_idx,
        {"select": select_idx, "eval": eval_idx},
        rng,
    )
    feats = meta_features(data, fit_idx, select_idx, spec_table)
    # Prediction selector: lowest select-set prediction MSE. Tie: smaller k, then name.
    def pred_score(key):
        form, k, ridge = parse_key(key)
        return (spec_table[key]["select"]["pred_mse"], k, key)

    pred_choice = min(spec_table, key=pred_score)

    # Plug-in slope selector: estimated slope MSE = bias proxy^2 + variance.
    # Bias proxy is the change in the select-set slope when k is doubled,
    # matched on form and ridge. This uses no true slope.
    plugin_scores = {}
    for form, k, ridge in all_specs():
        key = spec_key(form, k, ridge)
        slopes = spec_table[key]["select"]["slopes"]
        var = float(np.mean(spec_table[key]["select"]["slope_var"]))
        k_max = max(K_GRID)
        k2 = min(k_max, k * 2) if k < k_max else k_max
        # If already at the largest k, compare with half k as the less-smoothed fit.
        if k < k_max:
            other = spec_table[spec_key(form, k2, ridge)]["select"]["slopes"]
        else:
            other = spec_table[spec_key(form, k // 2, ridge)]["select"]["slopes"]
        bias2 = float(np.mean((slopes - other) ** 2))
        plugin_scores[key] = bias2 + var
    plugin_choice = min(plugin_scores, key=plugin_scores.get)

    oracle_choice = min(spec_table, key=lambda key: spec_table[key]["eval"]["slope_rmse"])
    fixed_key = spec_key(*FIXED_SPEC)

    def pack(key):
        ev = spec_table[key]["eval"]
        return {
            "spec": key,
            "slope_rmse": ev["slope_rmse"],
            "sign_acc": ev["sign_acc"],
            "pred_mse": ev["pred_mse"],
        }

    return {
        "seed": seed,
        "regime": regime,
        "shuffle_y": shuffle_y,
        "features": feats,
        "pred_choice": pred_choice,
        "plugin_choice": plugin_choice,
        "oracle_choice": oracle_choice,
        "fixed": pack(fixed_key),
        "pred": pack(pred_choice),
        "plugin": pack(plugin_choice),
        "oracle": pack(oracle_choice),
        "eval_slope_rmse": {key: spec_table[key]["eval"]["slope_rmse"] for key in spec_table},
        "eval_sign_acc": {key: spec_table[key]["eval"]["sign_acc"] for key in spec_table},
        "eval_pred_mse": {key: spec_table[key]["eval"]["pred_mse"] for key in spec_table},
        "select_pred_mse": {key: spec_table[key]["select"]["pred_mse"] for key in spec_table},
    }


def parse_key(key: str):
    form, k_part, lam_part = key.split("|")
    k = int(k_part.split("=")[1])
    ridge = float(lam_part.split("=")[1])
    return form, k, ridge


def fit_meta_selector(train_rows: list[dict]):
    """Ridge regression from meta-features to each spec's slope RMSE. Pick argmin."""
    X = np.stack([row["features"] for row in train_rows])
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Xs = (X - mu) / sd
    Xs = np.column_stack([np.ones(len(train_rows)), Xs])
    keys = list(train_rows[0]["eval_slope_rmse"])
    Y = np.stack([[row["eval_slope_rmse"][k] for k in keys] for row in train_rows])
    # Ridge, intercept unpenalized.
    p = Xs.shape[1]
    pen = np.eye(p) * 1.0
    pen[0, 0] = 0.0
    W = np.linalg.solve(Xs.T @ Xs + pen, Xs.T @ Y)
    # Best single spec on the meta-training graphs.
    mean_rmse = Y.mean(axis=0)
    best_fixed = keys[int(np.argmin(mean_rmse))]
    return {"mu": mu, "sd": sd, "W": W, "keys": keys, "best_fixed": best_fixed}


def apply_meta(model, features: np.ndarray) -> str:
    xs = (features - model["mu"]) / model["sd"]
    xs = np.concatenate([[1.0], xs])
    pred = xs @ model["W"]
    return model["keys"][int(np.argmin(pred))]


def mean_sd(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size > 1 else 0.0)


def paired_t(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.size < 2 or d.std(ddof=1) < 1e-12:
        return 0.0
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(d.size)))


def summarize_method(rows, field):
    rmse = [row[field]["slope_rmse"] for row in rows]
    sign = [row[field]["sign_acc"] for row in rows]
    pred = [row[field]["pred_mse"] for row in rows]
    m, s = mean_sd(rmse)
    sm, ss = mean_sd(sign)
    pm, ps = mean_sd(pred)
    return {
        "slope_rmse_mean": m,
        "slope_rmse_sd": s,
        "sign_acc_mean": sm,
        "sign_acc_sd": ss,
        "pred_mse_mean": pm,
        "pred_mse_sd": ps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--meta-per-regime", type=int, default=6)
    parser.add_argument("--communities", type=int, default=12)
    parser.add_argument("--per-community", type=int, default=48)
    parser.add_argument("--out", type=str, default="results")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_rows = []
    # Meta-training graphs use seeds disjoint from the test seeds.
    for r_i, regime in enumerate(REGIMES):
        for j in range(args.meta_per_regime):
            seed = 10_000 + r_i * 100 + j
            meta_rows.append(
                run_graph(seed, regime, args.communities, args.per_community)
            )
            print(f"meta {regime} seed={seed}", flush=True)
    model = fit_meta_selector(meta_rows)

    # Shifted meta model: trained without the smooth regime, tested on smooth.
    meta_no_smooth = [row for row in meta_rows if row["regime"] != "smooth"]
    model_shift = fit_meta_selector(meta_no_smooth)

    test_rows = []
    for r_i, regime in enumerate(REGIMES):
        for s in range(args.seeds):
            seed = 20_000 + r_i * 100 + s
            row = run_graph(seed, regime, args.communities, args.per_community)
            choice = apply_meta(model, row["features"])
            row["meta_choice"] = choice
            row["meta"] = {
                "spec": choice,
                "slope_rmse": row["eval_slope_rmse"][choice],
                "sign_acc": row["eval_sign_acc"][choice],
                "pred_mse": row["eval_pred_mse"][choice],
            }
            shift_choice = apply_meta(model_shift, row["features"])
            row["meta_shift_choice"] = shift_choice
            row["meta_shift"] = {
                "spec": shift_choice,
                "slope_rmse": row["eval_slope_rmse"][shift_choice],
                "sign_acc": row["eval_sign_acc"][shift_choice],
                "pred_mse": row["eval_pred_mse"][shift_choice],
            }
            best_key = model["best_fixed"]
            row["best_fixed"] = {
                "spec": best_key,
                "slope_rmse": row["eval_slope_rmse"][best_key],
                "sign_acc": row["eval_sign_acc"][best_key],
                "pred_mse": row["eval_pred_mse"][best_key],
            }
            test_rows.append(row)
            print(
                f"test {regime} seed={seed} meta={choice} pred={row['pred_choice']} "
                f"rmse meta={row['meta']['slope_rmse']:.3f} pred={row['pred']['slope_rmse']:.3f} "
                f"fixed={row['fixed']['slope_rmse']:.3f}",
                flush=True,
            )

    shuffle_rows = []
    for s in range(args.seeds):
        seed = 30_000 + s
        row = run_graph(seed, "flip", args.communities, args.per_community, shuffle_y=True)
        choice = apply_meta(model, row["features"])
        row["meta"] = {
            "spec": choice,
            "slope_rmse": row["eval_slope_rmse"][choice],
            "sign_acc": row["eval_sign_acc"][choice],
            "pred_mse": row["eval_pred_mse"][choice],
        }
        row["best_fixed"] = {
            "spec": model["best_fixed"],
            "slope_rmse": row["eval_slope_rmse"][model["best_fixed"]],
            "sign_acc": row["eval_sign_acc"][model["best_fixed"]],
            "pred_mse": row["eval_pred_mse"][model["best_fixed"]],
        }
        shuffle_rows.append(row)
        print(f"shuffle seed={seed}", flush=True)

    elapsed = time.perf_counter() - t0

    summary = {
        "elapsed_sec": elapsed,
        "seeds": args.seeds,
        "meta_graphs": len(meta_rows),
        "n_nodes": args.communities * args.per_community,
        "best_fixed_spec": model["best_fixed"],
        "regimes": {},
        "shuffle": {},
    }
    methods = ("fixed", "pred", "plugin", "meta", "meta_shift", "best_fixed", "oracle")
    for regime in REGIMES:
        rows = [row for row in test_rows if row["regime"] == regime]
        block = {m: summarize_method(rows, m) for m in methods}
        block["paired"] = {
            "meta_minus_fixed": mean_sd(
                [r["meta"]["slope_rmse"] - r["fixed"]["slope_rmse"] for r in rows]
            )[0],
            "meta_minus_fixed_t": paired_t(
                [r["meta"]["slope_rmse"] for r in rows],
                [r["fixed"]["slope_rmse"] for r in rows],
            ),
            "meta_minus_pred": mean_sd(
                [r["meta"]["slope_rmse"] - r["pred"]["slope_rmse"] for r in rows]
            )[0],
            "meta_minus_pred_t": paired_t(
                [r["meta"]["slope_rmse"] for r in rows],
                [r["pred"]["slope_rmse"] for r in rows],
            ),
            "pred_minus_fixed": mean_sd(
                [r["pred"]["slope_rmse"] - r["fixed"]["slope_rmse"] for r in rows]
            )[0],
            "pred_minus_fixed_t": paired_t(
                [r["pred"]["slope_rmse"] for r in rows],
                [r["fixed"]["slope_rmse"] for r in rows],
            ),
            "meta_minus_plugin": mean_sd(
                [r["meta"]["slope_rmse"] - r["plugin"]["slope_rmse"] for r in rows]
            )[0],
            "meta_minus_best_fixed": mean_sd(
                [r["meta"]["slope_rmse"] - r["best_fixed"]["slope_rmse"] for r in rows]
            )[0],
            "meta_minus_best_fixed_t": paired_t(
                [r["meta"]["slope_rmse"] for r in rows],
                [r["best_fixed"]["slope_rmse"] for r in rows],
            ),
        }
        block["choices"] = {
            "pred": [r["pred_choice"] for r in rows],
            "meta": [r["meta_choice"] for r in rows],
            "plugin": [r["plugin_choice"] for r in rows],
            "oracle": [r["oracle_choice"] for r in rows],
        }
        summary["regimes"][regime] = block

    # Pooled across regimes.
    pooled = {}
    for m in methods:
        pooled[m] = summarize_method(test_rows, m)
    pooled["paired"] = {
        "meta_minus_fixed": mean_sd(
            [r["meta"]["slope_rmse"] - r["fixed"]["slope_rmse"] for r in test_rows]
        )[0],
        "meta_minus_fixed_t": paired_t(
            [r["meta"]["slope_rmse"] for r in test_rows],
            [r["fixed"]["slope_rmse"] for r in test_rows],
        ),
        "meta_minus_pred": mean_sd(
            [r["meta"]["slope_rmse"] - r["pred"]["slope_rmse"] for r in test_rows]
        )[0],
        "meta_minus_pred_t": paired_t(
            [r["meta"]["slope_rmse"] for r in test_rows],
            [r["pred"]["slope_rmse"] for r in test_rows],
        ),
        "pred_minus_fixed": mean_sd(
            [r["pred"]["slope_rmse"] - r["fixed"]["slope_rmse"] for r in test_rows]
        )[0],
        "meta_minus_plugin": mean_sd(
            [r["meta"]["slope_rmse"] - r["plugin"]["slope_rmse"] for r in test_rows]
        )[0],
        "meta_minus_best_fixed": mean_sd(
            [r["meta"]["slope_rmse"] - r["best_fixed"]["slope_rmse"] for r in test_rows]
        )[0],
        "meta_minus_best_fixed_t": paired_t(
            [r["meta"]["slope_rmse"] for r in test_rows],
            [r["best_fixed"]["slope_rmse"] for r in test_rows],
        ),
        "oracle": summarize_method(test_rows, "oracle")["slope_rmse_mean"],
    }
    summary["pooled"] = pooled
    summary["shuffle"] = {m: summarize_method(shuffle_rows, m) for m in ("fixed", "pred", "plugin", "meta", "best_fixed")}

    # JSON cannot store numpy floats from features; drop bulky maps.
    slim_rows = []
    for row in test_rows + shuffle_rows:
        slim_rows.append(
            {
                "seed": row["seed"],
                "regime": row["regime"],
                "shuffle_y": row["shuffle_y"],
                "pred_choice": row["pred_choice"],
                "plugin_choice": row["plugin_choice"],
                "oracle_choice": row["oracle_choice"],
                "meta_choice": row.get("meta_choice", row["meta"]["spec"]),
                "fixed": row["fixed"],
                "pred": row["pred"],
                "plugin": row["plugin"],
                "oracle": row["oracle"],
                "meta": row["meta"],
                "best_fixed": row["best_fixed"],
            }
        )
    (out_dir / "runs.json").write_text(json.dumps({"summary": summary, "rows": slim_rows}, indent=2))
    write_summary_md(out_dir / "summary.md", summary)
    print(f"elapsed {elapsed:.1f}s", flush=True)
    print(json.dumps(summary["pooled"], indent=2))


def fmt(block, key):
    return f"{block[key + '_mean']:.3f} ± {block[key + '_sd']:.3f}"


def write_summary_md(path: Path, summary: dict):
    lines = []
    lines.append("# Idea 77 experiment summary")
    lines.append("")
    lines.append(
        f"seeds={summary['seeds']}, meta graphs={summary['meta_graphs']}, "
        f"nodes={summary['n_nodes']}, elapsed={summary['elapsed_sec']:.1f}s"
    )
    lines.append(f"best fixed spec on meta-training graphs: `{summary['best_fixed_spec']}`")
    lines.append("")
    lines.append("## Pooled slope RMSE")
    lines.append("")
    lines.append("| method | slope RMSE | sign accuracy | pred MSE |")
    lines.append("|---|---:|---:|---:|")
    for m in ("fixed", "pred", "plugin", "meta", "best_fixed", "oracle"):
        b = summary["pooled"][m]
        lines.append(
            f"| {m} | {b['slope_rmse_mean']:.3f} ± {b['slope_rmse_sd']:.3f} | "
            f"{b['sign_acc_mean']:.3f} ± {b['sign_acc_sd']:.3f} | "
            f"{b['pred_mse_mean']:.3f} ± {b['pred_mse_sd']:.3f} |"
        )
    p = summary["pooled"]["paired"]
    lines.append("")
    lines.append(
        f"meta − fixed = {p['meta_minus_fixed']:+.3f} (t={p['meta_minus_fixed_t']:.2f}); "
        f"meta − pred = {p['meta_minus_pred']:+.3f} (t={p['meta_minus_pred_t']:.2f}); "
        f"meta − best_fixed = {p['meta_minus_best_fixed']:+.3f} (t={p['meta_minus_best_fixed_t']:.2f})"
    )
    lines.append("")
    for regime, block in summary["regimes"].items():
        lines.append(f"## {regime}")
        lines.append("")
        lines.append("| method | slope RMSE | sign accuracy | pred MSE |")
        lines.append("|---|---:|---:|---:|")
        for m in ("fixed", "pred", "plugin", "meta", "meta_shift", "best_fixed", "oracle"):
            b = block[m]
            lines.append(
                f"| {m} | {b['slope_rmse_mean']:.3f} ± {b['slope_rmse_sd']:.3f} | "
                f"{b['sign_acc_mean']:.3f} ± {b['sign_acc_sd']:.3f} | "
                f"{b['pred_mse_mean']:.3f} ± {b['pred_mse_sd']:.3f} |"
            )
        pr = block["paired"]
        lines.append("")
        lines.append(
            f"meta − fixed = {pr['meta_minus_fixed']:+.3f} (t={pr['meta_minus_fixed_t']:.2f}); "
            f"meta − pred = {pr['meta_minus_pred']:+.3f} (t={pr['meta_minus_pred_t']:.2f}); "
            f"pred − fixed = {pr['pred_minus_fixed']:+.3f} (t={pr['pred_minus_fixed_t']:.2f})"
        )
        lines.append("")
        lines.append("pred choices: " + ", ".join(block["choices"]["pred"]))
        lines.append("")
        lines.append("meta choices: " + ", ".join(block["choices"]["meta"]))
        lines.append("")
    lines.append("## Shuffled y on flip graphs")
    lines.append("")
    for m, b in summary["shuffle"].items():
        lines.append(
            f"- {m}: slope RMSE {b['slope_rmse_mean']:.3f} ± {b['slope_rmse_sd']:.3f}, "
            f"pred MSE {b['pred_mse_mean']:.3f}"
        )
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
