#!/usr/bin/env python3
"""Idea 29: internal statistical diagnostics for continue/stop aggregation.

Non-spatial stochastic block graphs. No coordinates.
CPU, numpy/scipy only.

After hop k, a linear head is fit on the current representation. Internal
diagnostics then decide whether that node should aggregate one more hop:
representation change, neighborhood disagreement, residual uncertainty,
local design condition, and leftover local CMI of the next message.

The diagnostic is compared with validation-selected fixed-depth aggregation,
global validation stopping, and two residual stopping rules.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy import stats


MAX_HOP = 4
WINDOW = 28
MIN_TRAIN = 12
RIDGE_GRID = (0.3, 1.0, 3.0, 10.0)
LOCAL_RIDGE = 3.0
KINDS = ("clean", "noisy", "smooth")


def sbm_graph(rng, n_comm=8, n_per=48, p_in=0.22, p_out=0.004):
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    same = comm[:, None] == comm[None, :]
    rnd = rng.random((n, n))
    upper = np.triu(rnd < np.where(same, p_in, p_out), 1)
    adj_mat = upper.astype(np.float64)
    adj_mat = adj_mat + adj_mat.T
    deg = adj_mat.sum(1)
    for i in np.flatnonzero(deg == 0):
        mates = np.flatnonzero(comm == comm[i])
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj_mat[i, j] = adj_mat[j, i] = 1.0
    return adj_mat, comm


def row_normalize(adj_mat):
    a = adj_mat.copy()
    np.fill_diagonal(a, 1.0)
    deg = a.sum(1, keepdims=True)
    deg[deg == 0] = 1.0
    return a / deg


def bfs_order(adj, start):
    n = len(adj)
    dist = np.full(n, n + 1, dtype=int)
    dist[start] = 0
    q = deque([start])
    order = [start]
    while q:
        i = q.popleft()
        for j in adj[i]:
            if dist[j] > dist[i] + 1:
                dist[j] = dist[i] + 1
                q.append(j)
                order.append(j)
    return np.asarray(order, dtype=int), dist


def make_windows(adj, train_mask):
    n = len(adj)
    windows = []
    for i in range(n):
        order, dist = bfs_order(adj, i)
        cand = [j for j in order if train_mask[j] and j != i]
        windows.append(np.asarray(cand[:WINDOW], dtype=int))
    return windows


def add_intercept(x):
    return np.column_stack([np.ones(len(x)), x])


def ridge_fit(x, y, penalty):
    xb = add_intercept(x)
    xtx = xb.T @ xb
    xtx.flat[:: xtx.shape[0] + 1] += penalty
    xtx[0, 0] -= penalty
    try:
        coef = np.linalg.solve(xtx, xb.T @ y)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(xtx, xb.T @ y, rcond=None)[0]
    return coef


def ridge_predict(x, coef):
    return add_intercept(x) @ coef


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def standardize_fit(x):
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def apply_standardize(x, mu, sd):
    return (x - mu) / sd


def gaussian_cmi(y_res, m_res):
    if m_res.ndim == 1:
        m_res = m_res[:, None]
    if len(y_res) < 4:
        return 0.0
    y = y_res - y_res.mean()
    m = m_res - m_res.mean(0)
    coef, *_ = np.linalg.lstsq(m, y, rcond=None)
    fitted = m @ coef
    ss_tot = float(np.dot(y, y))
    if ss_tot < 1e-12:
        return 0.0
    r2 = 1.0 - float(np.dot(y - fitted, y - fitted)) / ss_tot
    r2 = min(max(r2, 0.0), 0.999)
    return float(-0.5 * np.log(1.0 - r2))


def residualize(target, design, penalty=LOCAL_RIDGE):
    coef = ridge_fit(design, target, penalty)
    return target - ridge_predict(design, coef)


def local_condition(x):
    if len(x) < 3:
        return 1.0
    mu, sd = standardize_fit(x)
    z = apply_standardize(x, mu, sd)
    gram = add_intercept(z).T @ add_intercept(z)
    try:
        return float(np.linalg.cond(gram))
    except np.linalg.LinAlgError:
        return 1e6


def make_problem(seed, align="patch"):
    rng = np.random.default_rng(seed)
    adj_mat, comm = sbm_graph(rng)
    n = adj_mat.shape[0]
    adj = [np.flatnonzero(adj_mat[i]).astype(int) for i in range(n)]
    n_comm = int(comm.max() + 1)
    if align == "patch":
        comm_kind = np.array([0, 0, 1, 1, 2, 2, 2, 2], dtype=int)
        rng.shuffle(comm_kind)
        kind = comm_kind[comm]
    elif align == "random":
        kind = rng.integers(0, 3, size=n)
    else:
        raise ValueError(align)

    priv = rng.normal(size=(n, 2))
    comm_lat = rng.normal(size=(n_comm, 2))
    w_priv = np.array([1.20, -0.95])
    w_comm = np.array([1.10, -0.85])

    x = np.zeros((n, 6), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        k = int(kind[i])
        if k == 0:  # clean private
            x[i, 0:2] = priv[i] + rng.normal(scale=0.18, size=2)
            x[i, 2:4] = comm_lat[comm[i]] + rng.normal(scale=1.05, size=2)
            y[i] = float(w_priv @ priv[i] + rng.normal(scale=0.18))
        elif k == 1:  # noisy private: residual stays large
            x[i, 0:2] = priv[i] + rng.normal(scale=0.48, size=2)
            x[i, 2:4] = comm_lat[comm[i]] + rng.normal(scale=1.05, size=2)
            y[i] = float(w_priv @ priv[i] + rng.normal(scale=1.00))
        else:  # smooth community signal
            x[i, 0:2] = rng.normal(scale=1.05, size=2)
            x[i, 2:4] = comm_lat[comm[i]] + rng.normal(scale=1.35, size=2)
            y[i] = float(w_comm @ comm_lat[comm[i]] + rng.normal(scale=0.25))
        x[i, 4:6] = rng.normal(size=2)

    perm = rng.permutation(n)
    n_train = int(round(0.50 * n))
    n_val = int(round(0.20 * n))
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[perm[:n_train]] = True
    val[perm[n_train : n_train + n_val]] = True
    test[perm[n_train + n_val :]] = True
    return {
        "adj_mat": adj_mat,
        "adj": adj,
        "comm": comm,
        "kind": kind,
        "x": x,
        "y": y,
        "train": train,
        "val": val,
        "test": test,
        "P": row_normalize(adj_mat),
        "rng": rng,
    }


def propagate(P, x, max_hop=MAX_HOP):
    hs = [x.copy()]
    h = x
    for _ in range(max_hop):
        h = P @ h
        hs.append(h)
    return hs


def select_penalty(h, y, train, val):
    best = (None, np.inf, RIDGE_GRID[0])
    mu, sd = standardize_fit(h[train])
    z = apply_standardize(h, mu, sd)
    for pen in RIDGE_GRID:
        coef = ridge_fit(z[train], y[train], pen)
        err = mse(y[val], ridge_predict(z[val], coef))
        if err < best[1]:
            best = (coef, err, pen)
    return best[2]


def fit_heads(hs, y, train, val):
    heads = []
    preds = []
    pens = []
    for h in hs:
        pen = select_penalty(h, y, train, val)
        mu, sd = standardize_fit(h[train])
        z = apply_standardize(h, mu, sd)
        coef = ridge_fit(z[train], y[train], pen)
        pred = ridge_predict(z, coef)
        heads.append((mu, sd, coef, pen))
        preds.append(pred)
        pens.append(pen)
    return heads, preds, pens


def local_head_predictions(hs, y, windows, train):
    """Linear-head construction: each node is read out by a local ridge."""
    n = len(y)
    preds = []
    fallback = np.flatnonzero(train)[:WINDOW]
    for h in hs:
        pred = np.zeros(n)
        for i in range(n):
            idx = windows[i]
            if idx.size < MIN_TRAIN:
                idx = fallback
            mu, sd = standardize_fit(h[idx])
            coef = ridge_fit(apply_standardize(h[idx], mu, sd), y[idx], LOCAL_RIDGE)
            pred[i] = float(
                ridge_predict(apply_standardize(h[i : i + 1], mu, sd), coef)[0]
            )
        preds.append(pred)
    return preds


def window_diagnostics(hs, y, windows, train_mask):
    n = len(y)
    hops = len(hs)
    leftover = np.zeros((n, hops))
    uncertainty = np.zeros((n, hops))
    delta = np.zeros((n, hops))
    neigh = np.zeros((n, hops))
    cond = np.zeros((n, hops))

    for i in range(n):
        idx = windows[i]
        if idx.size < MIN_TRAIN:
            idx = np.flatnonzero(train_mask)[:WINDOW]
        for k in range(hops):
            h = hs[k]
            uncertainty[i, k] = local_rmse(h, y, idx)
            cond[i, k] = local_condition(h[idx])
            if k == 0:
                delta[i, k] = 0.0
            else:
                delta[i, k] = float(np.linalg.norm(h[i] - hs[k - 1][i]))
            nbrs = hs[k][windows[i][: max(1, min(8, windows[i].size))]]
            neigh[i, k] = float(np.mean(np.linalg.norm(nbrs - h[i], axis=1))) if len(nbrs) else 0.0
            if k < hops - 1:
                leftover[i, k] = leftover_cmi(h, hs[k + 1], y, idx)
            else:
                leftover[i, k] = 0.0
    return {
        "leftover": leftover,
        "uncertainty": uncertainty,
        "delta": delta,
        "neigh": neigh,
        "cond": cond,
    }


def local_rmse(h, y, idx):
    if idx.size < MIN_TRAIN:
        return 1.0
    mu, sd = standardize_fit(h[idx])
    z = apply_standardize(h[idx], mu, sd)
    # Two-fold residual so the uncertainty diagnostic is not in-sample fit.
    n = len(idx)
    mid = n // 2
    folds = (np.arange(n) < mid, np.arange(n) >= mid)
    sq = []
    for hold in folds:
        fit = ~hold
        if fit.sum() < 4 or hold.sum() < 2:
            continue
        coef = ridge_fit(z[fit], y[idx][fit], LOCAL_RIDGE)
        pred = ridge_predict(z[hold], coef)
        sq.append((y[idx][hold] - pred) ** 2)
    if not sq:
        coef = ridge_fit(z, y[idx], LOCAL_RIDGE)
        pred = ridge_predict(z, coef)
        return float(np.sqrt(np.mean((y[idx] - pred) ** 2)))
    return float(np.sqrt(np.mean(np.concatenate(sq))))


def leftover_cmi(h, h_next, y, idx):
    """Leftover local CMI of the next aggregated message given H_k.

    The candidate message is the current local linear head applied to H_{k+1}.
    Labels enter only through the current head and the residual of y.
    """
    if idx.size < MIN_TRAIN:
        return 0.0
    mu, sd = standardize_fit(h[idx])
    z = apply_standardize(h[idx], mu, sd)
    coef = ridge_fit(z, y[idx], LOCAL_RIDGE)
    y_res = y[idx] - ridge_predict(z, coef)
    z_next = apply_standardize(h_next[idx], mu, sd)
    next_pred = ridge_predict(z_next, coef)
    m_res = residualize(next_pred, z)
    return gaussian_cmi(y_res, m_res)


def node_mse_by_hop(preds, y):
    hops = len(preds)
    n = len(y)
    err = np.zeros((n, hops))
    for k in range(hops):
        err[:, k] = (y - preds[k]) ** 2
    return err


def apply_depths(preds, depths):
    n = len(depths)
    out = np.zeros(n)
    for i in range(n):
        out[i] = preds[int(depths[i])][i]
    return out


def sequential_depths(continue_fn, n, max_hop=MAX_HOP):
    depths = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    for k in range(max_hop):
        cont = continue_fn(k, active)
        active = active & cont
        depths[active] = k + 1
        if not np.any(active):
            break
    return depths


def val_mse_of_depths(preds, y, val, depths):
    pred = apply_depths(preds, depths)
    return mse(y[val], pred[val])


def choose_threshold(values, higher_continues, preds, y, val, n, score_at_hop):
    val_values = values.reshape(n, -1)[val].ravel()
    qs = np.unique(np.quantile(val_values, np.linspace(0.05, 0.95, 19)))
    best = (qs[0], np.inf, None)
    for tau in qs:
        def continue_fn(k, active, tau=tau):
            score = score_at_hop(k)
            if higher_continues:
                return score > tau
            return score < tau

        depths = sequential_depths(continue_fn, n)
        err = val_mse_of_depths(preds, y, val, depths)
        if err < best[1]:
            best = (float(tau), err, depths)
    return best


def diagnostic_continue(diag, k, tau):
    leftover = diag["leftover"][:, k]
    uncertainty = diag["uncertainty"][:, k]
    delta = diag["delta"][:, k]
    neigh = diag["neigh"][:, k]
    cond = diag["cond"][:, k]
    # Continue when residual still depends on the next message, unless the
    # local design is already ill-conditioned and the representation has settled.
    settled = (delta < tau["delta"]) & (neigh < tau["neigh"])
    unstable = cond > tau["cond"]
    informative = leftover > tau["cmi"]
    uncertain = uncertainty > tau["unc"]
    return informative & uncertain & (~settled) & (~unstable | informative)


def search_full_diagnostic(diag, preds, y, val, n):
    cmi_grid = np.unique(np.quantile(diag["leftover"][val, :MAX_HOP], [0.2, 0.4, 0.6, 0.8]))
    unc_grid = np.unique(np.quantile(diag["uncertainty"][val, :MAX_HOP], [0.2, 0.4, 0.6, 0.8]))
    delta_grid = np.unique(np.quantile(diag["delta"][val, 1 : MAX_HOP + 1], [0.3, 0.6]))
    neigh_grid = np.unique(np.quantile(diag["neigh"][val, :MAX_HOP], [0.3, 0.6]))
    cond_grid = np.unique(np.quantile(diag["cond"][val, :MAX_HOP], [0.7, 0.9]))
    best = (None, np.inf, None)
    for cmi in cmi_grid:
        for unc in unc_grid:
            for delta in delta_grid:
                for neigh in neigh_grid:
                    for cond in cond_grid:
                        tau = {
                            "cmi": float(cmi),
                            "unc": float(unc),
                            "delta": float(delta),
                            "neigh": float(neigh),
                            "cond": float(cond),
                        }

                        def continue_fn(k, active, tau=tau):
                            return diagnostic_continue(diag, k, tau)

                        depths = sequential_depths(continue_fn, n)
                        err = val_mse_of_depths(preds, y, val, depths)
                        if err < best[1]:
                            best = (tau, err, depths)
    return best


def residual_threshold_depths(diag, preds, y, val, n):
    values = diag["uncertainty"][:, :MAX_HOP]

    def score_at_hop(k):
        return diag["uncertainty"][:, k]

    tau, err, depths = choose_threshold(
        values, higher_continues=True, preds=preds, y=y, val=val, n=n, score_at_hop=score_at_hop
    )
    return tau, depths


def residual_improve_depths(diag, n):
    depths = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    prev = diag["uncertainty"][:, 0]
    for k in range(MAX_HOP):
        nxt = diag["uncertainty"][:, k + 1] if k + 1 <= MAX_HOP else prev
        improved = nxt < prev - 1e-6
        active = active & improved
        depths[active] = k + 1
        prev = np.where(active, nxt, prev)
        if not np.any(active):
            break
    return depths


def leftover_cmi_depths(diag, preds, y, val, n):
    values = diag["leftover"][:, :MAX_HOP]

    def score_at_hop(k):
        return diag["leftover"][:, k]

    tau, err, depths = choose_threshold(
        values, True, preds, y, val, n, score_at_hop
    )
    return tau, depths


def state_only_depths(diag, preds, y, val, n):
    # AI4G four statistics, without leftover CMI: continue while the state
    # is still moving or the local residual is still large.
    unc_grid = np.unique(np.quantile(diag["uncertainty"][val, :MAX_HOP], [0.3, 0.5, 0.7]))
    delta_grid = np.unique(np.quantile(diag["delta"][val, 1 : MAX_HOP + 1], [0.3, 0.6]))
    neigh_grid = np.unique(np.quantile(diag["neigh"][val, :MAX_HOP], [0.3, 0.6]))
    best = (None, np.inf, None)
    for unc in unc_grid:
        for delta in delta_grid:
            for neigh in neigh_grid:
                def continue_fn(k, active, unc=unc, delta=delta, neigh=neigh):
                    moving = (diag["delta"][:, k] > delta) | (diag["neigh"][:, k] > neigh)
                    return moving & (diag["uncertainty"][:, k] > unc)

                depths = sequential_depths(continue_fn, n)
                err = val_mse_of_depths(preds, y, val, depths)
                if err < best[1]:
                    best = (
                        {"unc": float(unc), "delta": float(delta), "neigh": float(neigh)},
                        err,
                        depths,
                    )
    return best


def fixed_depth_choice(preds, y, val):
    errs = [mse(y[val], preds[k][val]) for k in range(len(preds))]
    k = int(np.argmin(errs))
    return k, errs


def validation_stopping_choice(preds, y, val):
    errs = [mse(y[val], preds[k][val]) for k in range(len(preds))]
    k = 0
    for hop in range(1, len(errs)):
        if errs[hop] < errs[k] - 1e-12:
            k = hop
        else:
            break
    return k, errs


def oracle_depths(err_by_hop):
    return np.argmin(err_by_hop, axis=1)


def purity(adj, kind):
    vals = []
    for i, nbrs in enumerate(adj):
        if len(nbrs) == 0:
            continue
        vals.append(np.mean(kind[nbrs] == kind[i]))
    return float(np.mean(vals))


def kind_depth_table(kind, depths):
    out = {}
    for k, name in enumerate(KINDS):
        mask = kind == k
        out[name] = float(np.mean(depths[mask])) if np.any(mask) else float("nan")
    return out


def run_one(seed, align="patch"):
    prob = make_problem(seed, align=align)
    y = prob["y"]
    train, val, test = prob["train"], prob["val"], prob["test"]
    hs = propagate(prob["P"], prob["x"])
    _, global_preds, pens = fit_heads(hs, y, train, val)
    windows = make_windows(prob["adj"], train)
    preds = local_head_predictions(hs, y, windows, train)
    diag = window_diagnostics(hs, y, windows, train)
    n = len(y)
    err_by_hop = node_mse_by_hop(preds, y)

    k_fixed, val_curve = fixed_depth_choice(preds, y, val)
    k_valstop, _ = validation_stopping_choice(preds, y, val)
    depths_fixed = np.full(n, k_fixed, dtype=int)
    depths_valstop = np.full(n, k_valstop, dtype=int)

    tau_res, depths_res = residual_threshold_depths(diag, preds, y, val, n)
    depths_res_imp = residual_improve_depths(diag, n)
    tau_cmi, depths_cmi = leftover_cmi_depths(diag, preds, y, val, n)
    tau_state, _, depths_state = state_only_depths(diag, preds, y, val, n)
    tau_full, _, depths_full = search_full_diagnostic(diag, preds, y, val, n)
    depths_oracle = oracle_depths(err_by_hop)

    methods = {
        "fixed_depth": depths_fixed,
        "validation_stop": depths_valstop,
        "residual_threshold": depths_res,
        "residual_improve": depths_res_imp,
        "leftover_cmi": depths_cmi,
        "state_diagnostics": depths_state,
        "full_diagnostic": depths_full,
        "oracle": depths_oracle,
    }

    result = {
        "seed": seed,
        "align": align,
        "n": n,
        "mean_degree": float(prob["adj_mat"].sum() / n),
        "window_purity": purity(prob["adj"], prob["kind"]),
        "fixed_k": int(k_fixed),
        "validation_stop_k": int(k_valstop),
        "val_curve": [float(v) for v in val_curve],
        "pens": [float(p) for p in pens],
        "tau_residual": float(tau_res),
        "tau_cmi": float(tau_cmi),
        "tau_state": tau_state,
        "tau_full": tau_full,
        "methods": {},
    }
    for name, depths in methods.items():
        pred = apply_depths(preds, depths)
        result["methods"][name] = {
            "test_mse": mse(y[test], pred[test]),
            "mean_depth": float(np.mean(depths)),
            "kind_depth": kind_depth_table(prob["kind"], depths),
        }

    # hop curve of global heads
    result["hop_test_mse"] = [mse(y[test], preds[k][test]) for k in range(len(preds))]
    result["global_hop_test_mse"] = [mse(y[test], global_preds[k][test]) for k in range(len(global_preds))]
    result["kind_best_depth"] = {}
    for k, name in enumerate(KINDS):
        mask = prob["kind"] == k
        result["kind_best_depth"][name] = float(np.mean(depths_oracle[mask]))
        result[f"kind_frac_{name}"] = float(np.mean(mask))

    # diagnostic ranking: leftover CMI vs residual uncertainty for
    # "next hop reduces this node's error"
    benefit = err_by_hop[:, 1] < err_by_hop[:, 0]
    result["rank"] = {
        "leftover_cmi_auroc": auroc(diag["leftover"][:, 0], benefit),
        "uncertainty_auroc": auroc(diag["uncertainty"][:, 0], benefit),
        "delta_auroc": auroc(diag["delta"][:, 1], benefit),
        "neigh_auroc": auroc(diag["neigh"][:, 0], benefit),
        "cond_auroc": auroc(-diag["cond"][:, 0], benefit),
    }
    # residual magnitude among noisy private nodes at hop 0
    noisy = prob["kind"] == 1
    clean = prob["kind"] == 0
    smooth = prob["kind"] == 2
    result["hop0_uncertainty"] = {
        "clean": float(np.mean(diag["uncertainty"][clean, 0])),
        "noisy": float(np.mean(diag["uncertainty"][noisy, 0])),
        "smooth": float(np.mean(diag["uncertainty"][smooth, 0])),
    }
    result["hop0_leftover"] = {
        "clean": float(np.mean(diag["leftover"][clean, 0])),
        "noisy": float(np.mean(diag["leftover"][noisy, 0])),
        "smooth": float(np.mean(diag["leftover"][smooth, 0])),
    }
    return result


def auroc(score, label):
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=bool)
    pos = score[label]
    neg = score[~label]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mann-Whitney
    wins = 0.0
    for p in pos:
        wins += np.mean(p > neg) + 0.5 * np.mean(p == neg)
    return float(wins / pos.size)


def paired_t(a, b):
    diff = np.asarray(a) - np.asarray(b)
    if np.allclose(diff, 0):
        return 0.0, 0.0, 1.0
    t, p = stats.ttest_rel(a, b)
    return float(np.mean(diff)), float(t), float(p)


def summarize(runs):
    names = list(runs[0]["methods"].keys())
    agg = {"n_seeds": len(runs), "align": runs[0]["align"], "methods": {}}
    for name in names:
        vals = [r["methods"][name]["test_mse"] for r in runs]
        depths = [r["methods"][name]["mean_depth"] for r in runs]
        agg["methods"][name] = {
            "test_mse_mean": float(np.mean(vals)),
            "test_mse_sd": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
            "mean_depth_mean": float(np.mean(depths)),
            "mean_depth_sd": float(np.std(depths, ddof=1) if len(vals) > 1 else 0.0),
        }
    main = "full_diagnostic"
    for base in ("fixed_depth", "validation_stop", "residual_threshold", "residual_improve", "leftover_cmi", "state_diagnostics"):
        d, t, p = paired_t(
            [r["methods"][main]["test_mse"] for r in runs],
            [r["methods"][base]["test_mse"] for r in runs],
        )
        agg[f"full_minus_{base}"] = {"diff": d, "t": t, "p": p}
    d, t, p = paired_t(
        [r["methods"]["leftover_cmi"]["test_mse"] for r in runs],
        [r["methods"]["fixed_depth"]["test_mse"] for r in runs],
    )
    agg["cmi_minus_fixed"] = {"diff": d, "t": t, "p": p}
    d, t, p = paired_t(
        [r["methods"]["leftover_cmi"]["test_mse"] for r in runs],
        [r["methods"]["residual_threshold"]["test_mse"] for r in runs],
    )
    agg["cmi_minus_residual"] = {"diff": d, "t": t, "p": p}
    d, t, p = paired_t(
        [r["methods"]["oracle"]["test_mse"] for r in runs],
        [r["methods"]["fixed_depth"]["test_mse"] for r in runs],
    )
    agg["oracle_minus_fixed"] = {"diff": d, "t": t, "p": p}
    agg["mean_degree"] = float(np.mean([r["mean_degree"] for r in runs]))
    agg["window_purity"] = float(np.mean([r["window_purity"] for r in runs]))
    agg["rank"] = {
        key: float(np.nanmean([r["rank"][key] for r in runs]))
        for key in runs[0]["rank"]
    }
    agg["hop0_uncertainty"] = {
        key: float(np.mean([r["hop0_uncertainty"][key] for r in runs]))
        for key in KINDS
    }
    agg["hop0_leftover"] = {
        key: float(np.mean([r["hop0_leftover"][key] for r in runs]))
        for key in KINDS
    }
    agg["kind_best_depth"] = {
        key: float(np.mean([r["kind_best_depth"][key] for r in runs]))
        for key in KINDS
    }
    agg["fixed_k"] = [int(r["fixed_k"]) for r in runs]
    agg["validation_stop_k"] = [int(r["validation_stop_k"]) for r in runs]
    return agg


def write_summary(path, patch, random, elapsed):
    lines = []
    lines.append("# Idea 29 experiment summary")
    lines.append("")
    lines.append(f"CPU seconds: {elapsed:.1f}")
    lines.append("")
    for title, agg in (("patch", patch), ("random", random)):
        lines.append(f"## align={title}")
        lines.append("")
        lines.append("| method | test MSE | mean depth |")
        lines.append("|---|---:|---:|")
        for name, row in agg["methods"].items():
            lines.append(
                f"| {name} | {row['test_mse_mean']:.3f} ± {row['test_mse_sd']:.3f} | "
                f"{row['mean_depth_mean']:.2f} ± {row['mean_depth_sd']:.2f} |"
            )
        lines.append("")
        for key, row in agg.items():
            if key.endswith(("_fixed", "_residual", "_cmi")) or key.startswith("full_minus_") or key.startswith("cmi_minus_") or key.startswith("oracle_minus_"):
                if isinstance(row, dict) and "diff" in row:
                    lines.append(
                        f"- {key}: diff {row['diff']:+.3f}, t = {row['t']:.2f}, p = {row['p']:.3f}"
                    )
        lines.append("")
        lines.append(
            "rank AUROC: "
            + ", ".join(f"{k} {v:.3f}" for k, v in agg["rank"].items())
        )
        lines.append(
            "hop0 uncertainty: "
            + ", ".join(f"{k} {v:.3f}" for k, v in agg["hop0_uncertainty"].items())
        )
        lines.append(
            "hop0 leftover CMI: "
            + ", ".join(f"{k} {v:.3f}" for k, v in agg["hop0_leftover"].items())
        )
        lines.append(
            "oracle mean depth: "
            + ", ".join(f"{k} {v:.2f}" for k, v in agg["kind_best_depth"].items())
        )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    patch_runs = [run_one(seed, align="patch") for seed in range(args.seeds)]
    random_runs = [run_one(100 + seed, align="random") for seed in range(args.seeds)]
    elapsed = time.time() - t0
    patch = summarize(patch_runs)
    random = summarize(random_runs)
    payload = {
        "elapsed_sec": elapsed,
        "patch": patch_runs,
        "random": random_runs,
    }
    (out / "runs.json").write_text(json.dumps(payload, indent=2))
    (out / "aggregate.json").write_text(json.dumps({"elapsed_sec": elapsed, "patch": patch, "random": random}, indent=2))
    write_summary(out / "summary.md", patch, random, elapsed)
    print(f"elapsed {elapsed:.1f}s")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
