#!/usr/bin/env python3
"""Idea 29 retest: internal diagnostics for continue/stop aggregation.

Non-spatial stochastic block graphs. No coordinates. CPU, numpy/scipy.

The previous test collapsed validation-selected fixed depth to hop 0, ranked
diagnostics only by hop-1 benefit, used a no-skip readout that confounded
continue with forgetting, and did not merge the #18 moment-order action.

This retest keeps Lingbo's question: can a GNN monitor its learning state
and decide whether to keep aggregating neighbors? It adds:
- a compromise-depth graph where fixed depth is not hop 0
- skip readout and leftover CMI conditioned on hops already seen
- a joint continue / enrich-moments / stop rule related to idea 18
- ranking against later-hop benefit, not only hop 1
- the three required baselines: fixed-depth, residual stopping, validation stopping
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
WINDOW = 36
MIN_TRAIN = 12
LOCAL_RIDGE = 3.0
SEEDS = tuple(range(8))


def sbm_graph(rng, n_comm=8, n_per=48, p_in=0.24, p_out=0.004):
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
    return np.asarray(order, dtype=int)


def make_windows(adj, train_mask):
    windows = []
    for i in range(len(adj)):
        order = bfs_order(adj, i)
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
        return np.linalg.solve(xtx, xb.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx, xb.T @ y, rcond=None)[0]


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


def neighbor_moments(adj, x):
    n, d = x.shape
    std = np.zeros((n, d), dtype=np.float64)
    skew = np.zeros((n, d), dtype=np.float64)
    for i, nbrs in enumerate(adj):
        if len(nbrs) == 0:
            continue
        block = x[nbrs]
        mu = block.mean(0)
        centered = block - mu
        var = np.mean(centered ** 2, axis=0)
        sd = np.sqrt(np.maximum(var, 1e-12))
        std[i] = sd
        third = np.mean(centered ** 3, axis=0)
        skew[i] = third / (sd ** 3)
    return std, skew


def split_masks(rng, n):
    perm = rng.permutation(n)
    n_train = int(round(0.50 * n))
    n_val = int(round(0.20 * n))
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[perm[:n_train]] = True
    val[perm[n_train : n_train + n_val]] = True
    test[perm[n_train + n_val :]] = True
    return train, val, test


def make_problem(seed, setting="compromise"):
    rng = np.random.default_rng(seed)
    adj_mat, comm = sbm_graph(rng)
    n = adj_mat.shape[0]
    adj = [np.flatnonzero(adj_mat[i]).astype(int) for i in range(n)]
    n_comm = int(comm.max() + 1)

    if setting == "compromise":
        # 1 self, 3 near, 4 far. Hop 0 is no longer the default global depth.
        comm_kind = np.array([0, 1, 1, 1, 2, 2, 2, 2], dtype=int)
        kinds = ("self", "near", "far")
    elif setting == "moments":
        # 2 self, 3 mean-smooth, 3 variance. Related to idea 18.
        comm_kind = np.array([0, 0, 1, 1, 1, 2, 2, 2], dtype=int)
        kinds = ("self", "mean", "var")
    elif setting == "random":
        comm_kind = None
        kinds = ("self", "near", "far")
    else:
        raise ValueError(setting)

    if setting == "random":
        kind = rng.integers(0, 3, size=n)
    else:
        rng.shuffle(comm_kind)
        kind = comm_kind[comm]

    priv = rng.normal(size=(n, 2))
    comm_lat = rng.normal(size=(n_comm, 2))
    # Node-level amplitude so neighborhood std varies inside a local window.
    # Mean aggregation does not recover that std.
    node_scale = np.exp(0.95 * rng.normal(size=n))
    w_priv = np.array([1.15, -0.90])
    w_comm = np.array([1.05, -0.80])

    x = np.zeros((n, 6), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        k = int(kind[i])
        x[i, 4:6] = rng.normal(size=2)
        if setting == "moments":
            if k == 0:
                x[i, 0:2] = priv[i] + rng.normal(scale=0.16, size=2)
                x[i, 2:4] = comm_lat[comm[i]] + rng.normal(scale=1.00, size=2)
                y[i] = float(w_priv @ priv[i] + rng.normal(scale=0.18))
            elif k == 1:
                x[i, 0:2] = rng.normal(scale=1.00, size=2)
                x[i, 2:4] = comm_lat[comm[i]] + rng.normal(scale=1.15, size=2)
                y[i] = float(w_comm @ comm_lat[comm[i]] + rng.normal(scale=0.22))
            else:
                x[i, 0:2] = rng.normal(scale=0.90, size=2)
                x[i, 2] = node_scale[i] * rng.normal()
                x[i, 3] = rng.normal()
                y[i] = 0.0  # filled after neighborhood moments
        else:
            if k == 0:
                x[i, 0:2] = priv[i] + rng.normal(scale=0.16, size=2)
                x[i, 2:4] = comm_lat[comm[i]] + rng.normal(scale=1.00, size=2)
                y[i] = float(w_priv @ priv[i] + rng.normal(scale=0.18))
            elif k == 1:
                x[i, 0:2] = rng.normal(scale=1.00, size=2)
                x[i, 2:4] = comm_lat[comm[i]] + rng.normal(scale=1.40, size=2)
                y[i] = float(w_comm @ comm_lat[comm[i]] + rng.normal(scale=0.22))
            else:
                x[i, 0:2] = rng.normal(scale=1.05, size=2)
                x[i, 2:4] = comm_lat[comm[i]] + rng.normal(scale=2.20, size=2)
                y[i] = float(w_comm @ comm_lat[comm[i]] + rng.normal(scale=0.22))

    if setting == "moments":
        std, _ = neighbor_moments(adj, x)
        for i in range(n):
            if int(kind[i]) == 2:
                y[i] = float(1.20 * std[i, 2] + rng.normal(scale=0.18))

    train, val, test = split_masks(rng, n)
    return {
        "adj_mat": adj_mat,
        "adj": adj,
        "comm": comm,
        "kind": kind,
        "kinds": kinds,
        "x": x,
        "y": y,
        "train": train,
        "val": val,
        "test": test,
        "P": row_normalize(adj_mat),
        "setting": setting,
    }


def propagate(P, x, max_hop=MAX_HOP):
    hs = [x.copy()]
    h = x
    for _ in range(max_hop):
        h = P @ h
        hs.append(h)
    return hs


def skip_stack(hs, k):
    return np.concatenate(hs[: k + 1], axis=1)


def local_head_predictions(reps, y, windows, train):
    n = len(y)
    preds = []
    fallback = np.flatnonzero(train)[:WINDOW]
    for h in reps:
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


def local_rmse(h, y, idx):
    if idx.size < MIN_TRAIN:
        return 1.0
    mu, sd = standardize_fit(h[idx])
    z = apply_standardize(h[idx], mu, sd)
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


def leftover_cmi(h_cond, h_msg, y, idx):
    if idx.size < MIN_TRAIN:
        return 0.0
    mu, sd = standardize_fit(h_cond[idx])
    z = apply_standardize(h_cond[idx], mu, sd)
    y_res = y[idx] - ridge_predict(z, ridge_fit(z, y[idx], LOCAL_RIDGE))
    mu_m, sd_m = standardize_fit(h_msg[idx])
    m = apply_standardize(h_msg[idx], mu_m, sd_m)
    m_res = np.empty_like(m)
    for j in range(m.shape[1]):
        m_res[:, j] = m[:, j] - ridge_predict(z, ridge_fit(z, m[:, j], LOCAL_RIDGE))
    return gaussian_cmi(y_res, m_res)


def window_diagnostics(hs, y, windows, train_mask, skip=False, moments=None):
    n = len(y)
    hops = len(hs)
    leftover = np.zeros((n, hops))
    leftover_later = np.zeros((n, hops))
    leftover_moment = np.zeros((n, hops))
    uncertainty = np.zeros((n, hops))
    delta = np.zeros((n, hops))
    neigh = np.zeros((n, hops))
    cond = np.zeros((n, hops))
    moment_rep = None
    if moments is not None:
        std, skew = moments
        moment_rep = [np.concatenate([hs[k], std, skew], axis=1) for k in range(hops)]

    for i in range(n):
        idx = windows[i]
        if idx.size < MIN_TRAIN:
            idx = np.flatnonzero(train_mask)[:WINDOW]
        for k in range(hops):
            h = skip_stack(hs, k) if skip else hs[k]
            uncertainty[i, k] = local_rmse(h, y, idx)
            cond[i, k] = local_condition(h[idx])
            if k == 0:
                delta[i, k] = 0.0
            else:
                delta[i, k] = float(np.linalg.norm(hs[k][i] - hs[k - 1][i]))
            take = windows[i][: max(1, min(8, windows[i].size))]
            neigh[i, k] = (
                float(np.mean(np.linalg.norm(hs[k][take] - hs[k][i], axis=1)))
                if len(take)
                else 0.0
            )
            if k < hops - 1:
                msg = hs[k + 1]
                leftover[i, k] = leftover_cmi(h, msg, y, idx)
                look = min(k + 2, hops - 1)
                leftover_later[i, k] = leftover_cmi(h, hs[look], y, idx)
            if moment_rep is not None:
                leftover_moment[i, k] = leftover_cmi(h, moment_rep[k][:, hs[k].shape[1] :], y, idx)
    return {
        "leftover": leftover,
        "leftover_later": leftover_later,
        "leftover_moment": leftover_moment,
        "uncertainty": uncertainty,
        "delta": delta,
        "neigh": neigh,
        "cond": cond,
    }


def node_mse_by_hop(preds, y):
    return np.column_stack([(pred - y) ** 2 for pred in preds])


def apply_depths(preds, depths):
    out = np.zeros(len(depths))
    for k, pred in enumerate(preds):
        mask = depths == k
        out[mask] = pred[mask]
    return out


def sequential_depths(continue_fn, n):
    depths = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    for k in range(MAX_HOP):
        go = continue_fn(k, active)
        active = active & go
        depths[active] = k + 1
        if not np.any(active):
            break
    return depths


def val_mse_of_depths(preds, y, val, depths):
    pred = apply_depths(preds, depths)
    return mse(y[val], pred[val])


def choose_threshold(values, higher_continues, preds, y, val, n, score_at_hop):
    grid = np.unique(np.quantile(values[val], [0.2, 0.35, 0.5, 0.65, 0.8]))
    best = (float(grid[0]), np.inf, np.zeros(n, dtype=int))
    for tau in grid:
        def continue_fn(k, active, tau=tau):
            score = score_at_hop(k)
            return score > tau if higher_continues else score < tau

        depths = sequential_depths(continue_fn, n)
        err = val_mse_of_depths(preds, y, val, depths)
        if err < best[1]:
            best = (float(tau), err, depths)
    return best


def residual_threshold_depths(diag, preds, y, val, n):
    def score_at_hop(k):
        return diag["uncertainty"][:, k]

    return choose_threshold(
        diag["uncertainty"][:, :MAX_HOP], True, preds, y, val, n, score_at_hop
    )


def residual_improve_depths(diag, n):
    depths = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    prev = diag["uncertainty"][:, 0]
    for k in range(MAX_HOP):
        nxt = diag["uncertainty"][:, k + 1]
        improved = nxt < prev - 1e-6
        active = active & improved
        depths[active] = k + 1
        prev = np.where(active, nxt, prev)
        if not np.any(active):
            break
    return depths


def leftover_cmi_depths(diag, preds, y, val, n, key="leftover"):
    def score_at_hop(k):
        return diag[key][:, k]

    return choose_threshold(diag[key][:, :MAX_HOP], True, preds, y, val, n, score_at_hop)


def state_only_depths(diag, preds, y, val, n):
    unc_grid = np.unique(np.quantile(diag["uncertainty"][val, :MAX_HOP], [0.3, 0.5, 0.7]))
    delta_grid = np.unique(np.quantile(diag["delta"][val, 1 : MAX_HOP + 1], [0.3, 0.6]))
    neigh_grid = np.unique(np.quantile(diag["neigh"][val, :MAX_HOP], [0.3, 0.6]))
    best = (None, np.inf, None)
    for unc in unc_grid:
        for delta in delta_grid:
            for neigh in neigh_grid:
                def continue_fn(k, active, unc=unc, delta=delta, neigh=neigh):
                    moving = (diag["delta"][:, min(k + 1, MAX_HOP)] > delta) | (
                        diag["neigh"][:, k] > neigh
                    )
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


def full_diagnostic_depths(diag, preds, y, val, n):
    cmi_grid = np.unique(np.quantile(diag["leftover"][val, :MAX_HOP], [0.35, 0.55, 0.75]))
    unc_grid = np.unique(np.quantile(diag["uncertainty"][val, :MAX_HOP], [0.35, 0.6]))
    delta_grid = np.unique(np.quantile(diag["delta"][val, 1 : MAX_HOP + 1], [0.4]))
    cond_grid = np.unique(np.quantile(diag["cond"][val, :MAX_HOP], [0.8]))
    best = (None, np.inf, None)
    for cmi in cmi_grid:
        for unc in unc_grid:
            for delta in delta_grid:
                for cond in cond_grid:
                    tau = {
                        "cmi": float(cmi),
                        "unc": float(unc),
                        "delta": float(delta),
                        "cond": float(cond),
                    }

                    def continue_fn(k, active, tau=tau):
                        ill = (diag["cond"][:, k] > tau["cond"]) & (
                            diag["leftover"][:, k] <= tau["cmi"]
                        )
                        moving = diag["delta"][:, min(k + 1, MAX_HOP)] > tau["delta"]
                        want = (diag["leftover"][:, k] > tau["cmi"]) | (
                            (diag["uncertainty"][:, k] > tau["unc"]) & moving
                        )
                        return want & ~ill

                    depths = sequential_depths(continue_fn, n)
                    err = val_mse_of_depths(preds, y, val, depths)
                    if err < best[1]:
                        best = (tau, err, depths)
    return best


def later_cmi_depths(diag, preds, y, val, n):
    def score_at_hop(k):
        return diag["leftover_later"][:, k]

    return choose_threshold(
        diag["leftover_later"][:, :MAX_HOP], True, preds, y, val, n, score_at_hop
    )


def joint_moment_choice(diag, noskip_preds, moment_preds, y, val, n):
    """Continue mean aggregation, enrich moments, or stop.

    At hop k a node may continue if leftover CMI of the next mean hop is high.
    Otherwise it may enrich if leftover CMI of neighborhood moments is high.
    """
    cmi_grid = np.unique(np.quantile(diag["leftover"][val, :MAX_HOP], [0.4, 0.6, 0.8]))
    mom_grid = np.unique(np.quantile(diag["leftover_moment"][val, : MAX_HOP + 1], [0.4, 0.6, 0.8]))
    best = (None, np.inf, None, None)
    for cmi in cmi_grid:
        for mom in mom_grid:
            depths = np.zeros(n, dtype=int)
            enrich = np.zeros(n, dtype=bool)
            active = np.ones(n, dtype=bool)
            for k in range(MAX_HOP + 1):
                still = np.flatnonzero(active)
                if still.size == 0:
                    break
                if k < MAX_HOP:
                    go = diag["leftover"][still, k] > cmi
                    cont_idx = still[go]
                    stop_idx = still[~go]
                    depths[cont_idx] = k + 1
                    active[:] = False
                    active[cont_idx] = True
                else:
                    stop_idx = still
                    active[:] = False
                take_mom = diag["leftover_moment"][stop_idx, k] > mom
                enrich[stop_idx[take_mom]] = True
            pred = apply_depths(noskip_preds, depths)
            mom_pred = apply_depths(moment_preds, depths)
            pred = np.where(enrich, mom_pred, pred)
            err = mse(y[val], pred[val])
            if err < best[1]:
                best = ({"cmi": float(cmi), "mom": float(mom)}, err, depths, enrich.copy())
    return best


def apply_joint(noskip_preds, moment_preds, depths, enrich):
    pred = apply_depths(noskip_preds, depths)
    mom_pred = apply_depths(moment_preds, depths)
    return np.where(enrich, mom_pred, pred)


def fixed_depth_choice(preds, y, val):
    errs = [mse(y[val], preds[k][val]) for k in range(len(preds))]
    return int(np.argmin(errs)), errs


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


def auroc(score, label):
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=bool)
    pos = score[label]
    neg = score[~label]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += np.mean(p > neg) + 0.5 * np.mean(p == neg)
    return float(wins / pos.size)


def kind_table(kind, values, names):
    out = {}
    for k, name in enumerate(names):
        mask = kind == k
        out[name] = float(np.mean(values[mask])) if np.any(mask) else float("nan")
    return out


def pack_method(y, test, pred, depths, kind, names):
    return {
        "test_mse": mse(y[test], pred[test]),
        "mean_depth": float(np.mean(depths)),
        "kind_depth": kind_table(kind, depths, names),
    }


def run_one(seed, setting="compromise"):
    prob = make_problem(seed, setting=setting)
    y = prob["y"]
    train, val, test = prob["train"], prob["val"], prob["test"]
    names = prob["kinds"]
    hs = propagate(prob["P"], prob["x"])
    windows = make_windows(prob["adj"], train)
    moments = neighbor_moments(prob["adj"], hs[0])
    moment_reps = [
        np.concatenate([hs[k], moments[0], moments[1]], axis=1) for k in range(len(hs))
    ]
    skip_reps = [skip_stack(hs, k) for k in range(len(hs))]

    noskip_preds = local_head_predictions(hs, y, windows, train)
    skip_preds = local_head_predictions(skip_reps, y, windows, train)
    moment_preds = local_head_predictions(moment_reps, y, windows, train)

    diag = window_diagnostics(hs, y, windows, train, skip=False, moments=moments)
    diag_skip = window_diagnostics(hs, y, windows, train, skip=True, moments=moments)
    n = len(y)
    err_noskip = node_mse_by_hop(noskip_preds, y)
    err_skip = node_mse_by_hop(skip_preds, y)

    k_fixed, val_curve = fixed_depth_choice(noskip_preds, y, val)
    k_valstop, _ = validation_stopping_choice(noskip_preds, y, val)
    k_fixed_skip, val_curve_skip = fixed_depth_choice(skip_preds, y, val)
    k_valstop_skip, _ = validation_stopping_choice(skip_preds, y, val)
    k_fixed_mom, _ = fixed_depth_choice(moment_preds, y, val)

    depths_fixed = np.full(n, k_fixed, dtype=int)
    depths_valstop = np.full(n, k_valstop, dtype=int)
    tau_res, _, depths_res = residual_threshold_depths(diag, noskip_preds, y, val, n)
    depths_res_imp = residual_improve_depths(diag, n)
    tau_cmi, _, depths_cmi = leftover_cmi_depths(diag, noskip_preds, y, val, n)
    tau_later, _, depths_later = later_cmi_depths(diag, noskip_preds, y, val, n)
    tau_state, _, depths_state = state_only_depths(diag, noskip_preds, y, val, n)
    tau_full, _, depths_full = full_diagnostic_depths(diag, noskip_preds, y, val, n)
    depths_oracle = oracle_depths(err_noskip)

    tau_res_s, _, depths_res_s = residual_threshold_depths(diag_skip, skip_preds, y, val, n)
    depths_res_imp_s = residual_improve_depths(diag_skip, n)
    tau_cmi_s, _, depths_cmi_s = leftover_cmi_depths(diag_skip, skip_preds, y, val, n)
    tau_full_s, _, depths_full_s = full_diagnostic_depths(diag_skip, skip_preds, y, val, n)
    depths_oracle_skip = oracle_depths(err_skip)
    depths_skip_all = np.full(n, MAX_HOP, dtype=int)
    depths_fixed_skip = np.full(n, k_fixed_skip, dtype=int)
    depths_valstop_skip = np.full(n, k_valstop_skip, dtype=int)
    depths_fixed_mom = np.full(n, k_fixed_mom, dtype=int)

    joint_tau, _, joint_depths, joint_enrich = joint_moment_choice(
        diag, noskip_preds, moment_preds, y, val, n
    )
    joint_pred = apply_joint(noskip_preds, moment_preds, joint_depths, joint_enrich)

    # Oracle over the joint menu: best of no-skip hop or moment hop per node.
    joint_err = np.minimum(err_noskip, node_mse_by_hop(moment_preds, y))
    joint_oracle_pred = np.zeros(n)
    for i in range(n):
        k_ns = int(np.argmin(err_noskip[i]))
        k_m = int(np.argmin(node_mse_by_hop(moment_preds, y)[i]))
        if err_noskip[i, k_ns] <= node_mse_by_hop(moment_preds, y)[i, k_m]:
            joint_oracle_pred[i] = noskip_preds[k_ns][i]
        else:
            joint_oracle_pred[i] = moment_preds[k_m][i]

    methods = {}
    for name, preds, depths in (
        ("fixed_depth", noskip_preds, depths_fixed),
        ("validation_stop", noskip_preds, depths_valstop),
        ("residual_threshold", noskip_preds, depths_res),
        ("residual_improve", noskip_preds, depths_res_imp),
        ("leftover_cmi", noskip_preds, depths_cmi),
        ("later_cmi", noskip_preds, depths_later),
        ("state_diagnostics", noskip_preds, depths_state),
        ("full_diagnostic", noskip_preds, depths_full),
        ("oracle", noskip_preds, depths_oracle),
        ("fixed_depth_skip", skip_preds, depths_fixed_skip),
        ("validation_stop_skip", skip_preds, depths_valstop_skip),
        ("residual_threshold_skip", skip_preds, depths_res_s),
        ("residual_improve_skip", skip_preds, depths_res_imp_s),
        ("leftover_cmi_skip", skip_preds, depths_cmi_s),
        ("full_diagnostic_skip", skip_preds, depths_full_s),
        ("skip_all_hops", skip_preds, depths_skip_all),
        ("oracle_skip", skip_preds, depths_oracle_skip),
        ("fixed_moments", moment_preds, depths_fixed_mom),
    ):
        methods[name] = pack_method(
            y, test, apply_depths(preds, depths), depths, prob["kind"], names
        )
    methods["joint_diagnostic"] = pack_method(
        y, test, joint_pred, joint_depths, prob["kind"], names
    )
    methods["joint_diagnostic"]["enrich_frac"] = float(np.mean(joint_enrich))
    methods["joint_oracle"] = {
        "test_mse": mse(y[test], joint_oracle_pred[test]),
        "mean_depth": float("nan"),
        "kind_depth": {},
    }

    hop1_benefit = err_noskip[:, 1] < err_noskip[:, 0]
    later_benefit = err_noskip[:, 1:].min(1) < err_noskip[:, 0]
    skip_later_benefit = err_skip[:, 1:].min(1) < err_skip[:, 0]
    result = {
        "seed": int(seed),
        "setting": setting,
        "n": n,
        "mean_degree": float(prob["adj_mat"].sum() / n),
        "window_purity": purity(prob["adj"], prob["kind"]),
        "fixed_k": int(k_fixed),
        "validation_stop_k": int(k_valstop),
        "fixed_k_skip": int(k_fixed_skip),
        "validation_stop_k_skip": int(k_valstop_skip),
        "fixed_k_moments": int(k_fixed_mom),
        "val_curve": [float(v) for v in val_curve],
        "val_curve_skip": [float(v) for v in val_curve_skip],
        "tau_residual": float(tau_res),
        "tau_cmi": float(tau_cmi),
        "tau_later": float(tau_later),
        "tau_full": tau_full,
        "tau_state": tau_state,
        "tau_cmi_skip": float(tau_cmi_s),
        "tau_full_skip": tau_full_s,
        "joint_tau": joint_tau,
        "methods": methods,
        "hop_test_mse": [mse(y[test], noskip_preds[k][test]) for k in range(len(noskip_preds))],
        "skip_hop_test_mse": [mse(y[test], skip_preds[k][test]) for k in range(len(skip_preds))],
        "moment_hop_test_mse": [mse(y[test], moment_preds[k][test]) for k in range(len(moment_preds))],
        "kind_hop_mse": {},
        "kind_best_depth": kind_table(prob["kind"], depths_oracle, names),
        "kind_best_depth_skip": kind_table(prob["kind"], depths_oracle_skip, names),
        "rank": {
            "leftover_hop1": auroc(diag["leftover"][:, 0], hop1_benefit),
            "leftover_later": auroc(diag["leftover_later"][:, 0], later_benefit),
            "uncertainty_later": auroc(diag["uncertainty"][:, 0], later_benefit),
            "delta_later": auroc(diag["delta"][:, 1], later_benefit),
            "neigh_later": auroc(diag["neigh"][:, 0], later_benefit),
            "cond_later": auroc(-diag["cond"][:, 0], later_benefit),
            "skip_leftover_later": auroc(diag_skip["leftover_later"][:, 0], skip_later_benefit),
            "moment_cmi_var": auroc(
                diag["leftover_moment"][:, 0],
                (prob["kind"] == 2) if setting == "moments" else later_benefit,
            ),
        },
        "hop0_leftover": kind_table(prob["kind"], diag["leftover"][:, 0], names),
        "hop0_later_cmi": kind_table(prob["kind"], diag["leftover_later"][:, 0], names),
        "hop0_uncertainty": kind_table(prob["kind"], diag["uncertainty"][:, 0], names),
        "hop0_moment_cmi": kind_table(prob["kind"], diag["leftover_moment"][:, 0], names),
    }
    for k, name in enumerate(names):
        mask = prob["kind"] == k
        result["kind_hop_mse"][name] = [
            mse(y[mask], noskip_preds[h][mask]) for h in range(len(noskip_preds))
        ]
        result[f"kind_frac_{name}"] = float(np.mean(mask))
    return result


def paired_t(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    if np.allclose(diff, 0):
        return 0.0, 0.0, 1.0
    t, p = stats.ttest_rel(a, b)
    return float(np.mean(diff)), float(t), float(p)


def summarize(runs):
    names = list(runs[0]["methods"].keys())
    agg = {
        "n_seeds": len(runs),
        "setting": runs[0]["setting"],
        "methods": {},
    }
    for name in names:
        vals = [r["methods"][name]["test_mse"] for r in runs]
        depths = [r["methods"][name]["mean_depth"] for r in runs]
        agg["methods"][name] = {
            "test_mse_mean": float(np.mean(vals)),
            "test_mse_sd": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
            "mean_depth_mean": float(np.nanmean(depths)) if np.any(np.isfinite(depths)) else float("nan"),
            "mean_depth_sd": float(np.nanstd(depths, ddof=1)) if len(vals) > 1 and np.any(np.isfinite(depths)) else 0.0,
        }
    comparisons = [
        ("full_diagnostic", "fixed_depth"),
        ("full_diagnostic", "validation_stop"),
        ("full_diagnostic", "residual_threshold"),
        ("full_diagnostic", "residual_improve"),
        ("leftover_cmi", "fixed_depth"),
        ("leftover_cmi", "residual_threshold"),
        ("later_cmi", "fixed_depth"),
        ("oracle", "fixed_depth"),
        ("full_diagnostic_skip", "fixed_depth_skip"),
        ("full_diagnostic_skip", "validation_stop_skip"),
        ("full_diagnostic_skip", "residual_threshold_skip"),
        ("leftover_cmi_skip", "skip_all_hops"),
        ("skip_all_hops", "fixed_depth"),
        ("skip_all_hops", "oracle_skip"),
        ("joint_diagnostic", "fixed_depth"),
        ("joint_diagnostic", "fixed_moments"),
        ("joint_diagnostic", "validation_stop"),
        ("joint_diagnostic", "residual_threshold"),
        ("fixed_moments", "fixed_depth"),
        ("joint_oracle", "fixed_moments"),
    ]
    for a, b in comparisons:
        d, t, p = paired_t(
            [r["methods"][a]["test_mse"] for r in runs],
            [r["methods"][b]["test_mse"] for r in runs],
        )
        agg[f"{a}_minus_{b}"] = {"diff": d, "t": t, "p": p}
    agg["mean_degree"] = float(np.mean([r["mean_degree"] for r in runs]))
    agg["window_purity"] = float(np.mean([r["window_purity"] for r in runs]))
    agg["fixed_k"] = [int(r["fixed_k"]) for r in runs]
    agg["validation_stop_k"] = [int(r["validation_stop_k"]) for r in runs]
    agg["fixed_k_skip"] = [int(r["fixed_k_skip"]) for r in runs]
    agg["rank"] = {
        key: float(np.nanmean([r["rank"][key] for r in runs])) for key in runs[0]["rank"]
    }
    agg["rank_sd"] = {
        key: float(np.nanstd([r["rank"][key] for r in runs], ddof=1))
        for key in runs[0]["rank"]
    }
    kind_names = list(runs[0]["kind_best_depth"].keys())
    agg["kind_best_depth"] = {
        key: float(np.mean([r["kind_best_depth"][key] for r in runs])) for key in kind_names
    }
    agg["hop_test_mse"] = [
        float(np.mean([r["hop_test_mse"][h] for r in runs])) for h in range(MAX_HOP + 1)
    ]
    agg["skip_hop_test_mse"] = [
        float(np.mean([r["skip_hop_test_mse"][h] for r in runs])) for h in range(MAX_HOP + 1)
    ]
    agg["kind_hop_mse"] = {
        name: [
            float(np.mean([r["kind_hop_mse"][name][h] for r in runs]))
            for h in range(MAX_HOP + 1)
        ]
        for name in kind_names
    }
    agg["hop0_leftover"] = {
        key: float(np.mean([r["hop0_leftover"][key] for r in runs])) for key in kind_names
    }
    agg["hop0_later_cmi"] = {
        key: float(np.mean([r["hop0_later_cmi"][key] for r in runs])) for key in kind_names
    }
    agg["hop0_uncertainty"] = {
        key: float(np.mean([r["hop0_uncertainty"][key] for r in runs])) for key in kind_names
    }
    agg["hop0_moment_cmi"] = {
        key: float(np.mean([r["hop0_moment_cmi"][key] for r in runs])) for key in kind_names
    }
    return agg


def write_summary(path, blocks, elapsed):
    lines = ["# Idea 29 retest summary", "", f"CPU seconds: {elapsed:.1f}", ""]
    for title, agg in blocks:
        lines.append(f"## setting={title}")
        lines.append("")
        lines.append(
            f"mean degree {agg['mean_degree']:.2f}, window purity {agg['window_purity']:.3f}"
        )
        lines.append(f"fixed_k {agg['fixed_k']}, validation_stop_k {agg['validation_stop_k']}")
        lines.append(
            "no-skip hop test MSE: "
            + ", ".join(f"h{h} {v:.3f}" for h, v in enumerate(agg["hop_test_mse"]))
        )
        lines.append(
            "skip hop test MSE: "
            + ", ".join(f"h{h} {v:.3f}" for h, v in enumerate(agg["skip_hop_test_mse"]))
        )
        for name, curve in agg["kind_hop_mse"].items():
            lines.append(
                f"kind {name} hop MSE: " + ", ".join(f"{v:.3f}" for v in curve)
            )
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
            if isinstance(row, dict) and "diff" in row:
                lines.append(
                    f"- {key}: diff {row['diff']:+.3f}, t = {row['t']:.2f}, p = {row['p']:.3f}"
                )
        lines.append("")
        lines.append(
            "rank AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in agg["rank"].items())
        )
        lines.append(
            "oracle mean depth: "
            + ", ".join(f"{k} {v:.2f}" for k, v in agg["kind_best_depth"].items())
        )
        lines.append(
            "hop0 leftover CMI: "
            + ", ".join(f"{k} {v:.3f}" for k, v in agg["hop0_leftover"].items())
        )
        lines.append(
            "hop0 later CMI: "
            + ", ".join(f"{k} {v:.3f}" for k, v in agg["hop0_later_cmi"].items())
        )
        lines.append(
            "hop0 uncertainty: "
            + ", ".join(f"{k} {v:.3f}" for k, v in agg["hop0_uncertainty"].items())
        )
        lines.append(
            "hop0 moment CMI: "
            + ", ".join(f"{k} {v:.3f}" for k, v in agg["hop0_moment_cmi"].items())
        )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--out", type=str, default=str(Path(__file__).resolve().parent / "results")
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.seeds if not args.pilot else min(2, args.seeds)))
    t0 = time.time()
    blocks_runs = {}
    settings = ("compromise",) if args.pilot else ("compromise", "moments", "random")
    for setting in settings:
        offset = 0 if setting != "random" else 100
        print(f"running {setting} seeds {seeds}", flush=True)
        blocks_runs[setting] = [run_one(offset + seed, setting=setting) for seed in seeds]
        print(f"  done {setting}", flush=True)
    elapsed = time.time() - t0
    blocks = [(setting, summarize(runs)) for setting, runs in blocks_runs.items()]
    payload = {"elapsed_sec": elapsed, "runs": blocks_runs}
    aggregate = {"elapsed_sec": elapsed}
    for setting, agg in blocks:
        aggregate[setting] = agg
    (out / "runs.json").write_text(json.dumps(payload, indent=2))
    (out / "aggregate.json").write_text(json.dumps(aggregate, indent=2))
    write_summary(out / "summary.md", blocks, elapsed)
    print(f"elapsed {elapsed:.1f}s")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
