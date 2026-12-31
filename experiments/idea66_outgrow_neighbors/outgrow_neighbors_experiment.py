#!/usr/bin/env python3
"""Idea 66: when does extra message passing stop helping a node?

Non-spatial stochastic block graphs. No coordinates.
CPU, numpy/scipy only.

A node is private-signal or shared-signal. Private nodes are hurt by
neighborhood averaging; shared nodes need it. Local linear heads and
local Gaussian CMI are estimated on graph-hop windows from training
labels only, then used to choose a propagation depth per node.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy import stats


DEPTHS = (0, 1, 2, 3, 4)
WINDOW = 16
MIN_TRAIN = 8
MAX_HOP = 1
RIDGE_GRID = (0.3, 1.0, 3.0, 10.0)


def sbm_graph(rng, n_comm=8, n_per=64, p_in=0.30, p_out=0.004):
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    same = comm[:, None] == comm[None, :]
    rnd = rng.random((n, n))
    upper = np.triu(rnd < np.where(same, p_in, p_out), 1)
    adj_mat = upper.astype(np.float64)
    adj_mat = adj_mat + adj_mat.T
    # drop isolates onto a within-community partner
    deg = adj_mat.sum(1)
    for i in np.flatnonzero(deg == 0):
        mates = np.flatnonzero(comm == comm[i])
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj_mat[i, j] = adj_mat[j, i] = 1.0
    return adj_mat, comm


def random_regimes(rng, n):
    regime = np.zeros(n, dtype=int)
    regime[rng.choice(n, size=n // 2, replace=False)] = 1
    return regime


def make_problem(seed, align, nonlinear=False):
    rng = np.random.default_rng(seed)
    adj_mat, comm = sbm_graph(rng)
    n = adj_mat.shape[0]
    adj = [np.flatnonzero(adj_mat[i]).astype(int) for i in range(n)]
    if align == "patch":
        # Regime is constant on SBM communities: a non-spatial local mechanism.
        n_comm = int(comm.max() + 1)
        comm_regime = np.zeros(n_comm, dtype=int)
        comm_regime[rng.choice(n_comm, size=n_comm // 2, replace=False)] = 1
        regime = comm_regime[comm]
    elif align == "random":
        regime = random_regimes(rng, n)
    else:
        raise ValueError(align)

    proto = rng.normal(size=(comm.max() + 1, 3))
    private = rng.normal(size=(n, 3))
    shared = proto[comm]
    wp = np.array([1.15, -0.95, 0.70])
    wu = np.array([1.05, -0.85, 0.65])

    x = np.zeros((n, 8), dtype=np.float64)
    x[:, 0:3] = private + rng.normal(scale=0.28, size=(n, 3))
    shared_noise = np.where(regime == 1, 0.95, 0.40)
    x[:, 3:6] = shared + rng.normal(scale=shared_noise[:, None], size=(n, 3))
    x[:, 6:8] = rng.normal(size=(n, 2))

    y = np.empty(n, dtype=np.float64)
    priv = regime == 0
    shar = ~priv
    if nonlinear:
        y[priv] = np.sin(1.3 * private[priv, 0]) + 0.55 * private[priv, 1] - 0.35 * private[priv, 2]
        y[shar] = np.sin(1.4 * shared[shar, 0]) + 0.50 * shared[shar, 1] - 0.30 * shared[shar, 2]
    else:
        y[priv] = private[priv] @ wp
        y[shar] = shared[shar] @ wu
    y = y + rng.normal(scale=0.28, size=n)

    deg = adj_mat.sum(1)
    p = (adj_mat + np.eye(n)) / (deg + 1.0)[:, None]
    hops = [x]
    for _ in range(max(DEPTHS)):
        hops.append(p @ hops[-1])
    return {
        "rng": rng,
        "adj_mat": adj_mat,
        "adj": adj,
        "comm": comm,
        "regime": regime,
        "x": x,
        "y": y,
        "hops": hops,
        "n": n,
    }


def split_indices(rng, n, train_frac):
    idx = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(0.20 * n))
    train = idx[:n_train]
    val = idx[n_train : n_train + n_val]
    test = idx[n_train + n_val :]
    return train, val, test


def ridge_fit(z, y, lam):
    zb = np.column_stack([np.ones(len(z)), z])
    gram = zb.T @ zb
    d = gram.shape[0]
    gram.flat[:: d + 1] += lam
    gram[0, 0] -= lam
    coef = np.linalg.solve(gram, zb.T @ y)
    return coef


def ridge_predict(z, coef):
    return np.column_stack([np.ones(len(z)), z]) @ coef


def choose_lam(z, y, train, val):
    best = None
    for lam in RIDGE_GRID:
        coef = ridge_fit(z[train], y[train], lam)
        mse = float(np.mean((ridge_predict(z[val], coef) - y[val]) ** 2))
        if best is None or mse < best[0]:
            best = (mse, lam, coef)
    return best[1], best[2]


def fit_depth_models(hops, y, train, val, skip):
    models = []
    for k in DEPTHS:
        if skip:
            z = np.concatenate(hops[: k + 1], axis=1)
        else:
            z = hops[k]
        lam, coef = choose_lam(z, y, train, val)
        pred = ridge_predict(z, coef)
        # predictive scale from training residuals
        resid = y[train] - pred[train]
        sigma2 = float(np.mean(resid ** 2))
        zb = np.column_stack([np.ones(len(train)), z[train]])
        gram = zb.T @ zb
        d = gram.shape[0]
        gram.flat[:: d + 1] += lam
        gram[0, 0] -= lam
        inv = np.linalg.inv(gram)
        models.append(
            {
                "k": k,
                "z": z,
                "lam": lam,
                "coef": coef,
                "pred": pred,
                "sigma2": sigma2,
                "inv": inv,
            }
        )
    return models


def predictive_std(model, nodes):
    z = model["z"][nodes]
    zb = np.column_stack([np.ones(len(nodes)), z])
    # ridge predictive variance ignores the small intercept unpenalized tweak; adequate as a rank score
    lev = np.einsum("ij,jk,ik->i", zb, model["inv"], zb)
    return np.sqrt(np.maximum(model["sigma2"] * (1.0 + lev), 1e-12))


def hop_distances(adj, n):
    """Hop distance from every source. Unreachable nodes get n+1."""
    all_dist = []
    for src in range(n):
        dist = np.full(n, -1, dtype=int)
        dist[src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    q.append(int(v))
        dist[dist < 0] = n + 1
        all_dist.append(dist)
    return all_dist


def window_train_nodes(dist_i, train_mask, window=WINDOW, min_train=MIN_TRAIN, max_hop=MAX_HOP):
    """Training nodes inside a hop ball, nearest first, capped at `window`."""
    n = len(dist_i)
    order = np.lexsort((np.arange(n), dist_i))
    chosen = []
    for hop_limit in (max_hop, max_hop + 1, n + 1):
        chosen = []
        for j in order:
            if dist_i[j] > hop_limit:
                break
            if train_mask[j]:
                chosen.append(int(j))
                if len(chosen) >= window:
                    break
        if len(chosen) >= min_train:
            break
    return np.asarray(chosen, dtype=int)


def local_ridge_mse(z, y, nodes, lam=1.0):
    if len(nodes) < 8:
        return np.nan
    # leave-one-out is expensive; use 2-fold on the window
    if len(nodes) < 12:
        coef = ridge_fit(z[nodes], y[nodes], lam)
        pred = ridge_predict(z[nodes], coef)
        return float(np.mean((pred - y[nodes]) ** 2))
    mid = len(nodes) // 2
    folds = (nodes[:mid], nodes[mid:])
    errs = []
    for a, b in ((0, 1), (1, 0)):
        tr, te = folds[a], folds[b]
        coef = ridge_fit(z[tr], y[tr], lam)
        pred = ridge_predict(z[te], coef)
        errs.append(np.mean((pred - y[te]) ** 2))
    return float(np.mean(errs))


def residualize(target, features, lam=1.0):
    coef = ridge_fit(features, target, lam)
    return target - ridge_predict(features, coef)


def local_cmi_score(y, z_cur, z_next, nodes, lam=1.0):
    """Gaussian residual CMI proxy: R^2 of next-hop features after conditioning on current features."""
    if len(nodes) < 10:
        return np.nan
    yy = y[nodes]
    cur = z_cur[nodes]
    nxt = z_next[nodes]
    ry = residualize(yy, cur, lam)
    # residualize each next feature
    rn = np.column_stack([residualize(nxt[:, j], cur, lam) for j in range(nxt.shape[1])])
    # drop near-constant residual columns
    sd = rn.std(0)
    keep = sd > 1e-8
    if not np.any(keep) or ry.std() < 1e-8:
        return 0.0
    rn = rn[:, keep]
    coef = ridge_fit(rn, ry, lam)
    fitted = ridge_predict(rn, coef)
    ss_tot = float(np.sum((ry - ry.mean()) ** 2))
    ss_res = float(np.sum((ry - fitted) ** 2))
    r2 = 0.0 if ss_tot < 1e-12 else max(0.0, 1.0 - ss_res / ss_tot)
    r2 = min(r2, 0.999)
    return float(-0.5 * np.log(1.0 - r2))


def local_head_gain(y, z_cur, z_next, nodes):
    mse_cur = local_ridge_mse(z_cur, y, nodes)
    # incremental representation: current hop features plus next hop features
    z_both = np.concatenate([z_cur, z_next], axis=1)
    mse_next = local_ridge_mse(z_both, y, nodes)
    if not np.isfinite(mse_cur) or not np.isfinite(mse_next):
        return np.nan
    return float(mse_cur - mse_next)


def compute_local_scores(problem, train, order, skip):
    n = problem["n"]
    y = problem["y"]
    hops = problem["hops"]
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train] = True
    head = np.full((n, max(DEPTHS)), np.nan)
    cmi = np.full((n, max(DEPTHS)), np.nan)
    self_mse = np.full(n, np.nan)
    purity = np.full(n, np.nan)
    regime = problem["regime"]
    windows = []
    for i in range(n):
        nodes = window_train_nodes(order[i], train_mask)
        windows.append(nodes)
        if len(nodes):
            purity[i] = float(np.mean(regime[nodes] == regime[i]))
            self_mse[i] = local_ridge_mse(hops[0], y, nodes)
        for k in range(max(DEPTHS)):
            if skip:
                z_cur = np.concatenate(hops[: k + 1], axis=1)
                z_next = hops[k + 1]
            else:
                z_cur = hops[k]
                z_next = hops[k + 1]
            head[i, k] = local_head_gain(y, z_cur, z_next, nodes)
            cmi[i, k] = local_cmi_score(y, z_cur, z_next, nodes)
    return head, cmi, self_mse, purity, windows


def mse_on(pred, y, idx):
    return float(np.mean((pred[idx] - y[idx]) ** 2))


def apply_depth_choice(models, choice):
    pred = np.empty(len(choice), dtype=np.float64)
    for k in DEPTHS:
        mask = choice == k
        if np.any(mask):
            pred[mask] = models[k]["pred"][mask]
    return pred


def select_by_threshold(score_steps, tau, direction):
    """Start at depth 0. Continue while the step score says the next hop helps.

    direction='high': continue if score > tau
    direction='low': continue if score < tau  (used for some uncertainty variants)
    """
    n, n_steps = score_steps.shape
    choice = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    for k in range(n_steps):
        s = score_steps[:, k]
        if direction == "high":
            go = active & np.isfinite(s) & (s > tau)
        else:
            go = active & np.isfinite(s) & (s < tau)
        choice[go] = k + 1
        active = go
    return choice


def tune_threshold(score_steps, models, y, val, direction):
    vals = score_steps[val].ravel()
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        choice = np.zeros(len(y), dtype=int)
        return 0.0, choice, mse_on(models[0]["pred"], y, val)
    qs = np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 19)))
    # also allow "never continue" and "always continue" via extreme thresholds
    if direction == "high":
        candidates = np.concatenate([[vals.max() + 1e-6], qs, [vals.min() - 1e-6]])
    else:
        candidates = np.concatenate([[vals.min() - 1e-6], qs, [vals.max() + 1e-6]])
    best = None
    for tau in candidates:
        choice = select_by_threshold(score_steps, float(tau), direction)
        pred = apply_depth_choice(models, choice)
        mse = mse_on(pred, y, val)
        if best is None or mse < best[0]:
            best = (mse, float(tau), choice)
    return best[1], best[2], best[0]


def binary_route(score, tau, self_pred, gnn_pred, direction):
    """direction 'low': use self prediction when score < tau, else GNN.
    direction 'high': use self prediction when score > tau, else GNN.
    """
    if direction == "low":
        use_self = np.isfinite(score) & (score < tau)
    else:
        use_self = np.isfinite(score) & (score > tau)
    # missing scores fall back to GNN
    pred = np.where(use_self, self_pred, gnn_pred)
    return pred, use_self


def tune_binary(score, self_pred, gnn_pred, y, val, direction):
    vals = score[val]
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.0, gnn_pred, mse_on(gnn_pred, y, val)
    qs = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, 21)))
    best = None
    for tau in qs:
        pred, _ = binary_route(score, float(tau), self_pred, gnn_pred, direction)
        mse = mse_on(pred, y, val)
        if best is None or mse < best[0]:
            best = (mse, float(tau), pred)
    # also pure self and pure gnn already included as quantile extremes, approximately
    for pred in (self_pred, gnn_pred):
        mse = mse_on(pred, y, val)
        if mse < best[0]:
            best = (mse, best[1], pred)
    return best[1], best[2], best[0]


def auroc(score, label):
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=int)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    pos = score[label == 1]
    neg = score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # Mann-Whitney
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def spearman(score, target):
    score = np.asarray(score, dtype=float)
    target = np.asarray(target, dtype=float)
    ok = np.isfinite(score) & np.isfinite(target)
    if ok.sum() < 5:
        return np.nan
    if np.std(score[ok]) < 1e-12 or np.std(target[ok]) < 1e-12:
        return np.nan
    return float(stats.spearmanr(score[ok], target[ok]).statistic)


def oracle_choice(models, y):
    err = np.stack([(m["pred"] - y) ** 2 for m in models], axis=1)
    return err.argmin(1)


def run_one(seed, align, train_frac, skip, nonlinear=False):
    problem = make_problem(seed, align, nonlinear=nonlinear)
    rng = problem["rng"]
    y = problem["y"]
    n = problem["n"]
    train, val, test = split_indices(rng, n, train_frac)
    models = fit_depth_models(problem["hops"], y, train, val, skip=skip)
    order = hop_distances(problem["adj"], n)
    head, cmi, self_mse, purity, _windows = compute_local_scores(problem, train, order, skip=skip)

    # uncertainty step score: high predictive std at current depth => continue
    unc = np.column_stack([predictive_std(models[k], np.arange(n)) for k in range(max(DEPTHS))])

    fixed_val = [mse_on(m["pred"], y, val) for m in models]
    best_fixed = int(np.argmin(fixed_val))
    fixed_pred = models[best_fixed]["pred"]

    head_tau, head_choice, _ = tune_threshold(head, models, y, val, "high")
    cmi_tau, cmi_choice, _ = tune_threshold(cmi, models, y, val, "high")
    unc_tau, unc_choice, _ = tune_threshold(unc, models, y, val, "high")

    head_pred = apply_depth_choice(models, head_choice)
    cmi_pred = apply_depth_choice(models, cmi_choice)
    unc_pred = apply_depth_choice(models, unc_choice)

    # binary: outgrow the graph or take the validation-selected fixed GNN
    # local head "already sufficient" score: negative gain of the first hop, i.e. stop if gain small
    # uncertainty binary: low depth-0 std => use self model
    self_pred = models[0]["pred"]
    gnn_pred = fixed_pred
    # For binary local scores, larger first-hop gain means do NOT use self.
    # use_self when score is low. tune_binary direction low.
    head0 = head[:, 0]
    cmi0 = cmi[:, 0]
    unc0 = predictive_std(models[0], np.arange(n))
    _, head_bin_pred, _ = tune_binary(head0, self_pred, gnn_pred, y, val, "low")
    _, cmi_bin_pred, _ = tune_binary(cmi0, self_pred, gnn_pred, y, val, "low")
    _, unc_bin_pred, _ = tune_binary(unc0, self_pred, gnn_pred, y, val, "low")

    # local self head prediction, routed by the same first-hop scores
    local_self = np.full(n, np.nan)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train] = True
    z0 = problem["hops"][0]
    for i in range(n):
        nodes = window_train_nodes(order[i], train_mask)
        if len(nodes) >= 8:
            coef = ridge_fit(z0[nodes], y[nodes], 1.0)
            local_self[i] = float(ridge_predict(z0[i : i + 1], coef)[0])
        else:
            local_self[i] = self_pred[i]
    _, head_local_pred, _ = tune_binary(head0, local_self, gnn_pred, y, val, "low")
    _, cmi_local_pred, _ = tune_binary(cmi0, local_self, gnn_pred, y, val, "low")
    # High local self-fit error means the node's own features do not explain y.
    _, selfmse_local_pred, _ = tune_binary(self_mse, local_self, gnn_pred, y, val, "low")
    _, selfmse_bin_pred, _ = tune_binary(self_mse, self_pred, gnn_pred, y, val, "low")

    ora = oracle_choice(models, y)
    ora_pred = apply_depth_choice(models, ora)

    err = np.stack([(m["pred"] - y) ** 2 for m in models], axis=1)
    help0 = (err[:, 1] < err[:, 0]).astype(int)
    gain0 = err[:, 0] - err[:, 1]
    help_fixed = (err[:, best_fixed] < err[:, 0]).astype(int) if best_fixed > 0 else help0
    gain_fixed = err[:, 0] - err[:, best_fixed]
    # extra hop stops helping at the validation-selected fixed depth, if that depth > 0
    stop_k = best_fixed if best_fixed > 0 else 1
    prev = max(stop_k - 1, 0)
    help_mid = (err[:, stop_k] < err[:, prev]).astype(int) if stop_k != prev else help0

    regime = problem["regime"]
    out = {
        "seed": seed,
        "align": align,
        "train_frac": train_frac,
        "skip": skip,
        "nonlinear": nonlinear,
        "n": n,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "private_frac": float(np.mean(regime == 0)),
        "mean_degree": float(problem["adj_mat"].sum(1).mean()),
        "window_purity_test": float(np.nanmean(purity[test])),
        "best_fixed_depth": best_fixed,
        "mse_fixed": {str(k): mse_on(models[k]["pred"], y, test) for k in DEPTHS},
        "mse_best_fixed": mse_on(fixed_pred, y, test),
        "mse_depth0": mse_on(self_pred, y, test),
        "mse_head_depth": mse_on(head_pred, y, test),
        "mse_cmi_depth": mse_on(cmi_pred, y, test),
        "mse_unc_depth": mse_on(unc_pred, y, test),
        "mse_head_binary": mse_on(head_bin_pred, y, test),
        "mse_cmi_binary": mse_on(cmi_bin_pred, y, test),
        "mse_unc_binary": mse_on(unc_bin_pred, y, test),
        "mse_head_local": mse_on(head_local_pred, y, test),
        "mse_cmi_local": mse_on(cmi_local_pred, y, test),
        "mse_selfmse_local": mse_on(selfmse_local_pred, y, test),
        "mse_selfmse_binary": mse_on(selfmse_bin_pred, y, test),
        "mse_local_self": mse_on(local_self, y, test),
        "mse_oracle": mse_on(ora_pred, y, test),
        "mean_depth_head": float(head_choice[test].mean()),
        "mean_depth_cmi": float(cmi_choice[test].mean()),
        "mean_depth_unc": float(unc_choice[test].mean()),
        "auroc_head_help0": auroc(head0[test], help0[test]),
        "auroc_cmi_help0": auroc(cmi0[test], help0[test]),
        "auroc_unc_help0": auroc(unc0[test], help0[test]),
        "auroc_selfmse_help0": auroc(self_mse[test], help0[test]),
        "auroc_head_helpfixed": auroc(head0[test], help_fixed[test]),
        "auroc_cmi_helpfixed": auroc(cmi0[test], help_fixed[test]),
        "auroc_unc_helpfixed": auroc(unc0[test], help_fixed[test]),
        "auroc_selfmse_helpfixed": auroc(self_mse[test], help_fixed[test]),
        "spearman_head_gain0": spearman(head0[test], gain0[test]),
        "spearman_cmi_gain0": spearman(cmi0[test], gain0[test]),
        "spearman_unc_gain0": spearman(unc0[test], gain0[test]),
        "spearman_head_gainfixed": spearman(head0[test], gain_fixed[test]),
        "spearman_cmi_gainfixed": spearman(cmi0[test], gain_fixed[test]),
        "spearman_unc_gainfixed": spearman(unc0[test], gain_fixed[test]),
        "frac_helpfixed_test": float(help_fixed[test].mean()),
        "frac_helpfixed_private": float(help_fixed[test][regime[test] == 0].mean()) if np.any(regime[test] == 0) else np.nan,
        "frac_helpfixed_shared": float(help_fixed[test][regime[test] == 1].mean()) if np.any(regime[test] == 1) else np.nan,
        "frac_help0_test": float(help0[test].mean()),
        "frac_help0_private": float(help0[test][regime[test] == 0].mean()) if np.any(regime[test] == 0) else np.nan,
        "frac_help0_shared": float(help0[test][regime[test] == 1].mean()) if np.any(regime[test] == 1) else np.nan,
        "mse_fixed_private": mse_on(fixed_pred, y, test[regime[test] == 0]),
        "mse_fixed_shared": mse_on(fixed_pred, y, test[regime[test] == 1]),
        "mse_depth0_private": mse_on(self_pred, y, test[regime[test] == 0]),
        "mse_depth0_shared": mse_on(self_pred, y, test[regime[test] == 1]),
        "head_tau": head_tau,
        "cmi_tau": cmi_tau,
        "unc_tau": unc_tau,
        "stop_probe_k": int(stop_k),
        "frac_help_mid": float(help_mid[test].mean()),
    }
    # regime-wise AUROC of head
    for name, mask_val in (("private", 0), ("shared", 1)):
        m = test[regime[test] == mask_val]
        out[f"auroc_head_help0_{name}"] = auroc(head0[m], help0[m])
    return out


def mean_sd(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), sd


def paired(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    if len(d) < 2 or np.allclose(d, d[0]):
        t = np.nan
        p = np.nan
    else:
        t_res = stats.ttest_rel(a, b)
        t = float(t_res.statistic)
        p = float(t_res.pvalue)
    return float(d.mean()), float(d.std(ddof=1)) if len(d) > 1 else 0.0, t, p


def fmt(mean, sd):
    if not np.isfinite(mean):
        return "NA"
    return f"{mean:.3f} ± {sd:.3f}"


def summarize(rows, title):
    keys = [
        "mse_best_fixed",
        "mse_depth0",
        "mse_unc_depth",
        "mse_head_depth",
        "mse_cmi_depth",
        "mse_unc_binary",
        "mse_head_binary",
        "mse_cmi_binary",
        "mse_head_local",
        "mse_cmi_local",
        "mse_selfmse_local",
        "mse_selfmse_binary",
        "mse_local_self",
        "mse_oracle",
        "auroc_head_help0",
        "auroc_cmi_help0",
        "auroc_unc_help0",
        "auroc_selfmse_help0",
        "auroc_head_helpfixed",
        "auroc_cmi_helpfixed",
        "auroc_unc_helpfixed",
        "auroc_selfmse_helpfixed",
        "spearman_head_gain0",
        "spearman_cmi_gain0",
        "spearman_unc_gain0",
        "spearman_head_gainfixed",
        "spearman_cmi_gainfixed",
        "spearman_unc_gainfixed",
        "window_purity_test",
        "frac_help0_test",
        "frac_help0_private",
        "frac_help0_shared",
        "frac_helpfixed_test",
        "frac_helpfixed_private",
        "frac_helpfixed_shared",
        "mean_depth_head",
        "mean_depth_cmi",
        "mean_depth_unc",
        "mse_depth0_private",
        "mse_depth0_shared",
        "mse_fixed_private",
        "mse_fixed_shared",
    ]
    lines = [f"## {title}", ""]
    lines.append("| metric | mean ± sd |")
    lines.append("|---|---:|")
    stats_map = {}
    for key in keys:
        mu, sd = mean_sd([r[key] for r in rows])
        stats_map[key] = (mu, sd)
        lines.append(f"| {key} | {fmt(mu, sd)} |")
    lines.append("")
    depths = [r["best_fixed_depth"] for r in rows]
    lines.append(f"validation-selected fixed depth: {depths}")
    lines.append("")
    comparisons = [
        ("head_depth_vs_fixed", "mse_head_depth", "mse_best_fixed"),
        ("cmi_depth_vs_fixed", "mse_cmi_depth", "mse_best_fixed"),
        ("unc_depth_vs_fixed", "mse_unc_depth", "mse_best_fixed"),
        ("head_depth_vs_unc", "mse_head_depth", "mse_unc_depth"),
        ("cmi_depth_vs_unc", "mse_cmi_depth", "mse_unc_depth"),
        ("head_binary_vs_fixed", "mse_head_binary", "mse_best_fixed"),
        ("cmi_binary_vs_fixed", "mse_cmi_binary", "mse_best_fixed"),
        ("unc_binary_vs_fixed", "mse_unc_binary", "mse_best_fixed"),
        ("head_binary_vs_unc_binary", "mse_head_binary", "mse_unc_binary"),
        ("cmi_binary_vs_unc_binary", "mse_cmi_binary", "mse_unc_binary"),
        ("head_local_vs_fixed", "mse_head_local", "mse_best_fixed"),
        ("cmi_local_vs_fixed", "mse_cmi_local", "mse_best_fixed"),
        ("selfmse_local_vs_fixed", "mse_selfmse_local", "mse_best_fixed"),
        ("head_local_vs_unc_binary", "mse_head_local", "mse_unc_binary"),
        ("cmi_local_vs_unc_binary", "mse_cmi_local", "mse_unc_binary"),
        ("selfmse_local_vs_unc_binary", "mse_selfmse_local", "mse_unc_binary"),
        ("local_self_vs_fixed", "mse_local_self", "mse_best_fixed"),
        ("oracle_vs_fixed", "mse_oracle", "mse_best_fixed"),
    ]
    lines.append("| comparison (negative means first MSE is lower) | mean diff | sd | t | p |")
    lines.append("|---|---:|---:|---:|---:|")
    comp_map = {}
    for name, a, b in comparisons:
        diff, sd, t, p = paired([r[a] for r in rows], [r[b] for r in rows])
        comp_map[name] = {"diff": diff, "sd": sd, "t": t, "p": p}
        lines.append(f"| {name} | {diff:.4f} | {sd:.4f} | {t:.2f} | {p:.4f} |")
    lines.append("")
    return "\n".join(lines), stats_map, comp_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--train-frac", type=float, default=0.50)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = [
        ("patch", False, False, args.train_frac),
        ("random", False, False, args.train_frac),
        ("patch", True, False, args.train_frac),
        ("patch", False, True, args.train_frac),
        ("patch", False, False, 0.25),
    ]
    all_rows = []
    t0 = time.time()
    for align, skip, nonlinear, train_frac in settings:
        for seed in range(args.seeds):
            row = run_one(seed, align, train_frac, skip, nonlinear=nonlinear)
            all_rows.append(row)
            print(
                f"{align} skip={int(skip)} nl={int(nonlinear)} train={train_frac:.2f} "
                f"seed={seed} fixed={row['mse_best_fixed']:.3f} "
                f"head={row['mse_head_depth']:.3f} cmi={row['mse_cmi_depth']:.3f} "
                f"unc={row['mse_unc_depth']:.3f} auroc_head={row['auroc_head_help0']:.3f}",
                flush=True,
            )
    elapsed = time.time() - t0

    blocks = []
    packed = {"elapsed_sec": elapsed, "seeds": args.seeds, "settings": {}}
    labels = [
        ("patch", False, False, args.train_frac, "patch, no-skip, linear, train 50%"),
        ("random", False, False, args.train_frac, "random regimes, no-skip, linear, train 50%"),
        ("patch", True, False, args.train_frac, "patch, skip readout, linear, train 50%"),
        ("patch", False, True, args.train_frac, "patch, no-skip, nonlinear, train 50%"),
        ("patch", False, False, 0.25, "patch, no-skip, linear, train 25%"),
    ]
    summary_parts = [
        "# Idea 66 experiment summary",
        "",
        f"seeds = {args.seeds}, elapsed_sec = {elapsed:.1f}",
        "",
    ]
    for align, skip, nonlinear, train_frac, title in labels:
        rows = [
            r
            for r in all_rows
            if r["align"] == align
            and r["skip"] == skip
            and r["nonlinear"] == nonlinear
            and abs(r["train_frac"] - train_frac) < 1e-9
        ]
        text, stats_map, comp_map = summarize(rows, title)
        summary_parts.append(text)
        packed["settings"][title] = {"stats": stats_map, "comparisons": comp_map, "n": len(rows)}

    summary = "\n".join(summary_parts)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    (out_dir / "runs.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    (out_dir / "aggregate.json").write_text(json.dumps(packed, indent=2), encoding="utf-8")
    print(summary)
    print(f"elapsed_sec {elapsed:.1f}")


if __name__ == "__main__":
    main()
