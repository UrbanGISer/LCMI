#!/usr/bin/env python3
"""Idea 51: hop-wise information gain and forgetting in message passing.

Non-spatial stochastic block graphs. No coordinates.
CPU, numpy/scipy only.

Message passing is the linear smoother H_k = P^k X. A ridge readout on
H_k is the no-skip depth-k model. A skip readout sees [H_0, ..., H_k].
Local linear heads and local Gaussian CMI are estimated hop by hop on
graph-hop windows from training labels. The question is whether those
curves show information that is gained and then lost, and whether the
hop they mark matches the hop where prediction gets worse, better than
Dirichlet energy, MAD, or effective rank.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy import stats


MAX_HOP = 8
WINDOW = 40
MIN_TRAIN = 16
RIDGE = 1.0
N_FOLDS = 2


def sbm_graph(rng, n_comm=8, n_per=64, p_in=0.08, p_out=0.003):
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


def all_pairs_hops(adj):
    n = len(adj)
    dist = np.full((n, n), 10**6, dtype=np.int32)
    for src in range(n):
        dist[src, src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            du = dist[src, u]
            for v in adj[u]:
                if dist[src, v] > du + 1:
                    dist[src, v] = du + 1
                    q.append(v)
    return dist


def coverage_curve(dist, max_hop):
    n = dist.shape[0]
    out = []
    for k in range(max_hop + 1):
        out.append(float(np.mean(dist <= k) ))
    # mean fraction of nodes within k hops, including self
    frac = []
    for k in range(max_hop + 1):
        frac.append(float(np.mean((dist <= k).sum(axis=1) / n)))
    return frac


def make_problem(seed, task):
    rng = np.random.default_rng(seed)
    adj_mat, comm = sbm_graph(rng)
    n = adj_mat.shape[0]
    adj = [np.flatnonzero(adj_mat[i]).astype(int) for i in range(n)]
    n_comm = int(comm.max() + 1)

    proto = rng.normal(size=(n_comm, 2))
    # separate community means so cross-community mixing hurts
    proto = proto + np.linspace(-1.4, 1.4, n_comm)[:, None]
    private = rng.normal(size=(n, 2))
    wc = np.array([1.05, -0.85])
    wp = np.array([0.95, -0.70])

    x = np.zeros((n, 6), dtype=np.float64)
    x[:, 0:2] = proto[comm] + rng.normal(scale=0.95, size=(n, 2))
    x[:, 2:4] = private + rng.normal(scale=0.22, size=(n, 2))
    x[:, 4:6] = rng.normal(size=(n, 2))

    community_signal = proto[comm] @ wc
    private_signal = private @ wp
    if task == "both":
        y = 1.15 * community_signal + 0.70 * private_signal
    elif task == "community":
        y = 1.25 * community_signal
    elif task == "private":
        y = 1.25 * private_signal
    elif task == "long":
        # signal lives in a 3-hop community average of a noisy channel
        y = 1.25 * community_signal
    else:
        raise ValueError(task)
    y = y + rng.normal(scale=0.30, size=n)

    deg = adj_mat.sum(1)
    p = (adj_mat + np.eye(n)) / (deg + 1.0)[:, None]
    hops = [x.copy()]
    for _ in range(MAX_HOP):
        hops.append(p @ hops[-1])

    if task == "long":
        # replace the label with the 3-hop smoothed community signal, still generated
        # from the latent, not from the observed features
        smooth = community_signal.copy()
        for _ in range(3):
            smooth = p @ smooth
        y = 1.35 * smooth + rng.normal(scale=0.30, size=n)

    dist = all_pairs_hops(adj)
    return {
        "rng": rng,
        "adj_mat": adj_mat,
        "adj": adj,
        "comm": comm,
        "x": x,
        "y": y,
        "private": private,
        "community_signal": community_signal,
        "hops": hops,
        "dist": dist,
        "n": n,
        "p": p,
    }


def split_indices(rng, n, train_frac=0.50):
    idx = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(0.20 * n))
    train = idx[:n_train]
    val = idx[n_train : n_train + n_val]
    test = idx[n_train + n_val :]
    return train, val, test


def add_intercept(x):
    return np.concatenate([np.ones((x.shape[0], 1)), x], axis=1)


def ridge_fit(x, y, alpha=RIDGE):
    xb = add_intercept(x)
    d = xb.shape[1]
    reg = alpha * np.eye(d)
    reg[0, 0] = 0.0
    xtx = xb.T @ xb + reg
    try:
        w = np.linalg.solve(xtx, xb.T @ y)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(xtx, xb.T @ y, rcond=None)[0]
    return w


def ridge_predict(x, w):
    return add_intercept(x) @ w


def standardize_fit(x, idx):
    mu = x[idx].mean(axis=0)
    sd = x[idx].std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def apply_standardize(x, mu, sd):
    return (x - mu) / sd


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def r2_score(y, pred):
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def gaussian_mi(r2):
    r2 = float(np.clip(r2, 0.0, 0.999))
    return float(-0.5 * np.log(1.0 - r2))


def cv_r2(x, y, idx, alpha=RIDGE, folds=N_FOLDS, rng=None):
    idx = np.asarray(idx)
    if idx.size < MIN_TRAIN:
        return 0.0
    if rng is None:
        order = idx.copy()
    else:
        order = rng.permutation(idx)
    fold_id = np.arange(order.size) % folds
    pred = np.empty(order.size, dtype=np.float64)
    for f in range(folds):
        te = order[fold_id == f]
        tr = order[fold_id != f]
        if tr.size < 4 or te.size == 0:
            return 0.0
        mu, sd = standardize_fit(x, tr)
        w = ridge_fit(apply_standardize(x[tr], mu, sd), y[tr], alpha)
        pred[fold_id == f] = ridge_predict(apply_standardize(x[te], mu, sd), w)
    return r2_score(y[order], pred)


def fit_eval_mse(x, y, train, eval_idx, alpha=RIDGE):
    mu, sd = standardize_fit(x, train)
    w = ridge_fit(apply_standardize(x[train], mu, sd), y[train], alpha)
    pred = ridge_predict(apply_standardize(x[eval_idx], mu, sd), w)
    return mse(y[eval_idx], pred), pred


def residualize(target, cond, alpha=RIDGE):
    """Ridge residual of target on cond. target is 1d or 2d."""
    if cond.shape[1] == 0:
        if target.ndim == 1:
            return target - target.mean()
        return target - target.mean(axis=0, keepdims=True)
    mu, sd = standardize_fit(cond, np.arange(cond.shape[0]))
    cs = apply_standardize(cond, mu, sd)
    if target.ndim == 1:
        w = ridge_fit(cs, target, alpha)
        return target - ridge_predict(cs, w)
    cols = []
    for j in range(target.shape[1]):
        w = ridge_fit(cs, target[:, j], alpha)
        cols.append(target[:, j] - ridge_predict(cs, w))
    return np.column_stack(cols)


def gaussian_cmi(y, a, b, alpha=RIDGE):
    """Gaussian plug-in I(Y; A | B) from the residual multiple correlation."""
    if a.ndim == 1:
        a = a[:, None]
    y_res = residualize(y, b, alpha)
    a_res = residualize(a, b, alpha)
    if a_res.shape[0] < MIN_TRAIN:
        return 0.0
    mu, sd = standardize_fit(a_res, np.arange(a_res.shape[0]))
    w = ridge_fit(apply_standardize(a_res, mu, sd), y_res, alpha)
    pred = ridge_predict(apply_standardize(a_res, mu, sd), w)
    return gaussian_mi(r2_score(y_res, pred))


def dirichlet_energy(h, adj_mat):
    # mean over edges of squared distance, undirected edges counted once
    ii, jj = np.triu(adj_mat, 1).nonzero()
    if ii.size == 0:
        return 0.0
    diff = h[ii] - h[jj]
    return float(np.mean(np.sum(diff * diff, axis=1)))


def mad_score(h, adj):
    vals = []
    norms = np.linalg.norm(h, axis=1)
    for i, nbrs in enumerate(adj):
        if len(nbrs) == 0 or norms[i] < 1e-12:
            continue
        for j in nbrs:
            if norms[j] < 1e-12:
                continue
            cos = float(np.dot(h[i], h[j]) / (norms[i] * norms[j]))
            vals.append(1.0 - cos)
    if not vals:
        return 0.0
    return float(np.mean(vals))


def effective_rank(h):
    xc = h - h.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return 1.0
    p = s / s.sum()
    ent = float(-np.sum(p * np.log(p)))
    return float(np.exp(ent))


def windows_for_nodes(dist, train, window=WINDOW):
    train = np.asarray(train)
    n = dist.shape[0]
    wins = []
    for i in range(n):
        d = dist[i, train]
        order = np.argsort(d, kind="mergesort")
        chosen = train[order[:window]]
        wins.append(chosen)
    return wins


def local_level_scores(h, y, wins, train_set):
    """Mean local CV R^2 and Gaussian MI of y given h, training labels only."""
    r2s = []
    mis = []
    for i, win in enumerate(wins):
        # window is already training nodes; require the minimum
        if win.size < MIN_TRAIN:
            continue
        # local 2-fold R^2
        r2 = cv_r2(h, y, win, rng=np.random.default_rng(i + 17))
        r2s.append(r2)
        mis.append(gaussian_mi(max(r2, 0.0)))
    return float(np.mean(r2s)), float(np.mean(mis))


def local_increment_scores(h_prev, h_cur, y, wins):
    gains = []
    forgets = []
    for win in wins:
        if win.size < MIN_TRAIN:
            continue
        gains.append(gaussian_cmi(y[win], h_cur[win], h_prev[win]))
        forgets.append(gaussian_cmi(y[win], h_prev[win], h_cur[win]))
    return float(np.mean(gains)), float(np.mean(forgets))


def global_cmi(y, a, b, train):
    return gaussian_cmi(y[train], a[train], b[train] if b is not None else np.zeros((train.size, 0)))


def first_crossing_below(curve, frac):
    base = curve[0]
    if base <= 1e-12:
        return 0
    thresh = frac * base
    for k, v in enumerate(curve):
        if v <= thresh:
            return int(k)
    return int(len(curve) - 1)


def argmax_hop(curve):
    return int(np.argmax(curve))


def worsening_hop(mse_curve, best):
    """First hop after the best hop at which error exceeds the best error."""
    best_err = mse_curve[best]
    for k in range(best + 1, len(mse_curve)):
        if mse_curve[k] > best_err + 1e-12:
            return int(k)
    return int(len(mse_curve) - 1)


def paired_summary(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = diff.size
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 0:
        t = mean / (sd / np.sqrt(n))
        p = float(stats.t.sf(abs(t), n - 1) * 2)
    elif n > 1 and sd == 0 and mean != 0:
        t = float("inf") if mean > 0 else float("-inf")
        p = 0.0
    else:
        t = 0.0
        p = 1.0
    return {"mean_diff": mean, "t": float(t), "p": p, "n": int(n)}


def mean_sd(xs):
    xs = np.asarray(xs, dtype=np.float64)
    return float(xs.mean()), float(xs.std(ddof=1)) if xs.size > 1 else 0.0


def run_seed(seed, task):
    prob = make_problem(seed, task)
    rng = np.random.default_rng(seed + 1000)
    y = prob["y"]
    train, val, test = split_indices(rng, prob["n"])
    wins = windows_for_nodes(prob["dist"], train)
    cov = coverage_curve(prob["dist"], MAX_HOP)

    skip_feats = []
    acc = []
    for k in range(MAX_HOP + 1):
        acc.append(prob["hops"][k])
        skip_feats.append(np.concatenate(acc, axis=1))

    rows = []
    for k in range(MAX_HOP + 1):
        h = prob["hops"][k]
        val_mse, _ = fit_eval_mse(h, y, train, val)
        test_mse, _ = fit_eval_mse(h, y, train, test)
        skip_val, _ = fit_eval_mse(skip_feats[k], y, train, val)
        skip_test, _ = fit_eval_mse(skip_feats[k], y, train, test)
        global_r2 = cv_r2(h, y, train, rng=np.random.default_rng(seed + 50 + k))
        global_mi = gaussian_mi(max(global_r2, 0.0))
        train_mse, _ = fit_eval_mse(h, y, train, train)
        local_r2, local_mi = local_level_scores(h, y, wins, set(train.tolist()))
        # input retention: recover the node's own private channels from H_k
        priv_r2 = cv_r2(h, prob["private"][:, 0], train, rng=np.random.default_rng(seed + 80 + k))
        row = {
            "hop": k,
            "train_mse": train_mse,
            "val_mse": val_mse,
            "test_mse": test_mse,
            "skip_val_mse": skip_val,
            "skip_test_mse": skip_test,
            "global_r2": global_r2,
            "global_mi": global_mi,
            "local_r2": local_r2,
            "local_mi": local_mi,
            "private_r2": priv_r2,
            "dirichlet": dirichlet_energy(h, prob["adj_mat"]),
            "mad": mad_score(h, prob["adj"]),
            "rank": effective_rank(h),
            "coverage": cov[k],
        }
        if k == 0:
            row["local_gain"] = local_mi
            row["local_forget"] = 0.0
            row["global_gain"] = global_mi
            row["global_forget"] = 0.0
            row["linear_gain"] = local_r2
            row["linear_forget"] = 0.0
        else:
            g, f = local_increment_scores(prob["hops"][k - 1], h, y, wins)
            row["local_gain"] = g
            row["local_forget"] = f
            row["global_gain"] = global_cmi(y, h, prob["hops"][k - 1], train)
            row["global_forget"] = global_cmi(y, prob["hops"][k - 1], h, train)
            # linear-head increments: CV MSE drop from adding the new hop features
            prev_mse = _cv_mse(prob["hops"][k - 1], y, train, seed + 200 + k)
            both = np.concatenate([prob["hops"][k - 1], h], axis=1)
            both_mse = _cv_mse(both, y, train, seed + 300 + k)
            cur_mse = _cv_mse(h, y, train, seed + 400 + k)
            row["linear_gain"] = float(prev_mse - both_mse)
            row["linear_forget"] = float(cur_mse - both_mse)
        rows.append(row)

    train_mse = [r["train_mse"] for r in rows]
    val_mse = [r["val_mse"] for r in rows]
    test_mse = [r["test_mse"] for r in rows]
    best_val = int(np.argmin(val_mse))
    best_test = int(np.argmin(test_mse))
    worse_val = worsening_hop(val_mse, best_val)

    local_mi = [r["local_mi"] for r in rows]
    global_mi = [r["global_mi"] for r in rows]
    local_r2 = [r["local_r2"] for r in rows]
    # cumulative net local CMI from increments
    net = []
    running = 0.0
    for r in rows:
        running += r["local_gain"] - r["local_forget"]
        net.append(running)

    # hop where forgetting first exceeds gain, after hop 0
    forget_dom = MAX_HOP
    for r in rows[1:]:
        if r["local_forget"] > r["local_gain"]:
            forget_dom = r["hop"]
            break

    preds = {
        "local_mi": argmax_hop(local_mi),
        "global_mi": argmax_hop(global_mi),
        "local_r2": argmax_hop(local_r2),
        "local_net": argmax_hop(net),
        "forget_dominates": forget_dom,
        "dirichlet_min": int(np.argmin([r["dirichlet"] for r in rows])),
        "dirichlet_half": first_crossing_below([r["dirichlet"] for r in rows], 0.5),
        "dirichlet_tenth": first_crossing_below([r["dirichlet"] for r in rows], 0.1),
        "dirichlet_drop": int(np.argmax(np.diff([r["dirichlet"] for r in rows]) * -1.0)),
        "mad_half": first_crossing_below([r["mad"] for r in rows], 0.5),
        "rank_half": first_crossing_below([r["rank"] for r in rows], 0.5),
        "coverage_90": next((k for k, c in enumerate(cov) if c >= 0.90), MAX_HOP),
        "private_peak": argmax_hop([r["private_r2"] for r in rows]),
        "train_mse": int(np.argmin(train_mse)),
    }
    # predicted worsening hop: one after the diagnostic's best hop, except
    # threshold rules, which already name a hop
    pred_worse = {}
    for name, hop in preds.items():
        if name in {
            "dirichlet_half",
            "dirichlet_tenth",
            "dirichlet_drop",
            "mad_half",
            "rank_half",
            "coverage_90",
            "forget_dominates",
        }:
            pred_worse[name] = int(hop)
        elif name == "dirichlet_min":
            pred_worse[name] = int(hop)
        else:
            pred_worse[name] = int(min(hop + 1, MAX_HOP))

    # Spearman of diagnostic vs negative validation MSE across hops
    neg_mse = -np.asarray(val_mse)
    spears = {}
    for name, curve in {
        "local_mi": local_mi,
        "global_mi": global_mi,
        "local_net": net,
        "dirichlet": [r["dirichlet"] for r in rows],
        "mad": [r["mad"] for r in rows],
        "rank": [r["rank"] for r in rows],
        "coverage": cov,
        "private_r2": [r["private_r2"] for r in rows],
    }.items():
        if np.std(curve) < 1e-12 or np.std(neg_mse) < 1e-12:
            spears[name] = 0.0
        else:
            spears[name] = float(stats.spearmanr(curve, neg_mse).correlation)

    return {
        "seed": seed,
        "task": task,
        "mean_degree": float(prob["adj_mat"].sum() / prob["n"]),
        "rows": rows,
        "best_val": best_val,
        "best_test": best_test,
        "worse_val": worse_val,
        "preds": preds,
        "pred_worse": pred_worse,
        "spearman": spears,
        "coverage": cov,
        "net_local": net,
    }


def _cv_mse(x, y, idx, seed):
    idx = np.asarray(idx)
    rng = np.random.default_rng(seed)
    order = rng.permutation(idx)
    fold_id = np.arange(order.size) % N_FOLDS
    pred = np.empty(order.size, dtype=np.float64)
    for f in range(N_FOLDS):
        te = order[fold_id == f]
        tr = order[fold_id != f]
        mu, sd = standardize_fit(x, tr)
        w = ridge_fit(apply_standardize(x[tr], mu, sd), y[tr])
        pred[fold_id == f] = ridge_predict(apply_standardize(x[te], mu, sd), w)
    return mse(y[order], pred)


def aggregate(runs):
    tasks = sorted(set(r["task"] for r in runs))
    out = {}
    for task in tasks:
        sub = [r for r in runs if r["task"] == task]
        hops = list(range(MAX_HOP + 1))
        curves = {}
        for key in [
            "train_mse",
            "val_mse",
            "test_mse",
            "skip_val_mse",
            "skip_test_mse",
            "global_mi",
            "local_mi",
            "local_r2",
            "local_gain",
            "local_forget",
            "global_gain",
            "global_forget",
            "linear_gain",
            "linear_forget",
            "dirichlet",
            "mad",
            "rank",
            "coverage",
            "private_r2",
        ]:
            curves[key] = []
            for k in hops:
                vals = [run["rows"][k][key] for run in sub]
                mu, sd = mean_sd(vals)
                curves[key].append({"mean": mu, "sd": sd})

        best_val = [r["best_val"] for r in sub]
        worse_val = [r["worse_val"] for r in sub]
        pred_err = {}
        for name in sub[0]["pred_worse"]:
            errs = [abs(r["pred_worse"][name] - r["worse_val"]) for r in sub]
            hit = [int(r["pred_worse"][name] == r["worse_val"]) for r in sub]
            # also absolute error against best_val for peak rules
            mu, sd = mean_sd(errs)
            pred_err[name] = {
                "abs_err_mean": mu,
                "abs_err_sd": sd,
                "exact_rate": float(np.mean(hit)),
                "pred_mean": float(np.mean([r["pred_worse"][name] for r in sub])),
            }

        # paired: local_mi abs error vs dirichlet_half abs error
        comparisons = {}
        pairs = [
            ("local_mi", "dirichlet_half"),
            ("local_mi", "dirichlet_tenth"),
            ("local_mi", "dirichlet_drop"),
            ("local_mi", "mad_half"),
            ("local_mi", "rank_half"),
            ("local_mi", "coverage_90"),
            ("local_mi", "dirichlet_min"),
            ("global_mi", "dirichlet_half"),
            ("local_r2", "dirichlet_half"),
            ("forget_dominates", "dirichlet_half"),
            ("local_net", "dirichlet_half"),
            ("local_mi", "global_mi"),
            ("local_mi", "train_mse"),
            ("global_mi", "train_mse"),
        ]
        for a, b in pairs:
            ea = [abs(r["pred_worse"][a] - r["worse_val"]) for r in sub]
            eb = [abs(r["pred_worse"][b] - r["worse_val"]) for r in sub]
            comparisons[f"{a}_minus_{b}"] = paired_summary(ea, eb)

        spears = {}
        for name in sub[0]["spearman"]:
            mu, sd = mean_sd([r["spearman"][name] for r in sub])
            spears[name] = {"mean": mu, "sd": sd}

        # gain then loss: local MI peak strictly inside, and last hop below peak
        gain_then_loss = []
        mi_rise_then_fall = []
        forget_exceeds_at_worse = []
        dirichlet_falls_during_gain = []
        for r in sub:
            mi = [row["local_mi"] for row in r["rows"]]
            peak = int(np.argmax(mi))
            gain_then_loss.append(int(peak > 0 and peak < MAX_HOP and mi[-1] < mi[peak] - 1e-6))
            gmi = [row["global_mi"] for row in r["rows"]]
            gpeak = int(np.argmax(gmi))
            mi_rise_then_fall.append(int(gpeak > 0 and gmi[-1] < gmi[gpeak] - 1e-6))
            # at the worsening hop, is local forget > local gain?
            w = r["worse_val"]
            if w >= 1:
                forget_exceeds_at_worse.append(
                    int(r["rows"][w]["local_forget"] > r["rows"][w]["local_gain"])
                )
            # Dirichlet lower at best val hop than at hop 0
            d0 = r["rows"][0]["dirichlet"]
            db = r["rows"][r["best_val"]]["dirichlet"]
            dirichlet_falls_during_gain.append(int(db < d0))

        out[task] = {
            "n_seeds": len(sub),
            "mean_degree": mean_sd([r["mean_degree"] for r in sub]),
            "best_val": mean_sd(best_val),
            "best_test": mean_sd([r["best_test"] for r in sub]),
            "worse_val": mean_sd(worse_val),
            "curves": curves,
            "pred_err": pred_err,
            "comparisons": comparisons,
            "spearman": spears,
            "local_mi_gain_then_loss_rate": float(np.mean(gain_then_loss)),
            "global_mi_rise_then_fall_rate": float(np.mean(mi_rise_then_fall)),
            "forget_exceeds_gain_at_worse_rate": float(np.mean(forget_exceeds_at_worse))
            if forget_exceeds_at_worse
            else None,
            "dirichlet_falls_by_best_hop_rate": float(np.mean(dirichlet_falls_during_gain)),
            "coverage_at_hop": [
                mean_sd([r["coverage"][k] for r in sub]) for k in hops
            ],
            "test_mse_best": mean_sd([r["rows"][r["best_test"]]["test_mse"] for r in sub]),
            "test_mse_hop0": mean_sd([r["rows"][0]["test_mse"] for r in sub]),
            "test_mse_last": mean_sd([r["rows"][-1]["test_mse"] for r in sub]),
            "skip_test_last": mean_sd([r["rows"][-1]["skip_test_mse"] for r in sub]),
            "skip_test_best": mean_sd(
                [min(row["skip_test_mse"] for row in r["rows"]) for r in sub]
            ),
        }
    return out


def fmt_curve(curve, digits=3):
    return ", ".join(f"{c['mean']:.{digits}f}" for c in curve)


def write_summary(agg, path, elapsed, n_seeds):
    lines = []
    lines.append("# Idea 51 gain and forgetting")
    lines.append("")
    lines.append(f"seeds: {n_seeds}")
    lines.append(f"elapsed_sec: {elapsed:.1f}")
    lines.append("")
    for task, block in agg.items():
        lines.append(f"## task {task}")
        lines.append("")
        lines.append(f"mean degree: {block['mean_degree'][0]:.2f} ± {block['mean_degree'][1]:.2f}")
        lines.append(
            f"best val hop: {block['best_val'][0]:.2f} ± {block['best_val'][1]:.2f}; "
            f"worsening hop: {block['worse_val'][0]:.2f} ± {block['worse_val'][1]:.2f}"
        )
        lines.append(
            f"test MSE hop0 {block['test_mse_hop0'][0]:.3f} ± {block['test_mse_hop0'][1]:.3f}; "
            f"best {block['test_mse_best'][0]:.3f} ± {block['test_mse_best'][1]:.3f}; "
            f"last {block['test_mse_last'][0]:.3f} ± {block['test_mse_last'][1]:.3f}"
        )
        lines.append(
            f"skip test MSE best {block['skip_test_best'][0]:.3f}; last {block['skip_test_last'][0]:.3f}"
        )
        lines.append(
            f"local MI gain-then-loss rate: {block['local_mi_gain_then_loss_rate']:.3f}; "
            f"global MI rise-then-fall rate: {block['global_mi_rise_then_fall_rate']:.3f}"
        )
        lines.append(
            f"forget exceeds gain at worsening hop: {block['forget_exceeds_gain_at_worse_rate']}"
        )
        lines.append(
            f"Dirichlet already lower at best hop: {block['dirichlet_falls_by_best_hop_rate']:.3f}"
        )
        lines.append("")
        lines.append("hop curves (mean):")
        for key in [
            "test_mse",
            "val_mse",
            "train_mse",
            "skip_test_mse",
            "local_mi",
            "global_mi",
            "local_gain",
            "local_forget",
            "global_gain",
            "global_forget",
            "dirichlet",
            "mad",
            "rank",
            "coverage",
            "private_r2",
        ]:
            lines.append(f"- {key}: {fmt_curve(block['curves'][key])}")
        lines.append("")
        lines.append("worsening-hop absolute error:")
        for name, rec in block["pred_err"].items():
            lines.append(
                f"- {name}: {rec['abs_err_mean']:.3f} ± {rec['abs_err_sd']:.3f}; "
                f"exact {rec['exact_rate']:.3f}; pred hop {rec['pred_mean']:.2f}"
            )
        lines.append("")
        lines.append("paired abs-error differences:")
        for name, rec in block["comparisons"].items():
            lines.append(
                f"- {name}: {rec['mean_diff']:.3f}, t={rec['t']:.2f}, p={rec['p']:.4f}"
            )
        lines.append("")
        lines.append("Spearman vs negative val MSE:")
        for name, rec in block["spearman"].items():
            lines.append(f"- {name}: {rec['mean']:.3f} ± {rec['sd']:.3f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def _jsonable(obj):
    if isinstance(obj, float):
        if obj == float("inf"):
            return "inf"
        if obj == float("-inf"):
            return "-inf"
        return obj
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--tasks", default="both,community,private,long")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    t0 = time.time()
    runs = []
    for task in tasks:
        for seed in range(args.seeds):
            print(f"task={task} seed={seed}", flush=True)
            runs.append(run_seed(seed, task))
    elapsed = time.time() - t0
    agg = aggregate(runs)
    (out_dir / "runs.json").write_text(json.dumps(runs, indent=2, allow_nan=False))
    (out_dir / "aggregate.json").write_text(json.dumps(_jsonable(agg), indent=2, allow_nan=False))
    write_summary(agg, out_dir / "summary.md", elapsed, args.seeds)
    print(f"elapsed {elapsed:.1f}s")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
