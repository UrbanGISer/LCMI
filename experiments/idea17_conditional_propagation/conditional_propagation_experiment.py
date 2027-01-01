#!/usr/bin/env python3
"""Idea 17: hop-k incremental conditional information for message-passing range.

Non-spatial graphs only. The score at hop k is the local Gaussian estimate of

    I(Y; S_k | S_0, ..., S_{k-1})

where S_k is the hop-k propagated summary. The stopping rule is compared with
fixed-depth propagation and a node-level adaptive halt in the style of AP-GCN.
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
RIDGE_GRID = (0.3, 1.0, 3.0, 10.0, 30.0)
LOCAL_RIDGE = 3.0
N_COMM = 8
N_PER = 48


def sbm_graph(rng, n_comm=N_COMM, n_per=N_PER, p_in=0.18, p_out=0.006):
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


def paired_heterophilous_graph(rng, n_comm=N_COMM, n_per=N_PER, p_cross=0.20, p_in=0.012, p_out=0.002):
    """Most edges cross a community pair, so hop 1 leaves the signal community."""
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    pair = comm // 2
    same = comm[:, None] == comm[None, :]
    cross = (pair[:, None] == pair[None, :]) & ~same
    rnd = rng.random((n, n))
    prob = np.where(same, p_in, np.where(cross, p_cross, p_out))
    upper = np.triu(rnd < prob, 1)
    adj_mat = upper.astype(np.float64)
    adj_mat = adj_mat + adj_mat.T
    deg = adj_mat.sum(1)
    for i in np.flatnonzero(deg == 0):
        mates = np.flatnonzero((pair == pair[i]) & (comm != comm[i]))
        j = int(rng.choice(mates))
        adj_mat[i, j] = adj_mat[j, i] = 1.0
    return adj_mat, comm


def adjacency_lists(adj_mat):
    n = adj_mat.shape[0]
    return [np.flatnonzero(adj_mat[i]).astype(int) for i in range(n)]


def row_normalize(adj_mat):
    a = adj_mat + np.eye(adj_mat.shape[0])
    deg = a.sum(1, keepdims=True)
    return a / np.maximum(deg, 1.0)


def hop_windows(adj, train_mask, max_hop=MAX_HOP, window=WINDOW):
    n = len(adj)
    windows = []
    for i in range(n):
        seen = {i}
        q = deque([(i, 0)])
        found = []
        while q and len(found) < window:
            u, d = q.popleft()
            if d > 0 and train_mask[u]:
                found.append(u)
                if len(found) >= window:
                    break
            if d == max_hop:
                continue
            for v in adj[u]:
                v = int(v)
                if v not in seen:
                    seen.add(v)
                    q.append((v, d + 1))
        if len(found) < MIN_TRAIN:
            dist = np.full(n, 10**6, dtype=int)
            dist[i] = 0
            qq = deque([i])
            while qq:
                u = qq.popleft()
                for v in adj[u]:
                    v = int(v)
                    if dist[v] == 10**6:
                        dist[v] = dist[u] + 1
                        qq.append(v)
            order = np.argsort(dist)
            found = [int(j) for j in order if train_mask[j] and j != i][:window]
        windows.append(np.asarray(found, dtype=int))
    return windows


def add_intercept(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)


def ridge_fit(x, y, lam):
    xb = add_intercept(x)
    y = np.asarray(y, dtype=np.float64)
    d = xb.shape[1]
    a = xb.T @ xb + lam * np.eye(d)
    a[-1, -1] -= lam
    return np.linalg.solve(a, xb.T @ y)


def ridge_predict(x, w):
    return add_intercept(x) @ w


def mse(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def gaussian_cmi(y, msg, cond, lam=LOCAL_RIDGE):
    y = np.asarray(y, dtype=np.float64)
    msg = np.asarray(msg, dtype=np.float64)
    if msg.ndim == 1:
        msg = msg.reshape(-1, 1)
    if len(y) < MIN_TRAIN:
        return 0.0
    if cond is None or np.asarray(cond).size == 0:
        ry = y - y.mean()
        rm = msg - msg.mean(0, keepdims=True)
    else:
        wy = ridge_fit(cond, y, lam)
        wm = ridge_fit(cond, msg, lam)
        ry = y - ridge_predict(cond, wy)
        rm = msg - ridge_predict(cond, wm)
        ry = ry - ry.mean()
        rm = rm - rm.mean(0, keepdims=True)
    denom = np.sqrt((ry ** 2).sum()) * np.sqrt((rm ** 2).sum(0))
    corr = np.zeros(rm.shape[1])
    ok = denom > 1e-12
    corr[ok] = (ry @ rm[:, ok]) / denom[ok]
    r2 = float(np.clip(np.mean(corr ** 2), 0.0, 0.999))
    return float(-0.5 * np.log(1.0 - r2))


def split_masks(rng, n, train_frac=0.50, val_frac=0.20):
    idx = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[idx[:n_train]] = True
    val[idx[n_train:n_train + n_val]] = True
    test[idx[n_train + n_val:]] = True
    return train, val, test


def propagate(p_norm, x, max_hop=MAX_HOP):
    hops = [np.asarray(x, dtype=np.float64)]
    h = hops[0]
    for _ in range(max_hop):
        h = p_norm @ h
        hops.append(h)
    return hops


def concat_hops(hops, depth):
    return np.concatenate(hops[: depth + 1], axis=1)


def select_lam(z, y, train, val):
    best = None
    for lam in RIDGE_GRID:
        w = ridge_fit(z[train], y[train], lam)
        pred = ridge_predict(z, w)
        rec = {"lam": lam, "val": mse(y[val], pred[val]), "pred": pred}
        if best is None or rec["val"] < best["val"]:
            best = rec
    return best


def node_state(hops, depths):
    n, d = hops[0].shape
    z = np.zeros((n, d), dtype=np.float64)
    depths = np.asarray(depths, dtype=int)
    for k in range(MAX_HOP + 1):
        mask = depths == k
        if np.any(mask):
            z[mask] = hops[k][mask]
    return z


def variable_state(hops, depths_var):
    n, d = hops[0].shape
    z = np.zeros((n, d), dtype=np.float64)
    depths_var = np.asarray(depths_var, dtype=int)
    for j in range(d):
        for k in range(MAX_HOP + 1):
            mask = depths_var[:, j] == k
            if np.any(mask):
                z[mask, j] = hops[k][mask, j]
    return z


def skip_state(hops, depths):
    """Skip readout through the stopped hop; later hop slots repeat the stopped summary."""
    n = hops[0].shape[0]
    depths = np.asarray(depths, dtype=int)
    blocks = []
    for k in range(MAX_HOP + 1):
        block = hops[k].copy()
        stop = depths < k
        if np.any(stop):
            for i in np.flatnonzero(stop):
                block[i] = hops[int(depths[i])][i]
        blocks.append(block)
    return np.concatenate(blocks, axis=1)


def eval_node_depths(hops, y, train, val, test, depths, readout="noskip"):
    z = node_state(hops, depths) if readout == "noskip" else skip_state(hops, depths)
    fit = select_lam(z, y, train, val)
    return {
        "val_mse": fit["val"],
        "test_mse": mse(y[test], fit["pred"][test]),
        "mean_hop": float(np.mean(depths)),
        "pred": fit["pred"],
        "lam": fit["lam"],
    }


def eval_variable_depths(hops, y, train, val, test, depths_var):
    z = variable_state(hops, depths_var)
    fit = select_lam(z, y, train, val)
    return {
        "val_mse": fit["val"],
        "test_mse": mse(y[test], fit["pred"][test]),
        "mean_hop": float(np.mean(depths_var)),
        "pred": fit["pred"],
        "lam": fit["lam"],
    }


def fixed_depth(hops, y, train, val, test, readout="noskip"):
    best = None
    curve = []
    n = hops[0].shape[0]
    for k in range(MAX_HOP + 1):
        depths = np.full(n, k, dtype=int)
        rec = eval_node_depths(hops, y, train, val, test, depths, readout=readout)
        curve.append({"depth": k, "val_mse": rec["val_mse"], "test_mse": rec["test_mse"]})
        rec["depth"] = k
        if best is None or rec["val_mse"] < best["val_mse"]:
            best = rec
    best["curve"] = curve
    return best


def global_variable_hops(hops, y, train, val, test):
    """One hop per variable, shared by every node, chosen on validation."""
    d = hops[0].shape[1]
    best = None
    # 5^d with d=4 is 625 ridge fits; acceptable.
    ranges = [range(MAX_HOP + 1)] * d

    def rec_search(prefix):
        nonlocal best
        if len(prefix) == d:
            depths = np.tile(np.asarray(prefix, dtype=int), (hops[0].shape[0], 1))
            rec = eval_variable_depths(hops, y, train, val, test, depths)
            rec["hops"] = list(prefix)
            if best is None or rec["val_mse"] < best["val_mse"]:
                best = rec
            return
        for k in range(MAX_HOP + 1):
            rec_search(prefix + [k])

    rec_search([])
    return best


def node_oracle(hops, y, train, val, test):
    preds = []
    for k in range(MAX_HOP + 1):
        fit = select_lam(hops[k], y, train, val)
        preds.append(fit["pred"])
    err = np.stack([(y - p) ** 2 for p in preds], axis=1)
    depths = err.argmin(1)
    chosen = np.array([preds[int(depths[i])][i] for i in range(len(y))])
    return {
        "test_mse": mse(y[test], chosen[test]),
        "mean_hop": float(np.mean(depths[test])),
        "depths": depths,
    }


def local_incremental_cmi(hops, y, windows):
    n = hops[0].shape[0]
    d = hops[0].shape[1]
    cmi = np.zeros((n, MAX_HOP + 1))
    cmi_var = np.zeros((n, d, MAX_HOP + 1))
    for i in range(n):
        idx = windows[i]
        if len(idx) < MIN_TRAIN:
            continue
        yy = y[idx]
        for k in range(1, MAX_HOP + 1):
            cond = np.concatenate([hops[t][idx] for t in range(k)], axis=1)
            cmi[i, k] = gaussian_cmi(yy, hops[k][idx], cond)
            for j in range(d):
                cond_j = np.column_stack([hops[t][idx][:, j] for t in range(k)])
                cmi_var[i, j, k] = gaussian_cmi(yy, hops[k][idx][:, j], cond_j)
    return cmi, cmi_var


def global_incremental_cmi(hops, y, train):
    idx = np.flatnonzero(train)
    out = np.zeros(MAX_HOP + 1)
    yy = y[idx]
    for k in range(1, MAX_HOP + 1):
        cond = np.concatenate([hops[t][idx] for t in range(k)], axis=1)
        out[k] = gaussian_cmi(yy, hops[k][idx], cond, lam=1.0)
    return out


def sequential_stop(score, tau, lookahead=False):
    n = score.shape[0]
    depths = np.zeros(n, dtype=int)
    for i in range(n):
        k = 0
        while k < MAX_HOP:
            nxt = score[i, k + 1]
            later = score[i, k + 2] if (lookahead and k + 2 <= MAX_HOP) else -np.inf
            if nxt > tau or later > tau:
                k += 1
            else:
                break
        depths[i] = k
    return depths


def tau_grid(values):
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    qs = np.unique(np.quantile(flat, [0.10, 0.25, 0.40, 0.55, 0.70, 0.85]))
    return np.concatenate([[float(np.min(flat)) - 1e-6], qs, [float(np.max(flat)) + 1e-6]])


def choose_node_cmi(score, hops, y, train, val, test, lookahead=False, readout="noskip"):
    best = None
    for tau in tau_grid(score[:, 1:]):
        depths = sequential_stop(score, float(tau), lookahead=lookahead)
        rec = eval_node_depths(hops, y, train, val, test, depths, readout=readout)
        rec["tau"] = float(tau)
        rec["depths"] = depths
        if best is None or rec["val_mse"] < best["val_mse"]:
            best = rec
    return best


def choose_variable_cmi(score, hops, y, train, val, test, lookahead=False):
    n, d, _ = score.shape
    best = None
    for tau in tau_grid(score[:, :, 1:]):
        depths = np.zeros((n, d), dtype=int)
        for j in range(d):
            depths[:, j] = sequential_stop(score[:, j, :], float(tau), lookahead=lookahead)
        rec = eval_variable_depths(hops, y, train, val, test, depths)
        rec["tau"] = float(tau)
        rec["depths"] = depths
        if best is None or rec["val_mse"] < best["val_mse"]:
            best = rec
    return best


def choose_variable_cmi_separate(score, hops, y, train, val, test):
    """One incremental-CMI threshold per variable, chosen by validation MSE."""
    n, d, _ = score.shape
    depths = np.zeros((n, d), dtype=int)
    taus = [0.0] * d
    for _pass in range(2):
        for j in range(d):
            best = None
            for tau in tau_grid(score[:, j, 1:]):
                trial = depths.copy()
                trial[:, j] = sequential_stop(score[:, j, :], float(tau), lookahead=False)
                rec = eval_variable_depths(hops, y, train, val, test, trial)
                if best is None or rec["val_mse"] < best["val_mse"]:
                    best = rec
                    best["tau"] = float(tau)
                    best["depth_j"] = trial[:, j]
            depths[:, j] = best["depth_j"]
            taus[j] = best["tau"]
    rec = eval_variable_depths(hops, y, train, val, test, depths)
    rec["taus"] = taus
    rec["depths"] = depths
    rec["always_continue"] = [bool(t <= 1e-8) for t in taus]
    return rec


def oof_noskip_errors(hops, y, train, seed=0):
    idx = np.flatnonzero(train)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(idx), 2)
    err = np.full((hops[0].shape[0], MAX_HOP + 1), np.nan)
    for k in range(MAX_HOP + 1):
        z = hops[k]
        pred = np.full(hops[0].shape[0], np.nan)
        for f in range(2):
            hold = folds[f]
            fit_idx = np.concatenate([folds[g] for g in range(2) if g != f])
            w = ridge_fit(z[fit_idx], y[fit_idx], 1.0)
            pred[hold] = ridge_predict(z[hold], w)
        err[idx, k] = (y[idx] - pred[idx]) ** 2
    return err


def apgcn_style_stop(hops, y, train, val, test, seed=0):
    """Node halt on the current propagated state, AP-GCN style.

    A linear halt score reads the hop-k state. Training labels mark whether
    that node's out-of-fold no-skip error is already at its best hop.
    """
    err = oof_noskip_errors(hops, y, train, seed=seed)
    n = hops[0].shape[0]
    train_idx = np.flatnonzero(train)
    best_depth = np.zeros(n, dtype=int)
    best_depth[train_idx] = np.nanargmin(err[train_idx], axis=1)

    halt_score = np.zeros((n, MAX_HOP + 1))
    for k in range(MAX_HOP + 1):
        z = hops[k]
        lab = (best_depth[train_idx] <= k).astype(np.float64)
        mu = z[train].mean(0)
        sd = z[train].std(0)
        sd[sd < 1e-8] = 1.0
        zt = (z - mu) / sd
        w = ridge_fit(zt[train], lab, 1.0)
        halt_score[:, k] = ridge_predict(zt, w)

    best = None
    for tau in tau_grid(halt_score[val][:, :MAX_HOP]):
        depths = np.full(n, MAX_HOP, dtype=int)
        alive = np.ones(n, dtype=bool)
        for k in range(MAX_HOP):
            stop = alive & (halt_score[:, k] >= tau)
            depths[stop] = k
            alive = alive & ~stop
        depths[alive] = MAX_HOP
        rec = eval_node_depths(hops, y, train, val, test, depths, readout="noskip")
        rec["tau"] = float(tau)
        rec["depths"] = depths
        if best is None or rec["val_mse"] < best["val_mse"]:
            best = rec
    return best


def local_error_gain(hops, y, windows):
    """Local CV error drop from hop k-1 to hop k. Diagnostic only."""
    n = hops[0].shape[0]
    gain = np.zeros((n, MAX_HOP + 1))
    for i in range(n):
        idx = windows[i]
        if len(idx) < MIN_TRAIN:
            continue
        prev = None
        mid = len(idx) // 2
        for k in range(MAX_HOP + 1):
            z = hops[k][idx]
            yy = y[idx]
            if mid < 4 or len(idx) - mid < 4:
                err = 0.0
            else:
                parts = []
                for sl_tr, sl_te in ((slice(0, mid), slice(mid, None)), (slice(mid, None), slice(0, mid))):
                    w = ridge_fit(z[sl_tr], yy[sl_tr], LOCAL_RIDGE)
                    parts.append(mse(yy[sl_te], ridge_predict(z[sl_te], w)))
                err = float(np.mean(parts))
            if k == 0:
                prev = err
            else:
                gain[i, k] = prev - err
                prev = err
    return gain


def auroc(score, label):
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label, dtype=bool)
    pos = score[label]
    neg = score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    correct = 0.0
    for p in pos:
        correct += np.mean(p > neg) + 0.5 * np.mean(p == neg)
    return float(correct / len(pos))


def hop_benefit_auroc(hops, y, train, val, test, score):
    preds = []
    for k in range(MAX_HOP + 1):
        fit = select_lam(hops[k], y, train, val)
        preds.append(fit["pred"])
    err = np.stack([(y - p) ** 2 for p in preds], axis=1)
    scores = []
    labels = []
    for k in range(1, MAX_HOP + 1):
        labels.append(err[test, k] < err[test, k - 1])
        scores.append(score[test, k])
    return auroc(np.concatenate(scores), np.concatenate(labels))


def make_problem(seed, setting="variable"):
    rng = np.random.default_rng(seed)
    if setting == "delayed":
        adj_mat, comm = paired_heterophilous_graph(rng)
    else:
        adj_mat, comm = sbm_graph(rng)
    n = adj_mat.shape[0]
    n_comm = int(comm.max() + 1)
    p_norm = row_normalize(adj_mat)
    adj = adjacency_lists(adj_mat)

    private = rng.normal(size=n)
    near_lat = rng.normal(size=n_comm)
    far_lat = rng.normal(size=n_comm)
    pair_lat = rng.normal(size=(n_comm + 1) // 2)

    if setting == "variable":
        x_self = private + 0.15 * rng.normal(size=n)
        x_near = near_lat[comm] + 0.55 * rng.normal(size=n)
        x_far = far_lat[comm] + 1.80 * rng.normal(size=n)
        x_junk = rng.normal(size=n)
        y = 0.80 * private + 1.00 * near_lat[comm] + 1.00 * far_lat[comm] + 0.25 * rng.normal(size=n)
        regime = np.zeros(n, dtype=int)
    elif setting == "local_range":
        # Same variables, but observation noise and therefore useful range change by community.
        high = comm % 2 == 1
        near_noise = np.where(high, 1.35, 0.40)
        far_noise = np.where(high, 2.10, 0.90)
        x_self = private + 0.15 * rng.normal(size=n)
        x_near = near_lat[comm] + near_noise * rng.normal(size=n)
        x_far = far_lat[comm] + far_noise * rng.normal(size=n)
        x_junk = rng.normal(size=n)
        y = 0.80 * private + 1.00 * near_lat[comm] + 1.00 * far_lat[comm] + 0.25 * rng.normal(size=n)
        regime = high.astype(int)
    elif setting == "random":
        high = rng.random(n) < 0.5
        near_noise = np.where(high, 1.35, 0.40)
        far_noise = np.where(high, 2.10, 0.90)
        x_self = private + 0.15 * rng.normal(size=n)
        x_near = near_lat[comm] + near_noise * rng.normal(size=n)
        x_far = far_lat[comm] + far_noise * rng.normal(size=n)
        x_junk = rng.normal(size=n)
        y = 0.80 * private + 1.00 * near_lat[comm] + 1.00 * far_lat[comm] + 0.25 * rng.normal(size=n)
        regime = high.astype(int)
    elif setting == "delayed":
        # Pair signal is stored on nodes, but each node's own observation of it is blanked.
        # Hop 1 crosses into the paired community, so useful information arrives late.
        signal = pair_lat[comm // 2]
        x_self = private + 0.20 * rng.normal(size=n)
        x_near = signal + 0.45 * rng.normal(size=n)
        x_far = signal + 1.20 * rng.normal(size=n)
        x_junk = rng.normal(size=n)
        x = np.column_stack([x_self, x_near, x_far, x_junk])
        hops = propagate(p_norm, x)
        hops[0] = np.column_stack([x_self, rng.normal(size=n), rng.normal(size=n), x_junk])
        y = 0.75 * private + 1.20 * signal + 0.28 * rng.normal(size=n)
        train, val, test = split_masks(rng, n)
        return {
            "adj": adj,
            "comm": comm,
            "y": y,
            "hops": hops,
            "train": train,
            "val": val,
            "test": test,
            "regime": (comm % 2).astype(int),
            "degree": float(adj_mat.sum(1).mean()),
            "setting": setting,
        }
    else:
        raise ValueError(setting)

    x = np.column_stack([x_self, x_near, x_far, x_junk])
    train, val, test = split_masks(rng, n)
    hops = propagate(p_norm, x)
    return {
        "adj": adj,
        "comm": comm,
        "y": y,
        "hops": hops,
        "train": train,
        "val": val,
        "test": test,
        "regime": regime,
        "degree": float(adj_mat.sum(1).mean()),
        "setting": setting,
    }


def window_purity(windows, regime):
    vals = []
    for i, idx in enumerate(windows):
        if len(idx) == 0:
            continue
        vals.append(float(np.mean(regime[idx] == regime[i])))
    return float(np.mean(vals)) if vals else float("nan")


def run_seed(seed, setting="variable"):
    prob = make_problem(seed, setting=setting)
    hops, y = prob["hops"], prob["y"]
    train, val, test = prob["train"], prob["val"], prob["test"]
    windows = hop_windows(prob["adj"], train)
    cmi, cmi_var = local_incremental_cmi(hops, y, windows)
    g_cmi = global_incremental_cmi(hops, y, train)
    gain = local_error_gain(hops, y, windows)

    fixed = fixed_depth(hops, y, train, val, test, readout="noskip")
    fixed_skip = fixed_depth(hops, y, train, val, test, readout="skip")
    ap = apgcn_style_stop(hops, y, train, val, test, seed=seed)
    cmi_node = choose_node_cmi(cmi, hops, y, train, val, test, lookahead=False, readout="noskip")
    cmi_look = choose_node_cmi(cmi, hops, y, train, val, test, lookahead=True, readout="noskip")
    cmi_skip = choose_node_cmi(cmi, hops, y, train, val, test, lookahead=False, readout="skip")
    cmi_var_rule = choose_variable_cmi(cmi_var, hops, y, train, val, test, lookahead=False)
    cmi_var_sep = choose_variable_cmi_separate(cmi_var, hops, y, train, val, test)
    cmi_var_look = choose_variable_cmi(cmi_var, hops, y, train, val, test, lookahead=True)
    g_score = np.tile(g_cmi, (hops[0].shape[0], 1))
    cmi_global = choose_node_cmi(g_score, hops, y, train, val, test, lookahead=False, readout="noskip")
    err_rule = choose_node_cmi(gain, hops, y, train, val, test, lookahead=False, readout="noskip")
    var_global = global_variable_hops(hops, y, train, val, test)
    oracle = node_oracle(hops, y, train, val, test)

    return {
        "seed": seed,
        "setting": setting,
        "degree": prob["degree"],
        "purity": window_purity(windows, prob["regime"]),
        "fixed_depth": int(fixed["depth"]),
        "fixed_test": fixed["test_mse"],
        "fixed_curve": fixed["curve"],
        "fixed_skip_depth": int(fixed_skip["depth"]),
        "fixed_skip_test": fixed_skip["test_mse"],
        "ap_test": ap["test_mse"],
        "ap_hop": ap["mean_hop"],
        "cmi_node_test": cmi_node["test_mse"],
        "cmi_node_hop": cmi_node["mean_hop"],
        "cmi_look_test": cmi_look["test_mse"],
        "cmi_look_hop": cmi_look["mean_hop"],
        "cmi_skip_test": cmi_skip["test_mse"],
        "cmi_skip_hop": cmi_skip["mean_hop"],
        "cmi_var_test": cmi_var_rule["test_mse"],
        "cmi_var_hop": cmi_var_rule["mean_hop"],
        "cmi_var_mean_hop": cmi_var_rule["depths"].mean(0).tolist(),
        "cmi_var_sep_test": cmi_var_sep["test_mse"],
        "cmi_var_sep_hop": cmi_var_sep["mean_hop"],
        "cmi_var_sep_mean_hop": cmi_var_sep["depths"].mean(0).tolist(),
        "cmi_var_sep_taus": cmi_var_sep["taus"],
        "cmi_var_sep_always": cmi_var_sep["always_continue"],
        "cmi_var_look_test": cmi_var_look["test_mse"],
        "mean_var_cmi": cmi_var.mean(0).tolist(),
        "cmi_global_test": cmi_global["test_mse"],
        "cmi_global_hop": cmi_global["mean_hop"],
        "err_test": err_rule["test_mse"],
        "err_hop": err_rule["mean_hop"],
        "var_global_test": var_global["test_mse"],
        "var_global_hops": var_global["hops"],
        "oracle_test": oracle["test_mse"],
        "oracle_hop": oracle["mean_hop"],
        "auroc_cmi": hop_benefit_auroc(hops, y, train, val, test, cmi),
        "auroc_gain": hop_benefit_auroc(hops, y, train, val, test, gain),
        "global_cmi": g_cmi.tolist(),
        "mean_cmi": [float(cmi[:, k].mean()) for k in range(MAX_HOP + 1)],
        "n": int(hops[0].shape[0]),
    }


def paired(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    if sd < 1e-15:
        t = 0.0 if abs(mean) < 1e-15 else float(np.sign(mean) * np.inf)
        p = 1.0 if abs(mean) < 1e-15 else 0.0
    else:
        t = mean / (sd / np.sqrt(n))
        p = float(2 * stats.t.sf(abs(t), n - 1))
    return {"mean": mean, "sd": sd, "t": float(t), "p": p, "n": n}


def summarize(runs):
    keys = [
        "fixed_test", "fixed_skip_test", "ap_test", "cmi_node_test", "cmi_look_test",
        "cmi_skip_test", "cmi_var_test", "cmi_var_sep_test", "cmi_var_look_test", "cmi_global_test",
        "err_test", "var_global_test", "oracle_test", "auroc_cmi", "auroc_gain",
        "purity", "degree", "ap_hop", "cmi_node_hop", "cmi_var_hop", "oracle_hop",
        "fixed_depth", "fixed_skip_depth",
    ]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out[k] = {"mean": float(vals.mean()), "sd": sd, "values": vals.tolist()}
    pairs = {
        "cmi_node_minus_fixed": ("cmi_node_test", "fixed_test"),
        "cmi_node_minus_ap": ("cmi_node_test", "ap_test"),
        "ap_minus_fixed": ("ap_test", "fixed_test"),
        "cmi_var_minus_fixed": ("cmi_var_test", "fixed_test"),
        "cmi_var_minus_ap": ("cmi_var_test", "ap_test"),
        "cmi_var_minus_var_global": ("cmi_var_test", "var_global_test"),
        "cmi_var_sep_minus_fixed": ("cmi_var_sep_test", "fixed_test"),
        "cmi_var_sep_minus_ap": ("cmi_var_sep_test", "ap_test"),
        "cmi_var_sep_minus_var_global": ("cmi_var_sep_test", "var_global_test"),
        "var_global_minus_fixed": ("var_global_test", "fixed_test"),
        "var_global_minus_ap": ("var_global_test", "ap_test"),
        "cmi_look_minus_fixed": ("cmi_look_test", "fixed_test"),
        "cmi_look_minus_ap": ("cmi_look_test", "ap_test"),
        "cmi_skip_minus_fixed_skip": ("cmi_skip_test", "fixed_skip_test"),
        "cmi_global_minus_fixed": ("cmi_global_test", "fixed_test"),
        "cmi_node_minus_global": ("cmi_node_test", "cmi_global_test"),
        "err_minus_fixed": ("err_test", "fixed_test"),
        "cmi_node_minus_err": ("cmi_node_test", "err_test"),
        "oracle_minus_fixed": ("oracle_test", "fixed_test"),
        "cmi_var_look_minus_ap": ("cmi_var_look_test", "ap_test"),
    }
    out["comparisons"] = {
        name: paired([r[a] for r in runs], [r[b] for r in runs]) for name, (a, b) in pairs.items()
    }
    out["fixed_depths"] = [r["fixed_depth"] for r in runs]
    out["fixed_skip_depths"] = [r["fixed_skip_depth"] for r in runs]
    out["var_global_hops"] = [r["var_global_hops"] for r in runs]
    out["var_mean_hop"] = np.mean([r["cmi_var_mean_hop"] for r in runs], axis=0).tolist()
    out["var_sep_mean_hop"] = np.mean([r["cmi_var_sep_mean_hop"] for r in runs], axis=0).tolist()
    out["var_sep_always_frac"] = np.mean([r["cmi_var_sep_always"] for r in runs], axis=0).tolist()
    out["mean_var_cmi"] = np.mean([r["mean_var_cmi"] for r in runs], axis=0).tolist()
    out["mean_cmi"] = np.mean([r["mean_cmi"] for r in runs], axis=0).tolist()
    return out


def fmt(block):
    return f"{block['mean']:.3f} ± {block['sd']:.3f}"


def write_summary(path, bundles, elapsed, n_seeds):
    lines = ["# Idea 17 experiment summary", "", f"Seeds: {n_seeds}. Elapsed seconds: {elapsed:.1f}.", ""]
    for name, summary in bundles.items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"- degree: {fmt(summary['degree'])}")
        lines.append(f"- window purity: {fmt(summary['purity'])}")
        lines.append(f"- fixed-depth no-skip test MSE: {fmt(summary['fixed_test'])}; depths {summary['fixed_depths']}")
        lines.append(f"- fixed-depth skip test MSE: {fmt(summary['fixed_skip_test'])}; depths {summary['fixed_skip_depths']}")
        lines.append(f"- AP-GCN-style test MSE: {fmt(summary['ap_test'])}; mean hop {fmt(summary['ap_hop'])}")
        lines.append(f"- node incremental CMI test MSE: {fmt(summary['cmi_node_test'])}; mean hop {fmt(summary['cmi_node_hop'])}")
        lines.append(f"- lookahead node CMI test MSE: {fmt(summary['cmi_look_test'])}")
        lines.append(f"- skip node CMI test MSE: {fmt(summary['cmi_skip_test'])}")
        lines.append(f"- variable incremental CMI test MSE: {fmt(summary['cmi_var_test'])}; mean hop {fmt(summary['cmi_var_hop'])}")
        lines.append(f"- variable CMI mean hops: {summary['var_mean_hop']}")
        lines.append(f"- per-variable tau CMI test MSE: {fmt(summary['cmi_var_sep_test'])}")
        lines.append(f"- per-variable tau mean hops: {summary['var_sep_mean_hop']}")
        lines.append(f"- per-variable tau always-continue fraction: {summary['var_sep_always_frac']}")
        lines.append(f"- variable lookahead CMI test MSE: {fmt(summary['cmi_var_look_test'])}")
        lines.append(f"- global variable hops test MSE: {fmt(summary['var_global_test'])}; hops {summary['var_global_hops']}")
        lines.append(f"- global incremental CMI test MSE: {fmt(summary['cmi_global_test'])}")
        lines.append(f"- local error stop test MSE: {fmt(summary['err_test'])}")
        lines.append(f"- node oracle test MSE: {fmt(summary['oracle_test'])}")
        lines.append(f"- CMI AUROC: {fmt(summary['auroc_cmi'])}; local error-gain AUROC: {fmt(summary['auroc_gain'])}")
        lines.append(f"- mean local incremental CMI by hop: {summary['mean_cmi']}")
        lines.append("")
        for ck, cv in summary["comparisons"].items():
            lines.append(f"- {ck}: {cv['mean']:+.3f}, t = {cv['t']:.2f}, p = {cv['p']:.3f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--settings", nargs="+", default=["variable", "local_range", "delayed", "random"])
    args = parser.parse_args()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_runs = []
    bundles = {}
    for setting in args.settings:
        runs = []
        for s in range(args.seeds):
            rec = run_seed(1000 + s, setting=setting)
            runs.append(rec)
            all_runs.append(rec)
            print(
                f"{setting} seed {s}: fixed {rec['fixed_test']:.3f} (k={rec['fixed_depth']}) "
                f"ap {rec['ap_test']:.3f} cmi {rec['cmi_node_test']:.3f} "
                f"var {rec['cmi_var_test']:.3f} globvar {rec['var_global_test']:.3f} "
                f"oracle {rec['oracle_test']:.3f} auroc {rec['auroc_cmi']:.3f}",
                flush=True,
            )
        bundles[setting] = summarize(runs)
    elapsed = time.time() - t0
    (out_dir / "runs.json").write_text(json.dumps(all_runs, indent=2))
    (out_dir / "aggregate.json").write_text(json.dumps(bundles, indent=2))
    write_summary(out_dir / "summary.md", bundles, elapsed, args.seeds)
    print(f"elapsed {elapsed:.1f}s")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
