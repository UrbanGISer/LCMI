#!/usr/bin/env python3
"""Idea 27: identifiability bounds for graph-local effects.

Non-spatial graphs only. The proposed method uses the graph-regularized
linear-head construction: over the near-optimal set of coefficient fields,
report the min/max local slope and a three-way sign conclusion. Local CMI
uses the same graph neighborhood and is unsigned.

The falsification asks whether that bound adds anything beyond
(1) ordinary prediction-equivalence checks and
(2) the standard error of a local linear head.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Graphs and data
# ---------------------------------------------------------------------------

def sbm_graph(n, n_blocks, p_in, p_out, rng):
    block = np.repeat(np.arange(n_blocks), n // n_blocks)
    if block.size < n:
        block = np.concatenate([block, rng.integers(0, n_blocks, n - block.size)])
    rng.shuffle(block)
    same = block[:, None] == block[None, :]
    prob = np.where(same, p_in, p_out)
    upper = np.triu(rng.random((n, n)) < prob, 1)
    adj = upper | upper.T
    np.fill_diagonal(adj, False)
    degree = adj.sum(axis=1)
    for i in np.flatnonzero(degree == 0):
        cand = np.flatnonzero((block == block[i]) & (np.arange(n) != i))
        if cand.size == 0:
            cand = np.flatnonzero(np.arange(n) != i)
        j = int(rng.choice(cand))
        adj[i, j] = adj[j, i] = True
    return adj, block


def er_graph(n, p, rng):
    upper = np.triu(rng.random((n, n)) < p, 1)
    adj = upper | upper.T
    np.fill_diagonal(adj, False)
    degree = adj.sum(axis=1)
    for i in np.flatnonzero(degree == 0):
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        adj[i, j] = adj[j, i] = True
    block = np.repeat(np.arange(4), n // 4)
    if block.size < n:
        block = np.concatenate([block, np.zeros(n - block.size, dtype=int)])
    rng.shuffle(block)
    return adj, block


def edges_from_adj(adj):
    ii, jj = np.where(np.triu(adj, 1))
    return np.stack([ii, jj], axis=1)


def adj_list(adj):
    return [np.flatnonzero(adj[i]) for i in range(adj.shape[0])]


def bfs_window(neighbors, source, max_hop, cap):
    hop = {source: 0}
    order = [source]
    frontier = [source]
    for h in range(1, max_hop + 1):
        nxt = []
        for u in frontier:
            for v in neighbors[u]:
                v = int(v)
                if v not in hop:
                    hop[v] = h
                    order.append(v)
                    nxt.append(v)
        frontier = nxt
        if not frontier:
            break
    chosen = np.asarray(order[:cap], dtype=np.int32)
    return chosen


def build_windows(adj, max_hop, cap):
    neighbors = adj_list(adj)
    return [bfs_window(neighbors, i, max_hop, cap) for i in range(adj.shape[0])]


def diffuse(adj, values, steps):
    deg = adj.sum(axis=1).clip(min=1).astype(float)
    out = values.astype(float).copy()
    for _ in range(steps):
        out = 0.35 * out + 0.65 * ((adj.astype(float) @ out) / deg)
    return out


def simulate(adj, block, rng, mode):
    """Node mechanisms on a graph with no coordinates."""
    n = block.size
    latent = diffuse(adj, rng.normal(size=n), 3)
    latent = (latent - latent.mean()) / (latent.std() + 1e-12)
    x = latent + 0.40 * rng.normal(size=n)
    x = (x - x.mean()) / (x.std() + 1e-12)
    z = rng.normal(size=n)
    slopes = np.array([1.20, -1.20, 0.38, -0.38], dtype=float)
    beta = slopes[block]
    if mode == "collinear":
        weak = block >= 2
        z = z.copy()
        z[weak] = 0.86 * x[weak] + 0.32 * rng.normal(size=int(weak.sum()))
    y = beta * x + 0.45 * z + 0.42 * rng.normal(size=n)
    return x, z, y, beta


def neighbor_mean(adj, v):
    deg = adj.sum(axis=1).clip(min=1)
    return (adj.astype(float) @ v) / deg


# ---------------------------------------------------------------------------
# Local linear head, local CMI, graph-regularized linear head
# ---------------------------------------------------------------------------

def gaussian_cmi(x, y, z):
    n = x.size
    if n < 6:
        return 0.0
    phi = np.column_stack([np.ones(n), z])
    bx = np.linalg.lstsq(phi, x, rcond=None)[0]
    by = np.linalg.lstsq(phi, y, rcond=None)[0]
    rx = x - phi @ bx
    ry = y - phi @ by
    sx = float(rx.std())
    sy = float(ry.std())
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    r = float(np.clip(np.corrcoef(rx, ry)[0, 1], -0.999999, 0.999999))
    return float(-0.5 * math.log(1.0 - r * r))


def local_head(x, z, y, windows, ridge=1e-6):
    n = x.size
    beta = np.zeros(n)
    se = np.zeros(n)
    tstat = np.zeros(n)
    fitted = np.zeros(n)
    cmi = np.zeros(n)
    for i, idx in enumerate(windows):
        xi, zi, yi = x[idx], z[idx], y[idx]
        phi = np.column_stack([np.ones(idx.size), xi, zi])
        gram = phi.T @ phi + ridge * np.eye(3)
        theta = np.linalg.solve(gram, phi.T @ yi)
        resid = yi - phi @ theta
        dof = max(idx.size - 3, 1)
        sigma2 = float(resid @ resid) / dof
        cov = sigma2 * np.linalg.inv(gram)
        se_i = math.sqrt(max(float(cov[1, 1]), 0.0))
        beta[i] = float(theta[1])
        se[i] = se_i
        tstat[i] = beta[i] / se_i if se_i > 0 else 0.0
        fitted[i] = float(theta[0] + theta[1] * x[i] + theta[2] * z[i])
        cmi[i] = gaussian_cmi(xi, yi, zi)
    return {"beta": beta, "se": se, "t": tstat, "fitted": fitted, "cmi": cmi}


def window_grams(x, z, y, windows):
    n = x.size
    grams = np.zeros((n, 3, 3))
    rhs = np.zeros((n, 3))
    for i, idx in enumerate(windows):
        phi = np.column_stack([np.ones(idx.size), x[idx], z[idx]])
        grams[i] = phi.T @ phi
        rhs[i] = phi.T @ y[idx]
    return grams, rhs


def gcr_fit(x, z, y, windows, edges, lam, ridge=1e-4):
    """Window local heads with a graph penalty on the coefficient field."""
    n = x.size
    p = 3
    dim = n * p
    grams, rhs = window_grams(x, z, y, windows)
    a = np.zeros((dim, dim))
    g = np.zeros(dim)
    for i in range(n):
        sl = slice(i * p, (i + 1) * p)
        a[sl, sl] += grams[i]
        g[sl] += rhs[i]
    for i, j in edges:
        for k in range(p):
            ia, ja = int(i) * p + k, int(j) * p + k
            a[ia, ia] += lam
            a[ja, ja] += lam
            a[ia, ja] -= lam
            a[ja, ia] -= lam
    a.flat[:: dim + 1] += ridge
    theta = np.linalg.solve(a, g)
    coef = theta.reshape(n, 3)
    phi = np.column_stack([np.ones(n), x, z])
    fitted = np.sum(phi * coef, axis=1)
    sse = float(np.sum((y - fitted) ** 2))
    train_loss = 0.0
    for i, idx in enumerate(windows):
        phi_w = np.column_stack([np.ones(idx.size), x[idx], z[idx]])
        resid = y[idx] - phi_w @ coef[i]
        train_loss += float(resid @ resid)
    for i, j in edges:
        train_loss += lam * float(np.sum((coef[int(i)] - coef[int(j)]) ** 2))
    train_loss += ridge * float(theta @ theta)
    return {
        "theta": theta,
        "coef": coef,
        "beta": coef[:, 1].copy(),
        "fitted": fitted,
        "sse": sse,
        "train_loss": train_loss,
        "A": a,
        "phi": phi,
        "grams": grams,
    }


def gcr_uncertainty(fit, y):
    n = y.size
    ainv = np.linalg.inv(fit["A"])
    # Approximate smoother df from each node's own design row.
    edf = 0.0
    phi = fit["phi"]
    for i in range(n):
        block = ainv[i * 3 : (i + 1) * 3, i * 3 : (i + 1) * 3]
        edf += float(phi[i] @ block @ phi[i])
    dof = max(n - edf, 1.0)
    sigma2 = float(np.sum((y - fit["fitted"]) ** 2)) / dof
    se = np.zeros(n)
    unit = np.zeros(n)
    for i in range(n):
        unit[i] = math.sqrt(max(float(ainv[i * 3 + 1, i * 3 + 1]), 0.0))
        se[i] = math.sqrt(max(sigma2, 0.0)) * unit[i]
    return se, unit, ainv, sigma2, edf


def rashomon_halfwidth(unit, eps):
    return np.sqrt(np.maximum(eps, 0.0)) * unit


def sample_rashomon(theta, ainv, eps, n_models, rng):
    dim = theta.size
    evals, evecs = np.linalg.eigh(ainv)
    evals = np.clip(evals, 0.0, None)
    scale = evecs * np.sqrt(evals)
    models = []
    for _ in range(n_models):
        u = rng.normal(size=dim)
        u /= np.linalg.norm(u) + 1e-15
        delta = (scale @ u) * math.sqrt(eps) * (rng.random() ** (1.0 / dim))
        models.append(theta + delta)
    return models


def field_predictions(phi, theta):
    n = phi.shape[0]
    return np.sum(phi * theta.reshape(n, 3), axis=1)


def field_slopes(theta):
    return theta.reshape(-1, 3)[:, 1]


# ---------------------------------------------------------------------------
# Near-optimal graph predictors
# ---------------------------------------------------------------------------

def fit_linear(feat, y, ridge):
    gram = feat.T @ feat + ridge * np.eye(feat.shape[1])
    w = np.linalg.solve(gram, feat.T @ y)
    return w, feat @ w


def linear_slope_wrt_x(weights, x_index):
    return float(weights[x_index])


def train_mlp(feat, y, seed, hidden=16, steps=280, lr=0.04):
    rng = np.random.default_rng(seed)
    n, d = feat.shape
    w1 = rng.normal(scale=0.35, size=(d, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(scale=0.35, size=hidden)
    b2 = 0.0
    for _ in range(steps):
        h = np.maximum(feat @ w1 + b1, 0.0)
        pred = h @ w2 + b2
        err = pred - y
        grad_w2 = h.T @ err / n
        grad_b2 = float(err.mean())
        dh = np.outer(err, w2) / n
        dh[h <= 0] = 0.0
        grad_w1 = feat.T @ dh
        grad_b1 = dh.sum(axis=0)
        w2 -= lr * grad_w2
        b2 -= lr * grad_b2
        w1 -= lr * grad_w1
        b1 -= lr * grad_b1
    h = np.maximum(feat @ w1 + b1, 0.0)
    pred = h @ w2 + b2
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "pred": pred}


def mlp_predict(model, feat):
    h = np.maximum(feat @ model["w1"] + model["b1"], 0.0)
    return h @ model["w2"] + model["b2"]


def mlp_slope(model, feat, x_col, h=0.05):
    plus = feat.copy()
    minus = feat.copy()
    plus[:, x_col] += h
    minus[:, x_col] -= h
    return (mlp_predict(model, plus) - mlp_predict(model, minus)) / (2.0 * h)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def rankdata(v):
    v = np.asarray(v, dtype=float)
    order = np.argsort(v)
    ranks = np.empty(v.size, dtype=float)
    ranks[order] = np.arange(1, v.size + 1)
    sorted_v = v[order]
    i = 0
    while i < v.size:
        j = i
        while j + 1 < v.size and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    return ranks


def auroc(score, label):
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=bool)
    if label.sum() == 0 or (~label).sum() == 0:
        return float("nan")
    ranks = rankdata(score)
    n_pos = int(label.sum())
    n_neg = int((~label).sum())
    sum_pos = float(ranks[label].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 3:
        return float("nan")
    ra = rankdata(a)
    rb = rankdata(b)
    if float(ra.std()) < 1e-12 or float(rb.std()) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def sign_error(beta_hat, beta_true):
    return (np.sign(beta_hat) != np.sign(beta_true)) & (np.abs(beta_true) > 1e-12)


def mean_sd(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return float(v.mean()), sd


def paired_t(diff):
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    n = diff.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    t = mean / (sd / math.sqrt(n)) if sd > 0 else 0.0
    return mean, sd, t


def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() < 1e-15 or b.std() < 1e-15:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# One seed / regime
# ---------------------------------------------------------------------------

def run_one(seed, graph_kind, mode, lam=1.6, n_models=28):
    rng = np.random.default_rng(seed)
    n = 240
    if graph_kind == "sbm":
        adj, block = sbm_graph(n, 4, 0.18, 0.008, rng)
    else:
        adj, block = er_graph(n, 0.050, rng)
    x, z, y, beta_true = simulate(adj, block, rng, "aligned" if mode == "mixed" else mode)
    mx = neighbor_mean(adj, x)
    mz = neighbor_mean(adj, z)
    edges = edges_from_adj(adj)
    windows = build_windows(adj, max_hop=1, cap=24)
    head = local_head(x, z, y, windows)
    fit = gcr_fit(x, z, y, windows, edges, lam=lam)
    se_gcr, unit, ainv, sigma2, edf = gcr_uncertainty(fit, y)
    t_gcr = fit["beta"] / np.clip(se_gcr, 1e-12, None)

    mse = fit["sse"] / n
    # Predictive budget: unique-node SSE may rise by 4%. The same number is
    # used as the radius of the training-loss ellipsoid, whose curvature is A.
    eps_pred = 0.04 * fit["sse"]
    half_pred = rashomon_halfwidth(unit, eps_pred)
    half_ci = 1.96 * se_gcr

    models = sample_rashomon(fit["theta"], ainv, eps_pred, n_models, rng)
    pred_mat = np.stack([field_predictions(fit["phi"], th) for th in models], axis=0)
    slope_mat = np.stack([field_slopes(th) for th in models], axis=0)
    mse_arr = np.mean((pred_mat - y[None, :]) ** 2, axis=1)
    keep = mse_arr <= mse * 1.04 + 1e-12
    if int(keep.sum()) < 4:
        keep = np.ones(n_models, dtype=bool)
    pred_keep = pred_mat[keep]
    slope_keep = slope_mat[keep]
    pred_corr = np.array(
        [safe_corr(fit["fitted"], pred_keep[k]) for k in range(pred_keep.shape[0])]
    )
    node_pred_std = pred_keep.std(axis=0)
    emp_min = slope_keep.min(axis=0)
    emp_max = slope_keep.max(axis=0)
    emp_flip = (emp_min <= 0.0) & (emp_max >= 0.0)
    base_sign = np.sign(fit["beta"])
    node_sign_disagree = np.mean(np.sign(slope_keep) != base_sign[None, :], axis=0)

    bound_cross = np.abs(fit["beta"]) <= half_pred
    ci_cross = np.abs(fit["beta"]) <= half_ci
    head_cross = np.abs(head["t"]) < 1.96
    err_head = sign_error(head["beta"], beta_true)
    err_gcr = sign_error(fit["beta"], beta_true)

    # Near-optimal graph predictors: ordinary prediction-equivalence set.
    ones = np.ones(n)
    candidates = []
    specs = [
        ("self", np.column_stack([ones, x, z]), 0.2, 1),
        ("neighbor", np.column_stack([ones, mx, z]), 0.2, None),
        ("sgc", np.column_stack([ones, x, z, mx, mz]), 0.2, 1),
        ("sgc_ridge", np.column_stack([ones, x, z, mx, mz]), 2.5, 1),
        ("no_self", np.column_stack([ones, z, mx, mz]), 0.2, None),
    ]
    for name, feat, ridge, x_index in specs:
        w, pred = fit_linear(feat, y, ridge)
        if x_index is None:
            # Own x is absent: finite difference of own x is ~0, except through
            # neighbor means if the node's x also enters a neighbor feature.
            slope = np.zeros(n)
            if name in ("neighbor", "no_self"):
                # Perturb own x and rebuild neighbor means.
                h = 0.05
                mx_p = neighbor_mean(adj, x + h)
                mx_m = neighbor_mean(adj, x - h)
                if name == "neighbor":
                    feat_p = np.column_stack([ones, mx_p, z])
                    feat_m = np.column_stack([ones, mx_m, z])
                else:
                    feat_p = np.column_stack([ones, z, mx_p, mz])
                    feat_m = np.column_stack([ones, z, mx_m, mz])
                slope = (feat_p @ w - feat_m @ w) / (2.0 * h)
        else:
            slope = np.full(n, linear_slope_wrt_x(w, x_index))
            if name.startswith("sgc"):
                h = 0.05
                mx_p = neighbor_mean(adj, x + h)
                mx_m = neighbor_mean(adj, x - h)
                feat_p = np.column_stack([ones, x + h, z, mx_p, mz])
                feat_m = np.column_stack([ones, x - h, z, mx_m, mz])
                slope = (feat_p @ w - feat_m @ w) / (2.0 * h)
        candidates.append(
            {
                "name": name,
                "mse": float(np.mean((y - pred) ** 2)),
                "pred": pred,
                "slope": slope,
            }
        )
    feat_mlp = np.column_stack([ones, x, z, mx, mz])
    for k in range(4):
        model = train_mlp(feat_mlp, y, seed=10_000 + 17 * seed + k)
        slope = mlp_slope(model, feat_mlp, x_col=1)
        # Neighbor means also change when own x changes; add that path.
        h = 0.05
        mx_p = neighbor_mean(adj, x + h)
        mx_m = neighbor_mean(adj, x - h)
        feat_p = np.column_stack([ones, x + h, z, mx_p, mz])
        feat_m = np.column_stack([ones, x - h, z, mx_m, mz])
        slope = (mlp_predict(model, feat_p) - mlp_predict(model, feat_m)) / (2.0 * h)
        candidates.append(
            {
                "name": f"mlp{k}",
                "mse": float(np.mean((y - model["pred"]) ** 2)),
                "pred": model["pred"],
                "slope": slope,
            }
        )

    best_mse = min(c["mse"] for c in candidates)
    near = [c for c in candidates if c["mse"] <= best_mse * 1.05]
    if len(near) < 2:
        near = sorted(candidates, key=lambda c: c["mse"])[:2]
    ref = min(near, key=lambda c: c["mse"])
    gnn_corr = [safe_corr(ref["pred"], c["pred"]) for c in near]
    gnn_pred_std = np.stack([c["pred"] for c in near], axis=0).std(axis=0)
    gnn_slopes = np.stack([c["slope"] for c in near], axis=0)
    gnn_sign_disagree = np.mean(np.sign(gnn_slopes) != np.sign(ref["slope"])[None, :], axis=0)
    gnn_any_disagree = gnn_sign_disagree > 0

    # Coordinate-extreme Rashomon models: the field that min/maxes one slope
    # while remaining inside the predictive near-optimal ellipsoid.
    extreme_corr = []
    extreme_flip = np.zeros(n, dtype=bool)
    extreme_pred_shift = np.zeros(n)
    for i in range(n):
        direction = ainv[:, i * 3 + 1]
        denom = math.sqrt(max(float(direction[i * 3 + 1]), 1e-18))
        step = math.sqrt(eps_pred) * direction / denom
        for signed in (fit["theta"] - step, fit["theta"] + step):
            pred = field_predictions(fit["phi"], signed)
            extreme_corr.append(safe_corr(fit["fitted"], pred))
            extreme_pred_shift[i] = max(
                extreme_pred_shift[i], float(np.max(np.abs(pred - fit["fitted"])))
            )
            slope_i = float(field_slopes(signed)[i])
            if slope_i * fit["beta"][i] <= 0 and abs(fit["beta"][i]) > 1e-12:
                extreme_flip[i] = True

    # Graph-edit radius of the local head. Only node i's window is refit.
    rng_edit = np.random.default_rng(seed + 10007)
    subset = np.sort(rng_edit.choice(n, size=48, replace=False))
    radius_sub = np.full(subset.size, 3, dtype=int)

    def local_slope_on_window(window):
        phi = np.column_stack([np.ones(window.size), x[window], z[window]])
        gram = phi.T @ phi + 1e-6 * np.eye(3)
        theta = np.linalg.solve(gram, phi.T @ y[window])
        return float(theta[1])

    for t, i in enumerate(subset):
        nbrs = np.flatnonzero(adj[i])
        flipped = False
        for j in nbrs:
            adj2 = adj.copy()
            adj2[i, j] = adj2[j, i] = False
            window = bfs_window(adj_list(adj2), int(i), 1, 24)
            b = local_slope_on_window(window)
            if b * head["beta"][i] <= 0 and abs(head["beta"][i]) > 1e-12:
                radius_sub[t] = 1
                flipped = True
                break
        if flipped or nbrs.size < 2:
            continue
        tried = 0
        for a in range(nbrs.size):
            for b_ in range(a + 1, nbrs.size):
                adj2 = adj.copy()
                j, k = int(nbrs[a]), int(nbrs[b_])
                adj2[i, j] = adj2[j, i] = False
                adj2[i, k] = adj2[k, i] = False
                window = bfs_window(adj_list(adj2), int(i), 1, 24)
                b = local_slope_on_window(window)
                tried += 1
                if b * head["beta"][i] <= 0 and abs(head["beta"][i]) > 1e-12:
                    radius_sub[t] = 2
                    flipped = True
                    break
                if tried >= 20:
                    break
            if flipped or tried >= 20:
                break

    radius_param = np.abs(fit["beta"]) / np.clip(unit, 1e-18, None)
    cover = float((~head_cross).mean())
    k_keep = max(int(round(cover * n)), 1)

    def acc_top(score, err):
        idx = np.argsort(-np.asarray(score, dtype=float))[:k_keep]
        return float(1.0 - err[idx].mean())

    score_bound = np.abs(fit["beta"]) / np.clip(half_pred, 1e-12, None)
    out = {
        "seed": int(seed),
        "graph": graph_kind,
        "mode": mode,
        "n": n,
        "mean_degree": float(adj.sum() / n),
        "mean_window": float(np.mean([w.size for w in windows])),
        "corr_x_mx": safe_corr(x, mx),
        "mse_gcr": mse,
        "mse_head": float(np.mean((y - head["fitted"]) ** 2)),
        "train_loss": float(fit["train_loss"]),
        "edf": float(edf),
        "sign_acc_head": float(1.0 - err_head.mean()),
        "sign_acc_gcr": float(1.0 - err_gcr.mean()),
        "mean_pred_corr": float(np.nanmean(pred_corr)),
        "min_pred_corr": float(np.nanmin(pred_corr)),
        "extreme_mean_pred_corr": float(np.nanmean(extreme_corr)),
        "extreme_min_pred_corr": float(np.nanmin(extreme_corr)),
        "frac_extreme_flip": float(extreme_flip.mean()),
        "extreme_pred_shift_mean": float(extreme_pred_shift.mean()),
        "self_mse": float(next(c["mse"] for c in candidates if c["name"] == "self")),
        "neighbor_mse": float(next(c["mse"] for c in candidates if c["name"] == "neighbor")),
        "near_mse_max_ratio": float(mse_arr[keep].max() / mse),
        "frac_emp_flip": float(emp_flip.mean()),
        "frac_bound_cross": float(bound_cross.mean()),
        "frac_ci_cross": float(ci_cross.mean()),
        "frac_head_cross": float(head_cross.mean()),
        "global_pred_agree": bool(float(np.nanmean(pred_corr)) >= 0.99),
        "corr_half_pred_se_gcr": safe_corr(half_pred, se_gcr),
        "corr_half_pred_se_head": safe_corr(half_pred, head["se"]),
        "corr_se_gcr_se_head": safe_corr(se_gcr, head["se"]),
        "spearman_abs_beta_radius": spearman(np.abs(fit["beta"]), radius_param),
        "spearman_abs_t_radius": spearman(np.abs(t_gcr), radius_param),
        "spearman_head_abs_beta_abs_t": spearman(np.abs(head["beta"]), np.abs(head["t"])),
        "auroc_head_inv_t": auroc(1.0 / np.clip(np.abs(head["t"]), 1e-8, None), err_head),
        "auroc_gcr_inv_t": auroc(1.0 / np.clip(np.abs(t_gcr), 1e-8, None), err_gcr),
        "auroc_bound_width": auroc(half_pred, err_gcr),
        "auroc_bound_score": auroc(1.0 / np.clip(score_bound, 1e-8, None), err_gcr),
        "auroc_bound_cross": auroc(bound_cross.astype(float), err_gcr),
        "auroc_ci_cross": auroc(ci_cross.astype(float), err_gcr),
        "auroc_pred_std": auroc(node_pred_std, err_gcr),
        "auroc_sign_disagree": auroc(node_sign_disagree, err_gcr),
        "auroc_cmi": auroc(-head["cmi"], err_head),
        "auroc_head_inv_t_on_gcr_err": auroc(
            1.0 / np.clip(np.abs(head["t"]), 1e-8, None), err_gcr
        ),
        "frac_err_head": float(err_head.mean()),
        "frac_err_gcr": float(err_gcr.mean()),
        "frac_err_head_given_confident": float(
            err_head[~head_cross].mean() if np.any(~head_cross) else 0.0
        ),
        "coverage_head_ci": float((~head_cross).mean()),
        "coverage_gcr_ci": float((~ci_cross).mean()),
        "coverage_bound": float((~bound_cross).mean()),
        "sign_acc_head_ci": float(
            1.0 - err_head[~head_cross].mean() if np.any(~head_cross) else float("nan")
        ),
        "sign_acc_gcr_ci": float(
            1.0 - err_gcr[~ci_cross].mean() if np.any(~ci_cross) else float("nan")
        ),
        "sign_acc_bound": float(
            1.0 - err_gcr[~bound_cross].mean() if np.any(~bound_cross) else float("nan")
        ),
        "gnn_n_near": int(len(near)),
        "gnn_best_mse": float(best_mse),
        "gnn_mean_pred_corr": float(np.nanmean(gnn_corr)),
        "gnn_min_pred_corr": float(np.nanmin(gnn_corr)),
        "gnn_frac_sign_disagree": float(gnn_any_disagree.mean()),
        "gnn_auroc_pred_std": auroc(gnn_pred_std, gnn_any_disagree),
        "gnn_auroc_head_inv_t": auroc(
            1.0 / np.clip(np.abs(head["t"]), 1e-8, None), gnn_any_disagree
        ),
        "gnn_auroc_bound_score": auroc(
            1.0 / np.clip(score_bound, 1e-8, None), gnn_any_disagree
        ),
        "gnn_near_names": ",".join(c["name"] for c in near),
        "radius_edit_mean": float(radius_sub.mean()),
        "radius_edit_frac1": float((radius_sub == 1).mean()),
        "radius_edit_frac_stable": float((radius_sub == 3).mean()),
        "spearman_edit_abs_beta": spearman(
            np.abs(head["beta"][subset]), radius_sub.astype(float)
        ),
        "spearman_edit_abs_t": spearman(
            np.abs(head["t"][subset]), radius_sub.astype(float)
        ),
        "edit_auroc_inv_t": auroc(
            1.0 / np.clip(np.abs(head["t"][subset]), 1e-8, None), radius_sub <= 2
        ),
        "edit_auroc_inv_abs_beta": auroc(
            1.0 / np.clip(np.abs(head["beta"][subset]), 1e-8, None), radius_sub <= 2
        ),
        "mean_cmi": float(head["cmi"].mean()),
        "corr_cmi_abs_t": safe_corr(head["cmi"], np.abs(head["t"])),
        "matched_cover": cover,
        "matched_acc_head": acc_top(np.abs(head["t"]), err_head),
        "matched_acc_bound_on_gcr": acc_top(score_bound, err_gcr),
        "matched_acc_head_on_gcr": acc_top(np.abs(head["t"]), err_gcr),
        "matched_acc_pred": acc_top(-node_pred_std, err_gcr),
        "matched_acc_gcr_t": acc_top(np.abs(t_gcr), err_gcr),
        "spearman_bound_score_abs_t": spearman(score_bound, np.abs(t_gcr)),
    }
    return out


KEYS = [
    "mean_degree",
    "mean_window",
    "corr_x_mx",
    "mse_gcr",
    "mse_head",
    "train_loss",
    "edf",
    "sign_acc_head",
    "sign_acc_gcr",
    "mean_pred_corr",
    "min_pred_corr",
    "extreme_mean_pred_corr",
    "extreme_min_pred_corr",
    "frac_extreme_flip",
    "extreme_pred_shift_mean",
    "self_mse",
    "neighbor_mse",
    "near_mse_max_ratio",
    "frac_emp_flip",
    "frac_bound_cross",
    "frac_ci_cross",
    "frac_head_cross",
    "corr_half_pred_se_gcr",
    "corr_half_pred_se_head",
    "corr_se_gcr_se_head",
    "spearman_abs_beta_radius",
    "spearman_abs_t_radius",
    "spearman_head_abs_beta_abs_t",
    "spearman_bound_score_abs_t",
    "auroc_head_inv_t",
    "auroc_gcr_inv_t",
    "auroc_bound_width",
    "auroc_bound_score",
    "auroc_bound_cross",
    "auroc_ci_cross",
    "auroc_pred_std",
    "auroc_sign_disagree",
    "auroc_cmi",
    "auroc_head_inv_t_on_gcr_err",
    "frac_err_head",
    "frac_err_gcr",
    "frac_err_head_given_confident",
    "coverage_head_ci",
    "coverage_gcr_ci",
    "coverage_bound",
    "sign_acc_head_ci",
    "sign_acc_gcr_ci",
    "sign_acc_bound",
    "gnn_n_near",
    "gnn_best_mse",
    "gnn_mean_pred_corr",
    "gnn_min_pred_corr",
    "gnn_frac_sign_disagree",
    "gnn_auroc_pred_std",
    "gnn_auroc_head_inv_t",
    "gnn_auroc_bound_score",
    "radius_edit_mean",
    "radius_edit_frac1",
    "radius_edit_frac_stable",
    "spearman_edit_abs_beta",
    "spearman_edit_abs_t",
    "edit_auroc_inv_t",
    "edit_auroc_inv_abs_beta",
    "matched_cover",
    "matched_acc_head",
    "matched_acc_bound_on_gcr",
    "matched_acc_head_on_gcr",
    "matched_acc_pred",
    "matched_acc_gcr_t",
    "mean_cmi",
    "corr_cmi_abs_t",
    "global_pred_agree",
]


def aggregate(runs, keys):
    summary = {}
    for key in keys:
        vals = [r[key] for r in runs]
        if isinstance(vals[0], bool):
            summary[key] = float(np.mean(vals))
        else:
            m, s = mean_sd(vals)
            summary[key] = {"mean": m, "sd": s}
    return summary


def fmt(summary, key, digits=3):
    item = summary[key]
    if isinstance(item, dict):
        return f"{item['mean']:.{digits}f} ± {item['sd']:.{digits}f}"
    return f"{item:.{digits}f}"


def paired_block(runs, a, b):
    diff = np.array([r[a] - r[b] for r in runs], dtype=float)
    mean, sd, t = paired_t(diff)
    return {"mean": mean, "sd": sd, "t": t}


def write_summary(path, payload):
    lines = ["# Idea 27 identifiability retest", ""]
    lines.append(f"CPU seconds: {payload['seconds']:.1f}")
    lines.append(f"Seeds: {payload['seeds']}")
    lines.append("")
    for regime, block in payload["regimes"].items():
        lines.append(f"## {regime}")
        lines.append("")
        summary = block["summary"]
        for key in block["keys"]:
            lines.append(f"- {key}: {fmt(summary, key, 4)}")
        lines.append("")
        lines.append("Paired differences:")
        for name, trip in block["paired"].items():
            lines.append(
                f"- {name}: {trip['mean']:.4f} ± {trip['sd']:.4f}, t = {trip['t']:.2f}"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=str, default="results")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = [
        ("sbm_aligned", "sbm", "aligned"),
        ("sbm_collinear", "sbm", "collinear"),
        ("er_mixed", "er", "mixed"),
    ]
    t0 = time.time()
    all_runs = []
    payload = {"seeds": args.seeds, "regimes": {}}
    for name, graph, mode in regimes:
        runs = []
        for seed in range(args.seeds):
            print(f"run {name} seed={seed}", flush=True)
            rec = run_one(seed, graph, mode)
            rec["regime"] = name
            runs.append(rec)
            all_runs.append(rec)
        summary = aggregate(runs, KEYS)
        paired = {
            "auroc_bound_score - auroc_gcr_inv_t": paired_block(
                runs, "auroc_bound_score", "auroc_gcr_inv_t"
            ),
            "auroc_pred_std - auroc_gcr_inv_t": paired_block(
                runs, "auroc_pred_std", "auroc_gcr_inv_t"
            ),
            "auroc_head_inv_t - auroc_gcr_inv_t": paired_block(
                runs, "auroc_head_inv_t", "auroc_gcr_inv_t"
            ),
            "matched_acc_bound_on_gcr - matched_acc_gcr_t": paired_block(
                runs, "matched_acc_bound_on_gcr", "matched_acc_gcr_t"
            ),
            "matched_acc_pred - matched_acc_gcr_t": paired_block(
                runs, "matched_acc_pred", "matched_acc_gcr_t"
            ),
            "matched_acc_head_on_gcr - matched_acc_gcr_t": paired_block(
                runs, "matched_acc_head_on_gcr", "matched_acc_gcr_t"
            ),
            "auroc_gcr_inv_t - auroc_head_inv_t": paired_block(
                runs, "auroc_gcr_inv_t", "auroc_head_inv_t"
            ),
            "gnn_auroc_head_inv_t - gnn_auroc_pred_std": paired_block(
                runs, "gnn_auroc_head_inv_t", "gnn_auroc_pred_std"
            ),
            "edit_auroc_inv_t - edit_auroc_inv_abs_beta": paired_block(
                runs, "edit_auroc_inv_t", "edit_auroc_inv_abs_beta"
            ),
            "auroc_cmi - auroc_head_inv_t": paired_block(
                runs, "auroc_cmi", "auroc_head_inv_t"
            ),
        }
        payload["regimes"][name] = {"summary": summary, "keys": KEYS, "paired": paired}
    payload["seconds"] = time.time() - t0
    (out_dir / "runs.json").write_text(json.dumps(all_runs, indent=2), encoding="utf-8")
    (out_dir / "aggregate.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    write_summary(out_dir / "summary.md", payload)
    print(f"done in {payload['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
