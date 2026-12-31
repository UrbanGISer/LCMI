#!/usr/bin/env python3
"""Idea 41: graph residuals and leftover conditional information.

Non-spatial stochastic block model. A baseline sees node features only.
A graph residual is fit to out-of-fold baseline residuals. Leftover
conditional information is the Gaussian residual CMI of a neighborhood
summary given the baseline features. No coordinates.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats


ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
MLP_WD = (1e-3, 1e-2, 5e-2, 2e-1)


def sbm(rng, n_comm=8, n_per=48, p_in=0.32, p_out=0.004):
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    same = comm[:, None] == comm[None, :]
    draw = rng.random((n, n)) < np.where(same, p_in, p_out)
    adj = np.triu(draw, 1).astype(np.float64)
    adj = adj + adj.T
    degree = adj.sum(1)
    for i in np.where(degree == 0)[0]:
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        adj[i, j] = adj[j, i] = 1.0
    return adj, comm


def neighbor_mean(adj, values):
    values = np.asarray(values, dtype=np.float64)
    squeeze = values.ndim == 1
    if squeeze:
        values = values[:, None]
    degree = np.maximum(adj.sum(1, keepdims=True), 1.0)
    out = (adj @ values) / degree
    return out[:, 0] if squeeze else out


def shuffle_edges(adj, rng):
    n = adj.shape[0]
    iu = np.triu_indices(n, 1)
    edges = adj[iu].copy()
    rng.shuffle(edges)
    out = np.zeros_like(adj)
    out[iu] = edges
    out = out + out.T
    degree = out.sum(1)
    for i in np.where(degree == 0)[0]:
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        out[i, j] = out[j, i] = 1.0
    return out


def ridge_fit(x, y, alpha):
    x1 = np.column_stack([np.ones(len(y)), x])
    reg = alpha * np.eye(x1.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(x1.T @ x1 + reg, x1.T @ y)


def ridge_pred(x, weights):
    x1 = np.column_stack([np.ones(x.shape[0]), x])
    return x1 @ weights


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def r2_score(y, pred):
    denom = float(np.sum((y - y.mean()) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.sum((y - pred) ** 2) / denom)


def split_indices(n, rng, train_frac=0.50, val_frac=0.20):
    idx = rng.permutation(n)
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def pick_alpha(x, y, fit_idx, val_idx):
    best = None
    for alpha in ALPHAS:
        weights = ridge_fit(x[fit_idx], y[fit_idx], alpha)
        score = mse(y[val_idx], ridge_pred(x[val_idx], weights))
        if best is None or score < best[0]:
            best = (score, alpha)
    return best[1]


def fit_ridge_selected(x, y, train_idx, val_idx):
    alpha = pick_alpha(x, y, train_idx, val_idx)
    weights = ridge_fit(x[train_idx], y[train_idx], alpha)
    return ridge_pred(x, weights), alpha


def oof_baseline(x, y, train_idx, alpha, rng, folds=2):
    oof = np.full(len(y), np.nan)
    fold_id = rng.integers(0, folds, size=len(train_idx))
    for fold in range(folds):
        fit = train_idx[fold_id != fold]
        hold = train_idx[fold_id == fold]
        if len(fit) == 0 or len(hold) == 0:
            continue
        weights = ridge_fit(x[fit], y[fit], alpha)
        oof[hold] = ridge_pred(x[hold], weights)
    return oof


def gaussian_cmi(resid_y, resid_g):
    if resid_y.std() < 1e-10 or resid_g.std() < 1e-10:
        return 0.0, 0.0
    corr = float(np.corrcoef(resid_y, resid_g)[0, 1])
    r2 = float(np.clip(corr * corr, 0.0, 0.999))
    return float(-0.5 * np.log(1.0 - r2)), r2


def leftover_cmi_from_prediction(y, pred, graph_summary, train_idx, eval_idx):
    return leftover_cmi(np.asarray(pred, dtype=np.float64)[:, None], y, graph_summary, train_idx, eval_idx)


def oof_mlp_baseline(x, y, train_idx, wd, seed, folds=2):
    oof = np.full(len(y), np.nan)
    fold_id = np.arange(len(train_idx)) % folds
    mean, scale = standardize_fit(x[train_idx])
    for fold in range(folds):
        fit = train_idx[fold_id != fold]
        hold = train_idx[fold_id == fold]
        # Hold out a slice of the fit fold for early stopping.
        cut = max(len(fit) // 5, 8)
        inner_val = fit[:cut]
        inner_fit = fit[cut:]
        x_fit = apply_standardize(x[inner_fit], mean, scale)
        x_val = apply_standardize(x[inner_val], mean, scale)
        y_mean = float(y[inner_fit].mean())
        y_scale = float(max(y[inner_fit].std(), 1e-6))
        model = MLP(x.shape[1], 24, np.random.default_rng(seed + 17 * fold))
        model.fit(
            x_fit,
            (y[inner_fit] - y_mean) / y_scale,
            x_val,
            (y[inner_val] - y_mean) / y_scale,
            rng=np.random.default_rng(seed + 19 * fold),
            wd=wd,
        )
        oof[hold] = model.forward(apply_standardize(x[hold], mean, scale))[0] * y_scale + y_mean
    return oof


def leftover_cmi(x_cond, y, graph_summary, train_idx, eval_idx, alpha=1.0):
    y_w = ridge_fit(x_cond[train_idx], y[train_idx], alpha)
    g_w = ridge_fit(x_cond[train_idx], graph_summary[train_idx], alpha)
    resid_y = y[eval_idx] - ridge_pred(x_cond[eval_idx], y_w)
    resid_g = graph_summary[eval_idx] - ridge_pred(x_cond[eval_idx], g_w)
    return gaussian_cmi(resid_y, resid_g)


def permutation_cmi_threshold(x_cond, y, graph_summary, train_idx, eval_idx, rng, n_perm=40):
    y_w = ridge_fit(x_cond[train_idx], y[train_idx], 1.0)
    g_w = ridge_fit(x_cond[train_idx], graph_summary[train_idx], 1.0)
    resid_y = y[eval_idx] - ridge_pred(x_cond[eval_idx], y_w)
    resid_g = graph_summary[eval_idx] - ridge_pred(x_cond[eval_idx], g_w)
    null = []
    for _ in range(n_perm):
        shuffled = rng.permutation(resid_y)
        cmi, _ = gaussian_cmi(shuffled, resid_g)
        null.append(cmi)
    return float(np.quantile(null, 0.95))


def hop_window(adj, node, max_hop=2, cap=24):
    seen = {int(node)}
    frontier = [int(node)]
    ordered = [int(node)]
    for _ in range(max_hop):
        nxt = []
        for src in frontier:
            for dst in np.where(adj[src] > 0)[0]:
                dst = int(dst)
                if dst not in seen:
                    seen.add(dst)
                    nxt.append(dst)
                    ordered.append(dst)
        frontier = nxt
        if len(ordered) >= cap:
            break
    return ordered[:cap]


def local_leftover_cmi(adj, x_cond, y, graph_summary, train_idx, eval_idx, min_n=10):
    train_set = set(int(i) for i in train_idx)
    scores = []
    for node in eval_idx:
        members = [j for j in hop_window(adj, node) if j in train_set]
        if len(members) < min_n:
            continue
        members = np.asarray(members, dtype=int)
        if x_cond.shape[1] + 2 >= len(members):
            continue
        try:
            y_w = ridge_fit(x_cond[members], y[members], 3.0)
            g_w = ridge_fit(x_cond[members], graph_summary[members], 3.0)
        except np.linalg.LinAlgError:
            continue
        resid_y = y[members] - ridge_pred(x_cond[members], y_w)
        resid_g = graph_summary[members] - ridge_pred(x_cond[members], g_w)
        cmi, _ = gaussian_cmi(resid_y, resid_g)
        scores.append(cmi)
    if not scores:
        return float("nan"), 0
    return float(np.mean(scores)), len(scores)


def local_residual_head(adj, x_graph, resid, base_pred, train_idx, eval_nodes, min_n=10):
    train_set = set(int(i) for i in train_idx)
    pred = base_pred.copy()
    used = 0
    fallback = 0
    global_w = ridge_fit(x_graph[train_idx], resid[train_idx], 3.0)
    global_delta = ridge_pred(x_graph, global_w)
    for node in eval_nodes:
        members = [j for j in hop_window(adj, node) if j in train_set]
        if len(members) < min_n or x_graph.shape[1] + 2 >= len(members):
            pred[node] = base_pred[node] + global_delta[node]
            fallback += 1
            continue
        members = np.asarray(members, dtype=int)
        weights = ridge_fit(x_graph[members], resid[members], 3.0)
        pred[node] = base_pred[node] + float(ridge_pred(x_graph[node:node + 1], weights)[0])
        used += 1
    return pred, used, fallback


class MLP:
    def __init__(self, d_in, hidden, rng):
        self.w1 = rng.normal(scale=0.5 / np.sqrt(d_in), size=(d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(scale=0.5 / np.sqrt(hidden), size=(hidden, 1))
        self.b2 = np.zeros(1)

    def forward(self, x):
        hidden = np.maximum(x @ self.w1 + self.b1, 0.0)
        pred = (hidden @ self.w2 + self.b2).ravel()
        return pred, hidden

    def state(self):
        return (self.w1.copy(), self.b1.copy(), self.w2.copy(), self.b2.copy())

    def load(self, state):
        self.w1, self.b1, self.w2, self.b2 = (part.copy() for part in state)

    def fit(self, x, y, x_val, y_val, rng, epochs=350, lr=0.02, wd=1e-2):
        names = ("w1", "b1", "w2", "b2")
        moment = {name: np.zeros_like(getattr(self, name)) for name in names}
        velocity = {name: np.zeros_like(getattr(self, name)) for name in names}
        best = np.inf
        best_state = self.state()
        step = 0
        n = len(y)
        for _ in range(epochs):
            pred, hidden = self.forward(x)
            err = (pred - y) / n
            grad_w2 = hidden.T @ err[:, None] + wd * self.w2
            grad_b2 = np.array([err.sum()])
            hidden_grad = err[:, None] @ self.w2.T
            hidden_grad *= hidden > 0
            grad_w1 = x.T @ hidden_grad + wd * self.w1
            grad_b1 = hidden_grad.sum(0)
            grads = (grad_w1, grad_b1, grad_w2, grad_b2)
            step += 1
            for name, grad in zip(names, grads):
                moment[name] = 0.9 * moment[name] + 0.1 * grad
                velocity[name] = 0.999 * velocity[name] + 0.001 * (grad * grad)
                mhat = moment[name] / (1.0 - 0.9 ** step)
                vhat = velocity[name] / (1.0 - 0.999 ** step)
                setattr(self, name, getattr(self, name) - lr * mhat / (np.sqrt(vhat) + 1e-8))
            val_pred, _ = self.forward(x_val)
            val_mse = mse(y_val, val_pred)
            if val_mse < best:
                best = val_mse
                best_state = self.state()
        self.load(best_state)
        return best


def standardize_fit(train):
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def apply_standardize(x, mean, scale):
    return (x - mean) / scale


def fit_mlp_selected(x, y, train_idx, val_idx, seed):
    mean, scale = standardize_fit(x[train_idx])
    x_train = apply_standardize(x[train_idx], mean, scale)
    x_val = apply_standardize(x[val_idx], mean, scale)
    y_mean = float(y[train_idx].mean())
    y_scale = float(max(y[train_idx].std(), 1e-6))
    y_train = (y[train_idx] - y_mean) / y_scale
    y_val = (y[val_idx] - y_mean) / y_scale
    best = None
    for wd in MLP_WD:
        model = MLP(x.shape[1], 24, np.random.default_rng(seed))
        model.fit(
            x_train,
            y_train,
            x_val,
            y_val,
            rng=np.random.default_rng(seed + 1),
            wd=wd,
        )
        val_pred = model.forward(x_val)[0] * y_scale + y_mean
        score = mse(y[val_idx], val_pred)
        if best is None or score < best[0]:
            best = (score, wd, model, mean, scale, y_mean, y_scale)
    _, wd, model, mean, scale, y_mean, y_scale = best
    pred = model.forward(apply_standardize(x, mean, scale))[0] * y_scale + y_mean
    return pred, wd


def make_complement(rng, lam, adj):
    n = adj.shape[0]
    x = rng.normal(size=n)
    u = rng.normal(size=n)
    u_obs = u + rng.normal(scale=0.70, size=n)
    noise = rng.normal(size=(n, 2))
    neighbor_u = neighbor_mean(adj, u)
    y = x + 0.35 * u + lam * neighbor_u + rng.normal(scale=0.40, size=n)
    x_self = np.column_stack([x, u_obs, noise])
    x_weak = np.column_stack([x, noise])
    graph_summary = neighbor_mean(adj, u_obs)
    return y, x_self, x_weak, graph_summary


def make_redundant(rng, adj, comm):
    n = adj.shape[0]
    community_signal = rng.normal(size=int(comm.max()) + 1)[comm]
    x = rng.normal(size=n)
    y = x + 1.30 * community_signal + rng.normal(scale=0.35, size=n)
    # Baseline already observes the community signal that the graph also carries.
    x_self = np.column_stack([x, community_signal])
    graph_summary = neighbor_mean(adj, community_signal)
    return y, x_self, graph_summary


def graph_features(adj, x_self):
    hop1 = neighbor_mean(adj, x_self)
    hop2 = neighbor_mean(adj, hop1)
    return np.column_stack([hop1, hop2])


def shapley_graph(x_self, x_graph, y, train_idx, val_idx, test_idx):
    # Value is validation R^2 so the attribution score does not reuse the test labels.
    pred_self, _ = fit_ridge_selected(x_self, y, train_idx, val_idx)
    pred_graph, _ = fit_ridge_selected(x_graph, y, train_idx, val_idx)
    both = np.column_stack([x_self, x_graph])
    pred_both, _ = fit_ridge_selected(both, y, train_idx, val_idx)
    v_self = max(r2_score(y[val_idx], pred_self[val_idx]), 0.0)
    v_graph = max(r2_score(y[val_idx], pred_graph[val_idx]), 0.0)
    v_both = max(r2_score(y[val_idx], pred_both[val_idx]), 0.0)
    phi_graph = 0.5 * v_graph + 0.5 * (v_both - v_self)
    marginal = v_both - v_self
    return {
        "v_self": v_self,
        "v_graph": v_graph,
        "v_both": v_both,
        "shapley_graph": phi_graph,
        "marginal_graph": marginal,
        "mse_self": mse(y[test_idx], pred_self[test_idx]),
        "mse_both": mse(y[test_idx], pred_both[test_idx]),
    }


def run_complement(seed, lam, shuffled=False):
    rng = np.random.default_rng(seed)
    adj, _ = sbm(rng)
    y, x_self, x_weak, _ = make_complement(rng, lam, adj)
    model_adj = shuffle_edges(adj, np.random.default_rng(seed + 909)) if shuffled else adj
    graph_summary = neighbor_mean(model_adj, x_self[:, 1])
    x_graph = graph_features(model_adj, x_self)
    x_joint = np.column_stack([x_self, x_graph])
    train_idx, val_idx, test_idx = split_indices(len(y), rng)

    base_pred, base_alpha = fit_ridge_selected(x_self, y, train_idx, val_idx)
    oof = oof_baseline(x_self, y, train_idx, base_alpha, rng)
    resid_train = y[train_idx] - oof[train_idx]

    best = None
    for alpha in ALPHAS:
        weights = ridge_fit(x_graph[train_idx], resid_train, alpha)
        val_pred = base_pred[val_idx] + ridge_pred(x_graph[val_idx], weights)
        score = mse(y[val_idx], val_pred)
        if best is None or score < best[0]:
            best = (score, alpha)
    resid_w = ridge_fit(x_graph[train_idx], resid_train, best[1])
    resid_pred = base_pred + ridge_pred(x_graph, resid_w)

    scratch_pred, scratch_alpha = fit_ridge_selected(x_joint, y, train_idx, val_idx)

    mlp_scratch, mlp_scratch_wd = fit_mlp_selected(x_joint, y, train_idx, val_idx, seed + 101)
    # Residual MLP sees the same inputs and predicts the out-of-fold baseline residual.
    mlp_resid_pred_raw, mlp_resid_wd = fit_residual_mlp(
        x_joint, resid_train, y - base_pred, train_idx, val_idx, seed + 211
    )
    mlp_resid_pred = base_pred + mlp_resid_pred_raw

    local_resid = np.zeros(len(y))
    local_resid[train_idx] = resid_train
    # Local windows use OOF residuals on train nodes.
    local_pred, local_used, local_fallback = local_residual_head(
        model_adj, x_graph, local_resid, base_pred, train_idx, np.concatenate([val_idx, test_idx])
    )

    # Second baseline: an MLP on the same self features. The graph residual is unchanged.
    mlp_base, mlp_base_wd = fit_mlp_selected(x_self, y, train_idx, val_idx, seed + 307)
    mlp_base_oof = oof_mlp_baseline(x_self, y, train_idx, mlp_base_wd, seed + 307)
    mlp_base_resid = y[train_idx] - mlp_base_oof[train_idx]
    best_mlp_base = None
    for alpha in ALPHAS:
        weights = ridge_fit(x_graph[train_idx], mlp_base_resid, alpha)
        val_pred = mlp_base[val_idx] + ridge_pred(x_graph[val_idx], weights)
        score = mse(y[val_idx], val_pred)
        if best_mlp_base is None or score < best_mlp_base[0]:
            best_mlp_base = (score, alpha)
    mlp_base_w = ridge_fit(x_graph[train_idx], mlp_base_resid, best_mlp_base[1])
    mlp_base_resid_pred = mlp_base + ridge_pred(x_graph, mlp_base_w)

    cmi, partial_r2 = leftover_cmi(x_self, y, graph_summary, train_idx, val_idx)
    null_cut = permutation_cmi_threshold(x_self, y, graph_summary, train_idx, val_idx, rng)
    local_cmi, local_windows = local_leftover_cmi(
        model_adj, x_self, y, graph_summary, train_idx, val_idx
    )
    mlp_base_cmi, _ = leftover_cmi_from_prediction(
        y, mlp_base, graph_summary, train_idx, val_idx
    )
    shapley = shapley_graph(x_self, x_graph, y, train_idx, val_idx, test_idx)

    val_gain = mse(y[val_idx], base_pred[val_idx]) - mse(y[val_idx], resid_pred[val_idx])
    return {
        "seed": seed,
        "lam": lam,
        "shuffled": shuffled,
        "mean_degree": float(adj.sum() / adj.shape[0]),
        "baseline_mse": mse(y[test_idx], base_pred[test_idx]),
        "residual_mse": mse(y[test_idx], resid_pred[test_idx]),
        "local_residual_mse": mse(y[test_idx], local_pred[test_idx]),
        "scratch_linear_mse": mse(y[test_idx], scratch_pred[test_idx]),
        "scratch_mlp_mse": mse(y[test_idx], mlp_scratch[test_idx]),
        "residual_mlp_mse": mse(y[test_idx], mlp_resid_pred[test_idx]),
        "mlp_baseline_mse": mse(y[test_idx], mlp_base[test_idx]),
        "mlp_baseline_residual_mse": mse(y[test_idx], mlp_base_resid_pred[test_idx]),
        "leftover_cmi": cmi,
        "partial_r2": partial_r2,
        "local_cmi": local_cmi,
        "local_windows": local_windows,
        "cmi_null_95": null_cut,
        "cmi_above_null": bool(cmi > null_cut),
        "mlp_baseline_leftover_cmi": mlp_base_cmi,
        "val_gain": val_gain,
        "test_gain": mse(y[test_idx], base_pred[test_idx]) - mse(y[test_idx], resid_pred[test_idx]),
        "shapley_graph": shapley["shapley_graph"],
        "marginal_graph": shapley["marginal_graph"],
        "local_used": local_used,
        "local_fallback": local_fallback,
        "mlp_scratch_wd": mlp_scratch_wd,
        "mlp_resid_wd": mlp_resid_wd,
        "base_alpha": base_alpha,
        "scratch_alpha": scratch_alpha,
    }


def fit_residual_mlp(x, resid_train, val_residual, train_idx, val_idx, seed):
    mean, scale = standardize_fit(x[train_idx])
    x_train = apply_standardize(x[train_idx], mean, scale)
    x_val = apply_standardize(x[val_idx], mean, scale)
    y_mean = float(resid_train.mean())
    y_scale = float(max(resid_train.std(), 1e-6))
    y_train = (resid_train - y_mean) / y_scale
    y_val = (val_residual[val_idx] - y_mean) / y_scale
    best = None
    for wd in MLP_WD:
        model = MLP(x.shape[1], 24, np.random.default_rng(seed))
        model.fit(
            x_train,
            y_train,
            x_val,
            y_val,
            rng=np.random.default_rng(seed + 1),
            wd=wd,
        )
        val_pred = model.forward(x_val)[0] * y_scale + y_mean
        score = mse(val_residual[val_idx], val_pred)
        if best is None or score < best[0]:
            best = (score, wd, model)
    _, wd, model = best
    pred = model.forward(apply_standardize(x, mean, scale))[0] * y_scale + y_mean
    return pred, wd


def run_redundant(seed):
    rng = np.random.default_rng(10_000 + seed)
    adj, comm = sbm(rng, p_in=0.42, p_out=0.003)
    y, x_self, graph_summary = make_redundant(rng, adj, comm)
    x_graph = graph_features(adj, x_self)
    train_idx, val_idx, test_idx = split_indices(len(y), rng)
    base_pred, base_alpha = fit_ridge_selected(x_self, y, train_idx, val_idx)
    oof = oof_baseline(x_self, y, train_idx, base_alpha, rng)
    resid_train = y[train_idx] - oof[train_idx]
    best = None
    for alpha in ALPHAS:
        weights = ridge_fit(x_graph[train_idx], resid_train, alpha)
        val_pred = base_pred[val_idx] + ridge_pred(x_graph[val_idx], weights)
        score = mse(y[val_idx], val_pred)
        if best is None or score < best[0]:
            best = (score, alpha)
    resid_w = ridge_fit(x_graph[train_idx], resid_train, best[1])
    resid_pred = base_pred + ridge_pred(x_graph, resid_w)
    scratch_pred, _ = fit_ridge_selected(
        np.column_stack([x_self, x_graph]), y, train_idx, val_idx
    )
    cmi, partial_r2 = leftover_cmi(x_self, y, graph_summary, train_idx, val_idx)
    shapley = shapley_graph(x_self, x_graph, y, train_idx, val_idx, test_idx)
    return {
        "seed": seed,
        "baseline_mse": mse(y[test_idx], base_pred[test_idx]),
        "residual_mse": mse(y[test_idx], resid_pred[test_idx]),
        "scratch_linear_mse": mse(y[test_idx], scratch_pred[test_idx]),
        "leftover_cmi": cmi,
        "partial_r2": partial_r2,
        "shapley_graph": shapley["shapley_graph"],
        "marginal_graph": shapley["marginal_graph"],
        "v_graph": shapley["v_graph"],
        "v_self": shapley["v_self"],
        "test_gain": mse(y[test_idx], base_pred[test_idx]) - mse(y[test_idx], resid_pred[test_idx]),
    }


def mean_sd(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def paired(a, b):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(diff) < 2 or np.allclose(diff, diff[0]):
        t_stat = float("nan")
        p_value = float("nan")
    else:
        t_stat, p_value = stats.ttest_rel(a, b)
        t_stat = float(t_stat)
        p_value = float(p_value)
    return {
        "mean_diff": float(diff.mean()),
        "t": t_stat,
        "p": p_value,
    }


def auroc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney
    wins = 0.0
    for value in pos:
        wins += np.sum(value > neg) + 0.5 * np.sum(value == neg)
    return float(wins / (len(pos) * len(neg)))


def summarize(rows, keys):
    out = {}
    for key in keys:
        mu, sd = mean_sd([row[key] for row in rows])
        out[key] = {"mean": mu, "sd": sd}
    return out


def fmt(block, key):
    item = block[key]
    return f"{item['mean']:.3f} ± {item['sd']:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    lambdas = (0.0, 0.8, 1.6)
    complement = []
    for lam in lambdas:
        for seed in range(args.seeds):
            complement.append(run_complement(seed, lam, shuffled=False))
    shuffled = [run_complement(seed, 1.6, shuffled=True) for seed in range(args.seeds)]
    redundant = [run_redundant(seed) for seed in range(args.seeds)]
    elapsed = time.time() - started

    metric_keys = [
        "baseline_mse",
        "residual_mse",
        "local_residual_mse",
        "scratch_linear_mse",
        "scratch_mlp_mse",
        "residual_mlp_mse",
        "mlp_baseline_mse",
        "mlp_baseline_residual_mse",
        "leftover_cmi",
        "local_cmi",
        "mlp_baseline_leftover_cmi",
        "local_windows",
        "test_gain",
        "shapley_graph",
        "marginal_graph",
        "mean_degree",
    ]
    by_lam = {}
    paired_by_lam = {}
    for lam in lambdas:
        rows = [row for row in complement if row["lam"] == lam]
        by_lam[str(lam)] = summarize(rows, metric_keys)
        by_lam[str(lam)]["cmi_above_null_rate"] = float(np.mean([row["cmi_above_null"] for row in rows]))
        paired_by_lam[str(lam)] = {
            "residual_minus_baseline": paired(
                [row["residual_mse"] for row in rows],
                [row["baseline_mse"] for row in rows],
            ),
            "residual_minus_scratch_linear": paired(
                [row["residual_mse"] for row in rows],
                [row["scratch_linear_mse"] for row in rows],
            ),
            "residual_mlp_minus_scratch_mlp": paired(
                [row["residual_mlp_mse"] for row in rows],
                [row["scratch_mlp_mse"] for row in rows],
            ),
            "residual_mlp_minus_scratch_linear": paired(
                [row["residual_mlp_mse"] for row in rows],
                [row["scratch_linear_mse"] for row in rows],
            ),
            "local_minus_global_residual": paired(
                [row["local_residual_mse"] for row in rows],
                [row["residual_mse"] for row in rows],
            ),
            "mlp_baseline_residual_minus_mlp_baseline": paired(
                [row["mlp_baseline_residual_mse"] for row in rows],
                [row["mlp_baseline_mse"] for row in rows],
            ),
            "residual_minus_scratch_mlp": paired(
                [row["residual_mse"] for row in rows],
                [row["scratch_mlp_mse"] for row in rows],
            ),
        }

    labels = [0 if row["lam"] == 0.0 else 1 for row in complement]
    cmi_auc = auroc([row["leftover_cmi"] for row in complement], labels)
    local_auc = auroc([row["local_cmi"] for row in complement], labels)
    shapley_auc = auroc([row["shapley_graph"] for row in complement], labels)
    gain_auc = auroc([row["val_gain"] for row in complement], labels)
    spearman_cmi_gain = stats.spearmanr(
        [row["leftover_cmi"] for row in complement],
        [row["test_gain"] for row in complement],
    )
    # Decision: enable the graph residual when validation leftover CMI exceeds its permutation cut.
    enabled_mse = []
    always_mse = []
    baseline_mse = []
    correct = []
    for row in complement:
        use_graph = row["cmi_above_null"]
        enabled_mse.append(row["residual_mse"] if use_graph else row["baseline_mse"])
        always_mse.append(row["residual_mse"])
        baseline_mse.append(row["baseline_mse"])
        needed = row["lam"] > 0.0
        correct.append(use_graph == needed)

    shuffled_summary = summarize(shuffled, metric_keys)
    redundant_summary = summarize(
        redundant,
        [
            "baseline_mse",
            "residual_mse",
            "scratch_linear_mse",
            "leftover_cmi",
            "shapley_graph",
            "marginal_graph",
            "v_graph",
            "test_gain",
        ],
    )
    redundant_paired = {
        "residual_minus_baseline": paired(
            [row["residual_mse"] for row in redundant],
            [row["baseline_mse"] for row in redundant],
        )
    }

    aggregate = {
        "seeds": args.seeds,
        "seconds": elapsed,
        "by_lam": by_lam,
        "paired_by_lam": paired_by_lam,
        "identification": {
            "leftover_cmi_auroc": cmi_auc,
            "local_cmi_auroc": local_auc,
            "shapley_auroc": shapley_auc,
            "val_gain_auroc": gain_auc,
            "spearman_cmi_test_gain": float(spearman_cmi_gain.statistic),
            "spearman_p": float(spearman_cmi_gain.pvalue),
            "gate_accuracy": float(np.mean(correct)),
            "gated_mse": mean_sd(enabled_mse),
            "always_residual_mse": mean_sd(always_mse),
            "baseline_mse": mean_sd(baseline_mse),
            "gated_minus_always": paired(enabled_mse, always_mse),
            "gated_minus_baseline": paired(enabled_mse, baseline_mse),
        },
        "shuffled_lam_1.6": shuffled_summary,
        "shuffled_paired_residual_minus_baseline": paired(
            [row["residual_mse"] for row in shuffled],
            [row["baseline_mse"] for row in shuffled],
        ),
        "redundant": redundant_summary,
        "redundant_paired": redundant_paired,
    }

    (args.out / "runs.json").write_text(json.dumps({"complement": complement, "shuffled": shuffled, "redundant": redundant}, indent=2))
    (args.out / "aggregate.json").write_text(json.dumps(aggregate, indent=2))

    lines = [
        "# Idea 41 graph residual results",
        "",
        f"seeds: {args.seeds}",
        f"seconds: {elapsed:.1f}",
        "",
    ]
    for lam in lambdas:
        block = by_lam[str(lam)]
        pair = paired_by_lam[str(lam)]
        lines.append(f"## complement lambda={lam}")
        for key in metric_keys:
            lines.append(f"- {key}: {fmt(block, key)}")
        lines.append(f"- cmi_above_null_rate: {block['cmi_above_null_rate']:.3f}")
        for name, item in pair.items():
            lines.append(
                f"- {name}: diff {item['mean_diff']:.4f}, t {item['t']:.2f}, p {item['p']:.4f}"
            )
        lines.append("")
    ident = aggregate["identification"]
    lines.append("## identification")
    lines.append(f"- leftover CMI AUROC: {ident['leftover_cmi_auroc']:.3f}")
    lines.append(f"- local CMI AUROC: {ident['local_cmi_auroc']:.3f}")
    lines.append(f"- Shapley AUROC: {ident['shapley_auroc']:.3f}")
    lines.append(f"- val gain AUROC: {ident['val_gain_auroc']:.3f}")
    lines.append(
        f"- Spearman leftover CMI vs test gain: {ident['spearman_cmi_test_gain']:.3f}"
    )
    lines.append(f"- null gate accuracy: {ident['gate_accuracy']:.3f}")
    lines.append(
        f"- gated MSE: {ident['gated_mse'][0]:.3f} ± {ident['gated_mse'][1]:.3f}"
    )
    lines.append("")
    lines.append("## shuffled lambda=1.6")
    for key in ("baseline_mse", "residual_mse", "leftover_cmi", "test_gain"):
        lines.append(f"- {key}: {fmt(shuffled_summary, key)}")
    lines.append("")
    lines.append("## redundant")
    for key, item in redundant_summary.items():
        lines.append(f"- {key}: {item['mean']:.3f} ± {item['sd']:.3f}")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"elapsed {elapsed:.1f}s")


if __name__ == "__main__":
    main()
