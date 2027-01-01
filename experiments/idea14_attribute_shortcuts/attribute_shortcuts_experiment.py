#!/usr/bin/env python3
"""Idea 14: attribute shortcuts versus graph structure.

Non-spatial stochastic block model. Node attributes can be a training
shortcut for a community signal, or the graph can carry the signal.
A structure-first correction fits a topology-only linear head, then adds
attributes only when they reduce validation error. Local CMI and a local
linear head are scored as diagnostics of which case holds. No coordinates.
This is not the idea-41 residual-after-baseline experiment: the baseline
here is the structure head, and attributes are the residual channel.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats


ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
MLP_WD = (1e-4, 1e-3, 1e-2, 5e-2)
RHO_TRAIN = 0.95
SHIFT_RHO = {"id": 0.95, "weak": 0.30, "none": 0.0, "reverse": -0.95}


def sbm(rng, n_comm=8, n_per=48, p_in=0.32, p_out=0.004, comm=None):
    n = n_comm * n_per
    if comm is None:
        comm = np.repeat(np.arange(n_comm), n_per)
        rng.shuffle(comm)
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


def two_hop_mean(adj, values):
    return neighbor_mean(adj, neighbor_mean(adj, values))


def ridge_fit(x, y, alpha):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    x1 = np.column_stack([np.ones(len(y)), x])
    reg = alpha * np.eye(x1.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(x1.T @ x1 + reg, x1.T @ y)


def ridge_pred(x, weights):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    x1 = np.column_stack([np.ones(x.shape[0]), x])
    return x1 @ weights


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def select_alpha(x_tr, y_tr, x_va, y_va):
    best = None
    for alpha in ALPHAS:
        weights = ridge_fit(x_tr, y_tr, alpha)
        err = mse(y_va, ridge_pred(x_va, weights))
        if best is None or err < best[0]:
            best = (err, alpha, weights)
    return best[1], best[2]


def gaussian_cmi(y, z, cond):
    """Gaussian residual CMI, -0.5 log(1-R^2) after linear residualization."""
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    if cond is None or (isinstance(cond, np.ndarray) and cond.size == 0):
        y_res = y - y.mean()
        z_res = z - z.mean(0, keepdims=True)
    else:
        cond = np.asarray(cond, dtype=np.float64)
        if cond.ndim == 1:
            cond = cond[:, None]
        alpha, wy = select_alpha(cond, y, cond, y)
        y_res = y - ridge_pred(cond, wy)
        z_res = np.zeros_like(z)
        for j in range(z.shape[1]):
            _, wz = select_alpha(cond, z[:, j], cond, z[:, j])
            z_res[:, j] = z[:, j] - ridge_pred(cond, wz)
    if z_res.shape[1] == 1:
        zz = z_res[:, 0]
        denom = float(np.dot(zz, zz))
        if denom < 1e-12:
            return 0.0
        beta = float(np.dot(zz, y_res) / denom)
        resid = y_res - beta * zz
    else:
        weights = ridge_fit(z_res, y_res, 0.1)
        resid = y_res - ridge_pred(z_res, weights)
    var_y = float(np.var(y_res))
    var_r = float(np.var(resid))
    if var_y < 1e-12:
        return 0.0
    r2 = 1.0 - var_r / var_y
    r2 = min(max(r2, 0.0), 0.999)
    return float(-0.5 * np.log(1.0 - r2))


def auroc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    total = 0.0
    for p in pos:
        total += np.mean(p > neg) + 0.5 * np.mean(p == neg)
    return float(total / len(pos))


def paired_t(a, b):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 0.0, 0.0
    tstat, _ = stats.ttest_rel(a, b)
    return float(diff.mean()), float(tstat)


def spectral_embedding(adj, k):
    degree = np.maximum(adj.sum(1), 1e-8)
    inv_sqrt = 1.0 / np.sqrt(degree)
    norm_adj = inv_sqrt[:, None] * adj * inv_sqrt[None, :]
    _, evecs = np.linalg.eigh(norm_adj)
    emb = evecs[:, -k:]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-8)


def spectral_communities(adj, k, rng, n_iter=40, n_init=8):
    n = adj.shape[0]
    emb = spectral_embedding(adj, k)
    best_labels = None
    best_inertia = None
    for _ in range(n_init):
        centers = emb[rng.choice(n, size=k, replace=False)].copy()
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(n_iter):
            dist = ((emb[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
            labels = dist.argmin(1)
            for j in range(k):
                mask = labels == j
                if np.any(mask):
                    centers[j] = emb[mask].mean(0)
                else:
                    centers[j] = emb[int(rng.integers(0, n))]
        inertia = float(((emb - centers[labels]) ** 2).sum())
        if best_inertia is None or inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    onehot = np.eye(k)[best_labels]
    # Embedding is the transferable structure code. One-hot is kept for purity.
    struct = np.column_stack([emb, onehot])
    return best_labels, struct


def community_purity(pred, truth):
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    correct = 0
    for lab in np.unique(pred):
        members = truth[pred == lab]
        if len(members) == 0:
            continue
        counts = np.bincount(members)
        correct += int(counts.max())
    return correct / len(truth)


def split_masks(n, rng, train_frac=0.5, val_frac=0.2):
    idx = rng.permutation(n)
    n_tr = int(train_frac * n)
    n_va = int(val_frac * n)
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[idx[:n_tr]] = True
    val[idx[n_tr : n_tr + n_va]] = True
    test[idx[n_tr + n_va :]] = True
    return train, val, test


def make_features(adj, attr):
    hop1 = neighbor_mean(adj, attr)
    hop2 = two_hop_mean(adj, attr)
    return np.column_stack([attr, hop1, hop2])


class MLP:
    def __init__(self, n_in, hidden, rng, wd):
        self.w1 = rng.normal(0.0, 1.0 / np.sqrt(n_in), size=(n_in, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0.0, 1.0 / np.sqrt(hidden), size=(hidden,))
        self.b2 = 0.0
        self.wd = wd

    def forward(self, x):
        h = np.tanh(x @ self.w1 + self.b1)
        return h @ self.w2 + self.b2, h

    def fit(self, x, y, x_va, y_va, steps=250, lr=0.05):
        n = len(y)
        best_state = None
        best_err = None
        for step in range(steps):
            pred, h = self.forward(x)
            err = pred - y
            grad_w2 = (h.T @ err) / n + self.wd * self.w2
            grad_b2 = float(err.mean())
            dh = np.outer(err, self.w2) * (1.0 - h ** 2)
            grad_w1 = (x.T @ dh) / n + self.wd * self.w1
            grad_b1 = dh.mean(0)
            self.w2 -= lr * grad_w2
            self.b2 -= lr * grad_b2
            self.w1 -= lr * grad_w1
            self.b1 -= lr * grad_b1
            if step % 25 == 0 or step == steps - 1:
                va = mse(y_va, self.forward(x_va)[0])
                if best_err is None or va < best_err:
                    best_err = va
                    best_state = (self.w1.copy(), self.b1.copy(), self.w2.copy(), float(self.b2))
        self.w1, self.b1, self.w2, self.b2 = best_state
        return self

    def predict(self, x):
        return self.forward(x)[0]


def fit_mlp(x_tr, y_tr, x_va, y_va, rng):
    best = None
    for wd in MLP_WD:
        model = MLP(x_tr.shape[1], 24, rng, wd)
        model.fit(x_tr, y_tr, x_va, y_va)
        err = mse(y_va, model.predict(x_va))
        if best is None or err < best[0]:
            best = (err, model)
    return best[1]


def local_windows(adj, min_size=12):
    n = adj.shape[0]
    windows = []
    for i in range(n):
        nbrs = np.flatnonzero(adj[i] > 0)
        nodes = np.unique(np.concatenate([[i], nbrs]))
        windows.append(nodes)
    return windows


def local_cmi_mean(y, z, cond, windows, mask, min_size=12):
    vals = []
    idx = np.flatnonzero(mask)
    for i in idx:
        nodes = windows[i]
        nodes = nodes[mask[nodes]]
        if len(nodes) < min_size:
            nodes = idx
        vals.append(gaussian_cmi(y[nodes], z[nodes], None if cond is None else cond[nodes]))
    return float(np.mean(vals)) if vals else 0.0


def local_linear_head_scores(y, attr, struct, windows, train, min_size=12):
    """Mean absolute coefficient share of the attribute channel on train windows."""
    shares = []
    attr_coefs = []
    struct_coefs = []
    for i in np.flatnonzero(train):
        nodes = windows[i]
        nodes = nodes[train[nodes]]
        if len(nodes) < min_size:
            nodes = np.flatnonzero(train)
        x = np.column_stack([attr[nodes], struct[nodes]])
        weights = ridge_fit(x, y[nodes], 1.0)
        # weights: intercept, attr..., struct...
        n_attr = attr.shape[1]
        a_mass = float(np.sum(np.abs(weights[1 : 1 + n_attr])))
        s_mass = float(np.sum(np.abs(weights[1 + n_attr :])))
        shares.append(a_mass / (a_mass + s_mass + 1e-12))
        attr_coefs.append(a_mass)
        struct_coefs.append(s_mass)
    return {
        "attr_share": float(np.mean(shares)),
        "attr_mass": float(np.mean(attr_coefs)),
        "struct_mass": float(np.mean(struct_coefs)),
    }


def fit_linear(x, y, train, val):
    alpha, weights = select_alpha(x[train], y[train], x[val], y[val])
    return weights, alpha


def structure_first_predict(struct, attr, y, train, val, test_like_mask=None):
    """Topology-only head, then attribute residual if validation improves."""
    w_s, _ = fit_linear(struct, y, train, val)
    pred_s = ridge_pred(struct, w_s)
    resid = y - pred_s
    w_a, _ = fit_linear(attr, resid, train, val)
    pred_corr = pred_s + ridge_pred(attr, w_a)
    val_base = mse(y[val], pred_s[val])
    val_corr = mse(y[val], pred_corr[val])
    use_attr = val_corr < val_base - 1e-4
    pred = pred_corr if use_attr else pred_s
    return pred, pred_s, use_attr, val_base, val_corr


def local_structure_first(struct, attr, y, train, val, windows, min_size=12):
    n = len(y)
    pred = np.zeros(n)
    global_pred, _, use_attr, _, _ = structure_first_predict(struct, attr, y, train, val)
    train_idx = np.flatnonzero(train)
    for i in range(n):
        nodes = windows[i]
        nodes = nodes[train[nodes]]
        if len(nodes) < min_size:
            pred[i] = global_pred[i]
            continue
        w_s = ridge_fit(struct[nodes], y[nodes], 1.0)
        ps = ridge_pred(struct[i : i + 1], w_s)[0]
        if use_attr:
            resid = y[nodes] - ridge_pred(struct[nodes], w_s)
            w_a = ridge_fit(attr[nodes], resid, 1.0)
            ps = ps + ridge_pred(attr[i : i + 1], w_a)[0]
        pred[i] = ps
    # validation gate already chosen globally; local head uses the same gate
    return pred


def generate_case(rng, case, rho, n_comm=8, n_per=48):
    adj, comm = sbm(rng, n_comm=n_comm, n_per=n_per)
    n = len(comm)
    s_comm = rng.normal(0.0, 1.0, size=n_comm)
    s = s_comm[comm]
    x = rng.normal(0.0, 1.0, size=n)
    marker = s + rng.normal(0.0, 1.15, size=n)
    noise = rng.normal(0.0, 1.0, size=(n, 2))
    eps = rng.normal(0.0, 0.35, size=n)

    if case == "shortcut":
        y = s + eps
        attr_signal = s
        a = rho * attr_signal + rng.normal(0.0, 0.20, size=n)
        m = marker
    elif case == "graph_signal":
        y = s + eps
        a = rng.normal(0.0, 1.0, size=n)
        m = marker
    elif case == "attribute_signal":
        y = x + eps
        a = x + rng.normal(0.0, 0.20, size=n)
        m = rng.normal(0.0, 1.0, size=n)
        s = rng.normal(0.0, 1.0, size=n)  # unused structural field
    elif case == "complementary":
        y = x + s + eps
        a = x + rng.normal(0.0, 0.20, size=n)
        m = marker
    else:
        raise ValueError(case)

    attr = np.column_stack([a, m, noise])
    return {
        "adj": adj,
        "comm": comm,
        "y": y,
        "attr": attr,
        "a": a,
        "m": m,
        "s": s,
        "x": x,
        "case": case,
        "rho": rho,
    }


def apply_shift(bundle, rng, rho=None, reverse_structure=False, rebuild_graph=False):
    """Rebuild observed attributes and y under a shifted environment.

    The graph and the community signal stay fixed unless rebuild_graph is set.
    Test D rebuilds the graph and keeps the attribute latent as the target.
    """
    out = dict(bundle)
    n = len(bundle["y"])
    eps = rng.normal(0.0, 0.35, size=n)
    case = bundle["case"]
    if rebuild_graph:
        new_comm = np.repeat(np.arange(8), 48)
        rng.shuffle(new_comm)
        adj, comm = sbm(rng, n_comm=8, n_per=48, comm=new_comm)
        out["adj"] = adj
        out["comm"] = comm
        # Attributes stay with the node. Target follows the stable attribute latent.
        x = bundle["x"]
        a = x + rng.normal(0.0, 0.20, size=n)
        m = rng.normal(0.0, 1.0, size=n)
        noise = bundle["attr"][:, 2:]
        out["attr"] = np.column_stack([a, m, noise])
        out["a"] = a
        out["m"] = m
        out["y"] = x + eps
        out["s"] = rng.normal(0.0, 1.0, size=n)
        return out

    s = bundle["s"]
    if reverse_structure:
        s = -s
    rho = bundle["rho"] if rho is None else rho
    if case == "shortcut":
        a = rho * s + rng.normal(0.0, 0.20, size=n)
        m = s + rng.normal(0.0, 1.15, size=n)
        y = s + eps
        x = bundle["x"]
    elif case == "graph_signal":
        a = rng.normal(0.0, 1.0, size=n)
        m = s + rng.normal(0.0, 1.15, size=n)
        y = s + eps
        x = bundle["x"]
    elif case == "attribute_signal":
        x = bundle["x"]
        a = x + rng.normal(0.0, 0.20, size=n)
        m = rng.normal(0.0, 1.0, size=n)
        y = x + eps
    elif case == "complementary":
        x = bundle["x"]
        a = x + rng.normal(0.0, 0.20, size=n)
        m = s + rng.normal(0.0, 1.15, size=n)
        y = x + s + eps
    else:
        raise ValueError(case)
    noise = rng.normal(0.0, 1.0, size=(n, 2))
    out["attr"] = np.column_stack([a, m, noise])
    out["a"] = a
    out["m"] = m
    out["y"] = y
    out["s"] = s
    out["x"] = x
    out["rho"] = rho
    return out


def evaluate_models(bundle, train, val, test, rng, k_comm=8):
    adj = bundle["adj"]
    y = bundle["y"]
    attr = bundle["attr"]
    labels, struct = spectral_communities(adj, k_comm, rng)
    purity = community_purity(labels, bundle["comm"])
    gnn_x = make_features(adj, attr)
    windows = local_windows(adj)

    w_attr, _ = fit_linear(attr, y, train, val)
    pred_attr = ridge_pred(attr, w_attr)

    w_gnn, _ = fit_linear(gnn_x, y, train, val)
    pred_gnn = ridge_pred(gnn_x, w_gnn)

    mlp = fit_mlp(gnn_x[train], y[train], gnn_x[val], y[val], rng)
    pred_mlp = mlp.predict(gnn_x)

    pred_sf, pred_s, use_attr, val_base, val_corr = structure_first_predict(
        struct, attr, y, train, val
    )
    pred_local = local_structure_first(struct, attr, y, train, val, windows)

    # diagnostics on the training split, using attributes and structure
    cmi_attr = gaussian_cmi(y[train], attr[train], None)
    cmi_struct = gaussian_cmi(y[train], struct[train], None)
    cmi_attr_given_struct = gaussian_cmi(y[train], attr[train], struct[train])
    cmi_struct_given_attr = gaussian_cmi(y[train], struct[train], attr[train])
    local_attr_given_struct = local_cmi_mean(
        y, attr, struct, windows, train
    )
    local_struct_given_attr = local_cmi_mean(
        y, struct, attr, windows, train
    )
    head = local_linear_head_scores(y, attr[:, :2], struct, windows, train)

    # ordinary GNN attribute reliance: drop attribute a and re-predict with frozen weights is not linear-head fair.
    # Instead, coefficient mass of the raw attribute block versus hop blocks.
    n_attr = attr.shape[1]
    raw_mass = float(np.sum(np.abs(w_gnn[1 : 1 + n_attr])))
    hop_mass = float(np.sum(np.abs(w_gnn[1 + n_attr :])))

    def pack(pred):
        return {
            "test": mse(y[test], pred[test]),
            "val": mse(y[val], pred[val]),
        }

    return {
        "purity": purity,
        "mean_degree": float(adj.sum(1).mean()),
        "attribute_only": pack(pred_attr),
        "linear_gnn": pack(pred_gnn),
        "mlp_gnn": pack(pred_mlp),
        "structure_only": pack(pred_s),
        "structure_first": pack(pred_sf),
        "local_structure_first": pack(pred_local),
        "use_attr": bool(use_attr),
        "val_structure": val_base,
        "val_corrected": val_corr,
        "cmi_attr": cmi_attr,
        "cmi_struct": cmi_struct,
        "cmi_attr_given_struct": cmi_attr_given_struct,
        "cmi_struct_given_attr": cmi_struct_given_attr,
        "local_cmi_attr_given_struct": local_attr_given_struct,
        "local_cmi_struct_given_attr": local_struct_given_attr,
        "local_head_attr_share": head["attr_share"],
        "local_head_attr_mass": head["attr_mass"],
        "local_head_struct_mass": head["struct_mass"],
        "gnn_raw_mass": raw_mass,
        "gnn_hop_mass": hop_mass,
        "preds": {
            "attribute_only": pred_attr,
            "linear_gnn": pred_gnn,
            "mlp_gnn": pred_mlp,
            "structure_only": pred_s,
            "structure_first": pred_sf,
            "local_structure_first": pred_local,
            "struct": struct,
            "mlp": mlp,
            "w_attr": w_attr,
            "w_gnn": w_gnn,
            "use_attr": use_attr,
        },
    }


def predict_frozen(bundle, fitted, rng, k_comm=8):
    adj = bundle["adj"]
    y = bundle["y"]
    attr = bundle["attr"]
    labels, struct = spectral_communities(adj, k_comm, rng)
    gnn_x = make_features(adj, attr)
    pred_attr = ridge_pred(attr, fitted["w_attr"])
    pred_gnn = ridge_pred(gnn_x, fitted["w_gnn"])
    pred_mlp = fitted["mlp"].predict(gnn_x)
    # structure head was fit on train communities; community indices are not aligned
    # across a rebuilt graph. Refit is not allowed. Use a topology statistic that
    # does not depend on community index: neighbor agreement is unavailable at test
    # without labels. For same-graph shifts, reuse the train structure basis by
    # refitting only the readout on the original train labels and original struct.
    return {
        "y": y,
        "attr": attr,
        "struct": struct,
        "gnn_x": gnn_x,
        "pred_attr": pred_attr,
        "pred_gnn": pred_gnn,
        "pred_mlp": pred_mlp,
        "purity": community_purity(labels, bundle["comm"]),
    }


def run_seed(seed):
    rng = np.random.default_rng(seed)
    n = 8 * 48
    train, val, test = split_masks(n, rng)
    rows = []

    # Main shortcut protocol: train rho=0.95, evaluate frozen models on shifts.
    base = generate_case(rng, "shortcut", RHO_TRAIN)
    fitted_eval = evaluate_models(base, train, val, test, rng)
    fitted = fitted_eval["preds"]
    # structure readout stored separately
    w_s, _ = fit_linear(fitted["struct"], base["y"], train, val)
    w_res, _ = fit_linear(base["attr"], base["y"] - ridge_pred(fitted["struct"], w_s), train, val)

    shift_rows = {}
    for name, rho in SHIFT_RHO.items():
        shifted = apply_shift(base, rng, rho=rho)
        labels, struct = spectral_communities(shifted["adj"], 8, rng)
        # same graph: community labels from a new k-means seed can permute.
        # Align by refitting structure readout on the original train labels and the
        # newly clustered train structure. That uses train labels only, not test labels.
        w_s_shift, _ = fit_linear(struct, base["y"], train, val)
        pred_s = ridge_pred(struct, w_s_shift)
        pred_sf = pred_s + ridge_pred(shifted["attr"], w_res) if fitted["use_attr"] else pred_s
        gnn_x = make_features(shifted["adj"], shifted["attr"])
        pred_attr = ridge_pred(shifted["attr"], fitted["w_attr"])
        pred_gnn = ridge_pred(gnn_x, fitted["w_gnn"])
        pred_mlp = fitted["mlp"].predict(gnn_x)
        shift_rows[name] = {
            "rho": rho,
            "purity": community_purity(labels, shifted["comm"]),
            "attribute_only": mse(shifted["y"][test], pred_attr[test]),
            "linear_gnn": mse(shifted["y"][test], pred_gnn[test]),
            "mlp_gnn": mse(shifted["y"][test], pred_mlp[test]),
            "structure_only": mse(shifted["y"][test], pred_s[test]),
            "structure_first": mse(shifted["y"][test], pred_sf[test]),
        }

    # Test D: attributes stay predictive, graph is rebuilt, target follows attributes.
    # Train a shortcut-aligned world where y = x = s, then break the graph.
    aligned = generate_case(rng, "shortcut", RHO_TRAIN)
    # force y to follow a node latent that equals the community signal at train time
    aligned["x"] = aligned["s"].copy()
    aligned["a"] = aligned["x"] + rng.normal(0.0, 0.20, size=n)
    aligned["attr"] = np.column_stack([aligned["a"], aligned["m"], aligned["attr"][:, 2:]])
    aligned["y"] = aligned["x"] + rng.normal(0.0, 0.35, size=n)
    eval_d_train = evaluate_models(aligned, train, val, test, rng)
    shifted_d = apply_shift(aligned, rng, rebuild_graph=True)
    labels_d, struct_d = spectral_communities(shifted_d["adj"], 8, rng)
    # structure readout cannot transfer community indices; use neighbor mean of train labels
    # on the new graph as the topology-only predictor.
    train_y = np.where(train, aligned["y"], 0.0)
    deg = shifted_d["adj"] @ train.astype(np.float64)
    neigh = shifted_d["adj"] @ train_y
    pred_s_d = neigh / np.maximum(deg, 1.0)
    # attribute residual gate from the training environment
    if eval_d_train["use_attr"]:
        w_res_d, _ = fit_linear(
            aligned["attr"],
            aligned["y"] - ridge_pred(eval_d_train["preds"]["struct"], fit_linear(eval_d_train["preds"]["struct"], aligned["y"], train, val)[0]),
            train,
            val,
        )
        pred_sf_d = pred_s_d + ridge_pred(shifted_d["attr"], w_res_d)
    else:
        pred_sf_d = pred_s_d
    gnn_x_d = make_features(shifted_d["adj"], shifted_d["attr"])
    test_d = {
        "attribute_only": mse(shifted_d["y"][test], ridge_pred(shifted_d["attr"], eval_d_train["preds"]["w_attr"])[test]),
        "linear_gnn": mse(shifted_d["y"][test], ridge_pred(gnn_x_d, eval_d_train["preds"]["w_gnn"])[test]),
        "mlp_gnn": mse(shifted_d["y"][test], eval_d_train["preds"]["mlp"].predict(gnn_x_d)[test]),
        "structure_only": mse(shifted_d["y"][test], pred_s_d[test]),
        "structure_first": mse(shifted_d["y"][test], pred_sf_d[test]),
        "purity": community_purity(labels_d, shifted_d["comm"]),
        "use_attr_train": eval_d_train["use_attr"],
    }

    case_rows = {"shortcut": fitted_eval}
    for case in ("graph_signal", "attribute_signal", "complementary"):
        bundle = generate_case(rng, case, RHO_TRAIN)
        case_rows[case] = evaluate_models(bundle, train, val, test, rng)

    def slim(ev):
        keys = [
            "purity",
            "mean_degree",
            "use_attr",
            "val_structure",
            "val_corrected",
            "cmi_attr",
            "cmi_struct",
            "cmi_attr_given_struct",
            "cmi_struct_given_attr",
            "local_cmi_attr_given_struct",
            "local_cmi_struct_given_attr",
            "local_head_attr_share",
            "local_head_attr_mass",
            "local_head_struct_mass",
            "gnn_raw_mass",
            "gnn_hop_mass",
        ]
        out = {k: ev[k] for k in keys}
        for model in (
            "attribute_only",
            "linear_gnn",
            "mlp_gnn",
            "structure_only",
            "structure_first",
            "local_structure_first",
        ):
            out[model] = ev[model]["test"]
        return out

    return {
        "seed": seed,
        "shifts": shift_rows,
        "test_d": test_d,
        "cases": {k: slim(v) for k, v in case_rows.items()},
        "shortcut_train": slim(fitted_eval),
    }


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def summarize(runs):
    seeds = len(runs)
    lines = []
    agg = {"seeds": seeds, "shifts": {}, "cases": {}, "diagnostics": {}, "tests": {}}

    lines.append(f"seeds: {seeds}")
    lines.append("")
    lines.append("## shortcut shifts, frozen models, test MSE")
    header = f"{'env':<10} {'attr':>16} {'linGNN':>16} {'mlpGNN':>16} {'struct':>16} {'struct-first':>16}"
    lines.append(header)
    for env in ("id", "weak", "none", "reverse"):
        block = {}
        cells = []
        for model in ("attribute_only", "linear_gnn", "mlp_gnn", "structure_only", "structure_first"):
            mu, sd = mean_std([r["shifts"][env][model] for r in runs])
            block[model] = {"mean": mu, "std": sd}
            cells.append(f"{mu:.3f}±{sd:.3f}")
        agg["shifts"][env] = block
        lines.append(f"{env:<10} " + " ".join(f"{c:>16}" for c in cells))

    lines.append("")
    lines.append("## test D, structure changes, attributes stay predictive")
    block = {}
    for model in ("attribute_only", "linear_gnn", "mlp_gnn", "structure_only", "structure_first"):
        mu, sd = mean_std([r["test_d"][model] for r in runs])
        block[model] = {"mean": mu, "std": sd}
    agg["test_d"] = block
    lines.append(
        " ".join(
            f"{m} {block[m]['mean']:.3f}±{block[m]['std']:.3f}"
            for m in ("attribute_only", "linear_gnn", "mlp_gnn", "structure_only", "structure_first")
        )
    )

    lines.append("")
    lines.append("## cases, in-distribution test MSE")
    for case in ("shortcut", "graph_signal", "attribute_signal", "complementary"):
        block = {}
        lines.append(case)
        for model in (
            "attribute_only",
            "linear_gnn",
            "mlp_gnn",
            "structure_only",
            "structure_first",
            "local_structure_first",
        ):
            mu, sd = mean_std([r["cases"][case][model] for r in runs])
            block[model] = {"mean": mu, "std": sd}
            lines.append(f"  {model}: {mu:.3f} ± {sd:.3f}")
        use = mean_std([float(r["cases"][case]["use_attr"]) for r in runs])
        block["use_attr_rate"] = use[0]
        purity = mean_std([r["cases"][case]["purity"] for r in runs])
        block["purity"] = {"mean": purity[0], "std": purity[1]}
        for key in (
            "cmi_attr",
            "cmi_struct",
            "cmi_attr_given_struct",
            "cmi_struct_given_attr",
            "local_cmi_attr_given_struct",
            "local_cmi_struct_given_attr",
            "local_head_attr_share",
            "gnn_raw_mass",
            "gnn_hop_mass",
        ):
            mu, sd = mean_std([r["cases"][case][key] for r in runs])
            block[key] = {"mean": mu, "std": sd}
            lines.append(f"  {key}: {mu:.3f} ± {sd:.3f}")
        lines.append(f"  use_attr_rate: {use[0]:.3f}")
        lines.append(f"  purity: {purity[0]:.3f} ± {purity[1]:.3f}")
        agg["cases"][case] = block

    # diagnostics: shortcut vs graph_signal, and shortcut vs attribute_signal
    def collect(case, key):
        return [r["cases"][case][key] for r in runs]

    diag_pairs = [
        ("shortcut_vs_graph_signal", "shortcut", "graph_signal"),
        ("shortcut_vs_attribute_signal", "shortcut", "attribute_signal"),
        ("graph_signal_vs_attribute_signal", "graph_signal", "attribute_signal"),
        ("shortcut_vs_complementary", "shortcut", "complementary"),
    ]
    score_keys = [
        "cmi_attr_given_struct",
        "cmi_struct_given_attr",
        "local_cmi_attr_given_struct",
        "local_cmi_struct_given_attr",
        "local_head_attr_share",
        "cmi_attr",
        "cmi_struct",
    ]
    lines.append("")
    lines.append("## diagnostic AUROC, positive class is the first case")
    for pair_name, pos, neg in diag_pairs:
        agg["diagnostics"][pair_name] = {}
        lines.append(pair_name)
        labels = np.array([1] * seeds + [0] * seeds)
        for key in score_keys:
            scores = np.array(collect(pos, key) + collect(neg, key), dtype=np.float64)
            # For scores where the positive case is expected to be smaller, also record flipped AUROC.
            raw = auroc(scores, labels)
            flipped = auroc(-scores, labels)
            best = max(raw, flipped)
            direction = "high" if raw >= flipped else "low"
            agg["diagnostics"][pair_name][key] = {
                "auroc_high": raw,
                "auroc_best": best,
                "direction": direction,
            }
            lines.append(f"  {key}: best AUROC {best:.3f} ({direction})")

    # paired tests on reverse shift and on ID cases
    lines.append("")
    lines.append("## paired tests")
    comparisons = []
    rev_sf = [r["shifts"]["reverse"]["structure_first"] for r in runs]
    rev_gnn = [r["shifts"]["reverse"]["linear_gnn"] for r in runs]
    rev_attr = [r["shifts"]["reverse"]["attribute_only"] for r in runs]
    rev_mlp = [r["shifts"]["reverse"]["mlp_gnn"] for r in runs]
    rev_st = [r["shifts"]["reverse"]["structure_only"] for r in runs]
    for name, a, b in (
        ("reverse_sf_minus_gnn", rev_sf, rev_gnn),
        ("reverse_sf_minus_attr", rev_sf, rev_attr),
        ("reverse_sf_minus_mlp", rev_sf, rev_mlp),
        ("reverse_sf_minus_structure", rev_sf, rev_st),
        ("reverse_gnn_minus_attr", rev_gnn, rev_attr),
    ):
        diff, tstat = paired_t(a, b)
        comparisons.append((name, diff, tstat))

    for case in ("shortcut", "graph_signal", "attribute_signal", "complementary"):
        sf = [r["cases"][case]["structure_first"] for r in runs]
        gnn = [r["cases"][case]["linear_gnn"] for r in runs]
        attr = [r["cases"][case]["attribute_only"] for r in runs]
        loc = [r["cases"][case]["local_structure_first"] for r in runs]
        for name, a, b in (
            (f"{case}_sf_minus_gnn", sf, gnn),
            (f"{case}_sf_minus_attr", sf, attr),
            (f"{case}_local_minus_sf", loc, sf),
        ):
            diff, tstat = paired_t(a, b)
            comparisons.append((name, diff, tstat))

    d_sf = [r["test_d"]["structure_first"] for r in runs]
    d_attr = [r["test_d"]["attribute_only"] for r in runs]
    d_gnn = [r["test_d"]["linear_gnn"] for r in runs]
    for name, a, b in (
        ("testd_sf_minus_attr", d_sf, d_attr),
        ("testd_sf_minus_gnn", d_sf, d_gnn),
    ):
        diff, tstat = paired_t(a, b)
        comparisons.append((name, diff, tstat))

    agg["tests"] = {name: {"diff": diff, "t": tstat} for name, diff, tstat in comparisons}
    for name, diff, tstat in comparisons:
        lines.append(f"{name}: diff {diff:+.4f}, t {tstat:.2f}")

    deg = mean_std([r["cases"]["shortcut"]["mean_degree"] for r in runs])
    agg["mean_degree"] = {"mean": deg[0], "std": deg[1]}
    lines.append("")
    lines.append(f"mean degree: {deg[0]:.2f} ± {deg[1]:.2f}")
    return agg, "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    runs = [run_seed(seed) for seed in range(args.seeds)]
    elapsed = time.time() - t0
    agg, summary = summarize(runs)
    agg["elapsed_sec"] = elapsed
    summary = summary + f"elapsed_sec: {elapsed:.1f}\n"

    (out / "runs.json").write_text(json.dumps(runs, indent=2))
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))
    (out / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
