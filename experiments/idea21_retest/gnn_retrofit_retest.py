#!/usr/bin/env python3
"""Idea #21 retest: convert a trained GNN into local linear response heads.

The previous test matched every neighbor's response to one shared coefficient
and used windows whose slope was almost constant. This retest matches each
node's own input response and neighborhood response, on a non-spatial graph
whose slope varies inside the 1-hop window.

Named comparisons: GraphLIME-style neighborhood linear surrogate, LIME,
DnX-style SGC distillation, and a GCR-style local head fit on labels.
The graph has no coordinates. Locality is graph neighborhood.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


N_COMM = 6
N_PER = 64
N = N_COMM * N_PER
P_IN = 0.22
P_OUT = 0.006
N_TRAIN = 144
N_VAL = 36
HIDDEN = 48
EPOCHS = 450
LR = 0.015
WD = 5e-5
PATIENCE = 40
HEAD_RIDGE = 1e-2
FD_EPS = 0.05
NB_DELTA = 0.40
LIME_SAMPLES = 20
LIME_SIGMA = 0.45
Z_COEF = 0.40
NOISE = 0.28
SLOPE_SCALE = 1.35
INTERACT = 3.2
DIFFUSE_STEPS = 6
DIFFUSE_MIX = 0.65
SEEDS = (2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108)


def paired_stats(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return mean, float("nan")
    sd = float(d.std(ddof=1))
    if sd < 1e-12:
        t = 0.0 if abs(mean) < 1e-12 else math.copysign(float("inf"), mean)
    else:
        t = mean / (sd / math.sqrt(n))
    return mean, float(t)


def summarize(xs):
    arr = np.asarray(xs, dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def fmt(stats):
    return f"{stats['mean']:.3f} ± {stats['sd']:.3f}"


def mse(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.mean(d * d))


def rmse(a, b):
    return math.sqrt(mse(a, b))


def sign_acc(pred, truth):
    p = np.asarray(pred, dtype=float)
    t = np.asarray(truth, dtype=float)
    return float(np.mean(np.sign(p) == np.sign(t)))


def pearson(a, b):
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def make_sbm(rng):
    comm = np.repeat(np.arange(N_COMM), N_PER)
    adj = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        same = comm == comm[i]
        p = np.where(same, P_IN, P_OUT)
        draws = rng.random(N) < p
        draws[i] = False
        adj[i] = draws
    adj = np.triu(adj, 1)
    adj = adj + adj.T
    for c in range(N_COMM):
        nodes = np.flatnonzero(comm == c)
        for a, b in zip(nodes, np.roll(nodes, -1)):
            adj[a, b] = 1.0
            adj[b, a] = 1.0
    return adj, comm


def hop_lists(adj, max_hop):
    n = adj.shape[0]
    out = []
    for i in range(n):
        seen = {i}
        frontier = [i]
        layers = [np.asarray([i], dtype=np.int32)]
        for _ in range(max_hop):
            nxt = []
            for u in frontier:
                for v in np.flatnonzero(adj[u] > 0):
                    v = int(v)
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            layers.append(np.asarray(nxt, dtype=np.int32))
            frontier = nxt
        out.append(layers)
    return out


def neighbor_mean(adj, x):
    deg = np.maximum(adj.sum(axis=1), 1.0)
    return (adj @ x) / deg


def diffuse_field(adj, rng):
    deg = np.maximum(adj.sum(axis=1), 1.0)
    field = rng.normal(size=N)
    for _ in range(DIFFUSE_STEPS):
        field = (1.0 - DIFFUSE_MIX) * field + DIFFUSE_MIX * ((adj @ field) / deg)
    field = field - field.mean()
    sd = float(field.std())
    if sd < 1e-8:
        sd = 1.0
    return field / sd


def make_data(rng, adj, comm, regime):
    x = rng.normal(size=N)
    z = rng.normal(size=N)
    u = diffuse_field(adj, rng)
    mx = neighbor_mean(adj, x)
    if regime == "varying":
        beta = SLOPE_SCALE * np.tanh(u)
        y = beta * x + Z_COEF * z + rng.normal(scale=NOISE, size=N)
        true_nb = np.zeros(N)
    elif regime == "interaction":
        beta = INTERACT * mx
        y = beta * x + Z_COEF * z + rng.normal(scale=NOISE, size=N)
        true_nb = INTERACT * x
    else:
        raise ValueError(regime)
    feat = np.stack([x, z, u], axis=1)
    return {
        "x": x,
        "z": z,
        "u": u,
        "mx": mx,
        "feat": feat,
        "y": y,
        "beta": beta,
        "true_nb": true_nb,
        "comm": comm,
    }


def split_indices(rng):
    idx = rng.permutation(N)
    train = np.sort(idx[:N_TRAIN])
    val = np.sort(idx[N_TRAIN : N_TRAIN + N_VAL])
    test = np.sort(idx[N_TRAIN + N_VAL :])
    return train, val, test


def normalize_adj(adj):
    a = adj + np.eye(N)
    deg = np.maximum(a.sum(axis=1), 1.0)
    inv = 1.0 / np.sqrt(deg)
    return inv[:, None] * a * inv[None, :]


class GraphSAGE:
    def __init__(self, rng, in_dim, hidden):
        packed = 2 * in_dim
        self.w1 = rng.normal(scale=math.sqrt(2.0 / packed), size=(packed, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(scale=math.sqrt(2.0 / hidden), size=(hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.w3 = rng.normal(scale=math.sqrt(2.0 / hidden), size=(hidden, 1))
        self.b3 = np.zeros(1)
        self.kind = "sage"

    def params(self):
        return [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]

    def pack(self, adj, deg, feat):
        agg = (adj @ feat) / deg[:, None]
        return np.concatenate([feat, agg], axis=1)

    def forward(self, adj, deg, feat):
        inp = self.pack(adj, deg, feat)
        z1 = inp @ self.w1 + self.b1
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.maximum(z2, 0.0)
        out = (h2 @ self.w3 + self.b3).reshape(-1)
        cache = (inp, z1, h1, z2, h2)
        return out, cache

    def backward(self, cache, dout):
        inp, z1, h1, z2, h2 = cache
        dout = dout.reshape(-1, 1)
        dw3 = h2.T @ dout
        db3 = dout.sum(axis=0)
        dh2 = dout @ self.w3.T
        dz2 = dh2 * (z2 > 0.0)
        dw2 = h1.T @ dz2
        db2 = dz2.sum(axis=0)
        dh1 = dz2 @ self.w2.T
        dz1 = dh1 * (z1 > 0.0)
        dw1 = inp.T @ dz1
        db1 = dz1.sum(axis=0)
        return [dw1, db1, dw2, db2, dw3, db3]


class GCN:
    def __init__(self, rng, in_dim, hidden):
        self.w1 = rng.normal(scale=math.sqrt(2.0 / in_dim), size=(in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(scale=math.sqrt(2.0 / hidden), size=(hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.w3 = rng.normal(scale=math.sqrt(2.0 / hidden), size=(hidden, 1))
        self.b3 = np.zeros(1)
        self.kind = "gcn"

    def params(self):
        return [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]

    def forward(self, ahat, deg, feat):
        h0 = ahat @ feat
        z1 = h0 @ self.w1 + self.b1
        h1 = np.maximum(z1, 0.0)
        h1p = ahat @ h1
        z2 = h1p @ self.w2 + self.b2
        h2 = np.maximum(z2, 0.0)
        out = (h2 @ self.w3 + self.b3).reshape(-1)
        cache = (ahat, h0, z1, h1, h1p, z2, h2)
        return out, cache

    def backward(self, cache, dout):
        ahat, h0, z1, h1, h1p, z2, h2 = cache
        dout = dout.reshape(-1, 1)
        dw3 = h2.T @ dout
        db3 = dout.sum(axis=0)
        dh2 = dout @ self.w3.T
        dz2 = dh2 * (z2 > 0.0)
        dw2 = h1p.T @ dz2
        db2 = dz2.sum(axis=0)
        dh1p = dz2 @ self.w2.T
        dh1 = ahat.T @ dh1p
        dz1 = dh1 * (z1 > 0.0)
        dw1 = h0.T @ dz1
        db1 = dz1.sum(axis=0)
        return [dw1, db1, dw2, db2, dw3, db3]


def graph_args(model, adj, deg, ahat):
    if model.kind == "gcn":
        return ahat, deg
    return adj, deg


def train_model(model, adj, deg, ahat, feat, y, train, val):
    params = model.params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best_state = [p.copy() for p in params]
    best_val = float("inf")
    wait = 0
    n_train = len(train)
    step = 0
    g1, g2 = graph_args(model, adj, deg, ahat)
    epoch = 0
    for epoch in range(EPOCHS):
        pred, cache = model.forward(g1, g2, feat)
        err = pred[train] - y[train]
        dout = np.zeros(N)
        dout[train] = (2.0 / n_train) * err
        grads = model.backward(cache, dout)
        step += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            g = g + WD * p
            m[i] = beta1 * m[i] + (1.0 - beta1) * g
            v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
            mhat = m[i] / (1.0 - beta1 ** step)
            vhat = v[i] / (1.0 - beta2 ** step)
            p -= LR * mhat / (np.sqrt(vhat) + eps)
        val_pred, _ = model.forward(g1, g2, feat)
        val_mse = mse(val_pred[val], y[val])
        if val_mse + 1e-6 < best_val:
            best_val = val_mse
            best_state = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    for p, b in zip(params, best_state):
        p[...] = b
    pred, _ = model.forward(g1, g2, feat)
    return pred, best_val, epoch + 1


def predict(model, adj, deg, ahat, feat):
    g1, g2 = graph_args(model, adj, deg, ahat)
    pred, _ = model.forward(g1, g2, feat)
    return pred


def finite_diff_x(model, adj, deg, ahat, feat, eps=FD_EPS):
    out = np.zeros(N)
    for i in range(N):
        plus = feat.copy()
        minus = feat.copy()
        plus[i, 0] += eps
        minus[i, 0] -= eps
        yp = predict(model, adj, deg, ahat, plus)
        ym = predict(model, adj, deg, ahat, minus)
        out[i] = (yp[i] - ym[i]) / (2.0 * eps)
    return out


def neighbor_response(model, adj, deg, ahat, feat, delta=NB_DELTA):
    base = predict(model, adj, deg, ahat, feat)
    out = np.zeros(N)
    for i in range(N):
        nbrs = np.flatnonzero(adj[i] > 0)
        if len(nbrs) == 0:
            continue
        pert = feat.copy()
        pert[nbrs, 0] += delta
        pred = predict(model, adj, deg, ahat, pert)
        out[i] = (pred[i] - base[i]) / delta
    return out


def mixed_partial(model, adj, deg, ahat, feat, eps=FD_EPS, delta=NB_DELTA):
    """Change in own-x response after neighbors' x rise by delta."""
    out = np.zeros(N)
    for i in range(N):
        nbrs = np.flatnonzero(adj[i] > 0)
        base_plus = feat.copy()
        base_minus = feat.copy()
        base_plus[i, 0] += eps
        base_minus[i, 0] -= eps
        r0 = (
            predict(model, adj, deg, ahat, base_plus)[i]
            - predict(model, adj, deg, ahat, base_minus)[i]
        ) / (2.0 * eps)
        pert_plus = base_plus.copy()
        pert_minus = base_minus.copy()
        if len(nbrs):
            pert_plus[nbrs, 0] += delta
            pert_minus[nbrs, 0] += delta
        r1 = (
            predict(model, adj, deg, ahat, pert_plus)[i]
            - predict(model, adj, deg, ahat, pert_minus)[i]
        ) / (2.0 * eps)
        out[i] = (r1 - r0) / delta
    return out


def design_matrix(feat, mx):
    return np.stack(
        [np.ones(len(feat)), feat[:, 0], feat[:, 1], feat[:, 2], mx],
        axis=1,
    )


def ridge_fit(phi, target, weight, ridge, n_coef):
    w = np.asarray(weight, dtype=float)
    sw = np.sqrt(np.maximum(w, 0.0))
    pw = phi * sw[:, None]
    tw = target * sw
    gram = pw.T @ pw
    reg = ridge * np.eye(n_coef)
    reg[0, 0] = 0.0
    gram = gram + reg
    rhs = pw.T @ tw
    try:
        coef = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    return coef


def window_nodes(hops, i, max_hop):
    parts = []
    weights = []
    hop_w = [1.0, 1.0, 0.6]
    for h, nodes in enumerate(hops[i][: max_hop + 1]):
        if len(nodes) == 0:
            continue
        parts.append(nodes)
        weights.append(np.full(len(nodes), hop_w[h]))
    idx = np.concatenate(parts)
    w = np.concatenate(weights)
    return idx, w


def fit_local_heads(
    feat,
    mx,
    target,
    hops,
    node_mask,
    max_hop,
    resp=None,
    nb_resp=None,
    match_mode="node",
):
    n_coef = 5
    coefs = np.zeros((N, n_coef))
    phi_all = design_matrix(feat, mx)
    support = np.zeros(N)
    for i in range(N):
        idx, w = window_nodes(hops, i, max_hop)
        if node_mask is not None:
            keep = node_mask[idx]
            idx = idx[keep]
            w = w[keep]
        support[i] = len(idx)
        if len(idx) < 5:
            if node_mask is None:
                idx = np.arange(N)
                w = np.full(N, 0.05)
            else:
                idx = np.flatnonzero(node_mask)
                w = np.full(len(idx), 0.05)
        phi = phi_all[idx]
        yloc = target[idx]
        extra_phi = []
        extra_y = []
        extra_w = []
        win_mass = float(np.sum(w))
        if resp is not None:
            row = np.zeros(n_coef)
            row[1] = 1.0
            if match_mode == "node":
                extra_phi.append(row)
                extra_y.append(resp[i])
                extra_w.append(win_mass)
            elif match_mode == "window":
                for j, wj in zip(idx, w):
                    extra_phi.append(row)
                    extra_y.append(resp[j])
                    extra_w.append(0.35 * wj)
            else:
                raise ValueError(match_mode)
        if nb_resp is not None:
            row = np.zeros(n_coef)
            row[4] = 1.0
            if match_mode == "node":
                extra_phi.append(row)
                extra_y.append(nb_resp[i])
                extra_w.append(win_mass)
            elif match_mode == "window":
                for j, wj in zip(idx, w):
                    extra_phi.append(row)
                    extra_y.append(nb_resp[j])
                    extra_w.append(0.35 * wj)
        if extra_phi:
            phi = np.vstack([phi, np.asarray(extra_phi)])
            yloc = np.concatenate([yloc, np.asarray(extra_y)])
            w = np.concatenate([w, np.asarray(extra_w)])
        coefs[i] = ridge_fit(phi, yloc, w, HEAD_RIDGE, n_coef)
    pred = np.sum(phi_all * coefs, axis=1)
    return coefs, pred, support


def hard_response_head(feat, mx, target, hops, resp, nb_resp):
    """Keep neighborhood intercept fit, then set slopes to the node responses."""
    coefs, _, support = fit_local_heads(
        feat, mx, target, hops, None, max_hop=1
    )
    phi = design_matrix(feat, mx)
    for i in range(N):
        idx, w = window_nodes(hops, i, 1)
        bx = float(resp[i])
        bn = float(nb_resp[i])
        # Refit intercept and the two remaining slopes with bx, bn pinned.
        residual = target[idx] - bx * feat[idx, 0] - bn * mx[idx]
        phi_free = np.stack(
            [np.ones(len(idx)), feat[idx, 1], feat[idx, 2]],
            axis=1,
        )
        free = ridge_fit(phi_free, residual, w, HEAD_RIDGE, 3)
        coefs[i] = np.array([free[0], bx, free[1], free[2], bn])
    pred = np.sum(phi * coefs, axis=1)
    return coefs, pred, support


def fit_perturb_surrogate(model, adj, deg, ahat, feat, mx, hops, gnn_pred, gnn_nb, rng):
    """GraphLIME neighborhood fit, plus local GNN queries after input and neighbor perturbations."""
    n_coef = 5
    coefs = np.zeros((N, n_coef))
    phi_all = design_matrix(feat, mx)
    for i in range(N):
        idx, w = window_nodes(hops, i, 1)
        extra_feat = []
        extra_mx = []
        extra_y = []
        extra_w = []
        for _ in range(6):
            pert = feat.copy()
            pert[i] = feat[i] + rng.normal(scale=LIME_SIGMA, size=feat.shape[1])
            extra_feat.append(pert[i])
            extra_mx.append(mx[i])
            extra_y.append(predict(model, adj, deg, ahat, pert)[i])
            extra_w.append(1.0)
        nbrs = np.flatnonzero(adj[i] > 0)
        if len(nbrs):
            pert = feat.copy()
            pert[nbrs, 0] += NB_DELTA
            mx_pert = mx.copy()
            mx_pert[i] = mx[i] + NB_DELTA
            extra_feat.append(feat[i])
            extra_mx.append(mx_pert[i])
            extra_y.append(gnn_pred[i] + gnn_nb[i] * NB_DELTA)
            extra_w.append(2.0)
        feat_loc = np.vstack([feat[idx], np.asarray(extra_feat)])
        mx_loc = np.concatenate([mx[idx], np.asarray(extra_mx)])
        y_loc = np.concatenate([gnn_pred[idx], np.asarray(extra_y)])
        w_loc = np.concatenate([w, np.asarray(extra_w)])
        phi = design_matrix(feat_loc, mx_loc)
        coefs[i] = ridge_fit(phi, y_loc, w_loc, HEAD_RIDGE, n_coef)
    pred = np.sum(phi_all * coefs, axis=1)
    return coefs, pred


def fit_lime(model, adj, deg, ahat, feat, nodes, rng):
    slopes = np.zeros(len(nodes))
    preds = np.zeros(len(nodes))
    nb = np.zeros(len(nodes))
    for k, i in enumerate(nodes):
        samples = feat[i] + rng.normal(scale=LIME_SIGMA, size=(LIME_SAMPLES, feat.shape[1]))
        yhat = np.zeros(LIME_SAMPLES)
        for s in range(LIME_SAMPLES):
            pert = feat.copy()
            pert[i] = samples[s]
            yhat[s] = predict(model, adj, deg, ahat, pert)[i]
        delta = samples - feat[i]
        dist2 = np.sum(delta * delta, axis=1)
        weight = np.exp(-dist2 / (2.0 * LIME_SIGMA * LIME_SIGMA))
        phi = np.concatenate([np.ones((LIME_SAMPLES, 1)), samples], axis=1)
        coef = ridge_fit(phi, yhat, weight, 1e-2, 1 + feat.shape[1])
        slopes[k] = coef[1]
        preds[k] = coef[0] + coef[1:] @ feat[i]
        nb[k] = 0.0
    return slopes, preds, nb


def fit_sgc(ahat, feat, teacher, hops_unused=None, k=2):
    prop = feat.copy()
    for _ in range(k):
        prop = ahat @ prop
    phi = np.concatenate([np.ones((N, 1)), prop], axis=1)
    coef = ridge_fit(phi, teacher, np.ones(N), 1e-3, phi.shape[1])
    pred = phi @ coef
    return coef, pred, prop


def sgc_finite_diff(ahat, feat, coef, k=2, eps=FD_EPS):
    out = np.zeros(N)
    for i in range(N):
        plus = feat.copy()
        minus = feat.copy()
        plus[i, 0] += eps
        minus[i, 0] -= eps
        pp = plus.copy()
        pm = minus.copy()
        for _ in range(k):
            pp = ahat @ pp
            pm = ahat @ pm
        yp = coef[0] + pp[i] @ coef[1:]
        ym = coef[0] + pm[i] @ coef[1:]
        out[i] = (yp - ym) / (2.0 * eps)
    return out


def sgc_neighbor_response(adj, ahat, feat, coef, k=2, delta=NB_DELTA):
    base_prop = feat.copy()
    for _ in range(k):
        base_prop = ahat @ base_prop
    base = coef[0] + base_prop @ coef[1:]
    out = np.zeros(N)
    for i in range(N):
        nbrs = np.flatnonzero(adj[i] > 0)
        if len(nbrs) == 0:
            continue
        pert = feat.copy()
        pert[nbrs, 0] += delta
        prop = pert.copy()
        for _ in range(k):
            prop = ahat @ prop
        pred = coef[0] + prop[i] @ coef[1:]
        out[i] = (pred - base[i]) / delta
    return out


def local_response_of_head(coefs):
    return coefs[:, 1], coefs[:, 4]


def behavior_error(pred, slope, nb, gnn_pred, gnn_resp, gnn_nb, test):
    return {
        "pred_fid": rmse(pred[test], gnn_pred[test]),
        "resp_fid": rmse(slope[test], gnn_resp[test]),
        "nb_fid": rmse(nb[test], gnn_nb[test]),
        "joint_fid": math.sqrt(
            (
                mse(pred[test], gnn_pred[test])
                + mse(slope[test], gnn_resp[test])
                + mse(nb[test], gnn_nb[test])
            )
            / 3.0
        ),
    }


def pack_method(pred, slope, nb, data, gnn_pred, gnn_resp, gnn_nb, test):
    out = {
        "test_mse": mse(pred[test], data["y"][test]),
        "slope_rmse": rmse(slope[test], data["beta"][test]),
        "sign_acc": sign_acc(slope[test], data["beta"][test]),
        "nb_rmse": rmse(nb[test], data["true_nb"][test]),
    }
    out.update(behavior_error(pred, slope, nb, gnn_pred, gnn_resp, gnn_nb, test))
    return out


def leftover_corr(feat, y, hops):
    scores = np.zeros(N)
    for i in range(N):
        idx, _ = window_nodes(hops, i, 1)
        if len(idx) < 6:
            scores[i] = 0.0
            continue
        phi = np.stack([np.ones(len(idx)), feat[idx, 1], feat[idx, 2]], axis=1)
        coef_y = ridge_fit(phi, y[idx], np.ones(len(idx)), 1e-3, 3)
        coef_x = ridge_fit(phi, feat[idx, 0], np.ones(len(idx)), 1e-3, 3)
        ry = y[idx] - phi @ coef_y
        rx = feat[idx, 0] - phi @ coef_x
        scores[i] = abs(pearson(rx, ry))
    return scores


def auroc(scores, labels):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    pos = s[y]
    neg = s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    total = 0.0
    for p in pos:
        total += np.mean(p > neg) + 0.5 * np.mean(p == neg)
    return float(total / len(pos))


def run_one(seed, regime, arch):
    rng = np.random.default_rng(seed)
    adj, comm = make_sbm(rng)
    deg = np.maximum(adj.sum(axis=1), 1.0)
    ahat = normalize_adj(adj)
    hops = hop_lists(adj, 2)
    data = make_data(rng, adj, comm, regime)
    train, val, test = split_indices(rng)
    train_mask = np.zeros(N, dtype=bool)
    train_mask[train] = True

    if arch == "sage":
        model = GraphSAGE(rng, data["feat"].shape[1], HIDDEN)
    elif arch == "gcn":
        model = GCN(rng, data["feat"].shape[1], HIDDEN)
    else:
        raise ValueError(arch)

    gnn_pred, val_mse, epochs = train_model(
        model, adj, deg, ahat, data["feat"], data["y"], train, val
    )
    gnn_resp = finite_diff_x(model, adj, deg, ahat, data["feat"])
    gnn_nb = neighbor_response(model, adj, deg, ahat, data["feat"])
    gnn_mix = mixed_partial(model, adj, deg, ahat, data["feat"])

    graphlime_coef, graphlime_pred, graphlime_support = fit_local_heads(
        data["feat"], data["mx"], gnn_pred, hops, None, max_hop=1
    )
    graphlime2_coef, graphlime2_pred, _ = fit_local_heads(
        data["feat"], data["mx"], gnn_pred, hops, None, max_hop=2
    )
    retrofit_coef, retrofit_pred, _ = fit_local_heads(
        data["feat"],
        data["mx"],
        gnn_pred,
        hops,
        None,
        max_hop=1,
        resp=gnn_resp,
        nb_resp=gnn_nb,
        match_mode="node",
    )
    old_coef, old_pred, _ = fit_local_heads(
        data["feat"],
        data["mx"],
        gnn_pred,
        hops,
        None,
        max_hop=1,
        resp=gnn_resp,
        nb_resp=gnn_nb,
        match_mode="window",
    )
    hard_coef, hard_pred, _ = hard_response_head(
        data["feat"], data["mx"], gnn_pred, hops, gnn_resp, gnn_nb
    )
    direct_coef, direct_pred, direct_support = fit_local_heads(
        data["feat"], data["mx"], data["y"], hops, train_mask, max_hop=1
    )
    perturb_coef, perturb_pred = fit_perturb_surrogate(
        model, adj, deg, ahat, data["feat"], data["mx"], hops, gnn_pred, gnn_nb, rng
    )
    sgc_coef, sgc_pred, _ = fit_sgc(ahat, data["feat"], gnn_pred, k=2)
    sgc_slope = sgc_finite_diff(ahat, data["feat"], sgc_coef, k=2)
    sgc_nb = sgc_neighbor_response(adj, ahat, data["feat"], sgc_coef, k=2)
    lime_slope, lime_pred, lime_nb = fit_lime(
        model, adj, deg, ahat, data["feat"], test, rng
    )

    gnn_nb_head = gnn_nb
    methods = {
        "gnn": pack_method(
            gnn_pred, gnn_resp, gnn_nb_head, data, gnn_pred, gnn_resp, gnn_nb, test
        ),
        "graphlime": pack_method(
            graphlime_pred,
            graphlime_coef[:, 1],
            graphlime_coef[:, 4],
            data,
            gnn_pred,
            gnn_resp,
            gnn_nb,
            test,
        ),
        "graphlime2": pack_method(
            graphlime2_pred,
            graphlime2_coef[:, 1],
            graphlime2_coef[:, 4],
            data,
            gnn_pred,
            gnn_resp,
            gnn_nb,
            test,
        ),
        "perturb_surrogate": pack_method(
            perturb_pred,
            perturb_coef[:, 1],
            perturb_coef[:, 4],
            data,
            gnn_pred,
            gnn_resp,
            gnn_nb,
            test,
        ),
        "retrofit": pack_method(
            retrofit_pred,
            retrofit_coef[:, 1],
            retrofit_coef[:, 4],
            data,
            gnn_pred,
            gnn_resp,
            gnn_nb,
            test,
        ),
        "old_window_match": pack_method(
            old_pred,
            old_coef[:, 1],
            old_coef[:, 4],
            data,
            gnn_pred,
            gnn_resp,
            gnn_nb,
            test,
        ),
        "hard_response": pack_method(
            hard_pred,
            hard_coef[:, 1],
            hard_coef[:, 4],
            data,
            gnn_pred,
            gnn_resp,
            gnn_nb,
            test,
        ),
        "direct_head": pack_method(
            direct_pred,
            direct_coef[:, 1],
            direct_coef[:, 4],
            data,
            gnn_pred,
            gnn_resp,
            gnn_nb,
            test,
        ),
        "dnx_sgc": pack_method(
            sgc_pred, sgc_slope, sgc_nb, data, gnn_pred, gnn_resp, gnn_nb, test
        ),
        "lime": {
            "test_mse": mse(lime_pred, data["y"][test]),
            "slope_rmse": rmse(lime_slope, data["beta"][test]),
            "sign_acc": sign_acc(lime_slope, data["beta"][test]),
            "nb_rmse": rmse(lime_nb, data["true_nb"][test]),
            "pred_fid": rmse(lime_pred, gnn_pred[test]),
            "resp_fid": rmse(lime_slope, gnn_resp[test]),
            "nb_fid": rmse(lime_nb, gnn_nb[test]),
            "joint_fid": math.sqrt(
                (
                    mse(lime_pred, gnn_pred[test])
                    + mse(lime_slope, gnn_resp[test])
                    + mse(lime_nb, gnn_nb[test])
                )
                / 3.0
            ),
        },
    }

    window_slope_sd = []
    for i in range(N):
        idx, _ = window_nodes(hops, i, 1)
        window_slope_sd.append(float(np.std(data["beta"][idx])))
    conv_err = np.abs(graphlime_coef[:, 1] - gnn_resp)
    mix_abs = np.abs(gnn_mix)
    leftover = leftover_corr(data["feat"], data["y"], hops)
    high = conv_err[test] >= np.median(conv_err[test])

    return {
        "seed": int(seed),
        "regime": regime,
        "arch": arch,
        "epochs": epochs,
        "val_mse": val_mse,
        "beta_abs": float(np.mean(np.abs(data["beta"]))),
        "window_slope_sd": float(np.mean(window_slope_sd)),
        "graphlime_support": float(np.mean(graphlime_support[test])),
        "direct_support": float(np.mean(direct_support[test])),
        "gnn_nb_abs": float(np.mean(np.abs(gnn_nb[test]))),
        "true_nb_abs": float(np.mean(np.abs(data["true_nb"][test]))),
        "mix_abs": float(np.mean(np.abs(gnn_mix[test]))),
        "mix_corr_graphlime_err": pearson(mix_abs[test], conv_err[test]),
        "leftover_auroc": auroc(leftover[test], high),
        "mix_auroc": auroc(mix_abs[test], high),
        "methods": methods,
    }


def aggregate(runs):
    methods = list(runs[0]["methods"].keys())
    keys = [
        "test_mse",
        "slope_rmse",
        "sign_acc",
        "nb_rmse",
        "pred_fid",
        "resp_fid",
        "nb_fid",
        "joint_fid",
    ]
    table = {}
    for m in methods:
        table[m] = {k: summarize([r["methods"][m][k] for r in runs]) for k in keys}
    meta = {
        "window_slope_sd": summarize([r["window_slope_sd"] for r in runs]),
        "direct_support": summarize([r["direct_support"] for r in runs]),
        "graphlime_support": summarize([r["graphlime_support"] for r in runs]),
        "beta_abs": summarize([r["beta_abs"] for r in runs]),
        "val_mse": summarize([r["val_mse"] for r in runs]),
        "epochs": summarize([r["epochs"] for r in runs]),
        "gnn_nb_abs": summarize([r["gnn_nb_abs"] for r in runs]),
        "true_nb_abs": summarize([r["true_nb_abs"] for r in runs]),
        "mix_abs": summarize([r["mix_abs"] for r in runs]),
        "mix_corr_graphlime_err": summarize([r["mix_corr_graphlime_err"] for r in runs]),
        "leftover_auroc": summarize([r["leftover_auroc"] for r in runs]),
        "mix_auroc": summarize([r["mix_auroc"] for r in runs]),
    }
    pairs = [
        ("retrofit", "graphlime"),
        ("retrofit", "graphlime2"),
        ("retrofit", "perturb_surrogate"),
        ("perturb_surrogate", "graphlime"),
        ("retrofit", "old_window_match"),
        ("retrofit", "hard_response"),
        ("retrofit", "lime"),
        ("retrofit", "dnx_sgc"),
        ("retrofit", "direct_head"),
        ("retrofit", "gnn"),
        ("hard_response", "graphlime"),
        ("hard_response", "lime"),
        ("graphlime", "dnx_sgc"),
        ("graphlime", "direct_head"),
        ("old_window_match", "graphlime"),
        ("lime", "graphlime"),
    ]
    comparisons = []
    for a, b in pairs:
        row = {"a": a, "b": b}
        for metric in (
            "test_mse",
            "slope_rmse",
            "pred_fid",
            "resp_fid",
            "nb_fid",
            "joint_fid",
        ):
            diff, t = paired_stats(
                [r["methods"][a][metric] for r in runs],
                [r["methods"][b][metric] for r in runs],
            )
            row[metric] = {"diff": diff, "t": t}
        comparisons.append(row)
    return {"table": table, "meta": meta, "comparisons": comparisons, "n": len(runs)}


def write_summary(path, payload):
    lines = [
        "# Idea 21 retest",
        "",
        f"CPU seconds: {payload['seconds']:.1f}",
        f"Seeds: {payload['seeds']}",
        f"Nodes: {N}; train labels: {N_TRAIN}; val labels: {N_VAL}",
        "",
    ]
    for block_name, block in payload["blocks"].items():
        meta = block["meta"]
        lines.append(f"## {block_name}")
        lines.append("")
        lines.append(
            "window slope sd {wsd}; |beta| {beta}; GraphLIME window {win}; "
            "direct labeled support {sup}; val MSE {val}; epochs {ep}; "
            "GNN |nb| {gnb}; true |nb| {tnb}; |mixed partial| {mix}; "
            "corr(mix, GraphLIME err) {corr}; leftover AUROC {lau}; mix AUROC {mau}".format(
                wsd=fmt(meta["window_slope_sd"]),
                beta=fmt(meta["beta_abs"]),
                win=fmt(meta["graphlime_support"]),
                sup=fmt(meta["direct_support"]),
                val=fmt(meta["val_mse"]),
                ep=fmt(meta["epochs"]),
                gnb=fmt(meta["gnn_nb_abs"]),
                tnb=fmt(meta["true_nb_abs"]),
                mix=fmt(meta["mix_abs"]),
                corr=fmt(meta["mix_corr_graphlime_err"]),
                lau=fmt(meta["leftover_auroc"]),
                mau=fmt(meta["mix_auroc"]),
            )
        )
        lines.append("")
        lines.append(
            "| method | test MSE | slope RMSE | sign acc | nb RMSE | pred fid | resp fid | nb fid | joint fid |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for method, stats in block["table"].items():
            lines.append(
                "| {m} | {mse} | {sl} | {sg} | {nb} | {pf} | {rf} | {nf} | {jf} |".format(
                    m=method,
                    mse=fmt(stats["test_mse"]),
                    sl=fmt(stats["slope_rmse"]),
                    sg=fmt(stats["sign_acc"]),
                    nb=fmt(stats["nb_rmse"]),
                    pf=fmt(stats["pred_fid"]),
                    rf=fmt(stats["resp_fid"]),
                    nf=fmt(stats["nb_fid"]),
                    jf=fmt(stats["joint_fid"]),
                )
            )
        lines.append("")
        lines.append("Paired differences, first minus second (negative means first is better):")
        lines.append("")
        for row in block["comparisons"]:
            bits = []
            for metric in (
                "test_mse",
                "slope_rmse",
                "pred_fid",
                "resp_fid",
                "nb_fid",
                "joint_fid",
            ):
                bits.append(
                    "{metric} diff {diff:.3f}, t = {t:.2f}".format(
                        metric=metric,
                        diff=row[metric]["diff"],
                        t=row[metric]["t"],
                    )
                )
            lines.append(f"- {row['a']} vs {row['b']}: " + "; ".join(bits))
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    parser.add_argument("--regimes", default="varying,interaction")
    parser.add_argument("--arches", default="sage")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    seeds = list(SEEDS[: args.seeds])
    t0 = time.time()
    runs = []
    for arch in arches:
        for regime in regimes:
            for seed in seeds:
                print(f"arch={arch} regime={regime} seed={seed}", flush=True)
                runs.append(run_one(seed, regime, arch))
    seconds = time.time() - t0
    blocks = {}
    for arch in arches:
        for regime in regimes:
            key = f"{arch}_{regime}"
            subset = [r for r in runs if r["arch"] == arch and r["regime"] == regime]
            blocks[key] = aggregate(subset)
    payload = {
        "seconds": seconds,
        "seeds": seeds,
        "regimes": regimes,
        "arches": arches,
        "blocks": blocks,
        "runs": runs,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    if args.tag:
        out_dir = out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(out_dir / "summary.md", payload)
    print(f"done in {seconds:.1f}s", flush=True)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
