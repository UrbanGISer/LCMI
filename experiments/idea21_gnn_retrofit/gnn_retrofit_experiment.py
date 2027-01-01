#!/usr/bin/env python3
"""Idea #21: retrofit a trained GNN with local linear response heads.

Non-spatial stochastic block model. A two-layer GraphSAGE is trained first.
Local linear heads are then fit to that GNN: prediction matching, and
prediction plus input-response and neighborhood-response matching.
Baselines are the original GNN, LIME, a neighborhood linear surrogate,
and a GCR-style local head trained directly on labels.

The graph has no coordinates. Locality is graph neighborhood.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


N_COMM = 8
N_PER = 64
N = N_COMM * N_PER
P_IN = 0.25
P_OUT = 0.004
N_TRAIN = 192
N_VAL = 48
HIDDEN = 48
SAGE_EPOCHS = 500
SAGE_LR = 0.015
SAGE_WD = 5e-5
PATIENCE = 45
HEAD_RIDGE = 1e-2
RESP_WEIGHT = 0.35
NB_WEIGHT = 0.35
MAX_HOP = 1
MIN_DIRECT = 6
FD_EPS = 0.05
NB_DELTA = 0.40
LIME_SAMPLES = 20
LIME_SIGMA = 0.45
Z_COEF = 0.40
NOISE = 0.28
INTERACT = 4.0
SEEDS = 8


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
    # Within-community ring keeps every 1-hop window non-empty without
    # joining different response regimes.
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


def make_data(rng, adj, comm, regime):
    x = rng.normal(size=N)
    z = rng.normal(size=N)
    u_sign = np.where(comm < N_COMM // 2, 1.0, -1.0)
    u = u_sign + rng.normal(scale=0.12, size=N)
    mx = neighbor_mean(adj, x)
    if regime == "linear":
        beta = 1.35 * u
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


class GraphSAGE:
    """Mean-aggregation GraphSAGE with a two-layer ReLU head."""

    def __init__(self, rng, in_dim, hidden):
        packed = 2 * in_dim
        self.w1 = rng.normal(scale=math.sqrt(2.0 / packed), size=(packed, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(scale=math.sqrt(2.0 / hidden), size=(hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.w3 = rng.normal(scale=math.sqrt(2.0 / hidden), size=(hidden, 1))
        self.b3 = np.zeros(1)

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


def train_sage(rng, adj, deg, feat, y, train, val):
    model = GraphSAGE(rng, feat.shape[1], HIDDEN)
    params = model.params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best_state = [p.copy() for p in params]
    best_val = float("inf")
    wait = 0
    n_train = len(train)
    step = 0
    epoch = 0
    for epoch in range(SAGE_EPOCHS):
        pred, cache = model.forward(adj, deg, feat)
        err = pred[train] - y[train]
        dout = np.zeros(N)
        dout[train] = (2.0 / n_train) * err
        grads = model.backward(cache, dout)
        step += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            g = g + SAGE_WD * p
            m[i] = beta1 * m[i] + (1.0 - beta1) * g
            v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
            mhat = m[i] / (1.0 - beta1 ** step)
            vhat = v[i] / (1.0 - beta2 ** step)
            p -= SAGE_LR * mhat / (np.sqrt(vhat) + eps)
        val_pred, _ = model.forward(adj, deg, feat)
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
    pred, _ = model.forward(adj, deg, feat)
    return model, pred, best_val, epoch + 1


def sage_predict(model, adj, deg, feat):
    pred, _ = model.forward(adj, deg, feat)
    return pred


def finite_diff_x(model, adj, deg, feat, eps=FD_EPS):
    """Local response of each node to a change in its own x."""
    out = np.zeros(N)
    for i in range(N):
        plus = feat.copy()
        minus = feat.copy()
        plus[i, 0] += eps
        minus[i, 0] -= eps
        yp = sage_predict(model, adj, deg, plus)
        ym = sage_predict(model, adj, deg, minus)
        out[i] = (yp[i] - ym[i]) / (2.0 * eps)
    return out


def neighbor_response(model, adj, deg, feat, delta=NB_DELTA):
    """Change in node i's prediction when every neighbor's x rises by delta."""
    base = sage_predict(model, adj, deg, feat)
    out = np.zeros(N)
    for i in range(N):
        nbrs = np.flatnonzero(adj[i] > 0)
        if len(nbrs) == 0:
            continue
        pert = feat.copy()
        pert[nbrs, 0] += delta
        pred = sage_predict(model, adj, deg, pert)
        out[i] = (pred[i] - base[i]) / delta
    return out


def design_matrix(feat, mx, use_nb):
    cols = [np.ones(len(feat)), feat[:, 0], feat[:, 1], feat[:, 2]]
    if use_nb:
        cols.append(mx)
    return np.stack(cols, axis=1)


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


def window_nodes(hops, i):
    parts = []
    weights = []
    hop_w = [1.0, 1.0]
    for h, nodes in enumerate(hops[i]):
        if len(nodes) == 0:
            continue
        parts.append(nodes)
        weights.append(np.full(len(nodes), hop_w[h]))
    idx = np.concatenate(parts)
    w = np.concatenate(weights)
    return idx, w


def fit_local_heads(feat, mx, target, hops, node_mask, use_nb, resp=None, nb_resp=None):
    n_coef = 5 if use_nb else 4
    coefs = np.zeros((N, n_coef))
    phi_all = design_matrix(feat, mx, use_nb)
    support = np.zeros(N)
    for i in range(N):
        idx, w = window_nodes(hops, i)
        if node_mask is not None:
            keep = node_mask[idx]
            idx = idx[keep]
            w = w[keep]
        support[i] = len(idx)
        if len(idx) < 4:
            # Fall back to the nearest available rows already selected; if
            # still short, use every masked node with tiny weight.
            if node_mask is None:
                idx = np.arange(N)
                w = np.full(N, 0.05)
            else:
                idx = np.flatnonzero(node_mask)
                w = np.full(len(idx), 0.05)
        phi = phi_all[idx]
        yloc = target[idx]
        # Response matching: each window node contributes a soft equation
        # b_x = r_j, and optionally b_nb = neighbor response.
        if resp is not None or nb_resp is not None:
            extra_phi = []
            extra_y = []
            extra_w = []
            if resp is not None:
                row = np.zeros(n_coef)
                row[1] = 1.0
                for j, wj in zip(idx, w):
                    extra_phi.append(row)
                    extra_y.append(resp[j])
                    extra_w.append(RESP_WEIGHT * wj)
            if use_nb and nb_resp is not None:
                row = np.zeros(n_coef)
                row[4] = 1.0
                for j, wj in zip(idx, w):
                    extra_phi.append(row)
                    extra_y.append(nb_resp[j])
                    extra_w.append(NB_WEIGHT * wj)
            if extra_phi:
                phi = np.vstack([phi, np.asarray(extra_phi)])
                yloc = np.concatenate([yloc, np.asarray(extra_y)])
                w = np.concatenate([w, np.asarray(extra_w)])
        coefs[i] = ridge_fit(phi, yloc, w, HEAD_RIDGE, n_coef)
    pred = np.sum(phi_all * coefs, axis=1)
    return coefs, pred, support


def fit_lime(model, adj, deg, feat, nodes, rng):
    slopes = np.zeros(len(nodes))
    preds = np.zeros(len(nodes))
    for k, i in enumerate(nodes):
        samples = feat[i] + rng.normal(scale=LIME_SIGMA, size=(LIME_SAMPLES, feat.shape[1]))
        yhat = np.zeros(LIME_SAMPLES)
        for s in range(LIME_SAMPLES):
            pert = feat.copy()
            pert[i] = samples[s]
            yhat[s] = sage_predict(model, adj, deg, pert)[i]
        delta = samples - feat[i]
        dist2 = np.sum(delta * delta, axis=1)
        weight = np.exp(-dist2 / (2.0 * LIME_SIGMA * LIME_SIGMA))
        phi = np.concatenate([np.ones((LIME_SAMPLES, 1)), samples], axis=1)
        coef = ridge_fit(phi, yhat, weight, 1e-2, 1 + feat.shape[1])
        slopes[k] = coef[1]
        preds[k] = coef[0] + coef[1:] @ feat[i]
    return slopes, preds


def evaluate_slopes(slope, beta, gnn_resp, test):
    return {
        "slope_rmse": rmse(slope[test], beta[test]),
        "sign_acc": sign_acc(slope[test], beta[test]),
        "resp_rmse": rmse(slope[test], gnn_resp[test]),
    }


def run_seed(seed, regime, hops_cache):
    rng = np.random.default_rng(seed)
    adj, comm = make_sbm(rng)
    deg = np.maximum(adj.sum(axis=1), 1.0)
    hops = hop_lists(adj, MAX_HOP)
    data = make_data(rng, adj, comm, regime)
    train, val, test = split_indices(rng)
    train_mask = np.zeros(N, dtype=bool)
    train_mask[train] = True

    model, gnn_pred, val_mse, epochs = train_sage(
        rng, adj, deg, data["feat"], data["y"], train, val
    )
    gnn_resp = finite_diff_x(model, adj, deg, data["feat"])
    gnn_nb = neighbor_response(model, adj, deg, data["feat"])

    # Direct GCR-style head: labels only, own features.
    direct_coef, direct_pred, direct_support = fit_local_heads(
        data["feat"], data["mx"], data["y"], hops, train_mask, use_nb=False
    )
    # Direct head that also sees neighbor mean, still labels only.
    direct_nb_coef, direct_nb_pred, _ = fit_local_heads(
        data["feat"], data["mx"], data["y"], hops, train_mask, use_nb=True
    )

    # Local linear surrogate: neighborhood fit to GNN predictions.
    sur_coef, sur_pred, sur_support = fit_local_heads(
        data["feat"], data["mx"], gnn_pred, hops, None, use_nb=False
    )
    sur_nb_coef, sur_nb_pred, _ = fit_local_heads(
        data["feat"], data["mx"], gnn_pred, hops, None, use_nb=True
    )

    # Retrofit: match GNN predictions and GNN input responses.
    ret_coef, ret_pred, _ = fit_local_heads(
        data["feat"],
        data["mx"],
        gnn_pred,
        hops,
        None,
        use_nb=False,
        resp=gnn_resp,
    )
    # Retrofit with neighbor channel: match prediction, input response,
    # and neighborhood response.
    ret_nb_coef, ret_nb_pred, _ = fit_local_heads(
        data["feat"],
        data["mx"],
        gnn_pred,
        hops,
        None,
        use_nb=True,
        resp=gnn_resp,
        nb_resp=gnn_nb,
    )

    lime_slope, lime_pred = fit_lime(model, adj, deg, data["feat"], test, rng)

    # Global linear sanity check on train labels.
    phi = design_matrix(data["feat"], data["mx"], use_nb=False)
    glob = ridge_fit(phi[train], data["y"][train], np.ones(len(train)), 1e-3, 4)
    glob_pred = phi @ glob

    purity = []
    for i in range(N):
        idx, _ = window_nodes(hops, i)
        purity.append(float(np.mean(comm[idx] == comm[i])))

    def pack(pred, slope, fidelity_target=None):
        out = {
            "test_mse": mse(pred[test], data["y"][test]),
            "slope_rmse": rmse(slope[test], data["beta"][test]),
            "sign_acc": sign_acc(slope[test], data["beta"][test]),
            "resp_rmse": rmse(slope[test], gnn_resp[test]),
        }
        if fidelity_target is None:
            out["fidelity_mse"] = mse(pred[test], gnn_pred[test])
        else:
            out["fidelity_mse"] = mse(pred[test], fidelity_target[test])
        return out

    result = {
        "seed": seed,
        "regime": regime,
        "epochs": epochs,
        "val_mse": val_mse,
        "y_var": float(np.var(data["y"])),
        "beta_abs": float(np.mean(np.abs(data["beta"]))),
        "window_purity": float(np.mean(purity)),
        "direct_support": float(np.mean(direct_support[test])),
        "surrogate_support": float(np.mean(sur_support[test])),
        "gnn_nb_abs": float(np.mean(np.abs(gnn_nb[test]))),
        "true_nb_abs": float(np.mean(np.abs(data["true_nb"][test]))),
        "methods": {
            "gnn": {
                "test_mse": mse(gnn_pred[test], data["y"][test]),
                "fidelity_mse": 0.0,
                "slope_rmse": rmse(gnn_resp[test], data["beta"][test]),
                "sign_acc": sign_acc(gnn_resp[test], data["beta"][test]),
                "resp_rmse": 0.0,
                "nb_rmse": rmse(gnn_nb[test], data["true_nb"][test]),
            },
            "global_linear": {
                "test_mse": mse(glob_pred[test], data["y"][test]),
                "fidelity_mse": mse(glob_pred[test], gnn_pred[test]),
                "slope_rmse": rmse(np.full(len(test), glob[1]), data["beta"][test]),
                "sign_acc": sign_acc(np.full(len(test), glob[1]), data["beta"][test]),
                "resp_rmse": rmse(np.full(len(test), glob[1]), gnn_resp[test]),
            },
            "lime": {
                "test_mse": mse(lime_pred, data["y"][test]),
                "fidelity_mse": mse(lime_pred, gnn_pred[test]),
                "slope_rmse": rmse(lime_slope, data["beta"][test]),
                "sign_acc": sign_acc(lime_slope, data["beta"][test]),
                "resp_rmse": rmse(lime_slope, gnn_resp[test]),
            },
            "surrogate": pack(sur_pred, sur_coef[:, 1]),
            "surrogate_nb": {
                **pack(sur_nb_pred, sur_nb_coef[:, 1]),
                "nb_slope_rmse": rmse(sur_nb_coef[test, 4], data["true_nb"][test]),
                "nb_resp_rmse": rmse(sur_nb_coef[test, 4], gnn_nb[test]),
            },
            "direct_head": pack(direct_pred, direct_coef[:, 1]),
            "direct_head_nb": {
                **pack(direct_nb_pred, direct_nb_coef[:, 1]),
                "nb_slope_rmse": rmse(direct_nb_coef[test, 4], data["true_nb"][test]),
            },
            "retrofit": pack(ret_pred, ret_coef[:, 1]),
            "retrofit_nb": {
                **pack(ret_nb_pred, ret_nb_coef[:, 1]),
                "nb_slope_rmse": rmse(ret_nb_coef[test, 4], data["true_nb"][test]),
                "nb_resp_rmse": rmse(ret_nb_coef[test, 4], gnn_nb[test]),
            },
        },
    }
    result["methods"]["surrogate"]["nb_resp_rmse"] = None
    return result


def aggregate(runs, regime):
    subset = [r for r in runs if r["regime"] == regime]
    methods = list(subset[0]["methods"].keys())
    keys = ["test_mse", "fidelity_mse", "slope_rmse", "sign_acc", "resp_rmse"]
    table = {}
    for m in methods:
        table[m] = {}
        for k in keys:
            table[m][k] = summarize([r["methods"][m][k] for r in subset])
        for extra in ("nb_rmse", "nb_slope_rmse", "nb_resp_rmse"):
            vals = [r["methods"][m].get(extra) for r in subset]
            if all(v is not None for v in vals):
                table[m][extra] = summarize(vals)
    meta = {
        "window_purity": summarize([r["window_purity"] for r in subset]),
        "direct_support": summarize([r["direct_support"] for r in subset]),
        "surrogate_support": summarize([r["surrogate_support"] for r in subset]),
        "beta_abs": summarize([r["beta_abs"] for r in subset]),
        "gnn_val_mse": summarize([r["val_mse"] for r in subset]),
        "epochs": summarize([r["epochs"] for r in subset]),
        "gnn_nb_abs": summarize([r["gnn_nb_abs"] for r in subset]),
        "true_nb_abs": summarize([r["true_nb_abs"] for r in subset]),
    }
    comparisons = []
    pairs = [
        ("retrofit", "lime"),
        ("retrofit", "surrogate"),
        ("retrofit", "direct_head"),
        ("retrofit", "gnn"),
        ("retrofit_nb", "direct_head"),
        ("retrofit_nb", "surrogate"),
        ("surrogate", "direct_head"),
        ("direct_head", "gnn"),
        ("lime", "gnn"),
    ]
    for a, b in pairs:
        row = {"a": a, "b": b}
        for metric in ("test_mse", "slope_rmse", "resp_rmse", "fidelity_mse"):
            diff, t = paired_stats(
                [r["methods"][a][metric] for r in subset],
                [r["methods"][b][metric] for r in subset],
            )
            row[metric] = {"diff": diff, "t": t}
        comparisons.append(row)
    return {"table": table, "meta": meta, "comparisons": comparisons, "n": len(subset)}


def write_summary(path, payload):
    lines = []
    lines.append("# Idea 21 GNN retrofit")
    lines.append("")
    lines.append(f"CPU seconds: {payload['seconds']:.1f}")
    lines.append(f"Seeds: {payload['seeds']}")
    lines.append(
        f"Nodes: {N}; communities: {N_COMM}; train labels: {payload['train_labels']}; val labels: {N_VAL}"
    )
    lines.append("")
    for regime in payload["regimes"]:
        block = payload["by_regime"][regime]
        meta = block["meta"]
        lines.append(f"## {regime}")
        lines.append("")
        lines.append(
            "window purity {purity}; |beta| {beta}; direct labeled support {sup}; "
            "surrogate window {win}; GNN val MSE {val}; epochs {ep}; "
            "GNN |nb response| {gnb}; true |nb response| {tnb}".format(
                purity=fmt(meta["window_purity"]),
                beta=fmt(meta["beta_abs"]),
                sup=fmt(meta["direct_support"]),
                win=fmt(meta["surrogate_support"]),
                val=fmt(meta["gnn_val_mse"]),
                ep=fmt(meta["epochs"]),
                gnb=fmt(meta["gnn_nb_abs"]),
                tnb=fmt(meta["true_nb_abs"]),
            )
        )
        lines.append("")
        lines.append(
            "| method | test MSE | fidelity MSE | slope RMSE | sign acc | response RMSE |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for method, stats in block["table"].items():
            lines.append(
                "| {m} | {mse} | {fid} | {sl} | {sg} | {rp} |".format(
                    m=method,
                    mse=fmt(stats["test_mse"]),
                    fid=fmt(stats["fidelity_mse"]),
                    sl=fmt(stats["slope_rmse"]),
                    sg=fmt(stats["sign_acc"]),
                    rp=fmt(stats["resp_rmse"]),
                )
            )
        lines.append("")
        lines.append("Paired differences, first method minus second (negative means first is better):")
        lines.append("")
        for row in block["comparisons"]:
            bits = []
            for metric in ("test_mse", "slope_rmse", "resp_rmse", "fidelity_mse"):
                bits.append(
                    "{metric} diff {diff:.3f}, t = {t:.2f}".format(
                        metric=metric,
                        diff=row[metric]["diff"],
                        t=row[metric]["t"],
                    )
                )
            lines.append(f"- {row['a']} vs {row['b']}: " + "; ".join(bits))
        lines.append("")
        # Neighbor-channel extras when present.
        extras = []
        for method, stats in block["table"].items():
            if "nb_slope_rmse" in stats or "nb_rmse" in stats or "nb_resp_rmse" in stats:
                extras.append((method, stats))
        if extras:
            lines.append("Neighborhood-response readout:")
            lines.append("")
            for method, stats in extras:
                parts = []
                if "nb_rmse" in stats:
                    parts.append(f"nb RMSE vs truth {fmt(stats['nb_rmse'])}")
                if "nb_slope_rmse" in stats:
                    parts.append(f"nb slope RMSE vs truth {fmt(stats['nb_slope_rmse'])}")
                if "nb_resp_rmse" in stats:
                    parts.append(f"nb slope RMSE vs GNN {fmt(stats['nb_resp_rmse'])}")
                lines.append(f"- {method}: " + "; ".join(parts))
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    global N_TRAIN
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--regimes", default="linear,interaction")
    parser.add_argument("--train-labels", type=int, default=N_TRAIN)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    N_TRAIN = args.train_labels
    t0 = time.time()
    runs = []
    for regime in regimes:
        for seed in range(args.seeds):
            print(f"regime={regime} seed={seed}", flush=True)
            runs.append(run_seed(1000 + seed, regime, None))
    seconds = time.time() - t0
    payload = {
        "seconds": seconds,
        "seeds": args.seeds,
        "regimes": regimes,
        "by_regime": {regime: aggregate(runs, regime) for regime in regimes},
        "runs": runs,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    if args.tag:
        out_dir = out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    payload["train_labels"] = N_TRAIN
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(out_dir / "summary.md", payload)
    print(f"done in {seconds:.1f}s", flush=True)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
