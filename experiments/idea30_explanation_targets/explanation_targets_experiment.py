#!/usr/bin/env python3
"""Idea 30 retest: what local explanations actually recover.

Non-spatial stochastic block model. No coordinates. Fixed seeds.

Seven explanation objects, kept separate:
  1. LCMI stage 1     local conditional dependence of Y on X_j
  2. LCMI stage 2     local linear response of Y
  3. GCR coefficients Laplacian-smoothed local linear heads
  4. GCR ICE          finite-difference response of the GCR predictor
  5. GCR refit        local linear heads refit to GNN predictions, then smoothed
  6. SHAP             interventional Shapley values of the GNN
  7. causal effect    do-intervention on the known data-generating process

The method candidate routes each query to the matching linear-head or
local-CMI construction. The falsification treats those objects as one
local explanation and asks every query of that single vector.

External targets are used wherever a matching estimator would otherwise
score against itself. A textbook router that calls the same existing
estimators is the novelty control.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import digamma


REGIMES = ("aligned", "ushape", "steep", "confound", "saturated", "flip")
SEEDS_NOTE = "seeds are 0..n-1; graph seed is 10000 + 100*seed + regime_index"


def sbm_graph(rng, n_comm=8, size=48, p_in=0.22, p_out=0.008):
    n = n_comm * size
    comm = np.repeat(np.arange(n_comm), size)
    same = comm[:, None] == comm[None, :]
    p = np.where(same, p_in, p_out)
    upper = np.triu(rng.random((n, n)) < p, k=1)
    adj = upper | upper.T
    np.fill_diagonal(adj, False)
    deg = adj.sum(1)
    for i in np.flatnonzero(deg == 0):
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        adj[i, j] = adj[j, i] = True
    return adj.astype(np.float64), comm


def neighbor_mean(adj, h):
    deg = np.maximum(adj.sum(1, keepdims=True), 1.0)
    if h.ndim == 1:
        return (adj @ h) / deg[:, 0]
    return (adj @ h) / deg


def diffuse(adj, rng, steps=4):
    signal = rng.normal(size=adj.shape[0])
    for _ in range(steps):
        signal = 0.45 * signal + 0.55 * neighbor_mean(adj, signal)
    return (signal - signal.mean()) / (signal.std() + 1e-8)


def make_graph(rng, regime):
    adj, comm = sbm_graph(rng)
    n = adj.shape[0]
    sx = diffuse(adj, rng)
    sz = diffuse(adj, rng)
    eps = rng.normal(size=n)
    u = rng.normal(size=n)
    sign = np.where(comm < 4, 1.0, -1.0)

    if regime == "aligned":
        x = sx + 0.30 * rng.normal(size=n)
        z = sz + 0.30 * rng.normal(size=n)
        y = 1.20 * x + 0.80 * z + 0.25 * eps
        causal = np.column_stack([np.full(n, 1.20), np.full(n, 0.80), np.zeros(n)])
    elif regime == "ushape":
        x = sx + 0.25 * rng.normal(size=n)
        z = sz + 0.30 * rng.normal(size=n)
        y = x ** 2 + 0.50 * z + 0.25 * eps
        causal = np.column_stack([2.0 * x + 1.0, np.full(n, 0.50), np.zeros(n)])
    elif regime == "steep":
        x = 0.08 * (sx + 0.25 * rng.normal(size=n))
        z = sz + 0.30 * rng.normal(size=n)
        y = 15.0 * x + 0.60 * z + 3.20 * eps
        causal = np.column_stack([np.full(n, 15.0), np.full(n, 0.60), np.zeros(n)])
    elif regime == "confound":
        z = sz + 0.20 * rng.normal(size=n)
        x = 0.90 * z + 0.35 * rng.normal(size=n)
        y = -1.00 * x + 2.00 * z + 0.30 * eps
        causal = np.column_stack([np.full(n, -1.00), np.full(n, 2.00), np.zeros(n)])
    elif regime == "saturated":
        x = 1.15 * sx + 0.20 * rng.normal(size=n)
        z = sz + 0.30 * rng.normal(size=n)
        y = np.tanh(3.50 * x) + 0.40 * z + 0.25 * eps
        causal = np.column_stack([
            np.tanh(3.50 * (x + 1.0)) - np.tanh(3.50 * x),
            np.full(n, 0.40),
            np.zeros(n),
        ])
    elif regime == "flip":
        x = sx + 0.25 * rng.normal(size=n)
        z = sz + 0.30 * rng.normal(size=n)
        y = sign * 1.50 * x + 0.30 * z + 0.25 * eps
        causal = np.column_stack([sign * 1.50, np.full(n, 0.30), np.zeros(n)])
    else:
        raise ValueError(regime)

    feat = np.column_stack([x, z, u])
    return {
        "adj": adj,
        "comm": comm,
        "x": feat,
        "y": y,
        "causal": causal,
        "deriv": local_derivative(regime, feat, sign),
        "true_dep": np.array([1.0, 1.0, 0.0]),
        "sign": sign,
        "regime": regime,
    }


def local_derivative(regime, feat, sign):
    x = feat[:, 0]
    d = np.zeros((len(x), 3))
    if regime == "aligned":
        d[:, 0], d[:, 1] = 1.20, 0.80
    elif regime == "ushape":
        d[:, 0], d[:, 1] = 2.0 * x, 0.50
    elif regime == "steep":
        d[:, 0], d[:, 1] = 15.0, 0.60
    elif regime == "confound":
        d[:, 0], d[:, 1] = -1.00, 2.00
    elif regime == "saturated":
        d[:, 0] = 3.50 * (1.0 - np.tanh(3.50 * x) ** 2)
        d[:, 1] = 0.40
    elif regime == "flip":
        d[:, 0], d[:, 1] = sign * 1.50, 0.30
    return d


def closed_neighborhoods(adj, min_size=12):
    n = adj.shape[0]
    hop2 = (adj @ adj) > 0
    neigh = []
    for i in range(n):
        idx = np.unique(np.concatenate([[i], np.flatnonzero(adj[i] > 0)]))
        if len(idx) < min_size:
            idx = np.unique(np.concatenate([idx, np.flatnonzero(hop2[i])]))
        neigh.append(idx)
    return neigh


def ridge_coef(x, y, lam=0.08):
    design = np.column_stack([np.ones(len(x)), x])
    xtx = design.T @ design
    xtx.flat[:: xtx.shape[0] + 1] += lam
    xtx[0, 0] -= lam
    return np.linalg.solve(xtx, design.T @ y)


def residualize(target, design, lam=0.08):
    if design is None or design.size == 0:
        return target - target.mean()
    coef = ridge_coef(design, target, lam=lam)
    fitted = np.column_stack([np.ones(len(design)), design]) @ coef
    return target - fitted


def gaussian_cmi(a, b, cond, lam=0.08):
    ra = residualize(a, cond, lam=lam)
    rb = residualize(b, cond, lam=lam)
    sa, sb = ra.std(), rb.std()
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    r = float(np.clip(np.mean((ra / sa) * (rb / sb)), -0.999, 0.999))
    return float(-0.5 * np.log(1.0 - r * r))


def ksg_mi(xr, yr, k=4):
    """KSG algorithm 1 on two residual vectors. Matches the LCMI stage-1 estimator."""
    xr = np.asarray(xr, dtype=np.float64)
    yr = np.asarray(yr, dtype=np.float64)
    n = len(xr)
    if n < k + 2:
        return 0.0
    xy = np.stack([xr, yr], axis=1)
    # Chebyshev distance to the k-th neighbour, excluding self.
    delta = np.max(np.abs(xy[:, None, :] - xy[None, :, :]), axis=2)
    np.fill_diagonal(delta, np.inf)
    eps = np.partition(delta, k - 1, axis=1)[:, k - 1]
    xs = np.sort(xr)
    ys = np.sort(yr)
    cx = np.empty(n)
    cy = np.empty(n)
    for i in range(n):
        e = eps[i] if eps[i] > 0 else 1e-12
        cx[i] = np.searchsorted(xs, xr[i] + e, side="left") - np.searchsorted(xs, xr[i] - e, side="right")
        cy[i] = np.searchsorted(ys, yr[i] + e, side="left") - np.searchsorted(ys, yr[i] - e, side="right")
        # searchsorted counts include a half-open correction; subtract self if it was counted.
        if cx[i] > 0:
            cx[i] -= 1
        if cy[i] > 0:
            cy[i] -= 1
    cx = np.maximum(cx, 0.0)
    cy = np.maximum(cy, 0.0)
    return max(0.0, float(digamma(k) + digamma(n) - np.mean(digamma(cx + 1.0) + digamma(cy + 1.0))))


def local_cmi_field(neigh, x, y, kind="ksg"):
    n, d = x.shape
    out = np.zeros((n, d))
    for i, idx in enumerate(neigh):
        xl = x[idx]
        yl = y[idx]
        sd = np.where(xl.std(0) < 1e-6, 1.0, xl.std(0))
        xs = (xl - xl.mean(0)) / sd
        for j in range(d):
            others = np.delete(xs, j, axis=1)
            if kind == "gaussian":
                out[i, j] = gaussian_cmi(yl, xs[:, j], others)
            else:
                yr = residualize(yl, others)
                xr = residualize(xs[:, j], others)
                out[i, j] = ksg_mi(xr, yr, k=4)
    return out


def global_cmi(x, y):
    sd = np.where(x.std(0) < 1e-6, 1.0, x.std(0))
    xs = (x - x.mean(0)) / sd
    out = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        out[j] = gaussian_cmi(y, xs[:, j], np.delete(xs, j, axis=1))
    return out


def local_head_field(neigh, x, y, lam=0.08):
    n, d = x.shape
    slope = np.zeros((n, d))
    intercept = np.zeros(n)
    for i, idx in enumerate(neigh):
        coef = ridge_coef(x[idx], y[idx], lam=lam)
        intercept[i] = coef[0]
        slope[i] = coef[1:]
    return intercept, slope


def local_unadjusted_slope(neigh, xj, y, lam=0.08):
    out = np.zeros(len(y))
    for i, idx in enumerate(neigh):
        coef = ridge_coef(xj[idx][:, None], y[idx], lam=lam)
        out[i] = coef[1]
    return out


def laplacian_smooth(adj, field, steps=8, mix=0.45):
    out = field.copy()
    for _ in range(steps):
        out = (1.0 - mix) * out + mix * neighbor_mean(adj, out)
    return out


def gcr_predict(x, intercept, slope):
    return intercept + np.sum(slope * x, axis=1)


def ice_slope(predict_fn, x, step=0.05):
    n, d = x.shape
    slopes = np.zeros((n, d))
    for j in range(d):
        xp = x.copy()
        xm = x.copy()
        xp[:, j] += step
        xm[:, j] -= step
        slopes[:, j] = (predict_fn(xp) - predict_fn(xm)) / (2.0 * step)
    return slopes


def shapley_values(predict_fn, x, background, rng, n_bg=12):
    n, d = x.shape
    bg = background[rng.choice(len(background), size=min(n_bg, len(background)), replace=False)]
    coalitions = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    values = {}
    for c in coalitions:
        acc = np.zeros(n)
        for b in bg:
            xx = np.repeat(b[None, :], n, axis=0)
            for j in c:
                xx[:, j] = x[:, j]
            acc += predict_fn(xx)
        values[c] = acc / len(bg)
    fact = {0: 1.0, 1: 1.0, 2: 2.0, 3: 6.0}
    phi = np.zeros((n, d))
    for j in range(d):
        for c in coalitions:
            if j in c:
                continue
            s = len(c)
            w = fact[s] * fact[d - s - 1] / fact[d]
            phi[:, j] += w * (values[tuple(sorted(c + (j,)))] - values[c])
    return phi


def mean_ablation(predict_fn, x):
    base = predict_fn(x)
    scores = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        xx = x.copy()
        xx[:, j] = x[:, j].mean()
        scores[j] = float(np.mean((predict_fn(xx) - base) ** 2))
    return scores


class GNN:
    def __init__(self, d_in, hidden, rng):
        s1 = np.sqrt(2.0 / d_in)
        s2 = np.sqrt(2.0 / hidden)
        self.p = {
            "w1s": rng.normal(0, s1, size=(d_in, hidden)),
            "w1n": rng.normal(0, s1, size=(d_in, hidden)),
            "b1": np.zeros(hidden),
            "w2s": rng.normal(0, s2, size=(hidden, hidden)),
            "w2n": rng.normal(0, s2, size=(hidden, hidden)),
            "b2": np.zeros(hidden),
            "w3": rng.normal(0, s2, size=(hidden, 1)),
            "b3": np.zeros(1),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.adj = None

    def forward(self, x, cache=False):
        p = self.p
        mx = neighbor_mean(self.adj, x)
        z1 = x @ p["w1s"] + mx @ p["w1n"] + p["b1"]
        h1 = np.maximum(z1, 0.0)
        mh = neighbor_mean(self.adj, h1)
        z2 = h1 @ p["w2s"] + mh @ p["w2n"] + p["b2"]
        h2 = np.maximum(z2, 0.0)
        pred = (h2 @ p["w3"] + p["b3"])[:, 0]
        if not cache:
            return pred
        return pred, (x, mx, z1, h1, mh, z2, h2)

    def loss_and_grads(self, x, y):
        pred, (x, mx, z1, h1, mh, z2, h2) = self.forward(x, cache=True)
        err = pred - y
        n = len(y)
        loss = float(np.mean(err ** 2))
        dpred = 2.0 * err / n
        p = self.p
        g = {
            "w3": h2.T @ dpred[:, None],
            "b3": np.array([dpred.sum()]),
        }
        dh2 = dpred[:, None] @ p["w3"].T
        dz2 = dh2 * (z2 > 0)
        g["w2s"] = h1.T @ dz2
        g["b2"] = dz2.sum(0)
        g["w2n"] = mh.T @ dz2
        dmh = dz2 @ p["w2n"].T
        deg = np.maximum(self.adj.sum(1, keepdims=True), 1.0)
        dh1 = dz2 @ p["w2s"].T + self.adj @ (dmh / deg)
        dz1 = dh1 * (z1 > 0)
        g["w1s"] = x.T @ dz1
        g["b1"] = dz1.sum(0)
        g["w1n"] = mx.T @ dz1
        return loss, g

    def step(self, grads, lr=0.02, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * mhat / (np.sqrt(vhat) + eps)


def train_gnn(adj, x, y, rng, hidden=24, epochs=220, lr=0.02):
    model = GNN(x.shape[1], hidden, rng)
    model.adj = adj
    for _ in range(epochs):
        _, grads = model.loss_and_grads(x, y)
        model.step(grads, lr=lr)
    return model


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def spearman(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def sign_acc(pred, truth):
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    mask = np.abs(truth) > 1e-8
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.sign(pred[mask]) == np.sign(truth[mask])))


def dep_ok(score_feat):
    score_feat = np.abs(np.asarray(score_feat, dtype=float))
    order = np.argsort(-score_feat)
    return int(order[0] != 2 and score_feat[2] < min(score_feat[0], score_feat[1]))


def contrib_ok(score_feat, ablation):
    """Noise must not beat both used features, and the top ablation feature must be kept."""
    score_feat = np.abs(np.asarray(score_feat, dtype=float))
    top = int(np.argmax(ablation))
    return int(score_feat[2] < min(score_feat[0], score_feat[1]) and score_feat[top] >= score_feat[2])


def zscore_abs(field):
    v = np.abs(field)
    sd = v.std()
    if sd < 1e-12:
        return np.zeros_like(v)
    return (v - v.mean()) / sd


def feature_abs_mean(field):
    return np.mean(np.abs(field), axis=0)


def run_one(seed, regime, epochs):
    rng = np.random.default_rng(10_000 + 100 * seed + REGIMES.index(regime))
    graph = make_graph(rng, regime)
    adj, x, y = graph["adj"], graph["x"], graph["y"]
    neigh = closed_neighborhoods(adj)

    stage1 = local_cmi_field(neigh, x, y, kind="ksg")
    stage1_gauss = local_cmi_field(neigh, x, y, kind="gaussian")
    _, stage2 = local_head_field(neigh, x, y)
    unadj = local_unadjusted_slope(neigh, x[:, 0], y)
    g_cmi = global_cmi(x, y)
    g_coef = ridge_coef(x, y)[1:]
    g_unadj = float(ridge_coef(x[:, 0][:, None], y)[1])

    intercept, raw_slope = local_head_field(neigh, x, y)
    gcr_slope = laplacian_smooth(adj, raw_slope)
    gcr_intercept = laplacian_smooth(adj, intercept)
    gcr_pred = gcr_predict(x, gcr_intercept, gcr_slope)

    def gcr_fn(xx):
        return gcr_predict(xx, gcr_intercept, gcr_slope)

    gcr_ice = ice_slope(gcr_fn, x)

    y_mean, y_std = float(y.mean()), float(y.std() + 1e-8)
    y_stdzd = (y - y_mean) / y_std
    x_mean = x.mean(0)
    x_std = np.where(x.std(0) < 1e-6, 1.0, x.std(0))
    xs = (x - x_mean) / x_std
    gnn = train_gnn(adj, xs, y_stdzd, rng, epochs=epochs)

    def gnn_raw(xx):
        return gnn.forward((xx - x_mean) / x_std) * y_std + y_mean

    gnn_pred = gnn_raw(x)
    gnn_ice = ice_slope(gnn_raw, x)
    shap = shapley_values(gnn_raw, x, x, rng)
    ablation = mean_ablation(gnn_raw, x)

    # Confounded predictor: sees only x, not z.
    xs_only = xs[:, 0:1]
    gnn_x = train_gnn(adj, xs_only, y_stdzd, rng, epochs=epochs)

    def gnn_x_raw(xx):
        x_only = ((xx[:, 0] - x_mean[0]) / x_std[0])[:, None]
        return gnn_x.forward(x_only) * y_std + y_mean

    gnn_x_pred = gnn_x_raw(x)
    gnn_x_ice = ice_slope(lambda xx: gnn_x_raw(xx), x)

    _, refit_raw = local_head_field(neigh, x, gnn_pred)
    refit_slope = laplacian_smooth(adj, refit_raw)

    true_deriv = graph["deriv"]
    true_causal = graph["causal"]
    x0 = x[:, 0]

    stage1_feat = stage1.mean(0)
    stage2_feat = feature_abs_mean(stage2)
    shap_feat = feature_abs_mean(shap)
    ice_feat = feature_abs_mean(gnn_ice)
    refit_feat = feature_abs_mean(refit_slope)
    unadj_feat = np.array([
        float(np.mean(np.abs(unadj))),
        stage2_feat[1],
        stage2_feat[2],
    ])

    def unit_feat(score):
        score = np.abs(np.asarray(score, dtype=float))
        total = score.sum()
        return score / total if total > 1e-12 else np.zeros_like(score)

    pooled_feat = (
        unit_feat(stage1_feat)
        + unit_feat(stage2_feat)
        + unit_feat(feature_abs_mean(gcr_slope))
        + unit_feat(feature_abs_mean(gcr_ice))
        + unit_feat(refit_feat)
        + unit_feat(shap_feat)
        + unit_feat(unadj_feat)
    ) / 7.0
    # Node field used only for signed pooled queries: unsigned, so sign queries fail.
    pooled_field = np.repeat(pooled_feat[None, :], len(y), axis=0)

    # External queries. Model-response target is GNN ICE; contribution target is ablation.
    def query_pack(dep_feat, slope_x, causal_x, model_x, contrib_feat):
        return {
            "dep": dep_ok(dep_feat),
            "slope_sign": sign_acc(slope_x, true_deriv[:, 0]),
            "causal_sign": sign_acc(causal_x, true_causal[:, 0]),
            "model_sign": sign_acc(model_x, gnn_ice[:, 0]),
            "model_spear": spearman(model_x, gnn_ice[:, 0]),
            "contrib": contrib_ok(contrib_feat, ablation),
        }

    separated = query_pack(
        stage1_feat, stage2[:, 0], stage2[:, 0], refit_slope[:, 0], shap_feat
    )
    textbook = query_pack(
        stage1_feat, stage2[:, 0], stage2[:, 0], refit_slope[:, 0], shap_feat
    )
    one_head = query_pack(
        stage2_feat, stage2[:, 0], stage2[:, 0], stage2[:, 0], stage2_feat
    )
    one_unadj = query_pack(
        unadj_feat, unadj, unadj, unadj, unadj_feat
    )
    one_shap = query_pack(
        shap_feat, shap[:, 0], shap[:, 0], shap[:, 0], shap_feat
    )
    one_cmi = query_pack(
        stage1_feat, stage1[:, 0], stage1[:, 0], stage1[:, 0], stage1_feat
    )
    # Unsigned scores cannot answer a signed query. Positive-only regimes
    # would otherwise give Stage 1 accidental sign credit.
    one_cmi["slope_sign"] = 0.5
    one_cmi["causal_sign"] = 0.5
    one_cmi["model_sign"] = 0.5
    one_ice = query_pack(
        ice_feat, gnn_ice[:, 0], gnn_ice[:, 0], gnn_ice[:, 0], ice_feat
    )
    pooled = query_pack(
        pooled_feat, pooled_field[:, 0], pooled_field[:, 0], pooled_field[:, 0], pooled_feat
    )
    pooled["slope_sign"] = 0.5
    pooled["causal_sign"] = 0.5
    pooled["model_sign"] = 0.5

    def multi(q):
        return float(np.mean([
            q["dep"], q["slope_sign"], q["causal_sign"], q["model_sign"], q["contrib"]
        ]))

    # Subsets named by the AI4G constructions.
    near0 = np.abs(x0) < 0.35
    far = np.abs(x0) > 1.00
    subsets = {
        "ushape_near0_frac": float(near0.mean()),
        "ushape_near0_stage1": float(stage1[near0, 0].mean()) if near0.any() else 0.0,
        "ushape_near0_gauss": float(stage1_gauss[near0, 0].mean()) if near0.any() else 0.0,
        "ushape_near0_abs_deriv": float(np.mean(np.abs(true_deriv[near0, 0]))) if near0.any() else 0.0,
        "ushape_near0_abs_stage2": float(np.mean(np.abs(stage2[near0, 0]))) if near0.any() else 0.0,
        "ushape_near0_abs_shap": float(np.mean(np.abs(shap[near0, 0]))) if near0.any() else 0.0,
        "sat_far_frac": float(far.mean()),
        "sat_far_abs_ice": float(np.mean(np.abs(gnn_ice[far, 0]))) if far.any() else 0.0,
        "sat_far_abs_shap": float(np.mean(np.abs(shap[far, 0]))) if far.any() else 0.0,
        "sat_far_abs_deriv": float(np.mean(np.abs(true_deriv[far, 0]))) if far.any() else 0.0,
        "sat_near_abs_ice": float(np.mean(np.abs(gnn_ice[~far, 0]))) if (~far).any() else 0.0,
        "sat_near_abs_shap": float(np.mean(np.abs(shap[~far, 0]))) if (~far).any() else 0.0,
    }

    cross = {
        "stage1_vs_abs_stage2": spearman(stage1[:, 0], np.abs(stage2[:, 0])),
        "stage1_vs_abs_deriv": spearman(stage1[:, 0], np.abs(true_deriv[:, 0])),
        "stage2_vs_deriv": spearman(stage2[:, 0], true_deriv[:, 0]),
        "stage2_vs_causal": spearman(stage2[:, 0], true_causal[:, 0]),
        "unadj_vs_causal": spearman(unadj, true_causal[:, 0]),
        "shap_vs_causal": spearman(shap[:, 0], true_causal[:, 0]),
        "shap_vs_ice": spearman(shap[:, 0], gnn_ice[:, 0]),
        "abs_shap_vs_abs_ice": spearman(np.abs(shap[:, 0]), np.abs(gnn_ice[:, 0])),
        "gcr_vs_stage2": spearman(gcr_slope[:, 0], stage2[:, 0]),
        "gcr_ice_vs_gcr": spearman(gcr_ice[:, 0], gcr_slope[:, 0]),
        "gcr_ice_mae_vs_gcr": float(np.mean(np.abs(gcr_ice[:, 0] - gcr_slope[:, 0]))),
        "refit_vs_gnn_ice": spearman(refit_slope[:, 0], gnn_ice[:, 0]),
        "refit_vs_causal": spearman(refit_slope[:, 0], true_causal[:, 0]),
        "ice_vs_causal": spearman(gnn_ice[:, 0], true_causal[:, 0]),
        "ice_vs_deriv": spearman(gnn_ice[:, 0], true_deriv[:, 0]),
        "head_vs_ablation_rank": float(
            np.corrcoef(np.argsort(np.argsort(stage2_feat)), np.argsort(np.argsort(ablation)))[0, 1]
        ),
        "shap_vs_ablation_rank": float(
            np.corrcoef(np.argsort(np.argsort(shap_feat)), np.argsort(np.argsort(ablation)))[0, 1]
        ),
        "cmi_vs_ablation_rank": float(
            np.corrcoef(np.argsort(np.argsort(stage1_feat)), np.argsort(np.argsort(ablation)))[0, 1]
        ),
    }

    locality = {
        "local_cmi_x": float(stage1[:, 0].mean()),
        "global_cmi_x": float(g_cmi[0]),
        "local_cmi_u": float(stage1[:, 2].mean()),
        "local_slope_sign": sign_acc(stage2[:, 0], true_deriv[:, 0]),
        "global_slope_sign": float(np.mean(np.sign(g_coef[0]) == np.sign(true_deriv[:, 0]))),
        "global_slope": float(g_coef[0]),
        "global_unadj": g_unadj,
        "unadj_sign_vs_causal": sign_acc(unadj, true_causal[:, 0]),
        "adj_sign_vs_causal": sign_acc(stage2[:, 0], true_causal[:, 0]),
        "xonly_ice_sign_vs_causal": sign_acc(gnn_x_ice[:, 0], true_causal[:, 0]),
        "full_ice_sign_vs_causal": sign_acc(gnn_ice[:, 0], true_causal[:, 0]),
    }

    diag = {
        "stage1_x": float(stage1[:, 0].mean()),
        "stage1_z": float(stage1[:, 1].mean()),
        "stage1_u": float(stage1[:, 2].mean()),
        "gauss_x": float(stage1_gauss[:, 0].mean()),
        "gauss_z": float(stage1_gauss[:, 1].mean()),
        "gauss_u": float(stage1_gauss[:, 2].mean()),
        "abs_stage2_x": float(np.mean(np.abs(stage2[:, 0]))),
        "abs_deriv_x": float(np.mean(np.abs(true_deriv[:, 0]))),
        "mean_deriv_x": float(true_deriv[:, 0].mean()),
        "mean_stage2_x": float(stage2[:, 0].mean()),
        "mean_unadj_x": float(unadj.mean()),
        "mean_causal_x": float(true_causal[:, 0].mean()),
        "mean_shap_x": float(shap[:, 0].mean()),
        "mean_abs_shap_x": float(np.mean(np.abs(shap[:, 0]))),
        "mean_abs_ice_x": float(np.mean(np.abs(gnn_ice[:, 0]))),
        "mean_ice_x": float(gnn_ice[:, 0].mean()),
        "mean_xonly_ice_x": float(gnn_x_ice[:, 0].mean()),
        "mean_gcr_x": float(gcr_slope[:, 0].mean()),
        "mean_gcr_ice_x": float(gcr_ice[:, 0].mean()),
        "mean_refit_x": float(refit_slope[:, 0].mean()),
        "pred_mse_gnn": mse(gnn_pred, y),
        "pred_mse_gnn_xonly": mse(gnn_x_pred, y),
        "pred_mse_gcr": mse(gcr_pred, y),
        "corr_pred_y": float(np.corrcoef(gnn_pred, y)[0, 1]),
        "corr_xonly_y": float(np.corrcoef(gnn_x_pred, y)[0, 1]),
        "ablation_x": float(ablation[0]),
        "ablation_z": float(ablation[1]),
        "ablation_u": float(ablation[2]),
        "x_std": float(x[:, 0].std()),
        "mean_degree": float(adj.sum(1).mean()),
        "mean_window": float(np.mean([len(ix) for ix in neigh])),
        "n": int(len(y)),
        **subsets,
    }

    queries = {
        "separated": separated,
        "textbook": textbook,
        "one_head": one_head,
        "one_unadj": one_unadj,
        "one_shap": one_shap,
        "one_cmi": one_cmi,
        "one_ice": one_ice,
        "pooled": pooled,
    }
    multi_scores = {k: multi(v) for k, v in queries.items()}
    return {
        "seed": seed,
        "regime": regime,
        "diag": diag,
        "cross": cross,
        "locality": locality,
        "queries": queries,
        "multi": multi_scores,
        "feature_scores": {
            "stage1": stage1_feat.tolist(),
            "stage2": stage2_feat.tolist(),
            "shap": shap_feat.tolist(),
            "ice": ice_feat.tolist(),
            "refit": refit_feat.tolist(),
            "ablation": ablation.tolist(),
            "pooled": pooled_feat.tolist(),
        },
    }


def mean_std(vals):
    vals = np.asarray(vals, dtype=float)
    sd = float(vals.std(ddof=1) if len(vals) > 1 else 0.0)
    return {"mean": float(vals.mean()), "std": sd, "n": int(len(vals))}


def paired(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    sd = float(d.std(ddof=1) if len(d) > 1 else 0.0)
    t = float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 1e-12 else 0.0
    return {"mean": float(d.mean()), "std": sd, "t": t}


def summarize(rows):
    out = {}
    methods = ("separated", "textbook", "one_head", "one_unadj", "one_shap", "one_cmi", "one_ice", "pooled")
    for regime in REGIMES:
        block = [r for r in rows if r["regime"] == regime]
        summary = {"n_seeds": len(block)}
        for key in block[0]["diag"]:
            summary[key] = mean_std([r["diag"][key] for r in block])
        summary["cross"] = {k: mean_std([r["cross"][k] for r in block]) for k in block[0]["cross"]}
        summary["locality"] = {k: mean_std([r["locality"][k] for r in block]) for k in block[0]["locality"]}
        summary["multi"] = {k: mean_std([r["multi"][k] for r in block]) for k in methods}
        summary["queries"] = {}
        for method in methods:
            summary["queries"][method] = {
                q: mean_std([r["queries"][method][q] for r in block])
                for q in block[0]["queries"][method]
            }
        summary["paired_multi"] = {
            f"separated_minus_{name}": paired(
                [r["multi"]["separated"] for r in block],
                [r["multi"][name] for r in block],
            )
            for name in methods if name != "separated"
        }
        out[regime] = summary

    disagree = [r for r in rows if r["regime"] in ("ushape", "steep", "confound", "saturated")]
    out["disagree_pool"] = {
        "n": len(disagree),
        "multi": {k: mean_std([r["multi"][k] for r in disagree]) for k in methods},
        "paired_multi": {
            f"separated_minus_{name}": paired(
                [r["multi"]["separated"] for r in disagree],
                [r["multi"][name] for r in disagree],
            )
            for name in methods if name != "separated"
        },
        "queries": {
            method: {
                q: mean_std([r["queries"][method][q] for r in disagree])
                for q in disagree[0]["queries"][method]
            }
            for method in methods
        },
    }
    return out


def fmt(block):
    return f"{block['mean']:.3f} ± {block['std']:.3f}"


def write_summary(path, payload):
    lines = ["# Idea 30 retest summary", ""]
    lines.append(f"seeds: {payload['seeds']}")
    lines.append(f"seconds: {payload['seconds']:.1f}")
    lines.append(SEEDS_NOTE)
    lines.append("")
    pool = payload["summary"]["disagree_pool"]
    lines.append("## disagree pool (ushape, steep, confound, saturated)")
    lines.append("")
    for k, v in pool["multi"].items():
        lines.append(f"- multi {k}: {fmt(v)}")
    for k, v in pool["paired_multi"].items():
        lines.append(f"- {k}: {v['mean']:.3f} ± {v['std']:.3f}, t = {v['t']:.2f}")
    lines.append("")
    for method, qs in pool["queries"].items():
        bits = ", ".join(f"{q} {fmt(qs[q])}" for q in ("dep", "slope_sign", "causal_sign", "model_sign", "contrib"))
        lines.append(f"- {method}: {bits}")
    lines.append("")
    for regime in REGIMES:
        s = payload["summary"][regime]
        lines.append(f"## {regime}")
        lines.append("")
        for key in (
            "pred_mse_gnn", "pred_mse_gcr", "pred_mse_gnn_xonly", "corr_pred_y", "corr_xonly_y",
            "mean_degree", "stage1_x", "stage1_z", "stage1_u", "gauss_x", "gauss_z", "gauss_u",
            "abs_stage2_x", "abs_deriv_x",
            "mean_stage2_x", "mean_unadj_x", "mean_causal_x", "mean_abs_shap_x", "mean_abs_ice_x",
            "mean_ice_x", "mean_xonly_ice_x", "mean_gcr_x", "mean_gcr_ice_x", "mean_refit_x",
            "ablation_x", "ablation_z", "ablation_u",
            "ushape_near0_stage1", "ushape_near0_gauss", "ushape_near0_abs_deriv",
            "ushape_near0_abs_stage2", "ushape_near0_abs_shap",
            "sat_far_abs_ice", "sat_far_abs_shap", "sat_far_abs_deriv", "sat_near_abs_ice", "sat_near_abs_shap",
        ):
            lines.append(f"- {key}: {fmt(s[key])}")
        for key, val in s["cross"].items():
            lines.append(f"- {key}: {fmt(val)}")
        for key, val in s["locality"].items():
            lines.append(f"- {key}: {fmt(val)}")
        for k, v in s["multi"].items():
            lines.append(f"- multi {k}: {fmt(v)}")
        for k, v in s["paired_multi"].items():
            lines.append(f"- {k}: {v['mean']:.3f} ± {v['std']:.3f}, t = {v['t']:.2f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    rows = []
    for seed in range(args.seeds):
        for regime in REGIMES:
            row = run_one(seed, regime, epochs=args.epochs)
            rows.append(row)
            print(
                f"seed {seed} {regime}: "
                f"mse {row['diag']['pred_mse_gnn']:.3f} "
                f"s1x {row['diag']['stage1_x']:.3f} "
                f"b2x {row['diag']['mean_stage2_x']:.3f} "
                f"unadj {row['diag']['mean_unadj_x']:.3f} "
                f"sep {row['multi']['separated']:.3f} "
                f"head {row['multi']['one_head']:.3f} "
                f"shap {row['multi']['one_shap']:.3f} "
                f"pool {row['multi']['pooled']:.3f}",
                flush=True,
            )
    seconds = time.time() - t0
    payload = {
        "seeds": args.seeds,
        "epochs": args.epochs,
        "seconds": seconds,
        "summary": summarize(rows),
        "runs": rows,
    }
    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2))
    write_summary(out_dir / "summary.md", payload)
    print(f"wrote {out_dir} in {seconds:.1f}s")


if __name__ == "__main__":
    main()
