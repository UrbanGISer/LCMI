#!/usr/bin/env python3
"""Idea 44: transport of local linear-head response functions on a dynamic graph.

Non-spatial stochastic block model. No coordinates. The graph rewires, and two
local slope fields move one community along a ring. A separate in-place reaction
changes one community without travelling.

The test asks whether transporting those local heads beats
  (i) refitting local heads on the current snapshot,
  (ii) diffusing the heads,
  (iii) a dynamic graph model that reads raw history rather than a response field.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


C = 8
NPC = 32
N = C * NPC
T = 14
P_IN = 0.35
P_RING = 0.020
P_OTHER = 0.001
REWIRE = 0.25
NOISE = 0.40
LABEL_FRAC = 0.35
MIN_LABELED = 10
HEAD_RIDGE = 0.15

PAT1 = np.array([1.35, 0.70, -0.25, -1.20, -0.55, 0.15, 0.85, 1.25])
PAT2 = np.array([-0.90, -0.20, 0.60, 1.15, 0.40, -0.35, -1.05, 0.10])
PAT1 = PAT1 - PAT1.mean()
PAT2 = PAT2 - PAT2.mean()


def project_simplex(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1.0))[0][-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def sbm_prob(ci: int, cj: int) -> float:
    if ci == cj:
        return P_IN
    if (ci - cj) % C in (1, C - 1):
        return P_RING
    return P_OTHER


def make_graph(comm: np.ndarray, rng: np.random.Generator, prev: np.ndarray | None) -> np.ndarray:
    n = comm.size
    if prev is None:
        A = np.zeros((n, n), dtype=np.uint8)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < sbm_prob(int(comm[i]), int(comm[j])):
                    A[i, j] = A[j, i] = 1
        return A
    A = prev.copy()
    edges = np.transpose(np.triu(A, k=1).nonzero())
    n_drop = int(round(REWIRE * len(edges)))
    drop = rng.choice(len(edges), size=n_drop, replace=False)
    for k in drop:
        i, j = int(edges[k, 0]), int(edges[k, 1])
        A[i, j] = A[j, i] = 0
    added = 0
    tries = 0
    while added < n_drop and tries < 400000:
        tries += 1
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i == j or A[min(i, j), max(i, j)]:
            continue
        p = sbm_prob(int(comm[i]), int(comm[j]))
        if rng.random() < p / P_IN:
            a, b = (i, j) if i < j else (j, i)
            A[a, b] = A[b, a] = 1
            added += 1
    if added < n_drop:
        raise RuntimeError("graph rewiring failed to replace dropped edges")
    return A


def hop_reach(A: np.ndarray, hops: int) -> np.ndarray:
    n = A.shape[0]
    reach = np.eye(n, dtype=bool) | A.astype(bool)
    frontier = reach.copy()
    Ab = A.astype(bool)
    for _ in range(hops - 1):
        frontier = (frontier.astype(np.uint8) @ Ab.astype(np.uint8)) > 0
        reach |= frontier
    return reach


def row_stochastic(A: np.ndarray) -> np.ndarray:
    W = A.astype(float)
    d = W.sum(axis=1, keepdims=True)
    d[d == 0.0] = 1.0
    return W / d


def edge_jaccard(A: np.ndarray, B: np.ndarray) -> float:
    a = np.triu(A, 1).astype(bool)
    b = np.triu(B, 1).astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0


def local_heads(
    X: np.ndarray,
    y: np.ndarray,
    labeled: np.ndarray,
    reach1: np.ndarray,
    reach2: np.ndarray,
    ridge: float = HEAD_RIDGE,
) -> np.ndarray:
    n, p = X.shape
    beta = np.zeros((n, p + 1))
    idx_l = np.flatnonzero(labeled)
    if idx_l.size < p + 2:
        raise RuntimeError("not enough labels for a global fallback head")
    Xl = np.column_stack([np.ones(idx_l.size), X[idx_l]])
    eye = np.eye(p + 1)
    eye[0, 0] = 0.0
    glob = np.linalg.solve(Xl.T @ Xl + ridge * eye, Xl.T @ y[idx_l])
    for i in range(n):
        idx = np.flatnonzero(reach1[i] & labeled)
        if idx.size < MIN_LABELED:
            idx = np.flatnonzero(reach2[i] & labeled)
        if idx.size < p + 2:
            beta[i] = glob
            continue
        Xi = np.column_stack([np.ones(idx.size), X[idx]])
        beta[i] = np.linalg.solve(Xi.T @ Xi + ridge * eye, Xi.T @ y[idx])
    return beta


def shrink_heads(
    X: np.ndarray,
    y: np.ndarray,
    labeled: np.ndarray,
    reach1: np.ndarray,
    reach2: np.ndarray,
    prior: np.ndarray,
    ridge: float,
    prior_prec: float,
) -> np.ndarray:
    """Local ridge shrunk toward a transported prior."""
    n, p = X.shape
    beta = prior.copy()
    eye = np.eye(p + 1)
    eye[0, 0] = 0.0
    for i in range(n):
        idx = np.flatnonzero(reach1[i] & labeled)
        if idx.size < MIN_LABELED:
            idx = np.flatnonzero(reach2[i] & labeled)
        if idx.size < 1:
            continue
        Xi = np.column_stack([np.ones(idx.size), X[idx]])
        precision = Xi.T @ Xi + ridge * eye + prior_prec * np.eye(p + 1)
        beta[i] = np.linalg.solve(precision, Xi.T @ y[idx] + prior_prec * prior[i])
    return beta


def predict_y(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return beta[:, 0] + np.sum(beta[:, 1:] * X, axis=1)


def partial_cmi(y: np.ndarray, x: np.ndarray, z: np.ndarray) -> float:
    Z = np.column_stack([np.ones(y.size), z])
    coef_y, *_ = np.linalg.lstsq(Z, y, rcond=None)
    coef_x, *_ = np.linalg.lstsq(Z, x, rcond=None)
    ry = y - Z @ coef_y
    rx = x - Z @ coef_x
    if ry.std() < 1e-12 or rx.std() < 1e-12:
        return 0.0
    r = float(np.corrcoef(ry, rx)[0, 1])
    r = max(min(r, 0.999999), -0.999999)
    return float(-0.5 * np.log(1.0 - r * r))


def learn_transport(
    heads: np.ndarray,
    graphs: list[np.ndarray],
    t_end: int,
    ridge: float,
) -> np.ndarray:
    """Time-invariant row-stochastic transport, support on self and past neighbors.

    heads: (T, n, k). Uses transitions 1..t_end inclusive as targets.
    """
    n = heads.shape[1]
    P = np.zeros((n, n))
    # Precompute closed 2-hop balls. A one-community move is often outside 1-hop,
    # and the union of balls is too wide for an unconstrained fit, so each node
    # keeps the sources whose past heads best match its current heads.
    balls = []
    for t in range(0, t_end):
        balls.append(hop_reach(graphs[t], 2))
    top_k = 8
    for i in range(n):
        cand = {i}
        for ball in balls:
            cand.update(np.flatnonzero(ball[i]).tolist())
        cand_idx = np.array(sorted(cand), dtype=int)
        scores = np.zeros(cand_idx.size)
        target_traj = []
        for t in range(1, t_end + 1):
            target_traj.append(heads[t, i])
        target_traj = np.concatenate(target_traj)
        target_traj = target_traj - target_traj.mean()
        denom_t = np.linalg.norm(target_traj) + 1e-8
        for k, j in enumerate(cand_idx):
            src_traj = []
            for t in range(1, t_end + 1):
                src_traj.append(heads[t - 1, j])
            src_traj = np.concatenate(src_traj)
            src_traj = src_traj - src_traj.mean()
            scores[k] = float(src_traj @ target_traj) / ((np.linalg.norm(src_traj) + 1e-8) * denom_t)
        keep = np.argsort(scores)[-top_k:]
        chosen = cand_idx[keep]
        rows = []
        target = []
        for t in range(1, t_end + 1):
            for ch in range(heads.shape[2]):
                rows.append(heads[t - 1, chosen, ch])
                target.append(heads[t, i, ch])
        Phi = np.vstack(rows)
        z = np.asarray(target)
        gram = Phi.T @ Phi + ridge * np.eye(chosen.size)
        w = np.linalg.solve(gram, Phi.T @ z)
        P[i, chosen] = project_simplex(w)
    return P


def source_mass(P: np.ndarray, comm: np.ndarray) -> float:
    masses = []
    for i in range(comm.size):
        src = (int(comm[i]) - 1) % C
        masses.append(float(P[i, comm == src].sum()))
    return float(np.mean(masses))


def community_shift(heads_prev: np.ndarray, comm: np.ndarray) -> np.ndarray:
    out = np.zeros_like(heads_prev)
    for c in range(C):
        src = (c - 1) % C
        out[comm == c] = heads_prev[comm == src].mean(axis=0)
    return out


def paired_t(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    sd = diff.std(ddof=1)
    if sd < 1e-15:
        return 0.0
    return float(diff.mean() / (sd / np.sqrt(diff.size)))


class DynamicGNN:
    """One-layer message passing plus a GRU, slope readout. Trained with Adam."""

    def __init__(self, hidden: int, rng: np.random.Generator):
        self.hidden = hidden
        scale = 0.15
        # input: x1, x2, y, neighbor means of those three, scaled degree
        self.in_dim = 7
        h = hidden
        self.Wz = rng.normal(0, scale, (self.in_dim + h, h))
        self.Wr = rng.normal(0, scale, (self.in_dim + h, h))
        self.Wh = rng.normal(0, scale, (self.in_dim + h, h))
        self.Wo = rng.normal(0, scale, (h, 3))
        self.bo = np.zeros(3)
        self.params = ["Wz", "Wr", "Wh", "Wo", "bo"]

    def _sig(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

    def step(self, h, feat):
        zh = np.concatenate([feat, h], axis=1)
        z = self._sig(zh @ self.Wz)
        r = self._sig(zh @ self.Wr)
        cand_in = np.concatenate([feat, r * h], axis=1)
        h_tilde = np.tanh(cand_in @ self.Wh)
        return (1.0 - z) * h + z * h_tilde

    def slopes(self, h):
        return h @ self.Wo + self.bo

    def copy(self):
        other = DynamicGNN.__new__(DynamicGNN)
        other.hidden = self.hidden
        other.in_dim = self.in_dim
        other.params = self.params
        for name in self.params:
            setattr(other, name, getattr(self, name).copy())
        return other


def node_features(X_t, y_t, S, degree):
    raw = np.column_stack([X_t, y_t])
    neigh = S @ raw
    deg = (degree / max(float(degree.mean()), 1.0)).reshape(-1, 1)
    return np.column_stack([raw, neigh, deg])


def gru_forward(model, h, feat):
    zh = np.concatenate([feat, h], axis=1)
    z = model._sig(zh @ model.Wz)
    r = model._sig(zh @ model.Wr)
    rh = r * h
    cand_in = np.concatenate([feat, rh], axis=1)
    h_tilde = np.tanh(cand_in @ model.Wh)
    h_new = (1.0 - z) * h + z * h_tilde
    cache = (feat, h, z, r, h_tilde, cand_in, zh)
    return h_new, cache


def gru_backward(model, cache, dh_new):
    feat, h, z, r, h_tilde, cand_in, zh = cache
    # h_new = (1-z)*h + z*h_tilde
    dz = dh_new * (h_tilde - h)
    dh_tilde = dh_new * z
    dh = dh_new * (1.0 - z)
    # h_tilde = tanh(cand_in @ Wh)
    dtanh = dh_tilde * (1.0 - h_tilde ** 2)
    dWh = cand_in.T @ dtanh
    dcand = dtanh @ model.Wh.T
    dfeat = dcand[:, : feat.shape[1]]
    drh = dcand[:, feat.shape[1] :]
    dr = drh * h
    dh = dh + drh * r
    # z = sig(zh @ Wz), r = sig(zh @ Wr)
    dz_pre = dz * z * (1.0 - z)
    dr_pre = dr * r * (1.0 - r)
    dWz = zh.T @ dz_pre
    dWr = zh.T @ dr_pre
    dzh = dz_pre @ model.Wz.T + dr_pre @ model.Wr.T
    dfeat = dfeat + dzh[:, : feat.shape[1]]
    dh = dh + dzh[:, feat.shape[1] :]
    grads = {"Wz": dWz, "Wr": dWr, "Wh": dWh}
    return dh, grads


def train_dynamic_gnn(X, Y, graphs, t_train_end, rng, epochs=120, hidden=12, lr=0.02, val_targets=None):
    """Train on one-step forecasts up to t_train_end. Target time t uses X[t], not Y[t].

    If val_targets is set, the returned model is the checkpoint with the lowest
    forecast MSE on those targets. Training itself still stops at t_train_end.
    """
    model = DynamicGNN(hidden, rng)
    n = Y.shape[1]
    m = {k: np.zeros_like(getattr(model, k)) for k in model.params}
    v = {k: np.zeros_like(getattr(model, k)) for k in model.params}
    Ss = [row_stochastic(G.astype(float) + np.eye(n)) for G in graphs]
    degrees = [G.sum(axis=1).astype(float) for G in graphs]
    best = model.copy()
    best_loss = np.inf
    weight_decay = 1e-4

    def forecast_mse(targets):
        scores = []
        for t in targets:
            pred = gnn_forecast(model, X, Y, graphs, t_hist_end=t - 1)
            scores.append(float(np.mean((pred - Y[t]) ** 2)))
        return float(np.mean(scores))

    for epoch in range(epochs):
        h = np.zeros((n, hidden))
        caches = []
        loss = 0.0
        for t in range(0, t_train_end):
            feat = node_features(X[t], Y[t], Ss[t], degrees[t])
            h, cache = gru_forward(model, h, feat)
            slopes = model.slopes(h)
            yhat = slopes[:, 0] + slopes[:, 1] * X[t + 1, :, 0] + slopes[:, 2] * X[t + 1, :, 1]
            err = yhat - Y[t + 1]
            loss += float(np.mean(err * err))
            caches.append((cache, h, err, t))
        loss /= max(t_train_end, 1)
        score = forecast_mse(val_targets) if val_targets else loss
        if score < best_loss:
            best_loss = score
            best = model.copy()

        grads = {k: np.zeros_like(getattr(model, k)) for k in model.params}
        dh_next = np.zeros_like(h)
        scale = 2.0 / (n * max(t_train_end, 1))
        for cache, h_t, err, t in reversed(caches):
            # yhat error into slopes
            dsl = np.column_stack([
                err,
                err * X[t + 1, :, 0],
                err * X[t + 1, :, 1],
            ]) * scale
            grads["Wo"] += h_t.T @ dsl
            grads["bo"] += dsl.sum(axis=0)
            dh = dsl @ model.Wo.T + dh_next
            dh_prev, gpart = gru_backward(model, cache, dh)
            for k, g in gpart.items():
                grads[k] += g
            dh_next = dh_prev

        step = epoch + 1
        for k in model.params:
            g = grads[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * (g * g)
            mhat = m[k] / (1.0 - 0.9 ** step)
            vhat = v[k] / (1.0 - 0.999 ** step)
            updated = getattr(model, k) - lr * mhat / (np.sqrt(vhat) + 1e-8)
            if k != "bo":
                updated = updated - lr * weight_decay * getattr(model, k)
            setattr(model, k, updated)
    return best, best_loss


def gnn_forecast(model, X, Y, graphs, t_hist_end):
    """Roll history through t_hist_end inclusive, predict Y[t_hist_end+1]."""
    n = Y.shape[1]
    h = np.zeros((n, model.hidden))
    for t in range(0, t_hist_end + 1):
        S = row_stochastic(graphs[t].astype(float) + np.eye(n))
        degree = graphs[t].sum(axis=1).astype(float)
        feat = node_features(X[t], Y[t], S, degree)
        h, _ = gru_forward(model, h, feat)
    slopes = model.slopes(h)
    t = t_hist_end + 1
    return slopes[:, 0] + slopes[:, 1] * X[t, :, 0] + slopes[:, 2] * X[t, :, 1]


def head_diffusion_forecast(heads, graphs, t_target):
    """Dynamic baseline that sees local heads but only mixes a node with its neighbors."""
    n = heads.shape[1]
    rows = []
    targets = []
    for t in range(1, t_target):
        S = row_stochastic(graphs[t - 1].astype(float) + np.eye(n))
        H = heads[t - 1]
        rows.append(np.column_stack([np.ones(n), H, S @ H]))
        targets.append(heads[t])
    Phi = np.vstack(rows)
    Z = np.vstack(targets)
    W = np.linalg.solve(Phi.T @ Phi + 1.0 * np.eye(Phi.shape[1]), Phi.T @ Z)
    S = row_stochastic(graphs[t_target - 1].astype(float) + np.eye(n))
    H = heads[t_target - 1]
    feat = np.column_stack([np.ones(n), H, S @ H])
    return feat @ W


def history_ridge_forecast(X, Y, graphs, t_target, t_fit_end):
    """Dynamic baseline: next y is linear in current x, coefficients linear in diffused history."""
    n = Y.shape[1]
    rows = []
    targets = []
    for t in range(2, t_fit_end + 1):
        feat = history_design(X, Y, graphs, t)
        rows.append(feat)
        targets.append(Y[t])
    Phi = np.vstack(rows)
    z = np.concatenate(targets)
    ridge = 1.0
    w = np.linalg.solve(Phi.T @ Phi + ridge * np.eye(Phi.shape[1]), Phi.T @ z)
    return history_design(X, Y, graphs, t_target) @ w


def history_design(X, Y, graphs, t):
    """Design for predicting Y[t] from X[t] and history up to t-1. No Y[t]."""
    n = Y.shape[1]
    S = row_stochastic(graphs[t - 1].astype(float) + np.eye(n))
    y1 = Y[t - 1]
    y2 = Y[t - 2]
    x = X[t]
    # slope proxies from the previous snapshot, diffused and raw
    proxy1 = y1 * X[t - 1, :, 0]
    proxy2 = y1 * X[t - 1, :, 1]
    cols = [
        np.ones(n),
        x[:, 0],
        x[:, 1],
        S @ y1,
        S @ proxy1,
        S @ proxy2,
        y1,
        y2,
        (S @ proxy1) * x[:, 0],
        (S @ proxy2) * x[:, 1],
        proxy1 * x[:, 0],
        proxy2 * x[:, 1],
        (S @ y1) * x[:, 0],
        (S @ y1) * x[:, 1],
    ]
    return np.column_stack(cols)


def simulate(seed: int, move: bool, change_graph: bool):
    rng = np.random.default_rng(seed)
    comm = np.repeat(np.arange(C), NPC)
    graphs = []
    A = make_graph(comm, rng, None)
    graphs.append(A)
    for t in range(1, T):
        if change_graph:
            A = make_graph(comm, rng, A)
        else:
            A = graphs[0]
        graphs.append(A)

    beta = np.zeros((T, N, 3))
    for t in range(T):
        shift = (t % C) if move else 0
        b1 = PAT1[(comm - shift) % C].copy()
        b2 = PAT2[(comm - shift) % C].copy()
        react = 0.55 * np.sin(2.0 * np.pi * t / 4.0)
        b1 = b1 + react * (comm == 0)
        beta[t, :, 0] = 0.15 * np.sin(2.0 * np.pi * t / 6.0)
        beta[t, :, 1] = b1 + rng.normal(0.0, 0.04, N)
        beta[t, :, 2] = b2 + rng.normal(0.0, 0.04, N)

    X = rng.normal(size=(T, N, 2))
    Y = (
        beta[:, :, 0]
        + beta[:, :, 1] * X[:, :, 0]
        + beta[:, :, 2] * X[:, :, 1]
        + rng.normal(0.0, NOISE, size=(T, N))
    )
    labeled = rng.random((T, N)) < LABEL_FRAC
    # keep every snapshot estimable
    for t in range(T):
        if labeled[t].sum() < 20:
            labeled[t, rng.choice(N, size=20, replace=False)] = True
    return {
        "comm": comm,
        "graphs": graphs,
        "beta": beta,
        "X": X,
        "Y": Y,
        "labeled": labeled,
        "rng_seed": seed,
    }


def fit_all_heads(data, sparse: bool):
    X, Y, graphs, labeled = data["X"], data["Y"], data["graphs"], data["labeled"]
    heads = []
    reaches = []
    for t in range(T):
        r1 = hop_reach(graphs[t], 1)
        r2 = hop_reach(graphs[t], 2)
        mask = labeled[t] if sparse else np.ones(N, dtype=bool)
        heads.append(local_heads(X[t], Y[t], mask, r1, r2))
        reaches.append((r1, r2))
    return np.stack(heads), reaches


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def run_seed(seed: int, move: bool = True, change_graph: bool = True, train_gnn: bool = True) -> dict:
    data = simulate(seed, move=move, change_graph=change_graph)
    comm = data["comm"]
    graphs = data["graphs"]
    X, Y, beta, labeled = data["X"], data["Y"], data["beta"], data["labeled"]

    degrees = [float(G.sum() / N) for G in graphs]
    jacc = [edge_jaccard(graphs[t - 1], graphs[t]) for t in range(1, T)]
    r1 = hop_reach(graphs[0], 1)
    purity = float(np.mean([np.mean(comm[r1[i]] == comm[i]) for i in range(N)]))

    dense_heads, reaches = fit_all_heads(data, sparse=False)
    sparse_heads, _ = fit_all_heads(data, sparse=True)

    # locality check at a middle snapshot, dense labels
    t_mid = 6
    global_cmi = partial_cmi(Y[t_mid], X[t_mid, :, 0], X[t_mid, :, 1])
    local_cmis = []
    for i in range(N):
        idx = np.flatnonzero(reaches[t_mid][0][i])
        local_cmis.append(partial_cmi(Y[t_mid, idx], X[t_mid, idx, 0], X[t_mid, idx, 1]))
    local_cmi = float(np.mean(local_cmis))

    # validation transitions: targets t=4,5,6 ; test targets t=8..T-1
    # transport learned on transitions whose targets are <= 6
    val_targets = [4, 5, 6]
    test_targets = list(range(8, T))

    P = learn_transport(dense_heads, graphs, t_end=6, ridge=1.5)
    P_sparse = learn_transport(sparse_heads, graphs, t_end=6, ridge=1.5)

    def diffuse(heads_prev, graph, alpha):
        S = row_stochastic(graph.astype(float) + np.eye(N))
        return (1.0 - alpha) * heads_prev + alpha * (S @ heads_prev)

    # choose diffusion strength and reaction mix on validation forecast MSE
    best_alpha, best_alpha_mse = 0.0, np.inf
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        scores = []
        for t in val_targets:
            b = diffuse(dense_heads[t - 1], graphs[t], alpha)
            scores.append(mse(predict_y(b, X[t]), Y[t]))
        m = float(np.mean(scores))
        if m < best_alpha_mse:
            best_alpha, best_alpha_mse = alpha, m

    best_rho, best_rho_mse = 0.0, np.inf
    for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
        scores = []
        for t in val_targets:
            transported = P @ dense_heads[t - 1]
            innov = dense_heads[t - 1] - P @ dense_heads[t - 2]
            b = transported + rho * innov
            scores.append(mse(predict_y(b, X[t]), Y[t]))
        m = float(np.mean(scores))
        if m < best_rho_mse:
            best_rho, best_rho_mse = rho, m

    # sparse update prior precision, validation on unlabeled current-time prediction
    best_prec, best_prec_mse = 0.0, np.inf
    for prec in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        scores = []
        for t in val_targets:
            prior = P_sparse @ sparse_heads[t - 1]
            if prec == 0.0:
                b = sparse_heads[t]
            else:
                r1, r2 = reaches[t]
                b = shrink_heads(X[t], Y[t], labeled[t], r1, r2, prior, HEAD_RIDGE, prec)
            mask = ~labeled[t]
            scores.append(mse(predict_y(b, X[t])[mask], Y[t][mask]))
        m = float(np.mean(scores))
        if m < best_prec_mse:
            best_prec, best_prec_mse = prec, m

    best_prec_d, best_prec_d_mse = 0.0, np.inf
    for prec in (0.5, 1.0, 2.0, 4.0, 8.0):
        scores = []
        for t in val_targets:
            prior = diffuse(sparse_heads[t - 1], graphs[t], best_alpha if best_alpha > 0 else 0.5)
            r1, r2 = reaches[t]
            b = shrink_heads(X[t], Y[t], labeled[t], r1, r2, prior, HEAD_RIDGE, prec)
            mask = ~labeled[t]
            scores.append(mse(predict_y(b, X[t])[mask], Y[t][mask]))
        m = float(np.mean(scores))
        if m < best_prec_d_mse:
            best_prec_d, best_prec_d_mse = prec, m

    gnn_model = None
    if train_gnn:
        gnn_model, _ = train_dynamic_gnn(
            X,
            Y,
            graphs,
            t_train_end=6,
            rng=np.random.default_rng(seed + 1000),
            epochs=150,
            val_targets=None,
        )

    forecast = {k: [] for k in [
        "persist", "refit_next_illegal", "diffusion", "transport", "transport_reaction",
        "oracle_shift", "history_ridge", "head_diffusion", "dynamic_gnn", "true_beta",
    ]}
    slope_rmse = {k: [] for k in ["persist", "diffusion", "transport", "transport_reaction", "oracle_shift"]}
    reaction_slope = {k: [] for k in ["persist", "transport", "transport_reaction", "oracle_shift"]}

    source_masses = []
    for t in test_targets:
        # Relearn transport from every transition observed before the forecast origin.
        P_t = learn_transport(dense_heads, graphs, t_end=t - 1, ridge=1.5)
        source_masses.append(source_mass(P_t, comm))
        yhat = {
            "persist": predict_y(dense_heads[t - 1], X[t]),
            "diffusion": predict_y(diffuse(dense_heads[t - 1], graphs[t], best_alpha), X[t]),
            "transport": predict_y(P_t @ dense_heads[t - 1], X[t]),
            "transport_reaction": predict_y(
                P_t @ dense_heads[t - 1] + best_rho * (dense_heads[t - 1] - P_t @ dense_heads[t - 2]),
                X[t],
            ),
            "oracle_shift": predict_y(community_shift(dense_heads[t - 1], comm), X[t]),
            "history_ridge": history_ridge_forecast(X, Y, graphs, t, t_fit_end=t - 1),
            "head_diffusion": predict_y(head_diffusion_forecast(dense_heads, graphs, t), X[t]),
            "true_beta": predict_y(beta[t], X[t]),
        }
        if gnn_model is not None:
            yhat["dynamic_gnn"] = gnn_forecast(gnn_model, X, Y, graphs, t_hist_end=t - 1)
        for k, pred in yhat.items():
            forecast[k].append(mse(pred, Y[t]))

        fields = {
            "persist": dense_heads[t - 1],
            "diffusion": diffuse(dense_heads[t - 1], graphs[t], best_alpha),
            "transport": P_t @ dense_heads[t - 1],
            "transport_reaction": P_t @ dense_heads[t - 1]
            + best_rho * (dense_heads[t - 1] - P_t @ dense_heads[t - 2]),
            "oracle_shift": community_shift(dense_heads[t - 1], comm),
        }
        sel = comm == 0
        for k, field in fields.items():
            slope_rmse[k].append(float(np.sqrt(np.mean((field[:, 1:] - beta[t, :, 1:]) ** 2))))
            if k in reaction_slope:
                reaction_slope[k].append(float(np.sqrt(np.mean((field[sel, 1] - beta[t, sel, 1]) ** 2))))

    # sparse same-time reconstruction: refit sees current labels
    sparse_eval = {k: [] for k in ["refit", "transport_update", "diffusion_update", "transport_only"]}
    sparse_slope = {k: [] for k in ["refit", "transport_update", "diffusion_update"]}
    for t in test_targets:
        mask = ~labeled[t]
        r1, r2 = reaches[t]
        P_sparse_t = learn_transport(sparse_heads, graphs, t_end=t - 1, ridge=1.5)
        prior_t = P_sparse_t @ sparse_heads[t - 1]
        prior_d = diffuse(sparse_heads[t - 1], graphs[t], best_alpha if best_alpha > 0 else 0.5)
        updated_t = shrink_heads(X[t], Y[t], labeled[t], r1, r2, prior_t, HEAD_RIDGE, best_prec if best_prec > 0 else 2.0)
        updated_d = shrink_heads(X[t], Y[t], labeled[t], r1, r2, prior_d, HEAD_RIDGE, best_prec_d)
        preds = {
            "refit": predict_y(sparse_heads[t], X[t]),
            "transport_only": predict_y(prior_t, X[t]),
            "transport_update": predict_y(updated_t, X[t]),
            "diffusion_update": predict_y(updated_d, X[t]),
        }
        fields = {
            "refit": sparse_heads[t],
            "transport_update": updated_t,
            "diffusion_update": updated_d,
        }
        for k, pred in preds.items():
            sparse_eval[k].append(mse(pred[mask], Y[t][mask]))
        for k, field in fields.items():
            sparse_slope[k].append(float(np.sqrt(np.mean((field[:, 1:] - beta[t, :, 1:]) ** 2))))

    def mean_map(d):
        return {k: float(np.mean(v)) for k, v in d.items() if len(v)}

    return {
        "seed": seed,
        "move": move,
        "change_graph": change_graph,
        "mean_degree": float(np.mean(degrees)),
        "edge_jaccard": float(np.mean(jacc)),
        "hop1_purity": purity,
        "global_cmi": global_cmi,
        "local_cmi": local_cmi,
        "dense_slope_rmse": float(np.sqrt(np.mean((dense_heads[:, :, 1:] - beta[:, :, 1:]) ** 2))),
        "source_mass": float(np.mean(source_masses)),
        "self_mass": float(np.mean(np.diag(P))),
        "alpha": best_alpha,
        "rho": best_rho,
        "prior_prec": best_prec,
        "forecast": mean_map(forecast),
        "slope_rmse": mean_map(slope_rmse),
        "reaction_slope_rmse": mean_map(reaction_slope),
        "sparse_mse": mean_map(sparse_eval),
        "sparse_slope_rmse": mean_map(sparse_slope),
        "label_frac": float(labeled.mean()),
    }


def summarize(runs: list[dict], key_path: tuple[str, str]) -> dict:
    vals = np.array([r[key_path[0]][key_path[1]] for r in runs], dtype=float)
    return {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)), "values": vals.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--skip-gnn", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)

    main_runs = []
    for seed in range(args.seeds):
        print(f"main seed {seed}", flush=True)
        main_runs.append(run_seed(seed, move=True, change_graph=True, train_gnn=not args.skip_gnn))

    control_runs = []
    for seed in range(args.seeds):
        print(f"stationary seed {seed}", flush=True)
        control_runs.append(run_seed(seed, move=False, change_graph=True, train_gnn=False))

    elapsed = time.time() - t0

    def collect(runs, block, methods):
        table = {}
        for m in methods:
            if m not in runs[0][block]:
                continue
            table[m] = summarize(runs, (block, m))
        return table

    forecast_methods = [
        "persist", "diffusion", "transport", "transport_reaction", "oracle_shift",
        "history_ridge", "head_diffusion", "dynamic_gnn", "true_beta",
    ]
    sparse_methods = ["refit", "transport_update", "diffusion_update", "transport_only"]

    report = {
        "seeds": args.seeds,
        "n": N,
        "T": T,
        "seconds": elapsed,
        "main": {
            "forecast_mse": collect(main_runs, "forecast", forecast_methods),
            "forecast_slope_rmse": collect(main_runs, "slope_rmse", ["persist", "diffusion", "transport", "transport_reaction", "oracle_shift"]),
            "reaction_slope_rmse": collect(main_runs, "reaction_slope_rmse", ["persist", "transport", "transport_reaction", "oracle_shift"]),
            "sparse_mse": collect(main_runs, "sparse_mse", sparse_methods),
            "sparse_slope_rmse": collect(main_runs, "sparse_slope_rmse", ["refit", "transport_update", "diffusion_update"]),
            "diagnostics": {
                "mean_degree": float(np.mean([r["mean_degree"] for r in main_runs])),
                "edge_jaccard": float(np.mean([r["edge_jaccard"] for r in main_runs])),
                "hop1_purity": float(np.mean([r["hop1_purity"] for r in main_runs])),
                "global_cmi": float(np.mean([r["global_cmi"] for r in main_runs])),
                "local_cmi": float(np.mean([r["local_cmi"] for r in main_runs])),
                "dense_slope_rmse": float(np.mean([r["dense_slope_rmse"] for r in main_runs])),
                "source_mass": float(np.mean([r["source_mass"] for r in main_runs])),
                "self_mass": float(np.mean([r["self_mass"] for r in main_runs])),
                "label_frac": float(np.mean([r["label_frac"] for r in main_runs])),
            },
        },
        "stationary_graph_changes": {
            "forecast_mse": collect(control_runs, "forecast", ["persist", "diffusion", "transport", "oracle_shift", "history_ridge", "head_diffusion"]),
            "sparse_mse": collect(control_runs, "sparse_mse", sparse_methods),
            "source_mass": float(np.mean([r["source_mass"] for r in control_runs])),
        },
        "paired": {},
    }

    def add_pair(name, runs, block, a, b):
        da = np.array([r[block][a] for r in runs])
        db = np.array([r[block][b] for r in runs])
        diff = da - db
        report["paired"][name] = {
            "mean_diff": float(diff.mean()),
            "t": paired_t(diff),
            "a": a,
            "b": b,
        }

    add_pair("forecast_transport_minus_persist", main_runs, "forecast", "transport", "persist")
    add_pair("forecast_transport_minus_diffusion", main_runs, "forecast", "transport", "diffusion")
    add_pair("forecast_transport_minus_history", main_runs, "forecast", "transport", "history_ridge")
    add_pair("forecast_transport_minus_head_diffusion", main_runs, "forecast", "transport", "head_diffusion")
    if "dynamic_gnn" in main_runs[0]["forecast"]:
        add_pair("forecast_transport_minus_gnn", main_runs, "forecast", "transport", "dynamic_gnn")
    add_pair("forecast_reaction_minus_transport", main_runs, "forecast", "transport_reaction", "transport")
    add_pair("sparse_update_minus_refit", main_runs, "sparse_mse", "transport_update", "refit")
    add_pair("sparse_diffusion_update_minus_refit", main_runs, "sparse_mse", "diffusion_update", "refit")
    add_pair("stationary_transport_minus_persist", control_runs, "forecast", "transport", "persist")
    add_pair("stationary_sparse_update_minus_refit", control_runs, "sparse_mse", "transport_update", "refit")

    (out_dir / "runs.json").write_text(json.dumps({"main": main_runs, "stationary": control_runs, "report": report}, indent=2))

    lines = []
    lines.append(f"seeds={args.seeds} n={N} T={T} seconds={elapsed:.1f}")
    diag = report["main"]["diagnostics"]
    lines.append(
        "degree={mean_degree:.2f} jaccard={edge_jaccard:.3f} purity={hop1_purity:.3f} "
        "local_cmi={local_cmi:.3f} global_cmi={global_cmi:.3f} source_mass={source_mass:.3f} "
        "self_mass={self_mass:.3f} label_frac={label_frac:.3f}".format(**diag)
    )
    lines.append("FORECAST MSE")
    for m, stats in report["main"]["forecast_mse"].items():
        lines.append(f"  {m}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    lines.append("FORECAST SLOPE RMSE")
    for m, stats in report["main"]["forecast_slope_rmse"].items():
        lines.append(f"  {m}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    lines.append("SPARSE MSE")
    for m, stats in report["main"]["sparse_mse"].items():
        lines.append(f"  {m}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    lines.append("STATIONARY FORECAST")
    for m, stats in report["stationary_graph_changes"]["forecast_mse"].items():
        lines.append(f"  {m}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    lines.append("STATIONARY SPARSE MSE")
    for m, stats in report["stationary_graph_changes"]["sparse_mse"].items():
        lines.append(f"  {m}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    lines.append("PAIRED")
    for k, v in report["paired"].items():
        lines.append(f"  {k}: diff={v['mean_diff']:.4f} t={v['t']:.2f}")
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
