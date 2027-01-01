#!/usr/bin/env python3
"""Idea #64 follow-up: local-head pooling versus clustered regression.

Pretraining is out of scope. The previous #64 run already showed that
mechanism-aware graph pretraining does not beat ordinary pretraining.
What remained was the prediction step: estimate a signed local linear
head, pool labels whose heads match, then predict yhat = x · beta.

This script asks whether that pooling step is a new method, or already
clustered regression / mixture of regressions. The graph is a stochastic
block model with no coordinates. Locality is the community block, or the
1-hop neighborhood. Geography is not used.

Comparisons, all reporting test MSE:
  - local-head pooling (community heads, then node 1-hop heads)
  - community-level and node-level clustered regression
  - mixture of regressions, with graph assignment and with mixture-mean
  - a direct local head (community ridge and 1-hop ridge)
  - oracle pooling by the true mechanism

Regimes: mechanisms aligned with communities, and mechanisms drawn
independently of the graph. Label budgets: 6, 3, and 2 training labels
per community.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


N_COMM = 8
COMM_SIZE = 40
N = N_COMM * COMM_SIZE
N_MECH = 4
DRIVER_DIM = 4
CONTEXT_DIM = 3
NOISE = 0.45
P_IN = 0.28
P_OUT = 0.012
HEAD_RIDGE = 1.0
POOL_RIDGE = 1e-2
GLOBAL_RIDGE = 1e-3
VAL_PER_COMM = 2
SIGMA2_FLOOR = 0.05
N_RESTARTS = 16

MECHANISMS = np.array(
    [
        [1.45, 1.15, 0.0, 0.0],
        [-1.45, -1.15, 0.0, 0.0],
        [0.0, 0.0, 1.35, -1.25],
        [0.0, 0.0, -1.35, 1.25],
    ],
    dtype=np.float64,
)


def stochastic_block_graph(rng: np.random.Generator, comm: np.ndarray) -> np.ndarray:
    A = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            p = P_IN if comm[i] == comm[j] else P_OUT
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    for i in range(N):
        if A[i].sum() < 1:
            mates = np.flatnonzero(comm == comm[i])
            mates = mates[mates != i]
            j = int(rng.choice(mates))
            A[i, j] = A[j, i] = 1.0
    return A


def make_graph(rng: np.random.Generator, aligned: bool) -> dict:
    comm = np.repeat(np.arange(N_COMM), COMM_SIZE)
    rng.shuffle(comm)
    A = stochastic_block_graph(rng, comm)
    if aligned:
        mech_of_comm = np.repeat(np.arange(N_MECH), N_COMM // N_MECH)
        rng.shuffle(mech_of_comm)
        mech = mech_of_comm[comm]
    else:
        mech_of_comm = np.full(N_COMM, -1, dtype=np.int64)
        mech = rng.integers(0, N_MECH, size=N)

    drivers = rng.normal(size=(N, DRIVER_DIM))
    context_mean = rng.normal(scale=1.6, size=(N_COMM, CONTEXT_DIM))
    context = context_mean[comm] + rng.normal(scale=0.35, size=(N, CONTEXT_DIM))
    y = np.sum(drivers * MECHANISMS[mech], axis=1) + rng.normal(scale=NOISE, size=N)
    return {
        "A": A,
        "comm": comm,
        "mech": mech.astype(np.int64),
        "mech_of_comm": mech_of_comm,
        "drivers": drivers.astype(np.float64),
        "context": context.astype(np.float64),
        "y": y.astype(np.float64),
        "aligned": aligned,
    }


def split_labels(
    graph: dict, rng: np.random.Generator, labels_per_comm: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = np.zeros(N, dtype=bool)
    val = np.zeros(N, dtype=bool)
    n_val = VAL_PER_COMM if labels_per_comm >= 3 else 1
    for c in range(N_COMM):
        idx = np.flatnonzero(graph["comm"] == c)
        rng.shuffle(idx)
        train[idx[:labels_per_comm]] = True
        val[idx[labels_per_comm : labels_per_comm + n_val]] = True
    test = ~(train | val)
    return train, val, test


def ridge_beta(drivers: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    if drivers.shape[0] == 0:
        return np.zeros(DRIVER_DIM, dtype=np.float64)
    xtx = drivers.T @ drivers + ridge * np.eye(DRIVER_DIM)
    xty = drivers.T @ y
    return np.linalg.solve(xtx, xty)


def mse(pred: np.ndarray, y: np.ndarray, test: np.ndarray) -> float:
    return float(np.mean((pred[test] - y[test]) ** 2))


def predict_from_node_beta(drivers: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.sum(drivers * beta, axis=1)


def community_heads(graph: dict, observed: np.ndarray, ridge: float = HEAD_RIDGE) -> np.ndarray:
    heads = np.zeros((N_COMM, DRIVER_DIM), dtype=np.float64)
    global_beta = ridge_beta(graph["drivers"][observed], graph["y"][observed], GLOBAL_RIDGE)
    for c in range(N_COMM):
        idx = np.flatnonzero((graph["comm"] == c) & observed)
        if idx.size >= 1:
            heads[c] = ridge_beta(graph["drivers"][idx], graph["y"][idx], ridge)
        else:
            heads[c] = global_beta
    return heads


def node_local_heads(graph: dict, observed: np.ndarray, ridge: float = HEAD_RIDGE) -> np.ndarray:
    """Signed ridge on labeled nodes in the 1-hop neighborhood, including self."""
    A = graph["A"]
    drivers = graph["drivers"]
    y = graph["y"]
    heads = np.zeros((N, DRIVER_DIM), dtype=np.float64)
    global_beta = ridge_beta(drivers[observed], y[observed], GLOBAL_RIDGE)
    for i in range(N):
        nbr = np.flatnonzero(A[i] > 0)
        idx = np.concatenate([[i], nbr])
        idx = idx[observed[idx]]
        if idx.size >= 1:
            heads[i] = ridge_beta(drivers[idx], y[idx], ridge)
        else:
            heads[i] = global_beta
    return heads


def cluster_rows(heads: np.ndarray, k: int, seed: int) -> np.ndarray:
    km = KMeans(n_clusters=k, n_init=8, random_state=seed)
    return km.fit_predict(heads)


def neighbor_purity(graph: dict) -> float:
    same = []
    A = graph["A"]
    mech = graph["mech"]
    for i in range(N):
        nbr = np.flatnonzero(A[i] > 0)
        if nbr.size:
            same.append(float(np.mean(mech[nbr] == mech[i])))
    return float(np.mean(same))


def predict_global_ridge(graph: dict, train: np.ndarray) -> np.ndarray:
    beta = ridge_beta(graph["drivers"][train], graph["y"][train], GLOBAL_RIDGE)
    return graph["drivers"] @ beta


def predict_community_ridge(graph: dict, train: np.ndarray) -> np.ndarray:
    heads = community_heads(graph, train, ridge=HEAD_RIDGE)
    return predict_from_node_beta(graph["drivers"], heads[graph["comm"]])


def predict_direct_local_head(graph: dict, train: np.ndarray) -> np.ndarray:
    heads = node_local_heads(graph, train, ridge=HEAD_RIDGE)
    return predict_from_node_beta(graph["drivers"], heads)


def pool_by_labels(
    graph: dict, train: np.ndarray, unit_labels: np.ndarray, unit_of_node: np.ndarray
) -> np.ndarray:
    """Pool training labels that share a cluster id, refit, broadcast to nodes."""
    k = int(unit_labels.max()) + 1 if unit_labels.size else N_MECH
    node_beta = np.zeros((N, DRIVER_DIM), dtype=np.float64)
    global_beta = ridge_beta(graph["drivers"][train], graph["y"][train], GLOBAL_RIDGE)
    for lab in range(k):
        units = np.flatnonzero(unit_labels == lab)
        idx = np.flatnonzero(train & np.isin(unit_of_node, units))
        beta = (
            ridge_beta(graph["drivers"][idx], graph["y"][idx], POOL_RIDGE)
            if idx.size
            else global_beta
        )
        node_beta[np.isin(unit_of_node, units)] = beta
    return predict_from_node_beta(graph["drivers"], node_beta)


def predict_local_head_pool(graph: dict, train: np.ndarray, seed: int) -> np.ndarray:
    """Previous #64 step: cluster community local heads, pool matching communities."""
    heads = community_heads(graph, train, ridge=HEAD_RIDGE)
    labels = cluster_rows(heads, N_MECH, seed)
    return pool_by_labels(graph, train, labels, graph["comm"])


def predict_unsigned_head_pool(graph: dict, train: np.ndarray, seed: int) -> np.ndarray:
    """Pool by |beta|. Sign flips collapse, so opposite mechanisms can merge."""
    heads = np.abs(community_heads(graph, train, ridge=HEAD_RIDGE))
    labels = cluster_rows(heads, N_MECH, seed)
    return pool_by_labels(graph, train, labels, graph["comm"])


def predict_node_head_pool(graph: dict, train: np.ndarray, seed: int) -> np.ndarray:
    """Cluster 1-hop local heads, pool labeled nodes in the same cluster."""
    heads = node_local_heads(graph, train, ridge=HEAD_RIDGE)
    labels = cluster_rows(heads, N_MECH, seed)
    return pool_by_labels(graph, train, labels, np.arange(N))


def predict_oracle_pool(graph: dict, train: np.ndarray) -> np.ndarray:
    node_beta = np.zeros((N, DRIVER_DIM), dtype=np.float64)
    for m in range(N_MECH):
        idx = np.flatnonzero(train & (graph["mech"] == m))
        beta = ridge_beta(graph["drivers"][idx], graph["y"][idx], POOL_RIDGE)
        node_beta[graph["mech"] == m] = beta
    return predict_from_node_beta(graph["drivers"], node_beta)


def _ensure_nonempty(assign: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    assign = assign.copy()
    n = assign.size
    for lab in range(k):
        if not np.any(assign == lab):
            assign[int(rng.integers(0, n))] = lab
    return assign


def _init_beta_from_subsets(
    X: np.ndarray, y: np.ndarray, k: int, rng: np.random.Generator, ridge: float
) -> np.ndarray:
    """Start each component from a random labeled subset large enough for ridge."""
    n = X.shape[0]
    take = min(n, max(DRIVER_DIM + 1, n // k))
    beta = np.zeros((k, DRIVER_DIM), dtype=np.float64)
    for lab in range(k):
        idx = rng.choice(n, size=take, replace=False)
        beta[lab] = ridge_beta(X[idx], y[idx], ridge)
        beta[lab] = beta[lab] + rng.normal(scale=0.05, size=DRIVER_DIM)
    return beta


def _init_beta_ransac(
    X: np.ndarray, y: np.ndarray, k: int, rng: np.random.Generator, ridge: float
) -> np.ndarray:
    """Pick diverse small-sample regressions with low trimmed residual."""
    n = X.shape[0]
    take = min(n, DRIVER_DIM + 1)
    hyps: list[tuple[float, np.ndarray]] = []
    for _ in range(80):
        idx = rng.choice(n, size=take, replace=False)
        beta = ridge_beta(X[idx], y[idx], ridge)
        resid = (y - X @ beta) ** 2
        score = float(np.mean(np.sort(resid)[: max(take, n // k)]))
        hyps.append((score, beta))
    chosen: list[np.ndarray] = []
    for _score, beta in sorted(hyps, key=lambda item: item[0]):
        if len(chosen) >= k:
            break
        if chosen and min(float(np.linalg.norm(beta - prev)) for prev in chosen) < 0.35:
            continue
        chosen.append(beta)
    while len(chosen) < k:
        chosen.append(ridge_beta(X, y, ridge) + rng.normal(scale=0.3, size=DRIVER_DIM))
    return np.stack(chosen, axis=0)


def _init_components(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    rng: np.random.Generator,
    ridge: float,
    restart: int,
) -> np.ndarray:
    if restart % 2 == 0:
        return _init_beta_ransac(X, y, k, rng, ridge)
    return _init_beta_from_subsets(X, y, k, rng, ridge)


def fit_clusterwise(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    seed: int,
    n_restarts: int = N_RESTARTS,
    n_iter: int = 40,
    ridge: float = POOL_RIDGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Hard clusterwise linear regression on labeled (x, y). No graph."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    best_loss = np.inf
    best_beta = np.zeros((k, DRIVER_DIM), dtype=np.float64)
    best_assign = np.zeros(n, dtype=np.int64)
    for restart in range(n_restarts):
        beta = _init_components(X, y, k, rng, ridge, restart)
        assign = np.argmin((y[:, None] - X @ beta.T) ** 2, axis=1)
        assign = _ensure_nonempty(assign, k, rng)
        for _it in range(n_iter):
            for lab in range(k):
                idx = np.flatnonzero(assign == lab)
                beta[lab] = ridge_beta(X[idx], y[idx], ridge) if idx.size else 0.0
            resid = (y[:, None] - X @ beta.T) ** 2
            new_assign = np.argmin(resid, axis=1)
            new_assign = _ensure_nonempty(new_assign, k, rng)
            if np.array_equal(new_assign, assign):
                assign = new_assign
                break
            assign = new_assign
        loss = float(np.sum((y - np.sum(X * beta[assign], axis=1)) ** 2))
        if loss < best_loss:
            best_loss = loss
            best_beta = beta.copy()
            best_assign = assign.copy()
    return best_beta, best_assign


def fit_mixture_regressions(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    seed: int,
    n_restarts: int = N_RESTARTS,
    n_iter: int = 80,
    ridge: float = POOL_RIDGE,
) -> tuple[np.ndarray, np.ndarray, float]:
    """EM mixture of linear regressions on labeled (x, y). No graph.

    Sigma is floored so a component cannot claim a handful of points with
    near-zero residual and freeze the responsibilities.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    best_ll = -np.inf
    best = (
        np.zeros((k, DRIVER_DIM), dtype=np.float64),
        np.full(k, 1.0 / k),
        1.0,
    )
    for restart in range(n_restarts):
        beta = _init_components(X, y, k, rng, ridge, restart)
        pi = np.full(k, 1.0 / k)
        sigma2 = max(float(np.var(y)), SIGMA2_FLOOR)
        resp = np.zeros((n, k), dtype=np.float64)
        for _it in range(n_iter):
            log_resp = np.zeros((n, k), dtype=np.float64)
            for lab in range(k):
                resid = y - X @ beta[lab]
                log_resp[:, lab] = np.log(pi[lab] + 1e-12) - 0.5 * (
                    np.log(2.0 * np.pi * sigma2) + resid**2 / sigma2
                )
            log_resp -= log_resp.max(axis=1, keepdims=True)
            resp = np.exp(log_resp)
            resp /= resp.sum(axis=1, keepdims=True)
            pi = resp.mean(axis=0)
            pi = np.maximum(pi, 1e-6)
            pi /= pi.sum()
            sse = 0.0
            for lab in range(k):
                w = resp[:, lab]
                sw = float(w.sum())
                if sw < 1e-8:
                    beta[lab] = 0.0
                    continue
                xtx = X.T @ (w[:, None] * X) + ridge * np.eye(DRIVER_DIM)
                xty = X.T @ (w * y)
                beta[lab] = np.linalg.solve(xtx, xty)
                resid = y - X @ beta[lab]
                sse += float(np.sum(w * resid**2))
            sigma2 = max(sse / n, SIGMA2_FLOOR)
        mix = np.zeros(n, dtype=np.float64)
        for lab in range(k):
            resid = y - X @ beta[lab]
            mix += pi[lab] * np.exp(-0.5 * resid**2 / sigma2) / np.sqrt(2.0 * np.pi * sigma2)
        ll = float(np.sum(np.log(mix + 1e-300)))
        if ll > best_ll:
            best_ll = ll
            best = (beta.copy(), pi.copy(), sigma2)
    return best


def fit_grouped_clusterwise(
    graph: dict,
    train: np.ndarray,
    k: int,
    seed: int,
    n_restarts: int = N_RESTARTS,
    n_iter: int = 30,
    ridge: float = POOL_RIDGE,
) -> np.ndarray:
    """Clustered regression with communities as the groups.

    Each community is one unit. Labels inside a community stay together.
    This is the textbook grouped form of local-head pooling: the grouping
    comes from the graph, the clustering criterion is residual SSE.
    """
    rng = np.random.default_rng(seed)
    X = graph["drivers"]
    y = graph["y"]
    comm = graph["comm"]
    best_loss = np.inf
    best_labels = np.zeros(N_COMM, dtype=np.int64)
    for _restart in range(n_restarts):
        labels = _ensure_nonempty(rng.integers(0, k, size=N_COMM), k, rng)
        beta = np.zeros((k, DRIVER_DIM), dtype=np.float64)
        for _it in range(n_iter):
            for lab in range(k):
                comms = np.flatnonzero(labels == lab)
                idx = np.flatnonzero(train & np.isin(comm, comms))
                beta[lab] = ridge_beta(X[idx], y[idx], ridge) if idx.size else 0.0
            new_labels = labels.copy()
            for c in range(N_COMM):
                idx = np.flatnonzero((comm == c) & train)
                if idx.size == 0:
                    continue
                scores = [float(np.sum((y[idx] - X[idx] @ beta[lab]) ** 2)) for lab in range(k)]
                new_labels[c] = int(np.argmin(scores))
            new_labels = _ensure_nonempty(new_labels, k, rng)
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
        loss = 0.0
        for c in range(N_COMM):
            idx = np.flatnonzero((comm == c) & train)
            if idx.size:
                loss += float(np.sum((y[idx] - X[idx] @ beta[labels[c]]) ** 2))
        if loss < best_loss:
            best_loss = loss
            best_labels = labels.copy()
    return best_labels


def assign_communities_by_residual(
    graph: dict, train: np.ndarray, betas: np.ndarray
) -> np.ndarray:
    """Assign each community to the regression with smallest labeled SSE."""
    labels = np.zeros(N_COMM, dtype=np.int64)
    global_scores = []
    X = graph["drivers"]
    y = graph["y"]
    for k in range(betas.shape[0]):
        idx = np.flatnonzero(train)
        global_scores.append(float(np.sum((y[idx] - X[idx] @ betas[k]) ** 2)))
    fallback = int(np.argmin(global_scores))
    for c in range(N_COMM):
        idx = np.flatnonzero((graph["comm"] == c) & train)
        if idx.size == 0:
            labels[c] = fallback
            continue
        scores = [float(np.sum((y[idx] - X[idx] @ betas[k]) ** 2)) for k in range(betas.shape[0])]
        labels[c] = int(np.argmin(scores))
    return labels


def assign_nodes_by_neighborhood_residual(
    graph: dict, train: np.ndarray, observed: np.ndarray, betas: np.ndarray
) -> np.ndarray:
    """Assign each node by labeled 1-hop residuals under each regression."""
    A = graph["A"]
    X = graph["drivers"]
    y = graph["y"]
    labels = np.zeros(N, dtype=np.int64)
    global_idx = np.flatnonzero(train)
    global_scores = [
        float(np.sum((y[global_idx] - X[global_idx] @ betas[k]) ** 2))
        for k in range(betas.shape[0])
    ]
    fallback = int(np.argmin(global_scores))
    for i in range(N):
        nbr = np.flatnonzero(A[i] > 0)
        idx = np.concatenate([[i], nbr])
        idx = idx[observed[idx]]
        if idx.size == 0:
            labels[i] = fallback
            continue
        scores = [float(np.sum((y[idx] - X[idx] @ betas[k]) ** 2)) for k in range(betas.shape[0])]
        labels[i] = int(np.argmin(scores))
    return labels


def predict_grouped_clusterwise(graph: dict, train: np.ndarray, seed: int) -> np.ndarray:
    labels = fit_grouped_clusterwise(graph, train, N_MECH, seed)
    return pool_by_labels(graph, train, labels, graph["comm"])


def predict_clustered_community(
    graph: dict, train: np.ndarray, seed: int, refit: bool
) -> np.ndarray:
    X = graph["drivers"][train]
    y = graph["y"][train]
    betas, _ = fit_clusterwise(X, y, N_MECH, seed)
    comm_labels = assign_communities_by_residual(graph, train, betas)
    if refit:
        return pool_by_labels(graph, train, comm_labels, graph["comm"])
    node_beta = betas[comm_labels[graph["comm"]]]
    return predict_from_node_beta(graph["drivers"], node_beta)


def predict_mixture_community(
    graph: dict, train: np.ndarray, seed: int, refit: bool
) -> np.ndarray:
    X = graph["drivers"][train]
    y = graph["y"][train]
    betas, _pi, _s = fit_mixture_regressions(X, y, N_MECH, seed)
    comm_labels = assign_communities_by_residual(graph, train, betas)
    if refit:
        return pool_by_labels(graph, train, comm_labels, graph["comm"])
    node_beta = betas[comm_labels[graph["comm"]]]
    return predict_from_node_beta(graph["drivers"], node_beta)


def predict_mixture_mean(graph: dict, train: np.ndarray, seed: int) -> np.ndarray:
    """No graph: predict the mixture mean. Mechanisms independent of x, so
    this cannot choose a signed slope for a test node."""
    X = graph["drivers"][train]
    y = graph["y"][train]
    betas, pi, _s = fit_mixture_regressions(X, y, N_MECH, seed)
    mean_beta = pi @ betas
    return graph["drivers"] @ mean_beta


def predict_clustered_node(
    graph: dict, train: np.ndarray, seed: int, refit: bool
) -> np.ndarray:
    X = graph["drivers"][train]
    y = graph["y"][train]
    betas, _ = fit_clusterwise(X, y, N_MECH, seed)
    node_labels = assign_nodes_by_neighborhood_residual(graph, train, train, betas)
    if refit:
        return pool_by_labels(graph, train, node_labels, np.arange(N))
    node_beta = betas[node_labels]
    return predict_from_node_beta(graph["drivers"], node_beta)


def predict_mixture_node(
    graph: dict, train: np.ndarray, seed: int, refit: bool
) -> np.ndarray:
    X = graph["drivers"][train]
    y = graph["y"][train]
    betas, _pi, _s = fit_mixture_regressions(X, y, N_MECH, seed)
    node_labels = assign_nodes_by_neighborhood_residual(graph, train, train, betas)
    if refit:
        return pool_by_labels(graph, train, node_labels, np.arange(N))
    node_beta = betas[node_labels]
    return predict_from_node_beta(graph["drivers"], node_beta)


def community_assignment_accuracy(graph: dict, train: np.ndarray, seed: int) -> dict:
    """How often community grouping matches the true mechanism, aligned only."""
    if not graph["aligned"]:
        return {
            "head_pool": float("nan"),
            "clusterwise": float("nan"),
            "mixture": float("nan"),
            "grouped": float("nan"),
        }
    true = graph["mech_of_comm"]
    heads = community_heads(graph, train, ridge=HEAD_RIDGE)
    head_labels = cluster_rows(heads, N_MECH, seed)
    X = graph["drivers"][train]
    y = graph["y"][train]
    cw_beta, _ = fit_clusterwise(X, y, N_MECH, seed)
    mix_beta, _pi, _s = fit_mixture_regressions(X, y, N_MECH, seed)
    cw_labels = assign_communities_by_residual(graph, train, cw_beta)
    mix_labels = assign_communities_by_residual(graph, train, mix_beta)
    grouped_labels = fit_grouped_clusterwise(graph, train, N_MECH, seed)

    def matched_acc(pred: np.ndarray) -> float:
        # Hungarian via brute force on K=4.
        from itertools import permutations

        best = 0.0
        for perm in permutations(range(N_MECH)):
            mapped = np.array([perm[p] for p in pred])
            best = max(best, float(np.mean(mapped == true)))
        return best

    return {
        "head_pool": matched_acc(head_labels),
        "clusterwise": matched_acc(cw_labels),
        "mixture": matched_acc(mix_labels),
        "grouped": matched_acc(grouped_labels),
    }


def run_one(
    aligned: bool, labels_per_comm: int, seed: int
) -> dict:
    rng = np.random.default_rng(1000 + seed + 17 * labels_per_comm + (0 if aligned else 100))
    graph = make_graph(rng, aligned=aligned)
    train, _val, test = split_labels(graph, rng, labels_per_comm)
    y = graph["y"]
    record = {
        "seed": seed,
        "aligned": aligned,
        "labels_per_comm": labels_per_comm,
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
        "neighbor_purity": neighbor_purity(graph),
    }
    preds = {
        "global_ridge": predict_global_ridge(graph, train),
        "direct_local_head": predict_direct_local_head(graph, train),
        "community_ridge": predict_community_ridge(graph, train),
        "local_head_pool": predict_local_head_pool(graph, train, seed),
        "grouped_clusterwise": predict_grouped_clusterwise(graph, train, seed),
        "unsigned_head_pool": predict_unsigned_head_pool(graph, train, seed),
        "node_head_pool": predict_node_head_pool(graph, train, seed),
        "clusterwise_comm": predict_clustered_community(graph, train, seed, refit=False),
        "clusterwise_comm_refit": predict_clustered_community(graph, train, seed, refit=True),
        "mixture_comm": predict_mixture_community(graph, train, seed, refit=False),
        "mixture_comm_refit": predict_mixture_community(graph, train, seed, refit=True),
        "mixture_mean": predict_mixture_mean(graph, train, seed),
        "clusterwise_node": predict_clustered_node(graph, train, seed, refit=False),
        "mixture_node": predict_mixture_node(graph, train, seed, refit=False),
        "oracle_pool": predict_oracle_pool(graph, train),
    }
    for name, pred in preds.items():
        record[f"mse_{name}"] = mse(pred, y, test)
    record["assign"] = community_assignment_accuracy(graph, train, seed)
    return record


def mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr)), float(np.nanstd(arr, ddof=1) if np.sum(~np.isnan(arr)) > 1 else 0.0)


def paired_t(a: list[float], b: list[float]) -> tuple[float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mu = float(diff.mean())
    if len(diff) < 2 or diff.std(ddof=1) == 0:
        return mu, float("nan")
    t = mu / (diff.std(ddof=1) / np.sqrt(len(diff)))
    return mu, float(t)


METHOD_ORDER = [
    "oracle_pool",
    "local_head_pool",
    "grouped_clusterwise",
    "mixture_comm_refit",
    "clusterwise_comm_refit",
    "mixture_comm",
    "clusterwise_comm",
    "node_head_pool",
    "mixture_node",
    "clusterwise_node",
    "community_ridge",
    "direct_local_head",
    "unsigned_head_pool",
    "mixture_mean",
    "global_ridge",
]


def summarize(rows: list[dict]) -> dict:
    summary = {
        "n_seeds": len(rows),
        "aligned": rows[0]["aligned"],
        "labels_per_comm": rows[0]["labels_per_comm"],
        "n_train": rows[0]["n_train"],
        "neighbor_purity": dict(zip(("mean", "sd"), mean_sd([r["neighbor_purity"] for r in rows]))),
    }
    for name in METHOD_ORDER:
        mu, sd = mean_sd([r[f"mse_{name}"] for r in rows])
        summary[f"mse_{name}"] = {"mean": mu, "sd": sd}
    comparisons = [
        ("local_head_pool", "community_ridge"),
        ("local_head_pool", "direct_local_head"),
        ("local_head_pool", "grouped_clusterwise"),
        ("local_head_pool", "mixture_comm_refit"),
        ("local_head_pool", "clusterwise_comm_refit"),
        ("grouped_clusterwise", "community_ridge"),
        ("grouped_clusterwise", "oracle_pool"),
        ("local_head_pool", "mixture_comm"),
        ("local_head_pool", "clusterwise_comm"),
        ("local_head_pool", "node_head_pool"),
        ("local_head_pool", "oracle_pool"),
        ("local_head_pool", "global_ridge"),
        ("mixture_comm_refit", "community_ridge"),
        ("mixture_node", "global_ridge"),
        ("node_head_pool", "direct_local_head"),
        ("unsigned_head_pool", "local_head_pool"),
        ("mixture_mean", "global_ridge"),
    ]
    summary["paired"] = {}
    for left, right in comparisons:
        mu, t = paired_t([r[f"mse_{left}"] for r in rows], [r[f"mse_{right}"] for r in rows])
        summary["paired"][f"{left}_minus_{right}"] = {"mean_diff": mu, "t": t}
    if rows[0]["aligned"]:
        for key in ("head_pool", "grouped", "clusterwise", "mixture"):
            mu, sd = mean_sd([r["assign"][key] for r in rows])
            summary[f"assign_{key}"] = {"mean": mu, "sd": sd}
    return summary


def fmt(stat: dict) -> str:
    return f"{stat['mean']:.3f} ± {stat['sd']:.3f}"


def write_summary(path: Path, summaries: list[dict], elapsed: float, args: argparse.Namespace) -> None:
    lines = [
        "# Idea 64 local-head pooling versus clustered regression",
        "",
        f"Seeds: {args.seeds}. CPU seconds: {elapsed:.1f}.",
        "",
        "Held-out test MSE, mean ± sd. Lower is better.",
        "",
    ]
    for summary in summaries:
        tag = "aligned" if summary["aligned"] else "unaligned"
        lines.append(f"## {tag}, {summary['labels_per_comm']} labels/community")
        lines.append("")
        lines.append(
            f"Train labels: {summary['n_train']}. "
            f"Neighbor mechanism purity: {fmt(summary['neighbor_purity'])}."
        )
        lines.append("")
        lines.append("| method | test MSE |")
        lines.append("|---|---:|")
        for name in METHOD_ORDER:
            lines.append(f"| {name} | {fmt(summary[f'mse_{name}'])} |")
        lines.append("")
        if summary["aligned"]:
            lines.append("| community assignment accuracy | mean ± sd |")
            lines.append("|---|---:|")
            for key in ("head_pool", "grouped", "clusterwise", "mixture"):
                lines.append(f"| {key} | {fmt(summary[f'assign_{key}'])} |")
            lines.append("")
        lines.append("| comparison (left minus right) | mean diff | t |")
        lines.append("|---|---:|---:|")
        for key, stat in summary["paired"].items():
            t = stat["t"]
            t_s = "nan" if t != t else f"{t:.2f}"
            lines.append(f"| {key} | {stat['mean_diff']:.3f} | {t_s} |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.seeds = 1

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    t0 = time.time()
    blocks = []
    summaries = []
    for aligned in (True, False):
        for labels in (6, 3, 2):
            rows = []
            tag = "aligned" if aligned else "unaligned"
            for seed in range(args.seeds):
                rec = run_one(aligned, labels, seed)
                rows.append(rec)
                print(
                    f"  {tag} L={labels} seed {seed} "
                    f"pool={rec['mse_local_head_pool']:.3f} "
                    f"grp={rec['mse_grouped_clusterwise']:.3f} "
                    f"mix={rec['mse_mixture_comm_refit']:.3f} "
                    f"comm={rec['mse_community_ridge']:.3f} "
                    f"direct={rec['mse_direct_local_head']:.3f}",
                    flush=True,
                )
            blocks.append({"aligned": aligned, "labels_per_comm": labels, "rows": rows})
            summaries.append(summarize(rows))
    elapsed = time.time() - t0
    payload = {
        "elapsed_sec": elapsed,
        "args": vars(args),
        "summaries": summaries,
        "blocks": blocks,
    }
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(out_dir / "summary.md", summaries, elapsed, args)
    print(f"done in {elapsed:.1f}s", flush=True)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
