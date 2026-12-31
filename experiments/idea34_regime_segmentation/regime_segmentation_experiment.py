#!/usr/bin/env python3
"""Idea 34: statistical regime segmentation on a non-spatial graph.

Each node gets a local linear head on a hop window. Heads are segmented into
regimes. The test asks whether that segmentation beats a global linear head
and a smooth local head, and whether keeping neighborhood smoothing inside a
regime reconciles a hard partition with neighborhood autocorrelation.

The graph is a stochastic block model. There are no coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


RIDGE = 1e-2
MIN_FIT = 8
N_COMM = 6
N_PER = 64
P_IN = 0.30
P_OUT = 0.012
RING_COMM = 12
RING_PER = 32
RING_IN = 0.42
RING_ADJ = 0.10
RING_FAR = 0.0015
HOPS = (1, 2, 3)
WINDOW_CAP = 48
BANDWIDTHS = (0.6, 1.0, 1.8)


def ridge_fit(x_mat: np.ndarray, y: np.ndarray, lam: float = RIDGE) -> np.ndarray:
    xtx = x_mat.T @ x_mat
    pen = lam * np.eye(xtx.shape[0])
    pen[0, 0] = 0.0
    return np.linalg.solve(xtx + pen, x_mat.T @ y)


def design(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x, z])


def mse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean((y - pred) ** 2))


def slope_rmse(beta_hat: np.ndarray, beta: np.ndarray) -> float:
    return float(np.sqrt(np.mean((beta_hat - beta) ** 2)))


def paired_t(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    sd = float(diff.std(ddof=1))
    if sd == 0.0:
        return 0.0 if float(diff.mean()) == 0.0 else math.copysign(math.inf, float(diff.mean()))
    return float(diff.mean() / (sd / math.sqrt(len(diff))))


def mean_sd(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def fmt(mean: float, sd: float) -> str:
    return f"{mean:.3f} ± {sd:.3f}"


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=int)

    def find(self, i: int) -> int:
        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def build_sbm(rng: np.random.Generator) -> tuple[list[np.ndarray], np.ndarray]:
    n = N_COMM * N_PER
    comm = np.repeat(np.arange(N_COMM), N_PER)
    adj_sets = [set() for _ in range(n)]
    for c in range(N_COMM):
        nodes = np.flatnonzero(comm == c)
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                if rng.random() < P_IN:
                    i, j = int(nodes[a]), int(nodes[b])
                    adj_sets[i].add(j)
                    adj_sets[j].add(i)
    for c1 in range(N_COMM):
        for c2 in range(c1 + 1, N_COMM):
            left = np.flatnonzero(comm == c1)
            right = np.flatnonzero(comm == c2)
            for i in left:
                for j in right:
                    if rng.random() < P_OUT:
                        adj_sets[int(i)].add(int(j))
                        adj_sets[int(j)].add(int(i))
    # Keep the graph connected with a ring of community bridges.
    for c in range(N_COMM):
        i = int(np.flatnonzero(comm == c)[0])
        j = int(np.flatnonzero(comm == (c + 1) % N_COMM)[0])
        adj_sets[i].add(j)
        adj_sets[j].add(i)
    adj = [np.fromiter(sorted(s), dtype=np.int32) for s in adj_sets]
    return adj, comm


def build_ring(rng: np.random.Generator) -> tuple[list[np.ndarray], np.ndarray]:
    """Community ring with local edges and no coefficient jump.

    Slopes change gradually around the ring. The model sees only the graph.
    """
    n = RING_COMM * RING_PER
    comm = np.repeat(np.arange(RING_COMM), RING_PER)
    adj_sets = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = int(comm[i]), int(comm[j])
            gap = min((ci - cj) % RING_COMM, (cj - ci) % RING_COMM)
            if gap == 0:
                p = RING_IN
            elif gap == 1:
                p = RING_ADJ
            else:
                p = RING_FAR
            if rng.random() < p:
                adj_sets[i].add(j)
                adj_sets[j].add(i)
    for c in range(RING_COMM):
        i = int(np.flatnonzero(comm == c)[0])
        j = int(np.flatnonzero(comm == (c + 1) % RING_COMM)[0])
        adj_sets[i].add(j)
        adj_sets[j].add(i)
    adj = [np.fromiter(sorted(s), dtype=np.int32) for s in adj_sets]
    return adj, comm


def community_adj(adj: list[np.ndarray], comm: np.ndarray) -> list[np.ndarray]:
    restricted = []
    for i, nbrs in enumerate(adj):
        keep = nbrs[comm[nbrs] == comm[i]]
        restricted.append(keep.astype(np.int32))
    return restricted


def shuffle_graph(adj: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    n = len(adj)
    perm = rng.permutation(n)
    inv = np.empty(n, dtype=np.int32)
    inv[perm] = np.arange(n)
    shuffled = []
    for i in range(n):
        src = int(perm[i])
        nbrs = inv[adj[src]]
        nbrs = nbrs[nbrs != i]
        shuffled.append(np.unique(nbrs).astype(np.int32))
    return shuffled


def neighbor_mean(adj: list[np.ndarray], values: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values)
    for i, nbrs in enumerate(adj):
        out[i] = values[i] if len(nbrs) == 0 else float(values[nbrs].mean())
    return out


def diffuse(adj: list[np.ndarray], values: np.ndarray, steps: int) -> np.ndarray:
    cur = values.astype(float).copy()
    for _ in range(steps):
        cur = 0.20 * cur + 0.80 * neighbor_mean(adj, cur)
    return cur


def hop_windows(adj: list[np.ndarray], max_hop: int, cap: int) -> list[np.ndarray]:
    n = len(adj)
    windows = []
    for i in range(n):
        seen = {i: 0}
        frontier = [i]
        for hop in range(1, max_hop + 1):
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    v = int(v)
                    if v not in seen:
                        seen[v] = hop
                        nxt.append(v)
            frontier = nxt
        ordered = sorted(seen, key=lambda j: (seen[j], j))[:cap]
        windows.append(np.asarray(ordered, dtype=np.int32))
    return windows


def window_purity(windows: list[np.ndarray], labels: np.ndarray) -> float:
    scores = []
    for i, win in enumerate(windows):
        others = win[win != i]
        if len(others) == 0:
            continue
        scores.append(float(np.mean(labels[others] == labels[i])))
    return float(np.mean(scores)) if scores else 0.0


def mean_degree(adj: list[np.ndarray]) -> float:
    return float(np.mean([len(n) for n in adj]))


def neighbor_corr(adj: list[np.ndarray], values: np.ndarray) -> float:
    left = []
    right = []
    for i, nbrs in enumerate(adj):
        for j in nbrs:
            if int(j) > i:
                left.append(values[i])
                right.append(values[int(j)])
    if len(left) < 3:
        return 0.0
    a = np.asarray(left)
    b = np.asarray(right)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def local_heads(
    windows: list[np.ndarray],
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    labeled: np.ndarray,
    exclude_self: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return coefficient, slope, and Gaussian local CMI for every node."""
    n = len(y)
    coef = np.zeros((n, 3))
    cmi = np.zeros(n)
    labeled_idx = np.flatnonzero(labeled)
    global_coef = ridge_fit(design(x[labeled_idx], z[labeled_idx]), y[labeled_idx])
    for i in range(n):
        members = windows[i]
        use = members[labeled[members]]
        if exclude_self:
            use = use[use != i]
        if len(use) < MIN_FIT:
            coef[i] = global_coef
            cmi[i] = 0.0
            continue
        coef[i] = ridge_fit(design(x[use], z[use]), y[use])
        cmi[i] = gaussian_cmi(x[use], z[use], y[use])
    return coef, coef[:, 1].copy(), cmi


def gaussian_cmi(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> float:
    if len(x) < MIN_FIT:
        return 0.0
    z_design = np.column_stack([np.ones(len(z)), z])
    bx = ridge_fit(z_design, x, lam=1e-6)
    by = ridge_fit(z_design, y, lam=1e-6)
    rx = x - z_design @ bx
    ry = y - z_design @ by
    sx = float(rx.std())
    sy = float(ry.std())
    if sx < 1e-8 or sy < 1e-8:
        return 0.0
    r = float(np.clip(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy), -0.999, 0.999))
    return float(-0.5 * math.log(max(1.0 - r * r, 1e-6)))


def standardize_fit(feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = feat.mean(axis=0)
    sd = feat.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (feat - mu) / sd, mu, sd


def kmeans(feat: np.ndarray, k: int, rng: np.random.Generator, restarts: int = 8) -> np.ndarray:
    n = len(feat)
    if k <= 1:
        return np.zeros(n, dtype=int)
    best_labels = np.zeros(n, dtype=int)
    best_inertia = np.inf
    for _ in range(restarts):
        centers = feat[rng.choice(n, size=k, replace=False)].copy()
        labels = np.zeros(n, dtype=int)
        for _ in range(40):
            dist = ((feat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = dist.argmin(axis=1)
            new_centers = centers.copy()
            for j in range(k):
                mask = labels == j
                if np.any(mask):
                    new_centers[j] = feat[mask].mean(axis=0)
                else:
                    new_centers[j] = feat[int(rng.integers(n))]
            if np.allclose(new_centers, centers):
                centers = new_centers
                break
            centers = new_centers
        inertia = float(((feat - centers[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


def propagate(seed_labels: np.ndarray, adj: list[np.ndarray]) -> np.ndarray:
    labels = seed_labels.copy()
    n = len(labels)
    for _ in range(8):
        changed = False
        nxt = labels.copy()
        for i in range(n):
            if labels[i] >= 0:
                continue
            votes = [int(labels[j]) for j in adj[i] if labels[j] >= 0]
            if not votes:
                continue
            counts = np.bincount(np.asarray(votes, dtype=int))
            nxt[i] = int(counts.argmax())
            changed = True
        labels = nxt
        if np.all(labels >= 0) or not changed:
            break
    if np.any(labels < 0):
        # Remaining nodes take the label of the nearest labeled node by BFS.
        labeled = np.flatnonzero(labels >= 0)
        for i in np.flatnonzero(labels < 0):
            seen = {int(i)}
            frontier = [int(i)]
            found = -1
            while frontier and found < 0:
                nxt_front = []
                for u in frontier:
                    for v in adj[u]:
                        v = int(v)
                        if v in seen:
                            continue
                        seen.add(v)
                        if labels[v] >= 0:
                            found = int(labels[v])
                            break
                        nxt_front.append(v)
                    if found >= 0:
                        break
                frontier = nxt_front
            labels[i] = found if found >= 0 else int(labels[labeled[0]])
    return labels


def fit_regime_heads(
    labels: np.ndarray,
    train: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
) -> dict[int, np.ndarray]:
    heads = {}
    train_idx = np.flatnonzero(train)
    global_coef = ridge_fit(design(x[train_idx], z[train_idx]), y[train_idx])
    for lab in np.unique(labels[train]):
        members = np.flatnonzero(train & (labels == lab))
        if len(members) < MIN_FIT:
            heads[int(lab)] = global_coef
        else:
            heads[int(lab)] = ridge_fit(design(x[members], z[members]), y[members])
    return heads


def predict_regime(heads: dict[int, np.ndarray], labels: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    pred = np.zeros(len(x))
    fallback = next(iter(heads.values()))
    for i in range(len(x)):
        coef = heads.get(int(labels[i]), fallback)
        pred[i] = coef[0] + coef[1] * x[i] + coef[2] * z[i]
    return pred


def regime_slopes(heads: dict[int, np.ndarray], labels: np.ndarray) -> np.ndarray:
    slopes = np.zeros(len(labels))
    fallback = next(iter(heads.values()))[1]
    for i, lab in enumerate(labels):
        slopes[i] = heads.get(int(lab), np.array([0.0, fallback, 0.0]))[1]
    return slopes


def predict_smooth_local(
    windows: list[np.ndarray],
    train: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_idx = np.flatnonzero(train)
    global_coef = ridge_fit(design(x[train_idx], z[train_idx]), y[train_idx])
    pred = np.zeros(len(nodes))
    slopes = np.zeros(len(nodes))
    for t, i in enumerate(nodes):
        i = int(i)
        use = windows[i][train[windows[i]]]
        use = use[use != i]
        coef = global_coef if len(use) < MIN_FIT else ridge_fit(design(x[use], z[use]), y[use])
        pred[t] = coef[0] + coef[1] * x[i] + coef[2] * z[i]
        slopes[t] = coef[1]
    return pred, slopes


def predict_within_regime(
    windows: list[np.ndarray],
    train: np.ndarray,
    labels: np.ndarray,
    heads: dict[int, np.ndarray],
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.zeros(len(nodes))
    slopes = np.zeros(len(nodes))
    fallback = next(iter(heads.values()))
    for t, i in enumerate(nodes):
        i = int(i)
        lab = int(labels[i])
        use = windows[i][train[windows[i]] & (labels[windows[i]] == lab)]
        use = use[use != i]
        coef = heads.get(lab, fallback)
        if len(use) >= MIN_FIT:
            coef = ridge_fit(design(x[use], z[use]), y[use])
        pred[t] = coef[0] + coef[1] * x[i] + coef[2] * z[i]
        slopes[t] = coef[1]
    return pred, slopes


def laplacian_smooth_predict(
    adj: list[np.ndarray],
    base_coef: np.ndarray,
    steps: int,
    x: np.ndarray,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    coef = base_coef.copy()
    for _ in range(steps):
        coef = 0.35 * coef + 0.65 * neighbor_mean_matrix(adj, coef)
    pred = coef[:, 0] + coef[:, 1] * x + coef[:, 2] * z
    return pred, coef[:, 1].copy()


def neighbor_mean_matrix(adj: list[np.ndarray], values: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values)
    for i, nbrs in enumerate(adj):
        out[i] = values[i] if len(nbrs) == 0 else values[nbrs].mean(axis=0)
    return out


def agglomerative_labels(
    train: np.ndarray,
    adj: list[np.ndarray],
    heads: np.ndarray,
    tau: float,
) -> np.ndarray:
    n = len(train)
    uf = UnionFind(n)
    train_ids = np.flatnonzero(train)
    train_set = set(int(i) for i in train_ids)
    for i in train_ids:
        i = int(i)
        for j in adj[i]:
            j = int(j)
            if j <= i or j not in train_set:
                continue
            if float(np.linalg.norm(heads[i] - heads[j])) <= tau:
                uf.union(i, j)
    raw = {}
    labels = np.full(n, -1, dtype=int)
    next_id = 0
    for i in train_ids:
        root = uf.find(int(i))
        if root not in raw:
            raw[root] = next_id
            next_id += 1
        labels[int(i)] = raw[root]
    return labels


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    n = len(a)
    if n < 2:
        return 1.0
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    contingency = np.zeros((a_inv.max() + 1, b_inv.max() + 1), dtype=float)
    for i in range(n):
        contingency[a_inv[i], b_inv[i]] += 1.0

    def comb2(v: np.ndarray) -> np.ndarray:
        return v * (v - 1.0) / 2.0

    sum_comb = float(comb2(contingency).sum())
    sum_a = float(comb2(contingency.sum(axis=1)).sum())
    sum_b = float(comb2(contingency.sum(axis=0)).sum())
    total = n * (n - 1.0) / 2.0
    expected = sum_a * sum_b / total
    max_index = 0.5 * (sum_a + sum_b)
    if max_index == expected:
        return 1.0
    return float((sum_comb - expected) / (max_index - expected))


def make_response(
    setting: str,
    adj: list[np.ndarray],
    comm: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(comm)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    regime_beta = np.array([1.25, -0.95, 0.10])
    if setting == "piecewise":
        regime = np.array([0, 0, 1, 1, 2, 2])[comm]
        beta = regime_beta[regime].astype(float)
        truth = regime
    elif setting == "smooth":
        # Gradual change around a community ring. Neighborhoods are autocorrelated
        # and the slope field has no jump.
        angle = 2.0 * math.pi * comm / RING_COMM
        beta = 0.15 + 1.05 * np.sin(angle)
        truth = np.full(n, -1)
    elif setting == "piecewise_within":
        # Jumps sit on community boundaries. Inside a community the slope still
        # follows neighborhood autocorrelation, generated on within-community edges.
        regime = np.array([0, 0, 1, 1, 2, 2])[comm]
        field = diffuse(community_adj(adj, comm), rng.normal(size=n), steps=4)
        field = field - np.array([field[comm == c].mean() for c in comm])
        scale = float(field.std()) + 1e-8
        beta = regime_beta[regime] + 0.50 * (field / scale)
        truth = regime
    else:
        raise ValueError(setting)
    y = 0.25 + beta * x + 0.45 * z + rng.normal(scale=0.55, size=n)
    return x, z, y, beta, truth


def split_masks(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = rng.permutation(n)
    n_train = int(round(0.50 * n))
    n_val = int(round(0.20 * n))
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[order[:n_train]] = True
    val[order[n_train : n_train + n_val]] = True
    test[order[n_train + n_val :]] = True
    return train, val, test


def hop_distance_lists(adj: list[np.ndarray], max_hop: int, cap: int) -> list[list[tuple[int, int]]]:
    n = len(adj)
    packed = []
    for i in range(n):
        seen = {i: 0}
        frontier = [i]
        for hop in range(1, max_hop + 1):
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    v = int(v)
                    if v not in seen:
                        seen[v] = hop
                        nxt.append(v)
            frontier = nxt
        ordered = sorted(seen, key=lambda j: (seen[j], j))[:cap]
        packed.append([(j, seen[j]) for j in ordered])
    return packed


def predict_weighted_local(
    neighborhoods: list[list[tuple[int, int]]],
    train: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    nodes: np.ndarray,
    bandwidth: float,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    train_idx = np.flatnonzero(train)
    global_coef = ridge_fit(design(x[train_idx], z[train_idx]), y[train_idx])
    pred = np.zeros(len(nodes))
    slopes = np.zeros(len(nodes))
    for t, i in enumerate(nodes):
        i = int(i)
        ids = []
        weights = []
        for j, hop in neighborhoods[i]:
            if j == i or not train[j]:
                continue
            if labels is not None and int(labels[j]) != int(labels[i]):
                continue
            ids.append(j)
            weights.append(math.exp(-hop / bandwidth))
        if len(ids) < MIN_FIT:
            coef = global_coef
        else:
            idx = np.asarray(ids, dtype=int)
            w = np.asarray(weights, dtype=float)
            sw = np.sqrt(w)
            x_mat = design(x[idx], z[idx]) * sw[:, None]
            coef = ridge_fit(x_mat, y[idx] * sw)
        pred[t] = coef[0] + coef[1] * x[i] + coef[2] * z[i]
        slopes[t] = coef[1]
    return pred, slopes


def choose_smooth_model(
    neighborhoods: list[list[tuple[int, int]]],
    windows_by_hop: dict[int, list[np.ndarray]],
    train: np.ndarray,
    val: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
) -> dict:
    val_idx = np.flatnonzero(val)
    best = None
    for hop, windows in windows_by_hop.items():
        pred, _ = predict_smooth_local(windows, train, x, z, y, val_idx)
        score = mse(y[val_idx], pred)
        record = {"kind": "hop", "hop": hop, "bandwidth": None, "val_mse": score}
        if best is None or score < best["val_mse"]:
            best = record
    for bandwidth in BANDWIDTHS:
        pred, _ = predict_weighted_local(neighborhoods, train, x, z, y, val_idx, bandwidth)
        score = mse(y[val_idx], pred)
        record = {"kind": "weighted", "hop": 3, "bandwidth": bandwidth, "val_mse": score}
        if best is None or score < best["val_mse"]:
            best = record
    assert best is not None
    return best


def predict_chosen_smooth(
    choice: dict,
    neighborhoods: list[list[tuple[int, int]]],
    windows_by_hop: dict[int, list[np.ndarray]],
    train: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    nodes: np.ndarray,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if choice["kind"] == "weighted" or labels is not None:
        bandwidth = choice["bandwidth"] if choice["bandwidth"] is not None else 1.0
        return predict_weighted_local(
            neighborhoods, train, x, z, y, nodes, float(bandwidth), labels=labels
        )
    return predict_smooth_local(windows_by_hop[choice["hop"]], train, x, z, y, nodes)


def fit_hard_regime(
    windows: list[np.ndarray],
    adj: list[np.ndarray],
    train: np.ndarray,
    val: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    coef, slope, cmi = local_heads(windows, x, z, y, train, exclude_self=True)
    train_idx = np.flatnonzero(train)
    val_idx = np.flatnonzero(val)
    candidates = []
    for use_cmi in (False, True):
        raw = np.column_stack([slope[train_idx], cmi[train_idx]]) if use_cmi else slope[train_idx][:, None]
        feat, mu, sd = standardize_fit(raw)
        for k in range(1, 7):
            clustered = kmeans(feat, k, rng)
            seed = np.full(len(train), -1, dtype=int)
            seed[train_idx] = clustered
            labels = propagate(seed, adj)
            heads = fit_regime_heads(labels, train, x, z, y)
            pred = predict_regime(heads, labels, x, z)
            candidates.append(
                {
                    "use_cmi": use_cmi,
                    "k": k,
                    "val_mse": mse(y[val_idx], pred[val_idx]),
                    "labels": labels,
                    "heads": heads,
                    "mu": mu,
                    "sd": sd,
                }
            )
    chosen = min(candidates, key=lambda item: (item["val_mse"], item["k"], item["use_cmi"]))
    chosen["local_coef"] = coef
    chosen["local_slope"] = slope
    chosen["local_cmi"] = cmi
    return chosen


def smooth_within_regime(
    adj: list[np.ndarray],
    coef: np.ndarray,
    labels: np.ndarray,
    steps: int,
) -> np.ndarray:
    cur = coef.copy()
    for _ in range(steps):
        nxt = cur.copy()
        for i, nbrs in enumerate(adj):
            same = [int(j) for j in nbrs if labels[int(j)] == labels[i]]
            if same:
                nxt[i] = 0.35 * cur[i] + 0.65 * cur[same].mean(axis=0)
        cur = nxt
    return cur


def predict_coef_field(coef: np.ndarray, x: np.ndarray, z: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred = coef[nodes, 0] + coef[nodes, 1] * x[nodes] + coef[nodes, 2] * z[nodes]
    return pred, coef[nodes, 1].copy()


def fit_within_regime(
    windows: list[np.ndarray],
    adj: list[np.ndarray],
    train: np.ndarray,
    val: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    """Partition by local-head similarity, then smooth coefficients only inside a regime."""
    cluster_coef, slope, cmi = local_heads(windows, x, z, y, train, exclude_self=True)
    # Prediction heads may use the node itself when that node is labeled.
    local_coef, _, _ = local_heads(windows, x, z, y, train, exclude_self=False)
    train_idx = np.flatnonzero(train)
    val_idx = np.flatnonzero(val)
    best = None
    for use_cmi in (False, True):
        raw = np.column_stack([slope[train_idx], cmi[train_idx]]) if use_cmi else slope[train_idx][:, None]
        feat, _, _ = standardize_fit(raw)
        for k in range(1, 7):
            clustered = kmeans(feat, k, rng)
            seed = np.full(len(train), -1, dtype=int)
            seed[train_idx] = clustered
            labels = propagate(seed, adj)
            for steps in (0, 1, 2, 4):
                smoothed = smooth_within_regime(adj, local_coef, labels, steps)
                pred, _ = predict_coef_field(smoothed, x, z, val_idx)
                score = mse(y[val_idx], pred)
                record = {
                    "use_cmi": use_cmi,
                    "k": k,
                    "steps": steps,
                    "val_mse": score,
                    "labels": labels,
                    "coef": smoothed,
                }
                key = (score, k, steps, use_cmi)
                if best is None or key < (best["val_mse"], best["k"], best["steps"], best["use_cmi"]):
                    best = record
    assert best is not None
    best["local_coef"] = cluster_coef
    return best


def fit_graph_cut(
    windows: list[np.ndarray],
    adj: list[np.ndarray],
    train: np.ndarray,
    val: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
) -> dict:
    coef, slope, _ = local_heads(windows, x, z, y, train, exclude_self=True)
    train_idx = np.flatnonzero(train)
    val_idx = np.flatnonzero(val)
    heads = coef.copy()
    # Scale slope so the threshold is on a comparable coefficient distance.
    scale = np.array([0.5, 1.0, 0.5])
    scaled = heads * scale
    edge_dist = []
    train_set = set(int(i) for i in train_idx)
    for i in train_idx:
        for j in adj[int(i)]:
            j = int(j)
            if j > int(i) and j in train_set:
                edge_dist.append(float(np.linalg.norm(scaled[int(i)] - scaled[j])))
    edge_dist = np.asarray(edge_dist, dtype=float)
    if len(edge_dist) == 0:
        taus = np.array([0.0])
    else:
        taus = np.unique(np.quantile(edge_dist, [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97]))
    best = None
    for tau in taus:
        seed = agglomerative_labels(train, adj, scaled, float(tau))
        labels = propagate(seed, adj)
        regime_heads = fit_regime_heads(labels, train, x, z, y)
        pred = predict_regime(regime_heads, labels, x, z)
        score = mse(y[val_idx], pred[val_idx])
        record = {"tau": float(tau), "val_mse": score, "labels": labels, "heads": regime_heads}
        if best is None or score < best["val_mse"]:
            best = record
    assert best is not None
    best["local_slope"] = slope
    return best


def fit_laplacian(
    adj: list[np.ndarray],
    windows: list[np.ndarray],
    train: np.ndarray,
    val: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
) -> dict:
    # Local heads at every node use only train labels, so validation y is unused.
    coef, _, _ = local_heads(windows, x, z, y, train, exclude_self=False)
    val_idx = np.flatnonzero(val)
    best = None
    for steps in (0, 1, 2, 4, 8):
        pred, slopes = laplacian_smooth_predict(adj, coef, steps, x, z)
        score = mse(y[val_idx], pred[val_idx])
        record = {"steps": steps, "val_mse": score, "pred": pred, "slopes": slopes}
        if best is None or score < best["val_mse"]:
            best = record
    assert best is not None
    return best


def evaluate_setting(
    setting: str,
    graph_mode: str,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    response_setting = "piecewise" if setting == "piecewise_shuffled" else setting
    if response_setting == "smooth":
        adj, comm = build_ring(rng)
    else:
        adj, comm = build_sbm(rng)
    x, z, y, beta, truth = make_response(response_setting, adj, comm, rng)
    model_adj = shuffle_graph(adj, rng) if graph_mode == "shuffled" else adj
    n = len(y)
    train, val, test = split_masks(n, rng)
    windows_by_hop = {hop: hop_windows(model_adj, hop, WINDOW_CAP) for hop in HOPS}
    neighborhoods = hop_distance_lists(model_adj, max_hop=3, cap=WINDOW_CAP)
    smooth_choice = choose_smooth_model(neighborhoods, windows_by_hop, train, val, x, z, y)
    windows = windows_by_hop[1]
    bandwidth = float(smooth_choice["bandwidth"] or 1.0)
    train_idx = np.flatnonzero(train)
    test_idx = np.flatnonzero(test)

    global_coef = ridge_fit(design(x[train_idx], z[train_idx]), y[train_idx])
    global_pred = global_coef[0] + global_coef[1] * x + global_coef[2] * z
    global_slopes = np.full(len(test_idx), global_coef[1])

    smooth_pred, smooth_slopes = predict_chosen_smooth(
        smooth_choice, neighborhoods, windows_by_hop, train, x, z, y, test_idx
    )

    lap = fit_laplacian(model_adj, windows, train, val, x, z, y)

    hard = fit_hard_regime(windows, model_adj, train, val, x, z, y, np.random.default_rng(seed + 17))
    hard_pred = predict_regime(hard["heads"], hard["labels"], x, z)
    hard_slopes = regime_slopes(hard["heads"], hard["labels"])[test_idx]

    within = fit_within_regime(
        windows,
        model_adj,
        train,
        val,
        x,
        z,
        y,
        np.random.default_rng(seed + 31),
    )
    within_pred, within_slopes = predict_coef_field(within["coef"], x, z, test_idx)

    cut = fit_graph_cut(windows, model_adj, train, val, x, z, y)
    cut_pred = predict_regime(cut["heads"], cut["labels"], x, z)
    cut_slopes = regime_slopes(cut["heads"], cut["labels"])[test_idx]

    oracle = None
    if truth[0] >= 0 and graph_mode == "true":
        oracle_heads = fit_regime_heads(truth, train, x, z, y)
        oracle_pred = predict_regime(oracle_heads, truth, x, z)
        oracle_local, _, _ = local_heads(windows, x, z, y, train, exclude_self=False)
        oracle_coef = smooth_within_regime(model_adj, oracle_local, truth, steps=2)
        oracle_within_pred, oracle_within_slopes = predict_coef_field(oracle_coef, x, z, test_idx)
        oracle = {
            "mse": mse(y[test_idx], oracle_pred[test_idx]),
            "within_mse": mse(y[test_idx], oracle_within_pred),
            "slope_rmse": slope_rmse(regime_slopes(oracle_heads, truth)[test_idx], beta[test_idx]),
            "within_slope_rmse": slope_rmse(oracle_within_slopes, beta[test_idx]),
        }

    purity_labels = truth if truth[0] >= 0 else np.zeros(n, dtype=int)
    result = {
        "setting": setting,
        "graph_mode": graph_mode,
        "seed": seed,
        "n": n,
        "mean_degree": mean_degree(model_adj),
        "window_hop": int(smooth_choice["hop"]),
        "smooth_kind": smooth_choice["kind"],
        "smooth_bandwidth": smooth_choice["bandwidth"],
        "window_purity": window_purity(windows, purity_labels) if truth[0] >= 0 else float("nan"),
        "slope_neighbor_corr": neighbor_corr(model_adj, beta),
        "global_mse": mse(y[test_idx], global_pred[test_idx]),
        "smooth_mse": mse(y[test_idx], smooth_pred),
        "laplacian_mse": mse(y[test_idx], lap["pred"][test_idx]),
        "hard_mse": mse(y[test_idx], hard_pred[test_idx]),
        "within_mse": mse(y[test_idx], within_pred),
        "cut_mse": mse(y[test_idx], cut_pred[test_idx]),
        "global_slope_rmse": slope_rmse(global_slopes, beta[test_idx]),
        "smooth_slope_rmse": slope_rmse(smooth_slopes, beta[test_idx]),
        "laplacian_slope_rmse": slope_rmse(lap["slopes"][test_idx], beta[test_idx]),
        "hard_slope_rmse": slope_rmse(hard_slopes, beta[test_idx]),
        "within_slope_rmse": slope_rmse(within_slopes, beta[test_idx]),
        "cut_slope_rmse": slope_rmse(cut_slopes, beta[test_idx]),
        "hard_k": hard["k"],
        "hard_use_cmi": hard["use_cmi"],
        "within_k": within["k"],
        "within_use_cmi": within["use_cmi"],
        "within_steps": within["steps"],
        "laplacian_steps": lap["steps"],
        "cut_tau": cut["tau"],
        "hard_ari": adjusted_rand(hard["labels"][test_idx], truth[test_idx]) if truth[0] >= 0 else None,
        "within_ari": adjusted_rand(within["labels"][test_idx], truth[test_idx]) if truth[0] >= 0 else None,
        "cut_ari": adjusted_rand(cut["labels"][test_idx], truth[test_idx]) if truth[0] >= 0 else None,
        "oracle": oracle,
    }
    return result


def aggregate(runs: list[dict]) -> dict:
    keys = [
        "global_mse",
        "smooth_mse",
        "laplacian_mse",
        "hard_mse",
        "within_mse",
        "cut_mse",
        "global_slope_rmse",
        "smooth_slope_rmse",
        "laplacian_slope_rmse",
        "hard_slope_rmse",
        "within_slope_rmse",
        "cut_slope_rmse",
        "mean_degree",
        "window_purity",
        "hard_k",
        "within_k",
        "laplacian_steps",
        "slope_neighbor_corr",
        "within_steps",
    ]
    summary = {}
    settings = sorted({(run["setting"], run["graph_mode"]) for run in runs})
    for setting, graph_mode in settings:
        subset = [run for run in runs if run["setting"] == setting and run["graph_mode"] == graph_mode]
        block = {"n_seeds": len(subset)}
        for key in keys:
            values = [run[key] for run in subset if np.isfinite(run[key])]
            if not values:
                continue
            mu, sd = mean_sd(values)
            block[key] = {"mean": mu, "sd": sd}
        for ari_key in ("hard_ari", "within_ari", "cut_ari"):
            values = [run[ari_key] for run in subset if run[ari_key] is not None]
            if values:
                mu, sd = mean_sd(values)
                block[ari_key] = {"mean": mu, "sd": sd}
        comparisons = {
            "hard_minus_smooth": [run["hard_mse"] - run["smooth_mse"] for run in subset],
            "hard_minus_global": [run["hard_mse"] - run["global_mse"] for run in subset],
            "within_minus_smooth": [run["within_mse"] - run["smooth_mse"] for run in subset],
            "within_minus_hard": [run["within_mse"] - run["hard_mse"] for run in subset],
            "within_minus_global": [run["within_mse"] - run["global_mse"] for run in subset],
            "cut_minus_smooth": [run["cut_mse"] - run["smooth_mse"] for run in subset],
            "cut_minus_hard": [run["cut_mse"] - run["hard_mse"] for run in subset],
            "laplacian_minus_smooth": [run["laplacian_mse"] - run["smooth_mse"] for run in subset],
            "hard_slope_minus_smooth": [run["hard_slope_rmse"] - run["smooth_slope_rmse"] for run in subset],
            "within_slope_minus_smooth": [run["within_slope_rmse"] - run["smooth_slope_rmse"] for run in subset],
            "within_slope_minus_hard": [run["within_slope_rmse"] - run["hard_slope_rmse"] for run in subset],
        }
        block["paired"] = {}
        for name, diffs in comparisons.items():
            arr = np.asarray(diffs, dtype=float)
            block["paired"][name] = {
                "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=1)),
                "t": paired_t(arr),
            }
        if subset[0]["oracle"] is not None:
            for key in ("mse", "within_mse", "slope_rmse", "within_slope_rmse"):
                mu, sd = mean_sd([run["oracle"][key] for run in subset])
                block[f"oracle_{key}"] = {"mean": mu, "sd": sd}
        block["hard_cmi_selected"] = int(sum(run["hard_use_cmi"] for run in subset))
        block["within_cmi_selected"] = int(sum(run["within_use_cmi"] for run in subset))
        summary[f"{setting}|{graph_mode}"] = block
    return summary


def render_summary(summary: dict, elapsed: float, n_seeds: int) -> str:
    lines = [
        "# Idea 34 regime segmentation",
        "",
        f"seeds: {n_seeds}",
        f"elapsed_sec: {elapsed:.1f}",
        "",
    ]
    order = [
        "piecewise|true",
        "piecewise_within|true",
        "smooth|true",
        "piecewise_shuffled|shuffled",
    ]
    for key in order:
        if key not in summary:
            continue
        block = summary[key]
        lines.append(f"## {key}")
        purity = (
            fmt(block["window_purity"]["mean"], block["window_purity"]["sd"])
            if "window_purity" in block
            else "n/a"
        )
        lines.append(
            f"degree {fmt(block['mean_degree']['mean'], block['mean_degree']['sd'])}; "
            f"window purity {purity}; "
            f"slope neighbor corr {fmt(block['slope_neighbor_corr']['mean'], block['slope_neighbor_corr']['sd'])}"
        )
        for metric in (
            "global_mse",
            "smooth_mse",
            "laplacian_mse",
            "hard_mse",
            "within_mse",
            "cut_mse",
            "global_slope_rmse",
            "smooth_slope_rmse",
            "laplacian_slope_rmse",
            "hard_slope_rmse",
            "within_slope_rmse",
            "cut_slope_rmse",
        ):
            lines.append(f"{metric}: {fmt(block[metric]['mean'], block[metric]['sd'])}")
        for ari_key in ("hard_ari", "within_ari", "cut_ari"):
            if ari_key in block:
                lines.append(f"{ari_key}: {fmt(block[ari_key]['mean'], block[ari_key]['sd'])}")
        if "oracle_mse" in block:
            lines.append(f"oracle_mse: {fmt(block['oracle_mse']['mean'], block['oracle_mse']['sd'])}")
            lines.append(
                f"oracle_within_mse: {fmt(block['oracle_within_mse']['mean'], block['oracle_within_mse']['sd'])}"
            )
        lines.append(
            f"selected k hard/within: {fmt(block['hard_k']['mean'], block['hard_k']['sd'])} / "
            f"{fmt(block['within_k']['mean'], block['within_k']['sd'])}; "
            f"CMI selected hard {block['hard_cmi_selected']}/{block['n_seeds']}, "
            f"within {block['within_cmi_selected']}/{block['n_seeds']}"
        )
        for name, stats in block["paired"].items():
            lines.append(f"{name}: {stats['mean']:+.3f} ± {stats['sd']:.3f}, t = {stats['t']:.2f}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("piecewise", "true"),
        ("piecewise_within", "true"),
        ("smooth", "true"),
        ("piecewise_shuffled", "shuffled"),
    ]
    started = time.time()
    runs = []
    for setting, graph_mode in jobs:
        for seed in range(args.seeds):
            run = evaluate_setting(setting, graph_mode, seed=1000 + seed)
            runs.append(run)
            print(
                f"{setting:20s} seed={seed} "
                f"global={run['global_mse']:.3f} smooth={run['smooth_mse']:.3f} "
                f"hard={run['hard_mse']:.3f} within={run['within_mse']:.3f} "
                f"cut={run['cut_mse']:.3f} k={run['hard_k']}/{run['within_k']}",
                flush=True,
            )
    elapsed = time.time() - started
    summary = aggregate(runs)
    (args.out / "runs.json").write_text(json.dumps(runs, indent=2))
    (args.out / "aggregate.json").write_text(json.dumps(summary, indent=2))
    text = render_summary(summary, elapsed, args.seeds)
    (args.out / "summary.md").write_text(text)
    print(text)
    print(f"elapsed_sec {elapsed:.1f}")


if __name__ == "__main__":
    main()
