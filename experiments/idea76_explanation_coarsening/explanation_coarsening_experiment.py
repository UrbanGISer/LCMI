#!/usr/bin/env python3
"""Idea 76: does explanation-preserving coarsening beat ordinary coarsening?

Non-spatial stochastic block graphs. Local explanations are linear-head slopes
fit in graph neighborhoods (the locality used by local CMI), not geographic
windows. Each coarsening is lifted back to the fine graph. We score held-out
prediction and recovery of the fine-graph local slopes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

N_PER_HALF = 64
N_HALVES = 8
N = N_PER_HALF * N_HALVES  # 512
P_HALF = 0.30
P_PAIR = 0.012
P_OUT = 0.003
NOISE = 0.40
NUISANCE_SLOPE = 0.35
RIDGE = 1e-2
MIN_TRAIN = 8
TRAIN_FRAC = 0.70
N_EIG = 8
# Rare cross edges become coarse edges. An unweighted coarse 1-hop head then
# mixes slope regimes. Keep neighbors whose coarse weight is local.
COARSE_WEIGHT_FRAC = 0.20
MIN_COARSE_NEIGHBORS = 3
# Crossed: the two halves of a spectral community carry different slopes.
CROSSED_SLOPES = np.array([1.6, -1.4, 1.1, -0.6, 0.4, -1.2, 1.8, 0.5])
# Aligned: slope is constant on each spectral community.
ALIGNED_SLOPES = np.array([1.6, 1.6, 1.1, 1.1, -1.2, -1.2, 0.5, 0.5])


def half_ids():
    return np.repeat(np.arange(N_HALVES), N_PER_HALF)


def community_ids():
    return half_ids() // 2


def make_graph(rng: np.random.Generator) -> np.ndarray:
    h = half_ids()
    c = community_ids()
    same_half = h[:, None] == h[None, :]
    same_comm = c[:, None] == c[None, :]
    p = np.full((N, N), P_OUT)
    p[same_comm & ~same_half] = P_PAIR
    p[same_half] = P_HALF
    np.fill_diagonal(p, 0.0)
    a = (rng.random((N, N)) < p).astype(np.float64)
    a = np.triu(a, 1)
    a = a + a.T
    # Keep the graph connected enough for neighborhoods: attach isolates.
    deg = a.sum(axis=1)
    isolates = np.where(deg == 0)[0]
    for i in isolates:
        j = int(rng.integers(0, N))
        if j == i:
            j = (j + 1) % N
        a[i, j] = a[j, i] = 1.0
    return a


def smooth_slopes(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Graph-smooth slope field that is not aligned with the planted blocks."""
    signal = rng.normal(size=N)
    deg = np.maximum(adj.sum(axis=1), 1.0)
    for _ in range(6):
        signal = 0.25 * signal + 0.75 * (adj @ signal) / deg
    signal = (signal - signal.mean()) / (signal.std() + 1e-12)
    return 1.45 * np.tanh(signal)


def make_data(rng: np.random.Generator, beta: np.ndarray):
    x = rng.normal(size=N)
    z = rng.normal(size=N)
    y = beta * x + NUISANCE_SLOPE * z + NOISE * rng.normal(size=N)
    return x, z, y, beta


def split_nodes(rng: np.random.Generator):
    perm = rng.permutation(N)
    n_train = int(TRAIN_FRAC * N)
    train = np.zeros(N, dtype=bool)
    train[perm[:n_train]] = True
    return train


def neighborhoods(adj: np.ndarray):
    n = adj.shape[0]
    nbrs = [np.flatnonzero(adj[i] > 0) for i in range(n)]
    two = []
    for i in range(n):
        seen = np.zeros(n, dtype=bool)
        seen[i] = True
        frontier = [i]
        for _ in range(2):
            nxt = []
            for u in frontier:
                for v in nbrs[u]:
                    if not seen[v]:
                        seen[v] = True
                        nxt.append(v)
            frontier = nxt
        two.append(np.flatnonzero(seen))
    one = [np.unique(np.concatenate(([i], nbrs[i]))) for i in range(n)]
    return one, two


def ridge_fit(design: np.ndarray, target: np.ndarray, ridge: float):
    xtx = design.T @ design
    xtx.flat[:: xtx.shape[0] + 1] += ridge
    # Intercept is not penalized.
    xtx[0, 0] -= ridge
    try:
        coef = np.linalg.solve(xtx, design.T @ target)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
    return coef


def local_linear_heads(x, z, y, train, one_hop, two_hop):
    """Local slopes of x and z, using training nodes in a graph neighborhood."""
    slopes = np.zeros((N, 2))
    intercepts = np.zeros(N)
    used = np.zeros(N, dtype=int)
    for i in range(N):
        nodes = one_hop[i]
        nodes = nodes[train[nodes]]
        if nodes.size < 4:
            nodes = two_hop[i]
            nodes = nodes[train[nodes]]
        if nodes.size < 4:
            nodes = np.flatnonzero(train)
        design = np.column_stack([np.ones(nodes.size), x[nodes], z[nodes]])
        coef = ridge_fit(design, y[nodes], RIDGE)
        intercepts[i] = coef[0]
        slopes[i] = coef[1:]
        used[i] = nodes.size
    return intercepts, slopes, used


def spectral_embedding(adj: np.ndarray, k: int) -> np.ndarray:
    deg = adj.sum(axis=1)
    deg = np.maximum(deg, 1e-12)
    inv_sqrt = 1.0 / np.sqrt(deg)
    lap = np.eye(N) - (inv_sqrt[:, None] * adj * inv_sqrt[None, :])
    evals, evecs = np.linalg.eigh(lap)
    # Skip the trivial near-zero eigenvector.
    emb = evecs[:, 1 : k + 1]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return emb / norms


def kmeans(points: np.ndarray, k: int, rng: np.random.Generator, rounds: int = 25):
    n = points.shape[0]
    k = min(k, n)
    centers = points[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(rounds):
        dist = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)
        for j in range(k):
            members = points[labels == j]
            if members.size == 0:
                centers[j] = points[rng.integers(0, n)]
            else:
                centers[j] = members.mean(axis=0)
    # Relabel to 0..k_used-1 with no empty holes.
    remap = {old: new for new, old in enumerate(np.unique(labels))}
    labels = np.array([remap[v] for v in labels], dtype=int)
    return labels


def cluster_means(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    k = int(labels.max()) + 1
    out = np.zeros((k, values.shape[1]))
    counts = np.bincount(labels, minlength=k).astype(np.float64)
    for d in range(values.shape[1]):
        out[:, d] = np.bincount(labels, weights=values[:, d], minlength=k)
    counts = np.maximum(counts, 1.0)
    return out / counts[:, None]


def greedy_contract(adj, signal, target, rng, max_size):
    """Multi-level greedy contraction. Cost is the signal distance of a cluster pair."""
    labels = np.arange(N)
    n_clusters = N
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal[:, None]
    while n_clusters > target:
        means = cluster_means(signal, labels)
        sizes = np.bincount(labels, minlength=n_clusters)
        # Cluster adjacency from fine edges.
        rows, cols = np.where(np.triu(adj, 1) > 0)
        a = labels[rows]
        b = labels[cols]
        pair_w = {}
        for u, v in zip(a, b):
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            pair_w[key] = pair_w.get(key, 0.0) + 1.0
        if not pair_w:
            break
        scored = []
        for (u, v), w in pair_w.items():
            if sizes[u] + sizes[v] > max_size:
                continue
            diff = means[u] - means[v]
            # Variation cost, lightly preferring stronger boundaries to stay unmerged.
            cost = float(diff @ diff) / max(w, 1.0)
            scored.append((cost, rng.random(), u, v))
        if not scored:
            # Relax the size cap rather than stopping above the target.
            max_size *= 2
            continue
        scored.sort()
        taken = np.zeros(n_clusters, dtype=bool)
        parent = np.arange(n_clusters)
        merges = 0
        for _, _, u, v in scored:
            if n_clusters - merges <= target:
                break
            if taken[u] or taken[v]:
                continue
            if sizes[u] + sizes[v] > max_size:
                continue
            parent[v] = u
            taken[u] = taken[v] = True
            sizes[u] += sizes[v]
            merges += 1
        if merges == 0:
            break
        # Compress labels.
        roots = []
        remap = {}
        new_labels = np.empty(N, dtype=int)
        for i, lab in enumerate(labels):
            r = lab
            while parent[r] != r:
                r = parent[r]
            if r not in remap:
                remap[r] = len(remap)
            new_labels[i] = remap[r]
        labels = new_labels
        n_clusters = int(labels.max()) + 1
    return labels


def random_contract(adj, target, rng, max_size):
    signal = rng.normal(size=(N, 1))
    return greedy_contract(adj, signal, target, rng, max_size)


def coarsen(method, adj, emb, slopes, y, train, target, rng):
    max_size = max(4, int(np.ceil(1.6 * N / target)))
    if method == "spectral":
        return kmeans(emb, target, rng)
    if method == "variation":
        return greedy_contract(adj, emb, target, rng, max_size)
    if method == "response_variation":
        # Ordinary supervised variation: contract where the response is similar.
        # Test labels are unused.
        signal = np.where(train, y, np.nan)
        fill = np.nanmean(signal)
        signal = np.where(np.isnan(signal), fill, signal)
        return greedy_contract(adj, signal, target, rng, max_size)
    if method == "explanation":
        return greedy_contract(adj, slopes, target, rng, max_size)
    if method == "random":
        return random_contract(adj, target, rng, max_size)
    raise ValueError(method)


def coarse_graph(adj, labels):
    k = int(labels.max()) + 1
    coarse = np.zeros((k, k))
    rows, cols = np.where(np.triu(adj, 1) > 0)
    for i, j in zip(rows, cols):
        a, b = labels[i], labels[j]
        if a == b:
            continue
        coarse[a, b] += 1.0
        coarse[b, a] += 1.0
    return coarse


def fit_coarse_heads(x, z, y, train, labels):
    k = int(labels.max()) + 1
    coarse_x = np.zeros(k)
    coarse_z = np.zeros(k)
    coarse_y = np.zeros(k)
    coarse_train = np.zeros(k, dtype=bool)
    for c in range(k):
        members = np.flatnonzero((labels == c) & train)
        if members.size == 0:
            members = np.flatnonzero(labels == c)
            coarse_train[c] = False
        else:
            coarse_train[c] = True
        coarse_x[c] = x[members].mean()
        coarse_z[c] = z[members].mean()
        coarse_y[c] = y[members].mean()
    adj_c = coarse_graph_from_labels(labels)
    slopes = np.zeros((k, 2))
    intercepts = np.zeros(k)
    neigh_sizes = []
    for c in range(k):
        weights = adj_c[c].copy()
        weights[c] = 0.0
        peak = float(weights.max()) if weights.size else 0.0
        if peak > 0:
            nbr = np.flatnonzero(weights >= COARSE_WEIGHT_FRAC * peak)
            if nbr.size < MIN_COARSE_NEIGHBORS:
                order = np.argsort(-weights)
                nbr = order[weights[order] > 0][:MIN_COARSE_NEIGHBORS]
        else:
            nbr = np.array([], dtype=int)
        nodes = np.unique(np.concatenate(([c], nbr)))
        nodes = nodes[coarse_train[nodes]]
        neigh_sizes.append(int(nodes.size))
        if nodes.size < 3:
            nodes = np.flatnonzero(coarse_train)
        design = np.column_stack([np.ones(nodes.size), coarse_x[nodes], coarse_z[nodes]])
        coef = ridge_fit(design, coarse_y[nodes], RIDGE)
        intercepts[c] = coef[0]
        slopes[c] = coef[1:]
    fit_coarse_heads.last_neighborhood = float(np.mean(neigh_sizes))
    return intercepts, slopes, coarse_train


# Filled per call; kept module-level only to avoid threading adj through every helper.
_LABELS_FOR_GRAPH = None
_ADJ_FOR_GRAPH = None


def coarse_graph_from_labels(labels):
    return coarse_graph(_ADJ_FOR_GRAPH, labels)


def lift_and_score(x, z, y, beta, train, fine_slopes, fine_intercepts, labels, c_intercepts, c_slopes):
    test = ~train
    lifted_slope = c_slopes[labels, 0]
    lifted_intercept = c_intercepts[labels]
    # Lift the coarse linear head back to fine nodes and evaluate it on fine features.
    pred = lifted_intercept + c_slopes[labels, 0] * x + c_slopes[labels, 1] * z
    fine_pred = fine_intercepts + fine_slopes[:, 0] * x + fine_slopes[:, 1] * z
    slope_rmse_true = float(np.sqrt(np.mean((lifted_slope - beta) ** 2)))
    slope_rmse_fine = float(np.sqrt(np.mean((lifted_slope - fine_slopes[:, 0]) ** 2)))
    sign_acc = float(np.mean(np.sign(lifted_slope) == np.sign(beta)))
    # Mixed supernodes: fine nodes whose cluster contains more than one true slope.
    mixed = 0
    k = int(labels.max()) + 1
    cluster_true = np.zeros(N)
    cluster_fine = np.zeros(N)
    for c in range(k):
        members = labels == c
        cluster_true[members] = beta[members].mean()
        cluster_fine[members] = fine_slopes[members, 0].mean()
        if np.ptp(beta[members]) > 1e-8:
            mixed += int(np.sum(members))
    return {
        "test_mse": float(np.mean((pred[test] - y[test]) ** 2)),
        "fine_test_mse": float(np.mean((fine_pred[test] - y[test]) ** 2)),
        "slope_rmse_true": slope_rmse_true,
        "slope_rmse_fine": slope_rmse_fine,
        "sign_acc": sign_acc,
        "mixed_node_frac": mixed / N,
        "partition_true_rmse": float(np.sqrt(np.mean((cluster_true - beta) ** 2))),
        "partition_fine_rmse": float(np.sqrt(np.mean((cluster_fine - fine_slopes[:, 0]) ** 2))),
        "n_coarse": k,
        "fine_slope_rmse_true": float(np.sqrt(np.mean((fine_slopes[:, 0] - beta) ** 2))),
        "fine_sign_acc": float(np.mean(np.sign(fine_slopes[:, 0]) == np.sign(beta))),
    }


def run_seed(seed: int, regime: str, targets):
    global _ADJ_FOR_GRAPH
    rng = np.random.default_rng(seed)
    adj = make_graph(rng)
    _ADJ_FOR_GRAPH = adj
    if regime == "smooth":
        beta = smooth_slopes(adj, rng)
    elif regime == "crossed":
        beta = CROSSED_SLOPES[half_ids()]
    else:
        beta = ALIGNED_SLOPES[half_ids()]
    x, z, y, _ = make_data(rng, beta)
    train = split_nodes(rng)
    one, two = neighborhoods(adj)
    fine_intercepts, fine_slopes, used = local_linear_heads(x, z, y, train, one, two)
    emb = spectral_embedding(adj, N_EIG)
    methods = ["random", "spectral", "variation", "response_variation", "explanation"]
    out = {
        "seed": seed,
        "regime": regime,
        "mean_neighborhood": float(np.mean(used)),
        "fine_slope_rmse_true": float(np.sqrt(np.mean((fine_slopes[:, 0] - beta) ** 2))),
        "fine_sign_acc": float(np.mean(np.sign(fine_slopes[:, 0]) == np.sign(beta))),
        "rows": [],
    }
    for target in targets:
        for method in methods:
            labels = coarsen(method, adj, emb, fine_slopes, y, train, target, rng)
            c_intercepts, c_slopes, _ = fit_coarse_heads(x, z, y, train, labels)
            scored = lift_and_score(
                x, z, y, beta, train, fine_slopes, fine_intercepts, labels, c_intercepts, c_slopes
            )
            scored["coarse_neighborhood"] = float(fit_coarse_heads.last_neighborhood)
            scored["method"] = method
            scored["target"] = target
            out["rows"].append(scored)
    return out


def paired_t(diffs: np.ndarray) -> float:
    diffs = np.asarray(diffs, dtype=np.float64)
    if diffs.size < 2 or np.allclose(diffs, diffs[0]):
        return float("nan")
    se = diffs.std(ddof=1) / np.sqrt(diffs.size)
    if se == 0:
        return float("nan")
    return float(diffs.mean() / se)


def summarize(runs):
    lines = []
    regimes = sorted({r["regime"] for r in runs})
    targets = sorted({row["target"] for r in runs for row in r["rows"]})
    methods = ["random", "spectral", "variation", "response_variation", "explanation"]
    summary = {"regimes": {}}
    for regime in regimes:
        sub = [r for r in runs if r["regime"] == regime]
        summary["regimes"][regime] = {
            "fine_slope_rmse_true": mean_std([r["fine_slope_rmse_true"] for r in sub]),
            "fine_sign_acc": mean_std([r["fine_sign_acc"] for r in sub]),
            "mean_neighborhood": mean_std([r["mean_neighborhood"] for r in sub]),
            "targets": {},
        }
        lines.append(f"## regime = {regime}")
        lines.append(
            "fine local-head slope RMSE vs true: "
            + fmt(summary["regimes"][regime]["fine_slope_rmse_true"])
        )
        lines.append(
            "fine local-head sign accuracy: "
            + fmt(summary["regimes"][regime]["fine_sign_acc"])
        )
        lines.append(
            "mean training nodes in the local neighborhood: "
            + fmt(summary["regimes"][regime]["mean_neighborhood"])
        )
        for target in targets:
            lines.append("")
            lines.append(f"### target coarse size {target}")
            preview = [
                row
                for r in sub
                for row in r["rows"]
                if row["method"] == methods[0] and row["target"] == target
            ]
            lines.append("fine-graph local head test MSE: " + fmt(mean_std([row["fine_test_mse"] for row in preview])))
            lines.append("")
            lines.append(
                "| method | test MSE | slope RMSE vs true | slope RMSE vs fine head | sign acc | mixed-node frac | partition RMSE | coarse nbr |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            bucket = {}
            for method in methods:
                rows = [
                    row
                    for r in sub
                    for row in r["rows"]
                    if row["method"] == method and row["target"] == target
                ]
                stats = {
                    key: mean_std([row[key] for row in rows])
                    for key in [
                        "test_mse",
                        "slope_rmse_true",
                        "slope_rmse_fine",
                        "sign_acc",
                        "mixed_node_frac",
                        "partition_true_rmse",
                        "n_coarse",
                        "fine_test_mse",
                        "coarse_neighborhood",
                    ]
                }
                bucket[method] = {"stats": stats, "rows": rows}
                lines.append(
                    "| {method} | {test_mse} | {slope_rmse_true} | {slope_rmse_fine} | {sign_acc} | {mixed} | {n_coarse} |".format(
                        method=method,
                        test_mse=fmt(stats["test_mse"]),
                        slope_rmse_true=fmt(stats["slope_rmse_true"]),
                        slope_rmse_fine=fmt(stats["slope_rmse_fine"]),
                        sign_acc=fmt(stats["sign_acc"]),
                        mixed=fmt(stats["mixed_node_frac"]),
                        n_coarse=fmt(stats["partition_true_rmse"]),
                    )
                    + " "
                    + fmt(stats["coarse_neighborhood"])
                    + " |"
                )
            # Paired contrasts: explanation minus each ordinary baseline. Negative means explanation is better.
            contrasts = {}
            base_rows = {
                method: [row for r in sub for row in r["rows"] if row["method"] == method and row["target"] == target]
                for method in methods
            }
            for baseline in ["spectral", "variation", "response_variation", "random"]:
                for metric in ["test_mse", "slope_rmse_true", "slope_rmse_fine"]:
                    diffs = np.array(
                        [
                            e[metric] - b[metric]
                            for e, b in zip(base_rows["explanation"], base_rows[baseline])
                        ]
                    )
                    contrasts[f"{baseline}:{metric}"] = {
                        "mean_diff": float(diffs.mean()),
                        "t": paired_t(diffs),
                    }
            bucket["contrasts"] = contrasts
            lines.append("")
            lines.append("explanation minus baseline (negative = explanation better):")
            for key, val in contrasts.items():
                lines.append(f"- {key}: diff {val['mean_diff']:.4f}, t {val['t']:.2f}")
            summary["regimes"][regime]["targets"][str(target)] = {
                method: bucket[method]["stats"] for method in methods
            }
            summary["regimes"][regime]["targets"][str(target)]["contrasts"] = contrasts
            summary["regimes"][regime]["targets"][str(target)]["fine_test_mse"] = bucket["spectral"]["stats"][
                "fine_test_mse"
            ]
    return "\n".join(lines) + "\n", summary


def mean_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1) if arr.size > 1 else 0.0)}


def fmt(stat):
    return f"{stat['mean']:.3f} ± {stat['std']:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=0)
    parser.add_argument("--targets", type=int, nargs="+", default=[64, 32])
    args = parser.parse_args()
    t0 = time.time()
    runs = []
    for regime in ["aligned", "crossed", "smooth"]:
        for s in range(args.seed0, args.seed0 + args.seeds):
            runs.append(run_seed(s, regime, args.targets))
            print(f"finished regime={regime} seed={s}", flush=True)
    elapsed = time.time() - t0
    text, summary = summarize(runs)
    summary["elapsed_sec"] = elapsed
    summary["seeds"] = args.seeds
    summary["n"] = N
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "runs.json").write_text(json.dumps({"runs": runs, "summary": summary}, indent=2))
    header = (
        f"# Idea 76 explanation-preserving coarsening\n\n"
        f"seeds={args.seeds}, n={N}, CPU seconds={elapsed:.1f}\n\n"
    )
    (out_dir / "summary.md").write_text(header + text)
    print(header + text)
    print(f"elapsed_sec={elapsed:.2f}")


if __name__ == "__main__":
    main()
