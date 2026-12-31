#!/usr/bin/env python3
"""Idea 83: graph learning from local statistical relationships.

Non-spatial node graphs. Locality is the given graph, not coordinates.
A relationship fingerprint is a graph-local linear head: signed slopes of
the response on residualized features. The experiment asks whether linking
or grouping nodes by those fingerprints beats attribute similarity and the
given graph, on a task where attribute similarity and relationship
similarity disagree.

CPU, numpy only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


N_NODES = 1600
LATENT_DIM = 8
GRAPH_K = 14
N_GROUPS = 80
GROUP_SIZE = N_NODES // N_GROUPS
FEAT_DIM = 4
SLOPE = 1.6
NOISE = 0.45
TRAIN_FRAC = 0.70
FP_K = 10
LINK_K = 36
WITHIN_NOISE = 0.25
CENTER_SCALE = 6.0
RIDGE = 1e-2
KMEANS_ITERS = 25
KMEANS_RESTARTS = 4


def pairwise_sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    d = aa + bb - 2.0 * (a @ b.T)
    np.maximum(d, 0.0, out=d)
    return d


def knn_indices(dist: np.ndarray, k: int, exclude_self: bool) -> np.ndarray:
    n = dist.shape[0]
    kk = min(k + (1 if exclude_self else 0), n)
    part = np.argpartition(dist, kk - 1, axis=1)[:, :kk]
    row = np.arange(n)[:, None]
    order = np.argsort(dist[row, part], axis=1)
    idx = part[row, order]
    if exclude_self:
        # Drop self if present; otherwise drop the farthest of the k+1.
        cleaned = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            cand = idx[i]
            cand = cand[cand != i]
            if cand.size < k:
                # Rare: self was outside the k+1 nearest. Fall back to a full sort.
                full = np.argsort(dist[i])
                cand = full[full != i][:k]
            cleaned[i] = cand[:k]
        return cleaned
    return idx[:, :k]


def standardize_train(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    mu = x[train].mean(axis=0)
    sd = x[train].std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (x - mu) / sd


def ridge_fit(x: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    n, d = x.shape
    design = np.empty((n, d + 1), dtype=np.float64)
    design[:, 0] = 1.0
    design[:, 1:] = x
    xtx = design.T @ design
    xtx.flat[:: d + 2] += ridge
    xty = design.T @ y
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx, xty, rcond=None)[0]


def ridge_predict(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return beta[0] + x @ beta[1:]


def mse(yhat: np.ndarray, y: np.ndarray) -> float:
    err = yhat - y
    return float(np.mean(err * err))


def planted_groups() -> np.ndarray:
    """Equal abstract communities. Not a spatial partition."""
    return np.repeat(np.arange(N_GROUPS, dtype=np.int64), GROUP_SIZE)


def build_latent_knn_graph(rng: np.random.Generator, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """kNN graph on a separated latent context. Locality is embedding proximity, not a map."""
    n = groups.shape[0]
    centers = rng.normal(size=(N_GROUPS, LATENT_DIM)) * CENTER_SCALE
    z = centers[groups] + rng.normal(scale=WITHIN_NOISE, size=(n, LATENT_DIM))
    dist = pairwise_sqdist(z, z)
    np.fill_diagonal(dist, np.inf)
    nbrs = knn_indices(dist, GRAPH_K, exclude_self=False)
    return z, nbrs


def build_sbm_graph(rng: np.random.Generator, groups: np.ndarray, leaky: bool = False) -> np.ndarray:
    """Stochastic block graph. Communities are the only locality.

    Most edges stay inside a community. A minority of bridges keep the graph
    from being a disjoint union, so a purely local window is not an oracle.
    """
    n = groups.shape[0]
    adj = [set() for _ in range(n)]
    for g in range(N_GROUPS):
        members = np.flatnonzero(groups == g)
        m = members.size
        for a in range(m):
            # Each node draws several within-community partners.
            partners = rng.choice(members[members != members[a]], size=min(GRAPH_K, m - 1), replace=False)
            i = int(members[a])
            for j in partners:
                j = int(j)
                adj[i].add(j)
                adj[j].add(i)
    # Bridges ignore mechanism and attributes. The leaky graph adds enough of
    # them that a local window is no longer a pure mechanism sample.
    bridge_p = 0.85 if leaky else 0.35
    n_bridge = 3 if leaky else 1
    for i in range(n):
        if rng.random() < bridge_p:
            for _ in range(n_bridge):
                j = int(rng.integers(0, n))
                if j != i and groups[j] != groups[i]:
                    adj[i].add(j)
                    adj[j].add(i)
    nbrs = np.full((n, GRAPH_K), -1, dtype=np.int64)
    for i in range(n):
        cand = np.fromiter(adj[i], dtype=np.int64) if adj[i] else np.zeros(0, dtype=np.int64)
        same = cand[groups[cand] == groups[i]] if cand.size else cand
        other = cand[groups[cand] != groups[i]] if cand.size else cand
        # Prefer within-community neighbors, then bridges, then any same-community node.
        # On the leaky graph, keep bridge endpoints inside the neighbor list so
        # locality is visibly mixed.
        if leaky and other.size:
            n_other = min(other.size, max(1, GRAPH_K // 3))
            ordered = np.concatenate([other[:n_other], same, other[n_other:]])
        else:
            ordered = np.concatenate([same, other])
        if ordered.size < GRAPH_K:
            pool = np.flatnonzero(groups == groups[i])
            pool = pool[pool != i]
            rng.shuffle(pool)
            extra = [int(j) for j in pool if j not in set(ordered.tolist())]
            ordered = np.concatenate([ordered, np.asarray(extra, dtype=np.int64)])
        if ordered.size < GRAPH_K:
            ordered = np.resize(ordered, GRAPH_K)
        nbrs[i] = ordered[:GRAPH_K]
    return nbrs


def make_features(
    rng: np.random.Generator,
    attr_regime: np.ndarray,
    scale_regime: np.ndarray | None = None,
) -> np.ndarray:
    n = attr_regime.shape[0]
    x = np.empty((n, FEAT_DIM), dtype=np.float64)
    level = np.where(attr_regime == 1, 1.15, -1.15)
    # Within-community spread has to be wide enough for a local linear head.
    # The level gap still makes attribute regimes separable in the pooled sample.
    x[:, 0] = level + rng.normal(0.0, 0.72, size=n)
    x[:, 1] = level + rng.normal(0.0, 0.72, size=n)
    # Nuisance attributes follow the same attribute regime, so attribute
    # similarity is a real clustering and still independent of mechanism
    # in the disagree setting.
    x[:, 2] = level + rng.normal(0.0, 0.45, size=n)
    x[:, 3] = -0.6 * level + rng.normal(0.0, 0.45, size=n)
    if scale_regime is not None:
        scale = np.where(scale_regime == 1, 1.85, 0.55)
        x[:, 0] *= scale
        x[:, 1] *= scale
    return x


def make_response(
    rng: np.random.Generator,
    x: np.ndarray,
    mechanism: np.ndarray,
    slope: float = SLOPE,
    noise: float = NOISE,
) -> np.ndarray:
    sign = np.where(mechanism == 0, 1.0, -1.0)
    y = sign * (slope * x[:, 0] - slope * x[:, 1]) + rng.normal(0.0, noise, size=x.shape[0])
    return y


def local_linear_fingerprint(
    x: np.ndarray,
    y: np.ndarray,
    neighborhoods: list[np.ndarray],
    train_mask: np.ndarray,
    shuffle_y: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Graph-local linear head. Uses train labels inside the neighborhood only.

    Returns signed slopes (n, 2) and an unsigned local-dependence score (n, 2).
    The query node's own label is never used.
    """
    n = x.shape[0]
    slopes = np.zeros((n, 2), dtype=np.float64)
    dependence = np.zeros((n, 2), dtype=np.float64)
    y_used = y if shuffle_y is None else shuffle_y
    for i in range(n):
        idx = neighborhoods[i]
        idx = idx[train_mask[idx]]
        idx = idx[idx != i]
        if idx.size < 5:
            # Too few labeled neighbors for a local head. Leave the fingerprint at zero.
            continue
        xi = x[idx][:, :2]
        yi = y_used[idx]
        beta = ridge_fit(xi, yi, ridge=RIDGE)
        slopes[i] = beta[1:]
        # Unsigned local dependence: absolute correlation, the cheap local-CMI stand-in
        # for a Gaussian linear window. Direction is discarded on purpose.
        for j in range(2):
            xj = xi[:, j]
            if np.std(xj) < 1e-8 or np.std(yi) < 1e-8:
                dependence[i, j] = 0.0
            else:
                dependence[i, j] = abs(float(np.corrcoef(xj, yi)[0, 1]))
    return slopes, dependence


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = x.shape[0]
    best_inertia = np.inf
    best_labels = np.zeros(n, dtype=np.int64)
    best_centers = np.zeros((k, x.shape[1]), dtype=np.float64)
    for _ in range(KMEANS_RESTARTS):
        centers = np.empty((k, x.shape[1]), dtype=np.float64)
        centers[0] = x[int(rng.integers(0, n))]
        closest = np.sum((x - centers[0]) ** 2, axis=1)
        for c in range(1, k):
            probs = closest / max(closest.sum(), 1e-12)
            centers[c] = x[int(rng.choice(n, p=probs))]
            closest = np.minimum(closest, np.sum((x - centers[c]) ** 2, axis=1))
        labels = np.zeros(n, dtype=np.int64)
        for _it in range(KMEANS_ITERS):
            d = pairwise_sqdist(x, centers)
            labels = np.argmin(d, axis=1)
            new_centers = centers.copy()
            for c in range(k):
                members = labels == c
                if np.any(members):
                    new_centers[c] = x[members].mean(axis=0)
            if np.allclose(new_centers, centers):
                centers = new_centers
                break
            centers = new_centers
        inertia = float(np.sum((x - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centers = centers
    return best_labels, best_centers


def neighbor_purity(neighbor_ids: np.ndarray, mechanism: np.ndarray, query_mech: np.ndarray) -> float:
    same = mechanism[neighbor_ids] == query_mech[:, None]
    return float(np.mean(same))


def predict_from_neighbors(
    x: np.ndarray,
    y: np.ndarray,
    test: np.ndarray,
    neighbor_ids: np.ndarray,
) -> np.ndarray:
    yhat = np.empty(test.size, dtype=np.float64)
    for t, node in enumerate(test):
        idx = neighbor_ids[t]
        beta = ridge_fit(x[idx][:, :2], y[idx])
        yhat[t] = float(ridge_predict(beta, x[node : node + 1, :2])[0])
    return yhat


def label_mean_from_neighbors(y: np.ndarray, neighbor_ids: np.ndarray) -> np.ndarray:
    return y[neighbor_ids].mean(axis=1)


def grouped_predict(
    x: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    train_group: np.ndarray,
    test_group: np.ndarray,
) -> np.ndarray:
    yhat = np.empty(test.size, dtype=np.float64)
    models = {}
    for g in np.unique(train_group):
        members = train[train_group == g]
        if members.size < 5:
            models[int(g)] = ridge_fit(x[train][:, :2], y[train])
        else:
            models[int(g)] = ridge_fit(x[members][:, :2], y[members])
    fallback = ridge_fit(x[train][:, :2], y[train])
    for t, node in enumerate(test):
        beta = models.get(int(test_group[t]), fallback)
        yhat[t] = float(ridge_predict(beta, x[node : node + 1, :2])[0])
    return yhat


def knn_from_pool(query: np.ndarray, pool: np.ndarray, pool_ids: np.ndarray, k: int) -> np.ndarray:
    dist = pairwise_sqdist(query, pool)
    kk = min(k, pool.shape[0])
    part = np.argpartition(dist, kk - 1, axis=1)[:, :kk]
    row = np.arange(query.shape[0])[:, None]
    order = np.argsort(dist[row, part], axis=1)
    local = part[row, order]
    return pool_ids[local]


def graph_train_neighbors(
    neighborhoods: list[np.ndarray],
    train_mask: np.ndarray,
    test: np.ndarray,
    k: int,
) -> np.ndarray:
    out = np.empty((test.size, k), dtype=np.int64)
    train_ids = np.flatnonzero(train_mask)
    for t, node in enumerate(test):
        idx = neighborhoods[node]
        idx = idx[train_mask[idx]]
        idx = idx[idx != node]
        if idx.size >= k:
            out[t] = idx[:k]
        elif idx.size == 0:
            out[t] = train_ids[:k]
        else:
            reps = int(np.ceil(k / idx.size))
            out[t] = np.tile(idx, reps)[:k]
    return out


def run_setting(
    rng: np.random.Generator,
    graph_kind: str,
    regime: str,
) -> dict:
    n = N_NODES
    groups = planted_groups()
    # Features are needed before an attribute kNN graph. Build them first.
    if regime == "disagree":
        mechanism = rng.integers(0, 2, size=N_GROUPS)[groups]
        attr = rng.integers(0, 2, size=N_GROUPS)[groups]
        scale = None
    elif regime == "agree":
        attr = rng.integers(0, 2, size=N_GROUPS)[groups]
        mechanism = attr.copy()
        scale = None
    elif regime == "scale_confound":
        mechanism = np.zeros(n, dtype=np.int64)
        attr = rng.integers(0, 2, size=N_GROUPS)[groups]
        scale = rng.integers(0, 2, size=N_GROUPS)[groups]
    else:
        raise ValueError(regime)

    x_raw = make_features(rng, attr, scale)
    y = make_response(rng, x_raw, mechanism)

    if graph_kind == "latent_knn":
        _, nbrs = build_latent_knn_graph(rng, groups)
    elif graph_kind == "sbm":
        nbrs = build_sbm_graph(rng, groups, leaky=False)
    elif graph_kind == "sbm_leaky":
        nbrs = build_sbm_graph(rng, groups, leaky=True)
    elif graph_kind == "attribute_knn":
        # Standard graph when the practitioner only has features: kNN on attributes.
        # Built after a provisional split-free standardization so the graph is well-defined.
        x_graph = (x_raw - x_raw.mean(axis=0)) / np.where(x_raw.std(axis=0) < 1e-8, 1.0, x_raw.std(axis=0))
        dist = pairwise_sqdist(x_graph, x_graph)
        np.fill_diagonal(dist, np.inf)
        nbrs = knn_indices(dist, GRAPH_K, exclude_self=False)
    else:
        raise ValueError(graph_kind)
    # Local CMI / linear-head window: one hop on the observation graph.
    neighborhoods = [nbrs[i][nbrs[i] >= 0] for i in range(n)]

    x = x_raw
    # Standardize features with train statistics after the split, below.

    perm = rng.permutation(n)
    n_train = int(round(TRAIN_FRAC * n))
    train = np.sort(perm[:n_train])
    test = np.sort(perm[n_train:])
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train] = True

    x = standardize_train(x, train)
    y_mean = float(y[train].mean())
    y_std = float(y[train].std())
    if y_std < 1e-8:
        y_std = 1.0
    y_z = (y - y_mean) / y_std

    slopes, dependence = local_linear_fingerprint(x, y_z, neighborhoods, train_mask)
    shuffled = y_z.copy()
    shuffled[train] = rng.permutation(shuffled[train])
    slopes_shuf, _ = local_linear_fingerprint(
        x, y_z, neighborhoods, train_mask, shuffle_y=shuffled
    )

    # Fingerprint space: signed linear-head slopes. Standardize on train.
    fp = standardize_train(slopes, train)
    fp_shuf = standardize_train(slopes_shuf, train)
    dep = standardize_train(dependence, train)
    attr_space = x  # already train-standardized

    # Given-graph local linear head: the existing local algorithm.
    # The window stays at the fingerprint radius so the graph baseline is local,
    # not a disguised global pool.
    graph_nbrs = graph_train_neighbors(neighborhoods, train_mask, test, FP_K)
    # Attribute similarity.
    attr_nbrs = knn_from_pool(attr_space[test], attr_space[train], train, LINK_K)
    # Relationship linking.
    rel_nbrs = knn_from_pool(fp[test], fp[train], train, LINK_K)
    rel_shuf_nbrs = knn_from_pool(fp_shuf[test], fp_shuf[train], train, LINK_K)
    dep_nbrs = knn_from_pool(dep[test], dep[train], train, LINK_K)

    # Grouping: two relationship groups, matching the planted sign flip.
    # On the scale confound there is only one mechanism; two groups are still fit
    # so the procedure stays identical.
    _, centers = kmeans(fp[train], 2, rng)
    train_group = np.argmin(pairwise_sqdist(fp[train], centers), axis=1)
    test_group = np.argmin(pairwise_sqdist(fp[test], centers), axis=1)

    # Attribute grouping baseline: two clusters in attribute space.
    _, attr_centers = kmeans(attr_space[train], 2, rng)
    train_attr_group = np.argmin(pairwise_sqdist(attr_space[train], attr_centers), axis=1)
    test_attr_group = np.argmin(pairwise_sqdist(attr_space[test], attr_centers), axis=1)

    preds = {}
    global_beta = ridge_fit(x[train][:, :2], y[train])
    preds["global_ridge"] = ridge_predict(global_beta, x[test][:, :2])
    preds["given_graph_linear_head"] = predict_from_neighbors(x, y, test, graph_nbrs)
    preds["attribute_knn_linear_head"] = predict_from_neighbors(x, y, test, attr_nbrs)
    preds["relationship_link_linear_head"] = predict_from_neighbors(x, y, test, rel_nbrs)
    preds["relationship_group_linear_head"] = grouped_predict(
        x, y, train, test, train_group, test_group
    )
    preds["attribute_group_linear_head"] = grouped_predict(
        x, y, train, test, train_attr_group, test_attr_group
    )
    preds["unsigned_dependence_link"] = predict_from_neighbors(x, y, test, dep_nbrs)
    preds["shuffled_relationship_link"] = predict_from_neighbors(x, y, test, rel_shuf_nbrs)

    # Oracle: group by the planted mechanism. Ceiling, not a method.
    if regime != "scale_confound":
        preds["oracle_mechanism_group"] = grouped_predict(
            x, y, train, test, mechanism[train], mechanism[test]
        )
    else:
        preds["oracle_mechanism_group"] = preds["global_ridge"]

    # Label averaging: linking nodes and passing the outcome, without a linear head.
    preds["given_graph_label_mean"] = label_mean_from_neighbors(y, graph_nbrs)
    preds["attribute_label_mean"] = label_mean_from_neighbors(y, attr_nbrs)
    preds["relationship_label_mean"] = label_mean_from_neighbors(y, rel_nbrs)

    out = {
        "graph": graph_kind,
        "regime": regime,
        "mse": {name: mse(pred, y[test]) for name, pred in preds.items()},
        "purity": {
            "given_graph": neighbor_purity(graph_nbrs, mechanism, mechanism[test]),
            "attribute": neighbor_purity(attr_nbrs, mechanism, mechanism[test]),
            "relationship": neighbor_purity(rel_nbrs, mechanism, mechanism[test]),
            "unsigned_dependence": neighbor_purity(dep_nbrs, mechanism, mechanism[test]),
            "shuffled_relationship": neighbor_purity(rel_shuf_nbrs, mechanism, mechanism[test]),
        },
        "fingerprint_sign_accuracy": float(
            np.mean(np.sign(slopes[test][:, 0]) == np.where(mechanism[test] == 0, 1.0, -1.0))
        )
        if regime != "scale_confound"
        else float(np.mean(slopes[test][:, 0] > 0)),
    }

    if regime == "scale_confound":
        # Do unsigned dependence and signed slopes track the scale regime?
        scale_test = scale[test]
        out["scale_alignment"] = {
            "unsigned_dependence": float(
                abs(np.corrcoef(dependence[test].mean(axis=1), scale_test)[0, 1])
            ),
            "signed_slope_magnitude": float(
                abs(np.corrcoef(np.abs(slopes[test]).mean(axis=1), scale_test)[0, 1])
            ),
        }
    return out


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Positive delta means a has larger MSE than b, so b is better."""
    d = a - b
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if d.size > 1 else 0.0
    if d.size > 1 and sd > 0:
        t = mean / (sd / np.sqrt(d.size))
    else:
        t = 0.0
    return {"delta": mean, "sd": sd, "t": float(t), "n": int(d.size)}


def summarize(runs: list[dict]) -> dict:
    summary = {}
    keys = sorted({(r["graph"], r["regime"]) for r in runs})
    for graph, regime in keys:
        subset = [r for r in runs if r["graph"] == graph and r["regime"] == regime]
        methods = subset[0]["mse"].keys()
        mse_table = {}
        for m in methods:
            vals = np.asarray([r["mse"][m] for r in subset], dtype=np.float64)
            mse_table[m] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
        purity_table = {}
        for m in subset[0]["purity"]:
            vals = np.asarray([r["purity"][m] for r in subset], dtype=np.float64)
            purity_table[m] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
        sign_acc = np.asarray([r["fingerprint_sign_accuracy"] for r in subset])
        block = {
            "mse": mse_table,
            "purity": purity_table,
            "fingerprint_sign_accuracy": {
                "mean": float(sign_acc.mean()),
                "sd": float(sign_acc.std(ddof=1)),
            },
            "contrasts": {},
        }
        rel = np.asarray([r["mse"]["relationship_link_linear_head"] for r in subset])
        rel_g = np.asarray([r["mse"]["relationship_group_linear_head"] for r in subset])
        attr = np.asarray([r["mse"]["attribute_knn_linear_head"] for r in subset])
        graph_m = np.asarray([r["mse"]["given_graph_linear_head"] for r in subset])
        shuf = np.asarray([r["mse"]["shuffled_relationship_link"] for r in subset])
        block["contrasts"]["attribute_minus_relationship_link"] = paired_stats(attr, rel)
        block["contrasts"]["given_graph_minus_relationship_link"] = paired_stats(graph_m, rel)
        block["contrasts"]["attribute_minus_relationship_group"] = paired_stats(attr, rel_g)
        block["contrasts"]["given_graph_minus_relationship_group"] = paired_stats(graph_m, rel_g)
        block["contrasts"]["shuffled_minus_relationship_link"] = paired_stats(shuf, rel)
        if "scale_alignment" in subset[0]:
            for name in subset[0]["scale_alignment"]:
                vals = np.asarray([r["scale_alignment"][name] for r in subset])
                block.setdefault("scale_alignment", {})[name] = {
                    "mean": float(vals.mean()),
                    "sd": float(vals.std(ddof=1)),
                }
        summary[f"{graph}/{regime}"] = block
    return summary


def render_markdown(summary: dict, elapsed: float, seeds: int) -> str:
    lines = [
        "# Idea 83 experiment summary",
        "",
        f"seeds: {seeds}",
        f"elapsed_sec: {elapsed:.1f}",
        "",
    ]
    for key, block in summary.items():
        lines.append(f"## {key}")
        lines.append("")
        lines.append("| method | test MSE |")
        lines.append("|---|---:|")
        for method, stats in block["mse"].items():
            lines.append(f"| {method} | {stats['mean']:.4f} ± {stats['sd']:.4f} |")
        lines.append("")
        lines.append("| neighborhood | mechanism purity |")
        lines.append("|---|---:|")
        for method, stats in block["purity"].items():
            lines.append(f"| {method} | {stats['mean']:.3f} ± {stats['sd']:.3f} |")
        lines.append("")
        acc = block["fingerprint_sign_accuracy"]
        lines.append(
            f"fingerprint sign accuracy: {acc['mean']:.3f} ± {acc['sd']:.3f}"
        )
        lines.append("")
        for name, stats in block["contrasts"].items():
            lines.append(
                f"- {name}: delta {stats['delta']:.4f} ± {stats['sd']:.4f}, t = {stats['t']:.2f}"
            )
        if "scale_alignment" in block:
            lines.append("")
            for name, stats in block["scale_alignment"].items():
                lines.append(
                    f"- scale alignment {name}: {stats['mean']:.3f} ± {stats['sd']:.3f}"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=83)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    settings = [
        ("latent_knn", "disagree"),
        ("latent_knn", "agree"),
        ("latent_knn", "scale_confound"),
        ("sbm", "disagree"),
        ("sbm", "agree"),
        ("sbm_leaky", "disagree"),
        ("attribute_knn", "disagree"),
        ("attribute_knn", "agree"),
    ]
    runs = []
    t0 = time.time()
    for s in range(args.seeds):
        seed = args.seed0 + s
        for graph_kind, regime in settings:
            graph_offset = {"latent_knn": 0, "sbm": 17, "sbm_leaky": 29, "attribute_knn": 41}[graph_kind]
            regime_offset = {"disagree": 0, "agree": 3, "scale_confound": 5}[regime]
            rng = np.random.default_rng(seed * 1009 + graph_offset + regime_offset)
            result = run_setting(rng, graph_kind, regime)
            result["seed"] = seed
            runs.append(result)
            print(
                f"seed {seed} {graph_kind}/{regime} "
                f"rel={result['mse']['relationship_link_linear_head']:.4f} "
                f"attr={result['mse']['attribute_knn_linear_head']:.4f} "
                f"graph={result['mse']['given_graph_linear_head']:.4f}",
                flush=True,
            )
    elapsed = time.time() - t0
    summary = summarize(runs)
    payload = {
        "seeds": args.seeds,
        "seed0": args.seed0,
        "elapsed_sec": elapsed,
        "n_nodes": N_NODES,
        "graph_k": GRAPH_K,
        "fp_k": FP_K,
        "fp_k_note": "ordered graph neighborhood, train labels only",
        "link_k": LINK_K,
        "summary": summary,
        "runs": runs,
    }
    (args.out / "runs.json").write_text(json.dumps(payload, indent=2))
    (args.out / "summary.md").write_text(render_markdown(summary, elapsed, args.seeds))
    print(f"elapsed_sec {elapsed:.1f}", flush=True)
    print(render_markdown(summary, elapsed, args.seeds))


if __name__ == "__main__":
    main()
