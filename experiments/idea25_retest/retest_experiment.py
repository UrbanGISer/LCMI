#!/usr/bin/env python3
"""Retest of idea 25: can graph-local linear heads recover local effects from coarse observations?

Non-spatial graphs only. Fine nodes carry (x, z). Coarse observations are bag
means of y. The candidate extension of Learning from Aggregate Observations
replaces the single function f(x) with graph-local linear heads.

Baselines required by the retest:
- ecological regression on bag means
- Learning from Aggregate Observations with one function
- a local linear head that sees fine labels

The previous rank test is not repeated as the verdict. This script checks
whether local-head LAO is numerically the same estimator as grouped
ecological regression / LAO with locality interactions, whether graph
smoothness or signal reconstruction adds a recovery route, and whether
local CMI can be computed from coarse observations.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


SEEDS = (2501, 2502, 2503, 2504, 2505, 2506, 2507, 2508)
PIECEWISE_SLOPES = np.array([1.60, 1.20, 0.80, 0.40, -0.40, -0.80, -1.20, -1.60])
SMOOTH_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
RECON_MUS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--communities", type=int, default=8)
    p.add_argument("--community-size", type=int, default=64)
    p.add_argument("--p-in", type=float, default=0.22)
    p.add_argument("--p-out", type=float, default=0.008)
    p.add_argument("--weak-p-in", type=float, default=0.045)
    p.add_argument("--weak-p-out", type=float, default=0.020)
    p.add_argument("--noise", type=float, default=0.30)
    p.add_argument("--gamma", type=float, default=0.55)
    p.add_argument("--rff-dim", type=int, default=48)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    return p.parse_args()


def sbm_graph(labels: np.ndarray, p_in: float, p_out: float, rng: np.random.Generator) -> np.ndarray:
    n = labels.size
    same = labels[:, None] == labels[None, :]
    probs = np.where(same, p_in, p_out)
    upper = np.triu(rng.random((n, n)) < probs, 1)
    adj = upper + upper.T
    np.fill_diagonal(adj, 0.0)
    return adj.astype(np.float64)


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator, n_init: int = 8, n_iter: int = 40) -> np.ndarray:
    n = x.shape[0]
    best_labels = None
    best_inertia = np.inf
    for _ in range(n_init):
        centers = x[rng.choice(n, size=k, replace=False)].copy()
        labels = np.zeros(n, dtype=int)
        for _ in range(n_iter):
            dist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = dist.argmin(axis=1)
            new_centers = centers.copy()
            for c in range(k):
                members = x[labels == c]
                new_centers[c] = members.mean(axis=0) if members.size else x[rng.integers(n)]
            if np.allclose(new_centers, centers):
                centers = new_centers
                break
            centers = new_centers
        inertia = float(((x - centers[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


def laplacian_eigh(adj: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    deg = adj.sum(axis=1)
    lap = np.diag(deg) - adj
    evals, evecs = np.linalg.eigh(lap)
    scale = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    norm_lap = np.eye(adj.shape[0]) - (scale[:, None] * adj * scale[None, :])
    _, norm_vecs = np.linalg.eigh(norm_lap)
    return lap, evecs, norm_vecs


def spectral_communities(norm_vecs: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    embed = norm_vecs[:, :k]
    norms = np.linalg.norm(embed, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return kmeans(embed / norms, k, rng)


def clustering_accuracy(true: np.ndarray, pred: np.ndarray) -> float:
    k = int(max(true.max(), pred.max()) + 1)
    contingency = np.zeros((k, k), dtype=int)
    for t, p in zip(true, pred):
        contingency[int(t), int(p)] += 1
    used_true: set[int] = set()
    used_pred: set[int] = set()
    matched = 0
    order = sorted(
        ((contingency[i, j], i, j) for i in range(k) for j in range(k)),
        reverse=True,
    )
    for count, i, j in order:
        if i in used_true or j in used_pred:
            continue
        used_true.add(i)
        used_pred.add(j)
        matched += int(count)
        if len(used_true) == k:
            break
    return matched / true.size


def community_windows(groups: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(groups == groups[i]) for i in range(groups.size)]


def make_bags(labels: np.ndarray, bag_size: int, aligned: bool, rng: np.random.Generator) -> list[np.ndarray]:
    n_communities = int(labels.max() + 1)
    bags: list[np.ndarray] = []
    if aligned:
        for c in range(n_communities):
            nodes = np.flatnonzero(labels == c)
            rng.shuffle(nodes)
            if nodes.size % bag_size:
                raise ValueError("community size must be divisible by bag size")
            for start in range(0, nodes.size, bag_size):
                bags.append(nodes[start : start + bag_size])
        return bags
    if bag_size % 2:
        raise ValueError("mixed bags need even bag size")
    half = bag_size // 2
    for pair in range(n_communities // 2):
        left = np.flatnonzero(labels == 2 * pair)
        right = np.flatnonzero(labels == 2 * pair + 1)
        rng.shuffle(left)
        rng.shuffle(right)
        for start in range(0, left.size, half):
            bags.append(np.concatenate([left[start : start + half], right[start : start + half]]))
    return bags


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def sign_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.sign(pred) == np.sign(truth)))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.nanstd(a) < 1e-12 or np.nanstd(b) < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def residualize(v: np.ndarray, covar: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(v.size), covar])
    coef, *_ = np.linalg.lstsq(design, v, rcond=None)
    return v - design @ coef


def gaussian_cmi(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    rx = residualize(x, z)
    ry = residualize(y, z)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return 0.0
    rho = float(np.clip(np.corrcoef(rx, ry)[0, 1], -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - rho * rho))


def window_cmi(windows: list[np.ndarray], x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    out = np.zeros(len(windows))
    for i, members in enumerate(windows):
        out[i] = gaussian_cmi(x[members], y[members], z[members])
    return out


def community_cmi(groups: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    out = np.zeros(int(groups.max() + 1))
    for g in range(out.size):
        members = groups == g
        out[g] = gaussian_cmi(x[members], y[members], z[members])
    return out


def community_abs_beta(groups: np.ndarray, beta: np.ndarray) -> np.ndarray:
    out = np.zeros(int(groups.max() + 1))
    for g in range(out.size):
        out[g] = float(np.mean(np.abs(beta[groups == g])))
    return out


def fit_linear(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coef


def ecological_regression(bags: list[np.ndarray], x: np.ndarray, z: np.ndarray, y_bag: np.ndarray) -> np.ndarray:
    design = np.array([[1.0, x[nodes].mean(), z[nodes].mean()] for nodes in bags])
    return fit_linear(design, y_bag)


def lao_linear(bags: list[np.ndarray], x: np.ndarray, z: np.ndarray, y_bag: np.ndarray) -> np.ndarray:
    # Bag-mean prediction of a linear function equals the ecological design.
    rows = []
    for nodes in bags:
        rows.append([1.0, x[nodes].mean(), z[nodes].mean()])
    return fit_linear(np.asarray(rows), y_bag)


def rff_features(x: np.ndarray, z: np.ndarray, rng: np.random.Generator, dim: int) -> np.ndarray:
    raw = np.column_stack([x, z])
    weights = rng.normal(size=(2, dim))
    bias = rng.uniform(0.0, 2.0 * np.pi, size=dim)
    phi = np.sqrt(2.0 / dim) * np.cos(raw @ weights + bias)
    return np.column_stack([np.ones(x.size), x, z, phi]), weights, bias


def apply_rff(x: np.ndarray, z: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    raw = np.column_stack([x, z])
    dim = weights.shape[1]
    phi = np.sqrt(2.0 / dim) * np.cos(raw @ weights + bias)
    return np.column_stack([np.ones(x.size), x, z, phi])


def lao_rff(
    bags: list[np.ndarray],
    x: np.ndarray,
    z: np.ndarray,
    y_bag: np.ndarray,
    rng: np.random.Generator,
    dim: int,
) -> np.ndarray:
    feats, weights, bias = rff_features(x, z, rng, dim)
    bag_feats = np.vstack([feats[nodes].mean(axis=0) for nodes in bags])
    gram = bag_feats.T @ bag_feats + 1e-3 * np.eye(bag_feats.shape[1])
    coef = np.linalg.solve(gram, bag_feats.T @ y_bag)
    step = 1e-3
    plus = apply_rff(x + step, z, weights, bias) @ coef
    minus = apply_rff(x - step, z, weights, bias) @ coef
    return (plus - minus) / (2.0 * step)


def aggregated_design(bags: list[np.ndarray], groups: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    n_groups = int(groups.max() + 1)
    design = np.zeros((len(bags), 3 * n_groups), dtype=np.float64)
    for b, nodes in enumerate(bags):
        weight = 1.0 / nodes.size
        for g in range(n_groups):
            members = nodes[groups[nodes] == g]
            if members.size == 0:
                continue
            design[b, 3 * g] = weight * members.size
            design[b, 3 * g + 1] = weight * x[members].sum()
            design[b, 3 * g + 2] = weight * z[members].sum()
    return design


def local_lao(bags: list[np.ndarray], groups: np.ndarray, x: np.ndarray, z: np.ndarray, y_bag: np.ndarray) -> np.ndarray:
    design = aggregated_design(bags, groups, x, z)
    theta = fit_linear(design, y_bag)
    return theta[1::3][groups]


def lao_interactions(
    bags: list[np.ndarray], groups: np.ndarray, x: np.ndarray, z: np.ndarray, y_bag: np.ndarray
) -> np.ndarray:
    n_groups = int(groups.max() + 1)
    rows = []
    for nodes in bags:
        row = []
        weight = 1.0 / nodes.size
        for g in range(n_groups):
            members = nodes[groups[nodes] == g]
            row.extend(
                [
                    weight * members.size,
                    weight * x[members].sum() if members.size else 0.0,
                    weight * z[members].sum() if members.size else 0.0,
                ]
            )
        rows.append(row)
    theta = fit_linear(np.asarray(rows), y_bag)
    return theta[1::3][groups]


def grouped_ecological(
    bags: list[np.ndarray], labels: np.ndarray, x: np.ndarray, z: np.ndarray, y_bag: np.ndarray
) -> np.ndarray | None:
    n_groups = int(labels.max() + 1)
    slopes = np.zeros(n_groups)
    for g in range(n_groups):
        rows = []
        target = []
        for nodes, yb in zip(bags, y_bag):
            if np.all(labels[nodes] == g):
                rows.append([1.0, x[nodes].mean(), z[nodes].mean()])
                target.append(yb)
        if len(rows) == 0:
            return None
        coef = fit_linear(np.asarray(rows), np.asarray(target))
        slopes[g] = coef[1]
    return slopes[labels]


def community_heads(groups: np.ndarray, x: np.ndarray, z: np.ndarray, y: np.ndarray) -> np.ndarray:
    slopes = np.zeros(groups.size)
    for g in range(int(groups.max() + 1)):
        members = groups == g
        design = np.column_stack([np.ones(int(members.sum())), x[members], z[members]])
        coef = fit_linear(design, y[members])
        slopes[members] = coef[1]
    return slopes


def hop_heads(windows: list[np.ndarray], x: np.ndarray, z: np.ndarray, y: np.ndarray) -> np.ndarray:
    slopes = np.zeros(x.size)
    for i, members in enumerate(windows):
        if members.size < 4:
            members = np.arange(x.size)
        design = np.column_stack([np.ones(members.size), x[members], z[members]])
        coef = fit_linear(design, y[members])
        slopes[i] = coef[1]
    return slopes


def bag_operator(bags: list[np.ndarray], n: int) -> np.ndarray:
    op = np.zeros((len(bags), n), dtype=np.float64)
    for b, nodes in enumerate(bags):
        op[b, nodes] = 1.0 / nodes.size
    return op


def smooth_heads(
    bags: list[np.ndarray],
    x: np.ndarray,
    z: np.ndarray,
    y_bag: np.ndarray,
    lap: np.ndarray,
    lam: float,
) -> np.ndarray:
    n = x.size
    op = bag_operator(bags, n)
    # y_i = alpha + beta_i x_i + gamma z_i
    design = np.zeros((len(bags), n + 2), dtype=np.float64)
    design[:, 0] = 1.0
    design[:, 1] = op @ z
    design[:, 2:] = op * x[None, :]
    penalty = np.zeros((n + 2, n + 2), dtype=np.float64)
    penalty[2:, 2:] = lap + 1e-6 * np.eye(n)
    gram = design.T @ design + lam * penalty + 1e-8 * np.eye(n + 2)
    theta = np.linalg.solve(gram, design.T @ y_bag)
    return theta[2:]


def select_smooth_lambda(
    bags: list[np.ndarray], x: np.ndarray, z: np.ndarray, y_bag: np.ndarray, lap: np.ndarray
) -> tuple[float, np.ndarray]:
    n_bags = len(bags)
    folds = min(4, n_bags)
    best_lam = SMOOTH_LAMBDAS[0]
    best_err = np.inf
    indices = np.arange(n_bags)
    for lam in SMOOTH_LAMBDAS:
        errs = []
        for fold in range(folds):
            test = indices[fold::folds]
            train = np.setdiff1d(indices, test)
            if train.size == 0 or test.size == 0:
                continue
            train_bags = [bags[i] for i in train]
            beta = smooth_heads(train_bags, x, z, y_bag[train], lap, lam)
            # Refit alpha, gamma on train bags given beta, then score held-out bags.
            op = bag_operator(train_bags, x.size)
            fitted = op @ (beta * x)
            design = np.column_stack([np.ones(train.size), op @ z])
            ag = fit_linear(design, y_bag[train] - fitted)
            pred = []
            for i in test:
                nodes = bags[i]
                pred.append(ag[0] + ag[1] * z[nodes].mean() + np.mean(beta[nodes] * x[nodes]))
            errs.append(float(np.mean((np.asarray(pred) - y_bag[test]) ** 2)))
        mean_err = float(np.mean(errs)) if errs else np.inf
        if mean_err < best_err:
            best_err = mean_err
            best_lam = lam
    beta = smooth_heads(bags, x, z, y_bag, lap, best_lam)
    return best_lam, beta


def reconstruct_signal(bags: list[np.ndarray], y_bag: np.ndarray, lap: np.ndarray, mu: float) -> np.ndarray:
    n = lap.shape[0]
    op = bag_operator(bags, n)
    gram = op.T @ op + mu * lap + 1e-6 * np.eye(n)
    return np.linalg.solve(gram, op.T @ y_bag)


def select_recon_mu(
    bags: list[np.ndarray], y_bag: np.ndarray, lap: np.ndarray
) -> tuple[float, np.ndarray]:
    n_bags = len(bags)
    folds = min(4, n_bags)
    best_mu = RECON_MUS[0]
    best_err = np.inf
    indices = np.arange(n_bags)
    for mu in RECON_MUS:
        errs = []
        for fold in range(folds):
            test = indices[fold::folds]
            train = np.setdiff1d(indices, test)
            if train.size == 0 or test.size == 0:
                continue
            y_hat = reconstruct_signal([bags[i] for i in train], y_bag[train], lap, mu)
            pred = np.array([y_hat[bags[i]].mean() for i in test])
            errs.append(float(np.mean((pred - y_bag[test]) ** 2)))
        mean_err = float(np.mean(errs)) if errs else np.inf
        if mean_err < best_err:
            best_err = mean_err
            best_mu = mu
    return best_mu, reconstruct_signal(bags, y_bag, lap, best_mu)


def bag_fit_r2(bags: list[np.ndarray], pred_node: np.ndarray, y_bag: np.ndarray) -> float:
    fitted = np.array([pred_node[nodes].mean() for nodes in bags])
    denom = float(np.sum((y_bag - y_bag.mean()) ** 2))
    if denom < 1e-12:
        return 1.0
    return float(1.0 - np.sum((y_bag - fitted) ** 2) / denom)


def metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    return {
        "rmse": rmse(pred, truth),
        "sign": sign_accuracy(pred, truth),
        "abs_spearman": spearman(np.abs(pred), np.abs(truth)),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan"), float("nan")
    std = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
    return float(finite.mean()), std


def paired_t(a: list[float], b: list[float]) -> tuple[float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean = float(diff.mean())
    if diff.size < 2 or diff.std(ddof=1) == 0:
        return mean, float("inf") if mean != 0 else 0.0
    tstat = mean / (diff.std(ddof=1) / np.sqrt(diff.size))
    return mean, float(tstat)


def make_response(
    kind: str,
    labels: np.ndarray,
    evecs: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    gamma: float,
    noise: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if kind == "piecewise":
        beta = PIECEWISE_SLOPES[labels]
    elif kind == "smooth":
        field = evecs[:, 1] + 0.6 * evecs[:, 2]
        field = field - field.mean()
        scale = field.std()
        beta = 1.15 * field / (scale if scale > 0 else 1.0)
    else:
        raise ValueError(kind)
    y = beta * x + gamma * z + rng.normal(scale=noise, size=x.size)
    return beta, y


def run_regime(
    *,
    kind: str,
    coarsening: str,
    labels: np.ndarray,
    graph_groups: np.ndarray,
    adj: np.ndarray,
    lap: np.ndarray,
    evecs: np.ndarray,
    windows: list[np.ndarray],
    x: np.ndarray,
    z: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> dict:
    beta, y = make_response(kind, labels, evecs, x, z, args.gamma, args.noise, rng)
    if coarsening == "fine":
        bags = make_bags(labels, 16, True, rng)
    elif coarsening == "coarse":
        bags = make_bags(labels, 64, True, rng)
    elif coarsening == "mixed":
        bags = make_bags(labels, 16, False, rng)
    else:
        raise ValueError(coarsening)
    y_bag = np.array([y[nodes].mean() for nodes in bags])

    eco = ecological_regression(bags, x, z, y_bag)
    lao = lao_linear(bags, x, z, y_bag)
    eco_node = np.full(x.size, eco[1])
    lao_node = np.full(x.size, lao[1])
    rff_node = lao_rff(bags, x, z, y_bag, rng, args.rff_dim)

    local_graph = local_lao(bags, graph_groups, x, z, y_bag)
    local_oracle = local_lao(bags, labels, x, z, y_bag)
    interact = lao_interactions(bags, labels, x, z, y_bag)
    grouped = grouped_ecological(bags, labels, x, z, y_bag)

    fine_comm = community_heads(labels, x, z, y)
    fine_hop = hop_heads(windows, x, z, y)

    lam, smooth = select_smooth_lambda(bags, x, z, y_bag, lap)
    mu, y_hat = select_recon_mu(bags, y_bag, lap)
    recon_hop = hop_heads(windows, x, z, y_hat)
    recon_comm = community_heads(labels, x, z, y_hat)

    # Local CMI uses graph-community windows. Coarse observations supply only
    # bag means, so the coarse CMI fields broadcast or reconstruct y first.
    y_broadcast = np.zeros(x.size)
    for nodes, yb in zip(bags, y_bag):
        y_broadcast[nodes] = yb
    cmi_fine = community_cmi(graph_groups, x, y, z)
    cmi_recon = community_cmi(graph_groups, x, y_hat, z)
    cmi_broadcast = community_cmi(graph_groups, x, y_broadcast, z)
    abs_beta_comm = community_abs_beta(graph_groups, beta)

    local_pred = np.zeros(x.size)
    # Reconstruct a node prediction from recovered local slopes only for bag fit.
    # Use community intercepts from the same aggregated fit.
    design = aggregated_design(bags, graph_groups, x, z)
    theta = fit_linear(design, y_bag)
    for g in range(int(graph_groups.max() + 1)):
        members = graph_groups == g
        local_pred[members] = theta[3 * g] + theta[3 * g + 1] * x[members] + theta[3 * g + 2] * z[members]

    out = {
        "kind": kind,
        "coarsening": coarsening,
        "n_bags": len(bags),
        "eco_slope": float(eco[1]),
        "lao_slope": float(lao[1]),
        "eco_lao_slope_gap": float(abs(eco[1] - lao[1])),
        "local_interact_gap": float(np.max(np.abs(local_oracle - interact))),
        "grouped_eco_gap": None if grouped is None else float(np.max(np.abs(local_oracle - grouped))),
        "smooth_lambda": lam,
        "recon_mu": mu,
        "y_recon_rmse": rmse(y_hat, y),
        "y_true_roughness": float(y @ lap @ y / y.size),
        "beta_roughness": float(beta @ lap @ beta / beta.size),
        "local_bag_r2": bag_fit_r2(bags, local_pred, y_bag),
        "cmi_fine_spearman": spearman(cmi_fine, abs_beta_comm),
        "cmi_recon_spearman": spearman(cmi_recon, abs_beta_comm),
        "cmi_broadcast_spearman": spearman(cmi_broadcast, abs_beta_comm),
        "methods": {
            "eco": metrics(eco_node, beta),
            "lao_linear": metrics(lao_node, beta),
            "lao_rff": metrics(rff_node, beta),
            "local_lao_graph": metrics(local_graph, beta),
            "local_lao_oracle": metrics(local_oracle, beta),
            "smooth_heads": metrics(smooth, beta),
            "signal_then_hop": metrics(recon_hop, beta),
            "signal_then_comm": metrics(recon_comm, beta),
            "fine_community": metrics(fine_comm, beta),
            "fine_hop": metrics(fine_hop, beta),
        },
    }
    return out


def run_seed(seed: int, args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(args.communities), args.community_size)
    n = labels.size
    adj = sbm_graph(labels, args.p_in, args.p_out, rng)
    lap, evecs, norm_vecs = laplacian_eigh(adj)
    graph_groups = spectral_communities(norm_vecs, args.communities, rng)
    windows = community_windows(graph_groups)
    x = rng.normal(size=n)
    z = rng.normal(size=n)

    weak_adj = sbm_graph(labels, args.weak_p_in, args.weak_p_out, rng)
    _, _, weak_vecs = laplacian_eigh(weak_adj)
    weak_groups = spectral_communities(weak_vecs, args.communities, rng)

    result = {
        "seed": seed,
        "cluster_acc": clustering_accuracy(labels, graph_groups),
        "weak_cluster_acc": clustering_accuracy(labels, weak_groups),
        "mean_window": float(np.mean([w.size for w in windows])),
        "window_purity": float(
            np.mean([np.mean(labels[w] == labels[i]) for i, w in enumerate(windows)])
        ),
        "regimes": {},
    }
    specs = [
        ("piecewise", "fine"),
        ("piecewise", "coarse"),
        ("piecewise", "mixed"),
        ("smooth", "fine"),
        ("smooth", "coarse"),
    ]
    for kind, coarsening in specs:
        result["regimes"][f"{kind}_{coarsening}"] = run_regime(
            kind=kind,
            coarsening=coarsening,
            labels=labels,
            graph_groups=graph_groups,
            adj=adj,
            lap=lap,
            evecs=evecs,
            windows=windows,
            x=x,
            z=z,
            args=args,
            rng=rng,
        )

    # Weak graph uses the same piecewise fine-bag observations. Only the
    # locality partition changes.
    fine = result["regimes"]["piecewise_fine"]
    beta, y = make_response(
        "piecewise", labels, evecs, x, z, args.gamma, args.noise, np.random.default_rng(seed + 10000)
    )
    bags = make_bags(labels, 16, True, np.random.default_rng(seed + 20000))
    y_bag = np.array([y[nodes].mean() for nodes in bags])
    weak_local = local_lao(bags, weak_groups, x, z, y_bag)
    strong_local = local_lao(bags, graph_groups, x, z, y_bag)
    result["weak_graph"] = {
        "weak_rmse": rmse(weak_local, beta),
        "strong_rmse": rmse(strong_local, beta),
        "fine_rmse": rmse(community_heads(labels, x, z, y), beta),
        "piecewise_fine_local_rmse": fine["methods"]["local_lao_graph"]["rmse"],
    }
    return result


def collect(runs: list[dict], regime: str, method: str, key: str = "rmse") -> list[float]:
    return [r["regimes"][regime]["methods"][method][key] for r in runs]


def summarize(runs: list[dict]) -> dict:
    regimes = list(runs[0]["regimes"])
    methods = list(runs[0]["regimes"][regimes[0]]["methods"])
    summary: dict = {
        "n_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "cluster_acc": mean_std([r["cluster_acc"] for r in runs]),
        "weak_cluster_acc": mean_std([r["weak_cluster_acc"] for r in runs]),
        "mean_window": mean_std([r["mean_window"] for r in runs]),
        "window_purity": mean_std([r["window_purity"] for r in runs]),
        "weak_graph": {
            "weak_rmse": mean_std([r["weak_graph"]["weak_rmse"] for r in runs]),
            "strong_rmse": mean_std([r["weak_graph"]["strong_rmse"] for r in runs]),
            "fine_rmse": mean_std([r["weak_graph"]["fine_rmse"] for r in runs]),
            "weak_minus_strong": paired_t(
                [r["weak_graph"]["weak_rmse"] for r in runs],
                [r["weak_graph"]["strong_rmse"] for r in runs],
            ),
        },
        "regimes": {},
    }
    for regime in regimes:
        block = {
            "n_bags": runs[0]["regimes"][regime]["n_bags"],
            "eco_lao_slope_gap": mean_std([r["regimes"][regime]["eco_lao_slope_gap"] for r in runs]),
            "local_interact_gap": mean_std([r["regimes"][regime]["local_interact_gap"] for r in runs]),
            "grouped_eco_gap": mean_std(
                [
                    r["regimes"][regime]["grouped_eco_gap"]
                    for r in runs
                    if r["regimes"][regime]["grouped_eco_gap"] is not None
                ]
            ),
            "smooth_lambda": mean_std([r["regimes"][regime]["smooth_lambda"] for r in runs]),
            "recon_mu": mean_std([r["regimes"][regime]["recon_mu"] for r in runs]),
            "y_recon_rmse": mean_std([r["regimes"][regime]["y_recon_rmse"] for r in runs]),
            "y_true_roughness": mean_std([r["regimes"][regime]["y_true_roughness"] for r in runs]),
            "beta_roughness": mean_std([r["regimes"][regime]["beta_roughness"] for r in runs]),
            "local_bag_r2": mean_std([r["regimes"][regime]["local_bag_r2"] for r in runs]),
            "cmi_fine_spearman": mean_std([r["regimes"][regime]["cmi_fine_spearman"] for r in runs]),
            "cmi_recon_spearman": mean_std([r["regimes"][regime]["cmi_recon_spearman"] for r in runs]),
            "cmi_broadcast_spearman": mean_std(
                [r["regimes"][regime]["cmi_broadcast_spearman"] for r in runs]
            ),
            "methods": {},
        }
        for method in methods:
            block["methods"][method] = {
                "rmse": mean_std(collect(runs, regime, method, "rmse")),
                "sign": mean_std(collect(runs, regime, method, "sign")),
                "abs_spearman": mean_std(collect(runs, regime, method, "abs_spearman")),
            }
        local = collect(runs, regime, "local_lao_graph")
        block["local_minus_eco"] = paired_t(local, collect(runs, regime, "eco"))
        block["local_minus_lao"] = paired_t(local, collect(runs, regime, "lao_linear"))
        block["local_minus_rff"] = paired_t(local, collect(runs, regime, "lao_rff"))
        block["local_minus_fine_hop"] = paired_t(local, collect(runs, regime, "fine_hop"))
        block["local_minus_fine_community"] = paired_t(local, collect(runs, regime, "fine_community"))
        block["local_minus_smooth"] = paired_t(local, collect(runs, regime, "smooth_heads"))
        block["smooth_minus_eco"] = paired_t(
            collect(runs, regime, "smooth_heads"), collect(runs, regime, "eco")
        )
        block["smooth_minus_fine_community"] = paired_t(
            collect(runs, regime, "smooth_heads"), collect(runs, regime, "fine_community")
        )
        block["signal_minus_fine_community"] = paired_t(
            collect(runs, regime, "signal_then_comm"), collect(runs, regime, "fine_community")
        )
        block["oracle_minus_graph"] = paired_t(
            collect(runs, regime, "local_lao_oracle"), collect(runs, regime, "local_lao_graph")
        )
        summary["regimes"][regime] = block

    summary["piecewise_coarse_minus_fine_local"] = paired_t(
        collect(runs, "piecewise_coarse", "local_lao_graph"),
        collect(runs, "piecewise_fine", "local_lao_graph"),
    )
    summary["smooth_coarse_minus_fine_smooth"] = paired_t(
        collect(runs, "smooth_coarse", "smooth_heads"),
        collect(runs, "smooth_fine", "smooth_heads"),
    )
    return summary


def fmt(pair: tuple[float, float], digits: int = 3) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def write_summary(path: Path, summary: dict, elapsed: float) -> None:
    lines = [
        "# Idea 25 retest",
        "",
        f"seeds: {summary['seeds']}",
        f"cluster accuracy: {fmt(summary['cluster_acc'])}",
        f"weak-graph cluster accuracy: {fmt(summary['weak_cluster_acc'])}",
        f"mean graph-community window: {fmt(summary['mean_window'], 1)}",
        f"window purity: {fmt(summary['window_purity'])}",
        f"elapsed_s: {elapsed:.2f}",
        "",
        "## weak graph, piecewise fine bags",
        f"strong local-LAO RMSE: {fmt(summary['weak_graph']['strong_rmse'])}",
        f"weak local-LAO RMSE: {fmt(summary['weak_graph']['weak_rmse'])}",
        f"fine community-head RMSE: {fmt(summary['weak_graph']['fine_rmse'])}",
        (
            "weak minus strong: "
            f"{summary['weak_graph']['weak_minus_strong'][0]:.3f}, "
            f"t={summary['weak_graph']['weak_minus_strong'][1]:.2f}"
        ),
        "",
    ]
    for name, block in summary["regimes"].items():
        lines.append(f"## {name}")
        lines.append(f"bags {block['n_bags']}")
        lines.append(f"eco vs LAO-linear slope gap: {fmt(block['eco_lao_slope_gap'], 6)}")
        lines.append(f"local-LAO vs LAO-interactions gap: {fmt(block['local_interact_gap'], 6)}")
        lines.append(f"local-LAO vs grouped ecological gap: {fmt(block['grouped_eco_gap'], 6)}")
        lines.append(f"smooth lambda: {fmt(block['smooth_lambda'], 4)}")
        lines.append(f"recon mu: {fmt(block['recon_mu'], 4)}")
        lines.append(f"y reconstruction RMSE: {fmt(block['y_recon_rmse'])}")
        lines.append(
            f"roughness y {fmt(block['y_true_roughness'])}; roughness beta {fmt(block['beta_roughness'])}"
        )
        lines.append(f"local-LAO bag R^2: {fmt(block['local_bag_r2'])}")
        lines.append(
            "CMI Spearman: "
            f"fine {fmt(block['cmi_fine_spearman'])}; "
            f"recon {fmt(block['cmi_recon_spearman'])}; "
            f"broadcast {fmt(block['cmi_broadcast_spearman'])}"
        )
        for method, vals in block["methods"].items():
            lines.append(
                f"{method}: RMSE {fmt(vals['rmse'])}; sign {fmt(vals['sign'])}; "
                f"|slope| Spearman {fmt(vals['abs_spearman'])}"
            )
        for key in (
            "local_minus_eco",
            "local_minus_lao",
            "local_minus_rff",
            "local_minus_fine_hop",
            "local_minus_fine_community",
            "local_minus_smooth",
            "smooth_minus_eco",
            "smooth_minus_fine_community",
            "signal_minus_fine_community",
            "oracle_minus_graph",
        ):
            delta, tstat = block[key]
            lines.append(f"{key}: {delta:.3f}, t={tstat:.2f}")
        lines.append("")
    d1, t1 = summary["piecewise_coarse_minus_fine_local"]
    d2, t2 = summary["smooth_coarse_minus_fine_smooth"]
    lines.append(f"piecewise_coarse_minus_fine_local: {d1:.3f}, t={t1:.2f}")
    lines.append(f"smooth_coarse_minus_fine_smooth: {d2:.3f}, t={t2:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    runs = [run_seed(seed, args) for seed in SEEDS]
    elapsed = time.perf_counter() - t0
    summary = summarize(runs)
    summary["elapsed_s"] = elapsed
    (args.out / "runs.json").write_text(
        json.dumps({"runs": runs, "summary": summary}, indent=2), encoding="utf-8"
    )
    write_summary(args.out / "summary.md", summary, elapsed)
    print((args.out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
