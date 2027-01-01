#!/usr/bin/env python3
"""When are local linear-head effects recoverable from coarse graph observations?

Non-spatial stochastic block model. Fine nodes carry (x, z). Coarse
observations are bag means of y. The graph supplies locality: a local
linear head is shared inside a graph community.

The recoverability condition tested here is the rank of the aggregated
local design. A community head (alpha, beta, gamma) needs at least three
aligned coarse bags. Recovery is compared with coarse regression and with
a local head that sees fine labels.

This is not a partial-identification interval experiment and not a
coarse-to-fine GNN retrofit.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


REGIMES = {
    # 4 aligned bags per community: local design can have full rank.
    "fine_aligned": {"bag_size": 16, "aligned": True},
    # 2 aligned bags per community: each head has 3 parameters and 2 bags.
    "two_bags": {"bag_size": 32, "aligned": True},
    # 1 aligned bag per community: one coarse mean cannot identify a head.
    "one_bag": {"bag_size": 64, "aligned": True},
    # Same bag count as fine_aligned, but each bag mixes two communities.
    "fine_mixed": {"bag_size": 16, "aligned": False},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--communities", type=int, default=8)
    p.add_argument("--community-size", type=int, default=64)
    p.add_argument("--p-in", type=float, default=0.22)
    p.add_argument("--p-out", type=float, default=0.008)
    p.add_argument("--noise", type=float, default=0.30)
    p.add_argument("--gamma", type=float, default=0.55)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    return p.parse_args()


def community_slopes(n_communities: int) -> np.ndarray:
    if n_communities != 8:
        raise ValueError("slope pattern is defined for 8 communities")
    return np.array([1.60, 1.20, 0.80, 0.40, -0.40, -0.80, -1.20, -1.60])


def sbm_graph(labels: np.ndarray, p_in: float, p_out: float, rng: np.random.Generator) -> np.ndarray:
    n = labels.size
    same = labels[:, None] == labels[None, :]
    probs = np.where(same, p_in, p_out)
    upper = np.triu(rng.random((n, n)) < probs, 1)
    adj = upper + upper.T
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


def spectral_communities(adj: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    deg = adj.sum(axis=1)
    deg[deg == 0] = 1.0
    scale = 1.0 / np.sqrt(deg)
    lap = np.eye(adj.shape[0]) - (scale[:, None] * adj * scale[None, :])
    _, vecs = np.linalg.eigh(lap)
    embed = vecs[:, :k]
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


def design_diagnostics(design: np.ndarray) -> dict:
    singular = np.linalg.svd(design, compute_uv=False)
    # SVD returns only min(rows, cols) values. Missing column directions are zeros.
    if singular.size < design.shape[1]:
        singular = np.concatenate([singular, np.zeros(design.shape[1] - singular.size)])
    tol = float(singular[0] * max(design.shape) * np.finfo(float).eps)
    rank = int((singular > tol).sum())
    sigma_min = float(singular[-1]) if singular.size else 0.0
    cond = float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")
    return {
        "rank": rank,
        "n_rows": int(design.shape[0]),
        "n_cols": int(design.shape[1]),
        "sigma_min": sigma_min,
        "cond": cond,
        "full_rank": bool(rank == design.shape[1]),
    }


def fit_heads(design: np.ndarray, y_bag: np.ndarray) -> np.ndarray:
    theta, *_ = np.linalg.lstsq(design, y_bag, rcond=None)
    return theta


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def sign_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.sign(pred) == np.sign(truth)))


def coarse_regression(bags: list[np.ndarray], x: np.ndarray, z: np.ndarray, y_bag: np.ndarray) -> np.ndarray:
    design = np.array([[1.0, x[nodes].mean(), z[nodes].mean()] for nodes in bags])
    coef, *_ = np.linalg.lstsq(design, y_bag, rcond=None)
    return coef


def fine_label_slopes(groups: np.ndarray, x: np.ndarray, z: np.ndarray, y: np.ndarray) -> np.ndarray:
    slopes = np.zeros(int(groups.max() + 1))
    for g in range(slopes.size):
        members = groups == g
        design = np.column_stack([np.ones(int(members.sum())), x[members], z[members]])
        coef, *_ = np.linalg.lstsq(design, y[members], rcond=None)
        slopes[g] = coef[1]
    return slopes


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


def local_cmi(groups: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    out = np.zeros(int(groups.max() + 1))
    for g in range(out.size):
        members = groups == g
        out[g] = gaussian_cmi(x[members], y[members], z[members])
    return out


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


def map_group_values(true_labels: np.ndarray, groups: np.ndarray, values: np.ndarray) -> np.ndarray:
    mapped = np.zeros(int(true_labels.max() + 1))
    for c in range(mapped.size):
        members = true_labels == c
        labels, counts = np.unique(groups[members], return_counts=True)
        mapped[c] = values[labels[counts.argmax()]]
    return mapped


def run_seed(seed: int, args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(args.communities), args.community_size)
    n = labels.size
    adj = sbm_graph(labels, args.p_in, args.p_out, rng)
    graph_groups = spectral_communities(adj, args.communities, rng)
    cluster_acc = clustering_accuracy(labels, graph_groups)

    x = rng.normal(size=n)
    z = rng.normal(size=n)
    beta = community_slopes(args.communities)
    y = beta[labels] * x + args.gamma * z + rng.normal(scale=args.noise, size=n)
    true_node = beta[labels]
    abs_beta = np.abs(beta)

    fine_slopes = fine_label_slopes(labels, x, z, y)
    fine_node = fine_slopes[labels]
    fine_cmi = local_cmi(labels, x, y, z)

    result = {
        "seed": seed,
        "cluster_acc": cluster_acc,
        "fine_label_rmse": rmse(fine_node, true_node),
        "fine_label_sign": sign_accuracy(fine_node, true_node),
        "fine_label_cmi_spearman": spearman(fine_cmi, abs_beta),
        "regimes": {},
    }

    for name, spec in REGIMES.items():
        bags = make_bags(labels, spec["bag_size"], spec["aligned"], rng)
        y_bag = np.array([y[nodes].mean() for nodes in bags])
        design_graph = aggregated_design(bags, graph_groups, x, z)
        design_true = aggregated_design(bags, labels, x, z)
        theta_graph = fit_heads(design_graph, y_bag)
        theta_true = fit_heads(design_true, y_bag)
        graph_slopes = theta_graph[1::3]
        true_group_slopes = theta_true[1::3]
        graph_node = graph_slopes[graph_groups]
        oracle_node = true_group_slopes[labels]
        mapped_graph_slopes = map_group_values(labels, graph_groups, graph_slopes)

        coarse_coef = coarse_regression(bags, x, z, y_bag)
        coarse_node = np.full(n, coarse_coef[1])
        # A recovered linear surface is an exact function of (x, z), so Gaussian
        # local CMI saturates. Rank recovered |beta| instead. Local CMI itself
        # needs fine y and is reported on the fine-label window.

        bags_per_community = args.community_size / spec["bag_size"] if spec["aligned"] else None
        result["regimes"][name] = {
            "n_bags": len(bags),
            "bags_per_community": bags_per_community,
            "diag_true": design_diagnostics(design_true),
            "diag_graph": design_diagnostics(design_graph),
            "coarse_slope": float(coarse_coef[1]),
            "rmse": {
                "coarse": rmse(coarse_node, true_node),
                "graph_local": rmse(graph_node, true_node),
                "oracle_group": rmse(oracle_node, true_node),
                "fine_label": rmse(fine_node, true_node),
            },
            "sign_acc": {
                "coarse": sign_accuracy(coarse_node, true_node),
                "graph_local": sign_accuracy(graph_node, true_node),
                "oracle_group": sign_accuracy(oracle_node, true_node),
                "fine_label": sign_accuracy(fine_node, true_node),
            },
            "slope_abs_spearman": {
                "fine_label": spearman(np.abs(fine_slopes), abs_beta),
                "graph_local": spearman(np.abs(mapped_graph_slopes), abs_beta),
                "oracle_group": spearman(np.abs(true_group_slopes), abs_beta),
                "coarse": spearman(np.abs(coarse_node[: beta.size]), abs_beta),
            },
            "bag_fit_r2": float(
                1.0
                - np.sum((y_bag - design_graph @ theta_graph) ** 2) / np.sum((y_bag - y_bag.mean()) ** 2)
            ),
        }
    return result


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan"), float("nan")
    finite = arr[np.isfinite(arr)]
    std = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
    return float(finite.mean()), std


def paired_t(a: list[float], b: list[float]) -> tuple[float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean = float(diff.mean())
    if diff.size < 2 or diff.std(ddof=1) == 0:
        return mean, float("inf") if mean != 0 else 0.0
    tstat = mean / (diff.std(ddof=1) / np.sqrt(diff.size))
    return mean, float(tstat)


def summarize(runs: list[dict]) -> dict:
    summary: dict = {
        "n_seeds": len(runs),
        "cluster_acc": mean_std([r["cluster_acc"] for r in runs]),
        "fine_label_rmse": mean_std([r["fine_label_rmse"] for r in runs]),
        "fine_label_sign": mean_std([r["fine_label_sign"] for r in runs]),
        "fine_label_cmi_spearman": mean_std([r["fine_label_cmi_spearman"] for r in runs]),
        "regimes": {},
    }
    for name in REGIMES:
        block = {
            "diag_true_rank": mean_std([r["regimes"][name]["diag_true"]["rank"] for r in runs]),
            "diag_true_sigma_min": mean_std([r["regimes"][name]["diag_true"]["sigma_min"] for r in runs]),
            "diag_true_full_rank_rate": mean_std(
                [float(r["regimes"][name]["diag_true"]["full_rank"]) for r in runs]
            ),
            "diag_graph_rank": mean_std([r["regimes"][name]["diag_graph"]["rank"] for r in runs]),
            "n_bags": runs[0]["regimes"][name]["n_bags"],
            "bags_per_community": runs[0]["regimes"][name]["bags_per_community"],
            "rmse": {},
            "sign_acc": {},
            "slope_abs_spearman": {},
            "coarse_slope": mean_std([r["regimes"][name]["coarse_slope"] for r in runs]),
            "bag_fit_r2": mean_std([r["regimes"][name]["bag_fit_r2"] for r in runs]),
        }
        for method in ("coarse", "graph_local", "oracle_group", "fine_label"):
            block["rmse"][method] = mean_std([r["regimes"][name]["rmse"][method] for r in runs])
            block["sign_acc"][method] = mean_std([r["regimes"][name]["sign_acc"][method] for r in runs])
        for method in ("fine_label", "graph_local", "oracle_group", "coarse"):
            block["slope_abs_spearman"][method] = mean_std(
                [r["regimes"][name]["slope_abs_spearman"][method] for r in runs]
            )
        graph_rmse = [r["regimes"][name]["rmse"]["graph_local"] for r in runs]
        block["graph_minus_coarse"] = paired_t(
            graph_rmse, [r["regimes"][name]["rmse"]["coarse"] for r in runs]
        )
        block["graph_minus_fine"] = paired_t(
            graph_rmse, [r["regimes"][name]["rmse"]["fine_label"] for r in runs]
        )
        summary["regimes"][name] = block

    fine = [r["regimes"]["fine_aligned"]["rmse"]["graph_local"] for r in runs]
    one = [r["regimes"]["one_bag"]["rmse"]["graph_local"] for r in runs]
    two = [r["regimes"]["two_bags"]["rmse"]["graph_local"] for r in runs]
    mixed = [r["regimes"]["fine_mixed"]["rmse"]["graph_local"] for r in runs]
    summary["one_bag_minus_fine_aligned"] = paired_t(one, fine)
    summary["two_bags_minus_fine_aligned"] = paired_t(two, fine)
    summary["mixed_minus_fine_aligned"] = paired_t(mixed, fine)
    return summary


def fmt(pair: tuple[float, float], digits: int = 3) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def write_summary(path: Path, summary: dict, elapsed: float) -> None:
    lines = [
        "# Idea 25 coarse recovery",
        "",
        f"seeds: {summary['n_seeds']}",
        f"cluster accuracy: {fmt(summary['cluster_acc'])}",
        f"fine-label slope RMSE: {fmt(summary['fine_label_rmse'])}",
        f"fine-label sign: {fmt(summary['fine_label_sign'])}",
        f"fine-label local CMI Spearman: {fmt(summary['fine_label_cmi_spearman'])}",
        f"elapsed_s: {elapsed:.2f}",
        "",
    ]
    for name, block in summary["regimes"].items():
        lines.append(f"## {name}")
        lines.append(
            f"bags {block['n_bags']}; bags/community {block['bags_per_community']}; "
            f"true rank {fmt(block['diag_true_rank'], 2)}; "
            f"sigma_min {fmt(block['diag_true_sigma_min'], 4)}; "
            f"full-rank rate {fmt(block['diag_true_full_rank_rate'], 2)}"
        )
        for method in ("coarse", "graph_local", "oracle_group", "fine_label"):
            lines.append(
                f"{method}: slope RMSE {fmt(block['rmse'][method])}; sign {fmt(block['sign_acc'][method])}"
            )
        d1, t1 = block["graph_minus_coarse"]
        d2, t2 = block["graph_minus_fine"]
        lines.append(f"graph-local minus coarse RMSE: {d1:.3f}, t={t1:.2f}")
        lines.append(f"graph-local minus fine-label RMSE: {d2:.3f}, t={t2:.2f}")
        lines.append(
            "abs-slope Spearman: "
            + ", ".join(f"{k} {fmt(v)}" for k, v in block["slope_abs_spearman"].items())
        )
        lines.append(f"coarse slope {fmt(block['coarse_slope'])}; bag fit R^2 {fmt(block['bag_fit_r2'])}")
        lines.append("")
    for key in (
        "one_bag_minus_fine_aligned",
        "two_bags_minus_fine_aligned",
        "mixed_minus_fine_aligned",
    ):
        delta, tstat = summary[key]
        lines.append(f"{key}: {delta:.3f}, t={tstat:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    runs = [run_seed(seed, args) for seed in range(args.seeds)]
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
