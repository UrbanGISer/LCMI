#!/usr/bin/env python3
"""Idea 31: pairwise neighborhood structure versus moment aggregation.

Non-spatial graphs. No coordinates.

The matched task builds a degree-regular graph in which every node has the
same neighbor-feature mean, variance, min and max. The target depends on
products of features on edges among those neighbors. Mean, variance and
PNA therefore see a constant neighborhood summary.

A second graph leaves moments free and puts the target on neighbor std,
so PNA is the right richer aggregation.

Local CMI and local linear heads use graph neighborhoods and training
labels only. This script does not run a detection-and-repair pipeline.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
LOCAL_ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0)
NOISE = 0.30
SIGNAL = 1.6
SELF = 0.35


def zscore(values):
    values = np.asarray(values, dtype=np.float64)
    sd = float(values.std())
    if sd < 1e-8:
        return np.zeros_like(values)
    return (values - values.mean()) / sd


def mse(pred, y, idx):
    return float(np.mean((pred[idx] - y[idx]) ** 2))


def paired_t(diff):
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    if sd < 1e-12:
        tstat = 0.0 if abs(mean) < 1e-12 else float(np.sign(mean) * np.inf)
    else:
        tstat = mean / (sd / np.sqrt(n))
    return mean, tstat


def _edge_key(u, v):
    u = int(u)
    v = int(v)
    return (u, v) if u < v else (v, u)


def _swap_regular(partners, rng, n_swaps):
    nodes = list(partners)
    edges = []
    seen = set()
    for u in nodes:
        for v in partners[u]:
            key = _edge_key(u, v)
            if key not in seen:
                seen.add(key)
                edges.append(key)
    edges = list(edges)
    target = max(n_swaps, 1)
    done = 0
    trials = 0
    while done < target and trials < target * 20:
        trials += 1
        i, j = rng.integers(0, len(edges), size=2)
        if i == j:
            continue
        a, b = edges[int(i)]
        c, d = edges[int(j)]
        if len({a, b, c, d}) < 4:
            continue
        if rng.random() < 0.5:
            cand = (_edge_key(a, c), _edge_key(b, d))
        else:
            cand = (_edge_key(a, d), _edge_key(b, c))
        if cand[0][0] == cand[0][1] or cand[1][0] == cand[1][1]:
            continue
        if cand[0] in seen or cand[1] in seen:
            continue
        for u, v in ((a, b), (c, d)):
            partners[u].remove(v)
            partners[v].remove(u)
            seen.remove(_edge_key(u, v))
        for u, v in cand:
            partners[u].add(v)
            partners[v].add(u)
            seen.add((u, v))
        edges[int(i)] = cand[0]
        edges[int(j)] = cand[1]
        done += 1
    return partners


def random_regular(nodes, deg, rng):
    """Circulant start, then degree-preserving edge swaps."""
    nodes = np.asarray(nodes)
    order = nodes.copy()
    rng.shuffle(order)
    n = len(order)
    half = deg // 2
    partners = {int(v): set() for v in order}
    for i, raw in enumerate(order):
        u = int(raw)
        for step in range(1, half + 1):
            v = int(order[(i + step) % n])
            partners[u].add(v)
            partners[v].add(u)
    n_edges = n * deg // 2
    return _swap_regular(partners, rng, n_swaps=20 * n_edges)


def bipartite_regular(left, right, deg, rng):
    left = np.asarray(left)
    right = np.asarray(right)
    left_order = left.copy()
    right_order = right.copy()
    rng.shuffle(left_order)
    rng.shuffle(right_order)
    n = len(left_order)
    partners = {int(v): set() for v in list(left_order) + list(right_order)}
    for i, raw in enumerate(left_order):
        u = int(raw)
        for step in range(deg):
            v = int(right_order[(i + step) % n])
            partners[u].add(v)
            partners[v].add(u)
    # Bipartite swaps: rewire two cross edges without leaving the two sides.
    edges = [(int(u), int(v)) for u in left_order for v in partners[int(u)]]
    target = 20 * len(edges)
    done = 0
    trials = 0
    seen = set(edges)
    while done < target and trials < target * 20:
        trials += 1
        i, j = rng.integers(0, len(edges), size=2)
        if i == j:
            continue
        u1, v1 = edges[int(i)]
        u2, v2 = edges[int(j)]
        if u1 == u2 or v1 == v2:
            continue
        cand1 = (u1, v2)
        cand2 = (u2, v1)
        if cand1 in seen or cand2 in seen:
            continue
        partners[u1].remove(v1)
        partners[v1].remove(u1)
        partners[u2].remove(v2)
        partners[v2].remove(u2)
        seen.remove((u1, v1))
        seen.remove((u2, v2))
        partners[u1].add(v2)
        partners[v2].add(u1)
        partners[u2].add(v1)
        partners[v1].add(u2)
        seen.add(cand1)
        seen.add(cand2)
        edges[int(i)] = cand1
        edges[int(j)] = cand2
        done += 1
    return partners


def matched_graph(rng, n_comm=8, n_per=64, half_deg=4):
    """Every node has `half_deg` high and `half_deg` low neighbors."""
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    x = np.zeros(n, dtype=np.float64)
    for c in range(n_comm):
        idx = np.where(comm == c)[0]
        signs = np.array([1.0] * (n_per // 2) + [-1.0] * (n_per // 2))
        rng.shuffle(signs)
        x[idx] = signs
    adj = np.zeros((n, n), dtype=np.float64)
    for c in range(n_comm):
        idx = np.where(comm == c)[0]
        high = idx[x[idx] > 0]
        low = idx[x[idx] < 0]
        hh = random_regular(high, half_deg, rng)
        ll = random_regular(low, half_deg, rng)
        hl = bipartite_regular(high, low, half_deg, rng)
        for raw in idx:
            u = int(raw)
            nbrs = (hh[u] | hl[u]) if x[u] > 0 else (ll[u] | hl[u])
            for v in nbrs:
                adj[u, v] = adj[v, u] = 1.0
    return adj, comm, x


def sbm(rng, n_comm=8, n_per=64, p_in=0.30, p_out=0.004):
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    same = comm[:, None] == comm[None, :]
    draw = rng.random((n, n)) < np.where(same, p_in, p_out)
    adj = np.triu(draw, 1).astype(np.float64)
    adj = adj + adj.T
    degree = adj.sum(1)
    for i in np.where(degree == 0)[0]:
        mates = np.where(comm == comm[i])[0]
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj[i, j] = adj[j, i] = 1.0
    x = rng.normal(size=n)
    return adj, comm, x


def neighbor_lists(adj):
    return [np.where(adj[i] > 0)[0] for i in range(adj.shape[0])]


def graph_stats(adj, x, neigh):
    n = len(x)
    degree = adj.sum(1)
    mean = (adj @ x) / np.maximum(degree, 1.0)
    std = np.zeros(n)
    mn = np.zeros(n)
    mx = np.zeros(n)
    pairwise = np.zeros(n)
    induced = np.zeros(n)
    separation = np.zeros(n)
    for i in range(n):
        nb = neigh[i]
        vals = x[nb]
        std[i] = float(vals.std())
        mn[i] = float(vals.min())
        mx[i] = float(vals.max())
        sub = adj[np.ix_(nb, nb)]
        uu, vv = np.where(np.triu(sub, 1) > 0)
        induced[i] = float(len(uu))
        if len(uu):
            products = x[nb[uu]] * x[nb[vv]]
            pairwise[i] = float(products.mean())
            separation[i] = float(np.mean(products < 0))
    two_mean = (adj @ mean) / np.maximum(degree, 1.0)
    return {
        "mean": mean,
        "std": std,
        "min": mn,
        "max": mx,
        "pairwise": pairwise,
        "induced": induced,
        "separation": separation,
        "two_mean": two_mean,
        "degree": degree,
    }


def make_split(rng, n, train_frac=0.50, val_frac=0.20):
    idx = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train = idx[:n_train]
    val = idx[n_train : n_train + n_val]
    test = idx[n_train + n_val :]
    return train, val, test


def ridge_predict(features, y, train, alpha):
    mu = features[train].mean(0)
    sd = features[train].std(0)
    sd[sd < 1e-8] = 1.0
    design = np.c_[np.ones(len(y)), (features - mu) / sd]
    xt = design[train]
    reg = alpha * np.eye(design.shape[1])
    reg[0, 0] = 0.0
    weights = np.linalg.solve(xt.T @ xt + reg, xt.T @ y[train])
    return design @ weights


def fit_ridge(features, y, train, val):
    best = None
    for alpha in ALPHAS:
        pred = ridge_predict(features, y, train, alpha)
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, alpha, pred)
    return best[2], best[1]


def windows(neigh, train_mask, min_train=14):
    n = len(neigh)
    out = []
    for i in range(n):
        nodes = set(neigh[i].tolist())
        nodes.add(i)
        labeled = [j for j in nodes if train_mask[j]]
        if len(labeled) < min_train:
            extra = set()
            for j in list(nodes):
                extra.update(neigh[j].tolist())
            nodes |= extra
            labeled = [j for j in nodes if train_mask[j]]
        out.append(np.asarray(labeled, dtype=int))
    return out


def residualize(values, cond):
    design = np.c_[np.ones(len(values)), cond]
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coef


def gaussian_cmi(candidate, target, cond):
    if len(candidate) < 8:
        return 0.0
    rc = residualize(candidate, cond)
    rt = residualize(target, cond)
    if rc.std() < 1e-8 or rt.std() < 1e-8:
        return 0.0
    corr = float(np.corrcoef(rc, rt)[0, 1])
    corr = float(np.clip(corr, -0.999, 0.999))
    return float(-0.5 * np.log(1.0 - corr * corr))


def local_cmi_scores(candidate, target, cond, wins):
    scores = np.zeros(len(wins))
    for i, nodes in enumerate(wins):
        if len(nodes) < 8:
            continue
        scores[i] = gaussian_cmi(candidate[nodes], target[nodes], cond[nodes])
    return scores


def global_cmi(candidate, target, cond, train):
    return gaussian_cmi(candidate[train], target[train], cond[train])


def local_head_predict(columns, y, wins, alpha):
    n = len(y)
    pred = np.zeros(n)
    slopes = np.zeros(n)
    for i, nodes in enumerate(wins):
        if len(nodes) < 8:
            pred[i] = float(y[nodes].mean()) if len(nodes) else 0.0
            continue
        design = np.c_[np.ones(len(nodes)), np.column_stack([col[nodes] for col in columns])]
        reg = alpha * np.eye(design.shape[1])
        reg[0, 0] = 0.0
        weights = np.linalg.solve(design.T @ design + reg, design.T @ y[nodes])
        row = np.r_[1.0, [col[i] for col in columns]]
        pred[i] = float(row @ weights)
        slopes[i] = float(weights[-1])
    return pred, slopes


def select_local_head(columns, y, wins, val):
    best = None
    for alpha in LOCAL_ALPHAS:
        pred, slopes = local_head_predict(columns, y, wins, alpha)
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, alpha, pred, slopes)
    return best[2], best[3], best[1]


def stack(stats, x, names):
    cols = [x]
    for name in names:
        cols.append(stats[name])
    return np.column_stack(cols)


def evaluate_models(x, y, stats, train, val, test, wins):
    pna_names = ("mean", "std", "min", "max")
    models = {}
    models["own"] = fit_ridge(x[:, None], y, train, val)[0]
    models["mean"] = fit_ridge(stack(stats, x, ("mean",)), y, train, val)[0]
    models["mean_var"] = fit_ridge(stack(stats, x, ("mean", "std")), y, train, val)[0]
    models["pna"] = fit_ridge(stack(stats, x, pna_names), y, train, val)[0]
    models["two_hop"] = fit_ridge(stack(stats, x, ("mean", "two_mean")), y, train, val)[0]
    models["gsn_count"] = fit_ridge(stack(stats, x, pna_names + ("induced",)), y, train, val)[0]
    models["global_pairwise"] = fit_ridge(
        stack(stats, x, pna_names + ("pairwise",)), y, train, val
    )[0]
    models["global_pair_count"] = fit_ridge(
        stack(stats, x, pna_names + ("induced", "pairwise")), y, train, val
    )[0]
    local_pna_cols = [x, stats["mean"], stats["std"], stats["min"], stats["max"]]
    local_pair_cols = local_pna_cols + [stats["pairwise"]]
    local_count_cols = local_pna_cols + [stats["induced"]]
    models["local_pna"], _, _ = select_local_head(local_pna_cols, y, wins, val)
    models["local_count"], _, _ = select_local_head(local_count_cols, y, wins, val)
    models["local_pairwise"], slopes, _ = select_local_head(local_pair_cols, y, wins, val)
    scores = {name: mse(pred, y, test) for name, pred in models.items()}
    return scores, slopes


def matched_moments(stats):
    return {
        "mean_std": float(stats["mean"].std()),
        "std_std": float(stats["std"].std()),
        "min_std": float(stats["min"].std()),
        "max_std": float(stats["max"].std()),
        "pairwise_std": float(stats["pairwise"].std()),
        "induced_std": float(stats["induced"].std()),
        "corr_pairwise_induced": float(
            np.corrcoef(stats["pairwise"], stats["induced"])[0, 1]
        ),
        "zero_induced": float(np.mean(stats["induced"] == 0)),
        "mean_degree": float(stats["degree"].mean()),
    }


def run_matched(seed, signed):
    rng = np.random.default_rng(seed)
    adj, comm, x = matched_graph(rng)
    neigh = neighbor_lists(adj)
    stats = graph_stats(adj, x, neigh)
    pair_z = zscore(stats["pairwise"])
    if signed:
        sign = np.where(comm % 2 == 0, 1.0, -1.0)
        y = SIGNAL * sign * pair_z + SELF * x + rng.normal(scale=NOISE, size=len(x))
    else:
        y = SIGNAL * pair_z + SELF * x + rng.normal(scale=NOISE, size=len(x))
    train, val, test = make_split(rng, len(x))
    train_mask = np.zeros(len(x), dtype=bool)
    train_mask[train] = True
    wins = windows(neigh, train_mask)
    scores, slopes = evaluate_models(x, y, stats, train, val, test, wins)
    cond = stack(stats, x, ("mean", "std", "min", "max"))
    local_pair = local_cmi_scores(stats["pairwise"], y, cond, wins)
    local_std = local_cmi_scores(stats["std"], y, cond, wins)
    local_induced = local_cmi_scores(stats["induced"], y, cond, wins)
    noise = rng.normal(size=len(x))
    local_noise = local_cmi_scores(noise, y, cond, wins)
    out = {
        "seed": seed,
        "task": "matched_signed" if signed else "matched_pairwise",
        "moments": matched_moments(stats),
        "mse": scores,
        "local_cmi_pairwise": float(local_pair.mean()),
        "local_cmi_std": float(local_std.mean()),
        "local_cmi_induced": float(local_induced.mean()),
        "local_cmi_noise": float(local_noise.mean()),
        "global_cmi_pairwise": global_cmi(stats["pairwise"], y, cond, train),
        "global_cmi_std": global_cmi(stats["std"], y, cond, train),
        "slope_sign_acc": float(np.mean(np.sign(slopes) == np.sign(SIGNAL * (np.where(comm % 2 == 0, 1.0, -1.0) if signed else 1.0)))),
        "window_train": float(np.mean([len(w) for w in wins])),
    }
    return out


def run_moment_or_mean(seed, kind):
    rng = np.random.default_rng(10_000 + seed)
    adj, comm, x = sbm(rng)
    neigh = neighbor_lists(adj)
    stats = graph_stats(adj, x, neigh)
    if kind == "moment":
        y = SIGNAL * zscore(stats["std"]) + SELF * x + rng.normal(scale=NOISE, size=len(x))
    else:
        y = SIGNAL * zscore(stats["mean"]) + SELF * x + rng.normal(scale=NOISE, size=len(x))
    train, val, test = make_split(rng, len(x))
    train_mask = np.zeros(len(x), dtype=bool)
    train_mask[train] = True
    wins = windows(neigh, train_mask)
    scores, _ = evaluate_models(x, y, stats, train, val, test, wins)
    cond = stack(stats, x, ("mean", "std", "min", "max"))
    # For the moment task, std is inside the conditioning set, so leftover
    # CMI of std given PNA is near zero by construction. Report CMI given
    # own feature and neighbor mean, which is the gap mean aggregation leaves.
    cond_mean = stack(stats, x, ("mean",))
    local_pair = local_cmi_scores(stats["pairwise"], y, cond, wins)
    local_std = local_cmi_scores(stats["std"], y, cond_mean, wins)
    return {
        "seed": seed,
        "task": kind,
        "moments": matched_moments(stats),
        "mse": scores,
        "local_cmi_pairwise": float(local_pair.mean()),
        "local_cmi_std": float(local_std.mean()),
        "global_cmi_pairwise": global_cmi(stats["pairwise"], y, cond, train),
        "global_cmi_std": global_cmi(stats["std"], y, cond_mean, train),
        "window_train": float(np.mean([len(w) for w in wins])),
        "mean_degree": float(stats["degree"].mean()),
    }


def summarize(runs, task):
    subset = [r for r in runs if r["task"] == task]
    methods = list(subset[0]["mse"].keys())
    summary = {"task": task, "n": len(subset), "mse": {}, "extra": {}}
    for method in methods:
        vals = np.array([r["mse"][method] for r in subset])
        summary["mse"][method] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
        }
    keys = [k for k in subset[0] if k not in ("seed", "task", "mse", "moments")]
    for key in keys:
        vals = np.array([r[key] for r in subset], dtype=np.float64)
        summary["extra"][key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
        }
    moment_keys = subset[0]["moments"].keys()
    summary["moments"] = {}
    for key in moment_keys:
        vals = np.array([r["moments"][key] for r in subset], dtype=np.float64)
        summary["moments"][key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
        }
    comparisons = [
        ("local_pairwise", "pna"),
        ("local_pairwise", "mean_var"),
        ("local_pairwise", "mean"),
        ("global_pairwise", "pna"),
        ("local_pairwise", "global_pairwise"),
        ("gsn_count", "pna"),
        ("local_pairwise", "gsn_count"),
        ("local_pna", "pna"),
        ("pna", "mean"),
        ("local_pairwise", "local_pna"),
    ]
    summary["paired"] = {}
    for left, right in comparisons:
        diff = np.array([r["mse"][left] - r["mse"][right] for r in subset])
        mean, tstat = paired_t(diff)
        summary["paired"][f"{left}_minus_{right}"] = {
            "mean": mean,
            "t": tstat,
            "wins": int(np.sum(diff < 0)),
        }
    return summary


def fmt(block):
    return f"{block['mean']:.3f} ± {block['std']:.3f}"


def write_summary(path, summaries, elapsed, n_seeds):
    lines = [
        "# Idea 31 results",
        "",
        f"{n_seeds} seeds. CPU {elapsed:.1f} s. No coordinates.",
        "",
    ]
    for summary in summaries:
        lines.append(f"## {summary['task']}")
        lines.append("")
        lines.append("| method | test MSE |")
        lines.append("|---|---:|")
        for method, block in summary["mse"].items():
            lines.append(f"| {method} | {fmt(block)} |")
        lines.append("")
        lines.append("| quantity | value |")
        lines.append("|---|---:|")
        for key, block in summary["moments"].items():
            lines.append(f"| {key} | {fmt(block)} |")
        for key, block in summary["extra"].items():
            lines.append(f"| {key} | {fmt(block)} |")
        lines.append("")
        lines.append("| comparison | paired MSE diff | t | wins |")
        lines.append("|---|---:|---:|---:|")
        for key, block in summary["paired"].items():
            lines.append(
                f"| {key} | {block['mean']:.3f} | {block['t']:.2f} | {block['wins']}/{summary['n']} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    runs = []
    for seed in range(args.seeds):
        runs.append(run_matched(seed, signed=False))
        runs.append(run_matched(seed, signed=True))
        runs.append(run_moment_or_mean(seed, "moment"))
        runs.append(run_moment_or_mean(seed, "mean"))
        print(f"seed {seed} done", flush=True)
    elapsed = time.time() - t0
    summaries = [
        summarize(runs, task)
        for task in ("matched_pairwise", "matched_signed", "moment", "mean")
    ]
    payload = {"elapsed_s": elapsed, "seeds": args.seeds, "runs": runs, "summaries": summaries}
    (args.out / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(args.out / "summary.md", summaries, elapsed, args.seeds)
    print(f"elapsed {elapsed:.1f}s")
    print((args.out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
