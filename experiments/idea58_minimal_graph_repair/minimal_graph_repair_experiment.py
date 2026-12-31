#!/usr/bin/env python3
"""Idea 58: minimal graph repair / explanation-preserving sparsification.

Non-spatial stochastic block model. Locality is the graph neighborhood.
No coordinates are generated or observed.

The linear head is a ridge fit of y on (1, x, z) inside each node's
training window. Local CMI is the Gaussian conditional mutual information
of residualized x and y in the same window.

Repair and sparsification may use training labels to fit heads and
validation labels to choose an edit budget. Test labels are unused until
the final metrics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numpy.linalg import lstsq


BETAS = np.array([1.50, -1.30, 0.90, -0.70])
RIDGE = 1e-2
K_MIN = 8
R_MAX = 3
MIN_FIT = 5


def make_sbm(rng: np.random.Generator, n_blocks: int, block_size: int, p_in: float, p_out: float):
    n = n_blocks * block_size
    block = np.repeat(np.arange(n_blocks), block_size)
    edges = []
    for i in range(n):
        bi = block[i]
        for j in range(i + 1, n):
            p = p_in if bi == block[j] else p_out
            if rng.random() < p:
                edges.append((i, j))
    return block, edges


def adjacency(n: int, edges):
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    return adj


def training_window(adj, i: int, train: np.ndarray):
    seen = {i}
    order = [i]
    frontier = [i]
    radius = 0

    def n_train():
        return sum(1 for u in order if train[u])

    while n_train() < K_MIN and radius < R_MAX and frontier:
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    nxt.append(v)
        frontier = nxt
        radius += 1
    return [u for u in order if train[u]]


def fit_heads(adj, x, z, y, train):
    n = len(x)
    beta = np.zeros(n)
    pred = np.zeros(n)
    cmi = np.zeros(n)
    idx = np.flatnonzero(train)
    Xg = np.column_stack([np.ones(len(idx)), x[idx], z[idx]])
    Ag = Xg.T @ Xg + RIDGE * np.eye(3)
    Ag[0, 0] -= RIDGE
    glob = np.linalg.solve(Ag, Xg.T @ y[idx])
    for i in range(n):
        window = training_window(adj, i, train)
        if len(window) < MIN_FIT:
            beta[i] = glob[1]
            pred[i] = glob[0] + glob[1] * x[i] + glob[2] * z[i]
            cmi[i] = 0.0
            continue
        W = np.asarray(window)
        X = np.column_stack([np.ones(len(W)), x[W], z[W]])
        A = X.T @ X + RIDGE * np.eye(3)
        A[0, 0] -= RIDGE
        coef = np.linalg.solve(A, X.T @ y[W])
        beta[i] = coef[1]
        pred[i] = coef[0] + coef[1] * x[i] + coef[2] * z[i]
        Z = np.column_stack([np.ones(len(W)), z[W]])
        bx, *_ = lstsq(Z, x[W], rcond=None)
        by, *_ = lstsq(Z, y[W], rcond=None)
        rx = x[W] - Z @ bx
        ry = y[W] - Z @ by
        if rx.std() < 1e-8 or ry.std() < 1e-8:
            rho = 0.0
        else:
            rho = float(np.clip(np.corrcoef(rx, ry)[0, 1], -0.999999, 0.999999))
        cmi[i] = -0.5 * np.log(1.0 - rho * rho)
    return beta, pred, cmi


def evaluate(edges, n, x, z, y, train, mask, beta_true):
    beta, pred, cmi = fit_heads(adjacency(n, edges), x, z, y, train)
    return {
        "mse": float(np.mean((pred[mask] - y[mask]) ** 2)),
        "slope_rmse": float(np.sqrt(np.mean((beta[mask] - beta_true[mask]) ** 2))),
        "sign_acc": float(np.mean(np.sign(beta[mask]) == np.sign(beta_true[mask]))),
        "mean_cmi": float(np.mean(cmi[mask])),
        "n_edges": int(len(edges)),
        "beta": beta,
        "pred": pred,
        "cmi": cmi,
    }


def auroc(score, positive):
    score = np.asarray(score, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    sorted_score = score[order]
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and sorted_score[end] == sorted_score[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def precision_at_k(score, positive, k):
    score = np.asarray(score, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    k = int(min(max(k, 1), len(score)))
    idx = np.argsort(-score, kind="mergesort")[:k]
    return float(positive[idx].mean())


def effective_resistance(n, edges):
    lap = np.zeros((n, n))
    for i, j in edges:
        lap[i, i] += 1.0
        lap[j, j] += 1.0
        lap[i, j] -= 1.0
        lap[j, i] -= 1.0
    pinv = np.linalg.pinv(lap, hermitian=True)
    out = np.empty(len(edges))
    for t, (i, j) in enumerate(edges):
        out[t] = max(float(pinv[i, i] + pinv[j, j] - 2.0 * pinv[i, j]), 0.0)
    return out


def common_neighbor_count(n, edges):
    adj = adjacency(n, edges)
    sets = [set(nei) for nei in adj]
    return np.array([len(sets[i] & sets[j]) for i, j in edges], dtype=float)


def keep_top(edges, score, m):
    m = int(min(max(m, 0), len(edges)))
    if m == 0:
        return []
    idx = np.argsort(-np.asarray(score), kind="mergesort")[:m]
    return [edges[int(t)] for t in idx]


def keep_random(rng, edges, m):
    m = int(min(max(m, 0), len(edges)))
    idx = rng.choice(len(edges), size=m, replace=False)
    return [edges[int(t)] for t in idx]


def resistance_sample(rng, edges, resistance, m):
    m = int(min(max(m, 0), len(edges)))
    weight = np.maximum(np.asarray(resistance, dtype=float), 1e-12)
    prob = weight / weight.sum()
    idx = rng.choice(len(edges), size=m, replace=False, p=prob)
    return [edges[int(t)] for t in idx]


def spanning_tree(n, edges, length_fn):
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ordered = sorted((length_fn(i, j), i, j) for i, j in edges)
    tree = []
    for _, i, j in ordered:
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            tree.append((i, j))
    return tree


def corrupt(rng, block, base, add_frac=0.50, drop_frac=0.15):
    n = len(block)
    existing = set(base)
    target = int(round(add_frac * len(base)))
    added = []
    guard = 0
    while len(added) < target and guard < 1_000_000:
        guard += 1
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in existing or block[a] == block[b]:
            continue
        existing.add((a, b))
        added.append((a, b))
    within = [e for e in base if block[e[0]] == block[e[1]]]
    drop_n = int(round(drop_frac * len(within)))
    drop = set(rng.choice(len(within), size=drop_n, replace=False).tolist())
    kept_within = [e for t, e in enumerate(within) if t not in drop]
    kept_cross = [e for e in base if block[e[0]] != block[e[1]]]
    graph = kept_within + kept_cross + added
    return graph, {"added_cross": len(added), "dropped_within": drop_n}


def head_risk(edges, beta, cmi):
    risk = np.empty(len(edges))
    for t, (i, j) in enumerate(edges):
        risk[t] = abs(beta[i] - beta[j]) / (0.25 + 0.5 * (cmi[i] + cmi[j]))
    return risk


def residual_signature(n, edges, x, z, y, train):
    idx = np.flatnonzero(train)
    X = np.column_stack([np.ones(len(idx)), x[idx], z[idx]])
    coef, *_ = lstsq(X, y[idx], rcond=None)
    resid = y - (coef[0] + coef[1] * x + coef[2] * z)
    adj = adjacency(n, edges)
    sig = np.zeros(n)
    for i in range(n):
        window = [j for j in adj[i] if train[j]]
        if train[i]:
            window.append(i)
        if len(window) < MIN_FIT:
            continue
        rr = resid[window]
        xx = x[window]
        if rr.std() < 1e-8 or xx.std() < 1e-8:
            continue
        sig[i] = float(np.corrcoef(xx, rr)[0, 1])
    return sig


def signature_risk(edges, sig):
    return np.array([-sig[i] * sig[j] for i, j in edges], dtype=float)


def choose_by_val(edges, risk, n, x, z, y, train, val, beta_true, fractions):
    """Keep the lowest-risk edges. Fraction chosen by validation MSE."""
    best = None
    curve = []
    for frac in fractions:
        m = max(n - 1, int(round(frac * len(edges))))
        kept = keep_top(edges, -risk, m)
        met = evaluate(kept, n, x, z, y, train, val, beta_true)
        row = {"frac": float(frac), "n_edges": met["n_edges"], "val_mse": met["mse"], "val_slope": met["slope_rmse"]}
        curve.append(row)
        key = (met["mse"], met["slope_rmse"], -met["n_edges"])
        if best is None or key < best[0]:
            best = (key, kept, row)
    return best[1], best[2], curve


def public_metrics(met):
    return {
        "mse": met["mse"],
        "slope_rmse": met["slope_rmse"],
        "sign_acc": met["sign_acc"],
        "mean_cmi": met["mean_cmi"],
        "n_edges": met["n_edges"],
    }


def mean_sd(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def paired_t(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    mean = float(diff.mean())
    if sd == 0.0:
        t = 0.0 if mean == 0.0 else float(np.sign(mean) * np.inf)
    else:
        t = mean / (sd / np.sqrt(n))
    return {"mean_diff": mean, "t": float(t), "n": n}


def run_seed(seed: int):
    rng = np.random.default_rng(seed)
    block, base = make_sbm(rng, n_blocks=4, block_size=100, p_in=0.20, p_out=0.008)
    n = len(block)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    beta_true = BETAS[block]
    y = beta_true * x + 0.55 * z + rng.normal(scale=0.40, size=n)
    feat = np.column_stack([x, z])

    split = rng.random(n)
    train = split < 0.58
    val = (split >= 0.58) & (split < 0.76)
    test = split >= 0.76

    fractions = np.linspace(0.30, 0.95, 14)

    clean = evaluate(base, n, x, z, y, train, test, beta_true)
    corrupted, corrupt_info = corrupt(rng, block, base)
    corrupt_met = evaluate(corrupted, n, x, z, y, train, test, beta_true)

    cross = np.array([block[i] != block[j] for i, j in corrupted])
    n_cross = int(cross.sum())

    corrupt_heads = evaluate(corrupted, n, x, z, y, train, val, beta_true)
    risk = head_risk(corrupted, corrupt_heads["beta"], corrupt_heads["cmi"])
    sig = residual_signature(n, corrupted, x, z, y, train)
    sig_risk = signature_risk(corrupted, sig)
    cn = common_neighbor_count(n, corrupted)
    resist = effective_resistance(n, corrupted)

    ranking = {
        "head_auroc": auroc(risk, cross),
        "head_precision": precision_at_k(risk, cross, n_cross),
        "signature_auroc": auroc(sig_risk, cross),
        "signature_precision": precision_at_k(sig_risk, cross, n_cross),
        "cn_auroc": auroc(-cn, cross),
        "cn_precision": precision_at_k(-cn, cross, n_cross),
        "n_cross": n_cross,
        "cross_frac": float(cross.mean()),
    }

    head_edges, head_choice, head_curve = choose_by_val(
        corrupted, risk, n, x, z, y, train, val, beta_true, fractions
    )
    # one refit pass; accept only if validation MSE improves
    refit = evaluate(head_edges, n, x, z, y, train, val, beta_true)
    risk2 = head_risk(corrupted, refit["beta"], refit["cmi"])
    head_edges2, head_choice2, _ = choose_by_val(
        corrupted, risk2, n, x, z, y, train, val, beta_true, fractions
    )
    refit2 = evaluate(head_edges2, n, x, z, y, train, val, beta_true)
    if refit2["mse"] < refit["mse"]:
        head_edges, head_choice = head_edges2, head_choice2
        accepted_refit = True
    else:
        accepted_refit = False

    sig_edges, sig_choice, _ = choose_by_val(
        corrupted, sig_risk, n, x, z, y, train, val, beta_true, fractions
    )
    cn_edges, cn_choice, _ = choose_by_val(
        corrupted, -cn, n, x, z, y, train, val, beta_true, fractions
    )

    budget = len(head_edges)
    rand_edges = keep_random(rng, corrupted, budget)
    resist_edges = resistance_sample(np.random.default_rng(seed + 101), corrupted, resist, budget)
    tree = spanning_tree(n, corrupted, lambda i, j: float(np.linalg.norm(feat[i] - feat[j])))
    oracle = [e for e in corrupted if block[e[0]] == block[e[1]]]

    def test_of(edges):
        return public_metrics(evaluate(edges, n, x, z, y, train, test, beta_true))

    repair = {
        "corrupt": public_metrics(corrupt_met),
        "head": test_of(head_edges),
        "signature": test_of(sig_edges),
        "random": test_of(rand_edges),
        "resistance": test_of(resist_edges),
        "spanning_tree": test_of(tree),
        "common_neighbor": test_of(cn_edges),
        "oracle_within": test_of(oracle),
        "head_choice": head_choice,
        "signature_choice": sig_choice,
        "cn_choice": cn_choice,
        "accepted_refit": accepted_refit,
        "matched_budget": budget,
    }

    # Sparsify the clean graph: smallest prefix that preserves validation explanations.
    clean_val = evaluate(base, n, x, z, y, train, val, beta_true)
    clean_risk = head_risk(base, clean_val["beta"], clean_val["cmi"])
    clean_resist = effective_resistance(n, base)
    slope_tol = 0.10
    mse_tol = 1.05

    def smallest_preserving(order_score, sampler):
        chosen = None
        for frac in np.linspace(0.20, 1.00, 17):
            m = max(n - 1, int(round(frac * len(base))))
            kept = sampler(m, order_score)
            beta, pred, _ = fit_heads(adjacency(n, kept), x, z, y, train)
            slope_fid = float(np.sqrt(np.mean((beta[val] - clean_val["beta"][val]) ** 2)))
            mse_val = float(np.mean((pred[val] - y[val]) ** 2))
            if slope_fid <= slope_tol and mse_val <= mse_tol * clean_val["mse"]:
                chosen = {
                    "frac": float(frac),
                    "n_edges": len(kept),
                    "val_slope_fid": slope_fid,
                    "val_mse": mse_val,
                    "edges": kept,
                }
                break
        if chosen is None:
            beta, pred, _ = fit_heads(adjacency(n, base), x, z, y, train)
            chosen = {
                "frac": 1.0,
                "n_edges": len(base),
                "val_slope_fid": 0.0,
                "val_mse": float(np.mean((pred[val] - y[val]) ** 2)),
                "edges": list(base),
                "failed_to_sparsify": True,
            }
        else:
            chosen["failed_to_sparsify"] = False
        return chosen

    head_keep = smallest_preserving(
        clean_risk, lambda m, score: keep_top(base, -score, m)
    )
    # random and resistance use their own order, and are also read at the head budget
    rand_order = rng.random(len(base))
    rand_keep = smallest_preserving(rand_order, lambda m, score: keep_top(base, score, m))
    resist_keep = smallest_preserving(
        clean_resist, lambda m, score: resistance_sample(np.random.default_rng(seed + 202), base, score, m)
    )
    head_budget = head_keep["n_edges"]
    sparsify_curve = {}
    for frac in (0.30, 0.50, 0.70):
        m = max(n - 1, int(round(frac * len(base))))
        sparsify_curve[str(frac)] = {
            "head": test_of(keep_top(base, -clean_risk, m)),
            "random": test_of(keep_random(rng, base, m)),
            "resistance": test_of(
                resistance_sample(np.random.default_rng(seed + 303), base, clean_resist, m)
            ),
        }

    sparsify = {
        "clean": public_metrics(clean),
        "head": {**test_of(head_keep["edges"]), "frac": head_keep["frac"], "failed": head_keep["failed_to_sparsify"]},
        "random_own": {**test_of(rand_keep["edges"]), "frac": rand_keep["frac"], "failed": rand_keep["failed_to_sparsify"]},
        "resistance_own": {
            **test_of(resist_keep["edges"]),
            "frac": resist_keep["frac"],
            "failed": resist_keep["failed_to_sparsify"],
        },
        "random_matched": test_of(keep_random(rng, base, head_budget)),
        "resistance_matched": test_of(
            resistance_sample(np.random.default_rng(seed + 404), base, clean_resist, head_budget)
        ),
        "spanning_tree": test_of(
            spanning_tree(n, base, lambda i, j: float(np.linalg.norm(feat[i] - feat[j])))
        ),
        "curve": sparsify_curve,
        "n_base_edges": len(base),
    }

    return {
        "seed": seed,
        "n": n,
        "n_train": int(train.sum()),
        "n_val": int(val.sum()),
        "n_test": int(test.sum()),
        "corrupt_info": corrupt_info,
        "ranking": ranking,
        "repair": repair,
        "sparsify": sparsify,
        "clean": public_metrics(clean),
    }


def summarize(runs):
    def collect(path_fn):
        return [path_fn(run) for run in runs]

    lines = []
    lines.append("# Idea 58 minimal graph repair")
    lines.append("")
    lines.append(f"seeds: {len(runs)}")
    lines.append(f"n: {runs[0]['n']}")
    lines.append("")

    def block(title, getter):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| method | test MSE | slope RMSE | sign acc | edges |")
        lines.append("|---|---:|---:|---:|---:|")
        for name, fn in getter:
            mse_m, mse_s = mean_sd(collect(lambda r, fn=fn: fn(r)["mse"]))
            sl_m, sl_s = mean_sd(collect(lambda r, fn=fn: fn(r)["slope_rmse"]))
            sg_m, sg_s = mean_sd(collect(lambda r, fn=fn: fn(r)["sign_acc"]))
            ed_m, ed_s = mean_sd(collect(lambda r, fn=fn: fn(r)["n_edges"]))
            lines.append(
                f"| {name} | {mse_m:.3f} ± {mse_s:.3f} | {sl_m:.3f} ± {sl_s:.3f} | "
                f"{sg_m:.3f} ± {sg_s:.3f} | {ed_m:.1f} ± {ed_s:.1f} |"
            )
        lines.append("")

    block(
        "Repair",
        [
            ("clean SBM", lambda r: r["clean"]),
            ("corrupted", lambda r: r["repair"]["corrupt"]),
            ("local-head repair", lambda r: r["repair"]["head"]),
            ("residual-signature repair", lambda r: r["repair"]["signature"]),
            ("random deletion", lambda r: r["repair"]["random"]),
            ("resistance sparsification", lambda r: r["repair"]["resistance"]),
            ("feature spanning tree", lambda r: r["repair"]["spanning_tree"]),
            ("common-neighbor repair", lambda r: r["repair"]["common_neighbor"]),
            ("oracle within-block", lambda r: r["repair"]["oracle_within"]),
        ],
    )

    lines.append("## Repair ranking of cross-block edges")
    lines.append("")
    for key, label in [
        ("head_auroc", "local-head AUROC"),
        ("head_precision", "local-head precision@n_cross"),
        ("signature_auroc", "residual-signature AUROC"),
        ("signature_precision", "residual-signature precision@n_cross"),
        ("cn_auroc", "common-neighbor AUROC"),
        ("cn_precision", "common-neighbor precision@n_cross"),
    ]:
        m, s = mean_sd(collect(lambda r, key=key: r["ranking"][key]))
        lines.append(f"- {label}: {m:.3f} ± {s:.3f}")
    lines.append("")

    lines.append("## Paired repair differences (local-head minus baseline; negative MSE/slope is better)")
    lines.append("")
    for base_name, key in [
        ("random", "random"),
        ("resistance", "resistance"),
        ("spanning_tree", "spanning_tree"),
        ("common_neighbor", "common_neighbor"),
        ("signature", "signature"),
        ("corrupt", "corrupt"),
    ]:
        mse = paired_t(
            collect(lambda r: r["repair"]["head"]["mse"]),
            collect(lambda r, key=key: r["repair"][key]["mse"]),
        )
        slope = paired_t(
            collect(lambda r: r["repair"]["head"]["slope_rmse"]),
            collect(lambda r, key=key: r["repair"][key]["slope_rmse"]),
        )
        lines.append(
            f"- vs {base_name}: MSE diff {mse['mean_diff']:.3f}, t={mse['t']:.2f}; "
            f"slope diff {slope['mean_diff']:.3f}, t={slope['t']:.2f}"
        )
    lines.append("")

    block(
        "Sparsify clean graph",
        [
            ("clean SBM", lambda r: r["sparsify"]["clean"]),
            ("local-head minimal preserve", lambda r: r["sparsify"]["head"]),
            ("random own preserve", lambda r: r["sparsify"]["random_own"]),
            ("resistance own preserve", lambda r: r["sparsify"]["resistance_own"]),
            ("random matched", lambda r: r["sparsify"]["random_matched"]),
            ("resistance matched", lambda r: r["sparsify"]["resistance_matched"]),
            ("feature spanning tree", lambda r: r["sparsify"]["spanning_tree"]),
        ],
    )

    lines.append("## Fixed-budget sparsification curve")
    lines.append("")
    for frac in ("0.3", "0.5", "0.7"):
        lines.append(f"### keep fraction {frac}")
        lines.append("")
        for method in ("head", "random", "resistance"):
            mse_m, mse_s = mean_sd(collect(lambda r, frac=frac, method=method: r["sparsify"]["curve"][frac][method]["mse"]))
            sl_m, sl_s = mean_sd(
                collect(lambda r, frac=frac, method=method: r["sparsify"]["curve"][frac][method]["slope_rmse"])
            )
            lines.append(f"- {method}: MSE {mse_m:.3f} ± {mse_s:.3f}; slope {sl_m:.3f} ± {sl_s:.3f}")
        lines.append("")

    failed = sum(1 for r in runs if r["sparsify"]["head"]["failed"])
    kept_all = sum(1 for r in runs if r["sparsify"]["head"]["frac"] >= 0.999)
    lines.append(f"local-head sparsifier failed to meet the preservation tolerance on {failed}/{len(runs)} seeds.")
    lines.append(f"local-head minimal preserving graph kept every edge on {kept_all}/{len(runs)} seeds.")
    lines.append("")
    return "\n".join(lines)


def strip_arrays(obj):
    if isinstance(obj, dict):
        return {k: strip_arrays(v) for k, v in obj.items() if k not in {"beta", "pred", "cmi", "edges"}}
    if isinstance(obj, list):
        return [strip_arrays(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    t0 = time.time()
    runs = []
    for seed in range(args.seeds):
        print(f"seed {seed}", flush=True)
        runs.append(run_seed(seed))
    elapsed = time.time() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    summary = summarize(runs)
    summary += f"\nCPU seconds: {elapsed:.1f}\n"
    (args.out / "summary.md").write_text(summary)
    (args.out / "runs.json").write_text(json.dumps(strip_arrays(runs), indent=2))
    print(summary)
    print(f"elapsed {elapsed:.1f}s")


if __name__ == "__main__":
    main()
