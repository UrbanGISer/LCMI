#!/usr/bin/env python3
"""Idea #52: Graph Resolution Retrofitting.

Non-spatial coarse-to-fine experiment. Each coarse node mixes two fine
graph halves. In the cancelled regime the halves have opposite local
slopes, so the coarse response is near zero. Retrofitting uses a coarse
GNN, the fine graph, fine attributes, and a few fine labels. Baselines
train the fine model from scratch on the same labels, or copy coarse
predictions down. Slopes are read by a fine local linear head.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


N_COMM = 6
N_SUPER_PER = 6
N_SUPER = N_COMM * N_SUPER_PER
N_HALF = 16
N_TRAIN = 288
N_VAL = 64
SGC_HOPS = 2
SGC_RIDGE = 0.4
HEAD_RIDGE = 1e-2
MIN_LABELS = 4
MAX_RADIUS = 2
READ_RADIUS = 1
SLOPE_MAG = 1.60
Z_COEF = 0.45
NOISE = 0.35
SEEDS = 8


def paired_stats(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return mean, float("nan")
    sd = float(d.std(ddof=1))
    if sd < 1e-12:
        t = 0.0 if abs(mean) < 1e-12 else math.copysign(float("inf"), mean)
    else:
        t = mean / (sd / math.sqrt(n))
    return mean, float(t)


def summarize(xs):
    arr = np.asarray(xs, dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def fmt(stats):
    return f"{stats['mean']:.3f} ± {stats['sd']:.3f}"


def normalize_adj(adj):
    a = adj.astype(np.float64) + np.eye(adj.shape[0])
    deg = a.sum(axis=1)
    inv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    return inv[:, None] * a * inv[None, :]


def add_edge(adj, i, j):
    if i == j:
        return
    adj[i, j] = 1.0
    adj[j, i] = 1.0


def build_fine_graph(rng):
    """Planted halves inside coarse communities. No coordinates."""
    n = N_SUPER * 2 * N_HALF
    half_id = np.repeat(np.arange(N_SUPER * 2), N_HALF)
    super_id = half_id // 2
    comm_id = super_id // N_SUPER_PER
    adj = np.zeros((n, n), dtype=np.float64)

    for h in range(N_SUPER * 2):
        nodes = np.flatnonzero(half_id == h)
        for k, u in enumerate(nodes):
            add_edge(adj, int(u), int(nodes[(k + 1) % N_HALF]))
            add_edge(adj, int(u), int(nodes[(k + 2) % N_HALF]))
        for a in range(N_HALF):
            for b in range(a + 2, N_HALF):
                if rng.random() < 0.32:
                    add_edge(adj, int(nodes[a]), int(nodes[b]))

    for s in range(N_SUPER):
        left = np.flatnonzero(half_id == 2 * s)
        right = np.flatnonzero(half_id == 2 * s + 1)
        # At most one cross-half edge, so a 2-hop window usually stays in one half.
        if rng.random() < 0.35:
            add_edge(adj, int(left[rng.integers(0, len(left))]), int(right[rng.integers(0, len(right))]))

    # Coarse communities are graph communities. A within-community ring keeps
    # the coarse graph connected without mixing the aligned slope communities.
    for c in range(N_COMM):
        supers = np.flatnonzero((np.arange(N_SUPER) // N_SUPER_PER) == c)
        for k, s in enumerate(supers):
            t = int(supers[(k + 1) % len(supers)])
            nodes_s = np.flatnonzero(super_id == int(s))
            nodes_t = np.flatnonzero(super_id == t)
            add_edge(adj, int(nodes_s[0]), int(nodes_t[1]))
        # Clique-like coarse communities: every pair of supernodes shares a fine edge.
        for i, s in enumerate(supers):
            for t in supers[i + 1:]:
                add_edge(
                    adj,
                    int(np.flatnonzero(super_id == int(s))[3]),
                    int(np.flatnonzero(super_id == int(t))[3]),
                )
        # One sparse bridge to the next community so the fine graph is connected.
        s = int(supers[0])
        t = int((supers[0] + N_SUPER_PER) % N_SUPER)
        add_edge(adj, int(np.flatnonzero(super_id == s)[2]), int(np.flatnonzero(super_id == t)[2]))
    return adj, half_id, super_id


def coarsen(adj, super_id, x, z, y):
    n_c = int(super_id.max()) + 1
    adj_c = np.zeros((n_c, n_c), dtype=np.float64)
    rows, cols = np.nonzero(np.triu(adj, k=1))
    for i, j in zip(rows, cols):
        si, sj = int(super_id[i]), int(super_id[j])
        if si != sj:
            adj_c[si, sj] += 1.0
            adj_c[sj, si] += 1.0
    x_c = np.array([x[super_id == s].mean() for s in range(n_c)])
    z_c = np.array([z[super_id == s].mean() for s in range(n_c)])
    y_c = np.array([y[super_id == s].mean() for s in range(n_c)])
    return adj_c, x_c, z_c, y_c


def make_response(rng, half_id, regime):
    n = half_id.shape[0]
    x = rng.normal(0.0, 1.0, n)
    z = rng.normal(0.0, 1.0, n)
    if regime == "cancelled":
        slope = np.where(half_id % 2 == 0, SLOPE_MAG, -SLOPE_MAG)
    elif regime == "aligned":
        comm = (half_id // 2) // N_SUPER_PER
        slope = np.where(comm % 2 == 0, SLOPE_MAG, -SLOPE_MAG)
    else:
        raise ValueError(regime)
    y = slope * x + Z_COEF * z + rng.normal(0.0, NOISE, n)
    return x, z, y, slope.astype(np.float64)


def sgc_design(a_hat, feats, hops=SGC_HOPS):
    parts = [np.ones((feats.shape[0], 1)), feats]
    h = feats
    for _ in range(hops):
        h = a_hat @ h
        parts.append(h)
    return np.column_stack(parts)


def ridge_fit(design, target, ridge=HEAD_RIDGE, penalize_intercept=False):
    xtx = design.T @ design
    xtx = xtx + ridge * np.eye(xtx.shape[0])
    if not penalize_intercept:
        xtx[0, 0] -= ridge
    xty = design.T @ target
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(design, target, rcond=None)[0]


def weighted_ridge(design, target, weight, ridge):
    w = np.sqrt(np.maximum(weight, 0.0))
    return ridge_fit(design * w[:, None], target * w, ridge=ridge, penalize_intercept=False)


def neighborhood_lists(adj, max_radius):
    n = adj.shape[0]
    neigh = [[None] * n for _ in range(max_radius + 1)]
    for i in range(n):
        seen = {i}
        frontier = {i}
        neigh[0][i] = np.array([i], dtype=int)
        for r in range(1, max_radius + 1):
            nxt = set()
            for u in frontier:
                for v in np.flatnonzero(adj[u] > 0):
                    v = int(v)
                    if v not in seen:
                        seen.add(v)
                        nxt.add(v)
            frontier = nxt
            neigh[r][i] = np.array(sorted(seen), dtype=int)
    return neigh


def choose_window(neigh, label_mask, i, min_labels, max_radius):
    for r in range(1, max_radius + 1):
        idx = neigh[r][i]
        if int(label_mask[idx].sum()) >= min_labels and idx.size >= min_labels + 1:
            return idx, r
    return None, -1


def gaussian_cmi(x, y, z):
    if x.size < 5:
        return 0.0
    design = np.column_stack([np.ones(x.size), z])
    bx = ridge_fit(design, x, ridge=1e-6)
    by = ridge_fit(design, y, ridge=1e-6)
    xr = x - design @ bx
    yr = y - design @ by
    if float(xr.std()) < 1e-8 or float(yr.std()) < 1e-8:
        return 0.0
    rho = float(np.corrcoef(xr, yr)[0, 1])
    rho = max(min(rho, 0.999), -0.999)
    return float(-0.5 * math.log(1.0 - rho * rho))


def fit_local_heads(neigh, x, z, y, label_mask, min_labels=MIN_LABELS, max_radius=MAX_RADIUS):
    n = x.shape[0]
    coef = np.full((n, 3), np.nan)
    cmi = np.zeros(n)
    supported = np.zeros(n, dtype=bool)
    for i in range(n):
        idx, _ = choose_window(neigh, label_mask, i, min_labels, max_radius)
        if idx is None:
            continue
        use = idx[label_mask[idx]]
        design = np.column_stack([np.ones(use.size), x[use], z[use]])
        coef[i] = ridge_fit(design, y[use])
        cmi[i] = gaussian_cmi(x[use], y[use], z[use])
        supported[i] = True
    return coef, cmi, supported


def predict_heads(coef, x, z, fallback):
    pred = fallback.copy()
    ok = np.isfinite(coef[:, 1])
    pred[ok] = coef[ok, 0] + coef[ok, 1] * x[ok] + coef[ok, 2] * z[ok]
    return pred


def slope_readout(neigh, x, z, yhat):
    """Slope of a prediction surface on the fine graph. Does not use labels."""
    n = x.shape[0]
    slopes = np.zeros(n)
    for i in range(n):
        idx = neigh[READ_RADIUS][i]
        if idx.size < 6:
            idx = neigh[min(READ_RADIUS + 1, len(neigh) - 1)][i]
        if idx.size < 4:
            slopes[i] = 0.0
            continue
        design = np.column_stack([np.ones(idx.size), x[idx], z[idx]])
        slopes[i] = ridge_fit(design, yhat[idx], ridge=1e-3)[1]
    return slopes


def project_consistency(pred, super_id, coarse_target):
    out = pred.copy()
    for s in range(coarse_target.shape[0]):
        members = super_id == s
        out[members] += coarse_target[s] - out[members].mean()
    return out


def metrics(y, pred, slope_true, slope_hat, test_mask):
    mse = float(np.mean((pred[test_mask] - y[test_mask]) ** 2))
    st = slope_true[test_mask]
    sh = slope_hat[test_mask]
    return {
        "mse": mse,
        "slope_rmse": float(np.sqrt(np.mean((sh - st) ** 2))),
        "sign_acc": float(np.mean(np.sign(sh) == np.sign(st))),
    }


def split_masks(rng, n):
    perm = rng.permutation(n)
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[perm[:N_TRAIN]] = True
    val[perm[N_TRAIN:N_TRAIN + N_VAL]] = True
    test[perm[N_TRAIN + N_VAL:]] = True
    return train, val, test


def fit_sgc(design, y, mask, ridge=SGC_RIDGE):
    coef = ridge_fit(design[mask], y[mask], ridge=ridge, penalize_intercept=False)
    return design @ coef, coef


def distill_sgc(design, y, train, teacher, lam, ridge=SGC_RIDGE):
    target = teacher.copy()
    target[train] = y[train]
    weight = np.full(y.shape[0], lam)
    weight[train] = 1.0
    coef = weighted_ridge(design, target, weight, ridge)
    return design @ coef, coef


def coarse_heads(neigh_c, x_c, z_c, y_c):
    mask = np.ones(x_c.shape[0], dtype=bool)
    # Coarse graph is small; use every coarse node and radius 1.
    n = x_c.shape[0]
    coef = np.zeros((n, 3))
    cmi = np.zeros(n)
    for i in range(n):
        idx = neigh_c[1][i]
        if idx.size < 4:
            idx = neigh_c[min(2, len(neigh_c) - 1)][i]
        design = np.column_stack([np.ones(idx.size), x_c[idx], z_c[idx]])
        coef[i] = ridge_fit(design, y_c[idx])
        cmi[i] = gaussian_cmi(x_c[idx], y_c[idx], z_c[idx])
    pred = coef[:, 0] + coef[:, 1] * x_c + coef[:, 2] * z_c
    return coef, cmi, pred


def propagate_heads(adj, coef, supported, use, x, z, pred):
    n = x.shape[0]
    owner = np.full(n, -1, dtype=int)
    owner[use] = np.flatnonzero(use)
    frontier = use.copy()
    assigned = use.copy()
    for _ in range(2):
        new = []
        for i in np.flatnonzero(frontier):
            src = int(owner[i])
            for j in np.flatnonzero(adj[i] > 0):
                j = int(j)
                if assigned[j]:
                    continue
                if supported[j] and np.isfinite(coef[j, 1]) and np.sign(coef[j, 1]) != np.sign(coef[src, 1]):
                    if abs(coef[j, 1]) > 0.35 and abs(coef[src, 1]) > 0.35:
                        continue
                assigned[j] = True
                owner[j] = src
                new.append(j)
                pred[j] = coef[src, 0] + coef[src, 1] * x[j] + coef[src, 2] * z[j]
        frontier = np.zeros(n, dtype=bool)
        if not new:
            break
        frontier[np.array(new, dtype=int)] = True
    return pred


def retrofit_local(adj, neigh, x, z, y, train, teacher, teacher_slope, teacher_cmi, tau, gap):
    coef, cmi, supported = fit_local_heads(neigh, x, z, y, train)
    use = np.zeros(x.shape[0], dtype=bool)
    for i in range(x.shape[0]):
        if not supported[i]:
            continue
        fine_slope = coef[i, 1]
        disagrees = abs(fine_slope - teacher_slope[i]) >= gap
        coarse_silent = (teacher_cmi[i] < tau) or (abs(teacher_slope[i]) < 0.40)
        if cmi[i] >= tau and (disagrees or coarse_silent):
            use[i] = True
    pred = teacher.copy()
    pred[use] = coef[use, 0] + coef[use, 1] * x[use] + coef[use, 2] * z[use]
    spread = propagate_heads(adj, coef, supported, use, x, z, pred.copy())
    return pred, spread, use, supported, coef, cmi


def run_seed(seed, regime):
    rng = np.random.default_rng(seed)
    adj, half_id, super_id = build_fine_graph(rng)
    x, z, y, slope = make_response(rng, half_id, regime)
    adj_c, x_c, z_c, y_c = coarsen(adj, super_id, x, z, y)
    train, val, test = split_masks(rng, x.shape[0])

    a_f = normalize_adj(adj)
    a_c = normalize_adj((adj_c > 0).astype(np.float64))
    feats_f = np.column_stack([x, z])
    feats_c = np.column_stack([x_c, z_c])
    design_f = sgc_design(a_f, feats_f)
    design_c = sgc_design(a_c, feats_c)

    coarse_pred, coarse_coef = fit_sgc(design_c, y_c, np.ones(x_c.shape[0], dtype=bool), ridge=0.2)
    teacher = coarse_pred[super_id]

    neigh_f = neighborhood_lists(adj, 2)
    neigh_c = neighborhood_lists(adj_c > 0, 2)
    coef_c, cmi_c, coarse_head_pred = coarse_heads(neigh_c, x_c, z_c, y_c)
    teacher_slope = coef_c[super_id, 1]
    teacher_cmi = cmi_c[super_id]

    scratch_pred, _ = fit_sgc(design_f, y, train)
    # Zero-shot: apply coarse SGC weights to fine diffused features.
    # Coarse and fine designs have the same column layout.
    zero_shot = design_f @ coarse_coef

    global_coef = ridge_fit(
        np.column_stack([np.ones(int(train.sum())), x[train], z[train]]),
        y[train],
    )
    global_pred = global_coef[0] + global_coef[1] * x + global_coef[2] * z
    scratch_coef, _, scratch_sup = fit_local_heads(neigh_f, x, z, y, train)
    scratch_head = predict_heads(scratch_coef, x, z, global_pred)
    scratch_prop = propagate_heads(adj, scratch_coef, scratch_sup, scratch_sup, x, z, scratch_head.copy())
    if float(np.mean((scratch_prop[val] - y[val]) ** 2)) < float(np.mean((scratch_head[val] - y[val]) ** 2)):
        scratch_head = scratch_prop

    ordinary = distill_sgc(design_f, y, train, teacher, lam=0.35)[0]
    ordinary = project_consistency(ordinary, super_id, coarse_pred)

    best = None
    best_mse = float("inf")
    best_gate = None
    for tau in (0.02, 0.05, 0.10):
        for gap in (0.30, 0.60, 1.00):
            pred, spread, use, supported, coef, cmi = retrofit_local(
                adj, neigh_f, x, z, y, train, teacher, teacher_slope, teacher_cmi, tau, gap
            )
            pred = project_consistency(pred, super_id, coarse_pred)
            spread = project_consistency(spread, super_id, coarse_pred)
            if float(np.mean((spread[val] - y[val]) ** 2)) < float(np.mean((pred[val] - y[val]) ** 2)):
                pred = spread
            mse = float(np.mean((pred[val] - y[val]) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_gate = (tau, gap)
                best = (pred, use, supported)

    retrofit_pred, use_fine, fine_sup = best

    # Ordinary coefficient downscaling: coarse local coefficients on fine attributes.
    coef_down = np.zeros_like(y)
    for s in range(x_c.shape[0]):
        members = super_id == s
        b0, b1, b2 = coef_c[s]
        coef_down[members] = b0 + b1 * x[members] + b2 * z[members]
    coef_down = project_consistency(coef_down, super_id, coarse_pred)

    # Blend scratch GNN and teacher, weight chosen on validation.
    blend_a, blend_pred = 0.0, scratch_pred
    best_blend = float("inf")
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        pred = (1.0 - a) * scratch_pred + a * teacher
        mse = float(np.mean((pred[val] - y[val]) ** 2))
        if mse < best_blend:
            best_blend = mse
            blend_a = a
            blend_pred = pred

    methods = {
        "copy_down": teacher,
        "coef_down": coef_down,
        "zero_shot": zero_shot,
        "scratch_gnn": scratch_pred,
        "scratch_head": scratch_head,
        "blend": blend_pred,
        "ordinary_retrofit": ordinary,
        "lcmi_retrofit": retrofit_pred,
    }

    # Oracle local head: same estimator, all non-test labels.
    oracle_mask = train | val
    oracle_coef, _, oracle_sup = fit_local_heads(neigh_f, x, z, y, oracle_mask)
    oracle_global = ridge_fit(
        np.column_stack([np.ones(int(oracle_mask.sum())), x[oracle_mask], z[oracle_mask]]),
        y[oracle_mask],
    )
    oracle_fallback = oracle_global[0] + oracle_global[1] * x + oracle_global[2] * z
    oracle_pred = predict_heads(oracle_coef, x, z, oracle_fallback)
    oracle_pred = propagate_heads(adj, oracle_coef, oracle_sup, oracle_sup, x, z, oracle_pred)
    methods["oracle_head"] = oracle_pred

    out = {
        "seed": int(seed),
        "regime": regime,
        "coarse_slope_abs": float(np.mean(np.abs(coef_c[:, 1]))),
        "fine_slope_abs": float(np.mean(np.abs(slope))),
        "coarse_gnn_mse": float(np.mean((coarse_pred - y_c) ** 2)),
        "coarse_y_var": float(np.var(y_c)),
        "fine_support": float(fine_sup.mean()),
        "scratch_support": float(scratch_sup.mean()),
        "use_fine_frac": float(use_fine.mean()),
        "gate": [float(best_gate[0]), float(best_gate[1])],
        "blend_a": float(blend_a),
        "methods": {},
    }
    for name, pred in methods.items():
        slopes = slope_readout(neigh_f, x, z, pred)
        out["methods"][name] = metrics(y, pred, slope, slopes, test)

    # Direct local-head slope on held-out labels, not the prediction-surface readout.
    supported_test = test & oracle_sup
    if supported_test.any():
        direct = oracle_coef[supported_test, 1]
        out["oracle_direct_slope_rmse"] = float(np.sqrt(np.mean((direct - slope[supported_test]) ** 2)))
        out["oracle_direct_sign"] = float(np.mean(np.sign(direct) == np.sign(slope[supported_test])))
    else:
        out["oracle_direct_slope_rmse"] = float("nan")
        out["oracle_direct_sign"] = float("nan")
    out["oracle_support"] = float(oracle_sup.mean())
    return out


def aggregate(runs):
    names = list(runs[0]["methods"].keys())
    summary = {"n_seeds": len(runs), "methods": {}, "paired": {}}
    for name in names:
        summary["methods"][name] = {
            key: summarize([r["methods"][name][key] for r in runs])
            for key in ("mse", "slope_rmse", "sign_acc")
        }
    for key in (
        "coarse_slope_abs",
        "fine_slope_abs",
        "fine_support",
        "scratch_support",
        "use_fine_frac",
        "oracle_direct_slope_rmse",
        "oracle_direct_sign",
        "oracle_support",
        "coarse_gnn_mse",
        "coarse_y_var",
    ):
        summary[key] = summarize([r[key] for r in runs])
    for base in (
        "copy_down",
        "scratch_gnn",
        "scratch_head",
        "ordinary_retrofit",
        "coef_down",
        "blend",
        "zero_shot",
    ):
        summary["paired"][base] = {}
        for key in ("mse", "slope_rmse"):
            mean, t = paired_stats(
                [r["methods"]["lcmi_retrofit"][key] for r in runs],
                [r["methods"][base][key] for r in runs],
            )
            summary["paired"][base][key] = {"diff": mean, "t": t}
    return summary


def write_summary(path, payload):
    lines = ["# Idea 52 resolution retrofitting", ""]
    lines.append(f"CPU seconds: {payload['seconds']:.1f}")
    lines.append(f"Seeds: {payload['seeds']}")
    lines.append(
        f"Fine nodes: {N_SUPER * 2 * N_HALF}; coarse nodes: {N_SUPER}; communities: {N_COMM}; "
        f"train labels: {N_TRAIN}; val labels: {N_VAL}"
    )
    lines.append("")
    for regime, block in payload["regimes"].items():
        lines.append(f"## {regime}")
        lines.append("")
        lines.append(
            f"coarse |slope| {fmt(block['coarse_slope_abs'])}; "
            f"fine |slope| {fmt(block['fine_slope_abs'])}; "
            f"coarse GNN MSE {fmt(block['coarse_gnn_mse'])} vs coarse y var {fmt(block['coarse_y_var'])}; "
            f"fine-head support {fmt(block['fine_support'])}; "
            f"scratch-head support {fmt(block['scratch_support'])}; "
            f"gate uses fine head on {fmt(block['use_fine_frac'])}; "
            f"oracle support {fmt(block['oracle_support'])}; "
            f"oracle direct slope RMSE {fmt(block['oracle_direct_slope_rmse'])}; "
            f"oracle direct sign {fmt(block['oracle_direct_sign'])}"
        )
        lines.append("")
        lines.append("| method | test MSE | slope RMSE | sign acc |")
        lines.append("|---|---:|---:|---:|")
        for name, stats in block["methods"].items():
            lines.append(
                f"| {name} | {fmt(stats['mse'])} | {fmt(stats['slope_rmse'])} | {fmt(stats['sign_acc'])} |"
            )
        lines.append("")
        lines.append("lcmi_retrofit minus baseline (negative means retrofit is better):")
        lines.append("")
        for base, stats in block["paired"].items():
            lines.append(
                f"- vs {base}: MSE diff {stats['mse']['diff']:+.3f}, t = {stats['mse']['t']:.2f}; "
                f"slope diff {stats['slope_rmse']['diff']:+.3f}, t = {stats['slope_rmse']['t']:.2f}"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--seed0", type=int, default=0)
    args = parser.parse_args()
    t0 = time.time()
    payload = {"seeds": args.seeds, "regimes": {}, "runs": {}, "config": {
        "n_super": N_SUPER,
        "n_half": N_HALF,
        "n_train": N_TRAIN,
        "n_val": N_VAL,
        "slope_mag": SLOPE_MAG,
    }}
    for regime in ("cancelled", "aligned"):
        runs = []
        for k in range(args.seeds):
            seed = args.seed0 + 19 * k + (0 if regime == "cancelled" else 2000)
            run = run_seed(seed, regime)
            runs.append(run)
            m = run["methods"]
            print(
                f"{regime} seed {seed}: "
                f"lcmi {m['lcmi_retrofit']['slope_rmse']:.3f}/{m['lcmi_retrofit']['mse']:.3f} "
                f"scratchH {m['scratch_head']['slope_rmse']:.3f} "
                f"scratchG {m['scratch_gnn']['slope_rmse']:.3f} "
                f"copy {m['copy_down']['slope_rmse']:.3f} "
                f"oracle {m['oracle_head']['slope_rmse']:.3f} "
                f"coarse|b| {run['coarse_slope_abs']:.3f} "
                f"support {run['fine_support']:.2f}",
                flush=True,
            )
        payload["runs"][regime] = runs
        payload["regimes"][regime] = aggregate(runs)
    payload["seconds"] = time.time() - t0
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2))
    write_summary(out_dir / "summary.md", payload)
    print(f"done in {payload['seconds']:.1f}s")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
