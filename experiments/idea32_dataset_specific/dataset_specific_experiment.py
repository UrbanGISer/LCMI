#!/usr/bin/env python3
"""Idea 32: dataset-specific statistical learning on a non-spatial graph.

A simulator keeps the observed graph and covariates, then redraws responses.
Models trained on those simulations are compared with a generic model trained
on other graphs and with a local linear head fit directly on the observed labels.

The simulator never receives test labels. Oracle and class-matched simulators
are reported separately, because they use mechanism information the observed
labels do not identify.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


N_COMM = 6
COMM_SIZE = 64
N = N_COMM * COMM_SIZE
P_IN = 0.28
P_OUT = 0.012
NOISE = 0.55
Z_COEF = 0.45
RIDGE = 0.05
HOPS = (1, 2, 3)
SMOOTH_STEPS = (0, 1, 2, 4, 8)
CMI_GATES = (0.0, 0.02, 0.05, 0.10)
SHRINK = (0.0, 0.25, 0.5, 0.75, 1.0)


def paired_t(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    sd = diff.std(ddof=1)
    if sd == 0.0:
        return 0.0
    return float(diff.mean() / (sd / np.sqrt(len(diff))))


def sbm_graph(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    comm = np.repeat(np.arange(N_COMM), COMM_SIZE)
    same = comm[:, None] == comm[None, :]
    probs = np.where(same, P_IN, P_OUT)
    upper = rng.random((N, N)) < probs
    adj = np.triu(upper, 1)
    adj = adj | adj.T
    np.fill_diagonal(adj, False)
    # Drop isolated nodes into a random partner so every window is defined.
    deg = adj.sum(axis=1)
    for i in np.flatnonzero(deg == 0):
        j = int(rng.integers(0, N))
        if j == i:
            j = (j + 1) % N
        adj[i, j] = adj[j, i] = True
    return adj, comm


def neighbor_lists(adj: np.ndarray) -> list[list[np.ndarray]]:
    n = adj.shape[0]
    hop1 = [np.flatnonzero(adj[i]) for i in range(n)]
    hops = [hop1]
    frontier = hop1
    reached = [set(row.tolist()) | {i} for i, row in enumerate(hop1)]
    for _ in range(2):
        nxt = []
        for i in range(n):
            grown = set()
            for j in frontier[i]:
                grown.update(hop1[j].tolist())
            grown -= reached[i]
            reached[i].update(grown)
            nxt.append(np.fromiter(grown, dtype=int))
        hops.append(nxt)
        frontier = nxt
    windows = []
    for i in range(n):
        w1 = np.unique(np.concatenate(([i], hop1[i])))
        w2 = np.unique(np.concatenate((w1, hops[1][i])))
        w3 = np.unique(np.concatenate((w2, hops[2][i])))
        windows.append((w1, w2, w3))
    return windows


def draw_covariates(rng: np.random.Generator, comm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = rng.normal(size=N)
    z = rng.normal(size=N)
    # Community-specific collinearity, part of the observed covariate matrix.
    rho = np.array([0.15, 0.55, -0.35, 0.40, -0.50, 0.25])
    z = rho[comm] * x + np.sqrt(np.maximum(1.0 - rho[comm] ** 2, 0.05)) * z
    return x, z


def piecewise_slopes(rng: np.random.Generator, labels: np.ndarray, pool: np.ndarray | None = None) -> np.ndarray:
    values = pool if pool is not None else np.array([1.25, -1.05, 0.20, 0.85, -0.70, 0.45])
    chosen = rng.permutation(values)
    # If there are more labels than pool values, sample with noise.
    uniq = np.unique(labels)
    if len(uniq) != len(chosen):
        chosen = rng.choice(values, size=len(uniq), replace=True)
        chosen = chosen + rng.normal(scale=0.08, size=len(uniq))
    slope = np.empty(N)
    for lab, val in zip(uniq, chosen):
        slope[labels == lab] = val
    return slope


def smooth_slopes(rng: np.random.Generator, adj: np.ndarray) -> np.ndarray:
    raw = rng.normal(size=N)
    deg = np.maximum(adj.sum(axis=1), 1)
    field = raw.copy()
    for _ in range(6):
        field = 0.35 * field + 0.65 * (adj @ field) / deg
    field = field - field.mean()
    scale = field.std()
    if scale < 1e-8:
        field = rng.normal(size=N)
        scale = field.std()
    return 0.95 * field / scale


def global_slopes(rng: np.random.Generator) -> np.ndarray:
    return np.full(N, float(rng.uniform(-1.2, 1.2)))


def make_response(rng: np.random.Generator, x: np.ndarray, z: np.ndarray, slope: np.ndarray) -> np.ndarray:
    return 0.20 + slope * x + Z_COEF * z + rng.normal(scale=NOISE, size=N)


def split_masks(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = rng.permutation(N)
    n_train = int(0.50 * N)
    n_val = int(0.20 * N)
    train = np.zeros(N, dtype=bool)
    val = np.zeros(N, dtype=bool)
    test = np.zeros(N, dtype=bool)
    train[order[:n_train]] = True
    val[order[n_train : n_train + n_val]] = True
    test[order[n_train + n_val :]] = True
    return train, val, test


def ridge_fit(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones(len(y)), x, z))
    xtx = design.T @ design
    xtx.flat[:: xtx.shape[0] + 1] += RIDGE
    xtx[0, 0] -= RIDGE
    try:
        return np.linalg.solve(xtx, design.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(design, y, rcond=None)[0]


def local_heads(
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    observed: np.ndarray,
    hop: int,
) -> tuple[np.ndarray, np.ndarray]:
    coef = np.zeros((N, 3))
    cmi = np.zeros(N)
    hop_index = hop - 1
    for i in range(N):
        idx = windows[i][hop_index]
        idx = idx[observed[idx]]
        if idx.size < 6:
            idx = np.flatnonzero(observed)
        coef[i] = ridge_fit(x[idx], z[idx], y[idx])
        cmi[i] = gaussian_cmi(x[idx], z[idx], y[idx])
    return coef, cmi


def gaussian_cmi(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 6:
        return 0.0
    # Residualize x and y on z, then Gaussian CMI = -0.5 log(1 - r^2).
    zx = ridge_fit(z, np.zeros_like(z), x)
    zy = ridge_fit(z, np.zeros_like(z), y)
    rx = x - (zx[0] + zx[1] * z)
    ry = y - (zy[0] + zy[1] * z)
    sx = rx.std()
    sy = ry.std()
    if sx < 1e-8 or sy < 1e-8:
        return 0.0
    r = float(np.clip(np.corrcoef(rx, ry)[0, 1], -0.999, 0.999))
    return float(-0.5 * np.log(1.0 - r * r))


def predict_from_coef(coef: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return coef[:, 0] + coef[:, 1] * x + coef[:, 2] * z


def mse(yhat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    err = yhat[mask] - y[mask]
    return float(np.mean(err * err))


def slope_rmse(hat: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    err = hat[mask] - truth[mask]
    return float(np.sqrt(np.mean(err * err)))


def laplacian_smooth(adj: np.ndarray, slope: np.ndarray, steps: int) -> np.ndarray:
    if steps <= 0:
        return slope.copy()
    deg = np.maximum(adj.sum(axis=1), 1)
    out = slope.copy()
    for _ in range(steps):
        out = 0.40 * out + 0.60 * (adj @ out) / deg
    return out


def apply_slope(coef: np.ndarray, new_slope: np.ndarray, x: np.ndarray, windows, hop: int, observed: np.ndarray) -> np.ndarray:
    out = coef.copy()
    hop_index = hop - 1
    for i in range(N):
        idx = windows[i][hop_index]
        idx = idx[observed[idx]]
        if idx.size == 0:
            idx = np.flatnonzero(observed)
        xbar = float(x[idx].mean())
        out[i, 0] = coef[i, 0] + (coef[i, 1] - new_slope[i]) * xbar
        out[i, 1] = new_slope[i]
    return out


def choose_local_head(windows, x, z, y, train, val):
    best = None
    observed = train
    for hop in HOPS:
        coef, cmi = local_heads(windows, x, z, y, observed, hop)
        score = mse(predict_from_coef(coef, x, z), y, val)
        if best is None or score < best[0]:
            best = (score, hop, coef, cmi)
    return best[1], best[2], best[3]


def choose_laplacian(adj, windows, x, z, y, train, val, hop, coef):
    best = None
    for steps in SMOOTH_STEPS:
        slope = laplacian_smooth(adj, coef[:, 1], steps)
        pred = predict_from_coef(apply_slope(coef, slope, x, windows, hop, train), x, z)
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, steps, slope)
    return best[1], best[2]


def spectral_labels(adj: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    deg = adj.sum(axis=1).astype(float)
    inv = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    norm = inv[:, None] * adj * inv[None, :]
    # Normalized Laplacian eigenvectors; skip the trivial component.
    lap = np.eye(N) - norm
    _, vecs = np.linalg.eigh(lap)
    emb = vecs[:, 1 : k + 1]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)
    return kmeans(emb, k, rng)


def kmeans(points: np.ndarray, k: int, rng: np.random.Generator, rounds: int = 25) -> np.ndarray:
    centers = points[rng.choice(len(points), size=k, replace=False)]
    labels = np.zeros(len(points), dtype=int)
    for _ in range(rounds):
        dist = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)
        for c in range(k):
            members = points[labels == c]
            if len(members) == 0:
                centers[c] = points[int(rng.integers(0, len(points)))]
            else:
                centers[c] = members.mean(axis=0)
    return labels


def feature_matrix(coef1, cmi1, coef2, degree) -> np.ndarray:
    return np.column_stack(
        (
            coef1[:, 1],
            coef2[:, 1],
            cmi1,
            np.log1p(degree),
            coef1[:, 1] - coef2[:, 1],
        )
    )


def fit_corrector(features: np.ndarray, target: np.ndarray, ridge: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = features.mean(axis=0)
    sd = features.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    z = (features - mu) / sd
    design = np.column_stack((np.ones(len(z)), z))
    xtx = design.T @ design
    xtx.flat[:: xtx.shape[0] + 1] += ridge
    xtx[0, 0] -= ridge
    weights = np.linalg.solve(xtx, design.T @ target)
    return weights, mu, sd


def apply_corrector(features, weights, mu, sd) -> np.ndarray:
    z = (features - mu) / sd
    design = np.column_stack((np.ones(len(z)), z))
    return design @ weights


def simulate_task(rng, adj, windows, x, z, train, slope):
    y = make_response(rng, x, z, slope)
    coef1, cmi1 = local_heads(windows, x, z, y, train, 1)
    coef2, _ = local_heads(windows, x, z, y, train, 2)
    degree = adj.sum(axis=1).astype(float)
    feats = feature_matrix(coef1, cmi1, coef2, degree)
    return feats, slope, y, coef1, cmi1


def collect_simulations(rng, n_sims, maker):
    feats = []
    targets = []
    for _ in range(n_sims):
        f, slope = maker(rng)
        feats.append(f)
        targets.append(slope)
    return np.vstack(feats), np.concatenate(targets)


def select_shrink_and_gate(slope_hat, slope_raw, cmi, y, x, z, coef, windows, hop, train, val):
    best = None
    for shrink in SHRINK:
        blended = (1.0 - shrink) * slope_raw + shrink * slope_hat
        for gate in CMI_GATES:
            slope = blended.copy()
            slope[cmi < gate] = 0.0
            pred = predict_from_coef(apply_slope(coef, slope, x, windows, hop, train), x, z)
            score = mse(pred, y, val)
            if best is None or score < best[0]:
                best = (score, shrink, gate, slope)
    return best[1], best[2], best[3]


def global_ridge_predict(x, z, y, train):
    coef = ridge_fit(x[train], z[train], y[train])
    return coef[0] + coef[1] * x + coef[2] * z


def mean_degree(adj: np.ndarray) -> float:
    return float(adj.sum(axis=1).mean())


def window_purity(windows, comm, hop: int) -> float:
    hop_index = hop - 1
    hits = []
    for i in range(N):
        idx = windows[i][hop_index]
        hits.append(float(np.mean(comm[idx] == comm[i])))
    return float(np.mean(hits))


def run_seed(seed: int, n_generic_graphs: int, n_sims: int) -> dict:
    rng = np.random.default_rng(seed)
    adj, comm = sbm_graph(rng)
    windows = neighbor_lists(adj)
    x, z = draw_covariates(rng, comm)
    train, val, test = split_masks(rng)
    clusters = spectral_labels(adj, N_COMM, rng)

    truths = {
        "piecewise": piecewise_slopes(rng, comm),
        "smooth": smooth_slopes(rng, adj),
    }
    out = {
        "seed": seed,
        "mean_degree": mean_degree(adj),
        "purity_1hop": window_purity(windows, comm, 1),
        "settings": {},
    }

    # Generic corrector: other graphs, broad mechanism prior, never this graph.
    generic_feats = []
    generic_targets = []
    for g in range(n_generic_graphs):
        g_rng = np.random.default_rng(10_000 + 100 * seed + g)
        g_adj, g_comm = sbm_graph(g_rng)
        g_windows = neighbor_lists(g_adj)
        g_x, g_z = draw_covariates(g_rng, g_comm)
        g_train, _, _ = split_masks(g_rng)
        g_clusters = spectral_labels(g_adj, N_COMM, g_rng)
        for s in range(n_sims):
            if s % 2 == 0:
                slope = piecewise_slopes(g_rng, g_clusters)
            else:
                slope = smooth_slopes(g_rng, g_adj)
            feats, target, _, _, _ = simulate_task(g_rng, g_adj, g_windows, g_x, g_z, g_train, slope)
            generic_feats.append(feats)
            generic_targets.append(target)
    generic_w = fit_corrector(np.vstack(generic_feats), np.concatenate(generic_targets))

    for setting, truth in truths.items():
        y = make_response(rng, x, z, truth)
        hop, coef, cmi = choose_local_head(windows, x, z, y, train, val)
        local_pred = predict_from_coef(coef, x, z)
        lap_steps, lap_slope = choose_laplacian(adj, windows, x, z, y, train, val, hop, coef)
        lap_pred = predict_from_coef(apply_slope(coef, lap_slope, x, windows, hop, train), x, z)
        global_pred = global_ridge_predict(x, z, y, train)

        coef1, cmi1 = local_heads(windows, x, z, y, train, 1)
        coef2, _ = local_heads(windows, x, z, y, train, 2)
        degree = adj.sum(axis=1).astype(float)
        feats = feature_matrix(coef1, cmi1, coef2, degree)

        def score_slope(slope):
            pred = predict_from_coef(apply_slope(coef, slope, x, windows, hop, train), x, z)
            return mse(pred, y, test), slope_rmse(slope, truth, test)

        def finish(slope_hat):
            raw_mse, raw_rmse = score_slope(slope_hat)
            shrink, gate, slope = select_shrink_and_gate(
                slope_hat, coef[:, 1], cmi, y, x, z, coef, windows, hop, train, val
            )
            tuned_mse, tuned_rmse = score_slope(slope)
            return {
                "mse": raw_mse,
                "slope_rmse": raw_rmse,
                "tuned_mse": tuned_mse,
                "tuned_slope_rmse": tuned_rmse,
                "shrink": shrink,
                "gate": gate,
            }

        generic_hat = apply_corrector(feats, *generic_w)
        generic = finish(generic_hat)

        simulators = {}

        def broad_maker(sim_rng):
            if sim_rng.random() < 0.5:
                slope = piecewise_slopes(sim_rng, clusters)
            else:
                slope = smooth_slopes(sim_rng, adj)
            feats_s, target, _, _, _ = simulate_task(sim_rng, adj, windows, x, z, train, slope)
            return feats_s, target

        def class_maker(sim_rng):
            if setting == "piecewise":
                slope = piecewise_slopes(sim_rng, clusters)
            else:
                slope = smooth_slopes(sim_rng, adj)
            feats_s, target, _, _, _ = simulate_task(sim_rng, adj, windows, x, z, train, slope)
            return feats_s, target

        def mismatch_maker(sim_rng):
            slope = global_slopes(sim_rng)
            feats_s, target, _, _, _ = simulate_task(sim_rng, adj, windows, x, z, train, slope)
            return feats_s, target

        def oracle_maker(sim_rng):
            feats_s, target, _, _, _ = simulate_task(sim_rng, adj, windows, x, z, train, truth)
            return feats_s, target

        # Head-calibrated simulator uses slopes estimated from observed train labels.
        head_slope = coef1[:, 1]

        def head_maker(sim_rng):
            slope = head_slope + sim_rng.normal(scale=0.05, size=N)
            feats_s, target, _, _, _ = simulate_task(sim_rng, adj, windows, x, z, train, slope)
            return feats_s, target

        makers = {
            "ds_broad": broad_maker,
            "ds_class": class_maker,
            "ds_mismatch": mismatch_maker,
            "ds_oracle": oracle_maker,
            "ds_head": head_maker,
        }
        for name, maker in makers.items():
            sim_rng = np.random.default_rng(rng.integers(1, 1_000_000_000))
            f_mat, t_vec = collect_simulations(sim_rng, n_sims, maker)
            weights = fit_corrector(f_mat, t_vec)
            slope_hat = apply_corrector(feats, *weights)
            simulators[name] = finish(slope_hat)
            simulators[name]["raw_slope_rmse"] = slope_rmse(slope_hat, truth, test)

        # Simulation-only predictor: average the simulated conditional mean.
        # Broad prior slopes are centered near zero, so this ignores the real mechanism.
        sim_only_slope = np.zeros(N)
        sim_rng = np.random.default_rng(seed + 77)
        for _ in range(n_sims):
            if sim_rng.random() < 0.5:
                sim_only_slope += piecewise_slopes(sim_rng, clusters)
            else:
                sim_only_slope += smooth_slopes(sim_rng, adj)
        sim_only_slope /= n_sims
        sim_only_pred = 0.20 + sim_only_slope * x + Z_COEF * z
        oracle_pred = 0.20 + truth * x + Z_COEF * z

        # Corrector without local CMI, trained on the broad dataset-specific simulations.
        sim_rng = np.random.default_rng(seed + 91)
        f_mat, t_vec = collect_simulations(sim_rng, n_sims, broad_maker)
        weights_nocmi = fit_corrector(f_mat[:, [0, 1, 3, 4]], t_vec)
        slope_nocmi = apply_corrector(feats[:, [0, 1, 3, 4]], *weights_nocmi)
        nocmi = finish(slope_nocmi)

        out["settings"][setting] = {
            "hop": hop,
            "lap_steps": lap_steps,
            "local_mse": mse(local_pred, y, test),
            "local_slope_rmse": slope_rmse(coef[:, 1], truth, test),
            "laplacian_mse": mse(lap_pred, y, test),
            "laplacian_slope_rmse": slope_rmse(lap_slope, truth, test),
            "global_mse": mse(global_pred, y, test),
            "generic": generic,
            "simulators": simulators,
            "ds_broad_nocmi": nocmi,
            "sim_only_mse": mse(sim_only_pred, y, test),
            "oracle_mean_mse": mse(oracle_pred, y, test),
            "noise_floor": NOISE ** 2,
        }
    return out


def summarize(runs: list[dict]) -> dict:
    summary = {"n_seeds": len(runs), "settings": {}}
    for setting in ("piecewise", "smooth"):
        block = {}
        keys = [
            ("local_mse", lambda r: r["settings"][setting]["local_mse"]),
            ("laplacian_mse", lambda r: r["settings"][setting]["laplacian_mse"]),
            ("global_mse", lambda r: r["settings"][setting]["global_mse"]),
            ("generic_mse", lambda r: r["settings"][setting]["generic"]["mse"]),
            ("ds_broad_mse", lambda r: r["settings"][setting]["simulators"]["ds_broad"]["mse"]),
            ("ds_class_mse", lambda r: r["settings"][setting]["simulators"]["ds_class"]["mse"]),
            ("ds_head_mse", lambda r: r["settings"][setting]["simulators"]["ds_head"]["mse"]),
            ("ds_mismatch_mse", lambda r: r["settings"][setting]["simulators"]["ds_mismatch"]["mse"]),
            ("ds_oracle_mse", lambda r: r["settings"][setting]["simulators"]["ds_oracle"]["mse"]),
            ("ds_broad_nocmi_mse", lambda r: r["settings"][setting]["ds_broad_nocmi"]["mse"]),
            ("generic_tuned_mse", lambda r: r["settings"][setting]["generic"]["tuned_mse"]),
            ("ds_broad_tuned_mse", lambda r: r["settings"][setting]["simulators"]["ds_broad"]["tuned_mse"]),
            ("ds_oracle_tuned_mse", lambda r: r["settings"][setting]["simulators"]["ds_oracle"]["tuned_mse"]),
            ("sim_only_mse", lambda r: r["settings"][setting]["sim_only_mse"]),
            ("oracle_mean_mse", lambda r: r["settings"][setting]["oracle_mean_mse"]),
            ("local_slope_rmse", lambda r: r["settings"][setting]["local_slope_rmse"]),
            ("generic_slope_rmse", lambda r: r["settings"][setting]["generic"]["slope_rmse"]),
            ("ds_broad_slope_rmse", lambda r: r["settings"][setting]["simulators"]["ds_broad"]["slope_rmse"]),
            ("ds_oracle_slope_rmse", lambda r: r["settings"][setting]["simulators"]["ds_oracle"]["slope_rmse"]),
            ("ds_class_slope_rmse", lambda r: r["settings"][setting]["simulators"]["ds_class"]["slope_rmse"]),
            ("ds_mismatch_slope_rmse", lambda r: r["settings"][setting]["simulators"]["ds_mismatch"]["slope_rmse"]),
            ("laplacian_slope_rmse", lambda r: r["settings"][setting]["laplacian_slope_rmse"]),
        ]
        arrays = {}
        for name, getter in keys:
            arr = np.array([getter(r) for r in runs], dtype=float)
            arrays[name] = arr
            block[name] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1))}
        comparisons = {
            "ds_broad_minus_local": arrays["ds_broad_mse"] - arrays["local_mse"],
            "ds_broad_minus_generic": arrays["ds_broad_mse"] - arrays["generic_mse"],
            "ds_broad_minus_laplacian": arrays["ds_broad_mse"] - arrays["laplacian_mse"],
            "generic_minus_local": arrays["generic_mse"] - arrays["local_mse"],
            "ds_class_minus_local": arrays["ds_class_mse"] - arrays["local_mse"],
            "ds_oracle_minus_local": arrays["ds_oracle_mse"] - arrays["local_mse"],
            "ds_head_minus_local": arrays["ds_head_mse"] - arrays["local_mse"],
            "ds_mismatch_minus_local": arrays["ds_mismatch_mse"] - arrays["local_mse"],
            "ds_broad_nocmi_minus_ds_broad": arrays["ds_broad_nocmi_mse"] - arrays["ds_broad_mse"],
            "ds_broad_tuned_minus_local": arrays["ds_broad_tuned_mse"] - arrays["local_mse"],
            "ds_oracle_minus_generic": arrays["ds_oracle_mse"] - arrays["generic_mse"],
            "ds_class_minus_generic": arrays["ds_class_mse"] - arrays["generic_mse"],
            "ds_broad_slope_minus_local": arrays["ds_broad_slope_rmse"] - arrays["local_slope_rmse"],
            "ds_oracle_slope_minus_broad": arrays["ds_oracle_slope_rmse"] - arrays["ds_broad_slope_rmse"],
        }
        block["paired"] = {}
        for name, diff in comparisons.items():
            block["paired"][name] = {
                "mean": float(diff.mean()),
                "sd": float(diff.std(ddof=1)),
                "t": paired_t(diff),
                "wins": int(np.sum(diff < 0)),
            }
        block["mean_degree"] = float(np.mean([r["mean_degree"] for r in runs]))
        block["purity_1hop"] = float(np.mean([r["purity_1hop"] for r in runs]))
        block["hop_mean"] = float(np.mean([r["settings"][setting]["hop"] for r in runs]))
        summary["settings"][setting] = block
    return summary


def write_summary_md(summary: dict, path: Path, elapsed: float) -> None:
    lines = [
        "# Idea 32 experiment summary",
        "",
        f"seeds: {summary['n_seeds']}",
        f"elapsed_sec: {elapsed:.1f}",
        "",
    ]
    for setting, block in summary["settings"].items():
        lines.append(f"## {setting}")
        lines.append("")
        lines.append(f"mean degree {block['mean_degree']:.2f}, 1-hop purity {block['purity_1hop']:.3f}, mean hop {block['hop_mean']:.2f}")
        lines.append("")
        for key in (
            "global_mse",
            "local_mse",
            "laplacian_mse",
            "generic_mse",
            "ds_broad_mse",
            "ds_class_mse",
            "ds_head_mse",
            "ds_mismatch_mse",
            "ds_oracle_mse",
            "ds_broad_tuned_mse",
            "sim_only_mse",
            "oracle_mean_mse",
            "local_slope_rmse",
            "laplacian_slope_rmse",
            "ds_broad_slope_rmse",
            "ds_oracle_slope_rmse",
            "ds_mismatch_slope_rmse",
        ):
            item = block[key]
            lines.append(f"- {key}: {item['mean']:.3f} ± {item['sd']:.3f}")
        lines.append("")
        for key, item in block["paired"].items():
            lines.append(
                f"- {key}: {item['mean']:+.3f} ± {item['sd']:.3f}, t = {item['t']:.2f}, wins {item['wins']}/{summary['n_seeds']}"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--generic-graphs", type=int, default=4)
    parser.add_argument("--sims", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    t0 = time.time()
    runs = []
    for seed in range(args.seeds):
        print(f"seed {seed}", flush=True)
        runs.append(run_seed(seed, args.generic_graphs, args.sims))
    elapsed = time.time() - t0
    summary = summarize(runs)
    summary["elapsed_sec"] = elapsed
    summary["n_generic_graphs"] = args.generic_graphs
    summary["n_sims"] = args.sims
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "runs.json").write_text(json.dumps(runs, indent=2))
    (args.out / "aggregate.json").write_text(json.dumps(summary, indent=2))
    write_summary_md(summary, args.out / "summary.md", elapsed)
    print(f"elapsed {elapsed:.1f}s", flush=True)
    print((args.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
