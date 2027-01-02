#!/usr/bin/env python3
"""Idea 24: amortized inference of local effects on a non-spatial graph.

A model is trained on simulated graphs whose local slopes are known. On a new
graph it estimates local effects by one forward pass. That estimate is compared
with a local linear head fit directly on the observed graph, and with a generic
model trained on the same simulations without the local-effect target.

The graph is a stochastic block model. There are no coordinates.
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
Z_COEF = 0.45
INTERCEPT = 0.20
RIDGE = 0.05
HEAD_RIDGE = 0.50
HOPS = (1, 2, 3)
SMOOTH_STEPS = (0, 1, 2, 4, 8)
SHRINK = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0)
PIECEWISE_POOL = np.array([1.25, -1.05, 0.20, 0.85, -0.70, 0.45])
SEED_BASE = 24_000

REGIMES = {
    "main": {"train_frac": 0.50, "val_frac": 0.20, "noise": 0.55},
    "sparse": {"train_frac": 0.25, "val_frac": 0.20, "noise": 0.85},
}
SETTINGS = ("piecewise", "smooth")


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
    deg = adj.sum(axis=1)
    for i in np.flatnonzero(deg == 0):
        j = int(rng.integers(0, N))
        if j == i:
            j = (j + 1) % N
        adj[i, j] = adj[j, i] = True
    return adj, comm


def neighbor_lists(adj: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    hop1 = [np.flatnonzero(adj[i]) for i in range(N)]
    hops = [hop1]
    frontier = hop1
    reached = [set(row.tolist()) | {i} for i, row in enumerate(hop1)]
    for _ in range(2):
        nxt = []
        for i in range(N):
            grown = set()
            for j in frontier[i]:
                grown.update(hop1[j].tolist())
            grown -= reached[i]
            reached[i].update(grown)
            nxt.append(np.fromiter(grown, dtype=int))
        hops.append(nxt)
        frontier = nxt
    windows = []
    for i in range(N):
        w1 = np.unique(np.concatenate(([i], hop1[i])))
        w2 = np.unique(np.concatenate((w1, hops[1][i])))
        w3 = np.unique(np.concatenate((w2, hops[2][i])))
        windows.append((w1, w2, w3))
    return windows


def draw_covariates(rng: np.random.Generator, comm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = rng.normal(size=N)
    z = rng.normal(size=N)
    rho = np.array([0.15, 0.55, -0.35, 0.40, -0.50, 0.25])
    z = rho[comm] * x + np.sqrt(np.maximum(1.0 - rho[comm] ** 2, 0.05)) * z
    return x, z


def piecewise_slopes(rng: np.random.Generator, labels: np.ndarray) -> np.ndarray:
    chosen = rng.permutation(PIECEWISE_POOL)
    slope = np.empty(N)
    for lab, val in zip(np.unique(labels), chosen):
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


def draw_slopes(rng: np.random.Generator, setting: str, adj: np.ndarray, comm: np.ndarray) -> np.ndarray:
    if setting == "piecewise":
        return piecewise_slopes(rng, comm)
    if setting == "smooth":
        return smooth_slopes(rng, adj)
    if setting == "mixed":
        if rng.random() < 0.5:
            return piecewise_slopes(rng, comm)
        return smooth_slopes(rng, adj)
    if setting == "global":
        return np.full(N, float(rng.uniform(-1.2, 1.2)))
    raise ValueError(setting)


def make_response(
    rng: np.random.Generator, x: np.ndarray, z: np.ndarray, slope: np.ndarray, noise: float
) -> np.ndarray:
    return INTERCEPT + slope * x + Z_COEF * z + rng.normal(scale=noise, size=N)


def split_masks(
    rng: np.random.Generator, train_frac: float, val_frac: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = rng.permutation(N)
    n_train = int(train_frac * N)
    n_val = int(val_frac * N)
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


def gaussian_cmi(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 6:
        return 0.0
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


def window_moments(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = float(len(y))
    if n < 2:
        return np.zeros(10)
    mx, mz, my = float(x.mean()), float(z.mean()), float(y.mean())
    xc, zc, yc = x - mx, z - mz, y - my
    vx = float(np.mean(xc * xc))
    vz = float(np.mean(zc * zc))
    vy = float(np.mean(yc * yc))
    cxy = float(np.mean(xc * yc))
    cxz = float(np.mean(xc * zc))
    czy = float(np.mean(zc * yc))
    return np.array([n, mx, mz, my, vx, vz, vy, cxy, cxz, czy], dtype=float)


def local_heads(
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    observed: np.ndarray,
    hop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coef = np.zeros((N, 3))
    cmi = np.zeros(N)
    moments = np.zeros((N, 10))
    hop_index = hop - 1
    fallback = np.flatnonzero(observed)
    for i in range(N):
        idx = windows[i][hop_index]
        idx = idx[observed[idx]]
        if idx.size < 6:
            idx = fallback
        coef[i] = ridge_fit(x[idx], z[idx], y[idx])
        cmi[i] = gaussian_cmi(x[idx], z[idx], y[idx])
        moments[i] = window_moments(x[idx], z[idx], y[idx])
    return coef, cmi, moments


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


def apply_slope(
    coef: np.ndarray,
    new_slope: np.ndarray,
    x: np.ndarray,
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    hop: int,
    observed: np.ndarray,
) -> np.ndarray:
    out = coef.copy()
    hop_index = hop - 1
    fallback = np.flatnonzero(observed)
    for i in range(N):
        idx = windows[i][hop_index]
        idx = idx[observed[idx]]
        if idx.size == 0:
            idx = fallback
        xbar = float(x[idx].mean())
        out[i, 0] = coef[i, 0] + (coef[i, 1] - new_slope[i]) * xbar
        out[i, 1] = new_slope[i]
    return out


def choose_local_head(windows, x, z, y, train, val):
    best = None
    for hop in HOPS:
        coef, cmi, moments = local_heads(windows, x, z, y, train, hop)
        score = mse(predict_from_coef(coef, x, z), y, val)
        if best is None or score < best[0]:
            best = (score, hop, coef, cmi, moments)
    hop = best[1]
    coef1, cmi1, mom1 = local_heads(windows, x, z, y, train, 1)
    coef2, cmi2, mom2 = local_heads(windows, x, z, y, train, 2)
    return hop, best[2], best[3], coef1, cmi1, mom1, coef2, cmi2, mom2


def choose_laplacian(adj, windows, x, z, y, train, val, hop, coef):
    best = None
    for steps in SMOOTH_STEPS:
        slope = laplacian_smooth(adj, coef[:, 1], steps)
        pred = predict_from_coef(apply_slope(coef, slope, x, windows, hop, train), x, z)
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, steps, slope)
    return best[1], best[2]


def global_ridge(x, z, y, train) -> np.ndarray:
    return ridge_fit(x[train], z[train], y[train])


def shrink_to_global(local_slope: np.ndarray, global_slope: float, windows, x, z, y, train, val, hop, coef):
    best = None
    for alpha in SHRINK:
        slope = (1.0 - alpha) * local_slope + alpha * global_slope
        pred = predict_from_coef(apply_slope(coef, slope, x, windows, hop, train), x, z)
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, alpha, slope)
    return best[1], best[2]


def raw_features(mom1, cmi1, mom2, cmi2, degree) -> np.ndarray:
    return np.column_stack((mom1, cmi1, mom2, cmi2, np.log1p(degree)))


def head_features(coef1, cmi1, coef2, cmi2, degree, mom1, mom2) -> np.ndarray:
    return np.column_stack(
        (
            coef1[:, 1],
            coef2[:, 1],
            coef1[:, 0],
            coef1[:, 2],
            cmi1,
            cmi2,
            np.log1p(degree),
            coef1[:, 1] - coef2[:, 1],
            mom1[:, 0],
            mom2[:, 0],
            mom1[:, 4],
            mom1[:, 7],
        )
    )


def standardize_fit(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = features.mean(axis=0)
    sd = features.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def ridge_weights(features: np.ndarray, target: np.ndarray, ridge: float = HEAD_RIDGE) -> dict:
    mu, sd = standardize_fit(features)
    z = (features - mu) / sd
    design = np.column_stack((np.ones(len(z)), z))
    xtx = design.T @ design
    xtx.flat[:: xtx.shape[0] + 1] += ridge
    xtx[0, 0] -= ridge
    weights = np.linalg.solve(xtx, design.T @ target)
    return {"kind": "ridge", "mu": mu, "sd": sd, "weights": weights}


def ridge_predict(model: dict, features: np.ndarray) -> np.ndarray:
    z = (features - model["mu"]) / model["sd"]
    design = np.column_stack((np.ones(len(z)), z))
    return design @ model["weights"]


def mlp_fit(
    features: np.ndarray,
    target: np.ndarray,
    rng: np.random.Generator,
    hidden: int = 32,
    steps: int = 350,
    lr: float = 0.03,
) -> dict:
    mu, sd = standardize_fit(features)
    x = (features - mu) / sd
    y = target.astype(float)
    y_mu = float(y.mean())
    y_sd = float(y.std())
    if y_sd < 1e-6:
        y_sd = 1.0
    yt = (y - y_mu) / y_sd
    n, d = x.shape
    w1 = rng.normal(scale=0.25, size=(d, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(scale=0.25, size=(hidden,))
    b2 = 0.0
    # Adam
    m = [np.zeros_like(w1), np.zeros_like(b1), np.zeros_like(w2), 0.0]
    v = [np.zeros_like(w1), np.zeros_like(b1), np.zeros_like(w2), 0.0]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    batch = min(512, n)
    for t in range(1, steps + 1):
        idx = rng.integers(0, n, size=batch)
        xb = x[idx]
        yb = yt[idx]
        h = np.tanh(xb @ w1 + b1)
        pred = h @ w2 + b2
        err = (pred - yb) / batch
        gw2 = h.T @ err
        gb2 = float(err.sum())
        dh = err[:, None] * w2[None, :]
        dz = dh * (1.0 - h * h)
        gw1 = xb.T @ dz
        gb1 = dz.sum(axis=0)
        grads = [gw1, gb1, gw2, gb2]
        params = [w1, b1, w2, b2]
        for i, g in enumerate(grads):
            m[i] = beta1 * m[i] + (1.0 - beta1) * g
            v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
            mhat = m[i] / (1.0 - beta1**t)
            vhat = v[i] / (1.0 - beta2**t)
            params[i] = params[i] - lr * mhat / (np.sqrt(vhat) + eps)
        w1, b1, w2, b2 = params
    return {
        "kind": "mlp",
        "mu": mu,
        "sd": sd,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "y_mu": y_mu,
        "y_sd": y_sd,
    }


def mlp_predict(model: dict, features: np.ndarray) -> np.ndarray:
    x = (features - model["mu"]) / model["sd"]
    h = np.tanh(x @ model["w1"] + model["b1"])
    pred = h @ model["w2"] + model["b2"]
    return pred * model["y_sd"] + model["y_mu"]


def model_predict(model: dict, features: np.ndarray) -> np.ndarray:
    if model["kind"] == "ridge":
        return ridge_predict(model, features)
    return mlp_predict(model, features)


def select_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    ridge = ridge_weights(train_x, train_y)
    mlp = mlp_fit(train_x, train_y, rng)
    ridge_err = float(np.mean((ridge_predict(ridge, val_x) - val_y) ** 2))
    mlp_err = float(np.mean((mlp_predict(mlp, val_x) - val_y) ** 2))
    if mlp_err < ridge_err:
        mlp["val_mse"] = mlp_err
        mlp["ridge_val_mse"] = ridge_err
        return mlp
    ridge["val_mse"] = ridge_err
    ridge["mlp_val_mse"] = mlp_err
    return ridge


def neighbor_mean(adj: np.ndarray, values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    masked = np.where(observed, values, 0.0)
    counts = adj @ observed.astype(float)
    summed = adj @ masked
    out = np.zeros(N)
    good = counts > 0
    out[good] = summed[good] / counts[good]
    if np.any(~good):
        fill = float(values[observed].mean()) if np.any(observed) else 0.0
        out[~good] = fill
    return out


def generic_node_features(adj, x, z, y, train, degree) -> np.ndarray:
    y_obs = np.where(train, y, 0.0)
    return np.column_stack(
        (
            x,
            z,
            neighbor_mean(adj, x, np.ones(N, dtype=bool)),
            neighbor_mean(adj, z, np.ones(N, dtype=bool)),
            neighbor_mean(adj, y_obs, train),
            np.log1p(degree),
            train.astype(float),
        )
    )


def pack_graph(rng: np.random.Generator, setting: str, regime: dict) -> dict:
    adj, comm = sbm_graph(rng)
    windows = neighbor_lists(adj)
    x, z = draw_covariates(rng, comm)
    slope = draw_slopes(rng, setting, adj, comm)
    y = make_response(rng, x, z, slope, regime["noise"])
    train, val, test = split_masks(rng, regime["train_frac"], regime["val_frac"])
    degree = adj.sum(axis=1).astype(float)
    hop, coef, cmi, coef1, cmi1, mom1, coef2, cmi2, mom2 = choose_local_head(
        windows, x, z, y, train, val
    )
    raw = raw_features(mom1, cmi1, mom2, cmi2, degree)
    head = head_features(coef1, cmi1, coef2, cmi2, degree, mom1, mom2)
    node = generic_node_features(adj, x, z, y, train, degree)
    return {
        "adj": adj,
        "comm": comm,
        "windows": windows,
        "x": x,
        "z": z,
        "y": y,
        "slope": slope,
        "train": train,
        "val": val,
        "test": test,
        "degree": degree,
        "hop": hop,
        "coef": coef,
        "cmi": cmi,
        "coef1": coef1,
        "raw": raw,
        "head": head,
        "node": node,
        "mean_degree": float(degree.mean()),
        "purity": purity_1hop(windows, comm),
    }


def purity_1hop(windows, comm) -> float:
    hits = []
    for i in range(N):
        idx = windows[i][0]
        hits.append(float(np.mean(comm[idx] == comm[i])))
    return float(np.mean(hits))


def collect_rows(graphs: list[dict], key: str, target: str) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for g in graphs:
        xs.append(g[key])
        if target == "slope":
            ys.append(g["slope"])
        elif target == "y":
            ys.append(g["y"])
        elif target == "cmi_unsigned":
            ys.append(g["cmi"])
        else:
            raise ValueError(target)
    return np.vstack(xs), np.concatenate(ys)


def finish_slopes(graph: dict, slope_hat: np.ndarray) -> dict:
    pred = predict_from_coef(
        apply_slope(graph["coef"], slope_hat, graph["x"], graph["windows"], graph["hop"], graph["train"]),
        graph["x"],
        graph["z"],
    )
    return {
        "mse": mse(pred, graph["y"], graph["test"]),
        "slope_rmse": slope_rmse(slope_hat, graph["slope"], graph["test"]),
        "model": None,
    }


def extract_slopes_from_yhat(graph: dict, yhat: np.ndarray) -> np.ndarray:
    coef, _, _ = local_heads(graph["windows"], graph["x"], graph["z"], yhat, graph["train"], graph["hop"])
    return coef[:, 1]


def train_bank(rng: np.random.Generator, n_graphs: int, regime: dict, setting: str) -> list[dict]:
    graphs = []
    for _ in range(n_graphs):
        graphs.append(pack_graph(rng, setting, regime))
    return graphs


def run_cell(seed: int, regime_name: str, setting: str, n_train_graphs: int, n_val_graphs: int) -> dict:
    regime = REGIMES[regime_name]
    rng = np.random.default_rng(SEED_BASE + 1000 * seed + 17 * (0 if regime_name == "main" else 1) + (0 if setting == "piecewise" else 3))

    train_graphs = train_bank(rng, n_train_graphs, regime, "mixed")
    val_graphs = train_bank(rng, n_val_graphs, regime, "mixed")
    mismatch_graphs = train_bank(rng, n_train_graphs, regime, "global")
    test_graph = pack_graph(rng, setting, regime)

    # Direct local relationship on the observed graph.
    local_slope = test_graph["coef"][:, 1]
    local_pred = predict_from_coef(test_graph["coef"], test_graph["x"], test_graph["z"])
    lap_steps, lap_slope = choose_laplacian(
        test_graph["adj"],
        test_graph["windows"],
        test_graph["x"],
        test_graph["z"],
        test_graph["y"],
        test_graph["train"],
        test_graph["val"],
        test_graph["hop"],
        test_graph["coef"],
    )
    gcoef = global_ridge(test_graph["x"], test_graph["z"], test_graph["y"], test_graph["train"])
    global_pred = gcoef[0] + gcoef[1] * test_graph["x"] + gcoef[2] * test_graph["z"]
    shrink_alpha, shrink_slope = shrink_to_global(
        local_slope,
        float(gcoef[1]),
        test_graph["windows"],
        test_graph["x"],
        test_graph["z"],
        test_graph["y"],
        test_graph["train"],
        test_graph["val"],
        test_graph["hop"],
        test_graph["coef"],
    )

    # Amortized local-effect models. Weights are fit only on simulated graphs.
    raw_tr, slope_tr = collect_rows(train_graphs, "raw", "slope")
    raw_va, slope_va = collect_rows(val_graphs, "raw", "slope")
    head_tr, _ = collect_rows(train_graphs, "head", "slope")
    head_va, _ = collect_rows(val_graphs, "head", "slope")
    node_tr, y_tr = collect_rows(train_graphs, "node", "y")
    node_va, y_va = collect_rows(val_graphs, "node", "y")
    amort_raw = select_model(raw_tr, slope_tr, raw_va, slope_va, np.random.default_rng(SEED_BASE + seed + 11))
    amort_head = select_model(head_tr, slope_tr, head_va, slope_va, np.random.default_rng(SEED_BASE + seed + 13))

    # Generic models: same simulations, no local-effect target.
    generic_node = select_model(node_tr, y_tr, node_va, y_va, np.random.default_rng(SEED_BASE + seed + 17))
    generic_raw_y = select_model(raw_tr, y_tr_from_raw(train_graphs), raw_va, y_tr_from_raw(val_graphs), np.random.default_rng(SEED_BASE + seed + 19))

    # Generic model fit on the observed graph, still without a local-effect target.
    generic_obs = select_model(
        test_graph["head"][test_graph["train"]],
        test_graph["y"][test_graph["train"]],
        test_graph["head"][test_graph["val"]],
        test_graph["y"][test_graph["val"]],
        np.random.default_rng(SEED_BASE + seed + 31),
    )
    obs_sim_pred = model_predict(generic_node, test_graph["node"])
    generic_finetune = select_model(
        np.column_stack((test_graph["head"][test_graph["train"]], obs_sim_pred[test_graph["train"]])),
        test_graph["y"][test_graph["train"]],
        np.column_stack((test_graph["head"][test_graph["val"]], obs_sim_pred[test_graph["val"]])),
        test_graph["y"][test_graph["val"]],
        np.random.default_rng(SEED_BASE + seed + 41),
    )
    # Same local features as the amortized model, trained on simulations to predict y.
    head_y_tr = collect_rows(train_graphs, "head", "y")[1]
    head_y_va = collect_rows(val_graphs, "head", "y")[1]
    generic_head_y = select_model(head_tr, head_y_tr, head_va, head_y_va, np.random.default_rng(SEED_BASE + seed + 43))

    # Same slope architecture, trained to predict unsigned local CMI rather than signed slope.
    cmi_tr = collect_rows(train_graphs, "head", "cmi_unsigned")[1]
    cmi_va = collect_rows(val_graphs, "head", "cmi_unsigned")[1]
    generic_cmi = select_model(head_tr, cmi_tr, head_va, cmi_va, np.random.default_rng(SEED_BASE + seed + 23))

    # Shuffled local-effect labels: architecture sees a slope-shaped target with the pairing broken.
    shuffled = slope_tr.copy()
    rng.shuffle(shuffled)
    shuffled_va = slope_va.copy()
    rng.shuffle(shuffled_va)
    amort_shuffled = select_model(head_tr, shuffled, head_va, shuffled_va, np.random.default_rng(SEED_BASE + seed + 29))

    # Prior mismatch: local-effect target, but simulations use a global slope.
    mis_tr, mis_slope = collect_rows(mismatch_graphs, "head", "slope")
    amort_mismatch = ridge_weights(mis_tr, mis_slope)

    # No-y amortization: drop response moments and local slopes, keep graph and covariates.
    noy_tr = drop_response_features(raw_tr)
    amort_noy = ridge_weights(noy_tr, slope_tr)

    raw_hat = model_predict(amort_raw, test_graph["raw"])
    head_hat = model_predict(amort_head, test_graph["head"])
    mismatch_hat = model_predict(amort_mismatch, test_graph["head"])
    shuffled_hat = model_predict(amort_shuffled, test_graph["head"])
    noy_hat = model_predict(amort_noy, drop_response_features(test_graph["raw"]))

    generic_yhat = model_predict(generic_node, test_graph["node"])
    generic_slope = extract_slopes_from_yhat(test_graph, generic_yhat)
    generic_raw_yhat_node = raw_to_node_yhat(test_graph, model_predict(generic_raw_y, test_graph["raw"]))
    generic_raw_slope = extract_slopes_from_yhat(test_graph, generic_raw_yhat_node)
    generic_obs_yhat = model_predict(generic_obs, test_graph["head"])
    generic_obs_slope = extract_slopes_from_yhat(test_graph, generic_obs_yhat)
    generic_ft_yhat = model_predict(
        generic_finetune,
        np.column_stack((test_graph["head"], obs_sim_pred)),
    )
    generic_ft_slope = extract_slopes_from_yhat(test_graph, generic_ft_yhat)
    generic_head_yhat = model_predict(generic_head_y, test_graph["head"])
    generic_head_slope = extract_slopes_from_yhat(test_graph, generic_head_yhat)

    # Unsigned CMI model does not output a signed effect. Read a slope by scaling the local head
    # with the predicted dependence, which uses the local-effect target only through the baseline.
    cmi_hat = np.maximum(model_predict(generic_cmi, test_graph["head"]), 0.0)
    cmi_scale = cmi_hat / np.maximum(np.median(cmi_hat[cmi_hat > 0]) if np.any(cmi_hat > 0) else 1.0, 1e-6)
    cmi_slope = local_slope * np.clip(cmi_scale, 0.0, 2.0)

    # Shuffled observed labels on the test graph: local effects should collapse.
    y_shuf = test_graph["y"].copy()
    rng.shuffle(y_shuf)
    hop_s, coef_s, _, coef1_s, cmi1_s, mom1_s, coef2_s, cmi2_s, mom2_s = choose_local_head(
        test_graph["windows"], test_graph["x"], test_graph["z"], y_shuf, test_graph["train"], test_graph["val"]
    )
    raw_s = raw_features(mom1_s, cmi1_s, mom2_s, cmi2_s, test_graph["degree"])
    head_s = head_features(coef1_s, cmi1_s, coef2_s, cmi2_s, test_graph["degree"], mom1_s, mom2_s)
    shuf_local = coef_s[:, 1]
    shuf_amort = model_predict(amort_head, head_s)

    methods = {
        "local": finish_slopes(test_graph, local_slope),
        "laplacian": finish_slopes(test_graph, lap_slope),
        "shrink": finish_slopes(test_graph, shrink_slope),
        "amort_raw": finish_slopes(test_graph, raw_hat),
        "amort_head": finish_slopes(test_graph, head_hat),
        "generic_node": finish_slopes(test_graph, generic_slope),
        "generic_raw_y": finish_slopes(test_graph, generic_raw_slope),
        "generic_obs": finish_slopes(test_graph, generic_obs_slope),
        "generic_finetune": finish_slopes(test_graph, generic_ft_slope),
        "generic_head_y": finish_slopes(test_graph, generic_head_slope),
        "generic_cmi": finish_slopes(test_graph, cmi_slope),
        "amort_mismatch": finish_slopes(test_graph, mismatch_hat),
        "amort_shuffled": finish_slopes(test_graph, shuffled_hat),
        "amort_noy": finish_slopes(test_graph, noy_hat),
    }
    methods["local"]["mse"] = mse(local_pred, test_graph["y"], test_graph["test"])
    methods["generic_node"]["y_mse"] = mse(generic_yhat, test_graph["y"], test_graph["test"])
    methods["generic_obs"]["y_mse"] = mse(generic_obs_yhat, test_graph["y"], test_graph["test"])
    methods["generic_finetune"]["y_mse"] = mse(generic_ft_yhat, test_graph["y"], test_graph["test"])
    methods["generic_head_y"]["y_mse"] = mse(generic_head_yhat, test_graph["y"], test_graph["test"])
    methods["generic_raw_y"]["y_mse"] = mse(generic_raw_yhat_node, test_graph["y"], test_graph["test"])
    methods["global"] = {
        "mse": mse(global_pred, test_graph["y"], test_graph["test"]),
        "slope_rmse": slope_rmse(np.full(N, gcoef[1]), test_graph["slope"], test_graph["test"]),
    }

    return {
        "seed": seed,
        "regime": regime_name,
        "setting": setting,
        "hop": int(test_graph["hop"]),
        "lap_steps": int(lap_steps),
        "shrink_alpha": float(shrink_alpha),
        "mean_degree": test_graph["mean_degree"],
        "purity_1hop": test_graph["purity"],
        "amort_raw_kind": amort_raw["kind"],
        "amort_head_kind": amort_head["kind"],
        "generic_node_kind": generic_node["kind"],
        "generic_obs_kind": generic_obs["kind"],
        "generic_finetune_kind": generic_finetune["kind"],
        "methods": {k: {kk: vv for kk, vv in rec.items() if kk != "model"} for k, rec in methods.items()},
        "shuffle_local_slope_rmse": slope_rmse(shuf_local, test_graph["slope"], test_graph["test"]),
        "shuffle_amort_slope_rmse": slope_rmse(shuf_amort, test_graph["slope"], test_graph["test"]),
        "oracle_mse": mse(INTERCEPT + test_graph["slope"] * test_graph["x"] + Z_COEF * test_graph["z"], test_graph["y"], test_graph["test"]),
        "noise_floor": regime["noise"] ** 2,
    }


def y_tr_from_raw(graphs: list[dict]) -> np.ndarray:
    return np.concatenate([g["y"] for g in graphs])


def drop_response_features(raw: np.ndarray) -> np.ndarray:
    # mom1: n, mx, mz, my, vx, vz, vy, cxy, cxz, czy then cmi1, same for hop2, then degree.
    # Keep n, mx, mz, vx, vz, cxz, and degree. Drop every column that uses y.
    keep = [0, 1, 2, 4, 5, 8, 11, 12, 13, 15, 16, 19, 22]
    return raw[:, keep]


def raw_to_node_yhat(graph: dict, window_yhat: np.ndarray) -> np.ndarray:
    # The raw generic model predicts the node's own y from window summaries.
    return window_yhat


def summarize(runs: list[dict]) -> dict:
    summary = {"n_seeds": len({r["seed"] for r in runs}), "cells": {}}
    method_names = [
        "local",
        "laplacian",
        "shrink",
        "global",
        "amort_raw",
        "amort_head",
        "generic_node",
        "generic_raw_y",
        "generic_obs",
        "generic_finetune",
        "generic_head_y",
        "generic_cmi",
        "amort_mismatch",
        "amort_shuffled",
        "amort_noy",
    ]
    for regime_name in REGIMES:
        for setting in SETTINGS:
            cell_runs = [r for r in runs if r["regime"] == regime_name and r["setting"] == setting]
            block = {
                "mean_degree": float(np.mean([r["mean_degree"] for r in cell_runs])),
                "purity_1hop": float(np.mean([r["purity_1hop"] for r in cell_runs])),
                "hop_mean": float(np.mean([r["hop"] for r in cell_runs])),
                "amort_raw_mlp_frac": float(np.mean([r["amort_raw_kind"] == "mlp" for r in cell_runs])),
                "amort_head_mlp_frac": float(np.mean([r["amort_head_kind"] == "mlp" for r in cell_runs])),
                "shuffle_local_slope_rmse": mean_sd([r["shuffle_local_slope_rmse"] for r in cell_runs]),
                "shuffle_amort_slope_rmse": mean_sd([r["shuffle_amort_slope_rmse"] for r in cell_runs]),
                "oracle_mse": mean_sd([r["oracle_mse"] for r in cell_runs]),
                "generic_node_y_mse": mean_sd([r["methods"]["generic_node"]["y_mse"] for r in cell_runs]),
                "generic_obs_y_mse": mean_sd([r["methods"]["generic_obs"]["y_mse"] for r in cell_runs]),
                "generic_finetune_y_mse": mean_sd([r["methods"]["generic_finetune"]["y_mse"] for r in cell_runs]),
                "generic_head_y_mse": mean_sd([r["methods"]["generic_head_y"]["y_mse"] for r in cell_runs]),
                "generic_raw_y_mse": mean_sd([r["methods"]["generic_raw_y"]["y_mse"] for r in cell_runs]),
            }
            arrays = {}
            for name in method_names:
                mse_arr = np.array([r["methods"][name]["mse"] for r in cell_runs], dtype=float)
                slope_arr = np.array([r["methods"][name]["slope_rmse"] for r in cell_runs], dtype=float)
                arrays[f"{name}_mse"] = mse_arr
                arrays[f"{name}_slope"] = slope_arr
                block[f"{name}_mse"] = mean_sd(mse_arr)
                block[f"{name}_slope"] = mean_sd(slope_arr)
            # Strongest amortized variant on this cell, chosen by mean slope RMSE.
            primary = "amort_head" if block["amort_head_slope"]["mean"] <= block["amort_raw_slope"]["mean"] else "amort_raw"
            block["primary_amort"] = primary
            comparisons = {
                "amort_head_slope_minus_local": arrays["amort_head_slope"] - arrays["local_slope"],
                "amort_raw_slope_minus_local": arrays["amort_raw_slope"] - arrays["local_slope"],
                "amort_head_slope_minus_generic_node": arrays["amort_head_slope"] - arrays["generic_node_slope"],
                "amort_raw_slope_minus_generic_node": arrays["amort_raw_slope"] - arrays["generic_node_slope"],
                "amort_head_slope_minus_generic_raw_y": arrays["amort_head_slope"] - arrays["generic_raw_y_slope"],
                "amort_head_slope_minus_generic_obs": arrays["amort_head_slope"] - arrays["generic_obs_slope"],
                "amort_raw_slope_minus_generic_obs": arrays["amort_raw_slope"] - arrays["generic_obs_slope"],
                "amort_head_slope_minus_generic_finetune": arrays["amort_head_slope"] - arrays["generic_finetune_slope"],
                "amort_head_slope_minus_generic_head_y": arrays["amort_head_slope"] - arrays["generic_head_y_slope"],
                "amort_raw_slope_minus_generic_head_y": arrays["amort_raw_slope"] - arrays["generic_head_y_slope"],
                "generic_head_y_slope_minus_local": arrays["generic_head_y_slope"] - arrays["local_slope"],
                "amort_head_mse_minus_local": arrays["amort_head_mse"] - arrays["local_mse"],
                "amort_raw_mse_minus_local": arrays["amort_raw_mse"] - arrays["local_mse"],
                "amort_head_mse_minus_generic_node": arrays["amort_head_mse"] - arrays["generic_node_mse"],
                "amort_head_mse_minus_generic_obs": arrays["amort_head_mse"] - arrays["generic_obs_mse"],
                "generic_node_slope_minus_local": arrays["generic_node_slope"] - arrays["local_slope"],
                "generic_obs_slope_minus_local": arrays["generic_obs_slope"] - arrays["local_slope"],
                "generic_finetune_slope_minus_local": arrays["generic_finetune_slope"] - arrays["local_slope"],
                "amort_head_slope_minus_laplacian": arrays["amort_head_slope"] - arrays["laplacian_slope"],
                "amort_head_slope_minus_shrink": arrays["amort_head_slope"] - arrays["shrink_slope"],
                "amort_mismatch_slope_minus_local": arrays["amort_mismatch_slope"] - arrays["local_slope"],
                "amort_noy_slope_minus_local": arrays["amort_noy_slope"] - arrays["local_slope"],
                "amort_shuffled_slope_minus_local": arrays["amort_shuffled_slope"] - arrays["local_slope"],
                "primary_slope_minus_local": arrays[f"{primary}_slope"] - arrays["local_slope"],
                "primary_slope_minus_generic_node": arrays[f"{primary}_slope"] - arrays["generic_node_slope"],
                "primary_slope_minus_generic_obs": arrays[f"{primary}_slope"] - arrays["generic_obs_slope"],
                "primary_slope_minus_generic_head_y": arrays[f"{primary}_slope"] - arrays["generic_head_y_slope"],
                "primary_mse_minus_local": arrays[f"{primary}_mse"] - arrays["local_mse"],
            }
            block["paired"] = {}
            n = len(cell_runs)
            for name, diff in comparisons.items():
                block["paired"][name] = {
                    "mean": float(diff.mean()),
                    "sd": float(diff.std(ddof=1)) if n > 1 else 0.0,
                    "t": paired_t(diff) if n > 1 else 0.0,
                    "wins": int(np.sum(diff < 0)),
                }
            summary["cells"][f"{regime_name}_{setting}"] = block
    return summary


def mean_sd(values) -> dict:
    arr = np.asarray(values, dtype=float)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "sd": sd}


def write_summary_md(summary: dict, path: Path, elapsed: float) -> None:
    lines = [
        "# Idea 24 amortized inference summary",
        "",
        f"seeds: {summary['n_seeds']}",
        f"elapsed_sec: {elapsed:.1f}",
        "",
    ]
    for cell, block in summary["cells"].items():
        lines.append(f"## {cell}")
        lines.append("")
        lines.append(
            f"mean degree {block['mean_degree']:.2f}, 1-hop purity {block['purity_1hop']:.3f}, "
            f"mean hop {block['hop_mean']:.2f}, primary {block['primary_amort']}"
        )
        lines.append("")
        for name in (
            "local",
            "laplacian",
            "shrink",
            "global",
            "amort_raw",
            "amort_head",
            "generic_node",
            "generic_raw_y",
            "generic_obs",
            "generic_finetune",
            "generic_head_y",
            "generic_cmi",
            "amort_mismatch",
            "amort_shuffled",
            "amort_noy",
        ):
            mse_item = block[f"{name}_mse"]
            slope_item = block[f"{name}_slope"]
            lines.append(
                f"- {name}: slope RMSE {slope_item['mean']:.3f} ± {slope_item['sd']:.3f}, "
                f"MSE {mse_item['mean']:.3f} ± {mse_item['sd']:.3f}"
            )
        lines.append("")
        for key, item in block["paired"].items():
            lines.append(
                f"- {key}: {item['mean']:+.3f} ± {item['sd']:.3f}, t = {item['t']:.2f}, wins {item['wins']}/{summary['n_seeds']}"
            )
        lines.append("")
        lines.append(
            f"- shuffle local slope RMSE {block['shuffle_local_slope_rmse']['mean']:.3f}, "
            f"shuffle amort {block['shuffle_amort_slope_rmse']['mean']:.3f}"
        )
        lines.append(
            f"- generic y MSE: sim {block['generic_node_y_mse']['mean']:.3f}, "
            f"obs {block['generic_obs_y_mse']['mean']:.3f}, "
            f"finetune {block['generic_finetune_y_mse']['mean']:.3f}, "
            f"head-y {block['generic_head_y_mse']['mean']:.3f}, "
            f"raw-y {block['generic_raw_y_mse']['mean']:.3f}"
        )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--train-graphs", type=int, default=12)
    parser.add_argument("--val-graphs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    t0 = time.time()
    runs = []
    for seed in range(args.seeds):
        for regime_name in REGIMES:
            for setting in SETTINGS:
                print(f"seed {seed} {regime_name} {setting}", flush=True)
                runs.append(run_cell(seed, regime_name, setting, args.train_graphs, args.val_graphs))
    elapsed = time.time() - t0
    summary = summarize(runs)
    summary["elapsed_sec"] = elapsed
    summary["n_train_graphs"] = args.train_graphs
    summary["n_val_graphs"] = args.val_graphs
    summary["seed_base"] = SEED_BASE
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "runs.json").write_text(json.dumps(runs, indent=2))
    (args.out / "aggregate.json").write_text(json.dumps(summary, indent=2))
    write_summary_md(summary, args.out / "summary.md", elapsed)
    print(f"elapsed {elapsed:.1f}s", flush=True)
    print((args.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
