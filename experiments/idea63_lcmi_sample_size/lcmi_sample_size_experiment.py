#!/usr/bin/env python3
"""Idea 63: sample size for local conditional mutual information.

Non-spatial stochastic block graph. Locality is graph distance.
The estimator is the LCMI stage-1 construction: linear residualization
of the target predictor and the response on the other covariates inside
a graph window, then either Gaussian local CMI from the residual
correlation or KSG mutual information of the residuals.

The experiment asks whether a bias-variance window rule beats a fixed
window and ordinary prediction cross-validation, and whether the local
sample size needed for a stated absolute error can be written as a
bound that stays usable when the window mixes mechanisms.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.special import digamma


WINDOWS = np.array([24, 32, 48, 64, 96, 128, 192], dtype=int)
KSG_K = 4
RIDGE = 1e-3
LEPSKI_C = 2.0
SE_FLOOR_R = 0.15
TOL_PRIMARY = 0.05
Z95 = 1.96
N_COMM = 8
COMM_SIZE = 64
BETA_STRONG = 1.0
BETA_WEAK = 0.25
SIGMA = 1.0


def gaussian_cmi_from_beta(beta: float, sigma: float = SIGMA) -> float:
    """I(x; y | z) for y = beta * x + linear z + sigma * noise, x independent of z."""
    r2 = beta**2 / (beta**2 + sigma**2)
    return float(-0.5 * np.log(1.0 - r2))


def sbm_graph(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Ring of communities. Returns adjacency and community id. No coordinates."""
    n = N_COMM * COMM_SIZE
    comm = np.repeat(np.arange(N_COMM), COMM_SIZE)
    p = np.full((N_COMM, N_COMM), 0.004, dtype=np.float64)
    for c in range(N_COMM):
        p[c, c] = 0.28
        p[c, (c - 1) % N_COMM] = 0.045
        p[c, (c + 1) % N_COMM] = 0.045
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p[comm[i], comm[j]]:
                adj[i, j] = 1
                adj[j, i] = 1
    # Guarantee a connected graph: link each isolated node to one community mate.
    deg = adj.sum(axis=1)
    for i in np.flatnonzero(deg == 0):
        mates = np.flatnonzero(comm == comm[i])
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj[i, j] = 1
        adj[j, i] = 1
    return adj, comm


def graph_order(adj: np.ndarray) -> np.ndarray:
    """Nodes ordered by shortest-path distance, ties broken by node index."""
    dist = shortest_path(csr_matrix(adj), directed=False, unweighted=True)
    if not np.isfinite(dist).all():
        raise RuntimeError("graph is disconnected")
    n = adj.shape[0]
    order = np.empty((n, n), dtype=np.int32)
    node_ids = np.arange(n)
    for i in range(n):
        # Stable sort: distance, then node index. Self has distance 0.
        order[i] = np.lexsort((node_ids, dist[i]))
    return order, dist


def draw_features(rng: np.random.Generator, n: int, d_z: int, collinear: float):
    x = rng.normal(size=n)
    z = rng.normal(size=(n, d_z))
    if collinear > 0 and d_z > 0:
        z[:, 0] = collinear * x + np.sqrt(max(1.0 - collinear**2, 0.0)) * z[:, 0]
    return x, z


def draw_response(rng, x, z, beta, nonlinear: bool):
    y = beta * x + 0.7 * z[:, 0] + SIGMA * rng.normal(size=len(x))
    if z.shape[1] > 1:
        y = y + 0.45 * z[:, 1]
    if nonlinear:
        # Curved confounding. Linear residualization leaves dependence.
        y = y + 0.8 * (z[:, 0] ** 2 - 1.0)
    return y


def true_cmi_linear(beta: float, collinear: float, d_z: int) -> float:
    """Population Gaussian CMI under the linear generator, by residual variances."""
    # Var(x)=1. z_0 has corr collinear with x; other z independent.
    # Build covariance of (y, x, z) and compute 0.5 log(var(y|z) / var(y|x,z)).
    dim = 2 + d_z
    cov = np.eye(dim)
    # index 0 = y, 1 = x, 2.. = z
    # Fill after writing the structural coefficients with unit noise later.
    # Use Monte Carlo-free linear algebra on the coefficient representation.
    # x = e_x
    # z0 = collinear * x + sqrt(1-c^2) * e0
    # zj = ej
    # y = beta * x + 0.7 * z0 + 0.45 * z1 + sigma * e
    c = collinear if d_z > 0 else 0.0
    s = np.sqrt(max(1.0 - c**2, 0.0))
    # variances and covariances
    var_z0 = 1.0
    cov_x_z0 = c
    cov_y_x = beta + 0.7 * c
    cov_y_z0 = beta * c + 0.7 * var_z0
    var_y = (
        beta**2
        + 0.7**2
        + SIGMA**2
        + 2.0 * beta * 0.7 * c
        + (0.45**2 if d_z > 1 else 0.0)
    )
    # Residual variances via Schur complements on the Gaussian covariance.
    # Order columns as [y, x, z...]
    idx_y, idx_x = 0, 1
    idx_z = list(range(2, 2 + d_z))
    sigma = np.eye(dim)
    sigma[idx_y, idx_y] = var_y
    sigma[idx_y, idx_x] = sigma[idx_x, idx_y] = cov_y_x
    if d_z > 0:
        sigma[idx_x, 2] = sigma[2, idx_x] = cov_x_z0
        sigma[idx_y, 2] = sigma[2, idx_y] = cov_y_z0
        if d_z > 1:
            sigma[idx_y, 3] = sigma[3, idx_y] = 0.45

    def resid_var(target, given):
        if not given:
            return sigma[target, target]
        sg = sigma[np.ix_(given, given)]
        cross = sigma[target, given]
        return float(sigma[target, target] - cross @ np.linalg.solve(sg, cross))

    v_yz = resid_var(idx_y, idx_z)
    v_yxz = resid_var(idx_y, [idx_x] + idx_z)
    v_yxz = max(v_yxz, 1e-12)
    v_yz = max(v_yz, v_yxz)
    return float(0.5 * np.log(v_yz / v_yxz))


def residualize(target: np.ndarray, z: np.ndarray) -> np.ndarray:
    n = target.shape[0]
    if z.size == 0:
        resid = target - target.mean()
    else:
        design = np.column_stack([np.ones(n), z])
        gram = design.T @ design
        pen = RIDGE * np.eye(gram.shape[0])
        pen[0, 0] = 0.0
        coef = np.linalg.solve(gram + pen, design.T @ target)
        resid = target - design @ coef
    scale = resid.std()
    if scale < 1e-8:
        return np.zeros_like(resid)
    return resid / scale


def gaussian_cmi(xr: np.ndarray, yr: np.ndarray) -> tuple[float, float]:
    if xr.std() < 1e-8 or yr.std() < 1e-8:
        return 0.0, 0.0
    r = float(np.corrcoef(xr, yr)[0, 1])
    r = float(np.clip(r, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - r * r)), r


def gaussian_se(r: float, m: int, d_z: int) -> float:
    dof = max(m - d_z - 3, 1)
    return float(max(abs(r), SE_FLOOR_R) / np.sqrt(dof))


def mi_ksg(x: np.ndarray, y: np.ndarray, k: int = KSG_K) -> float:
    n = x.shape[0]
    if n < k + 3:
        return 0.0
    dx = np.abs(x[:, None] - x[None, :])
    dy = np.abs(y[:, None] - y[None, :])
    joint = np.maximum(dx, dy)
    np.fill_diagonal(joint, np.inf)
    eps = np.partition(joint, k - 1, axis=1)[:, k - 1]
    # Strict counts of other points, matching the package's KSG algorithm 1.
    cx = (dx < eps[:, None]).sum(axis=1) - 1
    cy = (dy < eps[:, None]).sum(axis=1) - 1
    cx = np.maximum(cx, 0)
    cy = np.maximum(cy, 0)
    value = digamma(k) + digamma(n) - np.mean(digamma(cx + 1.0) + digamma(cy + 1.0))
    return float(max(value, 0.0))


def partial_slope(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    xr = residualize(x, z)
    yr = residualize(y, z)
    denom = float(np.dot(xr, xr))
    if denom < 1e-8:
        return 0.0, 1.0
    slope = float(np.dot(xr, yr) / denom)
    resid = yr - slope * xr
    dof = max(len(x) - z.shape[1] - 2, 1)
    se = float(np.sqrt(np.dot(resid, resid) / dof / denom))
    return slope, max(se, 1e-6)


def cv_mse(x: np.ndarray, y: np.ndarray, z: np.ndarray, rng: np.random.Generator) -> float:
    n = len(y)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 2)
    sse = 0.0
    count = 0
    for hold in folds:
        train = np.setdiff1d(perm, hold, assume_unique=False)
        if len(train) < z.shape[1] + 3 or len(hold) == 0:
            return 1e6
        design_tr = np.column_stack([np.ones(len(train)), x[train], z[train]])
        design_ho = np.column_stack([np.ones(len(hold)), x[hold], z[hold]])
        gram = design_tr.T @ design_tr
        pen = RIDGE * np.eye(gram.shape[0])
        pen[0, 0] = 0.0
        coef = np.linalg.solve(gram + pen, design_tr.T @ y[train])
        err = y[hold] - design_ho @ coef
        sse += float(np.dot(err, err))
        count += len(hold)
    return sse / max(count, 1)


def window_stable(x, y, z, order_slice) -> bool:
    """Linear-head check: near half and far half of the window have compatible slopes."""
    m = len(order_slice)
    half = m // 2
    if half < z.shape[1] + 4:
        return False
    near = order_slice[:half]
    far = order_slice[half:]
    b1, s1 = partial_slope(x[near], y[near], z[near])
    b2, s2 = partial_slope(x[far], y[far], z[far])
    return abs(b1 - b2) <= 2.0 * np.sqrt(s1 * s1 + s2 * s2)


def lepski_choice(values: np.ndarray, ses: np.ndarray) -> int:
    """Largest window whose estimate stays within the Lepski band of every smaller window."""
    chosen = 0
    for j in range(len(values)):
        ok = True
        for i in range(j):
            if abs(values[j] - values[i]) > LEPSKI_C * (ses[j] + ses[i]):
                ok = False
                break
        if ok:
            chosen = j
    return chosen


def mechanism_beta(setting: str, comm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(comm)
    if setting == "homogeneous":
        return np.full(n, BETA_STRONG)
    if setting == "blocks":
        # Communities 0-3 strong, 4-7 weak. Graph locality follows the ring.
        beta_comm = np.where(np.arange(N_COMM) < N_COMM // 2, BETA_STRONG, BETA_WEAK)
        return beta_comm[comm]
    if setting == "signs":
        # Same |beta| on both sides, opposite sign. True local CMI is identical.
        # A window that crosses the block estimates the mixture, whose CMI falls.
        beta_comm = np.where(np.arange(N_COMM) < N_COMM // 2, BETA_STRONG, -BETA_STRONG)
        return beta_comm[comm]
    if setting == "shuffled":
        beta = np.where(rng.random(n) < 0.5, BETA_STRONG, BETA_WEAK)
        return beta
    raise ValueError(setting)


def evaluate_graph(setting: str, seed: int, d_z: int, collinear: float, nonlinear: bool):
    rng = np.random.default_rng(seed)
    adj, comm = sbm_graph(rng)
    order, dist = graph_order(adj)
    n = adj.shape[0]
    beta = mechanism_beta(setting, comm, rng)
    x, z = draw_features(rng, n, d_z, collinear)
    y = draw_response(rng, x, z, beta, nonlinear)
    if nonlinear:
        # Linear-Gaussian formula is not the population CMI. Mark truth missing.
        truth = np.full(n, np.nan)
    else:
        truth = np.array([true_cmi_linear(float(b), collinear, d_z) for b in beta])

    n_w = len(WINDOWS)
    gauss = np.zeros((n, n_w))
    ksg = np.zeros((n, n_w))
    corr = np.zeros((n, n_w))
    se = np.zeros((n, n_w))
    cv = np.zeros((n, n_w))
    stable = np.zeros((n, n_w), dtype=bool)
    purity = np.zeros((n, n_w))
    if setting == "signs":
        strong = beta > 0
    else:
        strong = beta >= 0.5 * (BETA_STRONG + BETA_WEAK)

    cv_rng = np.random.default_rng(seed + 10_000)
    for i in range(n):
        for w, m in enumerate(WINDOWS):
            idx = order[i, :m]
            xr = residualize(x[idx], z[idx])
            yr = residualize(y[idx], z[idx])
            g, r = gaussian_cmi(xr, yr)
            gauss[i, w] = g
            corr[i, w] = r
            se[i, w] = gaussian_se(r, int(m), d_z)
            ksg[i, w] = mi_ksg(xr, yr)
            cv[i, w] = cv_mse(x[idx], y[idx], z[idx], cv_rng)
            stable[i, w] = window_stable(x, y, z, idx)
            purity[i, w] = float(np.mean(strong[idx] == strong[i]))

    return {
        "truth": truth,
        "gauss": gauss,
        "ksg": ksg,
        "corr": corr,
        "se": se,
        "cv": cv,
        "stable": stable,
        "purity": purity,
        "beta": beta,
        "strong": strong,
        "mean_degree": float(adj.sum() / n),
        "boundary": _boundary_mask(comm, setting),
    }


def _boundary_mask(comm: np.ndarray, setting: str) -> np.ndarray:
    if setting not in ("blocks", "signs"):
        return np.zeros(len(comm), dtype=bool)
    # Communities adjacent to the other mechanism block on the ring: 0, 3, 4, 7.
    return np.isin(comm, [0, 3, 4, 7])


def rmse(est: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((est - truth) ** 2)))


def select_methods(pack: dict, fixed_index: int) -> dict:
    gauss = pack["gauss"]
    ksg = pack["ksg"]
    se = pack["se"]
    cv = pack["cv"]
    n = gauss.shape[0]
    out_g = {}
    out_k = {}
    chosen = {}

    out_g["fixed"] = gauss[:, fixed_index]
    out_k["fixed"] = ksg[:, fixed_index]
    chosen["fixed"] = np.full(n, fixed_index)

    # Ordinary CV: one global window, and a per-node window.
    global_cv = int(np.argmin(cv.mean(axis=0)))
    out_g["cv_global"] = gauss[:, global_cv]
    out_k["cv_global"] = ksg[:, global_cv]
    chosen["cv_global"] = np.full(n, global_cv)

    node_cv = np.argmin(cv, axis=1)
    out_g["cv_node"] = gauss[np.arange(n), node_cv]
    out_k["cv_node"] = ksg[np.arange(n), node_cv]
    chosen["cv_node"] = node_cv

    # Current LCMI software score: mean local CMI minus 0.15 times its spread.
    score = ksg.mean(axis=0) - 0.15 * ksg.std(axis=0)
    lcmi_idx = int(np.argmax(score))
    out_g["lcmi_score"] = gauss[:, lcmi_idx]
    out_k["lcmi_score"] = ksg[:, lcmi_idx]
    chosen["lcmi_score"] = np.full(n, lcmi_idx)

    lepski = np.array([lepski_choice(gauss[i], se[i]) for i in range(n)])
    out_g["lepski"] = gauss[np.arange(n), lepski]
    out_k["lepski"] = ksg[np.arange(n), lepski]
    chosen["lepski"] = lepski

    # Bias-variance rule that also uses the linear-head stability check:
    # Lepski, then shrink while the selected window fails the slope check.
    shrunk = lepski.copy()
    for i in range(n):
        j = int(shrunk[i])
        while j > 0 and not pack["stable"][i, j]:
            j -= 1
        shrunk[i] = j
    out_g["bias_variance"] = gauss[np.arange(n), shrunk]
    out_k["bias_variance"] = ksg[np.arange(n), shrunk]
    chosen["bias_variance"] = shrunk

    truth = pack["truth"]
    if np.isfinite(truth).all():
        oracle = np.argmin(np.abs(ksg - truth[:, None]), axis=1)
        out_g["oracle"] = gauss[np.arange(n), oracle]
        out_k["oracle"] = ksg[np.arange(n), oracle]
        chosen["oracle"] = oracle
    return {"gauss": out_g, "ksg": out_k, "chosen": chosen}


def curve_rmse(pack: dict, key: str) -> list[float]:
    truth = pack["truth"]
    return [rmse(pack[key][:, w], truth) for w in range(len(WINDOWS))]


def bound_report(pack: dict, estimator: str) -> dict:
    """Pre-declared reliability rule, evaluated without refitting constants."""
    truth = pack["truth"]
    est = pack[estimator]
    se = pack["se"]
    stable = pack["stable"]
    # A node-window is declared reliable when the delta-method half-width is
    # within the tolerance and the linear head does not see a slope break.
    declared = (Z95 * se <= TOL_PRIMARY) & stable
    err = np.abs(est - truth[:, None])
    covered = err <= TOL_PRIMARY
    half = Z95 * se
    inside = err <= half
    n_decl = int(declared.sum())
    coverage = float(covered[declared].mean()) if n_decl else float("nan")
    yield_rate = float(declared.mean())
    # Smallest window whose mean RMSE meets the tolerance.
    rmses = [rmse(est[:, w], truth) for w in range(est.shape[1])]
    hit = [int(WINDOWS[w]) for w, value in enumerate(rmses) if value <= TOL_PRIMARY]
    # Predicted minimal window: median delta-method half-width enters the tolerance.
    predicted = None
    halfwidth = []
    interval_coverage = []
    frac_within_tol = []
    for w, m in enumerate(WINDOWS):
        typical_half = float(np.median(half[:, w]))
        halfwidth.append(typical_half)
        interval_coverage.append(float(inside[:, w].mean()))
        frac_within_tol.append(float(covered[:, w].mean()))
        if predicted is None and typical_half <= TOL_PRIMARY:
            predicted = int(m)
    false_reliable = float((declared & ~covered).sum() / max(n_decl, 1))
    # Required window if the observed homogeneous RMSE scales as c / sqrt(m).
    # Fit c on the largest pure window only as a descriptive extrapolation,
    # not as the decision rule.
    m_ref = float(WINDOWS[-1])
    c_hat = rmses[-1] * np.sqrt(m_ref)
    m_for_rmse = float((c_hat / TOL_PRIMARY) ** 2)
    return {
        "rmse_by_window": rmses,
        "smallest_window_meeting_tol": hit[0] if hit else None,
        "bound_predicted_window": predicted,
        "declared_fraction": yield_rate,
        "coverage_among_declared": coverage,
        "false_reliable_rate": false_reliable,
        "median_abs_error_declared": float(np.median(err[declared])) if n_decl else None,
        "interval_coverage_by_window": interval_coverage,
        "median_halfwidth_by_window": halfwidth,
        "frac_within_tol_by_window": frac_within_tol,
        "rmse_rate_constant": float(c_hat),
        "extrapolated_window_for_rmse_tol": m_for_rmse,
    }


def summarize_setting(packs: list[dict], fixed_index: int) -> dict:
    methods = [
        "fixed",
        "cv_global",
        "cv_node",
        "lcmi_score",
        "lepski",
        "bias_variance",
        "oracle",
    ]
    rows = {name: {"gauss": [], "ksg": [], "window": []} for name in methods}
    curves = {"gauss": [], "ksg": [], "purity": []}
    bounds = {"gauss": [], "ksg": []}
    boundary_rmse = {name: [] for name in methods}
    interior_rmse = {name: [] for name in methods}
    degrees = []
    for pack in packs:
        selected = select_methods(pack, fixed_index)
        truth = pack["truth"]
        degrees.append(pack["mean_degree"])
        if np.isfinite(truth).all():
            curves["gauss"].append(curve_rmse(pack, "gauss"))
            curves["ksg"].append(curve_rmse(pack, "ksg"))
            curves["purity"].append(pack["purity"].mean(axis=0).tolist())
            bounds["gauss"].append(bound_report(pack, "gauss"))
            bounds["ksg"].append(bound_report(pack, "ksg"))
        for name in methods:
            if name not in selected["ksg"]:
                continue
            if np.isfinite(truth).all():
                rows[name]["gauss"].append(rmse(selected["gauss"][name], truth))
                rows[name]["ksg"].append(rmse(selected["ksg"][name], truth))
                rows[name]["window"].append(float(WINDOWS[selected["chosen"][name]].mean()))
                if pack["boundary"].any():
                    b = pack["boundary"]
                    boundary_rmse[name].append(rmse(selected["ksg"][name][b], truth[b]))
                    interior_rmse[name].append(rmse(selected["ksg"][name][~b], truth[~b]))
    def agg(values):
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            return None
        return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1) if arr.size > 1 else 0.0), "values": arr.tolist()}

    method_summary = {}
    for name in methods:
        method_summary[name] = {
            "gauss_rmse": agg(rows[name]["gauss"]),
            "ksg_rmse": agg(rows[name]["ksg"]),
            "mean_window": agg(rows[name]["window"]),
            "boundary_ksg_rmse": agg(boundary_rmse[name]),
            "interior_ksg_rmse": agg(interior_rmse[name]),
        }
    curve_summary = {}
    for key, values in curves.items():
        if not values:
            curve_summary[key] = None
            continue
        arr = np.asarray(values, dtype=float)
        curve_summary[key] = {
            "windows": WINDOWS.tolist(),
            "mean": arr.mean(axis=0).tolist(),
            "sd": arr.std(axis=0, ddof=1).tolist() if arr.shape[0] > 1 else [0.0] * arr.shape[1],
        }
    bound_summary = {}
    for key, values in bounds.items():
        if not values:
            bound_summary[key] = None
            continue
        bound_summary[key] = {
            "coverage_among_declared": agg([v["coverage_among_declared"] for v in values]),
            "declared_fraction": agg([v["declared_fraction"] for v in values]),
            "false_reliable_rate": agg([v["false_reliable_rate"] for v in values]),
            "smallest_window_meeting_tol": [v["smallest_window_meeting_tol"] for v in values],
            "bound_predicted_window": [v["bound_predicted_window"] for v in values],
            "interval_coverage_by_window": np.mean(
                [v["interval_coverage_by_window"] for v in values], axis=0
            ).tolist(),
            "median_halfwidth_by_window": np.mean(
                [v["median_halfwidth_by_window"] for v in values], axis=0
            ).tolist(),
            "frac_within_tol_by_window": np.mean(
                [v["frac_within_tol_by_window"] for v in values], axis=0
            ).tolist(),
            "extrapolated_window_for_rmse_tol": agg(
                [v["extrapolated_window_for_rmse_tol"] for v in values]
            ),
        }
    paired = {}
    if rows["bias_variance"]["ksg"] and rows["fixed"]["ksg"]:
        for base in ("fixed", "cv_global", "cv_node", "lcmi_score", "lepski"):
            diff = np.asarray(rows["bias_variance"]["ksg"]) - np.asarray(rows[base]["ksg"])
            paired[f"bias_variance_minus_{base}"] = paired_stats(diff)
        for base in ("fixed", "cv_node"):
            diff = np.asarray(rows["lepski"]["ksg"]) - np.asarray(rows[base]["ksg"])
            paired[f"lepski_minus_{base}"] = paired_stats(diff)
            diff_g = np.asarray(rows["lepski"]["gauss"]) - np.asarray(rows[base]["gauss"])
            paired[f"lepski_gauss_minus_{base}"] = paired_stats(diff_g)
            diff_bv = np.asarray(rows["bias_variance"]["gauss"]) - np.asarray(rows[base]["gauss"])
            paired[f"bias_variance_gauss_minus_{base}"] = paired_stats(diff_bv)
    return {
        "n_seeds": len(packs),
        "mean_degree": float(np.mean(degrees)),
        "methods": method_summary,
        "curves": curve_summary,
        "bounds": bound_summary,
        "paired_ksg": paired,
        "fixed_window": int(WINDOWS[fixed_index]),
    }


def paired_stats(diff: np.ndarray) -> dict:
    diff = np.asarray(diff, dtype=float)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if diff.size > 1 else 0.0
    t = mean / (sd / np.sqrt(diff.size)) if sd > 0 else float("nan")
    return {"mean": mean, "sd": sd, "t": float(t), "n": int(diff.size), "values": diff.tolist()}


def choose_fixed_window(setting: str, d_z: int, collinear: float, nonlinear: bool, seeds: list[int]) -> int:
    scores = np.zeros(len(WINDOWS))
    for seed in seeds:
        pack = evaluate_graph(setting, seed, d_z, collinear, nonlinear)
        truth = pack["truth"]
        for w in range(len(WINDOWS)):
            scores[w] += rmse(pack["ksg"][:, w], truth)
    return int(np.argmin(scores))


def run(args):
    t0 = time.time()
    eval_seeds = list(range(args.seeds))
    val_seeds = [100 + s for s in range(args.val_seeds)]
    results = {"config": vars(args), "settings": {}}

    jobs = [
        ("homogeneous", 2, 0.0, False),
        ("signs", 2, 0.0, False),
        ("blocks", 2, 0.0, False),
        ("shuffled", 2, 0.0, False),
        ("homogeneous_dz6", 6, 0.0, False),
        ("homogeneous_weak", 2, 0.0, False),
        ("homogeneous_collinear", 2, 0.7, False),
        ("blocks_nonlinear", 2, 0.0, True),
    ]
    # Weak signal reuses the homogeneous generator with a smaller beta.
    # Handled by a flag inside the loop.

    for name, d_z, collinear, nonlinear in jobs:
        setting = "homogeneous" if name.startswith("homogeneous") else name.replace("_nonlinear", "")
        if name == "blocks_nonlinear":
            setting = "blocks"
        if name == "signs":
            setting = "signs"
        print(f"running {name}", flush=True)
        # Weak signal: temporarily lower the strong beta by monkeypatching draw.
        global BETA_STRONG
        beta_backup = BETA_STRONG
        if name == "homogeneous_weak":
            BETA_STRONG = 0.35
        # Predeclared fixed window: one community of the planted graph.
        # Not chosen with the true local CMI.
        fixed_index = int(np.where(WINDOWS == 64)[0][0])
        print(f"  fixed window {WINDOWS[fixed_index]}", flush=True)
        packs = []
        for seed in eval_seeds:
            packs.append(evaluate_graph(setting, seed, d_z, collinear, nonlinear))
            print(f"  seed {seed} degree {packs[-1]['mean_degree']:.2f}", flush=True)
        if nonlinear:
            # No closed-form truth. Report estimator curves only, not RMSE.
            results["settings"][name] = {
                "note": "nonlinear confounding; population CMI is not the linear formula",
                "mean_degree": float(np.mean([p["mean_degree"] for p in packs])),
                "ksg_mean_by_window": np.mean([p["ksg"].mean(axis=0) for p in packs], axis=0).tolist(),
                "gauss_mean_by_window": np.mean([p["gauss"].mean(axis=0) for p in packs], axis=0).tolist(),
            }
        else:
            results["settings"][name] = summarize_setting(packs, fixed_index)
        BETA_STRONG = beta_backup

    results["elapsed_sec"] = time.time() - t0
    results["true_cmi"] = {
        "strong": true_cmi_linear(BETA_STRONG, 0.0, 2),
        "weak": true_cmi_linear(BETA_WEAK, 0.0, 2),
        "weak_signal": true_cmi_linear(0.35, 0.0, 2),
        "collinear_strong": true_cmi_linear(BETA_STRONG, 0.7, 2),
        "dz6_strong": true_cmi_linear(BETA_STRONG, 0.0, 6),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate.json").write_text(json.dumps(results, indent=2))
    write_summary(results, out / "summary.md")
    print(f"elapsed {results['elapsed_sec']:.1f}s", flush=True)
    return results


def fmt(block):
    if not block:
        return "NA"
    return f"{block['mean']:.4f} ± {block['sd']:.4f}"


def write_summary(results: dict, path: Path) -> None:
    lines = ["# Idea 63 sample-size experiment", ""]
    lines.append(f"elapsed_sec: {results['elapsed_sec']:.1f}")
    lines.append(f"true CMI: {json.dumps(results['true_cmi'])}")
    lines.append("")
    for name, block in results["settings"].items():
        lines.append(f"## {name}")
        if "methods" not in block:
            lines.append(json.dumps(block))
            lines.append("")
            continue
        lines.append(f"predeclared fixed window: {block['fixed_window']}")
        lines.append(f"mean degree: {block['mean_degree']:.2f}")
        lines.append("")
        lines.append("| method | KSG RMSE | Gaussian RMSE | mean window |")
        lines.append("|---|---:|---:|---:|")
        for method, row in block["methods"].items():
            lines.append(
                f"| {method} | {fmt(row['ksg_rmse'])} | {fmt(row['gauss_rmse'])} | {fmt(row['mean_window'])} |"
            )
        lines.append("")
        curve = block["curves"]["ksg"]
        if curve:
            lines.append("KSG RMSE by window:")
            for m, mean, sd in zip(curve["windows"], curve["mean"], curve["sd"]):
                lines.append(f"- m={m}: {mean:.4f} ± {sd:.4f}")
        gcurve = block["curves"]["gauss"]
        if gcurve:
            lines.append("Gaussian RMSE by window:")
            for m, mean, sd in zip(gcurve["windows"], gcurve["mean"], gcurve["sd"]):
                lines.append(f"- m={m}: {mean:.4f} ± {sd:.4f}")
        pur = block["curves"]["purity"]
        if pur:
            lines.append("mean window purity:")
            for m, mean in zip(pur["windows"], pur["mean"]):
                lines.append(f"- m={m}: {mean:.3f}")
        lines.append("")
        for key, paired in block["paired_ksg"].items():
            lines.append(
                f"- {key}: mean {paired['mean']:.4f}, t {paired['t']:.2f}, n {paired['n']}"
            )
        lines.append("")
        for est, bound in block["bounds"].items():
            if not bound:
                continue
            lines.append(
                f"- bound {est}: coverage {fmt(bound['coverage_among_declared'])}, "
                f"declared {fmt(bound['declared_fraction'])}, "
                f"false reliable {fmt(bound['false_reliable_rate'])}, "
                f"smallest windows {bound['smallest_window_meeting_tol']}, "
                f"predicted {bound['bound_predicted_window']}, "
                f"interval coverage {bound['interval_coverage_by_window']}, "
                f"halfwidth {bound['median_halfwidth_by_window']}, "
                f"frac within tol {bound['frac_within_tol_by_window']}, "
                f"extrapolated m {fmt(bound['extrapolated_window_for_rmse_tol'])}"
            )
        lines.append("")
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--val-seeds", type=int, default=2)
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).resolve().parent / "results"),
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
