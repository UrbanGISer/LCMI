#!/usr/bin/env python3
"""Idea #79: calibrating local coefficients when true coefficients are unobserved.

Non-spatial stochastic block model. Locality is a 2-hop graph neighborhood.
The local linear head estimates a node-wise slope. True slopes are used only
for scoring, never inside a calibration or model-selection rule.

The experiment asks whether any calibration rule that does not see true
coefficients beats (i) held-out prediction error, (ii) split conformal
coverage, or (iii) a paired bootstrap interval on the local slope.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.stats import spearmanr, ttest_rel


RIDGE_GRID = (0.0, 0.05, 0.2, 1.0, 4.0)
SMOOTH_GRID = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
BLOCK_SLOPES = np.array([-1.0, 0.4, 1.2, 2.0])
NOISE_SDS = np.array([0.35, 0.70, 1.10, 1.70])


def make_sbm(n: int, n_blocks: int, p_in: float, p_out: float, rng: np.random.Generator):
    labels = np.repeat(np.arange(n_blocks), n // n_blocks)
    if labels.size < n:
        labels = np.concatenate([labels, np.arange(n - labels.size) % n_blocks])
    same = labels[:, None] == labels[None, :]
    probs = np.where(same, p_in, p_out)
    upper = rng.random((n, n)) < probs
    adj = np.triu(upper, 1)
    adj = adj | adj.T
    np.fill_diagonal(adj, False)
    return adj, labels


def two_hop_lists(adj: np.ndarray) -> list[np.ndarray]:
    n = adj.shape[0]
    neighborhoods = []
    for i in range(n):
        one = np.flatnonzero(adj[i])
        seen = np.zeros(n, dtype=bool)
        seen[i] = True
        seen[one] = True
        if one.size:
            two = np.flatnonzero(adj[one].any(axis=0))
            seen[two] = True
        neighborhoods.append(np.flatnonzero(seen))
    return neighborhoods


def laplacian_factor(adj: np.ndarray, lam: float):
    if lam <= 0:
        return None
    deg = adj.sum(axis=1).astype(float)
    lap = sparse.diags(deg) - sparse.csr_matrix(adj.astype(float))
    system = sparse.eye(adj.shape[0], format="csc") + lam * lap.tocsc()
    return factorized(system)


def smooth_field(values: np.ndarray, solver) -> np.ndarray:
    if solver is None:
        return values.copy()
    return np.asarray(solver(values), dtype=float)


def ridge_fit(design: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    xtx = design.T @ design
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    xtx = xtx + ridge * penalty
    xty = design.T @ y
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx, xty, rcond=None)[0]


def local_linear_heads(
    x: np.ndarray,
    y: np.ndarray,
    neighborhoods: list[np.ndarray],
    fit_mask: np.ndarray,
    ridge: float,
    min_fit: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one linear head per node on fit-set members of its neighborhood.

    Returns coefficients (n, p) including intercept, and a boolean success mask.
    Nodes with too few fit neighbors fall back to the global ridge fit.
    """
    n, p = x.shape
    design_all = np.column_stack([np.ones(n), x])
    global_coef = ridge_fit(design_all[fit_mask], y[fit_mask], ridge)
    coefs = np.repeat(global_coef[None, :], n, axis=0)
    ok = np.zeros(n, dtype=bool)
    for i, neigh in enumerate(neighborhoods):
        members = neigh[fit_mask[neigh]]
        if members.size < min_fit:
            continue
        coefs[i] = ridge_fit(design_all[members], y[members], ridge)
        ok[i] = True
    return coefs, ok


def predict_from_coefs(x: np.ndarray, coefs: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(x.shape[0]), x])
    return np.einsum("ij,ij->i", design, coefs)


def slope_metrics(est: np.ndarray, truth: np.ndarray) -> dict:
    est = np.asarray(est, dtype=float)
    truth = np.asarray(truth, dtype=float)
    rmse = float(np.sqrt(np.mean((est - truth) ** 2)))
    if np.std(est) < 1e-12 or np.std(truth) < 1e-12:
        spearman = 0.0
        pearson = 0.0
        cal_slope = 0.0
        cal_intercept = float(np.mean(est) - np.mean(truth))
    else:
        spearman = float(spearmanr(est, truth).statistic)
        pearson = float(np.corrcoef(est, truth)[0, 1])
        # Regress estimate on truth: slope 1 and intercept 0 means calibrated scale.
        design = np.column_stack([np.ones(truth.size), truth])
        intercept, slope = np.linalg.lstsq(design, est, rcond=None)[0]
        cal_slope = float(slope)
        cal_intercept = float(intercept)
    sign_acc = float(np.mean(np.sign(est) == np.sign(truth)))
    return {
        "rmse": rmse,
        "spearman": spearman,
        "pearson": pearson,
        "cal_slope": cal_slope,
        "cal_intercept": cal_intercept,
        "sign_acc": sign_acc,
        "est_sd": float(np.std(est)),
        "true_sd": float(np.std(truth)),
    }


def mse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean((y - yhat) ** 2))


def split_conformal(y_cal, yhat_cal, y_test, yhat_test, alpha: float = 0.10) -> dict:
    scores = np.abs(y_cal - yhat_cal)
    n = scores.size
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    q = float(np.partition(scores, rank - 1)[rank - 1])
    covered = np.abs(y_test - yhat_test) <= q
    return {
        "coverage": float(np.mean(covered)),
        "width": float(2.0 * q),
        "quantile": q,
    }


def affine_calibrate(yhat_cal, y_cal, yhat_apply):
    design = np.column_stack([np.ones(yhat_cal.size), yhat_cal])
    intercept, slope = np.linalg.lstsq(design, y_cal, rcond=None)[0]
    return intercept + slope * yhat_apply, float(intercept), float(slope)


def fit_scale_map(source: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    design = np.column_stack([np.ones(source.size), source])
    intercept, slope = np.linalg.lstsq(design, target, rcond=None)[0]
    return float(intercept), float(slope)


def apply_scale_map(values: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    return intercept + slope * values


def isotonic_fit_predict(yhat_cal, y_cal, yhat_apply):
    from sklearn.isotonic import IsotonicRegression

    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(yhat_cal, y_cal)
    return model.predict(yhat_apply)


def paired_summary(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if diff.size < 2 or np.allclose(diff, diff[0]):
        t_stat = 0.0 if np.allclose(diff, 0.0) else float("nan")
        p_value = 1.0 if np.allclose(diff, 0.0) else float("nan")
    else:
        result = ttest_rel(a, b)
        t_stat = float(result.statistic)
        p_value = float(result.pvalue)
    return {
        "mean_diff": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0,
        "t": t_stat,
        "p": p_value,
    }


def mean_sd(values) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def generate_varying(n, labels, rng, noise_sd=0.55):
    x = rng.normal(size=(n, 3))
    slope = BLOCK_SLOPES[labels]
    y = 0.35 * x[:, 1] - 0.20 * x[:, 2] + slope * x[:, 0] + rng.normal(scale=noise_sd, size=n)
    return x, y, slope


def generate_constant_noise(n, labels, rng):
    x = rng.normal(size=(n, 3))
    slope = np.ones(n)
    noise = rng.normal(size=n) * NOISE_SDS[labels]
    y = 0.35 * x[:, 1] - 0.20 * x[:, 2] + slope * x[:, 0] + noise
    return x, y, slope


def local_dependence(x, y, neighborhoods, fit_mask) -> np.ndarray:
    """Absolute local correlation of residualized x0 and y. Proxy for local CMI."""
    n = x.shape[0]
    out = np.full(n, np.nan)
    for i, neigh in enumerate(neighborhoods):
        members = neigh[fit_mask[neigh]]
        if members.size < 12:
            continue
        z = np.column_stack([np.ones(members.size), x[members, 1], x[members, 2]])
        bx = np.linalg.lstsq(z, x[members, 0], rcond=None)[0]
        by = np.linalg.lstsq(z, y[members], rcond=None)[0]
        rx = x[members, 0] - z @ bx
        ry = y[members] - z @ by
        if np.std(rx) < 1e-8 or np.std(ry) < 1e-8:
            continue
        out[i] = abs(float(np.corrcoef(rx, ry)[0, 1]))
    return out


def choose_by_prediction(records: list[dict], key: str = "cal_mse") -> dict:
    return min(records, key=lambda row: row[key])


def run_seed(seed: int, n: int, bootstrap: int) -> dict:
    rng = np.random.default_rng(seed)
    # Assortative SBM, no coordinates. 2-hop neighborhoods stay mostly inside a block,
    # so a correctly specified local linear head can recover slope scale.
    adj, labels = make_sbm(n, 4, 0.18, 0.0025, rng)
    neighborhoods = two_hop_lists(adj)
    hop_sizes = np.array([len(v) for v in neighborhoods], dtype=float)
    x, y, slope = generate_varying(n, labels, rng, noise_sd=0.50)

    order = rng.permutation(n)
    n_train = int(0.50 * n)
    n_cal = int(0.25 * n)
    train_idx = order[:n_train]
    cal_idx = order[n_train : n_train + n_cal]
    test_idx = order[n_train + n_cal :]
    train_mask = np.zeros(n, dtype=bool)
    cal_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    train_mask[train_idx] = True
    cal_mask[cal_idx] = True
    test_mask[test_idx] = True

    # Global OLS, coefficients constant.
    design = np.column_stack([np.ones(n), x])
    global_coef = ridge_fit(design[train_mask], y[train_mask], 0.0)
    global_slope = np.full(n, global_coef[1])
    global_pred = design @ global_coef

    # Reference local slope: small ridge, train neighbors only. Observable.
    ref_coefs, _ = local_linear_heads(x, y, neighborhoods, train_mask, ridge=0.05)
    ref_slope = ref_coefs[:, 1]

    grid = []
    solvers = {lam: laplacian_factor(adj, lam) for lam in SMOOTH_GRID}
    cached_heads = {}
    for ridge in RIDGE_GRID:
        coefs, ok = local_linear_heads(x, y, neighborhoods, train_mask, ridge=ridge)
        cached_heads[ridge] = coefs
        raw_slope = coefs[:, 1]
        raw_pred = predict_from_coefs(x, coefs)
        for lam in SMOOTH_GRID:
            solver = solvers[lam]
            smooth_coefs = np.column_stack(
                [smooth_field(coefs[:, j], solver) for j in range(coefs.shape[1])]
            )
            smooth_pred = predict_from_coefs(x, smooth_coefs)
            grid.append(
                {
                    "ridge": ridge,
                    "smooth": lam,
                    "cal_mse": mse(y[cal_mask], smooth_pred[cal_mask]),
                    "test_mse": mse(y[test_mask], smooth_pred[test_mask]),
                    "test_slope_rmse": slope_metrics(smooth_coefs[test_mask, 1], slope[test_mask])["rmse"],
                    "test_spearman": slope_metrics(smooth_coefs[test_mask, 1], slope[test_mask])["spearman"],
                    "test_cal_slope": slope_metrics(smooth_coefs[test_mask, 1], slope[test_mask])["cal_slope"],
                    "proxy_rmse": float(
                        np.sqrt(np.mean((smooth_coefs[cal_mask, 1] - ref_slope[cal_mask]) ** 2))
                    ),
                    "coefs": smooth_coefs,
                    "pred": smooth_pred,
                    "ok_frac": float(np.mean(ok)),
                }
            )

    pred_choice = choose_by_prediction(grid, "cal_mse")
    # Oracle uses true slopes. Diagnostic only.
    oracle_choice = min(grid, key=lambda row: row["test_slope_rmse"])
    # Oversmoothed failure mode: fixed large smooth, ridge chosen by prediction.
    oversmooth_pool = [row for row in grid if row["smooth"] == 32.0]
    oversmooth = choose_by_prediction(oversmooth_pool, "cal_mse")
    # Unsmooth local head, ridge chosen by prediction.
    unsmooth_pool = [row for row in grid if row["smooth"] == 0.0]
    local_choice = choose_by_prediction(unsmooth_pool, "cal_mse")
    # Proxy selection: match held-out reference slopes, no true coefficients.
    proxy_choice = min(grid, key=lambda row: row["proxy_rmse"])

    def pack_model(name, row):
        metrics = slope_metrics(row["coefs"][test_mask, 1], slope[test_mask])
        conf = split_conformal(
            y[cal_mask], row["pred"][cal_mask], y[test_mask], row["pred"][test_mask]
        )
        return {
            "name": name,
            "ridge": row["ridge"],
            "smooth": row["smooth"],
            "cal_mse": row["cal_mse"],
            "test_mse": row["test_mse"],
            "slope": metrics,
            "conformal": conf,
            "proxy_rmse_cal": row["proxy_rmse"],
        }

    models = {
        "pred_selected": pack_model("pred_selected", pred_choice),
        "local_head": pack_model("local_head", local_choice),
        "oversmooth": pack_model("oversmooth", oversmooth),
        "oracle_slope": pack_model("oracle_slope", oracle_choice),
        "proxy_selected": pack_model("proxy_selected", proxy_choice),
    }

    # Global model metrics.
    global_metrics = slope_metrics(global_slope[test_mask], slope[test_mask])
    global_conf = split_conformal(
        y[cal_mask], global_pred[cal_mask], y[test_mask], global_pred[test_mask]
    )

    # Calibrate the model that held-out prediction error would actually deploy.
    deployed = pred_choice
    yhat_aff, aff_a, aff_s = affine_calibrate(
        deployed["pred"][cal_mask], y[cal_mask], deployed["pred"][test_mask]
    )
    yhat_iso = isotonic_fit_predict(
        deployed["pred"][cal_mask], y[cal_mask], deployed["pred"][test_mask]
    )
    # Choose a global slope multiplier by held-out prediction error, then shift intercepts.
    scale_grid = np.linspace(0.4, 1.8, 15)
    best_scale = 1.0
    best_scale_mse = np.inf
    for scale in scale_grid:
        trial = deployed["coefs"].copy()
        trial[:, 1] = scale * deployed["coefs"][:, 1]
        trial_pred = predict_from_coefs(x, trial)
        shift = float(np.mean(y[cal_mask] - trial_pred[cal_mask]))
        err = mse(y[cal_mask], trial_pred[cal_mask] + shift)
        if err < best_scale_mse:
            best_scale_mse = err
            best_scale = float(scale)
    scaled_slope = best_scale * deployed["coefs"][:, 1]
    scaled_coefs = deployed["coefs"].copy()
    scaled_coefs[:, 1] = scaled_slope
    scaled_pred = predict_from_coefs(x, scaled_coefs)
    intercept_shift = float(np.mean(y[cal_mask] - scaled_pred[cal_mask]))
    scaled_pred = scaled_pred + intercept_shift

    # LCC-style slope calibration: map deployed slopes onto reference local slopes
    # on calibration nodes. Reference slopes use only training labels.
    lcc_a, lcc_s = fit_scale_map(deployed["coefs"][cal_mask, 1], ref_slope[cal_mask])
    lcc_slope = apply_scale_map(deployed["coefs"][:, 1], lcc_a, lcc_s)
    lcc_coefs = deployed["coefs"].copy()
    lcc_coefs[:, 1] = lcc_slope
    lcc_pred = predict_from_coefs(x, lcc_coefs)
    lcc_shift = float(np.mean(y[cal_mask] - lcc_pred[cal_mask]))
    lcc_pred = lcc_pred + lcc_shift

    # Graph-smoothed local calibration map from the idea note.
    # Calibration nodes supply reference-minus-deployed slope residuals.
    # Those residuals are spread over the graph. True slopes are not used.
    residual = np.zeros(n)
    residual[cal_mask] = ref_slope[cal_mask] - deployed["coefs"][cal_mask, 1]
    weight = np.zeros(n)
    weight[cal_mask] = 1.0
    solver_corr = laplacian_factor(adj, 4.0)
    smooth_resid = smooth_field(residual, solver_corr)
    smooth_weight = smooth_field(weight, solver_corr)
    smooth_weight = np.where(np.abs(smooth_weight) < 1e-6, 1e-6, smooth_weight)
    correction = smooth_resid / smooth_weight
    graph_slope = deployed["coefs"][:, 1] + correction
    graph_coefs = deployed["coefs"].copy()
    graph_coefs[:, 1] = graph_slope
    graph_pred = predict_from_coefs(x, graph_coefs)
    graph_shift = float(np.mean(y[cal_mask] - graph_pred[cal_mask]))
    graph_pred = graph_pred + graph_shift

    # Identifiability check: freeze mis-scaled deployed slopes, refit only local
    # intercepts on training nodes, and see whether held-out prediction recovers.
    frozen = deployed["coefs"].copy()
    frozen[:, 1] = 0.40 * frozen[:, 1]
    intercept_only = frozen.copy()
    for i, neigh in enumerate(neighborhoods):
        members = neigh[train_mask[neigh]]
        if members.size < 12:
            continue
        partial = y[members] - x[members] @ frozen[i, 1:]
        intercept_only[i, 0] = float(np.mean(partial))
    frozen_pred = predict_from_coefs(x, intercept_only)

    pure_scaled = deployed["coefs"].copy()
    pure_scaled[:, 1] = 0.40 * pure_scaled[:, 1]
    pure_pred = predict_from_coefs(x, pure_scaled)

    # Bootstrap slope intervals. Resample training nodes only.
    boot_local = np.zeros((bootstrap, test_idx.size))
    boot_deployed = np.zeros((bootstrap, test_idx.size))
    boot_over = np.zeros((bootstrap, test_idx.size))
    local_ridge = local_choice["ridge"]
    deployed_ridge = deployed["ridge"]
    deployed_solver = solvers[deployed["smooth"]]
    over_ridge = oversmooth["ridge"]
    over_solver = solvers[32.0]
    train_nodes = np.flatnonzero(train_mask)
    for b in range(bootstrap):
        draw = rng.choice(train_nodes, size=train_nodes.size, replace=True)
        boot_local[b] = bootstrap_slopes(
            x, y, neighborhoods, draw, local_ridge, solver=None
        )[test_idx]
        boot_deployed[b] = bootstrap_slopes(
            x, y, neighborhoods, draw, deployed_ridge, solver=deployed_solver
        )[test_idx]
        boot_over[b] = bootstrap_slopes(
            x, y, neighborhoods, draw, over_ridge, solver=over_solver
        )[test_idx]

    def bootstrap_coverage(samples, truth):
        lo = np.quantile(samples, 0.05, axis=0)
        hi = np.quantile(samples, 0.95, axis=0)
        cover = (truth >= lo) & (truth <= hi)
        return {
            "coverage": float(np.mean(cover)),
            "width": float(np.mean(hi - lo)),
        }

    # Constant-slope, varying-noise control. Local dependence can change while
    # the slope does not.
    x2, y2, slope2 = generate_constant_noise(n, labels, rng)
    ref2, _ = local_linear_heads(x2, y2, neighborhoods, train_mask, ridge=0.05)
    dep = local_dependence(x2, y2, neighborhoods, train_mask)
    block_slope_rmse = []
    block_dep = []
    for block in range(4):
        mask = test_mask & (labels == block)
        block_slope_rmse.append(float(np.sqrt(np.mean((ref2[mask, 1] - slope2[mask]) ** 2))))
        valid = mask & np.isfinite(dep)
        block_dep.append(float(np.mean(dep[valid])) if np.any(valid) else float("nan"))

    return {
        "seed": seed,
        "mean_two_hop": float(np.mean(hop_sizes)),
        "n_train": int(train_mask.sum()),
        "n_cal": int(cal_mask.sum()),
        "n_test": int(test_mask.sum()),
        "models": models,
        "global": {
            "test_mse": mse(y[test_mask], global_pred[test_mask]),
            "slope": global_metrics,
            "conformal": global_conf,
        },
        "prediction_recal": {
            "affine_test_mse": mse(y[test_mask], yhat_aff),
            "affine_intercept": aff_a,
            "affine_slope": aff_s,
            "isotonic_test_mse": mse(y[test_mask], yhat_iso),
            "scaled_slope_test_mse": mse(y[test_mask], scaled_pred[test_mask]),
            "scaled_slope": slope_metrics(scaled_slope[test_mask], slope[test_mask]),
            "chosen_scale": best_scale,
        },
        "lcc": {
            "map_intercept": lcc_a,
            "map_slope": lcc_s,
            "test_mse": mse(y[test_mask], lcc_pred[test_mask]),
            "slope": slope_metrics(lcc_slope[test_mask], slope[test_mask]),
            "conformal": split_conformal(
                y[cal_mask], lcc_pred[cal_mask], y[test_mask], lcc_pred[test_mask]
            ),
        },
        "graph_cal": {
            "test_mse": mse(y[test_mask], graph_pred[test_mask]),
            "slope": slope_metrics(graph_slope[test_mask], slope[test_mask]),
            "conformal": split_conformal(
                y[cal_mask], graph_pred[cal_mask], y[test_mask], graph_pred[test_mask]
            ),
        },
        "identifiability": {
            "oversmooth_test_mse": oversmooth["test_mse"],
            "deployed_test_mse": deployed["test_mse"],
            "pure_scale_0.4_test_mse": mse(y[test_mask], pure_pred[test_mask]),
            "intercept_refit_test_mse": mse(y[test_mask], frozen_pred[test_mask]),
            "local_head_test_mse": local_choice["test_mse"],
            "frozen_slope": slope_metrics(0.40 * deployed["coefs"][test_mask, 1], slope[test_mask]),
        },
        "bootstrap": {
            "local_head": bootstrap_coverage(boot_local, slope[test_idx]),
            "deployed": bootstrap_coverage(boot_deployed, slope[test_idx]),
            "oversmooth": bootstrap_coverage(boot_over, slope[test_idx]),
        },
        "constant_slope_noise": {
            "block_slope_rmse": block_slope_rmse,
            "block_dependence": block_dep,
            "slope_rmse": slope_metrics(ref2[test_mask, 1], slope2[test_mask])["rmse"],
            "dependence_spearman_vs_noise": float(
                spearmanr(
                    dep[test_mask & np.isfinite(dep)],
                    NOISE_SDS[labels[test_mask & np.isfinite(dep)]],
                ).statistic
            ),
            "abs_slope_spearman_vs_noise": float(
                spearmanr(np.abs(ref2[test_mask, 1]), NOISE_SDS[labels[test_mask]]).statistic
            ),
        },
        "selection": {
            "pred_ridge": pred_choice["ridge"],
            "pred_smooth": pred_choice["smooth"],
            "oracle_ridge": oracle_choice["ridge"],
            "oracle_smooth": oracle_choice["smooth"],
            "proxy_ridge": proxy_choice["ridge"],
            "proxy_smooth": proxy_choice["smooth"],
            "local_ridge": local_choice["ridge"],
            "oversmooth_ridge": oversmooth["ridge"],
        },
    }


def bootstrap_slopes(x, y, neighborhoods, draw, ridge, solver):
    """Refit local slopes on a bootstrap multiset of training nodes."""
    n = x.shape[0]
    design_all = np.column_stack([np.ones(n), x])
    # Count membership of each node in the bootstrap draw.
    counts = np.bincount(draw, minlength=n)
    present = counts > 0
    global_rows = np.repeat(np.arange(n), counts)
    global_coef = ridge_fit(design_all[global_rows], y[global_rows], ridge)
    slopes = np.full(n, global_coef[1])
    coefs = np.repeat(global_coef[None, :], n, axis=0)
    for i, neigh in enumerate(neighborhoods):
        members = neigh[present[neigh]]
        if members.size < 8:
            continue
        rows = np.repeat(members, counts[members])
        if rows.size < 12:
            continue
        coefs[i] = ridge_fit(design_all[rows], y[rows], ridge)
        slopes[i] = coefs[i, 1]
    if solver is not None:
        slopes = smooth_field(slopes, solver)
    return slopes


def aggregate(runs: list[dict]) -> dict:
    def collect(path_fn):
        return [path_fn(run) for run in runs]

    summary = {
        "n_seeds": len(runs),
        "mean_two_hop": mean_sd(collect(lambda r: r["mean_two_hop"])),
        "models": {},
        "selection": {},
    }
    for name in ("pred_selected", "local_head", "oversmooth", "oracle_slope", "proxy_selected"):
        summary["models"][name] = {
            "test_mse": mean_sd(collect(lambda r, name=name: r["models"][name]["test_mse"])),
            "slope_rmse": mean_sd(collect(lambda r, name=name: r["models"][name]["slope"]["rmse"])),
            "spearman": mean_sd(collect(lambda r, name=name: r["models"][name]["slope"]["spearman"])),
            "cal_slope": mean_sd(collect(lambda r, name=name: r["models"][name]["slope"]["cal_slope"])),
            "conformal_coverage": mean_sd(
                collect(lambda r, name=name: r["models"][name]["conformal"]["coverage"])
            ),
            "conformal_width": mean_sd(
                collect(lambda r, name=name: r["models"][name]["conformal"]["width"])
            ),
            "smooth": mean_sd(collect(lambda r, name=name: r["models"][name]["smooth"])),
            "ridge": mean_sd(collect(lambda r, name=name: r["models"][name]["ridge"])),
        }
    summary["global"] = {
        "test_mse": mean_sd(collect(lambda r: r["global"]["test_mse"])),
        "slope_rmse": mean_sd(collect(lambda r: r["global"]["slope"]["rmse"])),
        "conformal_coverage": mean_sd(collect(lambda r: r["global"]["conformal"]["coverage"])),
    }
    summary["prediction_recal"] = {
        "affine_test_mse": mean_sd(collect(lambda r: r["prediction_recal"]["affine_test_mse"])),
        "isotonic_test_mse": mean_sd(collect(lambda r: r["prediction_recal"]["isotonic_test_mse"])),
        "affine_slope": mean_sd(collect(lambda r: r["prediction_recal"]["affine_slope"])),
        "scaled_slope_rmse": mean_sd(
            collect(lambda r: r["prediction_recal"]["scaled_slope"]["rmse"])
        ),
        "scaled_slope_cal_slope": mean_sd(
            collect(lambda r: r["prediction_recal"]["scaled_slope"]["cal_slope"])
        ),
        "scaled_slope_test_mse": mean_sd(
            collect(lambda r: r["prediction_recal"]["scaled_slope_test_mse"])
        ),
        "chosen_scale": mean_sd(collect(lambda r: r["prediction_recal"]["chosen_scale"])),
    }
    summary["lcc"] = {
        "slope_rmse": mean_sd(collect(lambda r: r["lcc"]["slope"]["rmse"])),
        "spearman": mean_sd(collect(lambda r: r["lcc"]["slope"]["spearman"])),
        "cal_slope": mean_sd(collect(lambda r: r["lcc"]["slope"]["cal_slope"])),
        "test_mse": mean_sd(collect(lambda r: r["lcc"]["test_mse"])),
        "map_slope": mean_sd(collect(lambda r: r["lcc"]["map_slope"])),
        "conformal_coverage": mean_sd(collect(lambda r: r["lcc"]["conformal"]["coverage"])),
    }
    summary["graph_cal"] = {
        "slope_rmse": mean_sd(collect(lambda r: r["graph_cal"]["slope"]["rmse"])),
        "spearman": mean_sd(collect(lambda r: r["graph_cal"]["slope"]["spearman"])),
        "cal_slope": mean_sd(collect(lambda r: r["graph_cal"]["slope"]["cal_slope"])),
        "test_mse": mean_sd(collect(lambda r: r["graph_cal"]["test_mse"])),
        "conformal_coverage": mean_sd(collect(lambda r: r["graph_cal"]["conformal"]["coverage"])),
    }
    summary["identifiability"] = {
        "pure_scale_mse": mean_sd(collect(lambda r: r["identifiability"]["pure_scale_0.4_test_mse"])),
        "intercept_refit_mse": mean_sd(
            collect(lambda r: r["identifiability"]["intercept_refit_test_mse"])
        ),
        "oversmooth_mse": mean_sd(collect(lambda r: r["identifiability"]["oversmooth_test_mse"])),
        "local_head_mse": mean_sd(collect(lambda r: r["identifiability"]["local_head_test_mse"])),
        "deployed_mse": mean_sd(collect(lambda r: r["identifiability"]["deployed_test_mse"])),
    }
    summary["bootstrap"] = {
        "local_coverage": mean_sd(collect(lambda r: r["bootstrap"]["local_head"]["coverage"])),
        "local_width": mean_sd(collect(lambda r: r["bootstrap"]["local_head"]["width"])),
        "deployed_coverage": mean_sd(collect(lambda r: r["bootstrap"]["deployed"]["coverage"])),
        "deployed_width": mean_sd(collect(lambda r: r["bootstrap"]["deployed"]["width"])),
        "over_coverage": mean_sd(collect(lambda r: r["bootstrap"]["oversmooth"]["coverage"])),
        "over_width": mean_sd(collect(lambda r: r["bootstrap"]["oversmooth"]["width"])),
    }
    summary["constant_slope_noise"] = {
        "slope_rmse": mean_sd(collect(lambda r: r["constant_slope_noise"]["slope_rmse"])),
        "dependence_spearman_vs_noise": mean_sd(
            collect(lambda r: r["constant_slope_noise"]["dependence_spearman_vs_noise"])
        ),
        "abs_slope_spearman_vs_noise": mean_sd(
            collect(lambda r: r["constant_slope_noise"]["abs_slope_spearman_vs_noise"])
        ),
        "block_dependence": [
            mean_sd(collect(lambda r, b=b: r["constant_slope_noise"]["block_dependence"][b]))
            for b in range(4)
        ],
        "block_slope_rmse": [
            mean_sd(collect(lambda r, b=b: r["constant_slope_noise"]["block_slope_rmse"][b]))
            for b in range(4)
        ],
    }

    def series(fn):
        return np.array([fn(run) for run in runs], dtype=float)

    summary["paired"] = {
        "lcc_rmse_minus_local": paired_summary(
            series(lambda r: r["lcc"]["slope"]["rmse"]),
            series(lambda r: r["models"]["local_head"]["slope"]["rmse"]),
        ),
        "lcc_rmse_minus_pred_selected": paired_summary(
            series(lambda r: r["lcc"]["slope"]["rmse"]),
            series(lambda r: r["models"]["pred_selected"]["slope"]["rmse"]),
        ),
        "graph_rmse_minus_pred_selected": paired_summary(
            series(lambda r: r["graph_cal"]["slope"]["rmse"]),
            series(lambda r: r["models"]["pred_selected"]["slope"]["rmse"]),
        ),
        "pred_selected_mse_minus_local": paired_summary(
            series(lambda r: r["models"]["pred_selected"]["test_mse"]),
            series(lambda r: r["models"]["local_head"]["test_mse"]),
        ),
        "pred_selected_rmse_minus_oracle": paired_summary(
            series(lambda r: r["models"]["pred_selected"]["slope"]["rmse"]),
            series(lambda r: r["models"]["oracle_slope"]["slope"]["rmse"]),
        ),
        "lcc_rmse_minus_oversmooth": paired_summary(
            series(lambda r: r["lcc"]["slope"]["rmse"]),
            series(lambda r: r["models"]["oversmooth"]["slope"]["rmse"]),
        ),
        "graph_rmse_minus_local": paired_summary(
            series(lambda r: r["graph_cal"]["slope"]["rmse"]),
            series(lambda r: r["models"]["local_head"]["slope"]["rmse"]),
        ),
        "graph_rmse_minus_oversmooth": paired_summary(
            series(lambda r: r["graph_cal"]["slope"]["rmse"]),
            series(lambda r: r["models"]["oversmooth"]["slope"]["rmse"]),
        ),
        "pred_selected_rmse_minus_local": paired_summary(
            series(lambda r: r["models"]["pred_selected"]["slope"]["rmse"]),
            series(lambda r: r["models"]["local_head"]["slope"]["rmse"]),
        ),
        "oversmooth_mse_minus_local": paired_summary(
            series(lambda r: r["models"]["oversmooth"]["test_mse"]),
            series(lambda r: r["models"]["local_head"]["test_mse"]),
        ),
        "proxy_rmse_minus_pred_rmse": paired_summary(
            series(lambda r: r["models"]["proxy_selected"]["slope"]["rmse"]),
            series(lambda r: r["models"]["pred_selected"]["slope"]["rmse"]),
        ),
        "oracle_rmse_minus_pred_rmse": paired_summary(
            series(lambda r: r["models"]["oracle_slope"]["slope"]["rmse"]),
            series(lambda r: r["models"]["pred_selected"]["slope"]["rmse"]),
        ),
        "affine_mse_minus_oversmooth_mse": paired_summary(
            series(lambda r: r["prediction_recal"]["affine_test_mse"]),
            series(lambda r: r["models"]["oversmooth"]["test_mse"]),
        ),
        "intercept_refit_mse_minus_deployed": paired_summary(
            series(lambda r: r["identifiability"]["intercept_refit_test_mse"]),
            series(lambda r: r["models"]["pred_selected"]["test_mse"]),
        ),
        "scale_cal_rmse_minus_deployed": paired_summary(
            series(lambda r: r["prediction_recal"]["scaled_slope"]["rmse"]),
            series(lambda r: r["models"]["pred_selected"]["slope"]["rmse"]),
        ),
        "scale_cal_mse_minus_deployed": paired_summary(
            series(lambda r: r["prediction_recal"]["scaled_slope_test_mse"]),
            series(lambda r: r["models"]["pred_selected"]["test_mse"]),
        ),
    }
    summary["selection"] = {
        "pred_smooth": mean_sd(collect(lambda r: r["selection"]["pred_smooth"])),
        "oracle_smooth": mean_sd(collect(lambda r: r["selection"]["oracle_smooth"])),
        "proxy_smooth": mean_sd(collect(lambda r: r["selection"]["proxy_smooth"])),
        "pred_ridge": mean_sd(collect(lambda r: r["selection"]["pred_ridge"])),
    }
    return summary


def fmt(stat: dict, digits: int = 3) -> str:
    return f"{stat['mean']:.{digits}f} ± {stat['sd']:.{digits}f}"


def write_summary(summary: dict, path: Path, elapsed: float) -> None:
    lines = []
    lines.append("# Idea 79 coefficient calibration")
    lines.append("")
    lines.append(f"Seeds: {summary['n_seeds']}. CPU seconds: {elapsed:.1f}.")
    lines.append(f"Mean 2-hop neighborhood: {fmt(summary['mean_two_hop'], 1)}.")
    lines.append("")
    lines.append("## Slope recovery and checks")
    lines.append("")
    lines.append("| model | test MSE | slope RMSE | Spearman | cal slope | conformal coverage | conformal width |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in ("local_head", "pred_selected", "proxy_selected", "oversmooth", "oracle_slope"):
        row = summary["models"][name]
        lines.append(
            f"| {name} | {fmt(row['test_mse'])} | {fmt(row['slope_rmse'])} | "
            f"{fmt(row['spearman'])} | {fmt(row['cal_slope'])} | {fmt(row['conformal_coverage'])} | "
            f"{fmt(row['conformal_width'])} |"
        )
    g = summary["global"]
    lines.append(
        f"| global OLS | {fmt(g['test_mse'])} | {fmt(g['slope_rmse'])} | — | — | {fmt(g['conformal_coverage'])} |"
    )
    lines.append("")
    lines.append("## Calibration without true coefficients")
    lines.append("")
    lines.append(
        f"- LCC slope RMSE {fmt(summary['lcc']['slope_rmse'])}, "
        f"cal slope {fmt(summary['lcc']['cal_slope'])}, "
        f"test MSE {fmt(summary['lcc']['test_mse'])}."
    )
    lines.append(
        f"- Graph-smoothed calibration slope RMSE {fmt(summary['graph_cal']['slope_rmse'])}, "
        f"cal slope {fmt(summary['graph_cal']['cal_slope'])}, "
        f"test MSE {fmt(summary['graph_cal']['test_mse'])}."
    )
    lines.append(
        f"- Affine prediction recalibration of the prediction-selected model: test MSE {fmt(summary['prediction_recal']['affine_test_mse'])}, "
        f"affine slope {fmt(summary['prediction_recal']['affine_slope'])}."
    )
    lines.append(
        f"- Isotonic prediction recalibration test MSE {fmt(summary['prediction_recal']['isotonic_test_mse'])}."
    )
    lines.append(
        f"- Held-out prediction choice of a global slope multiplier: "
        f"scale {fmt(summary['prediction_recal']['chosen_scale'])}, "
        f"slope RMSE {fmt(summary['prediction_recal']['scaled_slope_rmse'])}, "
        f"test MSE {fmt(summary['prediction_recal']['scaled_slope_test_mse'])}."
    )
    lines.append("")
    lines.append("## Checks that do not use true coefficients")
    lines.append("")
    lines.append(
        f"- Bootstrap 90% coverage, local head {fmt(summary['bootstrap']['local_coverage'])}, "
        f"width {fmt(summary['bootstrap']['local_width'])}."
    )
    lines.append(
        f"- Bootstrap 90% coverage, prediction-selected {fmt(summary['bootstrap']['deployed_coverage'])}, "
        f"width {fmt(summary['bootstrap']['deployed_width'])}."
    )
    lines.append(
        f"- Bootstrap 90% coverage, oversmooth {fmt(summary['bootstrap']['over_coverage'])}, "
        f"width {fmt(summary['bootstrap']['over_width'])}."
    )
    lines.append(
        f"- Pure 0.4 scale, intercepts frozen, test MSE {fmt(summary['identifiability']['pure_scale_mse'])}."
    )
    lines.append(
        f"- Pure 0.4 scale, local intercepts refit, test MSE {fmt(summary['identifiability']['intercept_refit_mse'])}."
    )
    lines.append("")
    lines.append("## Constant slope, varying noise")
    lines.append("")
    c = summary["constant_slope_noise"]
    lines.append(f"- Local slope RMSE {fmt(c['slope_rmse'])}.")
    lines.append(
        f"- Spearman(local dependence, noise sd) {fmt(c['dependence_spearman_vs_noise'])}."
    )
    lines.append(
        f"- Spearman(|local slope|, noise sd) {fmt(c['abs_slope_spearman_vs_noise'])}."
    )
    lines.append(
        "- Block dependence: "
        + ", ".join(fmt(item) for item in c["block_dependence"])
        + "."
    )
    lines.append("")
    lines.append("## Paired differences")
    lines.append("")
    for key, row in summary["paired"].items():
        lines.append(
            f"- {key}: mean {row['mean_diff']:.3f}, t = {row['t']:.2f}, p = {row['p']:.3g}."
        )
    lines.append("")
    lines.append("## Selection")
    lines.append("")
    lines.append(f"- Prediction-selected smooth {fmt(summary['selection']['pred_smooth'])}.")
    lines.append(f"- Oracle slope-selected smooth {fmt(summary['selection']['oracle_smooth'])}.")
    lines.append(f"- Proxy-selected smooth {fmt(summary['selection']['proxy_smooth'])}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--n", type=int, default=360)
    parser.add_argument("--bootstrap", type=int, default=24)
    parser.add_argument("--seed0", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    started = time.perf_counter()
    runs = []
    for offset in range(args.seeds):
        seed = args.seed0 + offset
        print(f"seed {seed}", flush=True)
        runs.append(run_seed(seed, args.n, args.bootstrap))
    elapsed = time.perf_counter() - started
    summary = aggregate(runs)
    summary["elapsed_sec"] = elapsed
    summary["n"] = args.n
    summary["bootstrap"] = summary["bootstrap"]
    payload = {"summary": summary, "runs": runs}
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(summary, out_dir / "summary.md", elapsed)
    print(f"elapsed {elapsed:.1f}s")
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
