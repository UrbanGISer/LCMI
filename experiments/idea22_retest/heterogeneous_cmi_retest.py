#!/usr/bin/env python3
"""Idea 22 retest: can a local selector beat a single local CMI estimator?

Non-spatial design. Each window is one community with one data-generating
mechanism. There are no coordinates. Local CMI is I(X; Y | Z) inside the
window. The linear head is the ridge slope of Y on X after controlling Z.

This retest keeps the previous named estimators and adds the two candidates
the first test left out: spline residual plus KSG, and a neural conditional
density estimator. It also adds the two regimes the first test left out:
small local samples, and nonlinear confounding that linear residualization
does not remove.

Selectors may use window diagnostics, the linear-head residual, or
cross-fitted conditional prediction loss. They may not use the true local
CMI. Oracle selection uses the true local CMI and is only an upper bound.

Thresholds below were fixed before the evaluation seeds were run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import digamma, gammaln
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata, spearmanr, t as t_dist
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import SplineTransformer, StandardScaler


KSG_K = 5
FP_K = 4
RIDGE_CURRENT = 1e-4
RIDGE_STRONG = 1.0
RIDGE_SPLINE = 1e-2
SIGMA = 1.0
T_DF = 3.0
MISSPEC_RHO = 0.60

# Fixed before looking at evaluation seeds.
SPLINE_CV_GAIN = 0.08
QUAD_GAIN = 0.04
SMALL_N = 40
COLLINEAR = 0.75
KURTOSIS = 1.5
Z_DIM = 4
NEURAL_CV_GAIN = 0.08

ESTIMATORS = (
    "resid_ksg",
    "gaussian_cmi",
    "gcmi",
    "fp_cmi",
    "ridge_resid_ksg",
    "spline_resid_ksg",
    "neural_cmi",
)

EVAL_SEEDS = tuple(range(2201, 2213))
TRAIN_SEEDS = tuple(range(2201, 2207))
TRANSFER_SEEDS = tuple(range(2207, 2213))


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def mi_ksg(x: np.ndarray, y: np.ndarray, k: int = KSG_K) -> float:
    """KSG algorithm 1, Chebyshev distance, matching LCMI stage 1."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(x)
    if n < k + 2:
        return 0.0
    xy = np.stack([x, y], axis=1)
    dists, _ = cKDTree(xy).query(xy, k=k + 1, p=np.inf)
    eps = dists[:, k]
    xs = np.sort(x)
    ys = np.sort(y)
    tie = eps <= 0
    eps_t = np.where(tie, 1e-12, eps)

    def _count(sorted_v, v):
        hi = np.where(
            tie,
            np.searchsorted(sorted_v, v + eps_t, side="right"),
            np.searchsorted(sorted_v, v + eps_t, side="left"),
        )
        lo = np.where(
            tie,
            np.searchsorted(sorted_v, v - eps_t, side="left"),
            np.searchsorted(sorted_v, v - eps_t, side="right"),
        )
        return hi - lo - 1

    cx = np.maximum(_count(xs, x), 0).astype(np.float64)
    cy = np.maximum(_count(ys, y), 0).astype(np.float64)
    return max(0.0, float(digamma(k) + digamma(n) - np.mean(digamma(cx + 1) + digamma(cy + 1))))


def _as_2d(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        return z.reshape(-1, 1)
    return z


def ridge_residual(target: np.ndarray, regressors: np.ndarray, ridge_lambda: float) -> np.ndarray | None:
    """LCMI-style residual: standardize, ridge on slopes, restandardize."""
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    z = _as_2d(regressors)
    n = len(target)
    if target.std() < 1e-12:
        return None
    ts = (target - target.mean()) / (target.std() + 1e-12)
    zn = z.copy()
    for c in range(zn.shape[1]):
        s = zn[:, c].std()
        if s > 1e-12:
            zn[:, c] = (zn[:, c] - zn[:, c].mean()) / s
        else:
            zn[:, c] = 0.0
    design = np.column_stack([np.ones(n), zn])
    p = design.shape[1]
    xtx = design.T @ design
    xty = design.T @ ts
    penalty = np.eye(p)
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(xtx + max(float(ridge_lambda), 0.0) * penalty + 1e-12 * np.eye(p), xty)
    resid = ts - design @ beta
    s = resid.std()
    if s < 1e-12:
        return None
    return resid / s


def linear_head_slope(x: np.ndarray, y: np.ndarray, z: np.ndarray, ridge_lambda: float = RIDGE_CURRENT) -> float:
    """Signed local linear head: slope of Y on X after ridge control of Z."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = _as_2d(z)
    n = len(y)
    design = np.column_stack([np.ones(n), x, z])
    xs = design.copy()
    scales = np.ones(design.shape[1])
    for c in range(1, design.shape[1]):
        s = design[:, c].std()
        scales[c] = s if s > 1e-12 else 1.0
        xs[:, c] = (design[:, c] - design[:, c].mean()) / scales[c]
    p = xs.shape[1]
    penalty = np.eye(p)
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(xs.T @ xs + ridge_lambda * penalty + 1e-12 * np.eye(p), xs.T @ y)
    return float(beta[1] / scales[1])


def gaussian_cmi(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Gaussian CMI from the partial correlation, in nats."""
    rx = ridge_residual(x, z, 0.0)
    ry = ridge_residual(y, z, 0.0)
    if rx is None or ry is None:
        return 0.0
    r = float(np.corrcoef(rx, ry)[0, 1])
    r = float(np.clip(r, -0.999999, 0.999999))
    return float(max(0.0, -0.5 * np.log(1.0 - r * r)))


def copnorm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 1:
        u = rankdata(v, method="average") / (len(v) + 1.0)
        return norm.ppf(u)
    out = np.empty_like(v, dtype=np.float64)
    for c in range(v.shape[1]):
        out[:, c] = copnorm(v[:, c])
    return out


def gcmi(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Gaussian-copula CMI: inverse-normal ranks, then Gaussian CMI."""
    return gaussian_cmi(copnorm(x), copnorm(y), copnorm(_as_2d(z)))


def _standardize_cols(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    out = a.copy()
    for c in range(out.shape[1]):
        s = out[:, c].std()
        if s > 1e-12:
            out[:, c] = (out[:, c] - out[:, c].mean()) / s
        else:
            out[:, c] = 0.0
    return out


def fp_cmi(x: np.ndarray, y: np.ndarray, z: np.ndarray, k: int = FP_K) -> float:
    """Frenzel-Pompe conditional mutual information, Chebyshev distance."""
    x = _standardize_cols(x)
    y = _standardize_cols(y)
    z = _standardize_cols(z)
    n = len(x)
    if n < k + 3:
        return 0.0
    xyz = np.hstack([x, y, z])
    xz = np.hstack([x, z])
    yz = np.hstack([y, z])
    tree_xyz = cKDTree(xyz)
    dists, _ = tree_xyz.query(xyz, k=k + 1, p=np.inf)
    eps = np.maximum(dists[:, k], 1e-12) * 0.999999999

    def _counts(points: np.ndarray) -> np.ndarray:
        tree = cKDTree(points)
        counts = tree.query_ball_point(points, r=eps, p=np.inf, return_length=True)
        return np.maximum(np.asarray(counts, dtype=np.float64), 1.0)

    n_xz = _counts(xz)
    n_yz = _counts(yz)
    n_z = _counts(z)
    val = float(digamma(k) - np.mean(digamma(n_xz) + digamma(n_yz) - digamma(n_z)))
    return max(0.0, val)


def resid_ksg(x: np.ndarray, y: np.ndarray, z: np.ndarray, ridge_lambda: float) -> float:
    rx = ridge_residual(x, z, ridge_lambda)
    ry = ridge_residual(y, z, ridge_lambda)
    if rx is None or ry is None:
        return 0.0
    return mi_ksg(rx, ry, k=KSG_K)


def spline_basis(z: np.ndarray) -> np.ndarray:
    z = _as_2d(z)
    blocks = []
    for c in range(z.shape[1]):
        spline = SplineTransformer(n_knots=4, degree=3, include_bias=False)
        blocks.append(spline.fit_transform(z[:, c : c + 1]))
    return np.hstack(blocks)


def spline_resid_ksg(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    basis = spline_basis(z)
    rx = ridge_residual(x, basis, RIDGE_SPLINE)
    ry = ridge_residual(y, basis, RIDGE_SPLINE)
    if rx is None or ry is None:
        return 0.0
    return mi_ksg(rx, ry, k=KSG_K)


def _fit_mlp(features: np.ndarray, target: np.ndarray, seed: int) -> MLPRegressor:
    model = MLPRegressor(
        hidden_layer_sizes=(24,),
        activation="relu",
        solver="adam",
        alpha=1e-2,
        max_iter=300,
        random_state=int(seed),
    )
    model.fit(features, target)
    return model


def neural_cmi(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int) -> float:
    """Cross-fitted neural conditional means, then a Gaussian entropy difference."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = _as_2d(z)
    n = len(y)
    if n < 16:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, 2)
    pred_z = np.zeros(n)
    pred_xz = np.zeros(n)
    xz = np.column_stack([x, z])
    for fold_i in range(2):
        te = folds[fold_i]
        tr = folds[1 - fold_i]
        scaler_z = StandardScaler()
        scaler_xz = StandardScaler()
        z_tr = scaler_z.fit_transform(z[tr])
        z_te = scaler_z.transform(z[te])
        xz_tr = scaler_xz.fit_transform(xz[tr])
        xz_te = scaler_xz.transform(xz[te])
        y_mean = float(y[tr].mean())
        y_sd = float(y[tr].std() + 1e-12)
        y_tr = (y[tr] - y_mean) / y_sd
        model_z = _fit_mlp(z_tr, y_tr, seed + 17 * fold_i + 1)
        model_xz = _fit_mlp(xz_tr, y_tr, seed + 17 * fold_i + 2)
        pred_z[te] = model_z.predict(z_te) * y_sd + y_mean
        pred_xz[te] = model_xz.predict(xz_te) * y_sd + y_mean
    var_z = float(np.mean((y - pred_z) ** 2))
    var_xz = float(np.mean((y - pred_xz) ** 2))
    if var_z <= 1e-12 or var_xz <= 1e-12:
        return 0.0
    return float(max(0.0, 0.5 * np.log(var_z / var_xz)))


def estimate_all(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int) -> dict[str, float]:
    return {
        "resid_ksg": resid_ksg(x, y, z, RIDGE_CURRENT),
        "gaussian_cmi": gaussian_cmi(x, y, z),
        "gcmi": gcmi(x, y, z),
        "fp_cmi": fp_cmi(x, y, z),
        "ridge_resid_ksg": resid_ksg(x, y, z, RIDGE_STRONG),
        "spline_resid_ksg": spline_resid_ksg(x, y, z),
        "neural_cmi": neural_cmi(x, y, z, seed),
    }


# ---------------------------------------------------------------------------
# Known local CMI
# ---------------------------------------------------------------------------

def gaussian_partial_cmi(rho_xy: float, rho_xz: float, rho_yz: float) -> float:
    denom = np.sqrt(max(1e-15, (1.0 - rho_xz**2) * (1.0 - rho_yz**2)))
    r = (rho_xy - rho_xz * rho_yz) / denom
    r = float(np.clip(r, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - r * r))


def gaussian_linear_truth(beta: float, gamma: float, rho: float, sigma: float = SIGMA) -> float:
    cov_xy = beta + gamma * rho
    cov_zy = beta * rho + gamma
    var_y = beta**2 + gamma**2 + 2.0 * beta * gamma * rho + sigma**2
    return gaussian_partial_cmi(cov_xy / np.sqrt(var_y), rho, cov_zy / np.sqrt(var_y))


def misspec_truth(beta: float, rho: float = MISSPEC_RHO, sigma: float = SIGMA) -> float:
    """I(X; Y | Z) when Y = beta X + f(Z) + eps and X, Z, eps are Gaussian.

    Conditioning on Z removes f(Z). The remaining partial correlation depends
    only on beta, the residual variance of X given Z, and the noise.
    """
    resid_sd = np.sqrt(max(1e-15, 1.0 - rho**2))
    r = (beta * resid_sd) / np.sqrt(beta**2 * (1.0 - rho**2) + sigma**2)
    r = float(np.clip(r, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - r * r))


def student_t_entropy(df: float) -> float:
    return float(
        0.5 * np.log(df)
        + gammaln(0.5 * df)
        - gammaln(0.5 * (df + 1.0))
        + 0.5 * (df + 1.0) * (digamma(0.5 * (df + 1.0)) - digamma(0.5 * df))
        + 0.5 * np.log(np.pi)
    )


def _entropy_from_density(grid: np.ndarray, dens: np.ndarray) -> float:
    dens = np.maximum(dens, 0.0)
    mass = np.trapezoid(dens, grid)
    if mass <= 0:
        return float("nan")
    dens = dens / mass
    with np.errstate(divide="ignore", invalid="ignore"):
        logd = np.where(dens > 0, np.log(dens), 0.0)
    return float(-np.trapezoid(dens * logd, grid))


def student_unit_scale(df: float = T_DF) -> float:
    if df <= 2:
        raise ValueError("unit-variance Student-t requires df > 2")
    return float(np.sqrt(df / (df - 2.0)))


def convolution_entropy_gaussian_signal(signal_sd: float, noise: str, sigma: float, df: float = T_DF) -> float:
    grid = np.linspace(-18.0, 18.0, 7201)
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / np.sqrt(2.0 * np.pi)
    dens = np.zeros_like(grid)
    t_scale = sigma / student_unit_scale(df)
    for node, w in zip(nodes, weights):
        loc = signal_sd * node
        if noise == "gaussian":
            dens += w * norm.pdf(grid, loc=loc, scale=sigma)
        elif noise == "student":
            dens += w * t_dist.pdf((grid - loc) / t_scale, df=df) / t_scale
        else:
            raise ValueError(noise)
    return _entropy_from_density(grid, dens)


def quadratic_signal_entropy(beta: float, sigma: float = SIGMA) -> float:
    if beta <= 0:
        return float(0.5 * np.log(2.0 * np.pi * np.e * sigma**2))
    nodes, weights = np.polynomial.hermite_e.hermegauss(120)
    weights = weights / np.sqrt(2.0 * np.pi)
    span = beta * 36.0 + 10.0 * sigma
    grid = np.linspace(-beta - 10.0 * sigma, span, 12001)
    dens = np.zeros_like(grid)
    for node, w in zip(nodes, weights):
        loc = beta * (node * node - 1.0)
        dens += w * norm.pdf(grid, loc=loc, scale=sigma)
    return _entropy_from_density(grid, dens)


def gaussian_entropy(sd: float) -> float:
    return float(0.5 * np.log(2.0 * np.pi * np.e * sd**2))


_TRUTH_CACHE: dict[tuple, float] = {}


def known_cmi(regime: str, beta: float) -> float:
    key = (regime, round(float(beta), 6))
    if key in _TRUTH_CACHE:
        return _TRUTH_CACHE[key]
    if regime in ("gaussian", "gaussian_small"):
        val = gaussian_linear_truth(beta, gamma=0.85, rho=0.35)
    elif regime == "collinear":
        val = gaussian_linear_truth(beta, gamma=0.85, rho=0.92)
    elif regime == "highdim":
        r2 = beta**2 / (beta**2 + SIGMA**2)
        val = float(-0.5 * np.log(1.0 - r2))
    elif regime == "heavy":
        h_joint = convolution_entropy_gaussian_signal(beta, "student", SIGMA, T_DF)
        h_noise = np.log(SIGMA) + student_t_entropy(T_DF) - np.log(student_unit_scale(T_DF))
        val = float(max(0.0, h_joint - h_noise))
    elif regime == "nonlinear":
        h_joint = quadratic_signal_entropy(beta, SIGMA)
        h_noise = gaussian_entropy(SIGMA)
        val = float(max(0.0, h_joint - h_noise))
    elif regime == "misspec":
        val = misspec_truth(beta)
    else:
        raise ValueError(regime)
    _TRUTH_CACHE[key] = val
    return val


def validate_truth() -> dict[str, float]:
    beta = 0.8
    closed = gaussian_linear_truth(beta, gamma=0.0, rho=0.0)
    numeric = convolution_entropy_gaussian_signal(beta, "gaussian", SIGMA) - gaussian_entropy(SIGMA)
    rng = np.random.default_rng(7)
    n = 200_000
    z = rng.normal(size=n)
    x = MISSPEC_RHO * z + np.sqrt(1.0 - MISSPEC_RHO**2) * rng.normal(size=n)
    y = beta * x + 0.85 * (z**2 - 1.0) + SIGMA * rng.normal(size=n)
    # Large-sample Gaussian CMI after removing a flexible function of Z is not
    # required for the closed form. Partial out the true quadratic term.
    design = np.column_stack([np.ones(n), z, z**2])
    rx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    r = float(np.corrcoef(rx, ry)[0, 1])
    sample_cmi = float(-0.5 * np.log(max(1e-12, 1.0 - r * r)))
    return {
        "gaussian_closed": closed,
        "gaussian_numeric": float(numeric),
        "gaussian_abs_diff": float(abs(closed - numeric)),
        "heavy_cmi_beta_0.8": known_cmi("heavy", beta),
        "nonlinear_cmi_beta_0.9": known_cmi("nonlinear", 0.9),
        "misspec_closed_beta_0.8": known_cmi("misspec", beta),
        "misspec_sample_beta_0.8": sample_cmi,
        "misspec_abs_diff": float(abs(known_cmi("misspec", beta) - sample_cmi)),
        "student_t_entropy_df3": student_t_entropy(3.0),
    }


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

def window_specs() -> list[dict]:
    plan = []
    betas = {
        "gaussian": (0.30, 0.60, 0.90, 1.20),
        "gaussian_small": (0.30, 0.60, 0.90, 1.20),
        "nonlinear": (0.40, 0.70, 1.00, 1.30),
        "misspec": (0.30, 0.60, 0.90, 1.20),
        "heavy": (0.35, 0.70, 1.05, 1.40),
        "collinear": (0.40, 0.75, 1.10, 1.40),
        "highdim": (0.35, 0.70, 1.05, 1.40),
    }
    order = (
        "gaussian",
        "gaussian_small",
        "nonlinear",
        "misspec",
        "heavy",
        "collinear",
        "highdim",
    )
    for regime in order:
        for beta in betas[regime]:
            plan.append((regime, beta))
    specs = []
    for i, (regime, beta) in enumerate(plan):
        n = 32 if regime == "gaussian_small" else 80
        specs.append(
            {
                "window": i,
                "regime": regime,
                "beta": float(beta),
                "n": n,
                "truth": known_cmi(regime, beta),
            }
        )
    return specs


def draw_window(rng: np.random.Generator, regime: str, beta: float, n: int):
    if regime in ("gaussian", "gaussian_small"):
        z = rng.normal(size=n)
        x = 0.35 * z + np.sqrt(1.0 - 0.35**2) * rng.normal(size=n)
        y = beta * x + 0.85 * z + SIGMA * rng.normal(size=n)
        return x, y, z
    if regime == "collinear":
        z = rng.normal(size=n)
        x = 0.92 * z + np.sqrt(1.0 - 0.92**2) * rng.normal(size=n)
        y = beta * x + 0.85 * z + SIGMA * rng.normal(size=n)
        return x, y, z
    if regime == "highdim":
        z = rng.normal(size=(n, 6))
        x = rng.normal(size=n)
        gamma = np.array([0.55, -0.40, 0.35, 0.25, -0.20, 0.15])
        y = beta * x + z @ gamma + SIGMA * rng.normal(size=n)
        return x, y, z
    if regime == "heavy":
        z = rng.normal(size=n)
        x = rng.normal(size=n)
        noise = rng.standard_t(T_DF, size=n) / np.sqrt(T_DF / (T_DF - 2.0))
        y = beta * x + 0.85 * z + SIGMA * noise
        return x, y, z
    if regime == "nonlinear":
        z = rng.normal(size=n)
        x = rng.normal(size=n)
        y = beta * (x**2 - 1.0) + 0.85 * z + SIGMA * rng.normal(size=n)
        return x, y, z
    if regime == "misspec":
        z = rng.normal(size=n)
        x = MISSPEC_RHO * z + np.sqrt(1.0 - MISSPEC_RHO**2) * rng.normal(size=n)
        y = beta * x + 0.85 * (z**2 - 1.0) + SIGMA * rng.normal(size=n)
        return x, y, z
    raise ValueError(regime)


def _ols_predict(design_tr: np.ndarray, y_tr: np.ndarray, design_te: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design_tr, y_tr, rcond=None)
    return design_te @ coef


def cross_fitted_losses(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int) -> dict[str, float]:
    """Two-fold held-out MSE for linear, quadratic, spline-Z, and neural means."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = _as_2d(z)
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, 2)
    sse = {"linear": 0.0, "quad": 0.0, "spline": 0.0, "neural": 0.0}
    count = 0
    for fold_i in range(2):
        te = folds[fold_i]
        tr = folds[1 - fold_i]
        ones_tr = np.ones(len(tr))
        ones_te = np.ones(len(te))
        lin_tr = np.column_stack([ones_tr, x[tr], z[tr]])
        lin_te = np.column_stack([ones_te, x[te], z[te]])
        quad_tr = np.column_stack([lin_tr, x[tr] ** 2])
        quad_te = np.column_stack([lin_te, x[te] ** 2])
        spline = SplineTransformer(n_knots=4, degree=3, include_bias=False)
        # Fit the spline on the training fold only, column by column.
        blocks_tr = []
        blocks_te = []
        for c in range(z.shape[1]):
            spline_c = SplineTransformer(n_knots=4, degree=3, include_bias=False)
            blocks_tr.append(spline_c.fit_transform(z[tr, c : c + 1]))
            blocks_te.append(spline_c.transform(z[te, c : c + 1]))
        spl_tr = np.column_stack([ones_tr, x[tr], np.hstack(blocks_tr)])
        spl_te = np.column_stack([ones_te, x[te], np.hstack(blocks_te)])
        pred_lin = _ols_predict(lin_tr, y[tr], lin_te)
        pred_quad = _ols_predict(quad_tr, y[tr], quad_te)
        pred_spl = _ols_predict(spl_tr, y[tr], spl_te)
        scaler = StandardScaler()
        xz_tr = scaler.fit_transform(np.column_stack([x[tr], z[tr]]))
        xz_te = scaler.transform(np.column_stack([x[te], z[te]]))
        y_mean = float(y[tr].mean())
        y_sd = float(y[tr].std() + 1e-12)
        model = _fit_mlp(xz_tr, (y[tr] - y_mean) / y_sd, seed + 31 * fold_i + 9)
        pred_nn = model.predict(xz_te) * y_sd + y_mean
        sse["linear"] += float(np.sum((y[te] - pred_lin) ** 2))
        sse["quad"] += float(np.sum((y[te] - pred_quad) ** 2))
        sse["spline"] += float(np.sum((y[te] - pred_spl) ** 2))
        sse["neural"] += float(np.sum((y[te] - pred_nn) ** 2))
        count += len(te)
    return {name: sse[name] / max(count, 1) for name in sse}


def window_features(x: np.ndarray, y: np.ndarray, z: np.ndarray, losses: dict[str, float]) -> dict[str, float]:
    z2 = _as_2d(z)
    ry = ridge_residual(y, z2, RIDGE_CURRENT)
    if ry is None:
        ry = np.zeros(len(y))
    m2 = np.mean((ry - ry.mean()) ** 2)
    m4 = np.mean((ry - ry.mean()) ** 4)
    kurt = float(m4 / max(m2**2, 1e-12) - 3.0)
    corr = []
    for c in range(z2.shape[1]):
        if z2[:, c].std() > 1e-12 and np.std(x) > 1e-12:
            corr.append(abs(float(np.corrcoef(x, z2[:, c])[0, 1])))
    max_corr = float(max(corr) if corr else 0.0)

    def r2(design: np.ndarray, target: np.ndarray) -> float:
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        pred = design @ coef
        ss_res = float(np.sum((target - pred) ** 2))
        ss_tot = float(np.sum((target - target.mean()) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    ones = np.ones(len(y))
    base = np.column_stack([ones, z2, x])
    quad = np.column_stack([ones, z2, x, x**2])
    r2_lin = r2(base, y)
    r2_quad = r2(quad, y)
    spline_gain = (losses["linear"] - losses["spline"]) / max(losses["linear"], 1e-12)
    neural_gain = (losses["linear"] - losses["neural"]) / max(losses["linear"], 1e-12)
    quad_cv_gain = (losses["linear"] - losses["quad"]) / max(losses["linear"], 1e-12)
    return {
        "z_dim": float(z2.shape[1]),
        "max_abs_corr_xz": max_corr,
        "resid_kurtosis": kurt,
        "partial_r2": float(max(0.0, r2_lin - r2(np.column_stack([ones, z2]), y))),
        "quad_gain": float(r2_quad - r2_lin),
        "n": float(len(y)),
        "spline_cv_gain": float(spline_gain),
        "neural_cv_gain": float(neural_gain),
        "quad_cv_gain": float(quad_cv_gain),
        "linear_head_abs": float(abs(linear_head_slope(x, y, z2))),
    }


def head_rule(feat: dict[str, float]) -> str:
    """Linear-head residual diagnostic first, then the original candidate map."""
    if feat["spline_cv_gain"] >= SPLINE_CV_GAIN:
        return "spline_resid_ksg"
    if feat["quad_gain"] >= QUAD_GAIN:
        return "resid_ksg"
    if feat["n"] <= SMALL_N:
        return "gaussian_cmi"
    if feat["max_abs_corr_xz"] >= COLLINEAR:
        return "ridge_resid_ksg"
    if feat["resid_kurtosis"] >= KURTOSIS:
        return "gcmi"
    if feat["z_dim"] >= Z_DIM:
        return "neural_cmi"
    return "resid_ksg"


def resid_switch(feat: dict[str, float]) -> str:
    """Only the linear-head residual diagnostic: linear residual or spline residual."""
    if feat["spline_cv_gain"] >= SPLINE_CV_GAIN:
        return "spline_resid_ksg"
    return "resid_ksg"


def cf_loss_rule(feat: dict[str, float]) -> str:
    """Selector driven by cross-fitted conditional prediction loss."""
    if feat["spline_cv_gain"] >= SPLINE_CV_GAIN and feat["spline_cv_gain"] >= feat["quad_cv_gain"]:
        return "spline_resid_ksg"
    if feat["quad_cv_gain"] >= QUAD_GAIN:
        return "resid_ksg"
    if feat["n"] <= SMALL_N:
        return "gaussian_cmi"
    if feat["max_abs_corr_xz"] >= COLLINEAR:
        return "ridge_resid_ksg"
    if feat["resid_kurtosis"] >= KURTOSIS:
        return "gcmi"
    if feat["z_dim"] >= Z_DIM and feat["neural_cv_gain"] >= NEURAL_CV_GAIN:
        return "neural_cmi"
    if feat["z_dim"] >= Z_DIM:
        return "gaussian_cmi"
    return "resid_ksg"


FEATURE_KEYS = (
    "z_dim",
    "max_abs_corr_xz",
    "resid_kurtosis",
    "partial_r2",
    "quad_gain",
    "n",
    "spline_cv_gain",
    "linear_head_abs",
)


def run_seed(seed: int, specs: list[dict]) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for spec in specs:
        x, y, z = draw_window(rng, spec["regime"], spec["beta"], spec["n"])
        local_seed = int(seed * 10007 + spec["window"] * 17 + 3)
        estimates = estimate_all(x, y, z, local_seed)
        losses = cross_fitted_losses(x, y, z, local_seed + 101)
        feat = window_features(x, y, z, losses)
        head = linear_head_slope(x, y, z)
        rows.append(
            {
                "window": spec["window"],
                "regime": spec["regime"],
                "beta": spec["beta"],
                "n": spec["n"],
                "truth": spec["truth"],
                "estimates": estimates,
                "features": feat,
                "losses": losses,
                "head_choice": head_rule(feat),
                "switch_choice": resid_switch(feat),
                "cf_choice": cf_loss_rule(feat),
                "linear_head_abs": abs(head),
                "linear_head": head,
            }
        )
    return {"seed": seed, "windows": rows}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def _mae(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - truth)))


def _spearman(pred: np.ndarray, truth: np.ndarray) -> float:
    if np.std(pred) < 1e-12 or np.std(truth) < 1e-12:
        return 0.0
    val = spearmanr(pred, truth).correlation
    if val is None or np.isnan(val):
        return 0.0
    return float(val)


def paired_t(diff: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(diff, dtype=np.float64)
    mean = float(diff.mean())
    if len(diff) < 2:
        return mean, 0.0
    sd = float(diff.std(ddof=1))
    if sd < 1e-15:
        return mean, 0.0
    tstat = mean / (sd / np.sqrt(len(diff)))
    return mean, float(tstat)


def _feature_matrix(windows: list[dict]) -> np.ndarray:
    return np.array([[w["features"][k] for k in FEATURE_KEYS] for w in windows], dtype=np.float64)


def _best_estimator(window: dict) -> str:
    return min(ESTIMATORS, key=lambda name: abs(window["estimates"][name] - window["truth"]))


def fit_selector(train_runs: list[dict]) -> tuple[StandardScaler, LogisticRegression]:
    xs = []
    ys = []
    for run in train_runs:
        xs.append(_feature_matrix(run["windows"]))
        ys.extend(_best_estimator(w) for w in run["windows"])
    x = np.vstack(xs)
    scaler = StandardScaler()
    xz = scaler.fit_transform(x)
    clf = LogisticRegression(max_iter=400, solver="lbfgs")
    clf.fit(xz, np.array(ys))
    return scaler, clf


def predict_selector(scaler: StandardScaler, clf: LogisticRegression, windows: list[dict]) -> list[str]:
    xz = scaler.transform(_feature_matrix(windows))
    return [str(v) for v in clf.predict(xz)]


def method_predictions(run: dict, choice_key: str | None = None, choices: list[str] | None = None) -> np.ndarray:
    if choices is None:
        choices = [w[choice_key] for w in run["windows"]]
    return np.array([w["estimates"][name] for w, name in zip(run["windows"], choices)], dtype=np.float64)


def evaluate(runs: list[dict]) -> dict:
    truths = {run["seed"]: np.array([w["truth"] for w in run["windows"]], dtype=np.float64) for run in runs}
    per_seed = []

    # Transfer selector: train on the first six seeds, score the last six.
    train_runs = [run for run in runs if run["seed"] in TRAIN_SEEDS]
    transfer_runs = [run for run in runs if run["seed"] in TRANSFER_SEEDS]
    scaler, clf = fit_selector(train_runs)
    transfer_choice = {run["seed"]: predict_selector(scaler, clf, run["windows"]) for run in transfer_runs}

    # Leave-one-seed-out selector on the full evaluation panel.
    loso_choice = {}
    for held in runs:
        others = [run for run in runs if run["seed"] != held["seed"]]
        sc, model = fit_selector(others)
        loso_choice[held["seed"]] = predict_selector(sc, model, held["windows"])

    for run in runs:
        truth = truths[run["seed"]]
        row = {"seed": run["seed"]}
        for name in ESTIMATORS:
            pred = np.array([w["estimates"][name] for w in run["windows"]], dtype=np.float64)
            row[f"{name}_rmse"] = _rmse(pred, truth)
            row[f"{name}_mae"] = _mae(pred, truth)
            row[f"{name}_spearman"] = _spearman(pred, truth)
        for label, key in (("head", "head_choice"), ("switch", "switch_choice"), ("cf", "cf_choice")):
            pred = method_predictions(run, choice_key=key)
            row[f"{label}_rmse"] = _rmse(pred, truth)
            row[f"{label}_mae"] = _mae(pred, truth)
            row[f"{label}_spearman"] = _spearman(pred, truth)
        loso_pred = method_predictions(run, choices=loso_choice[run["seed"]])
        row["loso_rmse"] = _rmse(loso_pred, truth)
        row["loso_mae"] = _mae(loso_pred, truth)
        row["loso_spearman"] = _spearman(loso_pred, truth)
        oracle_names = [_best_estimator(w) for w in run["windows"]]
        oracle_pred = method_predictions(run, choices=oracle_names)
        row["oracle_rmse"] = _rmse(oracle_pred, truth)
        row["oracle_mae"] = _mae(oracle_pred, truth)
        row["oracle_spearman"] = _spearman(oracle_pred, truth)
        head = np.array([w["linear_head_abs"] for w in run["windows"]], dtype=np.float64)
        row["linear_head_spearman"] = _spearman(head, truth)
        row["head_match_oracle"] = float(np.mean([w["head_choice"] == oracle_names[i] for i, w in enumerate(run["windows"])]))
        row["cf_match_oracle"] = float(np.mean([w["cf_choice"] == oracle_names[i] for i, w in enumerate(run["windows"])]))
        row["loso_match_oracle"] = float(
            np.mean([loso_choice[run["seed"]][i] == oracle_names[i] for i in range(len(oracle_names))])
        )
        if run["seed"] in transfer_choice:
            tr_pred = method_predictions(run, choices=transfer_choice[run["seed"]])
            row["transfer_rmse"] = _rmse(tr_pred, truth)
            row["transfer_mae"] = _mae(tr_pred, truth)
            row["transfer_spearman"] = _spearman(tr_pred, truth)
            row["transfer_match_oracle"] = float(
                np.mean([transfer_choice[run["seed"]][i] == oracle_names[i] for i in range(len(oracle_names))])
            )
        per_seed.append(row)

    def collect(key: str, rows: list[dict] | None = None) -> np.ndarray:
        use = per_seed if rows is None else rows
        return np.array([row[key] for row in use], dtype=np.float64)

    summary: dict = {"seeds": [run["seed"] for run in runs], "per_seed": per_seed}
    methods = list(ESTIMATORS) + ["head", "switch", "cf", "loso", "oracle"]
    for name in methods:
        for metric in ("rmse", "mae", "spearman"):
            vals = collect(f"{name}_{metric}")
            summary[f"{name}_{metric}_mean"] = float(vals.mean())
            summary[f"{name}_{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    head_s = collect("linear_head_spearman")
    summary["linear_head_spearman_mean"] = float(head_s.mean())
    summary["linear_head_spearman_std"] = float(head_s.std(ddof=1)) if len(head_s) > 1 else 0.0

    best_single = min(ESTIMATORS, key=lambda name: summary[f"{name}_rmse_mean"])
    summary["best_single"] = best_single

    comparisons = {}
    for name in list(ESTIMATORS) + ["head", "switch", "cf", "loso", "oracle"]:
        if name == "resid_ksg":
            continue
        diff = collect(f"{name}_rmse") - collect("resid_ksg_rmse")
        mean, tstat = paired_t(diff)
        comparisons[f"{name}_minus_resid_ksg_rmse"] = {"mean": mean, "t": tstat}
        if name != best_single:
            diff_best = collect(f"{name}_rmse") - collect(f"{best_single}_rmse")
            mean_b, t_b = paired_t(diff_best)
            comparisons[f"{name}_minus_best_single_rmse"] = {"mean": mean_b, "t": t_b}
    summary["comparisons"] = comparisons

    transfer_rows = [row for row in per_seed if "transfer_rmse" in row]
    if transfer_rows:
        for metric in ("rmse", "mae", "spearman"):
            vals = collect(f"transfer_{metric}", transfer_rows)
            summary[f"transfer_{metric}_mean"] = float(vals.mean())
            summary[f"transfer_{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        for base in ("resid_ksg", best_single, "head", "switch", "cf"):
            diff = collect("transfer_rmse", transfer_rows) - collect(f"{base}_rmse", transfer_rows)
            mean, tstat = paired_t(diff)
            summary["comparisons"][f"transfer_minus_{base}_rmse"] = {"mean": mean, "t": tstat}
        summary["transfer_match_oracle_mean"] = float(collect("transfer_match_oracle", transfer_rows).mean())
        for base in ("resid_ksg", best_single):
            vals = collect(f"{base}_rmse", transfer_rows)
            summary[f"transfer_panel_{base}_rmse_mean"] = float(vals.mean())
            summary[f"transfer_panel_{base}_rmse_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    summary["head_match_oracle_mean"] = float(collect("head_match_oracle").mean())
    summary["cf_match_oracle_mean"] = float(collect("cf_match_oracle").mean())
    summary["loso_match_oracle_mean"] = float(collect("loso_match_oracle").mean())

    regime_table = {}
    for regime in sorted({w["regime"] for run in runs for w in run["windows"]}):
        regime_table[regime] = {}
        for name in ESTIMATORS:
            errs = []
            truths_r = []
            preds = []
            for run in runs:
                for w in run["windows"]:
                    if w["regime"] != regime:
                        continue
                    errs.append(abs(w["estimates"][name] - w["truth"]))
                    truths_r.append(w["truth"])
                    preds.append(w["estimates"][name])
            regime_table[regime][name] = {
                "mae": float(np.mean(errs)),
                "rmse": float(np.sqrt(np.mean(np.square(np.asarray(preds) - np.asarray(truths_r))))),
                "mean_estimate": float(np.mean(preds)),
                "mean_truth": float(np.mean(truths_r)),
            }
        winner = min(ESTIMATORS, key=lambda name: regime_table[regime][name]["mae"])
        regime_table[regime]["winner"] = winner
        regime_table[regime]["n_windows"] = int(sum(1 for w in runs[0]["windows"] if w["regime"] == regime))
        # Diagnostic hit rates for the misspecification switch.
        hits = []
        gains = []
        for run in runs:
            for w in run["windows"]:
                if w["regime"] != regime:
                    continue
                hits.append(1.0 if w["switch_choice"] == "spline_resid_ksg" else 0.0)
                gains.append(w["features"]["spline_cv_gain"])
        regime_table[regime]["spline_switch_rate"] = float(np.mean(hits))
        regime_table[regime]["mean_spline_cv_gain"] = float(np.mean(gains))
    summary["regimes"] = regime_table

    oracle_counts = {name: 0 for name in ESTIMATORS}
    total = 0
    for run in runs:
        for w in run["windows"]:
            oracle_counts[_best_estimator(w)] += 1
            total += 1
    summary["oracle_choice_rate"] = {name: oracle_counts[name] / total for name in ESTIMATORS}

    idea_table = {
        "gaussian": "gaussian_cmi",
        "gaussian_small": "gaussian_cmi",
        "nonlinear": "resid_ksg",
        "misspec": "spline_resid_ksg",
        "heavy": "gcmi",
        "collinear": "ridge_resid_ksg",
        "highdim": "neural_cmi",
    }
    regime_winner = {regime: table["winner"] for regime, table in regime_table.items()}
    for label, mapping in (("idea_table", idea_table), ("regime_winner", regime_winner)):
        rmses = []
        spears = []
        for run in runs:
            truth = np.array([w["truth"] for w in run["windows"]])
            pred = np.array([w["estimates"][mapping[w["regime"]]] for w in run["windows"]])
            rmses.append(_rmse(pred, truth))
            spears.append(_spearman(pred, truth))
        rmses = np.asarray(rmses, dtype=np.float64)
        spears = np.asarray(spears, dtype=np.float64)
        summary[f"{label}_rmse_mean"] = float(rmses.mean())
        summary[f"{label}_rmse_std"] = float(rmses.std(ddof=1)) if len(rmses) > 1 else 0.0
        summary[f"{label}_spearman_mean"] = float(spears.mean())
        summary[f"{label}_spearman_std"] = float(spears.std(ddof=1)) if len(spears) > 1 else 0.0
        for base in ("resid_ksg", best_single):
            diff = rmses - collect(f"{base}_rmse")
            mean, tstat = paired_t(diff)
            summary["comparisons"][f"{label}_minus_{base}_rmse"] = {"mean": mean, "t": tstat}
    summary["regime_winner_map"] = regime_winner
    summary["idea_table_map"] = idea_table
    return summary


def write_summary_md(path: Path, summary: dict, truth_check: dict, elapsed: float, n_seeds: int, n_windows: int) -> None:
    lines = []
    lines.append("# Idea 22 retest: heterogeneous local CMI estimators")
    lines.append("")
    lines.append(
        f"Seeds: {n_seeds} ({EVAL_SEEDS[0]}–{EVAL_SEEDS[-1]}). "
        f"Windows: {n_windows}. CPU seconds: {elapsed:.1f}."
    )
    lines.append("")
    lines.append("## Truth checks")
    lines.append("")
    for k, v in truth_check.items():
        lines.append(f"- {k}: {v:.6f}")
    lines.append("")
    lines.append("## Overall RMSE against known local CMI")
    lines.append("")
    lines.append("| method | RMSE | MAE | Spearman |")
    lines.append("|---|---:|---:|---:|")
    for name in list(ESTIMATORS) + ["head", "switch", "cf", "loso", "oracle"]:
        lines.append(
            f"| {name} | {summary[f'{name}_rmse_mean']:.4f} ± {summary[f'{name}_rmse_std']:.4f} | "
            f"{summary[f'{name}_mae_mean']:.4f} ± {summary[f'{name}_mae_std']:.4f} | "
            f"{summary[f'{name}_spearman_mean']:.3f} ± {summary[f'{name}_spearman_std']:.3f} |"
        )
    lines.append(
        f"| linear_head_abs | — | — | {summary['linear_head_spearman_mean']:.3f} ± {summary['linear_head_spearman_std']:.3f} |"
    )
    lines.append("")
    lines.append(f"Best single estimator by mean RMSE: `{summary['best_single']}`.")
    lines.append("")
    if "transfer_rmse_mean" in summary:
        lines.append(
            f"Transfer selector, trained on seeds {TRAIN_SEEDS[0]}–{TRAIN_SEEDS[-1]} "
            f"and scored on seeds {TRANSFER_SEEDS[0]}–{TRANSFER_SEEDS[-1]}: "
            f"RMSE {summary['transfer_rmse_mean']:.4f} ± {summary['transfer_rmse_std']:.4f}. "
            f"On the same held-out seeds, residual + KSG is "
            f"{summary['transfer_panel_resid_ksg_rmse_mean']:.4f} and the best single estimator is "
            f"{summary['transfer_panel_' + summary['best_single'] + '_rmse_mean']:.4f}."
        )
        lines.append("")
    lines.append(
        f"Idea-table switch with the true regime label: RMSE "
        f"{summary['idea_table_rmse_mean']:.4f} ± {summary['idea_table_rmse_std']:.4f}, "
        f"Spearman {summary['idea_table_spearman_mean']:.3f}."
    )
    lines.append(
        f"Regime-winner switch with the true regime label: RMSE "
        f"{summary['regime_winner_rmse_mean']:.4f} ± {summary['regime_winner_rmse_std']:.4f}, "
        f"Spearman {summary['regime_winner_spearman_mean']:.3f}."
    )
    lines.append(f"Regime winners: {summary['regime_winner_map']}.")
    lines.append("")
    lines.append("## Paired RMSE differences")
    lines.append("")
    for key, val in summary["comparisons"].items():
        lines.append(f"- {key}: {val['mean']:+.4f}, t = {val['t']:.2f}")
    lines.append("")
    lines.append("## Regime MAE")
    lines.append("")
    header = "| regime | n | " + " | ".join(ESTIMATORS) + " | winner | spline switch |"
    lines.append(header)
    lines.append("|---|---:|" + "|".join(["---:"] * len(ESTIMATORS)) + "|---|---:|")
    for regime, table in summary["regimes"].items():
        cells = " | ".join(f"{table[name]['mae']:.4f}" for name in ESTIMATORS)
        lines.append(
            f"| {regime} | {table['n_windows']} | {cells} | {table['winner']} | {table['spline_switch_rate']:.3f} |"
        )
    lines.append("")
    lines.append("## Oracle choice rate")
    lines.append("")
    for name, rate in summary["oracle_choice_rate"].items():
        lines.append(f"- {name}: {rate:.3f}")
    lines.append("")
    lines.append(
        f"Head rule matches the oracle on {summary['head_match_oracle_mean']:.3f} of windows. "
        f"Cross-fitted loss rule matches on {summary['cf_match_oracle_mean']:.3f}. "
        f"Leave-one-seed-out selector matches on {summary['loso_match_oracle_mean']:.3f}."
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=len(EVAL_SEEDS))
    args = parser.parse_args()
    seeds = EVAL_SEEDS[: args.seeds]

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    truth_check = validate_truth()
    if truth_check["gaussian_abs_diff"] > 0.01:
        raise RuntimeError(f"Gaussian truth check failed: {truth_check}")
    if truth_check["misspec_abs_diff"] > 0.02:
        raise RuntimeError(f"Misspec truth check failed: {truth_check}")

    specs = window_specs()
    runs = [run_seed(seed, specs) for seed in seeds]
    summary = evaluate(runs)
    elapsed = time.time() - t0
    summary["elapsed_sec"] = elapsed
    summary["truth_check"] = truth_check
    summary["n_windows"] = len(specs)
    summary["window_specs"] = specs

    payload = {"summary": summary, "runs": runs}
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_md(out_dir / "summary.md", summary, truth_check, elapsed, len(seeds), len(specs))
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"elapsed_sec={elapsed:.2f}")


if __name__ == "__main__":
    main()
