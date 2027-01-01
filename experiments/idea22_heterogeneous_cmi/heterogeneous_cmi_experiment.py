#!/usr/bin/env python3
"""Idea 22: which local CMI estimator is suitable under distributional heterogeneity?

Non-spatial design. Each local unit is one community. A community shares one
data-generating mechanism. There are no coordinates. Local CMI is I(X; Y | Z)
inside the community. The signed local linear head is the ridge slope of Y on
X after controlling Z.

Windows differ in distribution: linear Gaussian, nonlinear dependence,
heavy-tailed noise, strong collinearity, and a higher-dimensional conditioning
set. The current LCMI stage-1 estimator, linear residualization plus KSG, is
compared with Gaussian CMI, Gaussian-copula CMI, Frenzel-Pompe CMI, and
ridge-residual KSG. A selector may use only window diagnostics. Oracle
selection uses the known local CMI and is an upper bound.

This script does not vary window size and does not apply monotone marginal
transforms. Those questions were tested separately.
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
from sklearn.preprocessing import StandardScaler


KSG_K = 5
FP_K = 4
RIDGE_CURRENT = 1e-4
RIDGE_STRONG = 1.0
LOCAL_N = 80
N_WINDOWS = 24
SIGMA = 1.0
T_DF = 3.0

# Fixed before looking at evaluation seeds. The map follows the idea table:
# Gaussian / small local sample -> Gaussian CMI
# nonlinear continuous -> residual KSG
# heavy tails -> Gaussian-copula CMI
# strong collinearity -> ridge residual
# higher-dimensional conditioning -> Gaussian CMI, because a neural density
# is not retrained here and direct kNN CMI is the method that fails first.
RULE_KURTOSIS = 1.0
RULE_COLLINEAR = 0.75
RULE_QUAD_GAIN = 0.04
RULE_Z_DIM = 4

ESTIMATORS = (
    "resid_ksg",
    "gaussian_cmi",
    "gcmi",
    "fp_cmi",
    "ridge_resid_ksg",
)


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
    # Standardize predictors only, keep slope on the original x scale after undo.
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
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = _as_2d(z)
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
    """Frenzel-Pompe conditional mutual information, Chebyshev distance.

    Each coordinate is standardized, as in the CMIknn implementation of this
    estimator. Neighbor counts include the query point. The ball radius is
    shrunk just below the k-th neighbor distance so the count is strict.
    """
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


def estimate_all(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, float]:
    return {
        "resid_ksg": resid_ksg(x, y, z, RIDGE_CURRENT),
        "gaussian_cmi": gaussian_cmi(x, y, z),
        "gcmi": gcmi(x, y, z),
        "fp_cmi": fp_cmi(x, y, z),
        "ridge_resid_ksg": resid_ksg(x, y, z, RIDGE_STRONG),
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
    """I(X; Y | Z) for the linear Gaussian model used below."""
    # Var(X)=Var(Z)=1, Cov(X,Z)=rho
    cov_xy = beta + gamma * rho
    cov_zy = beta * rho + gamma
    var_y = beta**2 + gamma**2 + 2.0 * beta * gamma * rho + sigma**2
    return gaussian_partial_cmi(cov_xy / np.sqrt(var_y), rho, cov_zy / np.sqrt(var_y))


def student_t_entropy(df: float) -> float:
    # Entropy of a standard Student-t random variable, in nats.
    return float(
        0.5 * np.log(df)
        + gammaln(0.5 * df)
        - gammaln(0.5 * (df + 1.0))
        + 0.5 * (df + 1.0) * (digamma(0.5 * (df + 1.0)) - digamma(0.5 * df))
        + 0.5 * np.log(np.pi)
    )
    # The expression above is the usual closed form rewritten without the Beta
    # function: log(sqrt(df) * B(df/2, 1/2)) = 0.5 log(df) + gammaln(df/2)
    # + gammaln(1/2) - gammaln((df+1)/2), and gammaln(1/2)=0.5 log(pi).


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
    """Scale that turns a standard Student-t draw into unit variance."""
    if df <= 2:
        raise ValueError("unit-variance Student-t requires df > 2")
    return float(np.sqrt(df / (df - 2.0)))


def convolution_entropy_gaussian_signal(signal_sd: float, noise: str, sigma: float, df: float = T_DF) -> float:
    """Entropy of signal_sd * N(0,1) plus independent noise of scale sigma."""
    grid = np.linspace(-18.0, 18.0, 7201)
    # Density of the sum by integrating the noise density against the Gaussian signal.
    # Use a Gauss-Hermite style sample of the standard normal signal.
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    # hermegauss is for weight exp(-x^2/2), and sum(weights) = sqrt(2 pi).
    weights = weights / np.sqrt(2.0 * np.pi)
    dens = np.zeros_like(grid)
    t_scale = sigma / student_unit_scale(df)
    for node, w in zip(nodes, weights):
        loc = signal_sd * node
        if noise == "gaussian":
            dens += w * norm.pdf(grid, loc=loc, scale=sigma)
        elif noise == "student":
            # Unit-variance Student-t noise, matching the sampled windows.
            dens += w * t_dist.pdf((grid - loc) / t_scale, df=df) / t_scale
        else:
            raise ValueError(noise)
    return _entropy_from_density(grid, dens)


def quadratic_signal_entropy(beta: float, sigma: float = SIGMA) -> float:
    """Entropy of beta * (X^2 - 1) + sigma * N(0,1), X standard normal.

    The density is the Gaussian-Hermite mixture over X. The chi-square
    density of X^2 is singular at zero, so it is not interpolated onto a grid.
    """
    if beta <= 0:
        return float(0.5 * np.log(2.0 * np.pi * np.e * sigma**2))
    nodes, weights = np.polynomial.hermite_e.hermegauss(120)
    weights = weights / np.sqrt(2.0 * np.pi)
    # Support: X^2 is rarely above 36, and the Gaussian noise adds a few sigma.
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
    if regime == "gaussian":
        val = gaussian_linear_truth(beta, gamma=0.85, rho=0.35)
    elif regime == "collinear":
        val = gaussian_linear_truth(beta, gamma=0.85, rho=0.92)
    elif regime == "highdim":
        # X independent of a 6-column Z, linear Gaussian.
        r2 = beta**2 / (beta**2 + SIGMA**2)
        val = float(-0.5 * np.log(1.0 - r2))
    elif regime == "heavy":
        # X independent of Z. CMI = h(beta X + sigma T) - h(sigma T).
        h_joint = convolution_entropy_gaussian_signal(beta, "student", SIGMA, T_DF)
        # Unit-variance Student-t: h(sigma * T / sd) = log(sigma) + h(T) - log(sd).
        h_noise = np.log(SIGMA) + student_t_entropy(T_DF) - np.log(student_unit_scale(T_DF))
        val = float(max(0.0, h_joint - h_noise))
    elif regime == "nonlinear":
        h_joint = quadratic_signal_entropy(beta, SIGMA)
        h_noise = gaussian_entropy(SIGMA)
        val = float(max(0.0, h_joint - h_noise))
    else:
        raise ValueError(regime)
    _TRUTH_CACHE[key] = val
    return val


def validate_truth() -> dict[str, float]:
    """Sanity checks that known CMI matches the Gaussian closed form."""
    beta = 0.8
    closed = gaussian_linear_truth(beta, gamma=0.0, rho=0.0)
    numeric = convolution_entropy_gaussian_signal(beta, "gaussian", SIGMA) - gaussian_entropy(SIGMA)
    # Heavy-tail truth must sit below the Gaussian value with the same slope,
    # because Student-t noise carries more entropy than a unit-variance Gaussian.
    heavy = known_cmi("heavy", beta)
    nonlinear = known_cmi("nonlinear", 0.9)
    return {
        "gaussian_closed": closed,
        "gaussian_numeric": float(numeric),
        "gaussian_abs_diff": float(abs(closed - numeric)),
        "heavy_cmi_beta_0.8": heavy,
        "nonlinear_cmi_beta_0.9": nonlinear,
        "student_t_entropy_df3": student_t_entropy(3.0),
    }


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

def window_specs() -> list[dict]:
    """24 windows, mixed regimes, with weak and strong local CMI inside each regime."""
    plan = [
        ("gaussian", 0.25),
        ("nonlinear", 0.35),
        ("heavy", 0.30),
        ("collinear", 0.35),
        ("highdim", 0.30),
        ("gaussian", 0.45),
        ("nonlinear", 0.55),
        ("heavy", 0.55),
        ("collinear", 0.60),
        ("highdim", 0.55),
        ("gaussian", 0.70),
        ("nonlinear", 0.80),
        ("heavy", 0.80),
        ("collinear", 0.85),
        ("highdim", 0.85),
        ("gaussian", 0.95),
        ("nonlinear", 1.05),
        ("heavy", 1.10),
        ("collinear", 1.10),
        ("highdim", 1.15),
        ("gaussian", 1.20),
        ("nonlinear", 1.30),
        ("heavy", 1.40),
        ("collinear", 1.35),
    ]
    specs = []
    for i, (regime, beta) in enumerate(plan):
        specs.append(
            {
                "window": i,
                "regime": regime,
                "beta": float(beta),
                "truth": known_cmi(regime, beta),
            }
        )
    return specs


def draw_window(rng: np.random.Generator, regime: str, beta: float, n: int = LOCAL_N):
    if regime == "gaussian":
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
        # Student-t noise, rescaled to unit variance so the slope scale stays comparable.
        noise = rng.standard_t(T_DF, size=n) / np.sqrt(T_DF / (T_DF - 2.0))
        y = beta * x + 0.85 * z + SIGMA * noise
        return x, y, z
    if regime == "nonlinear":
        z = rng.normal(size=n)
        x = rng.normal(size=n)
        y = beta * (x**2 - 1.0) + 0.85 * z + SIGMA * rng.normal(size=n)
        return x, y, z
    raise ValueError(regime)


def window_features(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, float]:
    z2 = _as_2d(z)
    ry = ridge_residual(y, z2, RIDGE_CURRENT)
    rx = ridge_residual(x, z2, RIDGE_CURRENT)
    if ry is None:
        ry = np.zeros(len(y))
    if rx is None:
        rx = np.zeros(len(x))
    # Excess kurtosis of the linearly residualized response.
    m2 = np.mean((ry - ry.mean()) ** 2)
    m4 = np.mean((ry - ry.mean()) ** 4)
    kurt = float(m4 / max(m2**2, 1e-12) - 3.0)
    corr = []
    for c in range(z2.shape[1]):
        if z2[:, c].std() > 1e-12 and np.std(x) > 1e-12:
            corr.append(abs(float(np.corrcoef(x, z2[:, c])[0, 1])))
    max_corr = float(max(corr) if corr else 0.0)
    # Linear partial R^2 and quadratic gain, both from ordinary least squares.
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
    return {
        "z_dim": float(z2.shape[1]),
        "max_abs_corr_xz": max_corr,
        "resid_kurtosis": kurt,
        "partial_r2": float(max(0.0, r2_lin - r2(np.column_stack([ones, z2]), y))),
        "quad_gain": float(r2_quad - r2_lin),
        "n": float(len(y)),
    }


def rule_select(feat: dict[str, float]) -> str:
    if feat["z_dim"] >= RULE_Z_DIM:
        return "gaussian_cmi"
    if feat["max_abs_corr_xz"] >= RULE_COLLINEAR:
        return "ridge_resid_ksg"
    if feat["resid_kurtosis"] >= RULE_KURTOSIS:
        return "gcmi"
    if feat["quad_gain"] >= RULE_QUAD_GAIN:
        return "resid_ksg"
    return "gaussian_cmi"


FEATURE_KEYS = ("z_dim", "max_abs_corr_xz", "resid_kurtosis", "partial_r2", "quad_gain")


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def run_seed(seed: int, specs: list[dict]) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for spec in specs:
        x, y, z = draw_window(rng, spec["regime"], spec["beta"])
        estimates = estimate_all(x, y, z)
        feat = window_features(x, y, z)
        head = linear_head_slope(x, y, z)
        rows.append(
            {
                "window": spec["window"],
                "regime": spec["regime"],
                "beta": spec["beta"],
                "truth": spec["truth"],
                "estimates": estimates,
                "features": feat,
                "rule_choice": rule_select(feat),
                "linear_head_abs": abs(head),
                "linear_head": head,
            }
        )
    return {"seed": seed, "windows": rows}


def _rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def _mae(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - truth)))


def _spearman(pred: np.ndarray, truth: np.ndarray) -> float:
    if np.std(pred) < 1e-12 or np.std(truth) < 1e-12:
        return 0.0
    rho = spearmanr(pred, truth).correlation
    return float(0.0 if rho is None or np.isnan(rho) else rho)


def paired_t(diff: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    mean = float(diff.mean())
    if n < 2:
        return mean, float("nan")
    sd = float(diff.std(ddof=1))
    if sd < 1e-15:
        return mean, float("inf") if mean != 0 else 0.0
    tstat = mean / (sd / np.sqrt(n))
    return mean, float(tstat)


def feature_matrix(windows: list[dict]) -> np.ndarray:
    return np.array([[w["features"][k] for k in FEATURE_KEYS] for w in windows], dtype=np.float64)


def evaluate(runs: list[dict]) -> dict:
    seeds = [run["seed"] for run in runs]
    n_seeds = len(runs)
    # Leave-one-seed-out trained selector. Labels are the estimator with the
    # smallest absolute error against known local CMI on the training seeds.
    trained_choice = [[None] * N_WINDOWS for _ in runs]
    for hold in range(n_seeds):
        train_x = []
        train_y = []
        for j, run in enumerate(runs):
            if j == hold:
                continue
            for w in run["windows"]:
                train_x.append([w["features"][k] for k in FEATURE_KEYS])
                errors = {name: abs(w["estimates"][name] - w["truth"]) for name in ESTIMATORS}
                train_y.append(min(errors, key=errors.get))
        scaler = StandardScaler()
        x_train = scaler.fit_transform(np.asarray(train_x, dtype=np.float64))
        clf = LogisticRegression(max_iter=500, solver="lbfgs")
        clf.fit(x_train, np.asarray(train_y))
        x_hold = scaler.transform(feature_matrix(runs[hold]["windows"]))
        pred = clf.predict(x_hold)
        for i, name in enumerate(pred):
            trained_choice[hold][i] = str(name)

    per_seed = []
    for s, run in enumerate(runs):
        truth = np.array([w["truth"] for w in run["windows"]])
        row = {"seed": run["seed"]}
        for name in ESTIMATORS:
            pred = np.array([w["estimates"][name] for w in run["windows"]])
            row[f"{name}_rmse"] = _rmse(pred, truth)
            row[f"{name}_mae"] = _mae(pred, truth)
            row[f"{name}_spearman"] = _spearman(pred, truth)
        rule_pred = np.array(
            [w["estimates"][w["rule_choice"]] for w in run["windows"]]
        )
        trained_pred = np.array(
            [run["windows"][i]["estimates"][trained_choice[s][i]] for i in range(N_WINDOWS)]
        )
        oracle_pred = []
        oracle_names = []
        for w in run["windows"]:
            best = min(ESTIMATORS, key=lambda name: abs(w["estimates"][name] - w["truth"]))
            oracle_names.append(best)
            oracle_pred.append(w["estimates"][best])
        oracle_pred = np.asarray(oracle_pred, dtype=np.float64)
        head = np.array([w["linear_head_abs"] for w in run["windows"]])
        row["rule_rmse"] = _rmse(rule_pred, truth)
        row["rule_mae"] = _mae(rule_pred, truth)
        row["rule_spearman"] = _spearman(rule_pred, truth)
        row["trained_rmse"] = _rmse(trained_pred, truth)
        row["trained_mae"] = _mae(trained_pred, truth)
        row["trained_spearman"] = _spearman(trained_pred, truth)
        row["oracle_rmse"] = _rmse(oracle_pred, truth)
        row["oracle_mae"] = _mae(oracle_pred, truth)
        row["oracle_spearman"] = _spearman(oracle_pred, truth)
        row["linear_head_spearman"] = _spearman(head, truth)
        row["rule_match_oracle"] = float(
            np.mean([w["rule_choice"] == oracle_names[i] for i, w in enumerate(run["windows"])])
        )
        row["trained_match_oracle"] = float(
            np.mean([trained_choice[s][i] == oracle_names[i] for i in range(N_WINDOWS)])
        )
        per_seed.append(row)

    def collect(key: str) -> np.ndarray:
        return np.array([row[key] for row in per_seed], dtype=np.float64)

    summary = {"seeds": seeds, "per_seed": per_seed}
    methods = list(ESTIMATORS) + ["rule", "trained", "oracle"]
    for name in methods:
        for metric in ("rmse", "mae", "spearman"):
            vals = collect(f"{name}_{metric}")
            summary[f"{name}_{metric}_mean"] = float(vals.mean())
            summary[f"{name}_{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    head_s = collect("linear_head_spearman")
    summary["linear_head_spearman_mean"] = float(head_s.mean())
    summary["linear_head_spearman_std"] = float(head_s.std(ddof=1)) if len(head_s) > 1 else 0.0

    # Best single estimator by mean RMSE, chosen after seeing the runs.
    # The report treats this as a post-hoc baseline, not as a deployable rule.
    best_single = min(ESTIMATORS, key=lambda name: summary[f"{name}_rmse_mean"])
    summary["best_single"] = best_single

    comparisons = {}
    for name in ["gaussian_cmi", "gcmi", "fp_cmi", "ridge_resid_ksg", "rule", "trained", "oracle", best_single]:
        if name == "resid_ksg":
            continue
        diff = collect(f"{name}_rmse") - collect("resid_ksg_rmse")
        mean, tstat = paired_t(diff)
        comparisons[f"{name}_minus_resid_ksg_rmse"] = {"mean": mean, "t": tstat}
    for name in ["rule", "trained", "oracle"]:
        diff = collect(f"{name}_rmse") - collect(f"{best_single}_rmse")
        mean, tstat = paired_t(diff)
        comparisons[f"{name}_minus_best_single_rmse"] = {"mean": mean, "t": tstat}
    summary["comparisons"] = comparisons
    summary["rule_match_oracle_mean"] = float(collect("rule_match_oracle").mean())
    summary["trained_match_oracle_mean"] = float(collect("trained_match_oracle").mean())

    # Regime winners by mean absolute error, pooled across seeds.
    regime_table = {}
    for regime in sorted({w["regime"] for run in runs for w in run["windows"]}):
        regime_table[regime] = {}
        for name in ESTIMATORS:
            errs = []
            truths = []
            preds = []
            for run in runs:
                for w in run["windows"]:
                    if w["regime"] != regime:
                        continue
                    errs.append(abs(w["estimates"][name] - w["truth"]))
                    truths.append(w["truth"])
                    preds.append(w["estimates"][name])
            regime_table[regime][name] = {
                "mae": float(np.mean(errs)),
                "rmse": float(np.sqrt(np.mean(np.square(np.asarray(preds) - np.asarray(truths))))),
                "mean_estimate": float(np.mean(preds)),
                "mean_truth": float(np.mean(truths)),
            }
        winner = min(ESTIMATORS, key=lambda name: regime_table[regime][name]["mae"])
        regime_table[regime]["winner"] = winner
        regime_table[regime]["n_windows"] = int(
            sum(1 for w in runs[0]["windows"] if w["regime"] == regime)
        )
    summary["regimes"] = regime_table

    # How often each estimator is the oracle choice.
    oracle_counts = {name: 0 for name in ESTIMATORS}
    total = 0
    for run in runs:
        for w in run["windows"]:
            best = min(ESTIMATORS, key=lambda name: abs(w["estimates"][name] - w["truth"]))
            oracle_counts[best] += 1
            total += 1
    summary["oracle_choice_rate"] = {name: oracle_counts[name] / total for name in ESTIMATORS}

    # Diagnostics that use the true regime label. They are not deployable
    # selectors. idea_table follows the candidate map in the idea note.
    idea_table = {
        "gaussian": "gaussian_cmi",
        "nonlinear": "resid_ksg",
        "heavy": "gcmi",
        "collinear": "ridge_resid_ksg",
        "highdim": "gaussian_cmi",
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
        diff = rmses - collect("resid_ksg_rmse")
        mean, tstat = paired_t(diff)
        summary["comparisons"][f"{label}_minus_resid_ksg_rmse"] = {"mean": mean, "t": tstat}
    summary["regime_winner_map"] = regime_winner
    return summary


def write_summary_md(path: Path, summary: dict, truth_check: dict, elapsed: float, n_seeds: int) -> None:
    lines = []
    lines.append("# Idea 22 heterogeneous local CMI estimators")
    lines.append("")
    lines.append(f"Seeds: {n_seeds}. Windows: {N_WINDOWS}. Local n: {LOCAL_N}. CPU seconds: {elapsed:.1f}.")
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
    for name in list(ESTIMATORS) + ["rule", "trained", "oracle"]:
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
    header = "| regime | n | " + " | ".join(ESTIMATORS) + " | winner |"
    lines.append(header)
    lines.append("|---|---:|" + "|".join(["---:"] * len(ESTIMATORS)) + "|---|")
    for regime, table in summary["regimes"].items():
        cells = " | ".join(f"{table[name]['mae']:.4f}" for name in ESTIMATORS)
        lines.append(f"| {regime} | {table['n_windows']} | {cells} | {table['winner']} |")
    lines.append("")
    lines.append("## Oracle choice rate")
    lines.append("")
    for name, rate in summary["oracle_choice_rate"].items():
        lines.append(f"- {name}: {rate:.3f}")
    lines.append("")
    lines.append(
        f"Rule selector matches the oracle choice on {summary['rule_match_oracle_mean']:.3f} of windows. "
        f"Trained selector matches on {summary['trained_match_oracle_mean']:.3f}."
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=22)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    truth_check = validate_truth()
    if truth_check["gaussian_abs_diff"] > 0.01:
        raise RuntimeError(f"Gaussian truth check failed: {truth_check}")

    specs = window_specs()
    runs = [run_seed(args.seed0 + i, specs) for i in range(args.seeds)]
    summary = evaluate(runs)
    elapsed = time.time() - t0
    summary["elapsed_sec"] = elapsed
    summary["truth_check"] = truth_check
    summary["local_n"] = LOCAL_N
    summary["n_windows"] = N_WINDOWS
    summary["window_specs"] = specs

    payload = {"summary": summary, "runs": runs}
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_md(out_dir / "summary.md", summary, truth_check, elapsed, args.seeds)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"elapsed_sec={elapsed:.2f}")


if __name__ == "__main__":
    main()
