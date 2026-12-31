#!/usr/bin/env python3
"""Idea 69: threshold-resolved local conditional dependence, non-spatial test.

Locality is kNN in a 2D context that is not a geographic coordinate.
The question is whether I(X; 1{Y > t} | Z), resolved over response
thresholds and contexts, recovers structure that a single local CMI or a
local linear head misses, and whether that recovery survives local
quantile regression and local logistic classification.

numpy only. CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


TAUS = np.array([0.10, 0.30, 0.50, 0.70, 0.90])
REGIMES = ("null", "mean", "upper", "lower")
N_REGIME = len(REGIMES)

# One-sided tail: Y slope on X is -c for the inactive side and grows on the
# active tail. c = E[max(eps, 0)] for standard normal, so the mean slope is 0.
TAIL_C = 1.0 / math.sqrt(2.0 * math.pi)
TAIL_GAMMA = 0.85
MEAN_SLOPE = 1.00
Z_SLOPE = 0.70
XZ_CORR = 0.60
# Bound the driver so the one-sided tail map stays strictly increasing in eps.
DRIVER_CLIP = 1.05


def norm_cdf(x: np.ndarray) -> np.ndarray:
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + np.asarray(erf(x / math.sqrt(2.0)), dtype=float))


def norm_ppf(p: np.ndarray) -> np.ndarray:
    """Acklam inverse normal CDF, absolute error far below Monte Carlo noise here."""
    p = np.asarray(p, dtype=float)
    a = np.array(
        [
            -3.969683028665376e01,
            2.209460984245205e02,
            -2.759285104469687e02,
            1.383577518672690e02,
            -3.066479806614716e01,
            2.506628277459239e00,
        ]
    )
    b = np.array(
        [
            -5.447609879822406e01,
            1.615858368580409e02,
            -1.556989798598866e02,
            6.680131188771972e01,
            -1.328068155288572e01,
        ]
    )
    c = np.array(
        [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e00,
            -2.549732539343734e00,
            4.374664141464968e00,
            2.938163982698783e00,
        ]
    )
    d = np.array(
        [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e00,
            3.754408661907416e00,
        ]
    )
    plow = 0.02425
    phigh = 1.0 - plow
    out = np.empty_like(p)
    lo = p < plow
    hi = p > phigh
    mid = ~(lo | hi)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        out[mid] = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p[lo]))
        out[lo] = (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p[hi]))
        out[hi] = -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    return out


def regime_of(c1: np.ndarray) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, N_REGIME + 1)
    idx = np.clip(np.digitize(c1, edges[1:-1], right=False), 0, N_REGIME - 1)
    return idx


def true_quantile_slope(regime: str, tau: float) -> float:
    """Population d Q_tau(Y | X, Z) / d X. Z enters only the intercept."""
    z = float(norm_ppf(np.array([tau]))[0])
    if regime == "null":
        return 0.0
    if regime == "mean":
        return MEAN_SLOPE
    if regime == "upper":
        # Y = Z_SLOPE*Z + eps + gamma*X*(max(eps, 0) - TAIL_C)
        return TAIL_GAMMA * ((z if z > 0.0 else 0.0) - TAIL_C)
    if regime == "lower":
        # mirror: active on the lower tail, mean slope still 0
        return TAIL_GAMMA * (((-z) if z < 0.0 else 0.0) - TAIL_C)
    raise ValueError(regime)


def true_profile(regime: str) -> np.ndarray:
    return np.array([abs(true_quantile_slope(regime, float(t))) for t in TAUS])


def simulate(rng: np.random.Generator, n: int, nonlinear: bool) -> dict:
    c1 = rng.uniform(0.0, 1.0, size=n)
    c2 = rng.uniform(0.0, 1.0, size=n)
    z = rng.normal(size=n)
    x = XZ_CORR * z + math.sqrt(1.0 - XZ_CORR**2) * rng.normal(size=n)
    x = np.clip(x, -2.4, 2.4)
    eps = rng.normal(size=n)
    regime = regime_of(c1)
    y = Z_SLOPE * z + eps
    mean_mask = regime == 1
    if nonlinear:
        # Symmetric tail driver. Linear heads in x miss it; methods see raw x.
        driver = np.clip(x * x - 1.0, -DRIVER_CLIP, DRIVER_CLIP)
        predictor = x
    else:
        # Bounded linear driver. Methods observe this same predictor.
        driver = np.clip(x, -DRIVER_CLIP, DRIVER_CLIP)
        predictor = driver
    y[mean_mask] = y[mean_mask] + MEAN_SLOPE * predictor[mean_mask]
    upper = regime == 2
    lower = regime == 3
    y[upper] = y[upper] + TAIL_GAMMA * driver[upper] * (np.maximum(eps[upper], 0.0) - TAIL_C)
    y[lower] = y[lower] + TAIL_GAMMA * driver[lower] * (np.maximum(-eps[lower], 0.0) - TAIL_C)
    return {"c1": c1, "c2": c2, "x": predictor, "z": z, "y": y, "eps": eps, "regime": regime}


def knn_indices(c1: np.ndarray, c2: np.ndarray, k: int) -> np.ndarray:
    pts = np.column_stack([c1, c2])
    # chunked to keep the distance matrix modest
    n = len(c1)
    out = np.empty((n, k), dtype=np.int32)
    step = 400
    for start in range(0, n, step):
        stop = min(n, start + step)
        d = np.sum((pts[start:stop, None, :] - pts[None, :, :]) ** 2, axis=2)
        part = np.argpartition(d, kth=k - 1, axis=1)[:, :k]
        out[start:stop] = part
    return out


def add_intercept(cols: list[np.ndarray]) -> np.ndarray:
    return np.column_stack([np.ones(len(cols[0]))] + cols)


def ols_beta(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta


def residualize(v: np.ndarray, z: np.ndarray) -> np.ndarray:
    design = add_intercept([z])
    return v - design @ ols_beta(design, v)


def quantile_beta(design: np.ndarray, y: np.ndarray, tau: float, n_iter: int = 30) -> np.ndarray:
    beta = ols_beta(design, y)
    eps = 1e-4
    for _ in range(n_iter):
        resid = y - design @ beta
        weight = np.where(resid >= 0.0, tau, 1.0 - tau) / np.maximum(np.abs(resid), eps)
        scale = np.sqrt(weight)
        beta_new = ols_beta(design * scale[:, None], y * scale)
        if np.max(np.abs(beta_new - beta)) < 1e-6:
            return beta_new
        beta = beta_new
    return beta


def logistic_beta(design: np.ndarray, y: np.ndarray, n_iter: int = 25, ridge: float = 1e-2) -> np.ndarray:
    beta = np.zeros(design.shape[1])
    eye = np.eye(design.shape[1])
    for _ in range(n_iter):
        eta = np.clip(design @ beta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1.0 - p), 1e-4, None)
        z = eta + (y - p) / w
        scale = np.sqrt(w)
        weighted = design * scale[:, None]
        beta_new = np.linalg.lstsq(
            weighted.T @ weighted + ridge * eye,
            weighted.T @ (scale * z),
            rcond=None,
        )[0]
        if np.max(np.abs(beta_new - beta)) < 1e-6:
            return beta_new
        beta = beta_new
    return beta


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def digamma(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    work = x.copy()
    while np.any(work < 6.0):
        mask = work < 6.0
        result[mask] -= 1.0 / work[mask]
        work = np.where(mask, work + 1.0, work)
    inv = 1.0 / work
    inv2 = inv * inv
    result += np.log(work) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
    return result


def standardize(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    if sd < 1e-8:
        return np.zeros_like(v)
    return (v - np.mean(v)) / sd


def ksg_mi(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    """KSG mutual information for two continuous scalars. Local CMI uses residualized inputs."""
    n = len(x)
    if n <= k + 2:
        return 0.0
    xs = standardize(x)
    ys = standardize(y)
    dx = np.abs(xs[:, None] - xs[None, :])
    dy = np.abs(ys[:, None] - ys[None, :])
    dist = np.maximum(dx, dy)
    np.fill_diagonal(dist, np.inf)
    knn_dist = np.partition(dist, kth=k - 1, axis=1)[:, k - 1]
    # Strict inequality matches the usual KSG neighbor count; subtract the point itself.
    nx = np.sum(dx < knn_dist[:, None], axis=1) - 1
    ny = np.sum(dy < knn_dist[:, None], axis=1) - 1
    nx = np.maximum(nx, 0)
    ny = np.maximum(ny, 0)
    mi = float(digamma(np.array([k]))[0] + digamma(np.array([n]))[0] - np.mean(digamma(nx + 1) + digamma(ny + 1)))
    return max(mi, 0.0)


def knn_label_entropy(features: np.ndarray, labels: np.ndarray, k: int, n_classes: int) -> float:
    """Cross-validated kNN estimate of H(label | features), in nats."""
    n = len(labels)
    if n <= k + 1:
        return 0.0
    feat = np.asarray(features, dtype=float)
    if feat.ndim == 1:
        feat = feat[:, None]
    scale = np.std(feat, axis=0)
    scale[scale < 1e-8] = 1.0
    feat = (feat - np.mean(feat, axis=0)) / scale
    delta = feat[:, None, :] - feat[None, :, :]
    dist = np.sum(delta * delta, axis=2)
    np.fill_diagonal(dist, np.inf)
    nn = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    neigh = labels[nn]
    loss = 0.0
    for c in range(n_classes):
        p = (np.sum(neigh == c, axis=1) + 0.5) / (k + 0.5 * n_classes)
        mask = labels == c
        if np.any(mask):
            loss -= float(np.sum(np.log(p[mask])))
    return loss / n


def knn_cmi_discrete(x: np.ndarray, z: np.ndarray, labels: np.ndarray, n_classes: int, k: int = 10) -> float:
    """I(X; label | Z) ≈ H(label | Z) − H(label | X, Z), both terms by local kNN."""
    if len(np.unique(labels)) < 2:
        return 0.0
    h_z = knn_label_entropy(z, labels, k, n_classes)
    h_xz = knn_label_entropy(np.column_stack([x, z]), labels, k, n_classes)
    return max(h_z - h_xz, 0.0)


def local_cmi_continuous(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    return ksg_mi(residualize(x, z), residualize(y, z), k=5)


def local_cmi_threshold(x: np.ndarray, y: np.ndarray, z: np.ndarray, threshold: float) -> float:
    binary = (y > threshold).astype(np.int32)
    return knn_cmi_discrete(x, z, binary, n_classes=2, k=10)


def chain_rule_mi(x: np.ndarray, y: np.ndarray, z: np.ndarray, thresholds: np.ndarray) -> float:
    bins = np.digitize(y, thresholds, right=False).astype(np.int32)
    return knn_cmi_discrete(x, z, bins, n_classes=len(thresholds) + 1, k=10)


def ols_abs_t(design: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    beta = ols_beta(design, y)
    resid = y - design @ beta
    dof = max(len(y) - design.shape[1], 1)
    sigma2 = float(np.sum(resid * resid) / dof)
    try:
        xtx_inv = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return abs(float(beta[1])), 0.0
    se = math.sqrt(max(sigma2 * float(xtx_inv[1, 1]), 0.0))
    slope = abs(float(beta[1]))
    tstat = slope / se if se > 1e-12 else 0.0
    return slope, tstat


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(bool)
    pos = scores[labels]
    neg = scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney with average ranks for ties
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return float((ranks[labels].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = rankdata(a)
    rb = rankdata(b)
    if np.std(ra) < 1e-12 or np.std(rb) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def rankdata(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=float)
    sorted_v = v[order]
    i = 0
    while i < len(v):
        j = i + 1
        while j < len(v) and sorted_v[j] == sorted_v[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def interior_mask(c1: np.ndarray, margin: float = 0.045) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, N_REGIME + 1)
    mask = np.ones(len(c1), dtype=bool)
    for e in edges[1:-1]:
        mask &= np.abs(c1 - e) >= margin
    # also drop the extreme outer edge so neighborhoods stay inside the square-ish band
    mask &= (c1 >= margin) & (c1 <= 1.0 - margin)
    return mask


def evaluation_index(regime: np.ndarray, interior: np.ndarray, per_regime: int, rng: np.random.Generator) -> np.ndarray:
    chosen = []
    for r in range(N_REGIME):
        rows = np.where(interior & (regime == r))[0]
        if len(rows) > per_regime:
            rows = rng.choice(rows, size=per_regime, replace=False)
        chosen.append(rows)
    return np.concatenate(chosen)


def evaluate_seed(seed: int, n: int, k: int, nonlinear: bool, per_regime: int) -> dict:
    rng = np.random.default_rng(seed)
    data = simulate(rng, n, nonlinear=nonlinear)
    nn = knn_indices(data["c1"], data["c2"], k)
    thresholds = np.quantile(data["y"], TAUS)
    interior = interior_mask(data["c1"])
    eval_rows = evaluation_index(data["regime"], interior, per_regime, rng)

    n_tau = len(TAUS)
    lin = np.empty(n)
    lin_t = np.empty(n)
    cmi = np.empty(n)
    thr = np.empty((n, n_tau))
    quant = np.empty((n, n_tau))
    clf = np.empty((n, n_tau))
    chain = np.empty(n)
    purity = np.empty(n)

    x = data["x"]
    z = data["z"]
    y = data["y"]
    regime = data["regime"]

    for i in eval_rows:
        idx = nn[i]
        xw, zw, yw = x[idx], z[idx], y[idx]
        design = add_intercept([xw, zw])
        lin[i], lin_t[i] = ols_abs_t(design, yw)
        cmi[i] = local_cmi_continuous(xw, yw, zw)
        chain[i] = chain_rule_mi(xw, yw, zw, thresholds)
        purity[i] = float(np.mean(regime[idx] == regime[i]))
        design_z = add_intercept([zw])
        for j, thr_y in enumerate(thresholds):
            binary = (yw > thr_y).astype(float)
            thr[i, j] = local_cmi_threshold(xw, yw, zw, float(thr_y))
            quant[i, j] = abs(float(quantile_beta(design, yw, float(TAUS[j]))[1]))
            if binary.min() == binary.max():
                clf[i, j] = 0.0
                continue
            beta_full = logistic_beta(design, binary)
            beta_z = logistic_beta(design_z, binary)
            p_full = 1.0 / (1.0 + np.exp(-np.clip(design @ beta_full, -20.0, 20.0)))
            p_z = 1.0 / (1.0 + np.exp(-np.clip(design_z @ beta_z, -20.0, 20.0)))
            clf[i, j] = max(log_loss(binary, p_z) - log_loss(binary, p_full), 0.0)

    use = np.zeros(n, dtype=bool)
    use[eval_rows] = True
    reg = regime[use]
    tail = (reg == 2) | (reg == 3)
    null = reg == 0
    mean = reg == 1
    detect = tail | null

    exceed = oracle_exceedance(nonlinear)

    def profile_spearman(profile: np.ndarray, target: str) -> float:
        vals = []
        for r, name in enumerate(REGIMES):
            if name not in ("upper", "lower"):
                continue
            truth = true_profile(name) if target == "slope" else exceed[name]
            rows = np.where(use & (regime == r))[0]
            for i in rows:
                vals.append(spearman(profile[i], truth))
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        return float(np.mean(vals)) if len(vals) else float("nan")

    def upper_lower_auroc(profile: np.ndarray) -> float:
        rows = np.where(use & ((regime == 2) | (regime == 3)))[0]
        # high-threshold score minus low-threshold score; upper tail should be larger
        contrast = profile[rows, -1] - profile[rows, 0]
        labels = regime[rows] == 2
        return auroc(contrast, labels)

    def detect_auroc(score: np.ndarray) -> float:
        rows = np.where(use & ((regime == 0) | (regime == 2) | (regime == 3)))[0]
        labels = regime[rows] != 0
        return auroc(score[rows], labels)

    def mean_vs_tail_auroc(score: np.ndarray) -> float:
        # Can the score tell a mean shift from a mean-neutral tail? 
        # Report AUROC of calling "mean" versus tail. A linear head should do this;
        # an unsigned single CMI should not, if both are dependent.
        rows = np.where(use & ((regime == 1) | (regime == 2) | (regime == 3)))[0]
        labels = regime[rows] == 1
        return auroc(score[rows], labels)

    # Flatness: mean regime should have a flatter threshold profile than tail regimes
    # if the method resolves where in the distribution the dependence sits.
    def profile_range(profile: np.ndarray, mask_regime: np.ndarray) -> float:
        rows = np.where(use & mask_regime)[0]
        if len(rows) == 0:
            return float("nan")
        # normalize each profile by its mean so the range is comparable
        block = profile[rows]
        denom = np.mean(block, axis=1) + 1e-8
        scaled = block / denom[:, None]
        return float(np.mean(np.max(scaled, axis=1) - np.min(scaled, axis=1)))

    out = {
        "seed": seed,
        "nonlinear": nonlinear,
        "n_evaluated": int(use.sum()),
        "n_interior": int(interior.sum()),
        "neighborhood_purity": float(np.mean(purity[use])),
        "mean_abs_linear": {
            name: float(np.mean(lin[use & (regime == r)])) for r, name in enumerate(REGIMES)
        },
        "mean_abs_linear_t": {
            name: float(np.mean(lin_t[use & (regime == r)])) for r, name in enumerate(REGIMES)
        },
        "mean_cmi": {
            name: float(np.mean(cmi[use & (regime == r)])) for r, name in enumerate(REGIMES)
        },
        "detect_tail_vs_null": {
            "linear": detect_auroc(lin_t),
            "single_cmi": detect_auroc(cmi),
            "threshold_cmi_max": detect_auroc(np.max(thr, axis=1)),
            "quantile_max": detect_auroc(np.max(quant, axis=1)),
            "classification_max": detect_auroc(np.max(clf, axis=1)),
            "chain_mi": detect_auroc(chain),
        },
        "mean_vs_tail": {
            "linear": mean_vs_tail_auroc(lin_t),
            "single_cmi": mean_vs_tail_auroc(cmi),
            "threshold_range": mean_vs_tail_auroc(
                -(np.max(thr, axis=1) - np.min(thr, axis=1))
            ),
        },
        "upper_vs_lower": {
            "threshold_cmi": upper_lower_auroc(thr),
            "quantile": upper_lower_auroc(quant),
            "classification": upper_lower_auroc(clf),
            "linear_signed_proxy": auroc(
                # linear head has no threshold axis; |slope| should not separate the tails
                lin_t[np.where(use & ((regime == 2) | (regime == 3)))[0]],
                regime[np.where(use & ((regime == 2) | (regime == 3)))[0]] == 2,
            ),
            "single_cmi": auroc(
                cmi[np.where(use & ((regime == 2) | (regime == 3)))[0]],
                regime[np.where(use & ((regime == 2) | (regime == 3)))[0]] == 2,
            ),
        },
        "tail_profile_spearman": {
            "threshold_cmi": profile_spearman(thr, "exceed"),
            "quantile": profile_spearman(quant, "slope"),
            "classification": profile_spearman(clf, "exceed"),
            "quantile_vs_exceedance": profile_spearman(quant, "exceed"),
        },
        "mean_profile": {
            name: {
                "threshold_cmi": np.mean(thr[use & (regime == r)], axis=0).tolist(),
                "quantile": np.mean(quant[use & (regime == r)], axis=0).tolist(),
                "classification": np.mean(clf[use & (regime == r)], axis=0).tolist(),
            }
            for r, name in enumerate(REGIMES)
        },
        "profile_range": {
            "threshold_mean_regime": profile_range(thr, regime == 1),
            "threshold_tail_regime": profile_range(thr, (regime == 2) | (regime == 3)),
            "quantile_mean_regime": profile_range(quant, regime == 1),
            "quantile_tail_regime": profile_range(quant, (regime == 2) | (regime == 3)),
            "classification_mean_regime": profile_range(clf, regime == 1),
            "classification_tail_regime": profile_range(clf, (regime == 2) | (regime == 3)),
        },
        "dpi_violation_rate": float(np.mean(np.max(thr[use], axis=1) > cmi[use] + 1e-6)),
        "mean_retained_ratio": float(
            np.mean(np.max(thr[use], axis=1) / np.maximum(cmi[use], 1e-6))
        ),
    }
    # silence unused-variable lint by referencing masks in a checksum the caller ignores
    out["_counts"] = {
        "null": int(null.sum()),
        "mean": int(mean.sum()),
        "tail": int(tail.sum()),
        "detect": int(detect.sum()),
    }
    return out


def paired_t(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
    t = mean / (sd / math.sqrt(n)) if sd > 0 else float("nan")
    return {"mean_diff": mean, "sd_diff": sd, "t": t, "n": n}


def summarize(rows: list[dict]) -> dict:
    def col(path: tuple[str, ...]) -> np.ndarray:
        vals = []
        for row in rows:
            cur = row
            for key in path:
                cur = cur[key]
            vals.append(cur)
        return np.asarray(vals, dtype=float)

    summary = {"n_seeds": len(rows), "seeds": [r["seed"] for r in rows]}
    metrics = {
        "neighborhood_purity": ("neighborhood_purity",),
        "spearman_threshold": ("tail_profile_spearman", "threshold_cmi"),
        "spearman_quantile": ("tail_profile_spearman", "quantile"),
        "spearman_classification": ("tail_profile_spearman", "classification"),
        "spearman_quantile_exceed": ("tail_profile_spearman", "quantile_vs_exceedance"),
        "ul_threshold": ("upper_vs_lower", "threshold_cmi"),
        "ul_quantile": ("upper_vs_lower", "quantile"),
        "ul_classification": ("upper_vs_lower", "classification"),
        "ul_linear": ("upper_vs_lower", "linear_signed_proxy"),
        "ul_single_cmi": ("upper_vs_lower", "single_cmi"),
        "detect_linear": ("detect_tail_vs_null", "linear"),
        "detect_single_cmi": ("detect_tail_vs_null", "single_cmi"),
        "detect_threshold": ("detect_tail_vs_null", "threshold_cmi_max"),
        "detect_quantile": ("detect_tail_vs_null", "quantile_max"),
        "detect_classification": ("detect_tail_vs_null", "classification_max"),
        "detect_chain": ("detect_tail_vs_null", "chain_mi"),
        "mean_vs_tail_linear": ("mean_vs_tail", "linear"),
        "mean_vs_tail_cmi": ("mean_vs_tail", "single_cmi"),
        "dpi_violation_rate": ("dpi_violation_rate",),
        "retained_ratio": ("mean_retained_ratio",),
    }
    for name, path in metrics.items():
        v = col(path)
        summary[name] = {
            "mean": float(np.mean(v)),
            "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        }
    # Aggregated profile: average the regime profile across evaluation points, then rank-correlate.
    # Per-point Spearman on five noisy ranks is reported too, but the aggregate is the stabler readout.
    from math import isfinite

    def aggregate_spearman(method: str, target: str, nonlinear: bool) -> np.ndarray:
        exceed = oracle_exceedance(nonlinear)
        vals = []
        for row in rows:
            cors = []
            for name in ("upper", "lower"):
                est = np.asarray(row["mean_profile"][name][method], dtype=float)
                truth = true_profile(name) if target == "slope" else exceed[name]
                cors.append(spearman(est, truth))
            cors = [c for c in cors if isfinite(c)]
            vals.append(float(np.mean(cors)) if cors else float("nan"))
        return np.asarray(vals, dtype=float)

    nonlinear = bool(rows[0]["nonlinear"])
    summary["aggregate_spearman_threshold"] = {
        "mean": float(np.mean(aggregate_spearman("threshold_cmi", "exceed", nonlinear))),
        "sd": float(np.std(aggregate_spearman("threshold_cmi", "exceed", nonlinear), ddof=1)),
    }
    summary["aggregate_spearman_classification"] = {
        "mean": float(np.mean(aggregate_spearman("classification", "exceed", nonlinear))),
        "sd": float(np.std(aggregate_spearman("classification", "exceed", nonlinear), ddof=1)),
    }
    summary["aggregate_spearman_quantile"] = {
        "mean": float(np.mean(aggregate_spearman("quantile", "slope", nonlinear))),
        "sd": float(np.std(aggregate_spearman("quantile", "slope", nonlinear), ddof=1)),
    }
    summary["aggregate_spearman_threshold_minus_classification"] = paired_t(
        aggregate_spearman("threshold_cmi", "exceed", nonlinear),
        aggregate_spearman("classification", "exceed", nonlinear),
    )
    summary["spearman_threshold_minus_quantile"] = paired_t(
        col(("tail_profile_spearman", "threshold_cmi")),
        col(("tail_profile_spearman", "quantile")),
    )
    summary["spearman_threshold_minus_classification"] = paired_t(
        col(("tail_profile_spearman", "threshold_cmi")),
        col(("tail_profile_spearman", "classification")),
    )
    summary["ul_threshold_minus_quantile"] = paired_t(
        col(("upper_vs_lower", "threshold_cmi")),
        col(("upper_vs_lower", "quantile")),
    )
    summary["ul_threshold_minus_classification"] = paired_t(
        col(("upper_vs_lower", "threshold_cmi")),
        col(("upper_vs_lower", "classification")),
    )
    summary["detect_threshold_minus_single_cmi"] = paired_t(
        col(("detect_tail_vs_null", "threshold_cmi_max")),
        col(("detect_tail_vs_null", "single_cmi")),
    )
    for name in REGIMES:
        lin = np.array([r["mean_abs_linear"][name] for r in rows])
        cmi = np.array([r["mean_cmi"][name] for r in rows])
        summary[f"abs_linear_{name}"] = {"mean": float(lin.mean()), "sd": float(lin.std(ddof=1))}
        summary[f"cmi_{name}"] = {"mean": float(cmi.mean()), "sd": float(cmi.std(ddof=1))}
    return summary


def oracle_exceedance(nonlinear: bool, seed: int = 123) -> dict:
    """Absolute high-minus-low exceedance gap at the marginal thresholds, Z fixed at 0."""
    rng = np.random.default_rng(seed)
    n = 60000
    raw = rng.normal(size=n)
    eps = rng.normal(size=n)
    if nonlinear:
        driver = np.clip(raw * raw - 1.0, -DRIVER_CLIP, DRIVER_CLIP)
        hi = driver >= np.quantile(driver, 0.75)
        lo = driver <= np.quantile(driver, 0.25)
    else:
        driver = np.clip(raw, -DRIVER_CLIP, DRIVER_CLIP)
        hi = driver >= np.quantile(driver, 0.75)
        lo = driver <= np.quantile(driver, 0.25)
    responses = {
        "null": eps.copy(),
        "mean": eps + MEAN_SLOPE * driver,
        "upper": eps + TAIL_GAMMA * driver * (np.maximum(eps, 0.0) - TAIL_C),
        "lower": eps + TAIL_GAMMA * driver * (np.maximum(-eps, 0.0) - TAIL_C),
    }
    out = {}
    for name, y in responses.items():
        cuts = np.quantile(y, TAUS)
        gaps = [abs(float(np.mean(y[hi] > t) - np.mean(y[lo] > t))) for t in cuts]
        out[name] = np.asarray(gaps, dtype=float)
    return out


def oracle_check(seed: int = 0) -> dict:
    """Population slopes and a large-sample check that tail mean slopes are near 0."""
    rng = np.random.default_rng(seed)
    n = 80000
    x = np.clip(rng.normal(size=n), -DRIVER_CLIP, DRIVER_CLIP)
    eps = rng.normal(size=n)
    out = {"true_profiles": {name: true_profile(name).tolist() for name in REGIMES}}
    out["min_slope_factor"] = float(1.0 - TAIL_GAMMA * DRIVER_CLIP)
    y_upper = eps + TAIL_GAMMA * x * (np.maximum(eps, 0.0) - TAIL_C)
    y_lower = eps + TAIL_GAMMA * x * (np.maximum(-eps, 0.0) - TAIL_C)
    y_mean = eps + MEAN_SLOPE * x
    for name, y in ("upper", y_upper), ("lower", y_lower), ("mean", y_mean):
        design = add_intercept([x])
        slope = float(ols_beta(design, y)[1])
        q_slopes = []
        for tau in TAUS:
            q_slopes.append(float(quantile_beta(design, y, float(tau), n_iter=40)[1]))
        out[name] = {"ols_slope": slope, "quantile_slopes": q_slopes}
    return out


def write_summary_md(path: Path, payload: dict) -> None:
    lines = ["# Idea 69 threshold-resolved local dependence", ""]
    for arm in ("monotone", "nonlinear"):
        if arm not in payload:
            continue
        s = payload[arm]["summary"]
        lines.append(f"## {arm}")
        lines.append("")
        lines.append(f"seeds: {s['n_seeds']}")
        lines.append(
            f"tail profile Spearman: threshold {s['spearman_threshold']['mean']:.3f} ± {s['spearman_threshold']['sd']:.3f}, "
            f"quantile {s['spearman_quantile']['mean']:.3f} ± {s['spearman_quantile']['sd']:.3f}, "
            f"classification {s['spearman_classification']['mean']:.3f} ± {s['spearman_classification']['sd']:.3f}"
        )
        d = s["spearman_threshold_minus_quantile"]
        lines.append(
            f"threshold − quantile Spearman: {d['mean_diff']:.3f}, t = {d['t']:.2f}"
        )
        d = s["ul_threshold_minus_quantile"]
        lines.append(
            f"upper-vs-lower AUROC: threshold {s['ul_threshold']['mean']:.3f}, "
            f"quantile {s['ul_quantile']['mean']:.3f}, "
            f"classification {s['ul_classification']['mean']:.3f}, "
            f"single CMI {s['ul_single_cmi']['mean']:.3f}, "
            f"linear {s['ul_linear']['mean']:.3f}"
        )
        lines.append(
            f"threshold − quantile upper-vs-lower AUROC: {d['mean_diff']:.3f}, t = {d['t']:.2f}"
        )
        lines.append(
            f"tail-vs-null AUROC: linear {s['detect_linear']['mean']:.3f}, "
            f"single CMI {s['detect_single_cmi']['mean']:.3f}, "
            f"threshold max {s['detect_threshold']['mean']:.3f}, "
            f"quantile max {s['detect_quantile']['mean']:.3f}, "
            f"classification max {s['detect_classification']['mean']:.3f}"
        )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--n", type=int, default=2800)
    parser.add_argument("--k", type=int, default=180)
    parser.add_argument("--seed0", type=int, default=6900)
    parser.add_argument("--per-regime", type=int, default=180)
    parser.add_argument("--skip-nonlinear", action="store_true")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    oracle = oracle_check()
    payload = {"oracle": oracle, "config": vars(args), "taus": TAUS.tolist()}

    for arm, nonlinear in (("monotone", False), ("nonlinear", True)):
        if nonlinear and args.skip_nonlinear:
            continue
        rows = []
        for s in range(args.seeds):
            seed = args.seed0 + s
            row = evaluate_seed(seed, args.n, args.k, nonlinear=nonlinear, per_regime=args.per_regime)
            rows.append(row)
            print(
                f"{arm} seed {seed}: spearman thr={row['tail_profile_spearman']['threshold_cmi']:.3f} "
                f"q={row['tail_profile_spearman']['quantile']:.3f} "
                f"clf={row['tail_profile_spearman']['classification']:.3f} "
                f"ul thr={row['upper_vs_lower']['threshold_cmi']:.3f} "
                f"q={row['upper_vs_lower']['quantile']:.3f}",
                flush=True,
            )
        payload[arm] = {"runs": rows, "summary": summarize(rows)}

    payload["seconds"] = time.perf_counter() - t0
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2))
    write_summary_md(out_dir / "summary.md", payload)
    print(f"wrote {out_dir} in {payload['seconds']:.1f}s")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
