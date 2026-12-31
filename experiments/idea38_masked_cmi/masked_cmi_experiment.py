#!/usr/bin/env python3
"""Idea #38: masked conditional density learning for local CMI.

Non-spatial communities. Each community is a local window with a fixed
data-generating mechanism. Local CMI is I(X; Y | Z) inside that window.
No coordinates.

The masked estimator trains one Gaussian conditional density of Y that
sees X or a mask token, then reads local CMI as the held-out NLL gap.
Baselines are residual-plus-KSG, spline residual, a linear head, and a
held-out Gaussian NLL gap that does not use a mask.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import spearmanr, ttest_rel
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------


def ksg_mi(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    """KSG algorithm 1, matching the strict-count rule used by LCMI."""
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
    return max(
        0.0,
        float(digamma(k) + digamma(n) - np.mean(digamma(cx + 1) + digamma(cy + 1))),
    )


def ridge_resid(target: np.ndarray, regressors: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    z = np.asarray(regressors, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    zm = z - z.mean(axis=0, keepdims=True)
    zs = zm.std(axis=0, keepdims=True)
    zs[zs < 1e-8] = 1.0
    zn = zm / zs
    design = np.c_[np.ones(len(target)), zn]
    ts = target.std()
    if ts < 1e-10:
        return np.zeros_like(target)
    tn = (target - target.mean()) / ts
    xtx = design.T @ design
    pen = np.eye(design.shape[1])
    pen[0, 0] = 0.0
    beta = np.linalg.solve(xtx + lam * pen + 1e-12 * np.eye(design.shape[1]), design.T @ tn)
    resid = tn - design @ beta
    rs = resid.std()
    return resid / rs if rs > 1e-10 else resid


def spline_resid(target: np.ndarray, z: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    n_knots = 5 if len(target) >= 40 else 4
    spline = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    feats = spline.fit_transform(z)
    model = Ridge(alpha=1e-2, fit_intercept=True)
    model.fit(feats, target)
    resid = target - model.predict(feats)
    rs = resid.std()
    return resid / rs if rs > 1e-10 else resid


def linear_head_abs(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Unsigned local slope of Y on X after controlling Z. LCMI linear head."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    design = np.c_[np.ones(len(x)), x, z]
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(abs(beta[1]))


def gaussian_cmi_from_mse(mse_full: float, mse_mask: float) -> float:
    if mse_full <= 1e-12 or mse_mask <= 1e-12:
        return 0.0
    # Held-out Gaussian NLL gap with a shared residual-variance reading:
    # 0.5 * log(mse_mask / mse_full). Equals CMI only if both conditionals
    # are homoscedastic Gaussian and the means are correct.
    return float(0.5 * np.log(mse_mask / mse_full))


def heldout_ridge_gauss(x, y, z, folds: np.ndarray) -> float:
    """Simple baseline: cross-fit linear means, held-out Gaussian NLL gap."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    gaps = []
    for fold in (0, 1):
        tr = folds != fold
        te = folds == fold
        if tr.sum() < 8 or te.sum() < 4:
            continue
        full = Ridge(alpha=1e-3).fit(np.c_[x[tr], z[tr]], y[tr])
        mask = Ridge(alpha=1e-3).fit(z[tr], y[tr])
        mse_full = np.mean((y[te] - full.predict(np.c_[x[te], z[te]])) ** 2)
        mse_mask = np.mean((y[te] - mask.predict(z[te])) ** 2)
        gaps.append(gaussian_cmi_from_mse(mse_full, mse_mask))
    return float(np.mean(gaps)) if gaps else 0.0


def heldout_spline_gauss(x, y, z, folds: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    gaps = []
    for fold in (0, 1):
        tr = folds != fold
        te = folds == fold
        if tr.sum() < 12 or te.sum() < 4:
            continue
        n_knots = 4
        sp_full = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
        sp_mask = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
        f_tr = sp_full.fit_transform(np.c_[x[tr], z[tr]])
        m_tr = sp_mask.fit_transform(z[tr])
        full = Ridge(alpha=1e-2).fit(f_tr, y[tr])
        mask = Ridge(alpha=1e-2).fit(m_tr, y[tr])
        mse_full = np.mean((y[te] - full.predict(sp_full.transform(np.c_[x[te], z[te]]))) ** 2)
        mse_mask = np.mean((y[te] - mask.predict(sp_mask.transform(z[te]))) ** 2)
        gaps.append(gaussian_cmi_from_mse(mse_full, mse_mask))
    return float(np.mean(gaps)) if gaps else 0.0


# ---------------------------------------------------------------------------
# Masked conditional Gaussian density
# ---------------------------------------------------------------------------


def _as_2d(z):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    return z


def _mask_features(x, z, mask, community=None, n_communities=0, interact=False):
    """Observed features under a mask. Masked X is set to 0 and flagged."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    z = _as_2d(z)
    mask = np.asarray(mask, dtype=np.float64).reshape(-1)
    x_obs = x * (1.0 - mask)
    parts = [x_obs[:, None], z, mask[:, None]]
    if community is not None:
        oh = np.zeros((len(x), n_communities), dtype=np.float64)
        oh[np.arange(len(x)), np.asarray(community, dtype=int)] = 1.0
        parts.append(oh)
        if interact:
            # Locality enters as a community-specific slope, the non-spatial
            # analogue of a local linear head.
            parts.append(oh * x_obs[:, None])
            parts.append(oh * z[:, :1])
    return np.concatenate(parts, axis=1)


class SkipDensity:
    """Ridge mean plus a small MLP residual. Gaussian scale from train residuals."""

    def __init__(self, seed: int, hidden: int = 12, alpha: float = 0.15):
        self.seed = seed
        self.hidden = hidden
        self.alpha = alpha
        self.ridge = None
        self.scaler = None
        self.mlp = None
        self.shrink = 0.35

    def fit(self, feat, y):
        self.ridge = Ridge(alpha=1e-2).fit(feat, y)
        base = self.ridge.predict(feat)
        self.scaler = StandardScaler().fit(feat)
        self.mlp = MLPRegressor(
            hidden_layer_sizes=(self.hidden,),
            activation="tanh",
            solver="lbfgs",
            alpha=self.alpha,
            max_iter=250,
            random_state=self.seed,
        )
        self.mlp.fit(self.scaler.transform(feat), y - base)
        return self

    def predict(self, feat):
        base = self.ridge.predict(feat)
        corr = self.mlp.predict(self.scaler.transform(feat))
        return base + self.shrink * corr


def _nll_gap(y_te, pred_full, pred_mask, sig_full, sig_mask) -> float:
    nll_full = np.log(sig_full) + 0.5 * ((y_te - pred_full) / sig_full) ** 2
    nll_mask = np.log(sig_mask) + 0.5 * ((y_te - pred_mask) / sig_mask) ** 2
    return float(np.mean(nll_mask - nll_full))


def masked_local_cmi(x, y, z, folds, seed: int) -> float:
    """One masked density per window. CMI is the cross-fit held-out NLL gap."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = _as_2d(z)
    gaps = []
    for fold in (0, 1):
        tr = folds != fold
        te = folds == fold
        feat_tr = np.vstack(
            [
                _mask_features(x[tr], z[tr], np.zeros(tr.sum())),
                _mask_features(x[tr], z[tr], np.ones(tr.sum())),
            ]
        )
        y_tr = np.concatenate([y[tr], y[tr]])
        model = SkipDensity(seed=seed + 11 * fold).fit(feat_tr, y_tr)
        feat_full_tr = _mask_features(x[tr], z[tr], np.zeros(tr.sum()))
        feat_mask_tr = _mask_features(x[tr], z[tr], np.ones(tr.sum()))
        sig_full = max(float((y[tr] - model.predict(feat_full_tr)).std()), 1e-3)
        sig_mask = max(float((y[tr] - model.predict(feat_mask_tr)).std()), 1e-3)
        gaps.append(
            _nll_gap(
                y[te],
                model.predict(_mask_features(x[te], z[te], np.zeros(te.sum()))),
                model.predict(_mask_features(x[te], z[te], np.ones(te.sum()))),
                sig_full,
                sig_mask,
            )
        )
    return float(np.mean(gaps))


def pair_local_cmi(x, y, z, folds, seed: int) -> float:
    """Same skip density, trained as two separate models, without a mask bit."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    z = _as_2d(z)
    gaps = []
    for fold in (0, 1):
        tr = folds != fold
        te = folds == fold
        full = SkipDensity(seed=seed + 3 * fold).fit(np.c_[x[tr], z[tr]], y[tr])
        mask = SkipDensity(seed=seed + 5 * fold + 1).fit(z[tr], y[tr])
        sig_full = max(float((y[tr] - full.predict(np.c_[x[tr], z[tr]])).std()), 1e-3)
        sig_mask = max(float((y[tr] - mask.predict(z[tr])).std()), 1e-3)
        gaps.append(
            _nll_gap(
                y[te],
                full.predict(np.c_[x[te], z[te]]),
                mask.predict(z[te]),
                sig_full,
                sig_mask,
            )
        )
    return float(np.mean(gaps))


def _shared_design(windows, folds_list, n_communities, fold, mask_value, split):
    feats, ys, index = [], [], []
    for c, ((x, y, z), folds) in enumerate(zip(windows, folds_list)):
        idx = folds != fold if split == "train" else folds == fold
        comm = np.full(idx.sum(), c, dtype=int)
        feats.append(
            _mask_features(
                x[idx], z[idx], np.full(idx.sum(), mask_value), comm, n_communities, interact=True
            )
        )
        ys.append(np.asarray(y[idx], dtype=np.float64))
        index.append(c)
    return feats, ys, index


def masked_shared_cmi(windows, folds_list, n_communities: int, seed: int, neural: bool = True):
    """One masked density across windows, with community-specific slopes.

    neural=False keeps the same mask and the same community slopes, and drops
    the MLP residual. That is the simple shared density baseline.
    """
    scores = [[] for _ in range(n_communities)]
    for fold in (0, 1):
        feats, ys = [], []
        for mask_value in (0.0, 1.0):
            f, y, _ = _shared_design(windows, folds_list, n_communities, fold, mask_value, "train")
            feats.extend(f)
            ys.extend(y)
        feat = np.vstack(feats)
        y_tr_all = np.concatenate(ys)
        if neural:
            model = SkipDensity(seed=seed + fold, hidden=24, alpha=0.05).fit(feat, y_tr_all)
            predict = model.predict
        else:
            ridge = Ridge(alpha=1e-2).fit(feat, y_tr_all)
            predict = ridge.predict
        for c, ((x, y, z), folds) in enumerate(zip(windows, folds_list)):
            tr = folds != fold
            te = folds == fold
            comm_tr = np.full(tr.sum(), c, dtype=int)
            comm_te = np.full(te.sum(), c, dtype=int)
            full_tr = _mask_features(x[tr], z[tr], np.zeros(tr.sum()), comm_tr, n_communities, True)
            mask_tr = _mask_features(x[tr], z[tr], np.ones(tr.sum()), comm_tr, n_communities, True)
            sig_full = max(float((y[tr] - predict(full_tr)).std()), 1e-3)
            sig_mask = max(float((y[tr] - predict(mask_tr)).std()), 1e-3)
            full_te = _mask_features(x[te], z[te], np.zeros(te.sum()), comm_te, n_communities, True)
            mask_te = _mask_features(x[te], z[te], np.ones(te.sum()), comm_te, n_communities, True)
            scores[c].append(
                _nll_gap(y[te], predict(full_te), predict(mask_te), sig_full, sig_mask)
            )
    return np.array([float(np.mean(v)) for v in scores])


def mlp_resid_ksg(x, y, z, seed: int) -> float:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    scaler = StandardScaler().fit(z)
    zn = scaler.transform(z)
    rx = MLPRegressor(
        hidden_layer_sizes=(16,),
        activation="tanh",
        solver="lbfgs",
        max_iter=250,
        random_state=seed,
        alpha=0.05,
    )
    ry = MLPRegressor(
        hidden_layer_sizes=(16,),
        activation="tanh",
        solver="lbfgs",
        max_iter=250,
        random_state=seed + 1,
        alpha=0.05,
    )
    rx.fit(zn, x)
    ry.fit(zn, y)
    xr = x - rx.predict(zn)
    yr = y - ry.predict(zn)
    if xr.std() < 1e-8 or yr.std() < 1e-8:
        return 0.0
    return ksg_mi(xr / xr.std(), yr / yr.std(), k=5)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def true_gaussian_cmi(beta: float, sx: float = 1.0, sy: float = 1.0) -> float:
    # Given Z, residual X has sd sx, residual Y has sd sqrt(beta^2 sx^2 + sy^2),
    # correlation beta * sx / sqrt(...). I = -0.5 log(1 - rho^2).
    rho = (beta * sx) / np.sqrt(beta ** 2 * sx ** 2 + sy ** 2)
    rho = float(np.clip(rho, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - rho ** 2))


def make_windows(rng, setting: str, n_communities: int, local_n: int):
    betas = np.linspace(0.20, 1.45, n_communities)
    windows = []
    truth = []
    for c, beta in enumerate(betas):
        if setting == "linear":
            z = rng.normal(size=local_n)
            x = 0.85 * z + rng.normal(size=local_n)
            y = beta * x + 0.85 * z + rng.normal(size=local_n)
            truth.append(true_gaussian_cmi(beta))
        elif setting == "confound":
            z = rng.normal(size=local_n)
            x = 0.85 * z + rng.normal(size=local_n)
            # Confounder strength is not aligned with beta, so a leftover
            # Z^2 term can scramble the local-CMI ranking.
            # Strong enough, and not aligned with beta, that a leftover Z^2
            # term can scramble the linear-residual KSG ranking.
            conf = 1.50 + 2.00 * ((c * 5) % n_communities) / max(n_communities - 1, 1)
            y = beta * x + conf * (z ** 2 - 1.0) + 0.25 * z + rng.normal(size=local_n)
            truth.append(true_gaussian_cmi(beta))
        elif setting == "cubic":
            z = rng.normal(size=local_n)
            x = 0.85 * z + rng.normal(size=local_n)
            y = beta * (x ** 3) + 0.55 * z + rng.normal(size=local_n)
            truth.append(np.nan)  # filled by oracle
        else:
            raise ValueError(setting)
        windows.append((x, y, z))
    return windows, np.asarray(betas), np.asarray(truth, dtype=np.float64)


def oracle_cubic_cmi(betas: np.ndarray, n_oracle: int = 6000, seed: int = 0) -> np.ndarray:
    """Large-sample residual KSG after the known linear Z map. Ranking oracle."""
    out = []
    for i, beta in enumerate(betas):
        rng = np.random.default_rng(seed + 1000 + i)
        z = rng.normal(size=n_oracle)
        x = 0.85 * z + rng.normal(size=n_oracle)
        y = beta * (x ** 3) + 0.55 * z + rng.normal(size=n_oracle)
        # Residualize with the true linear coefficient is unavailable to the
        # estimator; the oracle may use a large-sample spline of Z.
        xr = spline_resid(x, z)
        yr = spline_resid(y, z)
        out.append(ksg_mi(xr, yr, k=8))
    return np.asarray(out, dtype=np.float64)


def score_window(x, y, z, folds, seed, setting):
    linear_r_x = ridge_resid(x, z)
    linear_r_y = ridge_resid(y, z)
    spline_r_x = spline_resid(x, z)
    spline_r_y = spline_resid(y, z)
    return {
        "linear_ksg": ksg_mi(linear_r_x, linear_r_y, k=5),
        "spline_ksg": ksg_mi(spline_r_x, spline_r_y, k=5),
        "mlp_resid_ksg": mlp_resid_ksg(x, y, z, seed),
        "linear_head": linear_head_abs(x, y, z),
        "linear_gauss_cf": heldout_ridge_gauss(x, y, z, folds),
        "spline_gauss_cf": heldout_spline_gauss(x, y, z, folds),
        "masked_local": masked_local_cmi(x, y, z, folds, seed),
        "pair_local": pair_local_cmi(x, y, z, folds, seed),
    }


def spearman(a, b) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    rho, _ = spearmanr(a, b)
    return float(rho) if np.isfinite(rho) else 0.0


def run(seeds: int, communities: int, local_n: int, out_dir: Path):
    settings = ["linear", "confound", "cubic"]
    methods = [
        "linear_ksg",
        "spline_ksg",
        "mlp_resid_ksg",
        "linear_head",
        "linear_gauss_cf",
        "spline_gauss_cf",
        "masked_local",
        "pair_local",
        "masked_shared",
        "shared_ridge",
    ]
    cubic_betas = np.linspace(0.20, 1.45, communities)
    cubic_truth = oracle_cubic_cmi(cubic_betas)
    # Oracle ranking should follow beta. Record it.
    records = []
    t0 = time.time()
    for seed in range(seeds):
        for setting in settings:
            rng = np.random.default_rng(10_000 + 100 * seed + settings.index(setting))
            windows, betas, truth = make_windows(rng, setting, communities, local_n)
            if setting == "cubic":
                truth = cubic_truth
            folds_list = []
            scores = {m: np.zeros(communities) for m in methods}
            for c, (x, y, z) in enumerate(windows):
                folds = np.zeros(local_n, dtype=int)
                folds[local_n // 2 :] = 1
                rng.shuffle(folds)
                folds_list.append(folds)
                local = score_window(x, y, z, folds, seed=seed * 100 + c, setting=setting)
                for m, v in local.items():
                    scores[m][c] = v
            scores["masked_shared"] = masked_shared_cmi(
                windows, folds_list, communities, seed=seed + 50, neural=True
            )
            scores["shared_ridge"] = masked_shared_cmi(
                windows, folds_list, communities, seed=seed + 50, neural=False
            )
            row = {
                "seed": seed,
                "setting": setting,
                "spearman": {m: spearman(scores[m], truth) for m in methods},
                "neg_frac": {
                    m: float(np.mean(scores[m] < 0))
                    for m in methods
                    if m.startswith("masked")
                    or m.startswith("pair")
                    or m.startswith("shared")
                    or m.endswith("gauss_cf")
                },
                "mean_score": {m: float(np.mean(scores[m])) for m in methods},
                "mean_truth": float(np.mean(truth)),
            }
            records.append(row)
            print(
                f"seed={seed} setting={setting} "
                + " ".join(f"{m}={row['spearman'][m]:.3f}" for m in methods),
                flush=True,
            )
    elapsed = time.time() - t0

    summary = {"seeds": seeds, "communities": communities, "local_n": local_n, "elapsed_s": elapsed}
    summary["cubic_oracle_spearman_vs_beta"] = spearman(cubic_truth, cubic_betas)
    summary["settings"] = {}
    for setting in settings:
        rows = [r for r in records if r["setting"] == setting]
        block = {}
        for m in methods:
            vals = np.array([r["spearman"][m] for r in rows])
            block[m] = {
                "spearman_mean": float(vals.mean()),
                "spearman_std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            }
        # Paired tests against linear residual + KSG and against the simple
        # spline residual + KSG baseline.
        for m in methods:
            if m == "linear_ksg":
                continue
            a = np.array([r["spearman"][m] for r in rows])
            b = np.array([r["spearman"]["linear_ksg"] for r in rows])
            diff = a - b
            if len(diff) > 1 and np.std(diff) > 0:
                tstat, pval = ttest_rel(a, b)
            else:
                tstat, pval = 0.0, 1.0
            block[m]["vs_linear_ksg_diff"] = float(diff.mean())
            block[m]["vs_linear_ksg_t"] = float(tstat)
            block[m]["vs_linear_ksg_p"] = float(pval)
            c = np.array([r["spearman"]["spline_ksg"] for r in rows])
            diff2 = a - c
            if len(diff2) > 1 and np.std(diff2) > 0:
                tstat2, pval2 = ttest_rel(a, c)
            else:
                tstat2, pval2 = 0.0, 1.0
            block[m]["vs_spline_ksg_diff"] = float(diff2.mean())
            block[m]["vs_spline_ksg_t"] = float(tstat2)
        # Masking vs two separate densities.
        a = np.array([r["spearman"]["masked_local"] for r in rows])
        b = np.array([r["spearman"]["pair_local"] for r in rows])
        diff = a - b
        if len(diff) > 1 and np.std(diff) > 0:
            tstat, pval = ttest_rel(a, b)
        else:
            tstat, pval = 0.0, 1.0
        block["masked_vs_pair"] = {
            "diff": float(diff.mean()),
            "t": float(tstat),
            "p": float(pval),
        }
        a = np.array([r["spearman"]["masked_shared"] for r in rows])
        b = np.array([r["spearman"]["masked_local"] for r in rows])
        diff = a - b
        if len(diff) > 1 and np.std(diff) > 0:
            tstat, pval = ttest_rel(a, b)
        else:
            tstat, pval = 0.0, 1.0
        block["shared_vs_local"] = {
            "diff": float(diff.mean()),
            "t": float(tstat),
            "p": float(pval),
        }
        block["neg_frac_mean"] = {
            m: float(np.mean([r["neg_frac"].get(m, 0.0) for r in rows]))
                    for m in [
                        "masked_local",
                        "pair_local",
                        "masked_shared",
                        "shared_ridge",
                        "linear_gauss_cf",
                        "spline_gauss_cf",
                    ]
        }
        summary["settings"][setting] = block

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runs.json").write_text(json.dumps({"records": records, "summary": summary}, indent=2))
    lines = [
        f"seeds={seeds} communities={communities} local_n={local_n} elapsed_s={elapsed:.1f}",
        f"cubic oracle Spearman vs beta: {summary['cubic_oracle_spearman_vs_beta']:.3f}",
        "",
    ]
    for setting in settings:
        lines.append(f"## {setting}")
        block = summary["settings"][setting]
        for m in methods:
            s = block[m]
            extra = ""
            if m != "linear_ksg":
                extra = (
                    f"  vs linear_ksg {s['vs_linear_ksg_diff']:+.3f} t={s['vs_linear_ksg_t']:.2f}"
                    f"  vs spline_ksg {s['vs_spline_ksg_diff']:+.3f} t={s['vs_spline_ksg_t']:.2f}"
                )
            lines.append(
                f"{m:18s} {s['spearman_mean']:.3f} ± {s['spearman_std']:.3f}{extra}"
            )
        mv = block["masked_vs_pair"]
        sv = block["shared_vs_local"]
        lines.append(f"masked_local - pair_local: {mv['diff']:+.3f} t={mv['t']:.2f}")
        lines.append(f"masked_shared - masked_local: {sv['diff']:+.3f} t={sv['t']:.2f}")
        lines.append("neg_frac: " + json.dumps(block["neg_frac_mean"]))
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out_dir}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--communities", type=int, default=16)
    p.add_argument("--local-n", type=int, default=80)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = p.parse_args()
    run(args.seeds, args.communities, args.local_n, args.out)


if __name__ == "__main__":
    main()
