#!/usr/bin/env python3
"""Idea #90: can spatially varying interactions be identified?

The claim under test is not the dual-graph architecture. It is the
statistical estimand that architecture would have to recover:

    y = a(s) + sum_j b_j(s) x_j + g(s) x_0 x_1 + e

A local interaction surface g(s) is useful only if it is separable from
(i) spatially varying main effects, (ii) omitted nonlinear main effects,
and (iii) spatially varying measurement error.

This script attacks identifiability first. Predictive comparisons against
a local main-effects model and a global interaction model are run only
when the clean interaction surface is recoverable.

CPU only. Default: 8 seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t as student_t


WINDOWS = (60, 120, 200, 320)
RECOVERY_R = 0.70
RECOVERY_SIGN = 0.80


def _standardize(X):
    X = np.asarray(X, dtype=np.float64)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - X.mean(axis=0)) / sd


def smooth_features(coords, rng, p, passes=4, k=36):
    """Spatially smooth covariates, then restore unit marginal variance."""
    X = rng.normal(size=(len(coords), p))
    tree = cKDTree(coords)
    _, idx = tree.query(coords, k=k)
    for _ in range(passes):
        X = X[idx].mean(axis=1)
    return _standardize(X)


def iid_features(rng, n, p):
    return rng.normal(size=(n, p))


def gamma_surface(coords, amplitude=1.5):
    """Sign-changing interaction: positive on the right, negative on the left."""
    return amplitude * (2.0 * coords[:, 0] - 1.0)


def beta1_surface(coords, amplitude=1.5):
    return amplitude * (2.0 * coords[:, 0] - 1.0)


def make_dataset(kind, seed, n=2400, p=4, noise=0.55):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1.0, size=(n, 2))
    beta = np.array([1.0, 0.7, -0.45, 0.30], dtype=np.float64)

    if kind == "smooth_strong":
        X_true = smooth_features(coords, rng, p, passes=8, k=60)
    elif kind in ("smooth", "smooth_null"):
        X_true = smooth_features(coords, rng, p)
    elif kind == "nonlinear_corr":
        X_true = iid_features(rng, n, p)
        # Correlate the interaction partner with the curved predictor.
        X_true[:, 1] = 0.75 * X_true[:, 0] + math.sqrt(1.0 - 0.75**2) * X_true[:, 1]
        X_true = _standardize(X_true)
    else:
        X_true = iid_features(rng, n, p)

    g = np.zeros(n)
    b1 = np.full(n, beta[0])
    curve = np.zeros(n)
    sigma_u = np.zeros(n)

    if kind == "clean":
        g = gamma_surface(coords)
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
            + g * X_true[:, 0] * X_true[:, 1]
        )
    elif kind == "main_only":
        b1 = beta1_surface(coords)
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
        )
    elif kind in ("smooth", "smooth_strong"):
        g = gamma_surface(coords)
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
            + g * X_true[:, 0] * X_true[:, 1]
        )
    elif kind == "smooth_null":
        b1 = beta1_surface(coords)
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
        )
    elif kind == "meas_const":
        g = np.full(n, 1.4)
        sigma_u = 0.20 + 0.90 * coords[:, 0]
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
            + g * X_true[:, 0] * X_true[:, 1]
        )
    elif kind == "meas_null":
        sigma_u = 0.20 + 0.90 * coords[:, 0]
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
        )
    elif kind == "meas_vary":
        # Interaction varies east-west; measurement error varies north-south.
        # The two surfaces are then separable in principle.
        g = gamma_surface(coords)
        sigma_u = 0.20 + 0.90 * coords[:, 1]
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
            + g * X_true[:, 0] * X_true[:, 1]
        )
    elif kind == "meas_confounded":
        # Same geography drives both the interaction and the error variance.
        # A single noisy observation cannot tell the two surfaces apart.
        g = gamma_surface(coords)
        sigma_u = 0.20 + 0.90 * coords[:, 0]
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
            + g * X_true[:, 0] * X_true[:, 1]
        )
    elif kind == "nonlinear_corr":
        # Spatially varying curvature, no interaction. A linear-interaction
        # fit can absorb x0^2 into x0*x1 once the two features are correlated.
        curve = 1.3 * (2.0 * coords[:, 0] - 1.0)
        y_signal = (
            0.4 * X_true[:, 0]
            + 0.4 * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
            + curve * X_true[:, 0] ** 2
        )
    elif kind == "const_inter":
        g = np.full(n, 1.4)
        y_signal = (
            b1 * X_true[:, 0]
            + beta[1] * X_true[:, 1]
            + beta[2] * X_true[:, 2]
            + beta[3] * X_true[:, 3]
            + g * X_true[:, 0] * X_true[:, 1]
        )
    else:
        raise ValueError(kind)

    y = y_signal + rng.normal(scale=noise, size=n)
    if np.any(sigma_u > 0):
        X_obs = X_true + sigma_u[:, None] * rng.normal(size=X_true.shape)
    else:
        X_obs = X_true.copy()

    return {
        "coords": coords,
        "X_true": X_true,
        "X": X_obs,
        "y": y,
        "gamma": g,
        "beta1": b1,
        "curve": curve,
        "sigma_u": sigma_u,
        "kind": kind,
    }


def pair_columns(p):
    return [(i, j) for i in range(p) for j in range(i + 1, p)]


def design_matrix(X, mode):
    n, p = X.shape
    cols = [np.ones(n), *[X[:, j] for j in range(p)]]
    if mode == "quad":
        cols.extend(X[:, j] ** 2 for j in range(p))
    elif mode == "inter":
        for i, j in pair_columns(p):
            cols.append(X[:, i] * X[:, j])
    elif mode == "oracle":
        cols.append(X[:, 0] * X[:, 1])
    elif mode == "quad_oracle":
        cols.extend(X[:, j] ** 2 for j in range(p))
        cols.append(X[:, 0] * X[:, 1])
    elif mode != "main":
        raise ValueError(mode)
    return np.column_stack(cols)


def interaction_index(mode, p):
    """Column of the x0*x1 coefficient."""
    if mode == "oracle":
        return 1 + p
    if mode == "inter":
        # pairs start after the intercept and p main effects; (0, 1) is first
        return 1 + p
    if mode == "quad_oracle":
        # intercept, mains, squares, then the product
        return 1 + p + p
    return None


def local_fit(query_xy, ref_xy, ref_X, ref_y, k, mode, ridge=1e-6):
    tree = cKDTree(ref_xy)
    kk = min(int(k), len(ref_xy))
    _, idx = tree.query(query_xy, k=kk)
    if idx.ndim == 1:
        idx = idx[:, None]
    nq = len(query_xy)
    p = ref_X.shape[1]
    q = design_matrix(ref_X[:1], mode).shape[1]
    coef = np.empty((nq, q))
    cond = np.empty(nq)
    local_prod_sd = np.empty(nq)
    for i in range(nq):
        Z = design_matrix(ref_X[idx[i]], mode)
        # Tiny ridge only for numerical stability; it does not repair
        # a locally unidentified interaction.
        gram = Z.T @ Z
        gram.flat[:: q + 1] += ridge
        try:
            coef[i] = np.linalg.solve(gram, Z.T @ ref_y[idx[i]])
        except np.linalg.LinAlgError:
            coef[i] = np.linalg.lstsq(Z, ref_y[idx[i]], rcond=None)[0]
        # Condition number of the unpenalized local design, columns scaled.
        scale = np.linalg.norm(Z, axis=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
        s = np.linalg.svd(Z / scale, compute_uv=False)
        cond[i] = float(s[0] / max(s[-1], 1e-15))
        prod = ref_X[idx[i], 0] * ref_X[idx[i], 1]
        local_prod_sd[i] = float(prod.std())
    return coef, cond, local_prod_sd


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return pearson(ra, rb)


def partial_corr(a, b, c):
    """corr(a, b | c) via residual regression."""
    c = np.asarray(c, dtype=np.float64)
    Z = np.column_stack([np.ones(len(c)), c])
    ra = a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
    rb = b - Z @ np.linalg.lstsq(Z, b, rcond=None)[0]
    return pearson(ra, rb)


def sign_accuracy(est, truth, thresh=0.45):
    mask = np.abs(truth) > thresh
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.sign(est[mask]) == np.sign(truth[mask])))


def recovery_metrics(data, k, mode="oracle"):
    coef, cond, prod_sd = local_fit(
        data["coords"], data["coords"], data["X"], data["y"], k, mode
    )
    ghat = coef[:, interaction_index(mode, data["X"].shape[1])]
    truth = data["gamma"]
    out = {
        "k": k,
        "mode": mode,
        "pearson": pearson(ghat, truth) if truth.std() > 1e-12 else None,
        "spearman": spearman(ghat, truth) if truth.std() > 1e-12 else None,
        "rmse": float(np.sqrt(np.mean((ghat - truth) ** 2))),
        "bias": float(np.mean(ghat - truth)),
        "sd_ghat": float(ghat.std()),
        "mean_ghat": float(ghat.mean()),
        "sign_acc": sign_accuracy(ghat, truth),
        "median_cond": float(np.median(cond)),
        "p90_cond": float(np.quantile(cond, 0.90)),
        "median_prod_sd": float(np.median(prod_sd)),
        "corr_ghat_beta1": pearson(ghat, data["beta1"]),
        "corr_ghat_curve": pearson(ghat, data["curve"]),
        "corr_ghat_sigma": pearson(ghat, data["sigma_u"]),
        "corr_ghat_coord": pearson(ghat, data["coords"][:, 0]),
    }
    if truth.std() > 1e-12 and data["sigma_u"].std() > 1e-12:
        out["partial_gamma_given_sigma"] = partial_corr(ghat, truth, data["sigma_u"])
        out["partial_sigma_given_gamma"] = partial_corr(ghat, data["sigma_u"], truth)
    else:
        out["partial_gamma_given_sigma"] = None
        out["partial_sigma_given_gamma"] = None
    # False spatial structure: correlation of the estimated surface with the
    # coordinate that drives the confound, when the true interaction is flat.
    return out, ghat


def split_indices(n, seed):
    rng = np.random.default_rng(10_000 + seed)
    perm = rng.permutation(n)
    n_train = int(0.50 * n)
    n_val = int(0.20 * n)
    train = perm[:n_train]
    val = perm[n_train : n_train + n_val]
    test = perm[n_train + n_val :]
    return train, val, test


def global_predict(X_train, y_train, X_query, mode):
    Z = design_matrix(X_train, mode)
    coef = np.linalg.lstsq(Z, y_train, rcond=None)[0]
    return design_matrix(X_query, mode) @ coef


def local_predict(data, train, query, k, mode):
    coef, _, _ = local_fit(
        data["coords"][query],
        data["coords"][train],
        data["X"][train],
        data["y"][train],
        k,
        mode,
    )
    Zq = design_matrix(data["X"][query], mode)
    return np.sum(Zq * coef, axis=1)


def mse(yhat, y):
    return float(np.mean((yhat - y) ** 2))


def select_k_and_score(data, train, val, test, mode, local):
    best = None
    if not local:
        pred_val = global_predict(data["X"][train], data["y"][train], data["X"][val], mode)
        pred_test = global_predict(data["X"][train], data["y"][train], data["X"][test], mode)
        return {
            "k": None,
            "val_mse": mse(pred_val, data["y"][val]),
            "test_mse": mse(pred_test, data["y"][test]),
        }
    for k in WINDOWS:
        pred_val = local_predict(data, train, val, k, mode)
        score = mse(pred_val, data["y"][val])
        if best is None or score < best["val_mse"]:
            best = {"k": k, "val_mse": score}
    pred_test = local_predict(data, train, test, best["k"], mode)
    best["test_mse"] = mse(pred_test, data["y"][test])
    return best


def mean_sd(xs):
    arr = np.asarray(xs, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def paired_t(a, b):
    """Positive means a has lower MSE than b."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = len(d)
    mu = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    if sd < 1e-15:
        tstat = 0.0 if abs(mu) < 1e-15 else math.copysign(float("inf"), mu)
        p = 1.0 if abs(mu) < 1e-15 else 0.0
    else:
        tstat = mu / (sd / math.sqrt(n))
        p = float(2 * student_t.sf(abs(tstat), n - 1))
    return {"delta": mu, "sd": sd, "t": tstat, "p": p, "n": n}


def run_identifiability(seeds, n):
    kinds = [
        "clean",
        "main_only",
        "const_inter",
        "smooth",
        "smooth_strong",
        "smooth_null",
        "meas_const",
        "meas_null",
        "meas_vary",
        "meas_confounded",
        "nonlinear_corr",
    ]
    rows = []
    for kind in kinds:
        for seed in seeds:
            data = make_dataset(kind, seed, n=n)
            for k in WINDOWS:
                for mode in ("oracle", "inter"):
                    metrics, _ = recovery_metrics(data, k, mode=mode)
                    metrics["kind"] = kind
                    metrics["seed"] = int(seed)
                    rows.append(metrics)
    return rows


def summarize_ident(rows, kind, mode="oracle"):
    out = []
    for k in WINDOWS:
        sub = [r for r in rows if r["kind"] == kind and r["mode"] == mode and r["k"] == k]
        keys = [
            "pearson",
            "spearman",
            "rmse",
            "bias",
            "sd_ghat",
            "mean_ghat",
            "sign_acc",
            "median_cond",
            "median_prod_sd",
            "corr_ghat_beta1",
            "corr_ghat_curve",
            "corr_ghat_sigma",
            "corr_ghat_coord",
            "partial_gamma_given_sigma",
            "partial_sigma_given_gamma",
        ]
        item = {"kind": kind, "mode": mode, "k": k, "n_seeds": len(sub)}
        for key in keys:
            vals = [r[key] for r in sub if r[key] is not None and not (isinstance(r[key], float) and math.isnan(r[key]))]
            if not vals:
                item[key] = None
                item[key + "_sd"] = None
            else:
                mu, sd = mean_sd(vals)
                item[key] = mu
                item[key + "_sd"] = sd
        out.append(item)
    return out


def best_window(summary_rows, key="pearson"):
    usable = [r for r in summary_rows if r.get(key) is not None]
    if not usable:
        return None
    return max(usable, key=lambda r: r[key])


def run_prediction(seeds, n, kinds):
    """Val-selected windows. Models see the same split."""
    specs = [
        ("global_main", "main", False),
        ("global_quad", "quad", False),
        ("global_inter", "inter", False),
        ("local_main", "main", True),
        ("local_quad", "quad", True),
        ("local_inter", "inter", True),
        ("local_oracle", "oracle", True),
    ]
    rows = []
    for kind in kinds:
        for seed in seeds:
            data = make_dataset(kind, seed, n=n)
            train, val, test = split_indices(n, seed)
            record = {"kind": kind, "seed": int(seed)}
            for name, mode, local in specs:
                scored = select_k_and_score(data, train, val, test, mode, local)
                record[name] = scored["test_mse"]
                record[name + "_k"] = scored["k"]
            rows.append(record)
    return rows


def summarize_prediction(rows, kind):
    sub = [r for r in rows if r["kind"] == kind]
    names = [
        "global_main",
        "global_quad",
        "global_inter",
        "local_main",
        "local_quad",
        "local_inter",
        "local_oracle",
    ]
    table = {}
    for name in names:
        mu, sd = mean_sd([r[name] for r in sub])
        table[name] = {"mse": mu, "sd": sd}
    comparisons = {}
    for a, b in (
        ("local_inter", "local_main"),
        ("local_oracle", "local_main"),
        ("local_inter", "global_inter"),
        ("local_oracle", "global_inter"),
        ("local_inter", "local_quad"),
        ("global_inter", "local_main"),
        ("local_main", "global_main"),
    ):
        comparisons[f"{a}_vs_{b}"] = paired_t(
            [r[a] for r in sub], [r[b] for r in sub]
        )
    return {"kind": kind, "n_seeds": len(sub), "mse": table, "paired": comparisons}


def curvature_control(seeds, n):
    """If the false interaction is omitted curvature, adding local squares
    should collapse the interaction surface."""
    rows = []
    for seed in seeds:
        data = make_dataset("nonlinear_corr", seed, n=n)
        for k in WINDOWS:
            raw, g_raw = recovery_metrics(data, k, mode="oracle")
            fixed, g_fix = recovery_metrics(data, k, mode="quad_oracle")
            rows.append({
                "seed": int(seed),
                "k": k,
                "raw_sd": float(g_raw.std()),
                "raw_corr_curve": pearson(g_raw, data["curve"]),
                "quad_sd": float(g_fix.std()),
                "quad_corr_curve": pearson(g_fix, data["curve"]),
                "quad_mean": float(g_fix.mean()),
            })
    summary = []
    for k in WINDOWS:
        sub = [r for r in rows if r["k"] == k]
        item = {"k": k}
        for key in ("raw_sd", "raw_corr_curve", "quad_sd", "quad_corr_curve", "quad_mean"):
            mu, sd = mean_sd([r[key] for r in sub])
            item[key] = mu
            item[key + "_sd"] = sd
        summary.append(item)
    return rows, summary


def decide(ident_summary):
    clean = best_window(ident_summary["clean"])
    recoverable = bool(
        clean
        and clean["pearson"] is not None
        and clean["pearson"] >= RECOVERY_R
        and clean["sign_acc"] is not None
        and clean["sign_acc"] >= RECOVERY_SIGN
    )
    smooth = best_window(ident_summary["smooth"])
    meas = None
    meas_rows = ident_summary["meas_vary"]
    usable = [r for r in meas_rows if r.get("partial_gamma_given_sigma") is not None]
    if usable:
        meas = max(usable, key=lambda r: r["partial_gamma_given_sigma"])
    strong = best_window(ident_summary["smooth_strong"]) if "smooth_strong" in ident_summary else None
    realistic = bool(
        recoverable
        and smooth
        and smooth["pearson"] is not None
        and smooth["pearson"] >= 0.60
        and strong
        and strong["pearson"] is not None
        and strong["pearson"] >= 0.60
        and meas
        and meas["partial_gamma_given_sigma"] is not None
        and meas["partial_gamma_given_sigma"] >= 0.50
    )
    return {
        "clean_best": clean,
        "smooth_best": smooth,
        "smooth_strong_best": strong,
        "meas_vary_best_partial": meas,
        "clean_recoverable": recoverable,
        "realistically_recoverable": realistic,
        "thresholds": {
            "clean_pearson": RECOVERY_R,
            "clean_sign_acc": RECOVERY_SIGN,
            "smooth_pearson": 0.60,
            "partial_gamma_given_sigma": 0.50,
        },
    }


def fmt(mu, sd, digits=3):
    if mu is None:
        return "—"
    return f"{mu:.{digits}f} ± {sd:.{digits}f}"


def write_summary(path, payload):
    lines = []
    lines.append("# Idea 90 identifiability summary")
    lines.append("")
    d = payload["decision"]
    lines.append(
        f"clean_recoverable: {d['clean_recoverable']}  "
        f"realistically_recoverable: {d['realistically_recoverable']}"
    )
    lines.append(f"elapsed_sec: {payload['elapsed_sec']:.1f}")
    lines.append("")
    lines.append("## Identifiability (oracle pair x0*x1, mean ± sd over seeds)")
    lines.append("")
    lines.append(
        "| DGP | k | Pearson(ghat, g) | sign acc | RMSE | sd(ghat) | "
        "corr(ghat, beta1) | corr(ghat, curve) | corr(ghat, sigma_u) | "
        "partial g|sigma | mean ghat | median cond | median sd(x0 x1) |"
    )
    lines.append("|---|---:|---|---|---|---|---|---|---|---|---|---|---|")
    for kind, rows in payload["ident"].items():
        for r in rows:
            lines.append(
                "| {kind} | {k} | {pearson} | {sign} | {rmse} | {sdg} | {cb} | {cc} | {cs} | {pg} | {mg} | {cond} | {psd} |".format(
                    kind=kind,
                    k=r["k"],
                    pearson=fmt(r["pearson"], r["pearson_sd"]) if r["pearson"] is not None else "—",
                    sign=fmt(r["sign_acc"], r["sign_acc_sd"]) if r["sign_acc"] is not None else "—",
                    rmse=fmt(r["rmse"], r["rmse_sd"]),
                    sdg=fmt(r["sd_ghat"], r["sd_ghat_sd"]),
                    cb=fmt(r["corr_ghat_beta1"], r["corr_ghat_beta1_sd"]),
                    cc=fmt(r["corr_ghat_curve"], r["corr_ghat_curve_sd"]),
                    cs=fmt(r["corr_ghat_sigma"], r["corr_ghat_sigma_sd"]),
                    pg=fmt(r["partial_gamma_given_sigma"], r["partial_gamma_given_sigma_sd"])
                    if r["partial_gamma_given_sigma"] is not None
                    else "—",
                    mg=fmt(r["mean_ghat"], r["mean_ghat_sd"]),
                    cond=fmt(r["median_cond"], r["median_cond_sd"], 1),
                    psd=fmt(r["median_prod_sd"], r["median_prod_sd_sd"]),
                )
            )
    if payload.get("curvature_control"):
        lines.append("")
        lines.append("## Curvature control on nonlinear_corr (true interaction = 0)")
        lines.append("")
        lines.append("| k | raw sd(ghat) | raw corr(ghat, curve) | after local squares: sd(ghat) | corr(ghat, curve) | mean ghat |")
        lines.append("|---:|---|---|---|---|---|")
        for r in payload["curvature_control"]:
            lines.append(
                "| {k} | {a} | {b} | {c} | {d} | {e} |".format(
                    k=r["k"],
                    a=fmt(r["raw_sd"], r["raw_sd_sd"]),
                    b=fmt(r["raw_corr_curve"], r["raw_corr_curve_sd"]),
                    c=fmt(r["quad_sd"], r["quad_sd_sd"]),
                    d=fmt(r["quad_corr_curve"], r["quad_corr_curve_sd"]),
                    e=fmt(r["quad_mean"], r["quad_mean_sd"]),
                )
            )
    if payload.get("prediction"):
        lines.append("")
        lines.append("## Prediction (test MSE, window chosen on validation)")
        for block in payload["prediction"]:
            lines.append("")
            lines.append(f"### {block['kind']}")
            lines.append("")
            lines.append("| model | test MSE |")
            lines.append("|---|---|")
            for name, item in block["mse"].items():
                lines.append(f"| {name} | {item['mse']:.4f} ± {item['sd']:.4f} |")
            lines.append("")
            lines.append("| comparison (positive = first model better) | delta MSE | t | p |")
            lines.append("|---|---|---:|---:|")
            for name, item in block["paired"].items():
                lines.append(
                    f"| {name} | {item['delta']:.4f} ± {item['sd']:.4f} | {item['t']:.2f} | {item['p']:.4g} |"
                )
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n", type=int, default=2400)
    parser.add_argument("--seed0", type=int, default=0)
    args = parser.parse_args()

    outdir = Path(__file__).resolve().parent / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    t0 = time.time()

    print(f"identifiability: n={args.n}, seeds={seeds}", flush=True)
    ident_rows = run_identifiability(seeds, args.n)
    kinds = sorted({r["kind"] for r in ident_rows})
    ident_summary = {kind: summarize_ident(ident_rows, kind, mode="oracle") for kind in kinds}
    ident_summary_full = {kind: summarize_ident(ident_rows, kind, mode="inter") for kind in kinds}
    curve_rows, curve_summary = curvature_control(seeds, args.n)
    decision = decide(ident_summary)
    print("decision:", json.dumps({
        "clean_recoverable": decision["clean_recoverable"],
        "realistically_recoverable": decision["realistically_recoverable"],
        "clean_best_k": None if decision["clean_best"] is None else decision["clean_best"]["k"],
        "clean_pearson": None if decision["clean_best"] is None else decision["clean_best"]["pearson"],
        "clean_sign": None if decision["clean_best"] is None else decision["clean_best"]["sign_acc"],
        "smooth_pearson": None if decision["smooth_best"] is None else decision["smooth_best"]["pearson"],
    }), flush=True)

    prediction_rows = []
    prediction_summary = []
    if decision["clean_recoverable"]:
        pred_kinds = ["clean", "main_only", "const_inter"]
        # Realistic designs are scored only as a robustness check after the
        # clean gate opens; they do not redefine the gate.
        if decision["smooth_best"] is not None:
            pred_kinds.extend(
                ["smooth", "smooth_strong", "smooth_null", "meas_vary", "meas_confounded", "nonlinear_corr"]
            )
        print(f"prediction gate open; kinds={pred_kinds}", flush=True)
        prediction_rows = run_prediction(seeds, args.n, pred_kinds)
        prediction_summary = [summarize_prediction(prediction_rows, kind) for kind in pred_kinds]
    else:
        print("prediction gate closed: clean interaction surface not recoverable", flush=True)

    elapsed = time.time() - t0
    payload = {
        "n": args.n,
        "seeds": seeds,
        "windows": list(WINDOWS),
        "elapsed_sec": elapsed,
        "decision": decision,
        "ident": ident_summary,
        "ident_all_pairs": ident_summary_full,
        "curvature_control": curve_summary,
        "curvature_rows": curve_rows,
        "ident_rows": ident_rows,
        "prediction_rows": prediction_rows,
        "prediction": prediction_summary,
    }
    (outdir / "runs.json").write_text(json.dumps(payload, indent=2))
    write_summary(outdir / "summary.md", payload)
    print(f"wrote {outdir / 'summary.md'} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
