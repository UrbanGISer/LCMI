#!/usr/bin/env python3
"""Idea 78: local specification stability of a graph-local linear head.

Non-spatial graphs only. Locality is the graph neighborhood used by local CMI.
The experiment asks whether specification stability adds information beyond the
standard error of the default local linear head, including by flagging nodes
whose estimated relationship flips sign under small specification changes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Graphs and data
# ---------------------------------------------------------------------------

def sbm_graph(n, n_blocks, p_in, p_out, rng):
    block = np.repeat(np.arange(n_blocks), n // n_blocks)
    if block.size < n:
        block = np.concatenate([block, rng.integers(0, n_blocks, n - block.size)])
    rng.shuffle(block)
    same = block[:, None] == block[None, :]
    prob = np.where(same, p_in, p_out)
    upper = np.triu(rng.random((n, n)) < prob, 1)
    adj = upper | upper.T
    np.fill_diagonal(adj, False)
    degree = adj.sum(axis=1)
    for i in np.flatnonzero(degree == 0):
        cand = np.flatnonzero((block == block[i]) & (np.arange(n) != i))
        if cand.size == 0:
            cand = np.flatnonzero(np.arange(n) != i)
        j = int(rng.choice(cand))
        adj[i, j] = adj[j, i] = True
    return adj, block


def er_graph(n, p, rng):
    upper = np.triu(rng.random((n, n)) < p, 1)
    adj = upper | upper.T
    np.fill_diagonal(adj, False)
    degree = adj.sum(axis=1)
    for i in np.flatnonzero(degree == 0):
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        adj[i, j] = adj[j, i] = True
    block = np.repeat(np.arange(3), n // 3)
    if block.size < n:
        block = np.concatenate([block, np.zeros(n - block.size, dtype=int)])
    return adj, block


def knn_graph(features, k):
    sq = np.sum(features * features, axis=1)
    dist = sq[:, None] + sq[None, :] - 2.0 * (features @ features.T)
    np.fill_diagonal(dist, np.inf)
    nn = np.argpartition(dist, kth=k, axis=1)[:, :k]
    n = features.shape[0]
    adj = np.zeros((n, n), dtype=bool)
    adj[np.repeat(np.arange(n), k), nn.ravel()] = True
    return adj | adj.T


def simulate(n, block, rng, mode):
    """Node mechanisms on a graph with no coordinates.

    mode:
      aligned     opposite slopes, both controls weak; default estimand is correct
      suppressor  block 2 slope is negative only after controlling z2
      homogeneous every node has the same positive slope
      null        y independent of x
    """
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    x = rng.normal(size=n)
    beta = np.full(n, 0.85)
    z2_effect = np.full(n, 0.20)
    noise = np.full(n, 0.55)

    if mode == "null":
        beta[:] = 0.0
        y = 0.40 * z1 + 0.20 * z2 + 0.80 * rng.normal(size=n)
    else:
        if mode == "aligned":
            beta = np.where(block == 1, -0.90, 0.90)
        elif mode == "suppressor":
            beta = np.where(block == 1, -0.90, np.where(block == 2, -0.60, 0.90))
            mask = block == 2
            # corr(x, z2) about 0.80 inside the block: strong enough to reverse
            # the z1-partial slope, weak enough that a local partial slope stays estimable.
            x[mask] = 0.80 * z2[mask] + math.sqrt(1.0 - 0.80**2) * rng.normal(size=int(mask.sum()))
            z2_effect[mask] = 1.30
        elif mode != "homogeneous":
            raise ValueError(mode)
        noisy = rng.random(n) < 0.18
        noise[noisy] = 1.70
        y = beta * x + 0.40 * z1 + z2_effect * z2 + noise * rng.normal(size=n)

    return {"x": x, "z1": z1, "z2": z2, "y": y, "beta": beta, "block": block}


# ---------------------------------------------------------------------------
# Local linear head
# ---------------------------------------------------------------------------

def bfs_order(adj_list, source, max_hop):
    n = len(adj_list)
    hop = np.full(n, -1, dtype=np.int16)
    hop[source] = 0
    frontier = [source]
    order = [source]
    for h in range(1, max_hop + 1):
        nxt = []
        for u in frontier:
            for v in adj_list[u]:
                if hop[v] < 0:
                    hop[v] = h
                    nxt.append(v)
                    order.append(v)
        frontier = nxt
        if not frontier:
            break
    return np.asarray(order, dtype=np.int32), hop


def build_windows(adj, max_hop=3):
    n = adj.shape[0]
    adj_list = [np.flatnonzero(adj[i]).tolist() for i in range(n)]
    orders, hops = [], []
    for i in range(n):
        order, hop = bfs_order(adj_list, i, max_hop)
        orders.append(order)
        hops.append(hop)
    return orders, hops, adj.sum(axis=1).astype(np.float64)


def window_index(order, hop, hops, cap):
    chosen = order[hop[order] <= hops]
    if chosen.size > cap:
        chosen = chosen[:cap]
    return chosen


def residualize(target, design):
    coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ coef


def local_linear_head(idx, data, controls, ridge=0.0, weights=None, winsor=False, quadratic=False):
    """Signed local slope of y on x after residualizing on controls, plus OLS SE.

    Gaussian local CMI is the unsigned transform of the residual correlation.
    """
    y = data["y"][idx].astype(np.float64)
    x = data["x"][idx].astype(np.float64)
    cols = [np.ones(idx.size)]
    for name in controls:
        cols.append(data[name][idx].astype(np.float64))
    design = np.column_stack(cols)

    if winsor and idx.size >= 8:
        y_lo, y_hi = np.quantile(y, [0.05, 0.95])
        x_lo, x_hi = np.quantile(x, [0.05, 0.95])
        y = np.clip(y, y_lo, y_hi)
        x = np.clip(x, x_lo, x_hi)

    y_r = residualize(y, design)
    x_r = residualize(x, design)
    w = np.ones(idx.size) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 1e-8)

    if quadratic:
        x2 = residualize(x_r * x_r, design)
        basis = np.column_stack([x_r, x2])
    else:
        basis = x_r[:, None]

    sw = np.sqrt(w)
    bw = basis * sw[:, None]
    yw = y_r * sw
    gram = bw.T @ bw
    if ridge > 0.0:
        gram = gram + ridge * np.eye(gram.shape[0])
    try:
        coef = np.linalg.solve(gram, bw.T @ yw)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(gram, bw.T @ yw, rcond=None)[0]

    if quadratic:
        slope = float(coef[0] + 2.0 * coef[1] * np.mean(x_r))
        fitted = basis @ coef
    else:
        slope = float(coef[0])
        fitted = basis[:, 0] * coef[0]

    resid = y_r - fitted
    df = max(int(idx.size - design.shape[1] - basis.shape[1]), 1)
    sigma2 = float(np.sum(w * resid * resid) / df)
    if quadratic or ridge > 0.0:
        se = float("nan")
    else:
        xtwx = float(np.sum(w * x_r * x_r))
        if xtwx <= 1e-12:
            se = float("nan")
        else:
            # Var = sigma^2 (X'WX)^{-1} (X'W^2 X) (X'WX)^{-1} for the univariate head.
            num = float(np.sum((w * w) * x_r * x_r))
            se = math.sqrt(max(sigma2, 0.0) * num / (xtwx * xtwx))

    sx = math.sqrt(float(np.mean(x_r * x_r)))
    sy = math.sqrt(float(np.mean(y_r * y_r)))
    if sx < 1e-12 or sy < 1e-12:
        cmi = 0.0
    else:
        corr = float(np.clip(np.mean(x_r * y_r) / (sx * sy), -0.999999, 0.999999))
        cmi = float(-0.5 * math.log(1.0 - corr * corr))
    return slope, se, cmi


def fit_nodes(windows, hops_arr, degree, data, spec):
    n = data["x"].size
    slopes = np.empty(n)
    ses = np.empty(n)
    cmis = np.empty(n)
    for i in range(n):
        idx = window_index(windows[i], hops_arr[i], spec["hops"], spec["cap"])
        if idx.size < 8:
            idx = window_index(windows[i], hops_arr[i], min(spec["hops"] + 1, 3), max(spec["cap"], 12))
        weights = None
        if spec.get("degree_weight"):
            weights = 1.0 / np.sqrt(np.maximum(degree[idx], 1.0))
        slope, se, cmi = local_linear_head(
            idx,
            data,
            spec["controls"],
            ridge=spec.get("ridge", 0.0),
            weights=weights,
            winsor=spec.get("winsor", False),
            quadratic=spec.get("quadratic", False),
        )
        slopes[i] = slope
        ses[i] = se
        cmis[i] = cmi
    return slopes, ses, cmis


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def sign_of(values, eps=1e-12):
    s = np.sign(values)
    s[np.abs(values) <= eps] = 0.0
    return s


def auroc(score, label):
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label, dtype=bool)
    n_pos = int(label.sum())
    n_neg = int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(score.size, dtype=np.float64)
    sorted_score = score[order]
    i = 0
    while i < score.size:
        j = i + 1
        while j < score.size and sorted_score[j] == sorted_score[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    rank_pos = float(ranks[label].sum())
    return (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float(np.sum(ra * ra) * np.sum(rb * rb)))
    if denom < 1e-15:
        return float("nan")
    return float(np.sum(ra * rb) / denom)


def partial_spearman(x, y, z):
    if np.unique(np.asarray(y)).size < 2 or np.unique(np.asarray(x)).size < 2:
        return float("nan")
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    rz = np.argsort(np.argsort(np.asarray(z, dtype=np.float64))).astype(np.float64)

    def resid(v, c):
        c = c - c.mean()
        v = v - v.mean()
        denom = float(np.dot(c, c))
        if denom < 1e-15:
            return v
        return v - c * (float(np.dot(c, v)) / denom)

    return spearman(resid(rx, rz), resid(ry, rz))


def rank01(values):
    values = np.asarray(values, dtype=np.float64)
    ranks = np.argsort(np.argsort(values)).astype(np.float64)
    return ranks / max(values.size - 1, 1)


def selective_accuracy(pred_sign, true_sign, keep):
    keep = np.asarray(keep, dtype=bool)
    if keep.sum() == 0:
        return float("nan"), 0.0
    ok = (pred_sign[keep] == true_sign[keep]) & (pred_sign[keep] != 0) & (true_sign[keep] != 0)
    return float(ok.mean()), float(keep.mean())


def mean_sd(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def paired_t(a, b):
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    delta = delta[np.isfinite(delta)]
    if delta.size < 2:
        return float("nan"), float("nan")
    mu = float(delta.mean())
    sd = float(delta.std(ddof=1))
    if sd < 1e-15:
        tstat = 0.0 if abs(mu) < 1e-15 else math.copysign(float("inf"), mu)
    else:
        tstat = mu / (sd / math.sqrt(delta.size))
    return mu, float(tstat)


# Small changes that keep the default estimand: same controls, same linear slope.
PRESERVING = [
    {"name": "hop1", "hops": 1, "cap": 20},
    {"name": "hop3", "hops": 3, "cap": 36},
    {"name": "cap18", "hops": 2, "cap": 18},
    {"name": "ridge", "hops": 2, "cap": 28, "ridge": 0.40},
    {"name": "degree", "hops": 2, "cap": 28, "degree_weight": True},
    {"name": "winsor", "hops": 2, "cap": 28, "winsor": True},
]


def with_controls(spec, controls):
    out = dict(spec)
    out["controls"] = controls
    return out


def default_spec(controls):
    return {"name": "default", "hops": 2, "cap": 28, "controls": controls}


def evaluate_graph(adj, data, controls, alt_controls=None, alt_adj=None):
    windows, hops_arr, degree = build_windows(adj, max_hop=3)
    base_slope, base_se, base_cmi = fit_nodes(windows, hops_arr, degree, data, default_spec(controls))
    base_sign = sign_of(base_slope)
    true_sign = sign_of(data["beta"])
    abs_t = np.abs(base_slope) / np.maximum(base_se, 1e-12)
    defined = true_sign != 0
    sign_error = defined & ((base_sign != true_sign) | (base_sign == 0))

    preserving_slopes = []
    preserving_cmis = []
    per_spec_flip = {}
    for spec in PRESERVING:
        slopes, _, cmis = fit_nodes(windows, hops_arr, degree, data, with_controls(spec, controls))
        preserving_slopes.append(slopes)
        preserving_cmis.append(cmis)
        per_spec_flip[spec["name"]] = float(np.mean(sign_of(slopes) != base_sign))

    stack = np.column_stack(preserving_slopes)
    flip_mat = sign_of(stack) != base_sign[:, None]
    flip_rate = flip_mat.mean(axis=1)
    any_flip = flip_mat.any(axis=1)
    spec_sd = stack.std(axis=1, ddof=1)
    cmi_sd = np.column_stack(preserving_cmis).std(axis=1, ddof=1)

    confident = abs_t >= 2.0
    t_score = 1.0 / np.maximum(abs_t, 1e-8)
    combo = 0.5 * rank01(t_score) + 0.5 * rank01(flip_rate)

    # Matched coverage: abstain on the lowest |t| nodes until coverage matches no-flip.
    order = np.argsort(abs_t)  # low |t| first, abstain from the left
    n_keep_flip = int((~any_flip).sum())
    matched_keep = np.zeros(abs_t.size, dtype=bool)
    if n_keep_flip > 0:
        matched_keep[order[-n_keep_flip:]] = True

    out = {
        "n": int(base_slope.size),
        "sign_accuracy": float(np.mean(~sign_error)) if defined.any() else float("nan"),
        "confident_rate": float(np.mean(confident)),
        "any_flip_rate": float(np.mean(any_flip)),
        "flip_rate_mean": float(np.mean(flip_rate)),
        "confident_any_flip_rate": float(np.mean(any_flip[confident])) if confident.any() else float("nan"),
        "unconfident_any_flip_rate": float(np.mean(any_flip[~confident])) if (~confident).any() else float("nan"),
        "spearman_invt_flip": spearman(t_score, flip_rate),
        "spearman_se_flip": spearman(base_se, flip_rate),
        "spearman_se_specsd": spearman(base_se, spec_sd),
        "mean_cmi": float(np.mean(base_cmi)),
        "mean_cmi_sd": float(np.mean(cmi_sd)),
        "per_spec_flip": per_spec_flip,
        "median_abs_t": float(np.median(abs_t)),
    }

    if defined.sum() >= 8 and sign_error[defined].any() and (~sign_error[defined]).any():
        err = sign_error[defined]
        out["auroc_se"] = auroc(base_se[defined], err)
        out["auroc_invt"] = auroc(t_score[defined], err)
        out["auroc_flip"] = auroc(flip_rate[defined], err)
        out["auroc_specsd"] = auroc(spec_sd[defined], err)
        out["auroc_combo"] = auroc(combo[defined], err)
        out["auroc_cmi_sd"] = auroc(cmi_sd[defined], err)
        out["partial_spearman_flip_error_given_t"] = partial_spearman(
            flip_rate[defined], err.astype(float), abs_t[defined]
        )
    else:
        for key in (
            "auroc_se",
            "auroc_invt",
            "auroc_flip",
            "auroc_specsd",
            "auroc_combo",
            "auroc_cmi_sd",
            "partial_spearman_flip_error_given_t",
        ):
            out[key] = float("nan")

    if confident.any() and defined.any():
        out["error_rate_confident"] = float(np.mean(sign_error[confident & defined])) if (confident & defined).any() else float("nan")
    else:
        out["error_rate_confident"] = float("nan")

    conf_flip = confident & any_flip & defined
    conf_stable = confident & ~any_flip & defined
    out["error_rate_confident_flip"] = float(np.mean(sign_error[conf_flip])) if conf_flip.any() else float("nan")
    out["error_rate_confident_stable"] = float(np.mean(sign_error[conf_stable])) if conf_stable.any() else float("nan")
    out["confident_flip_count"] = int(conf_flip.sum())

    # Wrong and confident: the nodes a standard error does not flag.
    wrong_conf = confident & sign_error
    out["sign_error_rate"] = float(np.mean(sign_error)) if defined.any() else float("nan")
    out["error_low_t_rate"] = float(np.mean(~confident[sign_error])) if sign_error.any() else float("nan")
    out["error_small_flip_rate"] = float(np.mean(any_flip[sign_error])) if sign_error.any() else float("nan")
    out["wrong_confident_rate"] = float(np.mean(wrong_conf)) if defined.any() else float("nan")
    out["wrong_confident_small_flip_rate"] = (
        float(np.mean(any_flip[wrong_conf])) if wrong_conf.any() else float("nan")
    )

    if defined.any():
        acc_t, cov_t = selective_accuracy(base_sign, true_sign, confident)
        acc_flip, cov_flip = selective_accuracy(base_sign, true_sign, ~any_flip)
        acc_both, cov_both = selective_accuracy(base_sign, true_sign, confident & ~any_flip)
        acc_match, cov_match = selective_accuracy(base_sign, true_sign, matched_keep)
        out["selective_t_acc"] = acc_t
        out["selective_t_cov"] = cov_t
        out["selective_flip_acc"] = acc_flip
        out["selective_flip_cov"] = cov_flip
        out["selective_both_acc"] = acc_both
        out["selective_both_cov"] = cov_both
        out["selective_matched_t_acc"] = acc_match
        out["selective_matched_t_cov"] = cov_match
    else:
        for key in (
            "selective_t_acc",
            "selective_t_cov",
            "selective_flip_acc",
            "selective_flip_cov",
            "selective_both_acc",
            "selective_both_cov",
            "selective_matched_t_acc",
            "selective_matched_t_cov",
        ):
            out[key] = float("nan")

    # Window mixture: fraction of the default window outside the node's mechanism block.
    mix = []
    block = data["block"]
    for i in range(block.size):
        idx = window_index(windows[i], hops_arr[i], 2, 28)
        mix.append(float(np.mean(block[idx] != block[i])))
    mix = np.asarray(mix)
    out["mean_window_foreign"] = float(mix.mean())
    mixed = mix >= 0.30
    out["mixed_window_rate"] = float(mixed.mean())
    out["mixed_confident_flip"] = float(np.mean(any_flip[mixed & confident])) if (mixed & confident).any() else float("nan")
    out["pure_confident_flip"] = float(np.mean(any_flip[~mixed & confident])) if ((~mixed) & confident).any() else float("nan")

    # Control-set change: a different estimand, recorded separately.
    if alt_controls is not None:
        alt_slope, alt_se, _ = fit_nodes(
            windows, hops_arr, degree, data, default_spec(alt_controls)
        )
        alt_sign = sign_of(alt_slope)
        alt_flip = alt_sign != base_sign
        out["alt_flip_rate"] = float(np.mean(alt_flip))
        out["alt_confident_flip_rate"] = float(np.mean(alt_flip[confident])) if confident.any() else float("nan")
        if defined.any():
            out["alt_sign_accuracy"] = float(np.mean(alt_sign[defined] == true_sign[defined]))
            out["wrong_confident_alt_flip_rate"] = (
                float(np.mean(alt_flip[wrong_conf])) if wrong_conf.any() else float("nan")
            )
            # Does the control change catch confident errors that |t| missed?
            out["alt_sign_accuracy_on_wrong_confident"] = (
                float(np.mean(alt_sign[wrong_conf] == true_sign[wrong_conf])) if wrong_conf.any() else float("nan")
            )
        block2 = block == 2
        if block2.any() and defined.any():
            out["block2_default_sign_accuracy"] = float(np.mean(~sign_error[block2]))
            out["block2_alt_sign_accuracy"] = float(np.mean(alt_sign[block2] == true_sign[block2]))
            out["block2_confident_rate"] = float(np.mean(confident[block2]))
            out["block2_wrong_confident_rate"] = float(np.mean(wrong_conf[block2]))
            out["block2_alt_flip_rate"] = float(np.mean(alt_flip[block2]))
            out["block01_sign_accuracy"] = float(np.mean(~sign_error[~block2]))
            out["block01_confident_any_flip_rate"] = (
                float(np.mean(any_flip[(~block2) & confident])) if ((~block2) & confident).any() else float("nan")
            )

    if alt_adj is not None:
        alt_windows, alt_hops, alt_degree = build_windows(alt_adj, max_hop=2)
        knn_slope, _, _ = fit_nodes(
            alt_windows,
            alt_hops,
            alt_degree,
            data,
            {"name": "attr_knn", "hops": 1, "cap": 24, "controls": controls},
        )
        knn_flip = sign_of(knn_slope) != base_sign
        out["attr_knn_flip_rate"] = float(np.mean(knn_flip))
        out["attr_knn_confident_flip_rate"] = float(np.mean(knn_flip[confident])) if confident.any() else float("nan")
        if defined.any():
            out["attr_knn_sign_accuracy"] = float(np.mean(sign_of(knn_slope)[defined] == true_sign[defined]))

    # Quadratic head, same controls: functional-form change, sign of the local derivative.
    quad_slope, _, _ = fit_nodes(
        windows,
        hops_arr,
        degree,
        data,
        {"name": "quadratic", "hops": 2, "cap": 28, "controls": controls, "quadratic": True},
    )
    out["quadratic_flip_rate"] = float(np.mean(sign_of(quad_slope) != base_sign))

    return out


def run_seed(seed, n=240):
    rng = np.random.default_rng(seed)
    both = ("z1", "z2")
    only_z1 = ("z1",)
    results = {}

    # Correctly specified local head. Small specification changes preserve the estimand.
    adj, block = sbm_graph(n, 3, p_in=0.26, p_out=0.045, rng=rng)
    data = simulate(n, block, rng, "aligned")
    attr = knn_graph(np.column_stack([data["x"], data["z1"], data["z2"]]), k=8)
    results["sbm_aligned"] = evaluate_graph(adj, data, both, alt_controls=only_z1, alt_adj=attr)

    # Default omits z2. On block 2 the omitted control reverses the partial slope.
    adj_s, block_s = sbm_graph(n, 3, p_in=0.26, p_out=0.045, rng=rng)
    data_s = simulate(n, block_s, rng, "suppressor")
    results["sbm_suppressor"] = evaluate_graph(adj_s, data_s, only_z1, alt_controls=both)

    # Same aligned mechanism, Erdős–Rényi graph: neighborhoods mix opposite slopes.
    adj_er, block_er = er_graph(n, p=0.07, rng=rng)
    data_er = simulate(n, block_er, rng, "aligned")
    results["er_aligned"] = evaluate_graph(adj_er, data_er, both)

    adj_h, block_h = sbm_graph(n, 3, p_in=0.26, p_out=0.045, rng=rng)
    data_h = simulate(n, block_h, rng, "homogeneous")
    results["homogeneous"] = evaluate_graph(adj_h, data_h, both)

    adj_n, block_n = sbm_graph(n, 3, p_in=0.26, p_out=0.045, rng=rng)
    data_n = simulate(n, block_n, rng, "null")
    results["null"] = evaluate_graph(adj_n, data_n, both)
    return results


def aggregate(runs, graph, key):
    return mean_sd([run[graph][key] for run in runs if key in run[graph]])


def fmt(mu, sd):
    if not np.isfinite(mu):
        return "NA"
    return f"{mu:.3f} ± {sd:.3f}"


SUMMARY_KEYS = [
    "sign_accuracy",
    "sign_error_rate",
    "error_low_t_rate",
    "error_small_flip_rate",
    "confident_rate",
    "any_flip_rate",
    "confident_any_flip_rate",
    "unconfident_any_flip_rate",
    "wrong_confident_rate",
    "wrong_confident_small_flip_rate",
    "error_rate_confident",
    "error_rate_confident_flip",
    "error_rate_confident_stable",
    "spearman_invt_flip",
    "spearman_se_flip",
    "auroc_se",
    "auroc_invt",
    "auroc_flip",
    "auroc_specsd",
    "auroc_combo",
    "auroc_cmi_sd",
    "partial_spearman_flip_error_given_t",
    "selective_t_acc",
    "selective_t_cov",
    "selective_flip_acc",
    "selective_flip_cov",
    "selective_both_acc",
    "selective_both_cov",
    "selective_matched_t_acc",
    "selective_matched_t_cov",
    "mean_window_foreign",
    "mixed_confident_flip",
    "pure_confident_flip",
    "quadratic_flip_rate",
    "alt_flip_rate",
    "alt_confident_flip_rate",
    "alt_sign_accuracy",
    "wrong_confident_alt_flip_rate",
    "alt_sign_accuracy_on_wrong_confident",
    "block2_default_sign_accuracy",
    "block2_alt_sign_accuracy",
    "block2_confident_rate",
    "block2_wrong_confident_rate",
    "block2_alt_flip_rate",
    "block01_sign_accuracy",
    "block01_confident_any_flip_rate",
    "attr_knn_flip_rate",
    "attr_knn_confident_flip_rate",
    "attr_knn_sign_accuracy",
    "median_abs_t",
    "mean_cmi",
]


def write_summary(path, runs, elapsed, seeds):
    lines = [
        "# Idea 78 specification stability",
        "",
        f"seeds: {seeds}",
        f"elapsed_sec: {elapsed:.1f}",
        "",
    ]
    graphs = ("sbm_aligned", "sbm_suppressor", "er_aligned", "homogeneous", "null")
    for graph in graphs:
        lines.append(f"## {graph}")
        for key in SUMMARY_KEYS:
            if key not in runs[0][graph]:
                continue
            mu, sd = aggregate(runs, graph, key)
            lines.append(f"{key}: {fmt(mu, sd)}")
        if graph != "null":
            delta, tstat = paired_t(
                [run[graph]["auroc_combo"] for run in runs],
                [run[graph]["auroc_invt"] for run in runs],
            )
            lines.append(f"auroc_combo_minus_invt: {delta:.3f}, t={tstat:.2f}")
            delta, tstat = paired_t(
                [run[graph]["auroc_flip"] for run in runs],
                [run[graph]["auroc_invt"] for run in runs],
            )
            lines.append(f"auroc_flip_minus_invt: {delta:.3f}, t={tstat:.2f}")
            delta, tstat = paired_t(
                [run[graph]["selective_flip_acc"] for run in runs],
                [run[graph]["selective_matched_t_acc"] for run in runs],
            )
            lines.append(f"selective_flip_minus_matched_t: {delta:.3f}, t={tstat:.2f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=7800)
    parser.add_argument("--n", type=int, default=240)
    parser.add_argument("--out", type=str, default="results")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    runs = []
    for k in range(args.seeds):
        seed = args.seed0 + k
        runs.append(run_seed(seed, n=args.n))
        print(f"seed {seed} done", flush=True)
    elapsed = time.time() - started
    payload = {"seeds": args.seeds, "n": args.n, "elapsed_sec": elapsed, "runs": runs}
    (out / "runs.json").write_text(json.dumps(payload, indent=2))
    write_summary(out / "summary.md", runs, elapsed, args.seeds)
    print(f"elapsed {elapsed:.1f}s")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
