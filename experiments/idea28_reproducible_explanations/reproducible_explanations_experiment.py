#!/usr/bin/env python3
"""Idea 28: reproducible predictions, irreproducible local explanations.

Non-spatial stochastic block graphs. No coordinates. CPU, numpy and sklearn.

Question from AI4G #28: when predictions stay almost unchanged across
training reruns, can the sign of a local explanation change?

The proposed check uses the linear-head construction and the locality of
local CMI: a node's signed local explanation is treated as reproducible
only when the graph-local linear head has a large |t| and the window
local CMI is high. That check is compared with ordinary explanation
stability baselines (rerun sign agreement, bootstrap sign agreement,
|t| of a local surrogate of the predictor, finite-difference magnitude)
and with the local linear head itself.

A method reading would replace unstable predictor signs with the local
linear head, or abstain when the proposed check is low. The experiment
asks whether either reading beats the ordinary baselines.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor


N_COMM = 6
N_PER = 40
N = N_COMM * N_PER
P_IN = 0.28
P_OUT = 0.012
WINDOW = 28
MIN_WIN = 10
N_RERUNS = 6
N_BOOT = 5
HIDDEN = 32
EPOCHS = 400
LR = 0.01
WD = 1e-4
PATIENCE = 25
FD_EPS = 0.05
HEAD_RIDGE = 1e-2
SURR_RIDGE = 1e-2
PRED_RMSE_FRAC = 0.30
PRED_CORR = 0.93
SEEDS = 8
DATA_SEED0 = 28
MODEL_SEED0 = 2800
BOOT_SEED0 = 3800


def paired_stats(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return mean, float("nan")
    sd = float(d.std(ddof=1))
    if sd < 1e-12:
        t = 0.0 if abs(mean) < 1e-12 else math.copysign(float("inf"), mean)
    else:
        t = mean / (sd / math.sqrt(n))
    return mean, float(t)


def summarize(xs):
    arr = np.asarray(xs, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "sd": float("nan")}
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def fmt(stats):
    return f"{stats['mean']:.3f} ± {stats['sd']:.3f}"


def mse(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.mean(d * d))


def sign_of(v):
    s = np.sign(np.asarray(v, dtype=float))
    s[s == 0] = 1.0
    return s


def auroc(score, label):
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=bool)
    pos = score[label]
    neg = score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney with average ranks for ties.
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)
    # average ties
    sorted_score = score[order]
    i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and sorted_score[j] == sorted_score[i]:
            j += 1
        if j > i + 1:
            avg = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg
        i = j
    r_pos = ranks[label].sum()
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def make_sbm(rng):
    comm = np.repeat(np.arange(N_COMM), N_PER)
    adj = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        same = comm == comm[i]
        p = np.where(same, P_IN, P_OUT)
        draws = rng.random(N) < p
        draws[i] = False
        adj[i] = draws
    adj = np.triu(adj, 1)
    adj = adj + adj.T
    for c in range(N_COMM):
        nodes = np.flatnonzero(comm == c)
        for a, b in zip(nodes, np.roll(nodes, -1)):
            adj[a, b] = 1.0
            adj[b, a] = 1.0
    return adj, comm


def neighbor_lists(adj):
    return [np.flatnonzero(adj[i] > 0) for i in range(adj.shape[0])]


def hop_windows(adj, max_nodes=WINDOW, max_hop=2):
    """Graph-local windows: 1-hop, then 2-hop if the 1-hop set is small.

    Caps at max_nodes so a high-degree node does not swallow another community.
    """
    neigh = neighbor_lists(adj)
    windows = []
    for i in range(N):
        seen = {i}
        order = [i]
        frontier = [i]
        for _ in range(max_hop):
            nxt = []
            for u in frontier:
                for v in neigh[u]:
                    iv = int(v)
                    if iv not in seen:
                        seen.add(iv)
                        order.append(iv)
                        nxt.append(iv)
            frontier = nxt
            if len(order) >= MIN_WIN + 4:
                break
        if len(order) > max_nodes:
            order = order[:max_nodes]
        windows.append(np.asarray(order, dtype=np.int32))
    return windows


def neighbor_mean(adj, x):
    deg = adj.sum(1)
    deg[deg == 0] = 1.0
    return (adj @ x) / deg


def generate_data(rng, regime):
    adj, comm = make_sbm(rng)
    sign_c = np.where(comm < (N_COMM // 2), 1.0, -1.0)
    x = rng.normal(0.0, 1.0, size=N)
    z = rng.normal(0.0, 1.0, size=N)
    # Observed context. The local slope of x is 1.35 * u, so a 1-hop model
    # can predict without seeing community ids. Windows stay graph-local.
    u = sign_c + 0.12 * rng.normal(0.0, 1.0, size=N)
    noise = rng.normal(0.0, 0.30, size=N)
    true_slope = 1.35 * u
    y = true_slope * x + 0.40 * z + noise
    w = 0.97 * x + 0.08 * rng.normal(0.0, 1.0, size=N)
    if regime == "aligned":
        feats = {"x": x, "u": u, "z": z}
        controls = ["u", "z"]
    elif regime == "collinear":
        feats = {"x": x, "w": w, "u": u, "z": z}
        controls = ["w", "u", "z"]
    elif regime == "weak":
        true_slope = 0.22 * u
        y = true_slope * x + 0.40 * z + rng.normal(0.0, 0.55, size=N)
        feats = {"x": x, "u": u, "z": z}
        controls = ["u", "z"]
    else:
        raise ValueError(regime)
    return {
        "adj": adj,
        "comm": comm,
        "y": y,
        "true_slope": true_slope,
        "feats": feats,
        "controls": controls,
        "regime": regime,
    }


def design_matrix(feats, names, idx=None, interaction=True):
    cols = [np.ones(N if idx is None else len(idx))]
    for name in names:
        col = feats[name] if idx is None else feats[name][idx]
        cols.append(col)
    if interaction and "x" in names and "u" in names:
        x = feats["x"] if idx is None else feats["x"][idx]
        u = feats["u"] if idx is None else feats["u"][idx]
        cols.append(x * u)
    return np.column_stack(cols)


def ridge_fit(X, y, ridge):
    p = X.shape[1]
    xtx = X.T @ X
    xtx.flat[:: p + 1] += ridge
    xty = X.T @ y
    try:
        beta = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    resid = y - X @ beta
    dof = max(len(y) - p, 1)
    sigma2 = float(np.sum(resid * resid) / dof)
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    return beta, se, sigma2


def gaussian_cmi(y, x, controls):
    def resid(v, Z):
        if Z.size == 0:
            return v - v.mean()
        Z1 = np.column_stack([np.ones(len(v)), Z])
        beta, *_ = np.linalg.lstsq(Z1, v, rcond=None)
        return v - Z1 @ beta

    yr = resid(y, controls)
    xr = resid(x, controls)
    if yr.std() < 1e-10 or xr.std() < 1e-10:
        return 0.0
    r = float(np.corrcoef(yr, xr)[0, 1])
    r = max(min(r, 0.999999), -0.999999)
    return float(-0.5 * math.log(max(1.0 - r * r, 1e-12)))


def local_slope_from_beta(beta, feature_names, u_i, interaction=True):
    slope = beta[1 + feature_names.index("x")]
    se_idx = 1 + feature_names.index("x")
    if interaction and "u" in feature_names:
        slope = slope + beta[-1] * u_i
    return slope, se_idx


def local_head_field(data, windows, target, feature_names, slope_name="x"):
    feats = data["feats"]
    slopes = np.zeros(N)
    ses = np.zeros(N)
    ts = np.zeros(N)
    cmis = np.zeros(N)
    interaction = "u" in feature_names
    for i, win in enumerate(windows):
        if len(win) < MIN_WIN:
            win = np.arange(min(N, MIN_WIN))
        X = design_matrix(feats, feature_names, win, interaction=interaction)
        yy = target[win]
        beta, se, sigma2 = ridge_fit(X, yy, HEAD_RIDGE)
        slope, se_idx = local_slope_from_beta(beta, feature_names, feats["u"][i], interaction)
        # SE of b_x + b_xu * u_i, using the ridge covariance diagonal as a
        # conservative approximation and ignoring the covariance term.
        se_slope = se[se_idx]
        if interaction:
            se_slope = math.sqrt(se[se_idx] ** 2 + (feats["u"][i] * se[-1]) ** 2)
        slopes[i] = slope
        ses[i] = se_slope
        ts[i] = abs(slope) / max(se_slope, 1e-8)
        ctrl_names = [n for n in feature_names if n != slope_name]
        controls = (
            np.column_stack([feats[n][win] for n in ctrl_names])
            if ctrl_names
            else np.zeros((len(win), 0))
        )
        cmis[i] = gaussian_cmi(yy, feats[slope_name][win], controls)
    return slopes, ses, ts, cmis


def pack_inputs(data):
    adj = data["adj"]
    feats = data["feats"]
    cols = []
    names = []
    for name, val in feats.items():
        cols.append(val)
        names.append(name)
        cols.append(neighbor_mean(adj, val))
        names.append("nb_" + name)
    X = np.column_stack(cols)
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-8] = 1.0
    Xn = (X - mu) / sd
    return Xn, names, mu, sd


def train_mlp(X, y, train_idx, val_idx, seed):
    y_mu = float(y[train_idx].mean())
    y_sd = float(y[train_idx].std())
    if y_sd < 1e-8:
        y_sd = 1.0
    y_std = (y - y_mu) / y_sd
    model = MLPRegressor(
        hidden_layer_sizes=(HIDDEN, HIDDEN),
        activation="relu",
        solver="adam",
        alpha=WD,
        learning_rate_init=LR,
        max_iter=EPOCHS,
        random_state=int(seed) % (2**31 - 1),
        early_stopping=False,
        shuffle=True,
        batch_size=32,
        tol=1e-5,
        n_iter_no_change=PATIENCE,
    )
    model.fit(X[train_idx], y_std[train_idx])
    return _ScaledMLP(model, y_mu, y_sd)


class _ScaledMLP:
    def __init__(self, model, y_mu, y_sd):
        self.model = model
        self.y_mu = y_mu
        self.y_sd = y_sd

    def predict(self, X):
        return np.asarray(self.model.predict(X), dtype=float) * self.y_sd + self.y_mu


def split_indices(rng):
    idx = rng.permutation(N)
    n_train = int(0.55 * N)
    n_val = int(0.15 * N)
    train = np.sort(idx[:n_train])
    val = np.sort(idx[n_train : n_train + n_val])
    test = np.sort(idx[n_train + n_val :])
    return train, val, test


def bootstrap_train(rng, train_idx):
    return rng.choice(train_idx, size=len(train_idx), replace=True)


def finite_diff_slope(model, X, names, mu, sd, data, slope_name="x"):
    # Own-feature ICE/FD: perturb raw x, holding other packed inputs fixed.
    # Packed column of x is standardized, so a raw delta maps through sd.
    col = names.index(slope_name)
    scale = sd[col]
    Xp = X.copy()
    Xm = X.copy()
    Xp[:, col] = Xp[:, col] + FD_EPS / scale
    Xm[:, col] = Xm[:, col] - FD_EPS / scale
    yp = model.predict(Xp)
    ym = model.predict(Xm)
    return (yp - ym) / (2.0 * FD_EPS)


def prediction_matched(pred_a, pred_b, y_sd):
    rmse = math.sqrt(mse(pred_a, pred_b))
    if pred_a.std() < 1e-10 or pred_b.std() < 1e-10:
        corr = 0.0
    else:
        corr = float(np.corrcoef(pred_a, pred_b)[0, 1])
    return (rmse <= PRED_RMSE_FRAC * y_sd) and (corr >= PRED_CORR), rmse, corr


def majority_sign(signs):
    s = np.asarray(signs, dtype=float)
    vote = np.sign(s.sum(axis=0))
    vote[vote == 0] = 1.0
    return vote


def run_one(seed, regime):
    data_rng = np.random.default_rng(DATA_SEED0 + 1000 * seed + (0 if regime == "aligned" else 17 if regime == "collinear" else 31))
    data = generate_data(data_rng, regime)
    windows = hop_windows(data["adj"])
    feature_names = list(data["feats"].keys())
    X, packed_names, mu, sd = pack_inputs(data)
    y = data["y"]
    y_sd = float(y.std())
    true_sign = sign_of(data["true_slope"])

    split_rng = np.random.default_rng(DATA_SEED0 + 50 + seed)
    train_idx, val_idx, test_idx = split_indices(split_rng)

    models = []
    preds = []
    fd_slopes = []
    surr_slopes = []
    surr_t = []
    test_mse = []
    for r in range(N_RERUNS):
        model_seed = MODEL_SEED0 + 100 * seed + r
        boot_rng = np.random.default_rng(BOOT_SEED0 + 100 * seed + r)
        # Rerun 0 uses the original split. Later reruns bootstrap the train set
        # and change initialization, matching AI4G's init and split sources.
        tr = train_idx if r == 0 else np.unique(bootstrap_train(boot_rng, train_idx))
        model = train_mlp(X, y, tr, val_idx, model_seed)
        pred = model.predict(X)
        fd = finite_diff_slope(model, X, packed_names, mu, sd, data)
        surr, _, st, _ = local_head_field(
            data, windows, pred, feature_names, slope_name="x"
        )
        models.append(model)
        preds.append(pred)
        fd_slopes.append(fd)
        surr_slopes.append(surr)
        surr_t.append(st)
        test_mse.append(mse(pred[test_idx], y[test_idx]))

    preds = np.stack(preds)
    fd_slopes = np.stack(fd_slopes)
    surr_slopes = np.stack(surr_slopes)
    surr_t = np.stack(surr_t)

    head_slope, head_se, head_t, head_cmi = local_head_field(
        data, windows, y, feature_names, slope_name="x"
    )

    # Bootstrap stability of the local linear head and of the reference MLP.
    head_boot_signs = []
    for b in range(N_BOOT):
        brng = np.random.default_rng(BOOT_SEED0 + 9000 + 100 * seed + b)
        take = brng.choice(N, size=N, replace=True)
        yb = y.copy()
        # Node bootstrap: rebuild labels on a resampled index map by
        # refitting heads on windows that keep original covariates.
        # Simpler and local: resample rows inside each window.
        slopes_b = np.zeros(N)
        for i, win in enumerate(windows):
            if len(win) < MIN_WIN:
                win = np.arange(min(N, MIN_WIN))
            draw = brng.choice(win, size=len(win), replace=True)
            interaction = "u" in feature_names
            Xw = design_matrix(data["feats"], feature_names, draw, interaction=interaction)
            beta, _, _ = ridge_fit(Xw, y[draw], HEAD_RIDGE)
            slope_b, _ = local_slope_from_beta(
                beta, feature_names, data["feats"]["u"][i], interaction
            )
            slopes_b[i] = slope_b
        head_boot_signs.append(sign_of(slopes_b))
        del take, yb
    head_boot_signs = np.stack(head_boot_signs)
    head_boot_agree = np.mean(head_boot_signs == sign_of(head_slope)[None, :], axis=0)

    mlp_boot_signs = []
    ref_model_seed_base = MODEL_SEED0 + 100 * seed
    for b in range(N_BOOT):
        brng = np.random.default_rng(BOOT_SEED0 + 12000 + 100 * seed + b)
        tr = np.unique(bootstrap_train(brng, train_idx))
        model = train_mlp(X, y, tr, val_idx, ref_model_seed_base + 40 + b)
        pred = model.predict(X)
        surr, _, _, _ = local_head_field(
            data, windows, pred, feature_names, slope_name="x"
        )
        mlp_boot_signs.append(sign_of(surr))
    mlp_boot_signs = np.stack(mlp_boot_signs)
    mlp_boot_agree = np.mean(
        mlp_boot_signs == sign_of(surr_slopes[0])[None, :], axis=0
    )

    # Prediction-matched pairs against the reference rerun.
    # A pair is kept when test predictions stay close in RMSE or correlation.
    # Node-level closeness is applied afterwards, which is the #28 question:
    # among nodes whose predictions barely moved, did the local sign change?
    matched = []
    pair_rmse = []
    pair_corr = []
    for r in range(1, N_RERUNS):
        ok, rmse, corr = prediction_matched(preds[0, test_idx], preds[r, test_idx], y_sd)
        pair_rmse.append(rmse / max(y_sd, 1e-8))
        pair_corr.append(corr)
        close_enough = (rmse <= PRED_RMSE_FRAC * y_sd) or (corr >= PRED_CORR)
        if ok or close_enough:
            matched.append(r)

    ref_surr_sign = sign_of(surr_slopes[0])
    ref_fd_sign = sign_of(fd_slopes[0])
    head_sign = sign_of(head_slope)

    if matched:
        surr_flip = np.zeros(N, dtype=bool)
        fd_flip = np.zeros(N, dtype=bool)
        node_pred_close = np.zeros(N, dtype=bool)
        close_count = np.zeros(N)
        for r in matched:
            node_close = np.abs(preds[0] - preds[r]) <= PRED_RMSE_FRAC * y_sd
            close_count += node_close
            surr_flip |= node_close & (sign_of(surr_slopes[r]) != ref_surr_sign)
            fd_flip |= node_close & (sign_of(fd_slopes[r]) != ref_fd_sign)
        node_pred_close = close_count >= max(1, math.ceil(0.5 * len(matched)))
    else:
        surr_flip = np.zeros(N, dtype=bool)
        fd_flip = np.zeros(N, dtype=bool)
        node_pred_close = np.zeros(N, dtype=bool)

    # Restrict evaluation nodes to test nodes whose predictions stayed close.
    eval_mask = np.zeros(N, dtype=bool)
    eval_mask[test_idx] = True
    eval_mask &= node_pred_close if matched else False

    # Proposed check: high local |t| and high local CMI.
    cmi_cut = float(np.median(head_cmi))
    proposed_score = head_t * (head_cmi / (head_cmi + 0.05))
    proposed_stable = (head_t >= 2.0) & (head_cmi >= cmi_cut)

    # Ordinary baselines, all scored so that higher means "more stable".
    scores = {
        "proposed_|t|xCMI": proposed_score,
        "head_|t|": head_t,
        "head_bootstrap_agree": head_boot_agree,
        "mlp_bootstrap_agree": mlp_boot_agree,
        "surrogate_|t|": surr_t[0],
        "abs_surrogate_slope": np.abs(surr_slopes[0]),
        "abs_fd": np.abs(fd_slopes[0]),
        "local_cmi": head_cmi,
        "head_|t|_only_gate": head_t,
    }

    def safe_auroc(score, event, mask):
        if mask.sum() < 8 or event[mask].sum() == 0 or (~event[mask]).sum() == 0:
            return float("nan")
        # Higher score should mean less likely to flip, so use -score if the
        # event is a flip. AUROC here is for detecting instability: higher
        # instability score -> flip. Convert stability scores by negation.
        return auroc(-score[mask], event[mask])

    aurocs = {
        name: safe_auroc(score, surr_flip, eval_mask) for name, score in scores.items()
    }
    aurocs_fd = {
        name: safe_auroc(score, fd_flip, eval_mask) for name, score in scores.items()
    }

    def sign_acc(pred_sign, mask):
        if mask.sum() == 0:
            return float("nan")
        return float(np.mean(pred_sign[mask] == true_sign[mask]))

    # Method readings on eval nodes.
    mlp_acc = sign_acc(ref_surr_sign, eval_mask)
    head_acc = sign_acc(head_sign, eval_mask)
    # Proposed method: use head sign when the check says stable, otherwise
    # keep the MLP surrogate sign. Also a selective version that abstains.
    proposed_sign = np.where(proposed_stable, head_sign, ref_surr_sign)
    proposed_acc = sign_acc(proposed_sign, eval_mask)
    # Always replace MLP sign with head sign: this is "just use the local head".
    replace_acc = head_acc

    # Coverage-matched selective signs: report only the most stable nodes.
    def selective_acc(stable_score, pred_sign, mask, coverage):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return float("nan"), 0.0
        k = max(1, int(round(coverage * len(idx))))
        order = idx[np.argsort(-stable_score[idx], kind="mergesort")]
        chosen = order[:k]
        return float(np.mean(pred_sign[chosen] == true_sign[chosen])), float(k / len(idx))

    coverage = 0.70
    sel_proposed, cov_p = selective_acc(proposed_score, head_sign, eval_mask, coverage)
    sel_head_t, cov_h = selective_acc(head_t, head_sign, eval_mask, coverage)
    sel_mlp_boot, cov_m = selective_acc(
        mlp_boot_agree, ref_surr_sign, eval_mask, coverage
    )
    sel_surr_t, cov_s = selective_acc(surr_t[0], ref_surr_sign, eval_mask, coverage)

    # Cross-rerun sign agreement among prediction-matched reruns.
    def rerun_agree(sign_stack, mask):
        if mask.sum() == 0 or not matched:
            return float("nan")
        ref = sign_stack[0]
        agrees = []
        for r in matched:
            agrees.append(np.mean(sign_stack[r][mask] == ref[mask]))
        return float(np.mean(agrees))

    head_stack = np.stack([head_sign] * N_RERUNS)
    # Head is deterministic given labels; recompute heads on bootstrap labels
    # already stored. For rerun agreement of the head, refit on each rerun's
    # bootstrap train labels only, leaving unlabeled nodes unused... The head
    # uses all node labels in the window. To measure label-side stability,
    # use the bootstrap signs already computed.
    head_rerun_agree = float(np.mean(head_boot_agree[eval_mask])) if eval_mask.sum() else float("nan")

    window_sizes = np.array([len(w) for w in windows], dtype=float)
    purity = []
    comm = data["comm"]
    for i, win in enumerate(windows):
        purity.append(float(np.mean(comm[win] == comm[i])))

    out = {
        "seed": seed,
        "regime": regime,
        "n_matched_reruns": int(len(matched)),
        "mean_pair_rmse_frac": float(np.mean(pair_rmse)),
        "mean_pair_corr": float(np.mean(pair_corr)),
        "ref_test_mse": float(test_mse[0]),
        "mean_rerun_test_mse": float(np.mean(test_mse)),
        "eval_nodes": int(eval_mask.sum()),
        "eval_frac": float(eval_mask.mean()),
        "surr_flip_rate": float(surr_flip[eval_mask].mean()) if eval_mask.sum() else float("nan"),
        "fd_flip_rate": float(fd_flip[eval_mask].mean()) if eval_mask.sum() else float("nan"),
        "surr_flip_rate_all_test": float(surr_flip[test_idx].mean()),
        "mlp_surr_sign_acc": mlp_acc,
        "head_sign_acc": head_acc,
        "proposed_replace_sign_acc": proposed_acc,
        "mlp_surr_rerun_agree": rerun_agree(np.stack([sign_of(s) for s in surr_slopes]), eval_mask),
        "fd_rerun_agree": rerun_agree(np.stack([sign_of(s) for s in fd_slopes]), eval_mask),
        "head_bootstrap_agree": head_rerun_agree,
        "mlp_bootstrap_agree": float(np.mean(mlp_boot_agree[eval_mask])) if eval_mask.sum() else float("nan"),
        "mean_head_t": float(np.mean(head_t[eval_mask])) if eval_mask.sum() else float("nan"),
        "mean_cmi": float(np.mean(head_cmi[eval_mask])) if eval_mask.sum() else float("nan"),
        "mean_window": float(window_sizes.mean()),
        "mean_purity": float(np.mean(purity)),
        "auroc_surr_flip": aurocs,
        "auroc_fd_flip": aurocs_fd,
        "selective_acc": {
            "proposed_head": sel_proposed,
            "head_|t|": sel_head_t,
            "mlp_bootstrap": sel_mlp_boot,
            "surrogate_|t|": sel_surr_t,
            "coverage": coverage,
        },
        "head_sign_acc_all": float(np.mean(head_sign == true_sign)),
        "mlp_sign_acc_all": float(np.mean(ref_surr_sign == true_sign)),
        "test_node_close_frac": float(
            np.mean(
                [
                    np.mean(np.abs(preds[0, test_idx] - preds[r, test_idx]) <= PRED_RMSE_FRAC * y_sd)
                    for r in range(1, N_RERUNS)
                ]
            )
        ),
        "surr_flip_rate_close_test": float(
            np.mean(
                [
                    np.mean(
                        (
                            np.abs(preds[0, test_idx] - preds[r, test_idx])
                            <= PRED_RMSE_FRAC * y_sd
                        )
                        & (
                            sign_of(surr_slopes[r][test_idx])
                            != ref_surr_sign[test_idx]
                        )
                    )
                    / max(
                        np.mean(
                            np.abs(preds[0, test_idx] - preds[r, test_idx])
                            <= PRED_RMSE_FRAC * y_sd
                        ),
                        1e-8,
                    )
                    for r in range(1, N_RERUNS)
                ]
            )
        ),
        "flip_among_head_|t|>=2": (
            float(surr_flip[eval_mask & (head_t >= 2.0)].mean())
            if (eval_mask & (head_t >= 2.0)).sum()
            else float("nan")
        ),
        "flip_among_head_|t|<2": (
            float(surr_flip[eval_mask & (head_t < 2.0)].mean())
            if (eval_mask & (head_t < 2.0)).sum()
            else float("nan")
        ),
        "n_head_|t|>=2_and_flip": int((eval_mask & (head_t >= 2.0) & surr_flip).sum()),
        "n_eval": int(eval_mask.sum()),
    }
    return out


def mean_auroc(runs, key, name):
    vals = [r[key][name] for r in runs if r[key][name] == r[key][name]]
    if not vals:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    s = summarize(vals)
    s["n"] = len(vals)
    return s


def aggregate(runs):
    keys = [
        "n_matched_reruns",
        "mean_pair_rmse_frac",
        "mean_pair_corr",
        "ref_test_mse",
        "mean_rerun_test_mse",
        "eval_nodes",
        "surr_flip_rate",
        "fd_flip_rate",
        "mlp_surr_sign_acc",
        "head_sign_acc",
        "proposed_replace_sign_acc",
        "mlp_surr_rerun_agree",
        "fd_rerun_agree",
        "head_bootstrap_agree",
        "mlp_bootstrap_agree",
        "mean_head_t",
        "mean_cmi",
        "mean_window",
        "mean_purity",
        "head_sign_acc_all",
        "mlp_sign_acc_all",
        "flip_among_head_|t|>=2",
        "flip_among_head_|t|<2",
        "test_node_close_frac",
        "surr_flip_rate_close_test",
        "mean_rerun_test_mse",
        "fd_rerun_agree",
        "mlp_bootstrap_agree",
    ]
    summary = {k: summarize([r[k] for r in runs if r[k] == r[k]]) for k in keys}
    auroc_names = list(runs[0]["auroc_surr_flip"].keys())
    summary["auroc_surr_flip"] = {
        name: mean_auroc(runs, "auroc_surr_flip", name) for name in auroc_names
    }
    summary["auroc_fd_flip"] = {
        name: mean_auroc(runs, "auroc_fd_flip", name) for name in auroc_names
    }
    for sel_name in ["proposed_head", "head_|t|", "mlp_bootstrap", "surrogate_|t|"]:
        summary["sel_" + sel_name] = summarize(
            [r["selective_acc"][sel_name] for r in runs if r["selective_acc"][sel_name] == r["selective_acc"][sel_name]]
        )
    # Paired comparisons on AUROC: proposed vs each baseline.
    paired = {}
    for base in [
        "head_|t|",
        "head_bootstrap_agree",
        "mlp_bootstrap_agree",
        "surrogate_|t|",
        "abs_surrogate_slope",
        "abs_fd",
        "local_cmi",
    ]:
        a = [r["auroc_surr_flip"]["proposed_|t|xCMI"] for r in runs]
        b = [r["auroc_surr_flip"][base] for r in runs]
        mask = [i for i in range(len(runs)) if a[i] == a[i] and b[i] == b[i]]
        if len(mask) >= 2:
            paired[base] = paired_stats([a[i] for i in mask], [b[i] for i in mask])
        else:
            paired[base] = (float("nan"), float("nan"))
    summary["paired_auroc_proposed_minus"] = {
        k: {"diff": v[0], "t": v[1]} for k, v in paired.items()
    }
    # Sign accuracy: proposed replace vs head, vs MLP surrogate.
    summary["paired_acc_proposed_minus_head"] = paired_stats(
        [r["proposed_replace_sign_acc"] for r in runs],
        [r["head_sign_acc"] for r in runs],
    )
    summary["paired_acc_head_minus_mlp"] = paired_stats(
        [r["head_sign_acc"] for r in runs],
        [r["mlp_surr_sign_acc"] for r in runs],
    )
    summary["paired_sel_proposed_minus_head_t"] = paired_stats(
        [r["selective_acc"]["proposed_head"] for r in runs],
        [r["selective_acc"]["head_|t|"] for r in runs],
    )
    summary["paired_sel_head_t_minus_mlp_boot"] = paired_stats(
        [r["selective_acc"]["head_|t|"] for r in runs],
        [r["selective_acc"]["mlp_bootstrap"] for r in runs],
    )
    return summary


def write_summary_md(path, all_summaries, elapsed, n_seeds):
    lines = []
    lines.append("# Idea 28 CPU falsification")
    lines.append("")
    lines.append(
        f"{n_seeds} seeds, n = {N}, {N_RERUNS} reruns, {N_BOOT} bootstraps. "
        f"CPU {elapsed:.1f} s. Graph is a non-spatial SBM."
    )
    lines.append("")
    for regime, summary in all_summaries.items():
        lines.append(f"## {regime}")
        lines.append("")
        lines.append("| quantity | mean ± sd |")
        lines.append("|---|---:|")
        for k in [
            "n_matched_reruns",
            "mean_pair_rmse_frac",
            "mean_pair_corr",
            "ref_test_mse",
            "surr_flip_rate",
            "fd_flip_rate",
            "mlp_surr_sign_acc",
            "head_sign_acc",
            "proposed_replace_sign_acc",
            "mlp_surr_rerun_agree",
            "head_bootstrap_agree",
            "flip_among_head_|t|>=2",
            "flip_among_head_|t|<2",
            "head_sign_acc_all",
            "mlp_sign_acc_all",
            "test_node_close_frac",
            "surr_flip_rate_close_test",
        ]:
            lines.append(f"| {k} | {fmt(summary[k])} |")
        lines.append("")
        lines.append("AUROC for detecting surrogate sign flips on prediction-matched test nodes:")
        lines.append("")
        lines.append("| score | AUROC |")
        lines.append("|---|---:|")
        for name, stats in summary["auroc_surr_flip"].items():
            lines.append(f"| {name} | {fmt(stats)} |")
        lines.append("")
        lines.append("Paired AUROC, proposed minus baseline:")
        lines.append("")
        for name, rec in summary["paired_auroc_proposed_minus"].items():
            lines.append(f"- {name}: diff {rec['diff']:.3f}, t = {rec['t']:.2f}")
        lines.append("")
        d, t = summary["paired_acc_head_minus_mlp"]
        lines.append(f"Head sign acc minus MLP surrogate: {d:.3f}, t = {t:.2f}")
        d, t = summary["paired_acc_proposed_minus_head"]
        lines.append(f"Proposed replace acc minus head: {d:.3f}, t = {t:.2f}")
        d, t = summary["paired_sel_proposed_minus_head_t"]
        lines.append(f"Selective proposed minus head |t|: {d:.3f}, t = {t:.2f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument(
        "--regimes",
        type=str,
        default="aligned,collinear,weak",
    )
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    t0 = time.time()
    all_runs = {}
    all_summaries = {}
    for regime in regimes:
        runs = []
        for seed in range(args.seeds):
            rec = run_one(seed, regime)
            runs.append(rec)
            print(
                f"[{regime} seed {seed}] matched={rec['n_matched_reruns']} "
                f"flip={rec['surr_flip_rate']:.3f} "
                f"head_acc={rec['head_sign_acc']:.3f} "
                f"mlp_acc={rec['mlp_surr_sign_acc']:.3f} "
                f"auroc_prop={rec['auroc_surr_flip']['proposed_|t|xCMI']:.3f} "
                f"auroc_|t|={rec['auroc_surr_flip']['head_|t|']:.3f}",
                flush=True,
            )
        all_runs[regime] = runs
        all_summaries[regime] = aggregate(runs)
    elapsed = time.time() - t0
    payload = {
        "elapsed_sec": elapsed,
        "seeds": args.seeds,
        "n": N,
        "reruns": N_RERUNS,
        "bootstraps": N_BOOT,
        "summaries": all_summaries,
        "runs": all_runs,
    }
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_md(out_dir / "summary.md", all_summaries, elapsed, args.seeds)
    print(f"wrote {out_dir / 'summary.md'} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
