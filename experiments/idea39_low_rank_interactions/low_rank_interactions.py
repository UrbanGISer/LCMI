#!/usr/bin/env python3
"""Idea #39: low-rank local interaction heads on a non-spatial graph.

Claim under test
----------------
A graph-local linear head whose pairwise interactions are low-rank beats
(i) a local main-effects head and (ii) a global interaction model, and the
fitted interactions recover the true pairwise coefficients rather than only
improving prediction.

The graph is a stochastic block model. There are no coordinates. Locality is
a hop window, the same locality used by a local linear head.

Models
------
local_main     window ridge on [1, x]
local_pair     window ridge on [1, x, all pairwise products]
local_fm       window factorization machine, rank r  (the #39 head)
global_main    ridge on [1, x]
global_pair    ridge on [1, x, all pairwise products]
global_fm      factorization machine, rank r
shared_lr      AI4G #39: global modes U, window amplitudes a_i
               Q_i = U diag(a_i) U^T, squares dropped

DGPs
----
vary_sign      rank-2 interactions, sign flips across communities
module_switch  different rank-1 modules in different communities
constant       the same rank-2 interaction on every node
high_rank      six independent pair interactions (not low-rank)
null           main effects only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


PAIR_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def pair_index(p: int) -> tuple[np.ndarray, np.ndarray]:
    if p not in PAIR_CACHE:
        PAIR_CACHE[p] = np.triu_indices(p, k=1)
    return PAIR_CACHE[p]


def pairwise_products(x: np.ndarray) -> np.ndarray:
    i, j = pair_index(x.shape[-1])
    return x[..., i] * x[..., j]


def n_pairs(p: int) -> int:
    return p * (p - 1) // 2


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def stochastic_block_graph(
    n_per: int,
    n_comm: int,
    p_in: float,
    p_out: float,
    rng: np.random.Generator,
) -> tuple[list[list[int]], np.ndarray]:
    n = n_per * n_comm
    labels = np.repeat(np.arange(n_comm), n_per)
    adj: list[list[int]] = [[] for _ in range(n)]
    # Sample each undirected pair once.
    for i in range(n):
        same = labels[i + 1 :] == labels[i]
        probs = np.where(same, p_in, p_out)
        hits = np.flatnonzero(rng.random(n - i - 1) < probs) + (i + 1)
        for j in hits:
            adj[i].append(int(j))
            adj[int(j)].append(i)
    # Keep the graph connected with one bridge per neighbouring community.
    for c in range(n_comm):
        a = c * n_per
        b = ((c + 1) % n_comm) * n_per
        if b not in adj[a]:
            adj[a].append(b)
            adj[b].append(a)
    return adj, labels


def hop_order(adj: list[list[int]]) -> np.ndarray:
    """Nodes ordered by hop distance, ties broken by node index. Shape (n, n-1)."""
    n = len(adj)
    order = np.empty((n, n - 1), dtype=np.int32)
    for src in range(n):
        dist = np.full(n, -1, dtype=np.int32)
        dist[src] = 0
        queue = [src]
        seen = []
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    queue.append(v)
                    seen.append(v)
        if len(seen) < n - 1:
            raise RuntimeError("graph is disconnected")
        # queue[1:] is already hop order with stable discovery; discovery follows
        # adjacency insertion order, which is node index within a hop because
        # we append neighbours as we scan. Re-sort to be deterministic.
        seen_arr = np.asarray(seen, dtype=np.int32)
        keys = dist[seen_arr]
        order[src] = seen_arr[np.lexsort((seen_arr, keys))]
    return order


def windows_from_order(order: np.ndarray, allowed: np.ndarray, k: int) -> np.ndarray:
    """For each node, the k nearest allowed nodes, excluding the node itself."""
    n = order.shape[0]
    out = np.empty((n, k), dtype=np.int32)
    allowed_mask = np.zeros(n, dtype=bool)
    allowed_mask[allowed] = True
    for i in range(n):
        cand = order[i]
        picked = cand[allowed_mask[cand]]
        if picked.size < k:
            raise RuntimeError(f"node {i} has only {picked.size} allowed neighbours")
        out[i] = picked[:k]
    return out


def window_purity(windows: np.ndarray, labels: np.ndarray) -> float:
    own = labels[:, None]
    return float(np.mean(labels[windows] == own))


# ---------------------------------------------------------------------------
# Data generating processes
# ---------------------------------------------------------------------------


def _rank_modes(p: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.normal(size=(p, rank))
    # Concentrate each mode on a disjoint block so the active pairs are readable.
    block = p // rank
    mask = np.zeros_like(u)
    for r in range(rank):
        start = r * block
        stop = p if r == rank - 1 else (r + 1) * block
        mask[start:stop, r] = 1.0
    u *= mask
    # Drop a couple of coordinates so some features stay interaction-free.
    u[p - 2 :, :] = 0.0
    norms = np.linalg.norm(u, axis=0, keepdims=True)
    u /= np.maximum(norms, 1e-8)
    return u


def interaction_matrix_from_modes(modes: np.ndarray, amplitudes: np.ndarray) -> np.ndarray:
    """Off-diagonal gamma_jk for Q = U diag(a) U^T, squares dropped.

    modes: (p, r), amplitudes: (r,)
    Returns gamma with length p*(p-1)/2 matching pairwise_products order,
    where the contribution is sum gamma_jk x_j x_k.
    """
    p, r = modes.shape
    # (u·x)^2 - sum u_j^2 x_j^2 = 2 sum_{j<k} u_j u_k x_j x_k
    # We store the coefficient of x_j x_k, so gamma_jk = 2 * a * u_j * u_k
    # when the feature is a * 0.5 * ((u·x)^2 - squares) ... keep a single convention:
    # prediction uses gamma · pairwise_products, gamma_jk = sum_r a_r * modes[j,r] * modes[k,r]
    # and the quadratic feature for mode r is sum_{j<k} u_j u_k x_j x_k
    # = 0.5 * ((u·x)^2 - sum u_j^2 x_j^2).
    i, j = pair_index(p)
    gamma = np.zeros(i.size, dtype=np.float64)
    for rr in range(r):
        gamma += amplitudes[rr] * modes[i, rr] * modes[j, rr]
    return gamma


def make_outcome(
    dgp: str,
    x: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    noise: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n, p = x.shape
    beta = np.full(p, 0.35)
    beta[-2:] = 0.15
    main = x @ beta
    gamma = np.zeros((n, n_pairs(p)), dtype=np.float64)
    meta: dict = {"dgp": dgp}

    if dgp == "null":
        pass
    elif dgp == "constant":
        modes = _rank_modes(p, 2, rng)
        g = interaction_matrix_from_modes(modes, np.array([1.6, -1.2]))
        gamma[:] = g
        meta["modes"] = modes
    elif dgp == "vary_sign":
        modes = _rank_modes(p, 2, rng)
        g = interaction_matrix_from_modes(modes, np.array([1.6, -1.2]))
        sign = np.where(labels < 2, 1.0, -1.0)
        gamma[:] = sign[:, None] * g
        meta["modes"] = modes
    elif dgp == "module_switch":
        # Disjoint supports, so a global average interaction is the wrong module
        # on both halves of the graph. Rank-1 inside each community, rank-2 globally.
        modes_a = np.zeros((p, 1))
        modes_b = np.zeros((p, 1))
        left = slice(0, p // 2 - 1)
        right = slice(p // 2, p - 2)
        modes_a[left, 0] = rng.normal(size=modes_a[left, 0].size)
        modes_b[right, 0] = rng.normal(size=modes_b[right, 0].size)
        modes_a /= max(np.linalg.norm(modes_a), 1e-8)
        modes_b /= max(np.linalg.norm(modes_b), 1e-8)
        g_a = interaction_matrix_from_modes(modes_a, np.array([1.8]))
        g_b = interaction_matrix_from_modes(modes_b, np.array([1.8]))
        use_a = labels < 2
        gamma[use_a] = g_a
        gamma[~use_a] = g_b
        meta["modes_a"] = modes_a
        meta["modes_b"] = modes_b
    elif dgp == "high_rank":
        # Six disjoint pair interactions. A rank-2 model cannot represent them.
        i, j = pair_index(p)
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (0, 3)]
        coefs = [1.3, -1.1, 1.0, -0.9, 1.2, 0.8]
        g = np.zeros(i.size)
        for (a, b), c in zip(pairs, coefs):
            hit = np.flatnonzero((i == a) & (j == b))
            g[hit] = c
        gamma[:] = g
        meta["pairs"] = pairs
    else:
        raise ValueError(dgp)

    inter = np.einsum("nq,nq->n", pairwise_products(x), gamma)
    # Scale interaction to a fixed signal sd on designs where it is present.
    if dgp != "null":
        sd = float(np.std(inter))
        if sd > 1e-8:
            gamma *= 1.15 / sd
            inter = np.einsum("nq,nq->n", pairwise_products(x), gamma)
    y = 0.2 + main + inter + rng.normal(scale=noise, size=n)
    meta["interaction_sd"] = float(np.std(inter))
    meta["main_sd"] = float(np.std(main))
    return y, gamma, meta


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------


def add_intercept(x: np.ndarray) -> np.ndarray:
    ones = np.ones(x.shape[:-1] + (1,), dtype=x.dtype)
    return np.concatenate([ones, x], axis=-1)


def batched_ridge(design: np.ndarray, y: np.ndarray, lam: float, penalize_intercept: bool = False) -> np.ndarray:
    """design (n, k, d), y (n, k) -> beta (n, d). Intercept is column 0 and is unpenalized."""
    xtx = np.einsum("nkd,nke->nde", design, design, optimize=True)
    xty = np.einsum("nkd,nk->nd", design, y, optimize=True)
    d = design.shape[-1]
    idx = np.arange(d)
    xtx[:, idx, idx] += lam
    if not penalize_intercept:
        xtx[:, 0, 0] -= lam
    # Tiny jitter for windows that are exactly collinear.
    xtx[:, idx, idx] += 1e-8
    # NumPy 2 batched solve expects the right-hand side as (..., d, 1).
    beta = np.linalg.solve(xtx, xty[..., None])[..., 0]
    return beta


def global_ridge(design: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    xtx = design.T @ design
    xty = design.T @ y
    d = design.shape[1]
    idx = np.arange(d)
    xtx[idx, idx] += lam
    xtx[0, 0] -= lam
    xtx[idx, idx] += 1e-8
    return np.linalg.solve(xtx, xty)


def fm_predict(x: np.ndarray, w0: np.ndarray, w: np.ndarray, v: np.ndarray) -> np.ndarray:
    """x (n, p) or (n, k, p); w0 (n,), w (n, p), v (n, p, r)."""
    if x.ndim == 2:
        linear = w0 + np.einsum("np,np->n", x, w)
        xv = np.einsum("np,npr->nr", x, v)
        sq = np.einsum("np,npr->nr", x * x, v * v)
        quad = 0.5 * np.sum(xv * xv - sq, axis=-1)
        return linear + quad
    linear = w0[:, None] + np.einsum("nkp,np->nk", x, w)
    xv = np.einsum("nkp,npr->nkr", x, v)
    sq = np.einsum("nkp,npr->nkr", x * x, v * v)
    quad = 0.5 * np.sum(xv * xv - sq, axis=-1)
    return linear + quad


def fm_pairwise(v: np.ndarray) -> np.ndarray:
    """v (n, p, r) -> gamma (n, n_pairs) with gamma_jk = <v_j, v_k>."""
    p = v.shape[1]
    i, j = pair_index(p)
    return np.einsum("npr,nqr->npq", v, v)[:, i, j]


def batched_fm(
    x: np.ndarray,
    y: np.ndarray,
    rank: int,
    lam: float,
    n_iter: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched FM by ALS. x (n, k, p), y (n, k). Returns w0, w, v."""
    n, k, p = x.shape
    w0 = y.mean(axis=1)
    w = np.zeros((n, p))
    v = rng.normal(scale=0.05, size=(n, p, rank))
    # Residual after intercept.
    for _ in range(n_iter):
        # Linear coefficients, interaction held fixed.
        quad = fm_predict(x, np.zeros(n), np.zeros((n, p)), v)
        resid = y - quad
        design = add_intercept(x)
        beta = batched_ridge(design, resid, lam)
        w0 = beta[:, 0]
        w = beta[:, 1:]
        # Factor coordinates.
        linear = w0[:, None] + np.einsum("nkp,np->nk", x, w)
        for f in range(rank):
            for j in range(p):
                # h = x_j * (sum_q v_qf x_q - v_jf x_j)
                proj = np.einsum("nkp,np->nk", x, v[:, :, f]) - v[:, j, f][:, None] * x[:, :, j]
                h = x[:, :, j] * proj
                pred_without = fm_predict(x, w0, w, v) - v[:, j, f][:, None] * h
                target = y - pred_without
                num = np.einsum("nk,nk->n", h, target)
                den = np.einsum("nk,nk->n", h, h) + lam
                v[:, j, f] = num / np.maximum(den, 1e-8)
        # Silence unused name if a linter looks; linear is the main-effect fit.
        _ = linear
    return w0, w, v


def global_fm(
    x: np.ndarray,
    y: np.ndarray,
    rank: int,
    lam: float,
    n_iter: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray, np.ndarray]:
    w0, w, v = batched_fm(x[None, :, :], y[None, :], rank, lam, n_iter, rng)
    return float(w0[0]), w[0], v[0]


def quadratic_mode_features(x: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """sum_{j<k} u_j u_k x_j x_k for each column of modes. x (..., p), modes (p, r)."""
    proj = x @ modes
    sq = (x * x) @ (modes * modes)
    return 0.5 * (proj * proj - sq)


def shared_modes_from_gamma(gamma: np.ndarray, rank: int) -> np.ndarray:
    """gamma length n_pairs -> modes (p, rank) from the symmetric interaction matrix."""
    p = int((1 + np.sqrt(1 + 8 * gamma.size)) // 2)
    i, j = pair_index(p)
    w = np.zeros((p, p))
    w[i, j] = gamma
    w[j, i] = gamma
    # Symmetric, diagonal free. Eigenvectors of W are the interaction modes.
    evals, evecs = np.linalg.eigh(w)
    order = np.argsort(-np.abs(evals))[:rank]
    modes = evecs[:, order]
    return modes


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def mse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean((y - yhat) ** 2))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    if den < 1e-12:
        return float("nan")
    return float(np.sum(a * b) / den)


def interaction_recovery(gamma_hat: np.ndarray, gamma_true: np.ndarray) -> dict:
    """gamma arrays (n, n_pairs)."""
    node_corr = []
    for i in range(gamma_hat.shape[0]):
        node_corr.append(pearson(gamma_hat[i], gamma_true[i]))
    node_corr = np.asarray(node_corr, dtype=np.float64)
    active = np.abs(gamma_true) > 0.25 * np.maximum(np.max(np.abs(gamma_true), axis=1, keepdims=True), 1e-8)
    if np.any(active) and np.max(np.abs(gamma_true)) > 1e-8:
        sign_acc = float(np.mean(np.sign(gamma_hat[active]) == np.sign(gamma_true[active])))
    else:
        sign_acc = float("nan")
    finite = node_corr[np.isfinite(node_corr)]
    return {
        "pearson_pooled": pearson(gamma_hat, gamma_true),
        "pearson_node_mean": float(np.mean(finite)) if finite.size else float("nan"),
        "pearson_node_std": float(np.std(finite)) if finite.size else float("nan"),
        "sign_accuracy": sign_acc,
        "rmse": float(np.sqrt(np.mean((gamma_hat - gamma_true) ** 2))),
        "mean_abs_hat": float(np.mean(np.abs(gamma_hat))),
        "mean_abs_true": float(np.mean(np.abs(gamma_true))),
    }


# ---------------------------------------------------------------------------
# One seed
# ---------------------------------------------------------------------------


LAMBDAS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def select_lambda_local(design_fn, y, fit_idx, val_idx, windows_fit, x, extra=None) -> float:
    best_lam = LAMBDAS[0]
    best = np.inf
    for lam in LAMBDAS:
        yhat = predict_local_ridge(design_fn, y, fit_idx, val_idx, windows_fit, x, lam, extra)
        score = mse(y[val_idx], yhat)
        if score < best:
            best = score
            best_lam = lam
    return best_lam


def predict_local_ridge(design_fn, y, fit_idx, query_idx, windows, x, lam, extra=None):
    # windows[query] index into the original node ids; they must lie in fit_idx.
    xw = x[windows[query_idx]]
    yw = y[windows[query_idx]]
    design = design_fn(xw, extra)
    beta = batched_ridge(design, yw, lam)
    xq = design_fn(x[query_idx][:, None, :], extra)[:, 0, :]
    return np.einsum("nd,nd->n", xq, beta)


def design_main(xw: np.ndarray, extra=None) -> np.ndarray:
    return add_intercept(xw)


def design_pair(xw: np.ndarray, extra=None) -> np.ndarray:
    return add_intercept(np.concatenate([xw, pairwise_products(xw)], axis=-1))


def run_seed(seed: int, args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(seed)
    adj, labels = stochastic_block_graph(
        args.n_per, args.n_comm, args.p_in, args.p_out, rng
    )
    n = labels.size
    order = hop_order(adj)
    x = rng.normal(size=(n, args.p))

    # Fixed splits, independent of the DGP draw except through this seed's rng stream.
    perm = rng.permutation(n)
    n_test = int(round(args.test_frac * n))
    n_val = int(round(args.val_frac * n))
    test_idx = np.sort(perm[:n_test])
    val_idx = np.sort(perm[n_test : n_test + n_val])
    fit_idx = np.sort(perm[n_test + n_val :])
    train_idx = np.sort(np.concatenate([fit_idx, val_idx]))

    win_fit = windows_from_order(order, fit_idx, args.k)
    win_train = windows_from_order(order, train_idx, args.k)
    purity = window_purity(win_train, labels)

    out = {
        "seed": seed,
        "n": n,
        "purity_train_windows": purity,
        "mean_degree": float(np.mean([len(a) for a in adj])),
        "dgps": {},
    }

    for dgp in args.dgps:
        y, gamma, meta = make_outcome(dgp, x, labels, rng, args.noise)
        rec = {"meta": {k: v for k, v in meta.items() if k in ("dgp", "interaction_sd", "main_sd")}}

        # ----- local main -----
        lam = select_lambda_local(design_main, y, fit_idx, val_idx, win_fit, x)
        yhat = predict_local_ridge(design_main, y, train_idx, test_idx, win_train, x, lam)
        rec["local_main"] = {"test_mse": mse(y[test_idx], yhat), "lambda": lam}

        # ----- local pair -----
        lam = select_lambda_local(design_pair, y, fit_idx, val_idx, win_fit, x)
        yhat = predict_local_ridge(design_pair, y, train_idx, test_idx, win_train, x, lam)
        # Recovery on train nodes, window excludes the node and uses other train nodes.
        xw = x[win_train[train_idx]]
        yw = y[win_train[train_idx]]
        beta = batched_ridge(design_pair(xw), yw, lam)
        gamma_hat = beta[:, 1 + args.p :]
        rec["local_pair"] = {
            "test_mse": mse(y[test_idx], yhat),
            "lambda": lam,
            "recovery": interaction_recovery(gamma_hat, gamma[train_idx]),
        }

        # ----- local FM -----
        best_lam, best_score = LAMBDAS[0], np.inf
        for lam_try in LAMBDAS:
            xw = x[win_fit[val_idx]]
            yw = y[win_fit[val_idx]]
            w0, w, v = batched_fm(xw, yw, args.rank, lam_try, args.fm_iter, rng)
            yhat_val = fm_predict(x[val_idx], w0, w, v)
            score = mse(y[val_idx], yhat_val)
            if score < best_score:
                best_score = score
                best_lam = lam_try
        xw = x[win_train[test_idx]]
        yw = y[win_train[test_idx]]
        w0, w, v = batched_fm(xw, yw, args.rank, best_lam, args.fm_iter, rng)
        yhat = fm_predict(x[test_idx], w0, w, v)
        # Recovery windows for train nodes.
        xw = x[win_train[train_idx]]
        yw = y[win_train[train_idx]]
        w0_r, w_r, v_r = batched_fm(xw, yw, args.rank, best_lam, args.fm_iter, rng)
        gamma_hat = fm_pairwise(v_r)
        rec["local_fm"] = {
            "test_mse": mse(y[test_idx], yhat),
            "lambda": best_lam,
            "recovery": interaction_recovery(gamma_hat, gamma[train_idx]),
        }

        # ----- global main / pair / fm -----
        def select_global_ridge(design_train, y_train, design_val, y_val):
            best_lam, best = LAMBDAS[0], np.inf
            for lam_try in LAMBDAS:
                beta = global_ridge(design_train, y_train, lam_try)
                score = mse(y_val, design_val @ beta)
                if score < best:
                    best = score
                    best_lam = lam_try
            return best_lam

        d_main_fit = add_intercept(x[fit_idx])
        d_main_val = add_intercept(x[val_idx])
        lam = select_global_ridge(d_main_fit, y[fit_idx], d_main_val, y[val_idx])
        beta = global_ridge(add_intercept(x[train_idx]), y[train_idx], lam)
        yhat = add_intercept(x[test_idx]) @ beta
        rec["global_main"] = {"test_mse": mse(y[test_idx], yhat), "lambda": lam}

        def pair_design(xx):
            return add_intercept(np.concatenate([xx, pairwise_products(xx)], axis=-1))

        lam = select_global_ridge(pair_design(x[fit_idx]), y[fit_idx], pair_design(x[val_idx]), y[val_idx])
        beta = global_ridge(pair_design(x[train_idx]), y[train_idx], lam)
        yhat = pair_design(x[test_idx]) @ beta
        gamma_hat = np.repeat(beta[1 + args.p :][None, :], train_idx.size, axis=0)
        rec["global_pair"] = {
            "test_mse": mse(y[test_idx], yhat),
            "lambda": lam,
            "recovery": interaction_recovery(gamma_hat, gamma[train_idx]),
        }

        best_lam, best_score = LAMBDAS[0], np.inf
        for lam_try in LAMBDAS:
            w0, w, v = global_fm(x[fit_idx], y[fit_idx], args.rank, lam_try, args.fm_iter, rng)
            yhat_val = fm_predict(
                x[val_idx],
                np.full(val_idx.size, w0),
                np.repeat(w[None, :], val_idx.size, axis=0),
                np.repeat(v[None, :, :], val_idx.size, axis=0),
            )
            score = mse(y[val_idx], yhat_val)
            if score < best_score:
                best_score = score
                best_lam = lam_try
        w0, w, v = global_fm(x[train_idx], y[train_idx], args.rank, best_lam, args.fm_iter, rng)
        yhat = fm_predict(
            x[test_idx],
            np.full(test_idx.size, w0),
            np.repeat(w[None, :], test_idx.size, axis=0),
            np.repeat(v[None, :, :], test_idx.size, axis=0),
        )
        gamma_one = fm_pairwise(v[None, :, :])
        gamma_hat = np.repeat(gamma_one, train_idx.size, axis=0)
        rec["global_fm"] = {
            "test_mse": mse(y[test_idx], yhat),
            "lambda": best_lam,
            "recovery": interaction_recovery(gamma_hat, gamma[train_idx]),
        }

        # ----- shared modes, local amplitudes (AI4G parameterization) -----
        # Modes come from the global pairwise fit on the training nodes.
        beta_g = global_ridge(pair_design(x[train_idx]), y[train_idx], rec["global_pair"]["lambda"])
        modes = shared_modes_from_gamma(beta_g[1 + args.p :], args.rank)

        def design_shared(xw, extra):
            feats = quadratic_mode_features(xw, extra)
            return add_intercept(np.concatenate([xw, feats], axis=-1))

        lam = select_lambda_local(design_shared, y, fit_idx, val_idx, win_fit, x, modes)
        # Refit modes on the full training split, then predict test.
        beta_g = global_ridge(pair_design(x[train_idx]), y[train_idx], rec["global_pair"]["lambda"])
        modes = shared_modes_from_gamma(beta_g[1 + args.p :], args.rank)
        yhat = predict_local_ridge(design_shared, y, train_idx, test_idx, win_train, x, lam, modes)
        xw = x[win_train[train_idx]]
        yw = y[win_train[train_idx]]
        beta = batched_ridge(design_shared(xw, modes), yw, lam)
        amp = beta[:, 1 + args.p :]
        i, j = pair_index(args.p)
        gamma_hat = np.zeros((train_idx.size, i.size))
        for rr in range(args.rank):
            gamma_hat += amp[:, rr][:, None] * (modes[i, rr] * modes[j, rr])[None, :]
        rec["shared_lr"] = {
            "test_mse": mse(y[test_idx], yhat),
            "lambda": lam,
            "recovery": interaction_recovery(gamma_hat, gamma[train_idx]),
        }

        out["dgps"][dgp] = rec
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if arr.size > 1 else 0.0)


def paired_delta(a: list[float], b: list[float]) -> dict:
    """a - b, positive means a is larger."""
    d = np.asarray(a) - np.asarray(b)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if d.size > 1 else 0.0
    t = mean / (sd / np.sqrt(d.size)) if sd > 1e-12 else float("inf")
    return {"mean": mean, "std": sd, "t": float(t), "n": int(d.size)}


def summarize(runs: list[dict], dgps: list[str]) -> dict:
    models = ["local_main", "local_pair", "local_fm", "global_main", "global_pair", "global_fm", "shared_lr"]
    summary = {"n_seeds": len(runs), "purity": _mean_std([r["purity_train_windows"] for r in runs]), "dgps": {}}
    for dgp in dgps:
        block = {"mse": {}, "recovery": {}, "contrasts": {}}
        for m in models:
            block["mse"][m] = _mean_std([r["dgps"][dgp][m]["test_mse"] for r in runs])
            if "recovery" in runs[0]["dgps"][dgp][m]:
                block["recovery"][m] = {
                    key: _mean_std([r["dgps"][dgp][m]["recovery"][key] for r in runs])
                    for key in ("pearson_pooled", "pearson_node_mean", "sign_accuracy", "rmse", "mean_abs_hat", "mean_abs_true")
                }
        mse_fm = [r["dgps"][dgp]["local_fm"]["test_mse"] for r in runs]
        block["contrasts"]["local_main_minus_local_fm"] = paired_delta(
            [r["dgps"][dgp]["local_main"]["test_mse"] for r in runs], mse_fm
        )
        block["contrasts"]["global_fm_minus_local_fm"] = paired_delta(
            [r["dgps"][dgp]["global_fm"]["test_mse"] for r in runs], mse_fm
        )
        block["contrasts"]["global_pair_minus_local_fm"] = paired_delta(
            [r["dgps"][dgp]["global_pair"]["test_mse"] for r in runs], mse_fm
        )
        block["contrasts"]["local_pair_minus_local_fm"] = paired_delta(
            [r["dgps"][dgp]["local_pair"]["test_mse"] for r in runs], mse_fm
        )
        block["contrasts"]["shared_lr_minus_local_fm"] = paired_delta(
            [r["dgps"][dgp]["shared_lr"]["test_mse"] for r in runs], mse_fm
        )
        summary["dgps"][dgp] = block
    return summary


def format_summary(summary: dict) -> str:
    lines = []
    lines.append(f"seeds: {summary['n_seeds']}")
    mu, sd = summary["purity"]
    lines.append(f"window purity: {mu:.3f} ± {sd:.3f}")
    for dgp, block in summary["dgps"].items():
        lines.append("")
        lines.append(f"## {dgp}")
        lines.append("test MSE")
        for m, (mu, sd) in block["mse"].items():
            lines.append(f"  {m:12s}  {mu:.4f} ± {sd:.4f}")
        lines.append("recovery")
        for m, rec in block["recovery"].items():
            pmu, psd = rec["pearson_pooled"]
            smu, ssd = rec["sign_accuracy"]
            rmu, rsd = rec["rmse"]
            amu, asd = rec["mean_abs_hat"]
            tmu, tsd = rec["mean_abs_true"]
            lines.append(
                f"  {m:12s}  pearson {pmu:.3f} ± {psd:.3f}  sign {smu:.3f} ± {ssd:.3f}  "
                f"rmse {rmu:.3f} ± {rsd:.3f}  mean|g| {amu:.3f} ± {asd:.3f}  true|g| {tmu:.3f}"
            )
        lines.append("contrasts (positive: local_fm has lower test MSE)")
        for name, c in block["contrasts"].items():
            lines.append(f"  {name}: {c['mean']:.4f} ± {c['std']:.4f}  t={c['t']:.2f}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--n-per", type=int, default=200)
    p.add_argument("--n-comm", type=int, default=4)
    p.add_argument("--p", type=int, default=16)
    p.add_argument("--k", type=int, default=56)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--p-in", type=float, default=0.45)
    p.add_argument("--p-out", type=float, default=0.001)
    p.add_argument("--noise", type=float, default=0.55)
    p.add_argument("--test-frac", type=float, default=0.25)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--fm-iter", type=int, default=12)
    p.add_argument(
        "--dgps",
        nargs="+",
        default=["vary_sign", "module_switch", "constant", "high_rank", "null"],
    )
    p.add_argument("--out", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    runs = []
    for s in range(args.seed0, args.seed0 + args.seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args))
    summary = summarize(runs, list(args.dgps))
    summary["seconds"] = time.time() - t0
    summary["args"] = vars(args)
    text = format_summary(summary)
    text += f"\nseconds: {summary['seconds']:.1f}\n"
    print(text)
    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(text)
    payload = {"summary": summary, "runs": runs}
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2, default=_json_default))
    print(f"wrote {out_dir}")


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(type(obj))


if __name__ == "__main__":
    main()
