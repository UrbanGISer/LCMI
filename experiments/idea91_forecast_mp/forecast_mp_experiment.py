#!/usr/bin/env python3
"""Idea #91 — Forecasting Message Passing.

AI4G #91 asks whether a learned map

    H_{t+k} = F_theta(H_t, Z_k, k),
    Z_k = (P X, P^2 X, P^4 X, P^8 X)

can replace many message-passing steps, with optional state, information,
and composition losses.

Three targets, same graph, matched sparse-matvec budgets:

  linear      y is a linear readout of a long-range diffusion of X.
              Any method whose inputs are polynomial summaries of X lives
              in a Krylov space. The closed-form / Chebyshev / CG filter
              is the right baseline. A learned residual cannot add span.

  smooth      y is a smooth nonlinear function of that same diffusion.
              Learning can beat a linear filter. The competitor is SIGN
              (MLP on precomputed powers), not a new propagator.

  recur       y is a readout of a fixed nonlinear K-step recurrence
              H <- tanh(a P H + b H). This is the setting where skipping
              steps could help: the intermediate nonlinear states are not
              linear summaries. The forecaster is given the true early
              state H_t plus Z_k and asked to predict y and H_K.

Cost counts applications of sparse P to an (n, d) block. Precomputation
of Z_k is included. MLP flops are ignored, which favours the forecaster.

CPU. Writes results/summary.md and results/runs.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Graph, features, splits
# ---------------------------------------------------------------------------

def grid_graph(side: int):
    n = side * side
    rows, cols = [], []
    for r in range(side):
        for c in range(side):
            i = r * side + c
            if c + 1 < side:
                rows += [i, i + 1]
                cols += [i + 1, i]
            if r + 1 < side:
                rows += [i, i + side]
                cols += [i + side, i]
    A = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, n)
    )
    deg = np.asarray(A.sum(1)).ravel()
    dinv = 1.0 / np.sqrt(deg)
    P = sparse.diags(dinv) @ A @ sparse.diags(dinv)
    return P.tocsr(), n


def make_features(side, rng, d=4):
    n = side * side
    xs = np.linspace(0, 1, side)
    uu, vv = np.meshgrid(xs, xs)
    u, v = uu.ravel(), vv.ravel()
    X = rng.normal(size=(n, d))
    X[:, 0] = np.sin(2 * np.pi * u) + 0.35 * np.cos(4 * np.pi * v) + 0.35 * X[:, 0]
    X[:, 1] = np.cos(2 * np.pi * v) + 0.35 * np.sin(4 * np.pi * u) + 0.35 * X[:, 1]
    X = (X - X.mean(0)) / X.std(0)
    return X.astype(np.float64)


def make_split(n, rng, n_train, n_val):
    idx = rng.permutation(n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def standardize_from_train(y, train):
    mu, sd = float(y[train].mean()), float(y[train].std())
    return (y - mu) / sd


def power_features(P, X, K):
    feats = [np.asarray(X, dtype=np.float64)]
    H = feats[0]
    for _ in range(K):
        H = P @ H
        feats.append(np.asarray(H, dtype=np.float64))
    return feats


def exact_ppr(P, X, alpha):
    n = P.shape[0]
    A = (sparse.eye(n, format="csr") - alpha * P).toarray()
    return np.linalg.solve(A, (1.0 - alpha) * X)


def ppr_power(P, X, alpha, K):
    Z = X.copy()
    out = [Z]
    for _ in range(K):
        Z = (1.0 - alpha) * X + alpha * (P @ Z)
        out.append(Z)
    return out


def cg_solve(P, B, alpha, max_iter):
    """CG for (I - alpha P) Z = B. One matvec per iteration. hist[k] after k steps."""
    Z = np.zeros_like(B)
    R = B.copy()
    Dir = R.copy()
    rs = np.sum(R * R, axis=0)
    hist = [Z.copy()]
    for _ in range(max_iter):
        ADir = Dir - alpha * (P @ Dir)
        denom = np.sum(Dir * ADir, axis=0)
        denom = np.where(np.abs(denom) < 1e-18, 1e-18, denom)
        step = rs / denom
        Z = Z + Dir * step
        R = R - ADir * step
        rs_new = np.sum(R * R, axis=0)
        hist.append(Z.copy())
        beta = rs_new / np.where(rs < 1e-30, 1e-30, rs)
        Dir = R + Dir * beta
        rs = rs_new
    return hist


def chebyshev_iterates(P, B, alpha, lmin, lmax, n_iter):
    theta = 0.5 * (lmax + lmin)
    delta = 0.5 * (lmax - lmin)
    sigma = theta / delta
    rho = 1.0 / sigma
    Z = np.zeros_like(B)
    R = B.copy()
    D = R / theta
    hist = []
    for _ in range(n_iter):
        Z = Z + D
        AD = D - alpha * (P @ D)
        R = R - AD
        hist.append(Z.copy())
        rho_new = 1.0 / (2.0 * sigma - rho)
        D = (rho_new * rho) * D + (2.0 * rho_new / delta) * R
        rho = rho_new
    return hist


def spectrum_bounds(P, alpha):
    hi = float(eigsh(P, k=1, which="LA", return_eigenvectors=False)[0])
    lo = float(eigsh(P, k=1, which="SA", return_eigenvectors=False)[0])
    a = 1.0 - alpha * hi
    b = 1.0 - alpha * lo
    lmin, lmax = (a, b) if a < b else (b, a)
    pad = 1e-3 * (lmax - lmin + 1e-6)
    return max(lmin - pad, 1e-4), lmax + pad


def nonlinear_recurrence(P, X, K, a=1.3, b=0.25):
    """Fixed nonlinear message passing. states[k] is after k steps. Width 2."""
    H = np.asarray(X[:, :2], dtype=np.float64).copy()
    states = [H]
    for _ in range(K):
        H = np.tanh(a * (P @ H) + b * H)
        states.append(H)
    return states


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------

def ridge_fit_predict(F, y, train, test, lam=1e-2):
    F = np.asarray(F, dtype=np.float64)
    Ftr = F[train]
    mu, sd = Ftr.mean(0), Ftr.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (F - mu) / sd
    Ztr = np.concatenate([Z[train], np.ones((len(train), 1))], 1)
    A = Ztr.T @ Ztr
    A.flat[:: A.shape[0] + 1] += lam
    A[-1, -1] -= lam
    w = np.linalg.solve(A, Ztr.T @ y[train])
    pred = np.concatenate([Z, np.ones((F.shape[0], 1))], 1) @ w
    mse = float(np.mean((pred[test] - y[test]) ** 2))
    return pred, mse


class MLP(nn.Module):
    def __init__(self, din, hidden=64, dout=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(din, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, dout),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(F, y, train, val, seed, epochs=220, hidden=64, lr=1e-2,
              weight_decay=1e-4, patience=28, dout=1):
    torch.manual_seed(seed)
    F = np.asarray(F, dtype=np.float64)
    mu, sd = F[train].mean(0), F[train].std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = ((F - mu) / sd).astype(np.float32)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y2 = y[:, None]
    else:
        y2 = y
    model = MLP(Z.shape[1], hidden=hidden, dout=y2.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Zt = torch.from_numpy(Z)
    yt = torch.from_numpy(y2.astype(np.float32))
    tr = torch.from_numpy(np.asarray(train))
    va = torch.from_numpy(np.asarray(val))
    best, best_val, bad = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(Zt[tr])
        loss = torch.mean((pred - yt[tr]) ** 2)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = float(torch.mean((model(Zt[va]) - yt[va]) ** 2))
        if v < best_val - 1e-5:
            best_val, bad = v, 0
            best = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best is not None:
        model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        pred = model(Zt).numpy().astype(np.float64)
    if dout == 1 and y.ndim == 1:
        return pred[:, 0]
    return pred


def mse_on(pred, y, idx):
    return float(np.mean((pred[idx] - y[idx]) ** 2))


def train_mlp_embed(X, y, train, val, seed, hidden=32, epochs=180):
    torch.manual_seed(seed)
    mu, sd = X[train].mean(0), X[train].std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = ((X - mu) / sd).astype(np.float32)

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(X.shape[1], hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.head = nn.Linear(hidden, 1)

        def embed(self, x):
            return torch.relu(self.fc2(torch.relu(self.fc1(x))))

        def forward(self, x):
            return self.head(self.embed(x)).squeeze(-1)

    model = Enc()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    Zt = torch.from_numpy(Z)
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    tr = torch.from_numpy(np.asarray(train))
    va = torch.from_numpy(np.asarray(val))
    best, best_val, bad = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(Zt[tr]) - yt[tr]) ** 2)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = float(torch.mean((model(Zt[va]) - yt[va]) ** 2))
        if v < best_val - 1e-5:
            best_val, bad = v, 0
            best = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 22:
                break
    if best is not None:
        model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        H = model.embed(Zt).numpy().astype(np.float64)
    return H


def residual_r2(y, pred, extra, fit_idx, score_idx, lam=1e-1):
    """Held-out fraction of the forecast residual that `extra` still explains."""
    base = float(np.mean((y[score_idx] - pred[score_idx]) ** 2))
    if base < 1e-12:
        return 0.0
    F = np.concatenate([pred[:, None], np.asarray(extra, dtype=np.float64)], 1)
    mu, sd = F[fit_idx].mean(0), F[fit_idx].std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (F - mu) / sd
    Ztr = np.concatenate([Z[fit_idx], np.ones((len(fit_idx), 1))], 1)
    A = Ztr.T @ Ztr
    A.flat[:: A.shape[0] + 1] += lam
    A[-1, -1] -= lam
    w = np.linalg.solve(A, Ztr.T @ y[fit_idx])
    pred2 = np.concatenate([Z[score_idx], np.ones((len(score_idx), 1))], 1) @ w
    after = float(np.mean((pred2 - y[score_idx]) ** 2))
    return float(max(0.0, (base - after) / base))


def dyadic(powers, m):
    hops = [h for h in (1, 2, 4, 8, 16) if h <= m and h < len(powers)]
    return np.concatenate([powers[h] for h in hops], 1), (max(hops) if hops else 0)


# ---------------------------------------------------------------------------
# One seed
# ---------------------------------------------------------------------------

def run_seed(seed, side, alpha, K_lin, K_rec, budgets, smoke=False):
    rng = np.random.default_rng(seed)
    P, n = grid_graph(side)
    X = make_features(side, rng, d=4)
    if smoke:
        train, val, test = make_split(n, rng, max(80, n // 4), max(40, n // 8))
    else:
        train, val, test = make_split(n, rng, 360, 120)

    Z_exact = exact_ppr(P, X, alpha)
    noise = 0.15
    y_lin = standardize_from_train(
        Z_exact[:, 0] + rng.normal(scale=noise, size=n), train
    )
    y_smooth = standardize_from_train(
        np.sin(2.2 * Z_exact[:, 0]) + 0.45 * (Z_exact[:, 1] ** 2) + 0.25 * X[:, 2]
        + rng.normal(scale=noise, size=n),
        train,
    )
    states = nonlinear_recurrence(P, X, K_rec)
    y_rec = standardize_from_train(
        states[K_rec][:, 0] + rng.normal(scale=0.10, size=n), train
    )

    lmin, lmax = spectrum_bounds(P, alpha)
    kappa = lmax / lmin
    rhs = (1.0 - alpha) * X
    ppr_hist = ppr_power(P, X, alpha, K_lin)
    cg_hist = cg_solve(P, rhs, alpha, K_lin)
    ch_hist = chebyshev_iterates(P, rhs, alpha, lmin, lmax, K_lin)

    def rel_err(Z):
        return float(np.linalg.norm(Z - Z_exact) / (np.linalg.norm(Z_exact) + 1e-12))

    solver_power = [rel_err(Z) for Z in ppr_hist]
    solver_cg = [rel_err(Z) for Z in cg_hist]
    solver_cheby = [rel_err(np.zeros_like(X))] + [rel_err(Z) for Z in ch_hist]

    def steps_to(curve, thr):
        for i, e in enumerate(curve):
            if e <= thr:
                return i
        return len(curve)

    max_pow = max(K_lin, K_rec, max(budgets))
    powers = power_features(P, X, max_pow)

    R = {}

    def put(name, matvecs, **kwargs):
        item = {"matvecs": matvecs}
        item.update(kwargs)
        R[name] = item

    # no graph
    put("ridge-X", 0,
        mse_lin=ridge_fit_predict(X, y_lin, train, test)[1],
        mse_smooth=ridge_fit_predict(X, y_smooth, train, test)[1],
        mse_recur=ridge_fit_predict(X, y_rec, train, test)[1])

    # closed-form diffusion
    put("ppr-exact-ridge", -1,
        mse_lin=ridge_fit_predict(Z_exact, y_lin, train, test)[1],
        mse_smooth=ridge_fit_predict(Z_exact, y_smooth, train, test)[1])
    put("ppr-exact-mlp", -1,
        mse_lin=mse_on(train_mlp(Z_exact, y_lin, train, val, seed), y_lin, test),
        mse_smooth=mse_on(train_mlp(Z_exact, y_smooth, train, val, seed + 1), y_smooth, test))

    # full nonlinear recurrence
    put("recur-full", K_rec,
        mse_recur=ridge_fit_predict(states[K_rec], y_rec, train, test)[1])

    H_s = train_mlp_embed(X, y_smooth, train, val, seed + 2)
    H_l = train_mlp_embed(X, y_lin, train, val, seed + 3)

    for m in budgets:
        # linear / smooth, budget m
        Fsign = np.concatenate(powers[: m + 1], 1)
        put(f"sign-linear-m{m}", m,
            mse_lin=ridge_fit_predict(Fsign, y_lin, train, test, lam=1e-1)[1],
            mse_smooth=ridge_fit_predict(Fsign, y_smooth, train, test, lam=1e-1)[1],
            mse_recur=ridge_fit_predict(Fsign, y_rec, train, test, lam=1e-1)[1])
        put(f"sign-mlp-m{m}", m,
            mse_lin=mse_on(train_mlp(Fsign, y_lin, train, val, seed + 10 + m), y_lin, test),
            mse_smooth=mse_on(train_mlp(Fsign, y_smooth, train, val, seed + 20 + m), y_smooth, test),
            mse_recur=mse_on(train_mlp(Fsign, y_rec, train, val, seed + 30 + m, hidden=96), y_rec, test))
        put(f"sgc-m{m}", m,
            mse_lin=ridge_fit_predict(powers[m], y_lin, train, test)[1],
            mse_smooth=ridge_fit_predict(powers[m], y_smooth, train, test)[1])

        Zcg = cg_hist[min(m, len(cg_hist) - 1)]
        put(f"cg-ridge-m{m}", m,
            mse_lin=ridge_fit_predict(Zcg, y_lin, train, test)[1],
            mse_smooth=ridge_fit_predict(Zcg, y_smooth, train, test)[1])
        put(f"cg-mlp-m{m}", m,
            mse_lin=mse_on(train_mlp(Zcg, y_lin, train, val, seed + 40 + m), y_lin, test),
            mse_smooth=mse_on(train_mlp(Zcg, y_smooth, train, val, seed + 50 + m), y_smooth, test))

        Zch = ch_hist[min(m, len(ch_hist)) - 1]
        put(f"cheby-ridge-m{m}", m,
            mse_lin=ridge_fit_predict(Zch, y_lin, train, test)[1])

        # Krylov ridge + learned residual, linear target
        base, base_mse = ridge_fit_predict(Fsign, y_lin, train, test, lam=1e-1)
        resid_hat = train_mlp(Fsign, y_lin - base, train, val, seed + 60 + m)
        put(f"krylov-residual-m{m}", m,
            mse_lin=mse_on(base + resid_hat, y_lin, test),
            base_mse_lin=base_mse)

        # APPNP / GPR-GNN on a learned embedding
        Zapp = H_s.copy()
        Zapp_l = H_l.copy()
        for _ in range(m):
            Zapp = (1.0 - alpha) * H_s + alpha * (P @ Zapp)
            Zapp_l = (1.0 - alpha) * H_l + alpha * (P @ Zapp_l)
        put(f"appnp-m{m}", m,
            mse_lin=ridge_fit_predict(Zapp_l, y_lin, train, test)[1],
            mse_smooth=ridge_fit_predict(Zapp, y_smooth, train, test)[1])
        Fgpr = np.concatenate(power_features(P, H_s, m), 1)
        Fgpr_l = np.concatenate(power_features(P, H_l, m), 1)
        put(f"gpr-m{m}", m,
            mse_lin=ridge_fit_predict(Fgpr_l, y_lin, train, test, lam=1e-1)[1],
            mse_smooth=ridge_fit_predict(Fgpr, y_smooth, train, test, lam=1e-1)[1])

        # AI4G forecaster on the smooth task: H_t linear, Z dyadic, task MLP
        Zd, hop = dyadic(powers, m)
        Ht = powers[min(2, m)]
        Ffore = np.concatenate([X, Ht, Zd], 1)
        put(f"forecast-smooth-m{m}", max(m, hop),
            mse_lin=mse_on(train_mlp(Ffore, y_lin, train, val, seed + 70 + m), y_lin, test),
            mse_smooth=mse_on(train_mlp(Ffore, y_smooth, train, val, seed + 80 + m), y_smooth, test))

        # nonlinear recurrence, truncated run
        if m <= K_rec:
            put(f"recur-run-m{m}", m,
                mse_recur=ridge_fit_predict(states[m], y_rec, train, test)[1])

        # forecaster on the recurrence: true early state + dyadic Z, predict y
        t_hop = 2 if m >= 2 else m
        # cost: t_hop nonlinear steps to form H_t, plus hops to build Z.
        # Z is computed from X, independent of the nonlinear run, so cost adds.
        Zd, hop = dyadic(powers, m)
        feat = np.concatenate([states[t_hop], Zd], 1)
        cost = t_hop + hop
        pred_task = train_mlp(feat, y_rec, train, val, seed + 90 + m, hidden=96)
        # state forecast then ridge readout; state loss + task via predicting H_K
        Hhat = train_mlp(feat, states[K_rec], train, val, seed + 100 + m, hidden=96, dout=2)
        pred_state, mse_state_readout = ridge_fit_predict(Hhat, y_rec, train, test)
        # task + distillation: MLP trained on labels and, separately, a version
        # whose features are augmented by a state prediction is already Hhat.
        # Distilled SIGN: SIGN features, but the MLP is trained to match y only
        # is sign-mlp. Distillation from the full state:
        pred_distill_state = train_mlp(Fsign, states[K_rec], train, val, seed + 110 + m, hidden=96, dout=2)
        _, mse_distill = ridge_fit_predict(pred_distill_state, y_rec, train, test)
        put(f"forecast-recur-m{m}", cost,
            mse_recur=mse_on(pred_task, y_rec, test),
            state_readout=mse_state_readout,
            state_rel=float(np.linalg.norm(Hhat[test] - states[K_rec][test])
                            / (np.linalg.norm(states[K_rec][test]) + 1e-12)),
            info_left=residual_r2(y_rec, pred_task, states[K_rec], val, test))
        put(f"distill-sign-m{m}", m,
            mse_recur=mse_distill,
            state_rel=float(np.linalg.norm(pred_distill_state[test] - states[K_rec][test])
                            / (np.linalg.norm(states[K_rec][test]) + 1e-12)))

    # full-hop linear references
    put("sgc-full", K_lin,
        mse_lin=ridge_fit_predict(powers[K_lin], y_lin, train, test)[1])
    Ffull = np.concatenate(powers[: K_rec + 1], 1)
    put("sign-mlp-full", K_rec,
        mse_recur=mse_on(train_mlp(Ffull, y_rec, train, val, seed + 120, hidden=96), y_rec, test),
        mse_smooth=mse_on(train_mlp(np.concatenate(powers[: max(budgets) + 1], 1), y_smooth, train, val, seed + 121), y_smooth, test))

    # composition on the recurrence: one shared jump net, gaps 4 and 8
    comp = composition_check(states, powers, train, val, seed, K_rec, smoke=smoke)

    return {
        "seed": seed,
        "kappa": kappa,
        "steps_power": steps_to(solver_power, 1e-3),
        "steps_cg": steps_to(solver_cg, 1e-3),
        "steps_cheby": steps_to(solver_cheby, 1e-3),
        "power_err_at_K": solver_power[K_lin],
        "solver_power": solver_power,
        "solver_cg": solver_cg,
        "solver_cheby": solver_cheby,
        "results": R,
        "composition": comp,
    }


def composition_check(states, powers, train, val, seed, K_rec, smoke=False):
    """Learn F(H_t, Z, k) -> H_{t+k} and compare a direct gap-8 jump with two gap-4 jumps."""
    if K_rec < 8:
        return {"skipped": True}
    Z, _ = dyadic(powers, 8)
    # pairs (t, k)
    pairs = []
    for t in (0, 2, 4):
        for k in (2, 4):
            if t + k <= K_rec:
                pairs.append((t, k))
    width = states[0].shape[1]

    def pack_stats(H):
        mu, sd = H[train].mean(0), H[train].std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        return mu, sd

    # shared scales from states[2] and Z
    smu, ssd = pack_stats(states[2])
    zmu, zsd = pack_stats(Z)

    def pack(H):
        Hs = ((H - smu) / ssd).astype(np.float32)
        Zs = ((Z - zmu) / zsd).astype(np.float32)
        return np.concatenate([Hs, Zs], 1)

    torch.manual_seed(seed + 5)
    din = width + Z.shape[1]
    model = MLP(din + 1, hidden=64, dout=width)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    packed = []
    for t, k in pairs:
        Fin = torch.from_numpy(pack(states[t]))
        tgt = torch.from_numpy(((states[t + k] - smu) / ssd).astype(np.float32))
        packed.append((k, Fin, tgt))
    tr = torch.from_numpy(np.asarray(train))
    va = torch.from_numpy(np.asarray(val))
    epochs = 60 if smoke else 160
    best, best_val, bad = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = 0.0
        for k, Fin, tgt in packed:
            kk = torch.full((Fin.shape[0], 1), k / 8.0)
            pred = model(torch.cat([Fin, kk], 1))
            loss = loss + torch.mean((pred[tr] - tgt[tr]) ** 2)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = 0.0
            for k, Fin, tgt in packed:
                kk = torch.full((Fin.shape[0], 1), k / 8.0)
                v += float(torch.mean((model(torch.cat([Fin, kk], 1))[va] - tgt[va]) ** 2))
        if v < best_val - 1e-5:
            best_val, bad = v, 0
            best = {k_: t_.detach().clone() for k_, t_ in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    if best is not None:
        model.load_state_dict(best)
    model.eval()

    def jump(H, k):
        Fin = torch.from_numpy(pack(H))
        kk = torch.full((Fin.shape[0], 1), k / 8.0)
        with torch.no_grad():
            out = model(torch.cat([Fin, kk], 1)).numpy().astype(np.float64)
        return out * ssd + smu

    H0 = states[0]
    direct = jump(H0, 8)
    mid = jump(H0, 4)
    composed = jump(mid, 4)
    target = states[8]

    def rel(a, b):
        return float(np.linalg.norm(a[val] - b[val]) / (np.linalg.norm(b[val]) + 1e-12))

    return {
        "skipped": False,
        "direct_vs_teacher": rel(direct, target),
        "composed_vs_teacher": rel(composed, target),
        "composed_vs_direct": rel(composed, direct),
    }


# ---------------------------------------------------------------------------
# Aggregate and report
# ---------------------------------------------------------------------------

def mean_sd(xs):
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return float("nan"), float("nan")
    if a.size == 1:
        return float(a[0]), 0.0
    return float(a.mean()), float(a.std(ddof=1))


def paired_t(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mu = float(d.mean())
    if len(d) < 2:
        return mu, float("nan")
    sd = float(d.std(ddof=1))
    if sd < 1e-15:
        return mu, 0.0 if mu == 0 else float("inf")
    return mu, mu / (sd / math.sqrt(len(d)))


METRICS = ("mse_lin", "mse_smooth", "mse_recur", "base_mse_lin", "state_rel",
           "state_readout", "info_left")


def aggregate(runs, budgets):
    keys = sorted({k for r in runs for k in r["results"]})
    methods = {}
    for key in keys:
        methods[key] = {"matvecs": runs[0]["results"].get(key, {}).get("matvecs")}
        for metric in METRICS:
            vals = [r["results"][key][metric] for r in runs
                    if key in r["results"] and metric in r["results"][key]
                    and r["results"][key][metric] is not None]
            if vals:
                mu, sd = mean_sd(vals)
                methods[key][metric] = {"mean": mu, "sd": sd, "n": len(vals), "vals": vals}
    steps = {}
    for name in ("steps_power", "steps_cg", "steps_cheby", "kappa", "power_err_at_K"):
        mu, sd = mean_sd([r[name] for r in runs])
        steps[name] = {"mean": mu, "sd": sd}
    comp = {}
    for name in ("direct_vs_teacher", "composed_vs_teacher", "composed_vs_direct"):
        vals = [r["composition"][name] for r in runs if name in r["composition"]]
        if vals:
            mu, sd = mean_sd(vals)
            comp[name] = {"mean": mu, "sd": sd, "n": len(vals), "vals": vals}
    solver = {}
    for name in ("solver_power", "solver_cg", "solver_cheby"):
        curves = np.array([r[name] for r in runs], dtype=np.float64)
        solver[name] = curves.mean(0).tolist()
    return methods, steps, comp, solver


def fmt(item):
    if not item:
        return "—"
    return f"{item['mean']:.4f} ± {item['sd']:.4f}"


def write_summary(path, methods, steps, comp, budgets, n_seeds, elapsed, meta):
    lines = []
    lines.append("# Idea 91 experiment summary")
    lines.append("")
    lines.append(
        f"seeds={n_seeds}  grid={meta['side']}x{meta['side']}  alpha={meta['alpha']}  "
        f"K_lin={meta['K_lin']}  K_rec={meta['K_rec']}  elapsed_sec={elapsed:.1f}"
    )
    lines.append("")
    lines.append("## Linear solve: steps to relative state error 1e-3")
    lines.append("")
    lines.append(f"- kappa(I - alpha P) = {steps['kappa']['mean']:.2f} ± {steps['kappa']['sd']:.2f}")
    lines.append(f"- power iteration: {steps['steps_power']['mean']:.1f} ± {steps['steps_power']['sd']:.1f}")
    lines.append(f"- CG: {steps['steps_cg']['mean']:.1f} ± {steps['steps_cg']['sd']:.1f}")
    lines.append(f"- Chebyshev: {steps['steps_cheby']['mean']:.1f} ± {steps['steps_cheby']['sd']:.1f}")
    ratio = steps['steps_power']['mean'] / max(steps['steps_cheby']['mean'], 1e-9)
    lines.append(f"- power/Chebyshev step ratio: {ratio:.2f}")
    lines.append(f"- 1/sqrt(1-alpha) = {1.0 / math.sqrt(1.0 - meta['alpha']):.2f}; sqrt(kappa) = {math.sqrt(steps['kappa']['mean']):.2f}")
    lines.append("")
    lines.append("## Test MSE")
    lines.append("")
    lines.append("| method | matvecs | linear | smooth nonlinear | recurrence | info_left |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key in sorted(methods):
        item = methods[key]
        lines.append(
            f"| {key} | {item.get('matvecs')} | {fmt(item.get('mse_lin'))} | "
            f"{fmt(item.get('mse_smooth'))} | {fmt(item.get('mse_recur'))} | "
            f"{fmt(item.get('info_left'))} |"
        )
    lines.append("")
    if comp:
        lines.append("## Composition on the recurrence, gap 8")
        lines.append("")
        for k, v in comp.items():
            lines.append(f"- {k}: {v['mean']:.4f} ± {v['sd']:.4f}")
        lines.append("")

    lines.append("## Paired contrasts")
    lines.append("")
    lines.append("Positive mean diff means the first method has higher MSE (worse).")
    lines.append("")
    lines.append("| contrast | mean diff | t |")
    lines.append("|---|---:|---:|")

    def vals(key, metric):
        return methods[key][metric]["vals"]

    contrasts = []
    for m in budgets:
        pairs = [
            (f"krylov-residual-m{m}", "mse_lin", f"sign-linear-m{m}", "mse_lin"),
            (f"sign-mlp-m{m}", "mse_lin", f"sign-linear-m{m}", "mse_lin"),
            (f"forecast-smooth-m{m}", "mse_smooth", f"sign-mlp-m{m}", "mse_smooth"),
            (f"forecast-smooth-m{m}", "mse_lin", f"sign-linear-m{m}", "mse_lin"),
            (f"cg-mlp-m{m}", "mse_smooth", f"sign-mlp-m{m}", "mse_smooth"),
            (f"gpr-m{m}", "mse_smooth", f"sign-mlp-m{m}", "mse_smooth"),
            (f"appnp-m{m}", "mse_lin", f"cg-ridge-m{m}", "mse_lin"),
            (f"forecast-recur-m{m}", "mse_recur", f"sign-mlp-m{m}", "mse_recur"),
            (f"forecast-recur-m{m}", "mse_recur", f"recur-run-m{m}", "mse_recur"),
            (f"distill-sign-m{m}", "mse_recur", "recur-full", "mse_recur"),
            (f"sign-mlp-m{m}", "mse_recur", "recur-full", "mse_recur"),
            (f"cg-ridge-m{m}", "mse_lin", "ppr-exact-ridge", "mse_lin"),
        ]
        for a, ma, b, mb in pairs:
            if a in methods and b in methods and ma in methods[a] and mb in methods[b]:
                mu, t = paired_t(vals(a, ma), vals(b, mb))
                contrasts.append((f"{a}.{ma} - {b}.{mb}", mu, t))
    # forecast vs running the recurrence at the same raw step count is not
    # matched cost; also compare forecast at its own cost against recur-run
    # at the largest budget not exceeding that cost, done below if present.
    for name, mu, t in contrasts:
        lines.append(f"| {name} | {mu:.4f} | {t:.2f} |")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return contrasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--side", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.90)
    parser.add_argument("--K-lin", type=int, default=48)
    parser.add_argument("--K-rec", type=int, default=16)
    parser.add_argument("--budgets", type=str, default="4,8,16")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=str, default=os.path.join(os.path.dirname(__file__), "results"))
    args = parser.parse_args()
    if args.smoke:
        args.seeds = 1
        args.side = 16
        args.K_lin = 20
        args.K_rec = 8
        args.budgets = "4,8"

    budgets = [int(x) for x in args.budgets.split(",")]
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    t0 = time.time()
    runs = []
    for s in range(args.seeds):
        ts = time.time()
        run = run_seed(1000 + s, args.side, args.alpha, args.K_lin, args.K_rec, budgets, smoke=args.smoke)
        runs.append(run)
        print(
            f"seed {s}: kappa={run['kappa']:.2f}  "
            f"steps power/cg/cheby={run['steps_power']}/{run['steps_cg']}/{run['steps_cheby']}  "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )
    elapsed = time.time() - t0
    methods, steps, comp, solver = aggregate(runs, budgets)
    meta = {"side": args.side, "alpha": args.alpha, "K_lin": args.K_lin, "K_rec": args.K_rec}
    summary_path = os.path.join(args.out, "summary.md")
    contrasts = write_summary(summary_path, methods, steps, comp, budgets, args.seeds, elapsed, meta)

    def strip(methods):
        out = {}
        for k, item in methods.items():
            out[k] = {"matvecs": item.get("matvecs")}
            for metric in METRICS:
                if metric in item:
                    out[k][metric] = {kk: vv for kk, vv in item[metric].items() if kk != "vals"}
        return out

    payload = {
        "elapsed_sec": elapsed,
        "seeds": args.seeds,
        **meta,
        "budgets": budgets,
        "steps": steps,
        "composition": {k: {kk: vv for kk, vv in v.items() if kk != "vals"} for k, v in comp.items()},
        "solver_mean": solver,
        "methods": strip(methods),
        "contrasts": [{"name": n, "diff": mu, "t": t} for n, mu, t in contrasts],
        "runs": [
            {
                "seed": r["seed"],
                "kappa": r["kappa"],
                "steps_power": r["steps_power"],
                "steps_cg": r["steps_cg"],
                "steps_cheby": r["steps_cheby"],
                "results": r["results"],
                "composition": r["composition"],
            }
            for r in runs
        ],
    }
    with open(os.path.join(args.out, "runs.json"), "w") as f:
        json.dump(payload, f)
    print(f"wrote {summary_path} in {elapsed:.1f}s", flush=True)
    for name, mu, t in contrasts:
        if any(tag in name for tag in ("m8", "m16", "recur-full")):
            print(f"  {name}: diff={mu:.4f} t={t:.2f}")


if __name__ == "__main__":
    main()
