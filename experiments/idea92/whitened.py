"""Does whitening by the teacher's FULL error covariance rescue the idea?

Per-node inverse-variance weighting assumes the teacher's errors are independent
across nodes.  For a local-smoothing teacher they are not: theta_hat = S y is a
linear smoother of the labelled outcomes, so

    Cov(theta_hat_.j) = S_j diag(sigma^2) S_j^T  =:  Sigma_j

is dense and strongly autocorrelated, and it is computable in closed form from the
same fit that produces the point estimates.  The statistically correct supervision
loss is then the Mahalanobis form

    L_teacher = sum_j (theta^S_.j - theta_hat_.j)^T (Sigma_j + tau I)^{-1} (theta^S_.j - theta_hat_.j)

rather than a diagonally weighted squared error.  This script adds that arm.

Note what whitening can and cannot do: it is still a pure second-moment correction,
so it addresses the variance component of the teacher's error and leaves the
smoothing bias untouched.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from teacher_sim import (D, VCGNN, fourier_features, local_teacher, make_data,
                         normalise, select_bandwidth, teacher_bias_mc)

torch.set_num_threads(4)


def smoother_matrices(data, h: float, cap: int = 220):
    """Return S_j in R^{n x n_L} with theta_hat[:, j] = S_j @ y[labelled]."""
    lab = data.train_idx
    n, n_l = len(data.s), len(lab)
    s_lab, g_lab = data.s[lab], data.g[lab]

    d2 = ((data.s[:, None, :] - s_lab[None, :, :]) ** 2).sum(-1)
    own = np.full(n, -1)
    own[lab] = np.arange(n_l)
    rows = np.where(own >= 0)[0]
    d2[rows, own[rows]] = np.inf

    m = min(cap, n_l - 1)
    nbr = np.argpartition(d2, m - 1, axis=1)[:, :m]
    dn = np.take_along_axis(d2, nbr, axis=1)
    w = np.exp(-dn / (2.0 * h ** 2))

    Z = np.concatenate([np.ones((n, m, 1)), g_lab[nbr]], axis=2)
    W = w[:, :, None]
    ZtW = np.transpose(Z * W, (0, 2, 1))
    A0 = ZtW @ Z
    ridge = 1e-6 * np.trace(A0, axis1=1, axis2=2)[:, None, None] / (D + 1) + 1e-10
    L = np.linalg.inv(A0 + ridge * np.eye(D + 1)) @ ZtW  # (n, D+1, m)

    S = np.zeros((D, n, n_l))
    rowidx = np.repeat(np.arange(n), m)
    for j in range(D):
        S[j][rowidx, nbr.ravel()] = L[:, j + 1, :].ravel()
    return S


def whitening_operators(data, h: float, tau_scale: float = 1.0):
    """(Sigma_j + tau I)^{-1}, normalised so its mean diagonal is 1."""
    S = smoother_matrices(data, h)
    sig2 = data.sigma_vec[data.train_idx] ** 2
    ops = []
    for j in range(D):
        Sig = (S[j] * sig2) @ S[j].T
        tau = tau_scale * np.median(np.diag(Sig))
        M = np.linalg.inv(Sig + tau * np.eye(len(Sig)))
        ops.append(M / (np.trace(M) / len(M)))  # comparable supervision mass
    return np.stack(ops)


def run_student_whitened(data, theta_t, M, lam, seed, epochs=1500, lr=0.01):
    torch.manual_seed(seed)
    feats = torch.tensor(
        np.concatenate([data.x, data.s, data.g, fourier_features(data.s, seed=0)], axis=1),
        dtype=torch.float32,
    )
    adj = torch.tensor(data.adj, dtype=torch.float32)
    g = torch.tensor(data.g, dtype=torch.float32)
    y = torch.tensor(data.y, dtype=torch.float32)
    tr, va = torch.tensor(data.train_idx), torch.tensor(data.val_idx)
    tt = torch.tensor(theta_t, dtype=torch.float32)
    MM = torch.tensor(M, dtype=torch.float32)

    model = VCGNN(feats.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, patience = np.inf, None, 0
    n = len(data.s)
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        yh, th = model(feats, adj, g)
        delta = th - tt
        quad = sum(delta[:, j] @ (MM[j] @ delta[:, j]) for j in range(D)) / (n * D)
        loss = ((yh[tr] - y[tr]) ** 2).mean() + lam * quad
        loss.backward()
        opt.step()
        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                yh, _ = model(feats, adj, g)
                v = ((yh[va] - y[va]) ** 2).mean().item()
            if v < best - 1e-5:
                best, best_state, patience = v, {k: p.clone() for k, p in model.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 40:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yh, th = model(feats, adj, g)
    te = data.test_idx
    return (float(np.sqrt(((yh.numpy()[te] - data.y[te]) ** 2).mean())),
            float(np.sqrt(((th.numpy()[te] - data.beta[te]) ** 2).mean())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--regimes", nargs="+", default=["anticorr", "homog"])
    ap.add_argument("--label-frac", type=float, default=0.10)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", default="whitened.json")
    args = ap.parse_args()

    h_grid = [0.035, 0.05, 0.07, 0.10, 0.14, 0.20, 0.28]
    recs = []
    for regime in args.regimes:
        for seed in range(args.seeds):
            data = make_data(args.n, regime, args.label_frac, 0.5, seed)
            h = select_bandwidth(data, h_grid)
            theta, var, _ = local_teacher(data, h)
            M = whitening_operators(data, h)
            ry, rb = run_student_whitened(data, theta, M, args.lam, seed)
            recs.append(dict(regime=regime, seed=seed, arm="teacher_whitened",
                             rmse_y=ry, rmse_beta=rb))
            print(f"{regime} seed={seed} whitened rmse_beta={rb:.4f}", flush=True)

    json.dump(recs, open(args.out, "w"), indent=1)

    base = json.load(open("results.json"))["records"]
    print(f"\n{'regime':<12}{'arm':<24}{'RMSE(beta)':>20}")
    for regime in args.regimes:
        seeds = sorted({r["seed"] for r in recs if r["regime"] == regime})
        ref = {}
        for arm in ["teacher_unweighted", "teacher_ivw"]:
            ref[arm] = np.array([
                r["rmse_beta"] for s in seeds for r in base
                if r["regime"] == regime and r["label_frac"] == args.label_frac
                and r["arm"] == arm and r["seed"] == s
            ])
        wh = np.array([r["rmse_beta"] for r in recs if r["regime"] == regime])
        for arm, v in list(ref.items()) + [("teacher_whitened", wh)]:
            print(f"{regime:<12}{arm:<24}{v.mean():12.4f}+-{v.std(ddof=1)/np.sqrt(len(v)):<7.4f}")
        for arm in ["teacher_unweighted", "teacher_ivw"]:
            d = wh - ref[arm]
            p = stats.ttest_rel(wh, ref[arm]).pvalue
            print(f"  paired whitened - {arm:<22}{d.mean():+.4f} +- "
                  f"{d.std(ddof=1)/np.sqrt(len(d)):.4f}  p={p:.3f}")


if __name__ == "__main__":
    main()
