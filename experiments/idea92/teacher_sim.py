"""Idea #92 falsification experiment: Learning from Uncertain Statistical Teachers on Graphs.

Question
--------
An LCMI-style local statistical estimator produces, at every node, an estimate of the
local effect vector beta(s_i) together with an estimable standard error.  Does using
those estimates as auxiliary supervision for a GNN help, and does weighting that
supervision by the teacher's estimated precision help on top of that?

Noise model made explicit
-------------------------
    theta_hat_ij = beta_j(s_i) + b_ij(h) + e_ij,     e_ij ~ (0, sigma^2_ij(h))

    sigma^2_ij(h)  estimable from the local WLS sandwich (this is what the "known,
                   spatially varying uncertainty" of the idea refers to)
    b_ij(h)        smoothing bias; NOT estimable from the same fit, grows with the
                   bandwidth h and with the local curvature of beta_j.

The two error components are coupled through h and through local sampling density.
In geography the coupling is typically *adversarial*: dense regions give many local
samples (small sigma^2) but also host fast-changing processes (large b).  Under that
coupling, inverse-variance weighting up-weights exactly the most biased nodes.

Arms
----
    y_only              outcome supervision only
    teacher_unweighted  + teacher loss, w_i = 1
    teacher_ivw         + teacher loss, w_i ∝ 1 / sigma_hat^2        (the proposed idea)
    teacher_lepski      + teacher loss, w_i ∝ 1 / (sigma_hat^2 + b_hat^2)
                                        with b_hat from a two-bandwidth Lepski proxy
    teacher_oracle_w    + teacher loss, w_i ∝ 1 / (sigma_hat^2 + b_true^2)
    oracle_teacher      + teacher loss with theta_hat replaced by the true beta

All teacher arms use the same lambda and weights normalised to mean 1 per variable,
so every arm injects the same total supervision mass and only its *distribution*
over nodes differs.  That is the controlled comparison the claim needs.

CPU only; the full grid runs in a few minutes.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(4)

D = 3  # number of predictors


# --------------------------------------------------------------------------- #
# data generating process
# --------------------------------------------------------------------------- #

def transforms(x: np.ndarray) -> np.ndarray:
    """Fixed nonlinear transforms g_j, shared by teacher and student.

    Isolating the uncertainty question means the shapes g_j are not themselves
    estimated here; only the coefficient field beta_j(s) is unknown.
    """
    g = np.empty_like(x)
    g[:, 0] = x[:, 0]
    g[:, 1] = np.tanh(2.0 * x[:, 1])
    g[:, 2] = x[:, 2] ** 2 - 1.0
    return g


def coefficient_field(s: np.ndarray, regime: str) -> np.ndarray:
    """beta_j(s) for j = 0..D-1.

    regime="anticorr":  the left half is both densely sampled and high-frequency,
                        so teacher variance is LOW exactly where teacher bias is HIGH.
    regime="homog":     one frequency and one density everywhere.
    regime="het_noise": uniform roughness and density, but spatially varying outcome
                        noise (set in make_data), so variance varies while bias does
                        not.  This is the positive control in which inverse-variance
                        weighting is supposed to work.
    """
    sx, sy = s[:, 0], s[:, 1]
    beta = np.empty((len(s), D))
    f_hi, f_lo = 2.6, 0.6
    for j in range(D):
        phase = 0.6 * j
        amp = 1.0 + 0.3 * j
        if regime == "anticorr":
            m = 1.0 / (1.0 + np.exp((sx - 0.5) / 0.08))  # 1 on the dense left half
            rough = np.sin(2 * np.pi * f_hi * sx + phase) * np.cos(np.pi * sy + phase)
            smooth = np.sin(2 * np.pi * f_lo * sx + phase) * np.cos(np.pi * sy + phase)
            beta[:, j] = amp * (m * rough + (1.0 - m) * smooth)
        else:
            f = 1.3
            beta[:, j] = amp * np.sin(2 * np.pi * f * sx + phase) * np.cos(np.pi * sy + phase)
    return beta


def noise_field(s: np.ndarray, regime: str, sigma_y: float) -> np.ndarray:
    """Outcome noise sd at each node."""
    if regime == "het_noise":
        return sigma_y * (0.35 + 2.2 / (1.0 + np.exp((s[:, 0] - 0.5) / 0.08)))
    return np.full(len(s), sigma_y)


def sample_coords(n: int, regime: str, rng: np.random.Generator) -> np.ndarray:
    if regime == "anticorr":
        n_dense = int(0.75 * n)
        left = np.column_stack([rng.uniform(0.0, 0.5, n_dense), rng.uniform(0, 1, n_dense)])
        right = np.column_stack([rng.uniform(0.5, 1.0, n - n_dense), rng.uniform(0, 1, n - n_dense)])
        s = np.vstack([left, right])
    else:
        s = rng.uniform(0, 1, size=(n, 2))
    return s[rng.permutation(len(s))]


@dataclass
class Dataset:
    s: np.ndarray
    x: np.ndarray
    g: np.ndarray
    beta: np.ndarray
    y: np.ndarray
    sigma_vec: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    adj: np.ndarray


def knn_graph(s: np.ndarray, k: int) -> np.ndarray:
    """Symmetric normalised adjacency with self loops, dense (n is small)."""
    d2 = ((s[:, None, :] - s[None, :, :]) ** 2).sum(-1)
    n = len(s)
    nbr = np.argsort(d2, axis=1)[:, 1 : k + 1]
    a = np.zeros((n, n))
    a[np.repeat(np.arange(n), k), nbr.ravel()] = 1.0
    a = np.maximum(a, a.T) + np.eye(n)
    deg = a.sum(1)
    return a / np.sqrt(deg[:, None] * deg[None, :])


def make_data(n: int, regime: str, label_frac: float, sigma_y: float, seed: int) -> Dataset:
    rng = np.random.default_rng(seed)
    s = sample_coords(n, regime, rng)
    x = rng.normal(size=(n, D))
    g = transforms(x)
    beta = coefficient_field(s, regime)
    sigma_vec = noise_field(s, regime, sigma_y)
    y = (beta * g).sum(1) + rng.normal(0, 1, size=n) * sigma_vec

    perm = rng.permutation(n)
    n_lab = int(label_frac * n)
    n_val = max(40, int(0.25 * n_lab))
    train_idx = perm[:n_lab]
    val_idx = perm[n_lab : n_lab + n_val]
    test_idx = perm[n_lab + n_val :]
    return Dataset(s, x, g, beta, y, sigma_vec, train_idx, val_idx, test_idx, knn_graph(s, 10))


# --------------------------------------------------------------------------- #
# the uncertain statistical teacher (LCMI-style stage-2 local WLS)
# --------------------------------------------------------------------------- #

def local_teacher(data: Dataset, h: float, y_override: np.ndarray | None = None, cap: int = 220):
    """Geographically weighted local WLS of y on [1, g_1..g_D] at every node.

    A FIXED spatial bandwidth h is used (Gaussian kernel), not a kNN-adaptive one,
    so the local effective sample size — and hence the teacher's sampling variance —
    varies with local density.  Under a kNN-adaptive bandwidth the variance is
    nearly constant by construction and there is nothing for precision weighting
    to act on; see `bandwidth_sweep.py`.

    Only labelled (training) nodes contribute observations, and a node never uses
    its own label, so the teacher leaks no held-out outcome anywhere.

    Returns theta_hat (n, D) and sigma2_hat (n, D) from the WLS sandwich.
    """
    y = data.y if y_override is None else y_override
    lab = data.train_idx
    n = len(data.s)
    s_lab, g_lab, y_lab = data.s[lab], data.g[lab], y[lab]

    d2 = ((data.s[:, None, :] - s_lab[None, :, :]) ** 2).sum(-1)
    own = np.full(n, -1)
    own[lab] = np.arange(len(lab))
    rows = np.where(own >= 0)[0]
    d2[rows, own[rows]] = np.inf  # a node never uses its own label

    # Kernel support is truncated at the `cap` nearest labelled nodes purely for
    # speed; the weight at that radius is already negligible in dense regions.
    m = min(cap, len(lab) - 1)
    nbr = np.argpartition(d2, m - 1, axis=1)[:, :m]
    dn = np.take_along_axis(d2, nbr, axis=1)
    w = np.exp(-dn / (2.0 * h ** 2))

    Z = np.concatenate([np.ones((n, m, 1)), g_lab[nbr]], axis=2)  # (n, m, D+1)
    yz = y_lab[nbr]
    W = w[:, :, None]
    ZtW = np.transpose(Z * W, (0, 2, 1))
    A0 = ZtW @ Z
    ridge = 1e-6 * np.trace(A0, axis1=1, axis2=2)[:, None, None] / (D + 1) + 1e-10
    A = A0 + ridge * np.eye(D + 1)
    Ainv = np.linalg.inv(A)
    coef = (Ainv @ (ZtW @ yz[:, :, None]))[:, :, 0]  # (n, D+1)

    resid = yz - (Z @ coef[:, :, None])[:, :, 0]
    dof = np.clip(w.sum(1) - (D + 1), 1.0, None)  # effective local sample size
    s2 = (w * resid ** 2).sum(1) / dof
    meat = np.transpose(Z * (W ** 2), (0, 2, 1)) @ Z
    cov = Ainv @ meat @ Ainv * s2[:, None, None]
    var = np.clip(np.diagonal(cov, axis1=1, axis2=2), 1e-8, None)
    return coef[:, 1:], var[:, 1:], coef[:, 0]


def teacher_bias_mc(data: Dataset, h: float, reps: int, seed: int) -> np.ndarray:
    """Monte-Carlo estimate of the teacher's bias field E[theta_hat] - beta.

    Used only to build the oracle weighting arm and to report the bias/variance
    coupling; never available to a practitioner.
    """
    rng = np.random.default_rng(seed + 9999)
    acc = np.zeros((len(data.s), D))
    signal = (data.beta * data.g).sum(1)
    for _ in range(reps):
        y_rep = signal + rng.normal(0, 1, size=len(signal)) * data.sigma_vec
        acc += local_teacher(data, h, y_override=y_rep)[0]
    return acc / reps - data.beta


# --------------------------------------------------------------------------- #
# student: a varying-coefficient GNN
# --------------------------------------------------------------------------- #

class VCGNN(nn.Module):
    """y_hat_i = alpha_i + sum_j theta_ij * g_j(x_ij), with alpha and theta from a GCN."""

    def __init__(self, in_dim: int, hidden: int = 48):
        super().__init__()
        self.l1 = nn.Linear(in_dim, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, D + 1)

    def forward(self, feats, adj, g):
        h = torch.relu(adj @ self.l1(feats))
        h = torch.relu(adj @ self.l2(h))
        out = self.head(h)
        theta, alpha = out[:, :D], out[:, D]
        return alpha + (theta * g).sum(1), theta


def fourier_features(s: np.ndarray, n_freq: int = 10, seed: int = 0) -> np.ndarray:
    """Random Fourier features of the coordinates.

    Without these a 2-layer GCN cannot represent an oscillating coefficient field,
    and any apparent gain from teacher supervision would just be compensation for a
    weak student.  Including them makes `y_only` a fair baseline.
    """
    rng = np.random.default_rng(seed)
    B = rng.normal(0, 4.0, size=(2, n_freq))
    proj = 2 * np.pi * s @ B
    return np.concatenate([np.sin(proj), np.cos(proj)], axis=1)


def run_student(data, theta_t, weights, lam, seed, epochs=1500, lr=0.01):
    torch.manual_seed(seed)
    feats = torch.tensor(
        np.concatenate([data.x, data.s, data.g, fourier_features(data.s, seed=0)], axis=1),
        dtype=torch.float32,
    )
    adj = torch.tensor(data.adj, dtype=torch.float32)
    g = torch.tensor(data.g, dtype=torch.float32)
    y = torch.tensor(data.y, dtype=torch.float32)
    tr = torch.tensor(data.train_idx)
    va = torch.tensor(data.val_idx)

    use_teacher = theta_t is not None
    if use_teacher:
        tt = torch.tensor(theta_t, dtype=torch.float32)
        ww = torch.tensor(weights, dtype=torch.float32)

    model = VCGNN(feats.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best, best_state, patience = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        yh, th = model(feats, adj, g)
        loss = ((yh[tr] - y[tr]) ** 2).mean()
        if use_teacher:
            loss = loss + lam * (ww * (th - tt) ** 2).mean()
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
    rmse_y = float(np.sqrt(((yh.numpy()[te] - data.y[te]) ** 2).mean()))
    rmse_b = float(np.sqrt(((th.numpy()[te] - data.beta[te]) ** 2).mean()))
    return rmse_y, rmse_b


# --------------------------------------------------------------------------- #
# weighting schemes
# --------------------------------------------------------------------------- #

def normalise(w: np.ndarray) -> np.ndarray:
    """Mean weight 1 per variable, so every arm injects the same supervision mass."""
    return w / w.mean(0, keepdims=True)


def select_bandwidth(data: Dataset, grid) -> float:
    """Pick h by leave-one-out CV on the labelled nodes, as GWR practice does.

    `local_teacher` already excludes a node's own label, so the fitted value at a
    labelled node is a genuine leave-one-out prediction.
    """
    best_h, best_err = grid[0], np.inf
    tr = data.train_idx
    for h in grid:
        coef, _, a0 = local_teacher(data, h)
        pred = a0[tr] + (coef[tr] * data.g[tr]).sum(1)
        err = float(((pred - data.y[tr]) ** 2).mean())
        if err < best_err:
            best_h, best_err = h, err
    return best_h


def build_arms(data, h_main, h_small, bias_true):
    theta, var, _ = local_teacher(data, h_main)
    theta_s, var_s, _ = local_teacher(data, h_small)

    # Lepski two-bandwidth proxy for the squared smoothing bias
    diff2 = (theta - theta_s) ** 2
    bias2_hat = np.clip(diff2 - (var + var_s), 0.0, None)

    ones = np.ones_like(var)
    arms = {
        "y_only": (None, None),
        "teacher_unweighted": (theta, normalise(ones)),
        "teacher_ivw": (theta, normalise(1.0 / var)),
        "teacher_lepski": (theta, normalise(1.0 / (var + bias2_hat))),
        "teacher_oracle_w": (theta, normalise(1.0 / (var + bias_true ** 2))),
        # Reallocate the bias-variance tradeoff inside the teacher instead of
        # reweighting the student's loss: a narrower bandwidth trades bias for
        # variance, and the extra variance is then handled by precision weighting.
        "teacher_undersmoothed_ivw": (theta_s, normalise(1.0 / var_s)),
        "oracle_teacher": (data.beta, normalise(ones)),
    }
    diag = {
        "teacher_rmse": float(np.sqrt(((theta - data.beta) ** 2).mean())),
        "teacher_bias_rmse": float(np.sqrt((bias_true ** 2).mean())),
        "teacher_sd_mean": float(np.sqrt(var).mean()),
        "bias2_share": float((bias_true ** 2).mean() / ((bias_true ** 2).mean() + var.mean())),
        "corr_logvar_bias2": float(
            np.corrcoef(np.log(var).ravel(), np.log(bias_true ** 2 + 1e-8).ravel())[0, 1]
        ),
        "lepski_bias2_corr": float(
            np.corrcoef(np.log(bias2_hat.ravel() + 1e-8), np.log(bias_true.ravel() ** 2 + 1e-8))[0, 1]
        ),
    }
    return arms, diag


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--sigma-y", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--mc-reps", type=int, default=12)
    ap.add_argument("--regimes", nargs="+", default=["het_noise", "anticorr", "homog"])
    ap.add_argument("--label-fracs", nargs="+", type=float, default=[0.10, 0.40])
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    h_grid = [0.035, 0.05, 0.07, 0.10, 0.14, 0.20, 0.28]
    records, diags = [], []
    t0 = time.time()
    for regime in args.regimes:
        for label_frac in args.label_fracs:
            for seed in range(args.seeds):
                data = make_data(args.n, regime, label_frac, args.sigma_y, seed)
                h = select_bandwidth(data, h_grid)
                bias_true = teacher_bias_mc(data, h, args.mc_reps, seed)
                arms, diag = build_arms(data, h, 0.6 * h, bias_true)
                diag.update(regime=regime, label_frac=label_frac, seed=seed, h_cv=h)
                diags.append(diag)
                for name, (theta_t, w) in arms.items():
                    ry, rb = run_student(data, theta_t, w, args.lam, seed)
                    records.append(
                        dict(regime=regime, label_frac=label_frac, seed=seed, arm=name,
                             rmse_y=ry, rmse_beta=rb)
                    )
                print(f"[{time.time()-t0:6.1f}s] {regime} lf={label_frac} seed={seed} h={h} done", flush=True)

    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "records": records, "diagnostics": diags}, f, indent=1)
    print(f"wrote {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
