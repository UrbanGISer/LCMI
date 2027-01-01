#!/usr/bin/env python3
"""Idea #92 follow-up: bias-corrected teacher supervision on a non-spatial graph.

Prior result
------------
Unweighted teacher supervision reduced coefficient RMSE. Inverse-variance
weighting, oracle MSE weighting, and GLS whitening did not beat unweighted
distillation. Teacher error was bias-dominated and graph-autocorrelated.
This run tests bias correction only. Variance weights are not reused.

Question
--------
Can a bias-corrected local linear-head teacher beat unweighted distillation
of the raw teacher coefficients?

Setup
-----
Non-spatial stochastic block graph, no coordinates. Locality is graph
neighborhood. The teacher is a leave-one-out local ridge (linear head) on
labelled nodes. The student is a varying-coefficient GNN whose linear head
is supervised by the teacher.

Bias corrections, none of which use inverse-variance weights:
  teacher_undersmooth     narrower local head, unweighted distill
  teacher_debiased        wide head plus neighborhood residual slopes
                          fitted in a smaller window
  teacher_sign            supervise coefficient signs, not raw values
  teacher_rank            supervise coefficient ranks across nodes
  residual_distill        student = teacher + correction fitted on labels

CPU only. A few minutes with seeds.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import eigsh

torch.set_num_threads(4)

D = 3
N_COMM = 6
PER_COMM = 80
N = N_COMM * PER_COMM
P_IN = 0.38
P_OUT = 0.0025
K_GRID = (10, 14, 18, 24, 32)
SIGN_MARGIN = 0.15
RANK_EPS = 0.08
N_RANK_PAIRS = 2048
LAPLACE_DIM = 8


# --------------------------------------------------------------------------- #
# graph and DGP
# --------------------------------------------------------------------------- #

def sbm_graph(rng: np.random.Generator) -> tuple[csr_matrix, np.ndarray]:
    comm = np.repeat(np.arange(N_COMM), PER_COMM)
    iu = np.triu_indices(N, k=1)
    same = comm[iu[0]] == comm[iu[1]]
    p = np.where(same, P_IN, P_OUT)
    keep = rng.random(iu[0].shape[0]) < p
    rows = np.concatenate([iu[0][keep], iu[1][keep]])
    cols = np.concatenate([iu[1][keep], iu[0][keep]])
    adj = csr_matrix((np.ones(rows.shape[0]), (rows, cols)), shape=(N, N))
    deg = np.asarray(adj.sum(axis=1)).ravel()
    for i in np.where(deg == 0)[0]:
        mates = np.where(comm == comm[i])[0]
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    adj.eliminate_zeros()
    return adj, comm


def jump_coefficients(comm: np.ndarray) -> np.ndarray:
    """Piecewise coefficients with sign flips. Each mechanism repeats twice."""
    atoms = np.array(
        [
            [1.35, 0.95, -0.70],
            [-1.25, 0.80, 1.10],
            [0.90, -1.30, 0.65],
        ],
        dtype=float,
    )
    return atoms[comm % 3]


def smooth_coefficients(comm: np.ndarray) -> np.ndarray:
    """Slowly varying coefficients on a community ring."""
    t = comm.astype(float) / N_COMM
    beta = np.empty((len(comm), D))
    beta[:, 0] = 1.15 * np.sin(2 * np.pi * t)
    beta[:, 1] = 1.05 * np.cos(2 * np.pi * t + 0.4)
    beta[:, 2] = 0.90 * np.sin(2 * np.pi * t + 1.1)
    return beta


def transforms(x: np.ndarray) -> np.ndarray:
    g = np.empty_like(x)
    g[:, 0] = x[:, 0]
    g[:, 1] = np.tanh(2.0 * x[:, 1])
    g[:, 2] = x[:, 2] ** 2 - 1.0
    return g


def normalised_adjacency(adj: csr_matrix) -> np.ndarray:
    a = adj.toarray().astype(float)
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 1.0)
    deg = a.sum(1)
    return a / np.sqrt(deg[:, None] * deg[None, :])


def laplacian_features(adj: csr_matrix, dim: int = LAPLACE_DIM) -> np.ndarray:
    a = adj.toarray().astype(float)
    a = np.maximum(a, a.T)
    deg = a.sum(1)
    d_inv_sqrt = 1.0 / np.sqrt(np.clip(deg, 1e-8, None))
    lap = np.eye(N) - (d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :])
    # Smallest eigenvectors after the trivial constant.
    _, vecs = eigsh(lap, k=dim + 1, which="SM")
    return vecs[:, 1 : dim + 1]


def graph_distance(adj: csr_matrix) -> np.ndarray:
    dist = shortest_path(adj, directed=False, unweighted=True)
    return np.where(np.isfinite(dist), dist, 1e6)


@dataclass
class Dataset:
    x: np.ndarray
    g: np.ndarray
    beta: np.ndarray
    y: np.ndarray
    comm: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    adj: np.ndarray
    dist: np.ndarray
    pe: np.ndarray
    sigma_y: float


def make_data(regime: str, label_frac: float, sigma_y: float, seed: int) -> Dataset:
    rng = np.random.default_rng(seed)
    adj_sp, comm = sbm_graph(rng)
    x = rng.normal(size=(N, D))
    g = transforms(x)
    beta = jump_coefficients(comm) if regime == "jump" else smooth_coefficients(comm)
    y = (beta * g).sum(1) + rng.normal(0.0, sigma_y, size=N)

    perm = rng.permutation(N)
    n_lab = int(label_frac * N)
    n_val = max(36, int(0.25 * n_lab))
    train_idx = perm[:n_lab]
    val_idx = perm[n_lab : n_lab + n_val]
    test_idx = perm[n_lab + n_val :]
    return Dataset(
        x=x,
        g=g,
        beta=beta,
        y=y,
        comm=comm,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        adj=normalised_adjacency(adj_sp),
        dist=graph_distance(adj_sp),
        pe=laplacian_features(adj_sp),
        sigma_y=sigma_y,
    )


# --------------------------------------------------------------------------- #
# local linear-head teacher
# --------------------------------------------------------------------------- #

def local_head(
    data: Dataset,
    k: int,
    y_obs: np.ndarray,
    obs_idx: np.ndarray,
    exclude_own: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Neighborhood ridge of y_obs on [1, g] at every node.

    Neighbours are the k nearest observed nodes in graph distance. A labelled
    node never uses its own label when exclude_own is True.
    """
    n = N
    g_obs = data.g[obs_idx]
    dist = data.dist[:, obs_idx].copy()
    if exclude_own:
        own = np.full(n, -1)
        own[obs_idx] = np.arange(len(obs_idx))
        rows = np.where(own >= 0)[0]
        dist[rows, own[rows]] = np.inf

    m = min(k, dist.shape[1] - (1 if exclude_own else 0))
    m = max(m, D + 2)
    m = min(m, dist.shape[1])
    nbr = np.argpartition(dist, m - 1, axis=1)[:, :m]
    # Mild graph-distance kernel so nearer labelled nodes weigh more, without
    # collapsing to a 1-nearest neighbour.
    dn = np.take_along_axis(dist, nbr, axis=1)
    w = 1.0 / (1.0 + dn)

    Z = np.concatenate([np.ones((n, m, 1)), g_obs[nbr]], axis=2)
    yz = y_obs[nbr]
    W = w[:, :, None]
    ZtW = np.transpose(Z * W, (0, 2, 1))
    A0 = ZtW @ Z
    ridge = 1e-4 * np.trace(A0, axis1=1, axis2=2)[:, None, None] / (D + 1) + 1e-8
    A = A0 + ridge * np.eye(D + 1)
    coef = (np.linalg.solve(A, (ZtW @ yz[:, :, None])))[:, :, 0]
    return coef[:, 1:], coef[:, 0]


def select_k(data: Dataset, grid=K_GRID) -> int:
    """Leave-one-out prediction CV on labelled nodes."""
    best_k, best_err = grid[0], np.inf
    tr = data.train_idx
    for k in grid:
        theta, alpha = local_head(data, k, data.y[tr], tr, exclude_own=True)
        pred = alpha[tr] + (theta[tr] * data.g[tr]).sum(1)
        err = float(((pred - data.y[tr]) ** 2).mean())
        if err < best_err:
            best_k, best_err = k, err
    return int(best_k)


def teacher_from_labels(data: Dataset, k: int, y_override: np.ndarray | None = None):
    y = data.y if y_override is None else y_override
    return local_head(data, k, y[data.train_idx], data.train_idx, exclude_own=True)


def residual_debias(data: Dataset, k_wide: int, k_narrow: int):
    """Neighborhood residual debiasing of the wide local head.

    The wide teacher is local WLS, so residuals in the same window are
    orthogonal to [1, g] and a same-window residual slope is ~0. The residual
    linear head therefore uses a smaller graph neighborhood. Corrected
    coefficients are wide slopes plus the leftover local residual slopes.
    """
    theta_w, alpha_w = teacher_from_labels(data, k_wide)
    tr = data.train_idx
    resid = np.zeros(N)
    resid[tr] = data.y[tr] - alpha_w[tr] - (theta_w[tr] * data.g[tr]).sum(1)
    delta_theta, delta_alpha = local_head(
        data, k_narrow, resid[tr], tr, exclude_own=True
    )
    return theta_w + delta_theta, alpha_w + delta_alpha, theta_w, alpha_w


def teacher_bias_mc(data: Dataset, k: int, reps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9999)
    acc = np.zeros((N, D))
    signal = (data.beta * data.g).sum(1)
    for _ in range(reps):
        y_rep = signal + rng.normal(0.0, data.sigma_y, size=N)
        acc += teacher_from_labels(data, k, y_override=y_rep)[0]
    return acc / reps - data.beta


def coef_rmse(theta: np.ndarray, beta: np.ndarray, idx: np.ndarray) -> float:
    return float(np.sqrt(((theta[idx] - beta[idx]) ** 2).mean()))


def graph_moran(values: np.ndarray, adj: np.ndarray) -> float:
    """Moran's I of a node field on the binary graph, excluding self-loops."""
    a = (adj > 0).astype(float)
    np.fill_diagonal(a, 0.0)
    z = values - values.mean()
    den = float((z ** 2).sum())
    if den < 1e-12:
        return 0.0
    num = float(z @ a @ z)
    w = float(a.sum())
    n = len(values)
    return (n / w) * (num / den)


def local_cmi_proxy(data: Dataset, k: int) -> np.ndarray:
    """Unsigned local dependence: |corr| of residual y and residual g_j.

    This is the locality of local CMI without a KSG estimator: residualise
    inside the graph neighborhood, then measure leftover linear dependence.
    """
    tr = data.train_idx
    theta, alpha = teacher_from_labels(data, k)
    # Use neighborhood residual correlation on labelled nodes only as a
    # diagnostic of whether local dependence is present.
    out = np.zeros((N, D))
    dist = data.dist[:, tr].copy()
    own = np.full(N, -1)
    own[tr] = np.arange(len(tr))
    rows = np.where(own >= 0)[0]
    dist[rows, own[rows]] = np.inf
    m = min(k, len(tr) - 1)
    nbr = np.argpartition(dist, m - 1, axis=1)[:, :m]
    y_nb = data.y[tr][nbr]
    g_nb = data.g[tr][nbr]
    y_c = y_nb - y_nb.mean(1, keepdims=True)
    for j in range(D):
        gj = g_nb[:, :, j]
        g_c = gj - gj.mean(1, keepdims=True)
        num = (y_c * g_c).sum(1)
        den = np.sqrt((y_c ** 2).sum(1) * (g_c ** 2).sum(1)) + 1e-8
        out[:, j] = np.abs(num / den)
    # Silence unused teacher outputs; the proxy is neighborhood residual corr.
    _ = theta, alpha
    return out


# --------------------------------------------------------------------------- #
# student
# --------------------------------------------------------------------------- #

class VCGNN(nn.Module):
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
        yhat = alpha + (theta * g).sum(1)
        return yhat, theta


def student_features(data: Dataset) -> np.ndarray:
    # No coordinates and no Laplacian positional encoding. The student sees
    # covariates and graph message passing only, so teacher supervision has
    # room to help. Locality comes from the non-spatial graph.
    return np.concatenate([data.x, data.g], axis=1)


def _early_stop_train(model, opt, loss_fn, data, epochs, patience_limit=35):
    adj = torch.tensor(data.adj, dtype=torch.float32)
    g = torch.tensor(data.g, dtype=torch.float32)
    y = torch.tensor(data.y, dtype=torch.float32)
    feats = torch.tensor(student_features(data), dtype=torch.float32)
    va = torch.tensor(data.val_idx)
    best, best_state, patience = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model, feats, adj, g, y)
        loss.backward()
        opt.step()
        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                yh, _ = model(feats, adj, g)
                v = ((yh[va] - y[va]) ** 2).mean().item()
            if v < best - 1e-5:
                best = v
                best_state = {k: p.clone() for k, p in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= patience_limit:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yh, th = model(feats, adj, g)
    te = data.test_idx
    rmse_y = float(np.sqrt(((yh.numpy()[te] - data.y[te]) ** 2).mean()))
    rmse_b = float(np.sqrt(((th.numpy()[te] - data.beta[te]) ** 2).mean()))
    return rmse_y, rmse_b, th.numpy()


def run_mse_student(data, theta_t, lam, seed, epochs=900, lr=0.01):
    torch.manual_seed(seed)
    feats_dim = student_features(data).shape[1]
    model = VCGNN(feats_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    tr = torch.tensor(data.train_idx)
    use_teacher = theta_t is not None
    tt = torch.tensor(theta_t, dtype=torch.float32) if use_teacher else None

    def loss_fn(model, feats, adj, g, y):
        yh, th = model(feats, adj, g)
        loss = ((yh[tr] - y[tr]) ** 2).mean()
        if use_teacher:
            loss = loss + lam * ((th - tt) ** 2).mean()
        return loss

    return _early_stop_train(model, opt, loss_fn, data, epochs)


def run_sign_student(data, theta_t, lam, seed, epochs=900, lr=0.01):
    torch.manual_seed(seed)
    model = VCGNN(student_features(data).shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    tr = torch.tensor(data.train_idx)
    tt = torch.tensor(theta_t, dtype=torch.float32)
    sign_t = torch.sign(tt)
    active = tt.abs() >= SIGN_MARGIN

    def loss_fn(model, feats, adj, g, y):
        yh, th = model(feats, adj, g)
        loss = ((yh[tr] - y[tr]) ** 2).mean()
        hinge = torch.relu(SIGN_MARGIN - sign_t * th)
        loss = loss + lam * hinge[active].mean()
        return loss

    return _early_stop_train(model, opt, loss_fn, data, epochs)


def run_rank_student(data, theta_t, lam, seed, epochs=900, lr=0.01):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 17)
    model = VCGNN(student_features(data).shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    tr = torch.tensor(data.train_idx)
    tt = torch.tensor(theta_t, dtype=torch.float32)
    pair_a = torch.tensor(rng.integers(0, N, size=N_RANK_PAIRS))
    pair_b = torch.tensor(rng.integers(0, N, size=N_RANK_PAIRS))

    def loss_fn(model, feats, adj, g, y):
        yh, th = model(feats, adj, g)
        loss = ((yh[tr] - y[tr]) ** 2).mean()
        dt = tt[pair_a] - tt[pair_b]
        ds = th[pair_a] - th[pair_b]
        mask = dt.abs() >= RANK_EPS
        hinge = torch.relu(RANK_EPS - torch.sign(dt) * ds)
        loss = loss + lam * hinge[mask].mean()
        return loss

    return _early_stop_train(model, opt, loss_fn, data, epochs)


def run_residual_student(data, theta_t, alpha_t, lam_reg, seed, epochs=900, lr=0.01):
    """Student coefficients = teacher + correction. Correction is regularised."""
    torch.manual_seed(seed)
    model = VCGNN(student_features(data).shape[1])
    # Start near a zero correction so the initial predictor is the teacher.
    nn.init.zeros_(model.head.weight)
    nn.init.zeros_(model.head.bias)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    tr = torch.tensor(data.train_idx)
    tt = torch.tensor(theta_t, dtype=torch.float32)
    at = torch.tensor(alpha_t, dtype=torch.float32)

    adj = torch.tensor(data.adj, dtype=torch.float32)
    g = torch.tensor(data.g, dtype=torch.float32)
    y = torch.tensor(data.y, dtype=torch.float32)
    feats = torch.tensor(student_features(data), dtype=torch.float32)
    va = torch.tensor(data.val_idx)

    best, best_state, patience = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        _, delta = model(feats, adj, g)
        # Recover intercept correction from the same head's last channel by
        # a second forward: VCGNN returns yhat from (alpha, theta). Rebuild.
        h = torch.relu(adj @ model.l1(feats))
        h = torch.relu(adj @ model.l2(h))
        out = model.head(h)
        d_theta, d_alpha = out[:, :D], out[:, D]
        theta = tt + d_theta
        alpha = at + d_alpha
        yh = alpha + (theta * g).sum(1)
        # Outcome loss on labels, plus a light penalty that keeps the
        # correction from replacing the teacher with an unconstrained head.
        smooth = ((d_theta - adj @ d_theta) ** 2).mean()
        loss = (
            ((yh[tr] - y[tr]) ** 2).mean()
            + lam_reg * (d_theta ** 2).mean()
            + 0.15 * smooth
        )
        loss.backward()
        opt.step()
        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                h = torch.relu(adj @ model.l1(feats))
                h = torch.relu(adj @ model.l2(h))
                out = model.head(h)
                d_theta, d_alpha = out[:, :D], out[:, D]
                theta = tt + d_theta
                alpha = at + d_alpha
                yh = alpha + (theta * g).sum(1)
                v = ((yh[va] - y[va]) ** 2).mean().item()
            if v < best - 1e-5:
                best = v
                best_state = {k: p.clone() for k, p in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 35:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        h = torch.relu(adj @ model.l1(feats))
        h = torch.relu(adj @ model.l2(h))
        out = model.head(h)
        d_theta, d_alpha = out[:, :D], out[:, D]
        theta = tt + d_theta
        alpha = at + d_alpha
        yh = alpha + (theta * g).sum(1)
    te = data.test_idx
    rmse_y = float(np.sqrt(((yh.numpy()[te] - data.y[te]) ** 2).mean()))
    rmse_b = float(np.sqrt(((theta.numpy()[te] - data.beta[te]) ** 2).mean()))
    return rmse_y, rmse_b, theta.numpy()


# --------------------------------------------------------------------------- #
# experiment
# --------------------------------------------------------------------------- #

ARMS = [
    "y_only",
    "teacher_unweighted",
    "teacher_undersmooth",
    "teacher_debiased",
    "teacher_sign",
    "teacher_rank",
    "residual_distill",
    "oracle_teacher",
]


def run_arm(name, data, pack, lam, seed):
    theta_w, alpha_w = pack["theta_w"], pack["alpha_w"]
    theta_n, alpha_n = pack["theta_n"], pack["alpha_n"]
    theta_d, alpha_d = pack["theta_d"], pack["alpha_d"]
    if name == "y_only":
        return run_mse_student(data, None, lam, seed)
    if name == "teacher_unweighted":
        return run_mse_student(data, theta_w, lam, seed)
    if name == "teacher_undersmooth":
        return run_mse_student(data, theta_n, lam, seed)
    if name == "teacher_debiased":
        return run_mse_student(data, theta_d, lam, seed)
    if name == "teacher_sign":
        return run_sign_student(data, theta_w, lam, seed)
    if name == "teacher_rank":
        return run_rank_student(data, theta_w, lam, seed)
    if name == "residual_distill":
        return run_residual_student(data, theta_w, alpha_w, 0.01, seed)
    if name == "oracle_teacher":
        return run_mse_student(data, data.beta, lam, seed)
    raise ValueError(name)


def diagnose(data, pack, k_wide, k_narrow, seed, mc_reps):
    te = data.test_idx
    bias = teacher_bias_mc(data, k_wide, mc_reps, seed)
    theta_w = pack["theta_w"]
    err = theta_w - data.beta
    # Monte-Carlo bias share on test nodes.
    bias2 = float((bias[te] ** 2).mean())
    mse = float((err[te] ** 2).mean())
    moran_err = float(np.mean([graph_moran(err[:, j], data.adj) for j in range(D)]))
    moran_bias = float(np.mean([graph_moran(bias[:, j], data.adj) for j in range(D)]))
    cmi = local_cmi_proxy(data, k_wide)
    return {
        "k_cv": k_wide,
        "k_narrow": k_narrow,
        "teacher_rmse": coef_rmse(theta_w, data.beta, te),
        "undersmooth_rmse": coef_rmse(pack["theta_n"], data.beta, te),
        "debiased_rmse": coef_rmse(pack["theta_d"], data.beta, te),
        "teacher_bias_rmse": float(np.sqrt(bias2)),
        "bias2_share": float(bias2 / max(mse, 1e-12)),
        "moran_error": moran_err,
        "moran_bias": moran_bias,
        "local_cmi_mean": float(cmi.mean()),
        "window_purity": float(_window_purity(data, k_wide)),
        "teacher_sign_acc": float(
            (np.sign(theta_w[te]) == np.sign(data.beta[te])).mean()
        ),
        "debiased_sign_acc": float(
            (np.sign(pack["theta_d"][te]) == np.sign(data.beta[te])).mean()
        ),
    }


def _window_purity(data: Dataset, k: int) -> float:
    tr = data.train_idx
    dist = data.dist[:, tr].copy()
    own = np.full(N, -1)
    own[tr] = np.arange(len(tr))
    rows = np.where(own >= 0)[0]
    dist[rows, own[rows]] = np.inf
    m = min(k, len(tr) - 1)
    nbr = np.argpartition(dist, m - 1, axis=1)[:, :m]
    same = data.comm[tr][nbr] == data.comm[:, None]
    return float(same.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--sigma-y", type=float, default=0.55)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--mc-reps", type=int, default=8)
    ap.add_argument("--regimes", nargs="+", default=["jump", "smooth"])
    ap.add_argument("--label-fracs", nargs="+", type=float, default=[0.25, 0.40])
    ap.add_argument("--out", default="results/runs.json")
    args = ap.parse_args()

    records, diags = [], []
    t0 = time.time()
    for regime in args.regimes:
        for label_frac in args.label_fracs:
            for seed in range(args.seeds):
                data = make_data(regime, label_frac, args.sigma_y, seed)
                k_wide = select_k(data)
                k_narrow = max(8, k_wide - 6)
                theta_w, alpha_w = teacher_from_labels(data, k_wide)
                theta_n, alpha_n = teacher_from_labels(data, k_narrow)
                theta_d, alpha_d, _, _ = residual_debias(data, k_wide, k_narrow)
                pack = dict(
                    theta_w=theta_w,
                    alpha_w=alpha_w,
                    theta_n=theta_n,
                    alpha_n=alpha_n,
                    theta_d=theta_d,
                    alpha_d=alpha_d,
                )
                diag = diagnose(data, pack, k_wide, k_narrow, seed, args.mc_reps)
                diag.update(regime=regime, label_frac=label_frac, seed=seed)
                diags.append(diag)
                for name in ARMS:
                    ry, rb, _ = run_arm(name, data, pack, args.lam, seed)
                    records.append(
                        dict(
                            regime=regime,
                            label_frac=label_frac,
                            seed=seed,
                            arm=name,
                            rmse_y=ry,
                            rmse_beta=rb,
                        )
                    )
                print(
                    f"[{time.time()-t0:6.1f}s] {regime} lf={label_frac} seed={seed} "
                    f"k={k_wide}/{k_narrow} teacher={diag['teacher_rmse']:.3f} "
                    f"debias={diag['debiased_rmse']:.3f} done",
                    flush=True,
                )

    blob = {
        "config": vars(args),
        "n": N,
        "d": D,
        "records": records,
        "diagnostics": diags,
        "seconds": time.time() - t0,
    }
    with open(args.out, "w") as f:
        json.dump(blob, f, indent=1)
    print(f"wrote {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
