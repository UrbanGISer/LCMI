"""Falsification experiment for ICML idea #97.

Question: can a local conditional-mutual-information (LCMI-style) gate decide,
per node, between a weak expert (MLP, self features only) and a strong expert
(GraphSAGE, self + neighbourhood)?

Two synthetic regimes:

  A ("information"): the graph is useful on some spatial blocks and useless on
     others, with the same function complexity everywhere. Local CMI
     I(Y; M | X) is the ground-truth driver of the expert gap. This is the
     regime the idea assumes.

  B ("realizability"): local CMI and the realized expert gap are decoupled on
     purpose. Some blocks carry a lot of neighbourhood information in a
     high-frequency function the GNN cannot fit from few labels; other blocks
     carry none but have a high-frequency self function the MLP cannot fit,
     where the GNN's smoothing wins anyway.

Gates compared (all produce w_i in [0,1], the weight on the GNN):
  mlp / gnn            single experts
  ens-0.5 / ens-alpha  fixed and validation-tuned global blend
  gate-cmi             local CMI, Gaussian-copula estimator on labelled nodes
  gate-conf            Mowst-style confidence gate (MLP ensemble dispersion)
  gate-risk            local out-of-sample risk difference (val residuals)
  gate-router          learned router (features + degree) fit on val residuals
  oracle-block         true data-generating block identity
  oracle-node          per-node argmin of the test error (upper bound)

CPU only, minutes. Run: python moe_cmi_experiment.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import norm, rankdata, spearmanr

torch.set_num_threads(4)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# --------------------------------------------------------------------------- #
# data generating processes
# --------------------------------------------------------------------------- #

def build_graph(n: int, k: int, rng: np.random.Generator):
    """Spatial kNN graph on the unit square (the LCMI/GCR setting)."""
    coords = rng.random((n, 2))
    tree = cKDTree(coords)
    _, idx = tree.query(coords, k=k + 1)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].reshape(-1)
    return coords, rows, cols


def row_normalized(rows, cols, n):
    vals = np.ones(len(rows), dtype=np.float32)
    deg = np.bincount(rows, minlength=n).astype(np.float32)
    vals = vals / np.maximum(deg[rows], 1.0)
    idx = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals), (n, n)).coalesce()


def _std(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def make_dataset(scenario: str, seed: int, n: int = 3000, d: int = 4, k: int = 8,
                 noise: float = 0.6):
    # Scenario C is the "no geography, high dimension" stress test: 32 features,
    # the regime is driven by two feature directions instead of by location, and
    # the gate has to find its windows in 32-d feature space.
    if scenario == "C":
        d = 32
    rng = np.random.default_rng(seed)
    coords, rows, cols = build_graph(n, k, rng)
    X = rng.normal(size=(n, d)).astype(np.float32)

    # neighbourhood mean of the raw features (what a 1-hop GNN can see)
    M = np.zeros_like(X)
    np.add.at(M, rows, X[cols])
    M /= k

    if scenario == "C":
        # regime driven by two feature directions, not by location
        block = (X[:, 0] > 0).astype(int) + 2 * (X[:, 1] > 0).astype(int)
        j0, j1, j2 = 2, 3, 4
    else:
        # four spatial blocks (2x2 checkerboard) -> smooth, estimable heterogeneity
        block = (coords[:, 0] > 0.5).astype(int) + 2 * (coords[:, 1] > 0.5).astype(int)
        j0, j1, j2 = 0, 1, 2

    f_easy = _std(np.sin(2.0 * X[:, j0]) + 0.5 * X[:, j1] ** 2)
    g_easy = _std(1.5 * M[:, j0] + np.sin(2.0 * M[:, j1]))
    # "hard" = same marginal variance, higher frequency, so the information is
    # there but a model trained on 600 labels can only partly recover it
    f_hard = _std(np.sin(4.0 * X[:, j0]) * np.cos(3.5 * X[:, j2]))
    g_hard = _std(np.sin(9.0 * M[:, j0]) * np.cos(8.0 * M[:, j2]))

    y = np.zeros(n, dtype=np.float64)
    b_coef = np.zeros(n)          # strength of the neighbourhood channel
    comp_nbr = np.zeros(n)        # which neighbourhood function is active

    if scenario in ("A", "C"):
        # blocks 0,2 : self only      blocks 1,3 : neighbourhood driven
        self_blocks = np.isin(block, [0, 2])
        y = np.where(self_blocks, f_easy, 0.35 * f_easy + g_easy)
        b_coef = np.where(self_blocks, 0.0, 1.0)
        comp_nbr = np.where(self_blocks, 0.0, g_easy)
    elif scenario == "B":
        # block 0: self easy, no graph information          -> MLP should win
        # block 1: neighbourhood easy, moderate information  -> GNN should win
        # block 2: neighbourhood HARD, large information     -> nobody can use it
        # block 3: self HARD, no graph information           -> GNN wins anyway
        y = np.select(
            [block == 0, block == 1, block == 2, block == 3],
            [f_easy,
             0.35 * f_easy + 0.9 * g_easy,
             0.35 * f_easy + 1.8 * g_hard,
             f_hard],
        )
        b_coef = np.select([block == 0, block == 1, block == 2, block == 3],
                           [0.0, 0.9, 1.8, 0.0])
        comp_nbr = np.select([block == 0, block == 1, block == 2, block == 3],
                             [0.0, g_easy, g_hard, 0.0])
    else:
        raise ValueError(scenario)

    y = y + rng.normal(scale=noise, size=n)
    y = (y - y.mean()) / y.std()

    # Population CMI I(Y; M | X) per node, Gaussian approximation. Conditional
    # on X the remaining signal is b * g(M) + eps with Var(g) = 1 and g _||_ X,
    # and the global standardisation of y rescales signal and noise alike.
    cmi_true = 0.5 * np.log1p(b_coef ** 2 / noise ** 2)

    return dict(coords=coords, X=X, M=M, y=y.astype(np.float32), rows=rows,
                cols=cols, block=block, cmi_true=cmi_true, n=n, d=d, k=k,
                comp_nbr=comp_nbr)


def split_nodes(n, seed, n_train=600, n_val=300):
    rng = np.random.default_rng(10_000 + seed)
    perm = rng.permutation(n)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


# --------------------------------------------------------------------------- #
# experts
# --------------------------------------------------------------------------- #

class MLP(nn.Module):
    def __init__(self, d_in, hidden=64, p_drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, 1))

    def forward(self, X, A=None):
        return self.net(X).squeeze(-1)


class SAGE(nn.Module):
    """2-layer GraphSAGE-mean with a self branch (so it nests the MLP)."""

    def __init__(self, d_in, hidden=64, p_drop=0.1):
        super().__init__()
        self.l1s, self.l1n = nn.Linear(d_in, hidden), nn.Linear(d_in, hidden)
        self.l2s, self.l2n = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(p_drop)

    def forward(self, X, A):
        h = torch.relu(self.l1s(X) + self.l1n(torch.sparse.mm(A, X)))
        h = self.drop(h)
        h = torch.relu(self.l2s(h) + self.l2n(torch.sparse.mm(A, h)))
        h = self.drop(h)
        return self.out(h).squeeze(-1)


def train_model(model, X, A, y, tr, va, epochs=600, lr=0.01, wd=5e-4, patience=120):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = math.inf, None, 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X, A)[tr], y[tr])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(model(X, A)[va], y[va]).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(X, A).numpy(), best


# --------------------------------------------------------------------------- #
# local conditional mutual information (LCMI stage-1 style)
# --------------------------------------------------------------------------- #

def _normal_scores(a):
    a = np.asarray(a, dtype=np.float64)
    r = rankdata(a, axis=0) / (a.shape[0] + 1.0)
    return norm.ppf(r)


def _pca(A, q):
    if A.shape[1] <= q:
        return A
    A = A - A.mean(0)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    return A @ Vt[:q].T


def local_cmi_copula(context, labelled, y, X, M, window=160, n_comp=4):
    """Gaussian-copula estimate of I(Y; M | X) in a local window of labelled nodes.

    Returns one value per node. Only labelled y are used, so the estimate is
    available at unlabelled/test nodes. With more than `n_comp` features the
    conditioning and target blocks are first reduced by PCA, otherwise a window
    of ~160 points cannot support the regression.
    """
    n = context.shape[0]
    tree = cKDTree(context[labelled])
    w = min(window, len(labelled))
    _, nbr = tree.query(context, k=w)

    # copula transform once, globally, over the labelled sample
    Yl = _normal_scores(y[labelled])[:, None]
    Xl = _pca(_normal_scores(X[labelled]), n_comp)
    Ml = _pca(_normal_scores(M[labelled]), n_comp)
    Xl = np.hstack([Xl, Xl ** 2])
    Ml = np.hstack([Ml, Ml ** 2])

    out = np.zeros(n)
    p_x, p_m = Xl.shape[1] + 1, Ml.shape[1]
    for i in range(n):
        idx = nbr[i]
        Yw, Xw, Mw = Yl[idx], Xl[idx], Ml[idx]
        Z = np.hstack([np.ones((w, 1)), Xw])
        # residualise y and M on X inside the window
        coef, *_ = np.linalg.lstsq(Z, np.hstack([Yw, Mw]), rcond=None)
        res = np.hstack([Yw, Mw]) - Z @ coef
        ry, rm = res[:, :1], res[:, 1:]
        B = np.hstack([np.ones((w, 1)), rm])
        c2, *_ = np.linalg.lstsq(B, ry, rcond=None)
        resid = ry - B @ c2
        sse, sst = float((resid ** 2).sum()), float(((ry - ry.mean()) ** 2).sum())
        r2 = 1.0 - sse / max(sst, 1e-12)
        dof = w - p_x - p_m - 1
        r2_adj = 1.0 - (1.0 - r2) * (w - 1) / max(dof, 1)  # small-window debias
        r2_adj = min(max(r2_adj, 0.0), 0.999)
        out[i] = -0.5 * math.log(1.0 - r2_adj)
    return out


def ksg_cmi(y, x, m, k=5):
    """Frenzel-Pompe KSG estimator of I(y; m | x); used as a cross-check."""
    y = _normal_scores(np.asarray(y)[:, None])
    x = _normal_scores(np.asarray(x))
    m = _normal_scores(np.asarray(m))
    yxm = np.hstack([y, x, m])
    yx, xm = np.hstack([y, x]), np.hstack([x, m])
    n = yxm.shape[0]
    t_all = cKDTree(yxm)
    d, _ = t_all.query(yxm, k=k + 1, p=np.inf)
    eps = d[:, k]

    def count(data):
        t = cKDTree(data)
        return np.array([len(t.query_ball_point(p, r - 1e-12, p=np.inf)) - 1
                         for p, r in zip(data, eps)])

    n_yx, n_xm, n_x = count(yx), count(xm), count(x)
    return float(digamma(k) - np.mean(digamma(n_yx + 1) + digamma(n_xm + 1)
                                      - digamma(n_x + 1)))


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #

def tune_sigmoid_gate(score, p_mlp, p_gnn, y, va):
    """Pick threshold/temperature of w = sigmoid((score - tau)/s) on validation."""
    def soft(tau, s):
        return 1.0 / (1.0 + np.exp(-np.clip((score - tau) / s, -60, 60)))

    best = (math.inf, None)
    spread = float(np.std(score)) + 1e-12
    taus = np.quantile(score, np.linspace(0.05, 0.95, 19))
    for tau in taus:
        for s in [1e-4 * spread, 0.02 * spread, 0.05 * spread, 0.1 * spread,
                  0.25 * spread, 0.5 * spread, 1.0 * spread]:
            w = soft(tau, s)
            pred = (1 - w) * p_mlp + w * p_gnn
            mse = float(np.mean((pred[va] - y[va]) ** 2))
            if mse < best[0]:
                best = (mse, (tau, s))
    return soft(*best[1])


def local_mean_gate(context, src, values, window=160):
    """Local mean over the labelled nodes `src` of a per-node quantity."""
    tree = cKDTree(context[src])
    w = min(window, len(src))
    _, nbr = tree.query(context, k=w)
    return values[nbr].mean(axis=1)


def learned_router(feats, va, gap_va, seed):
    """Small MLP router trained on validation residual gaps."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(feats.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-3)
    Xv = torch.tensor(feats[va], dtype=torch.float32)
    t = torch.tensor(gap_va, dtype=torch.float32)
    t = t / (t.abs().std() + 1e-8)
    for _ in range(400):
        opt.zero_grad()
        nn.functional.mse_loss(net(Xv).squeeze(-1), t).backward()
        opt.step()
    with torch.no_grad():
        return net(torch.tensor(feats, dtype=torch.float32)).squeeze(-1).numpy()


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #

def run_once(scenario, seed, window=160, use_coords=False, verbose=False):
    data = make_dataset(scenario, seed)
    n, X_np, M_np, y_np = data["n"], data["X"], data["M"], data["y"]
    tr, va, te = split_nodes(n, seed)
    A = row_normalized(data["rows"], data["cols"], n)
    # `use_coords`: the experts also see the location, so a single model could in
    # principle learn the regime structure (and its own gating) end to end.
    feat_np = np.hstack([X_np, data["coords"].astype(np.float32)]).astype(
        np.float32) if use_coords else X_np
    d_in = feat_np.shape[1]
    X = torch.tensor(feat_np)
    y = torch.tensor(y_np)
    tr_t, va_t = torch.tensor(tr), torch.tensor(va)

    torch.manual_seed(seed)
    p_mlp, _ = train_model(MLP(d_in), X, A, y, tr_t, va_t)
    torch.manual_seed(seed + 1)
    p_gnn, _ = train_model(SAGE(d_in), X, A, y, tr_t, va_t)

    # Mowst-style confidence: dispersion of a small MLP ensemble (weak expert only)
    ens = []
    for j in range(5):
        torch.manual_seed(1000 * seed + j)
        pj, _ = train_model(MLP(d_in), X, A, y, tr_t, va_t, epochs=400,
                            patience=80)
        ens.append(pj)
    conf_score = np.std(np.vstack(ens), axis=0)       # high = unconfident

    err_mlp = (p_mlp - y_np) ** 2
    err_gnn = (p_gnn - y_np) ** 2
    gap = err_mlp - err_gnn                            # >0 means GNN is better

    # Context space in which every gate forms its local windows. Scenario C has
    # no coordinates, so the windows must be found in feature space.
    context = (X_np - X_np.mean(0)) / (X_np.std(0) + 1e-8) \
        if scenario == "C" else data["coords"]
    labelled = np.concatenate([tr, va])
    cmi_hat = local_cmi_copula(context, labelled, y_np, X_np, M_np, window=window)

    scores = {
        "gate-cmi": cmi_hat,
        "gate-cmi-true": data["cmi_true"].astype(float),
        "gate-conf": conf_score,
        "gate-mlpres": local_mean_gate(context, va, err_mlp[va], window=window),
        "gate-risk": local_mean_gate(context, va, gap[va], window=window),
    }
    deg = np.bincount(data["rows"], minlength=n).astype(np.float32)
    feats = np.hstack([X_np, M_np, data["coords"], deg[:, None],
                       p_mlp[:, None], p_gnn[:, None]])
    scores["gate-router"] = learned_router(feats, va, gap[va], seed)

    preds = {"mlp": p_mlp, "gnn": p_gnn, "ens-0.5": 0.5 * (p_mlp + p_gnn)}

    alphas = np.linspace(0, 1, 51)
    mse_a = [np.mean(((1 - a) * p_mlp[va] + a * p_gnn[va] - y_np[va]) ** 2)
             for a in alphas]
    a_star = alphas[int(np.argmin(mse_a))]
    preds["ens-alpha"] = (1 - a_star) * p_mlp + a_star * p_gnn

    gates = {}
    for name, sc in scores.items():
        w = tune_sigmoid_gate(sc, p_mlp, p_gnn, y_np, va)
        gates[name] = w
        preds[name] = (1 - w) * p_mlp + w * p_gnn

    # oracle on the true generating block, decided on validation nodes only
    w_block = np.zeros(n)
    for b in np.unique(data["block"]):
        sel_va = va[data["block"][va] == b]
        if len(sel_va) and gap[sel_va].mean() > 0:
            w_block[data["block"] == b] = 1.0
    preds["oracle-block"] = (1 - w_block) * p_mlp + w_block * p_gnn

    w_node = (gap > 0).astype(float)                   # uses test labels: upper bound
    preds["oracle-node"] = (1 - w_node) * p_mlp + w_node * p_gnn

    var_te = float(np.var(y_np[te]))
    res = {k: float(np.mean((v[te] - y_np[te]) ** 2)) for k, v in preds.items()}
    out = {"scenario": scenario, "seed": seed, "use_coords": use_coords,
           "var_test": var_te, "mse": res,
           "r2": {k: 1 - v / var_te for k, v in res.items()},
           "alpha_star": float(a_star)}

    te_mask = te
    out["corr_cmi_gap"] = float(spearmanr(cmi_hat[te_mask], gap[te_mask]).statistic)
    out["corr_cmitrue_gap"] = float(
        spearmanr(data["cmi_true"][te_mask], gap[te_mask]).statistic)
    out["corr_cmi_cmitrue"] = float(
        spearmanr(cmi_hat[te_mask], data["cmi_true"][te_mask]).statistic)
    out["corr_risk_gap"] = float(
        spearmanr(scores["gate-risk"][te_mask], gap[te_mask]).statistic)
    out["frac_gnn_better"] = float(np.mean(gap[te_mask] > 0))
    # per-block diagnostics
    out["block_gap"] = {int(b): float(gap[te_mask][data["block"][te_mask] == b].mean())
                        for b in np.unique(data["block"])}
    out["block_cmi_hat"] = {int(b): float(cmi_hat[te_mask][data["block"][te_mask] == b].mean())
                            for b in np.unique(data["block"])}
    out["block_cmi_true"] = {int(b): float(data["cmi_true"][data["block"] == b].mean())
                             for b in np.unique(data["block"])}
    if verbose:
        print(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #

METHODS = ["mlp", "gnn", "ens-0.5", "ens-alpha", "gate-cmi", "gate-cmi-true",
           "gate-conf", "gate-mlpres", "gate-risk", "gate-router",
           "oracle-block", "oracle-node"]


def paired(runs, a, b):
    """Paired difference mse[b] - mse[a] (positive = a is better) with t-test."""
    va = np.array([r["mse"][a] for r in runs])
    vb = np.array([r["mse"][b] for r in runs])
    d = vb - va
    sd = d.std(ddof=1)
    t = d.mean() / (sd / math.sqrt(len(d))) if sd > 0 else math.inf
    return d.mean(), sd, t


def summarize(runs):
    lines = []
    scen, coords = runs[0]["scenario"], runs[0]["use_coords"]
    tag = "coords given to experts" if coords else "no coordinates"
    lines.append(f"### Scenario {scen} -- {tag}  (n_seeds={len(runs)})\n")
    lines.append("| method | test MSE (mean +/- sd) | test R2 | paired d vs best single |")
    lines.append("|---|---|---|---|")
    best_single = min(["mlp", "gnn"],
                      key=lambda m: np.mean([r["mse"][m] for r in runs]))
    base = np.array([r["mse"][best_single] for r in runs])
    for m in METHODS:
        v = np.array([r["mse"][m] for r in runs])
        r2 = np.array([r["r2"][m] for r in runs])
        dif = base - v
        lines.append(f"| {m} | {v.mean():.4f} +/- {v.std(ddof=1):.4f} | "
                     f"{r2.mean():.4f} | {dif.mean():+.4f} +/- {dif.std(ddof=1):.4f} |")
    lines.append(f"\nbest single expert = `{best_single}`; "
                 f"alpha* (global blend) = "
                 f"{np.mean([r['alpha_star'] for r in runs]):.2f}\n")

    lines.append("Paired comparisons (positive = first method better), "
                 "mean diff +/- sd, paired t:")
    for a, b in [("gate-cmi", best_single), ("gate-cmi", "ens-alpha"),
                 ("gate-cmi", "gate-risk"), ("gate-cmi", "gate-conf"),
                 ("gate-cmi", "gate-router"), ("gate-cmi", "oracle-block"),
                 ("gate-risk", "ens-alpha"), ("gate-cmi-true", "gate-cmi"),
                 ("oracle-node", best_single)]:
        m, sd, t = paired(runs, a, b)
        lines.append(f"- {a} vs {b}: {m:+.4f} +/- {sd:.4f}  (t={t:+.2f})")

    lines.append("")
    for key, label in [("corr_cmi_gap", "Spearman(CMI_hat, err_mlp-err_gnn)"),
                       ("corr_cmitrue_gap", "Spearman(CMI_true, gap)"),
                       ("corr_cmi_cmitrue", "Spearman(CMI_hat, CMI_true)"),
                       ("corr_risk_gap", "Spearman(local risk gate, gap)"),
                       ("frac_gnn_better", "fraction of test nodes GNN better")]:
        v = np.array([r[key] for r in runs])
        lines.append(f"- {label}: {v.mean():+.3f} +/- {v.std(ddof=1):.3f}")
    blocks = sorted(runs[0]["block_gap"])
    lines.append("\n| block | mean err_mlp-err_gnn | mean CMI_hat | CMI_true |")
    lines.append("|---|---|---|---|")
    for b in blocks:
        g = np.mean([r["block_gap"][b] for r in runs])
        c = np.mean([r["block_cmi_hat"][b] for r in runs])
        ct = np.mean([r["block_cmi_true"][b] for r in runs])
        lines.append(f"| {b} | {g:+.4f} | {c:.4f} | {ct:.4f} |")
    return "\n".join(lines) + "\n"


def ksg_crosscheck(seed=0, n_anchor=60, window=160):
    """Spearman agreement between the copula estimator and KSG on real windows."""
    data = make_dataset("A", seed)
    tr, va, _ = split_nodes(data["n"], seed)
    labelled = np.concatenate([tr, va])
    ctx = data["coords"]
    cop = local_cmi_copula(ctx, labelled, data["y"], data["X"], data["M"], window)
    rng = np.random.default_rng(seed)
    anchors = rng.choice(data["n"], n_anchor, replace=False)
    tree = cKDTree(ctx[labelled])
    _, nbr = tree.query(ctx[anchors], k=window)
    ks = []
    for row in nbr:
        idx = labelled[row]
        ks.append(ksg_cmi(data["y"][idx], data["X"][idx], data["M"][idx], k=5))
    rho = spearmanr(cop[anchors], np.array(ks)).statistic
    return {"spearman_copula_vs_ksg": float(rho), "n_anchor": n_anchor,
            "window": window}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--scenarios", default="A,B")
    ap.add_argument("--window", type=int, default=160)
    ap.add_argument("--ksg", action="store_true")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    all_runs, report = {}, []
    for scen in args.scenarios.split(","):
        # scenario C has no coordinates by construction
        for coords in ((False,) if scen == "C" else (False, True)):
            runs = []
            for s in range(args.seeds):
                r = run_once(scen, s, window=args.window, use_coords=coords)
                runs.append(r)
                print(f"[{scen} coords={int(coords)} seed {s}] " + "  ".join(
                    f"{m}={r['mse'][m]:.4f}" for m in METHODS))
            all_runs[f"{scen}_coords{int(coords)}"] = runs
            report.append(summarize(runs))
            print(report[-1])

    extra = {}
    if args.ksg:
        extra = ksg_crosscheck(window=args.window)
        print(extra)

    with open(os.path.join(RESULTS_DIR, "runs.json"), "w") as f:
        json.dump({"runs": all_runs, "ksg": extra,
                   "seconds": time.time() - t0}, f, indent=1)
    with open(os.path.join(RESULTS_DIR, "summary.md"), "w") as f:
        f.write("\n".join(report))
        if extra:
            f.write(f"\nKSG cross-check: {extra}\n")
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
