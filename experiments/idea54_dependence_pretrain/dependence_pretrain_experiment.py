#!/usr/bin/env python3
"""Idea #54: pretrain a GNN by recovering local conditional dependencies.

Non-spatial stochastic block model. Locality is the 1-hop graph neighborhood.
The local conditional dependence target is the linear-head coefficient of each
feature on the other features inside that neighborhood.

Dependence pretraining masks part of that node-wise relationship vector and
asks the encoder to recover the masked entries. It is compared with masked
feature pretraining and training from scratch on a held-out graph whose
response depends on the local conditional slope.

A direct local linear head is reported as the existing estimator. It is not a
pretraining method.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


REGIMES = ("pos", "neg", "confounded", "null")
# True conditional slope of x2 on x1 given x3, x4.
TRUE_SLOPE = {"pos": 0.90, "neg": -0.90, "confounded": 0.0, "null": 0.0}
N_FEAT = 4
REL_DIM = N_FEAT * (N_FEAT - 1)  # 12 conditional coefficients


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def sbm_graph(n_comm: int, comm_size: int, p_in: float, p_out: float, rng: np.random.Generator):
    n = n_comm * comm_size
    comm = np.repeat(np.arange(n_comm), comm_size)
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if comm[i] == comm[j] else p_out
            if rng.random() < p:
                adj[i, j] = adj[j, i] = 1.0
    # Keep the graph connected enough for neighborhoods: add a cycle inside isolates.
    deg = adj.sum(axis=1)
    for i in np.where(deg == 0)[0]:
        mates = np.where(comm == comm[i])[0]
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj[i, j] = adj[j, i] = 1.0
    return adj, comm


def one_hop_lists(adj: np.ndarray) -> list[np.ndarray]:
    n = adj.shape[0]
    reach = (adj + np.eye(n)) > 0
    return [np.flatnonzero(reach[i]) for i in range(n)]


def neighbor_mean_matrix(adj: np.ndarray) -> np.ndarray:
    """Row-normalized adjacency with self-loops, for mean aggregation."""
    a = adj + np.eye(adj.shape[0])
    deg = a.sum(axis=1, keepdims=True)
    return a / np.maximum(deg, 1.0)


def sample_features(regime: str, n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros((n, N_FEAT), dtype=np.float64)
    if regime == "pos":
        x[:, 0] = rng.normal(size=n)
        x[:, 2] = rng.normal(size=n)
        x[:, 3] = rng.normal(size=n)
        x[:, 1] = 0.90 * x[:, 0] + np.sqrt(1.0 - 0.90**2) * rng.normal(size=n)
    elif regime == "neg":
        x[:, 0] = rng.normal(size=n)
        x[:, 2] = rng.normal(size=n)
        x[:, 3] = rng.normal(size=n)
        x[:, 1] = -0.90 * x[:, 0] + np.sqrt(1.0 - 0.90**2) * rng.normal(size=n)
    elif regime == "confounded":
        # Marginal corr(x1, x2) is high; conditional slope given x3 is near 0.
        x[:, 2] = rng.normal(size=n)
        x[:, 3] = rng.normal(size=n)
        x[:, 0] = 0.85 * x[:, 2] + np.sqrt(1.0 - 0.85**2) * rng.normal(size=n)
        x[:, 1] = 0.85 * x[:, 2] + np.sqrt(1.0 - 0.85**2) * rng.normal(size=n)
    elif regime == "null":
        x[:] = rng.normal(size=(n, N_FEAT))
    else:
        raise ValueError(regime)
    return x


def make_graph(rng: np.random.Generator, n_comm: int = 8, comm_size: int = 32, task: str = "slope"):
    adj, comm = sbm_graph(n_comm, comm_size, p_in=0.45, p_out=0.002, rng=rng)
    # Each regime occupies two communities. Assignment is reshuffled per graph.
    order = np.repeat(np.arange(len(REGIMES)), n_comm // len(REGIMES))
    rng.shuffle(order)
    regimes = [REGIMES[k] for k in order]
    x = np.zeros((adj.shape[0], N_FEAT), dtype=np.float64)
    slope = np.zeros(adj.shape[0], dtype=np.float64)
    for c, regime in enumerate(regimes):
        idx = np.flatnonzero(comm == c)
        x[idx] = sample_features(regime, len(idx), rng)
        slope[idx] = TRUE_SLOPE[regime]
    noise = 0.35 * rng.normal(size=adj.shape[0])
    if task == "slope":
        # Response uses the local conditional slope. Marginals alone do not fix it.
        y = x[:, 0] * slope + noise
    elif task == "marginal":
        # Control: the same features, but the response ignores local dependence.
        y = x[:, 0] + noise
    else:
        raise ValueError(task)
    hops = one_hop_lists(adj)
    return {
        "adj": adj,
        "comm": comm,
        "regimes": regimes,
        "x": x,
        "y": y,
        "slope": slope,
        "hops": hops,
        "agg": neighbor_mean_matrix(adj),
    }


def ridge_coef(design: np.ndarray, target: np.ndarray, lam: float) -> np.ndarray:
    """Ridge with intercept. Returns coefficients for the columns of design."""
    n, p = design.shape
    xtx = design.T @ design
    xtx.flat[:: p + 1] += lam
    xty = design.T @ target
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx, xty, rcond=None)[0]


def local_conditional_heads(x: np.ndarray, hops: list[np.ndarray], lam: float = 0.2) -> np.ndarray:
    """Node-wise conditional linear heads on the graph neighborhood.

    Entry (i, j, k) is the ridge coefficient of feature j on feature k,
    controlling for the other features, estimated inside the neighborhood of i.
    The returned matrix is n by 12, ordered by target feature then predictor.
    """
    n = x.shape[0]
    out = np.zeros((n, REL_DIM), dtype=np.float64)
    for i in range(n):
        idx = hops[i]
        local = x[idx]
        local = local - local.mean(axis=0, keepdims=True)
        col = 0
        for target in range(N_FEAT):
            predictors = [k for k in range(N_FEAT) if k != target]
            coef = ridge_coef(local[:, predictors], local[:, target], lam)
            for value in coef:
                out[i, col] = value
                col += 1
    return out


def slope_x2_on_x1(rel: np.ndarray) -> np.ndarray:
    """Conditional coefficient of x2 on x1. Target feature 1, predictors 0,2,3."""
    # Block for target 1 starts at column 3; first predictor in that block is x1.
    return rel[:, 3]


def marginal_corr_x1_x2(x: np.ndarray, hops: list[np.ndarray]) -> np.ndarray:
    out = np.zeros(x.shape[0], dtype=np.float64)
    for i, idx in enumerate(hops):
        a = x[idx, 0]
        b = x[idx, 1]
        if a.std() < 1e-8 or b.std() < 1e-8:
            out[i] = 0.0
        else:
            out[i] = np.corrcoef(a, b)[0, 1]
    return out


def neighborhood_moments(x: np.ndarray, hops: list[np.ndarray]) -> np.ndarray:
    """Mean and covariance upper triangle inside each neighborhood."""
    n = x.shape[0]
    tri = [(a, b) for a in range(N_FEAT) for b in range(a, N_FEAT)]
    out = np.zeros((n, N_FEAT + len(tri)), dtype=np.float64)
    for i, idx in enumerate(hops):
        local = x[idx]
        mu = local.mean(axis=0)
        xc = local - mu
        denom = max(len(idx) - 1, 1)
        cov = (xc.T @ xc) / denom
        out[i, :N_FEAT] = mu
        out[i, N_FEAT:] = [cov[a, b] for a, b in tri]
    return out


def encoder_input(x: np.ndarray, hops: list[np.ndarray]) -> np.ndarray:
    moments = neighborhood_moments(x, hops)
    feat = np.concatenate([x, moments], axis=1)
    # Neighborhood moments and raw features live on different scales.
    # Standardize columns on this graph so every method sees the same inputs.
    mu = feat.mean(axis=0, keepdims=True)
    sd = feat.std(axis=0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    return (feat - mu) / sd


class MeanGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.l1 = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU())
        self.l2 = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU())

    def forward(self, feat: torch.Tensor, agg: torch.Tensor) -> torch.Tensor:
        h = self.inp(feat)
        h = self.l1(torch.cat([h, agg @ h], dim=1))
        h = self.l2(torch.cat([h, agg @ h], dim=1))
        return h


class GenericPredictor(nn.Module):
    """Head used when the response is not a product of x1 and a local slope."""

    def __init__(self, encoder: MeanGNN, hidden: int = 32):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(hidden + N_FEAT, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feat: torch.Tensor, raw_x: torch.Tensor, agg: torch.Tensor) -> torch.Tensor:
        h = self.encoder(feat, agg)
        return self.head(torch.cat([h, raw_x], dim=1)).squeeze(-1)


class Predictor(nn.Module):
    """Shared downstream head.

    The response is generated as x1 times a local conditional slope. A head that
    only adds the embedding to the covariates cannot form that product. Every
    method therefore predicts a slope from the node embedding and returns
    x1 * slope, plus a small residual from the embedding and the raw features.
    """

    def __init__(self, encoder: MeanGNN, hidden: int = 32):
        super().__init__()
        self.encoder = encoder
        self.slope_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.residual = nn.Sequential(
            nn.Linear(hidden + N_FEAT, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feat: torch.Tensor, raw_x: torch.Tensor, agg: torch.Tensor) -> torch.Tensor:
        h = self.encoder(feat, agg)
        slope = self.slope_head(h).squeeze(-1)
        resid = self.residual(torch.cat([h, raw_x], dim=1)).squeeze(-1)
        return raw_x[:, 0] * slope + resid


def to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.tensor(array, dtype=torch.float32)


def pretrain_dependence(
    graphs: list[dict],
    in_dim: int,
    epochs: int,
    seed: int,
    shuffle_targets: bool = False,
) -> tuple[MeanGNN, nn.Module, float]:
    torch.manual_seed(seed)
    encoder = MeanGNN(in_dim)
    # The decoder sees the node embedding only. Unmasked relationship entries
    # are not copied in, so recovery has to come from the graph representation.
    decoder = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, REL_DIM))
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)
    packed = []
    rng = np.random.default_rng(seed + 17)
    for g in graphs:
        rel = g["rel"].copy()
        if shuffle_targets:
            rel = rel[rng.permutation(len(rel))]
        packed.append(
            (
                to_tensor(g["feat"]),
                to_tensor(g["agg"]),
                to_tensor(rel),
            )
        )
    last = 0.0
    for _ in range(epochs):
        total = 0.0
        for feat, agg, rel in packed:
            mask = torch.tensor(rng.random(rel.shape) < 0.5)
            # Always mask at least one entry per node.
            empty = ~mask.any(dim=1)
            if empty.any():
                mask[empty, 0] = True
            h = encoder(feat, agg)
            pred = decoder(h)
            loss = ((pred - rel) ** 2)[mask].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        last = total / len(packed)
    return encoder, decoder, last


def pretrain_mask(graphs: list[dict], in_dim: int, epochs: int, seed: int) -> tuple[MeanGNN, float]:
    torch.manual_seed(seed + 101)
    encoder = MeanGNN(in_dim)
    mask_token = nn.Parameter(torch.zeros(N_FEAT))
    decoder = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, N_FEAT))
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()) + [mask_token],
        lr=1e-3,
    )
    rng = np.random.default_rng(seed + 29)
    last = 0.0
    for _ in range(epochs):
        total = 0.0
        for g in graphs:
            n = g["x"].shape[0]
            masked = rng.random(n) < 0.5
            if not masked.any():
                masked[0] = True
            x_vis = g["x"].copy()
            x_vis[masked] = 0.0
            # Moments are recomputed from visible features so the mask is not leaked.
            feat = encoder_input(x_vis, g["hops"])
            feat_t = to_tensor(feat)
            # Put the learned mask token on masked nodes' raw-feature slots.
            feat_t = feat_t.clone()
            mask_t = torch.tensor(masked)
            feat_t[mask_t, :N_FEAT] = mask_token
            h = encoder(feat_t, to_tensor(g["agg"]))
            pred = decoder(h)
            target = to_tensor(g["x"])
            loss = ((pred - target) ** 2)[mask_t].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        last = total / len(graphs)
    return encoder, last


@torch.no_grad()
def recover_masked(encoder: MeanGNN, decoder: nn.Module, graph: dict, seed: int) -> float:
    """MSE of masked relationship entries on a graph the encoder was not trained on."""
    rel = to_tensor(graph["rel"])
    rng = np.random.default_rng(seed)
    mask = torch.tensor(rng.random(rel.shape) < 0.5)
    h = encoder(to_tensor(graph["feat"]), to_tensor(graph["agg"]))
    pred = decoder(h)
    return float(((pred - rel) ** 2)[mask].mean())


def split_labels(comm: np.ndarray, rng: np.random.Generator, n_train: int, n_val: int):
    train, val, test = [], [], []
    for c in np.unique(comm):
        idx = np.flatnonzero(comm == c)
        rng.shuffle(idx)
        train.extend(idx[:n_train].tolist())
        val.extend(idx[n_train : n_train + n_val].tolist())
        test.extend(idx[n_train + n_val :].tolist())
    return np.array(train), np.array(val), np.array(test)


def finetune_predictor(
    pretrained: MeanGNN | None,
    graph: dict,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    in_dim: int,
    seed: int,
    epochs: int = 250,
    head: str = "slope",
) -> float:
    torch.manual_seed(seed)
    encoder = MeanGNN(in_dim)
    if pretrained is not None:
        encoder.load_state_dict(pretrained.state_dict())
    model = Predictor(encoder) if head == "slope" else GenericPredictor(encoder)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    feat = to_tensor(graph["feat"])
    raw = to_tensor(graph["x"])
    agg = to_tensor(graph["agg"])
    y = to_tensor(graph["y"])
    train_t = torch.tensor(train_idx)
    val_t = torch.tensor(val_idx)
    best_state = None
    best_val = float("inf")
    stall = 0
    for _ in range(epochs):
        model.train()
        pred = model(feat, raw, agg)
        loss = ((pred[train_t] - y[train_t]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val = float(((model(feat, raw, agg)[val_t] - y[val_t]) ** 2).mean())
        if val + 1e-5 < best_val:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stall = 0
        else:
            stall += 1
            if stall >= 30:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(feat, raw, agg).numpy()
    err = pred[test_idx] - graph["y"][test_idx]
    return float(np.mean(err**2))


def frozen_predictor(
    encoder: MeanGNN,
    graph: dict,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    epochs: int = 300,
    head: str = "slope",
) -> float:
    """Train only the prediction head. The pretrained encoder stays frozen."""
    torch.manual_seed(seed)
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
    model = Predictor(encoder) if head == "slope" else GenericPredictor(encoder)
    opt = torch.optim.Adam(
        [p for name, p in model.named_parameters() if not name.startswith("encoder")],
        lr=1e-2,
    )
    feat = to_tensor(graph["feat"])
    raw = to_tensor(graph["x"])
    agg = to_tensor(graph["agg"])
    y = to_tensor(graph["y"])
    train_t = torch.tensor(train_idx)
    val_t = torch.tensor(val_idx)
    best_state = None
    best_val = float("inf")
    stall = 0
    for _ in range(epochs):
        model.train()
        encoder.eval()
        pred = model(feat, raw, agg)
        loss = ((pred[train_t] - y[train_t]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val = float(((model(feat, raw, agg)[val_t] - y[val_t]) ** 2).mean())
        if val + 1e-5 < best_val:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stall = 0
        else:
            stall += 1
            if stall >= 40:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(feat, raw, agg).numpy()
    for param in encoder.parameters():
        param.requires_grad_(True)
    err = pred[test_idx] - graph["y"][test_idx]
    return float(np.mean(err**2))


def ridge_predict(x_train, y_train, x_test, lam: float = 1.0) -> np.ndarray:
    mu = x_train.mean(axis=0, keepdims=True)
    sd = x_train.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    xt = (x_train - mu) / sd
    xe = (x_test - mu) / sd
    xt = np.concatenate([np.ones((len(xt), 1)), xt], axis=1)
    xe = np.concatenate([np.ones((len(xe), 1)), xe], axis=1)
    coef = ridge_coef(xt, y_train, lam)
    return xe @ coef


def paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = a - b
    mean = float(d.mean())
    if len(d) < 2 or d.std(ddof=1) < 1e-12:
        return mean, float("nan")
    t = mean / (d.std(ddof=1) / np.sqrt(len(d)))
    return mean, float(t)


def summarize(values: list[float]) -> str:
    arr = np.asarray(values, dtype=np.float64)
    return f"{arr.mean():.3f} ± {arr.std(ddof=1):.3f}"


def prepare_graph(rng: np.random.Generator, task: str = "slope") -> dict:
    g = make_graph(rng, task=task)
    g["rel"] = local_conditional_heads(g["x"], g["hops"])
    g["feat"] = encoder_input(g["x"], g["hops"])
    g["cond_slope"] = slope_x2_on_x1(g["rel"])
    g["marg_corr"] = marginal_corr_x1_x2(g["x"], g["hops"])
    return g


def run_seed(seed: int, n_source: int, pre_epochs: int, task: str = "slope") -> dict:
    head = "slope" if task == "slope" else "generic"
    rng = np.random.default_rng(seed)
    source = [prepare_graph(rng, task=task) for _ in range(n_source)]
    held = prepare_graph(rng, task=task)
    in_dim = held["feat"].shape[1]

    dep_enc, dep_dec, dep_loss = pretrain_dependence(source, in_dim, pre_epochs, seed, shuffle_targets=False)
    shuf_enc, shuf_dec, shuf_loss = pretrain_dependence(source, in_dim, pre_epochs, seed + 3, shuffle_targets=True)
    mask_enc, mask_loss = pretrain_mask(source, in_dim, pre_epochs, seed)

    # Recovery on the held-out graph, using the decoder trained on source graphs.
    # The shuffled decoder was trained on permuted targets, so its recovery is a control.
    dep_recover = recover_masked(dep_enc, dep_dec, held, seed + 5)
    shuf_recover = recover_masked(shuf_enc, shuf_dec, held, seed + 5)
    # Baseline: predict each masked entry by the mean of that entry on source graphs.
    source_rel = np.concatenate([g["rel"] for g in source], axis=0)
    mean_rel = source_rel.mean(axis=0, keepdims=True)
    rng_m = np.random.default_rng(seed + 5)
    mask = rng_m.random(held["rel"].shape) < 0.5
    mean_recover = float(np.mean(((held["rel"] - mean_rel) ** 2)[mask]))

    split_rng = np.random.default_rng(seed + 1000)
    train_idx, val_idx, test_idx = split_labels(held["comm"], split_rng, n_train=2, n_val=2)

    mse = {
        "scratch": finetune_predictor(None, held, train_idx, val_idx, test_idx, in_dim, seed + 7, head=head),
        "mask": finetune_predictor(mask_enc, held, train_idx, val_idx, test_idx, in_dim, seed + 7, head=head),
        "dependence": finetune_predictor(dep_enc, held, train_idx, val_idx, test_idx, in_dim, seed + 7, head=head),
        "dependence_shuffled": finetune_predictor(
            shuf_enc, held, train_idx, val_idx, test_idx, in_dim, seed + 7, head=head
        ),
    }
    torch.manual_seed(seed + 7)
    scratch_enc = MeanGNN(in_dim)
    mse["scratch_frozen"] = frozen_predictor(
        scratch_enc, held, train_idx, val_idx, test_idx, seed + 7, head=head
    )
    mse["mask_frozen"] = frozen_predictor(
        mask_enc, held, train_idx, val_idx, test_idx, seed + 7, head=head
    )
    mse["dependence_frozen"] = frozen_predictor(
        dep_enc, held, train_idx, val_idx, test_idx, seed + 7, head=head
    )

    # Direct estimators use no downstream labels.
    yhat_cond = held["x"][:, 0] * held["cond_slope"]
    yhat_marg = held["x"][:, 0] * held["marg_corr"]
    mse["local_conditional_head"] = float(np.mean((yhat_cond[test_idx] - held["y"][test_idx]) ** 2))
    mse["local_marginal_corr"] = float(np.mean((yhat_marg[test_idx] - held["y"][test_idx]) ** 2))

    # Zero-shot use of the dependence decoder: recover the relationship vector
    # on the held-out graph, then predict with the decoded conditional slope.
    dep_enc.eval()
    dep_dec.eval()
    with torch.no_grad():
        h_dep = dep_enc(to_tensor(held["feat"]), to_tensor(held["agg"]))
        decoded = dep_dec(h_dep).numpy()
    yhat_dec = held["x"][:, 0] * decoded[:, 3]
    mse["dependence_zero_shot"] = float(np.mean((yhat_dec[test_idx] - held["y"][test_idx]) ** 2))
    slope_corr = float(np.corrcoef(decoded[:, 3], held["cond_slope"])[0, 1])

    feat_train = held["x"][train_idx]
    y_train = held["y"][train_idx]
    mse["raw_feature_ridge"] = float(
        np.mean((ridge_predict(feat_train, y_train, held["x"][test_idx]) - held["y"][test_idx]) ** 2)
    )

    # How well the local head tracks the true conditional slope, by regime.
    slope_mae = {}
    for regime in REGIMES:
        nodes = []
        for c, name in enumerate(held["regimes"]):
            if name == regime:
                nodes.extend(np.flatnonzero(held["comm"] == c).tolist())
        nodes = np.asarray(nodes)
        slope_mae[regime] = float(np.mean(np.abs(held["cond_slope"][nodes] - TRUE_SLOPE[regime])))

    # Confounded communities: marginal correlation stays high while the conditional slope is near 0.
    conf_nodes = []
    for c, name in enumerate(held["regimes"]):
        if name == "confounded":
            conf_nodes.extend(np.flatnonzero(held["comm"] == c).tolist())
    conf_nodes = np.asarray(conf_nodes)

    hop_sizes = [len(h) for h in held["hops"]]
    same_regime = []
    comm = held["comm"]
    regimes = held["regimes"]
    for i, nbrs in enumerate(held["hops"]):
        same_regime.append(np.mean([regimes[comm[j]] == regimes[comm[i]] for j in nbrs]))

    return {
        "seed": seed,
        "mse": mse,
        "dep_pretrain_loss": dep_loss,
        "mask_pretrain_loss": mask_loss,
        "shuf_pretrain_loss": shuf_loss,
        "recover_mse": {
            "dependence": dep_recover,
            "shuffled": shuf_recover,
            "source_mean": mean_recover,
        },
        "slope_mae": slope_mae,
        "decoded_slope_corr": slope_corr,
        "confounded_marginal_corr": float(np.mean(held["marg_corr"][conf_nodes])),
        "confounded_conditional_slope": float(np.mean(held["cond_slope"][conf_nodes])),
        "mean_hop": float(np.mean(hop_sizes)),
        "regime_purity": float(np.mean(same_regime)),
        "n_test": int(len(test_idx)),
        "n_train": int(len(train_idx)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--source-graphs", type=int, default=4)
    parser.add_argument("--pre-epochs", type=int, default=120)
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument("--task", type=str, default="slope", choices=("slope", "marginal"))
    args = parser.parse_args()

    torch.set_num_threads(4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rows = []
    for seed in range(args.seeds):
        row = run_seed(seed, args.source_graphs, args.pre_epochs, task=args.task)
        rows.append(row)
        print(
            f"seed {seed}: dep {row['mse']['dependence']:.3f} "
            f"mask {row['mse']['mask']:.3f} scratch {row['mse']['scratch']:.3f} "
            f"head {row['mse']['local_conditional_head']:.3f}",
            flush=True,
        )
    elapsed = time.time() - t0

    methods = [
        "local_conditional_head",
        "dependence_zero_shot",
        "local_marginal_corr",
        "raw_feature_ridge",
        "scratch",
        "mask",
        "dependence",
        "dependence_shuffled",
        "scratch_frozen",
        "mask_frozen",
        "dependence_frozen",
    ]
    lines = []
    lines.append("# Idea 54 dependence pretraining")
    lines.append("")
    lines.append(f"seeds: {args.seeds}")
    lines.append(f"source graphs per seed: {args.source_graphs}")
    lines.append(f"pretrain epochs: {args.pre_epochs}")
    lines.append(f"task: {args.task}")
    lines.append(f"elapsed_sec: {elapsed:.1f}")
    lines.append("")
    lines.append("## Held-out test MSE")
    lines.append("")
    lines.append("| method | test MSE |")
    lines.append("|---|---:|")
    packed = {m: np.array([r["mse"][m] for r in rows]) for m in methods}
    for m in methods:
        lines.append(f"| {m} | {summarize(packed[m].tolist())} |")
    lines.append("")
    lines.append("## Paired differences")
    lines.append("")
    comparisons = [
        ("dependence", "scratch"),
        ("dependence", "mask"),
        ("dependence", "dependence_shuffled"),
        ("mask", "scratch"),
        ("dependence_frozen", "scratch_frozen"),
        ("dependence_frozen", "mask_frozen"),
        ("mask_frozen", "scratch_frozen"),
        ("local_conditional_head", "dependence"),
        ("local_conditional_head", "mask"),
        ("local_conditional_head", "scratch"),
        ("local_conditional_head", "dependence_zero_shot"),
        ("dependence_zero_shot", "local_conditional_head"),
        ("local_marginal_corr", "local_conditional_head"),
    ]
    lines.append("| comparison | mean diff | paired t |")
    lines.append("|---|---:|---:|")
    diffs = {}
    for a, b in comparisons:
        mean, t = paired_t(packed[a], packed[b])
        diffs[f"{a}_minus_{b}"] = {"mean": mean, "t": t}
        lines.append(f"| {a} - {b} | {mean:.3f} | {t:.2f} |")
    lines.append("")
    lines.append("## Masked-relationship recovery on the held-out graph")
    lines.append("")
    for key in ("dependence", "shuffled", "source_mean"):
        vals = [r["recover_mse"][key] for r in rows]
        lines.append(f"- {key}: {summarize(vals)}")
    lines.append("")
    lines.append("## Local head versus true conditional slope")
    lines.append("")
    for regime in REGIMES:
        vals = [r["slope_mae"][regime] for r in rows]
        lines.append(f"- {regime} MAE: {summarize(vals)}")
    conf_m = [r["confounded_marginal_corr"] for r in rows]
    conf_c = [r["confounded_conditional_slope"] for r in rows]
    lines.append(f"- confounded marginal corr: {summarize(conf_m)}")
    lines.append(f"- confounded conditional slope: {summarize(conf_c)}")
    lines.append(f"- mean 1-hop size: {summarize([r['mean_hop'] for r in rows])}")
    lines.append(f"- neighborhood regime purity: {summarize([r['regime_purity'] for r in rows])}")
    lines.append(
        f"- decoded conditional slope vs local head, corr: {summarize([r['decoded_slope_corr'] for r in rows])}"
    )
    lines.append("")

    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary)
    payload = {
        "elapsed_sec": elapsed,
        "seeds": args.seeds,
        "source_graphs": args.source_graphs,
        "pre_epochs": args.pre_epochs,
        "task": args.task,
        "rows": rows,
        "diffs": diffs,
    }
    (out / "runs.json").write_text(json.dumps(payload, indent=2))
    print(summary)
    print(f"elapsed {elapsed:.1f}s")


if __name__ == "__main__":
    main()
