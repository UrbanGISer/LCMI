#!/usr/bin/env python3
"""Idea #23 retest: pretrain a GNN for local statistical dependency discovery.

Non-spatial stochastic block model. No coordinates. Locality is the graph
neighborhood. Local statistical objects come from linear heads:

- conditional dependence among features, from nodewise ridge on the 1-hop window
- local response slope and effect sign, from ridge of y on the features
- mechanism boundary, from disagreement of neighboring local slopes

The regime is latent and graph-smooth. It is visible in local feature
dependence, and the same regime sets the local response slope. Source graphs
are fully labeled simulations. The held-out graph exposes only a few labels.

#23 asks for four pretraining tasks, then recovery of local relationships on
an unseen graph, including transfer across scale, topology, function form, and
noise. The required comparisons are training from scratch, ordinary masked
feature pretraining, and a direct local linear head.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


N_FEAT = 3  # x1, x2, x3. The regime is latent.
REL_DIM = N_FEAT * (N_FEAT - 1)  # 6 conditional coefficients
SEEDS_DEFAULT = 8


def sbm_graph(
    n_comm: int,
    comm_size: int,
    p_in: float,
    p_out: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n = n_comm * comm_size
    comm = np.repeat(np.arange(n_comm), comm_size)
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if comm[i] == comm[j] else p_out
            if rng.random() < p:
                adj[i, j] = adj[j, i] = 1.0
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
    a = adj + np.eye(adj.shape[0])
    deg = a.sum(axis=1, keepdims=True)
    return a / np.maximum(deg, 1.0)


def graph_distance(adj: np.ndarray) -> np.ndarray:
    dist = shortest_path(csr_matrix(adj), directed=False, unweighted=True)
    finite = np.isfinite(dist)
    if not finite.all():
        fill = float(np.nanmax(np.where(finite, dist, np.nan))) + 1.0
        dist = np.where(finite, dist, fill)
    return dist


def smooth_latent(agg: np.ndarray, rng: np.random.Generator, steps: int = 5) -> np.ndarray:
    z = rng.normal(size=agg.shape[0])
    for _ in range(steps):
        z = agg @ z
    z = z - z.mean()
    sd = z.std()
    if sd < 1e-8:
        sd = 1.0
    return z / sd


def rho_from_z(z: np.ndarray) -> np.ndarray:
    return 0.75 * np.tanh(1.8 * z)


def slope_from_z(z: np.ndarray) -> np.ndarray:
    return 1.25 * np.tanh(1.8 * z)


def make_graph(
    rng: np.random.Generator,
    n_comm: int = 8,
    comm_size: int = 32,
    p_in: float = 0.45,
    p_out: float = 0.002,
    noise: float = 0.35,
    form: str = "linear",
) -> dict:
    adj, comm = sbm_graph(n_comm, comm_size, p_in, p_out, rng)
    hops = one_hop_lists(adj)
    agg = neighbor_mean_matrix(adj)
    n = adj.shape[0]
    z = smooth_latent(agg, rng)
    rho = rho_from_z(z)
    slope = slope_from_z(z)
    x = np.zeros((n, N_FEAT), dtype=np.float64)
    x[:, 0] = rng.normal(size=n)
    x[:, 2] = rng.normal(size=n)
    x[:, 1] = rho * x[:, 0] + np.sqrt(np.maximum(1.0 - rho**2, 1e-6)) * rng.normal(size=n)
    eps = noise * rng.normal(size=n)
    if form == "linear":
        y = slope * x[:, 0] + 0.40 * x[:, 1] + eps
    elif form == "nonlinear":
        y = slope * np.tanh(x[:, 0]) + 0.40 * x[:, 1] + eps
    else:
        raise ValueError(form)
    sign = np.where(slope >= 0.0, 1.0, 0.0)
    signed = np.where(slope >= 0.0, 1.0, -1.0)
    boundary = np.zeros(n, dtype=np.float64)
    for i, nbrs in enumerate(hops):
        if np.any(signed[nbrs] != signed[i]):
            boundary[i] = 1.0
    return {
        "adj": adj,
        "comm": comm,
        "x": x,
        "y": y,
        "z": z,
        "rho": rho,
        "slope": slope,
        "sign": sign,
        "boundary": boundary,
        "hops": hops,
        "agg": agg,
        "dist": graph_distance(adj),
        "form": form,
        "noise": noise,
        "n_comm": n_comm,
        "p_in": p_in,
    }


def ridge_coef(design: np.ndarray, target: np.ndarray, lam: float) -> np.ndarray:
    _, p = design.shape
    xtx = design.T @ design
    xtx.flat[:: p + 1] += lam
    xty = design.T @ target
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx, xty, rcond=None)[0]


def weighted_ridge(
    design: np.ndarray, target: np.ndarray, weight: np.ndarray, lam: float
) -> np.ndarray:
    w = np.sqrt(np.maximum(weight, 0.0))
    return ridge_coef(design * w[:, None], target * w, lam)


def local_conditional_heads(x: np.ndarray, hops: list[np.ndarray], lam: float = 0.2) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros((n, REL_DIM), dtype=np.float64)
    for i in range(n):
        local = x[hops[i]]
        local = local - local.mean(axis=0, keepdims=True)
        col = 0
        for target in range(N_FEAT):
            predictors = [k for k in range(N_FEAT) if k != target]
            coef = ridge_coef(local[:, predictors], local[:, target], lam)
            out[i, col : col + len(coef)] = coef
            col += len(coef)
    return out


def cond_slope_x2_on_x1(rel: np.ndarray) -> np.ndarray:
    """Target feature x2 is index 1; predictors are x1, x3. First coef is x1."""
    return rel[:, 2]


def neighborhood_moments(x: np.ndarray, hops: list[np.ndarray]) -> np.ndarray:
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
    mu = feat.mean(axis=0, keepdims=True)
    sd = feat.std(axis=0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    return (feat - mu) / sd


def to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.tensor(array, dtype=torch.float32)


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


class DiscoveryHeads(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.rel = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, REL_DIM))
        self.sign = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.boundary = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.feat = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, N_FEAT))

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "rel": self.rel(h),
            "sign": self.sign(h).squeeze(-1),
            "boundary": self.boundary(h).squeeze(-1),
            "feat": self.feat(h),
        }


class Predictor(nn.Module):
    """Shared downstream head: predict a local slope, then y = x1 * slope + residual."""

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

    def forward(
        self, feat: torch.Tensor, raw_x: torch.Tensor, agg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(feat, agg)
        slope = self.slope_head(h).squeeze(-1)
        resid = self.residual(torch.cat([h, raw_x], dim=1)).squeeze(-1)
        pred = raw_x[:, 0] * slope + resid
        return pred, slope


def prepare_graph(rng: np.random.Generator, **kwargs) -> dict:
    g = make_graph(rng, **kwargs)
    g["rel"] = local_conditional_heads(g["x"], g["hops"])
    g["dep"] = cond_slope_x2_on_x1(g["rel"])
    g["feat"] = encoder_input(g["x"], g["hops"])
    return g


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
            feat_t = to_tensor(encoder_input(x_vis, g["hops"])).clone()
            mask_t = torch.tensor(masked)
            feat_t[mask_t, :N_FEAT] = mask_token
            h = encoder(feat_t, to_tensor(g["agg"]))
            pred = decoder(h)
            loss = ((pred - to_tensor(g["x"])) ** 2)[mask_t].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        last = total / len(graphs)
    return encoder, last


def pretrain_discovery(
    graphs: list[dict],
    in_dim: int,
    epochs: int,
    seed: int,
    tasks: tuple[str, ...] = ("mask", "rel", "sign", "boundary"),
) -> tuple[MeanGNN, DiscoveryHeads, float]:
    torch.manual_seed(seed)
    encoder = MeanGNN(in_dim)
    heads = DiscoveryHeads()
    mask_token = nn.Parameter(torch.zeros(N_FEAT))
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(heads.parameters()) + [mask_token],
        lr=1e-3,
    )
    rng = np.random.default_rng(seed + 17)
    bce = nn.BCEWithLogitsLoss()
    last = 0.0
    for _ in range(epochs):
        total = 0.0
        steps = 0
        for g in graphs:
            feat = to_tensor(g["feat"])
            agg = to_tensor(g["agg"])
            loss = torch.tensor(0.0)
            if "rel" in tasks or "sign" in tasks or "boundary" in tasks:
                out = heads(encoder(feat, agg))
                if "rel" in tasks:
                    rel = to_tensor(g["rel"])
                    mask = torch.tensor(rng.random(rel.shape) < 0.5)
                    empty = ~mask.any(dim=1)
                    if empty.any():
                        mask[empty, 0] = True
                    loss = loss + ((out["rel"] - rel) ** 2)[mask].mean()
                if "sign" in tasks:
                    loss = loss + bce(out["sign"], to_tensor(g["sign"]))
                if "boundary" in tasks:
                    loss = loss + bce(out["boundary"], to_tensor(g["boundary"]))
            if "mask" in tasks:
                n = g["x"].shape[0]
                masked = rng.random(n) < 0.5
                if not masked.any():
                    masked[0] = True
                x_vis = g["x"].copy()
                x_vis[masked] = 0.0
                feat_t = to_tensor(encoder_input(x_vis, g["hops"])).clone()
                mask_t = torch.tensor(masked)
                feat_t[mask_t, :N_FEAT] = mask_token
                pred = heads.feat(encoder(feat_t, agg))
                loss = loss + ((pred - to_tensor(g["x"])) ** 2)[mask_t].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
        last = total / max(steps, 1)
    return encoder, heads, last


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
) -> dict:
    torch.manual_seed(seed)
    encoder = MeanGNN(in_dim)
    if pretrained is not None:
        encoder.load_state_dict(pretrained.state_dict())
    model = Predictor(encoder)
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
        pred, _ = model(feat, raw, agg)
        loss = ((pred[train_t] - y[train_t]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_pred, _ = model(feat, raw, agg)
            val = float(((val_pred[val_t] - y[val_t]) ** 2).mean())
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
        pred, slope = model(feat, raw, agg)
    return {"mse": float(np.mean((pred.numpy()[test_idx] - graph["y"][test_idx]) ** 2)), "slope": slope.numpy(), "pred": pred.numpy()}


def local_linear_head(
    graph: dict,
    train_idx: np.ndarray,
    lam: float = 0.4,
    tau: float = 1.5,
    dep_bandwidth: float | None = None,
) -> dict:
    """Direct local linear head on few labels.

    Each node fits a weighted ridge of y on [1, x1, x2, x3]. Weights decay with
    graph distance. If dep_bandwidth is set, weights also decay with the
    difference in local feature dependence, which is available without labels.
    """
    x = graph["x"]
    y = graph["y"]
    dist = graph["dist"]
    dep = graph["dep"]
    n = x.shape[0]
    labeled = np.asarray(train_idx)
    design = np.concatenate([np.ones((n, 1)), x], axis=1)
    slope = np.zeros(n, dtype=np.float64)
    pred = np.zeros(n, dtype=np.float64)
    for i in range(n):
        w = np.exp(-dist[i, labeled] / tau)
        if dep_bandwidth is not None:
            w = w * np.exp(-((dep[labeled] - dep[i]) ** 2) / (2.0 * dep_bandwidth**2))
        if float(w.sum()) < 1e-8:
            w = np.ones_like(w)
        coef = weighted_ridge(design[labeled], y[labeled], w, lam)
        slope[i] = coef[1]
        pred[i] = design[i] @ coef
    return {"slope": slope, "pred": pred}


def fully_labeled_local_slopes(graph: dict, lam: float = 0.3) -> np.ndarray:
    x = graph["x"]
    y = graph["y"]
    n = x.shape[0]
    slope = np.zeros(n, dtype=np.float64)
    design = np.concatenate([np.ones((n, 1)), x], axis=1)
    for i, idx in enumerate(graph["hops"]):
        coef = ridge_coef(design[idx], y[idx], lam)
        slope[i] = coef[1]
    return slope


def source_dependence_rule(source: list[dict], held: dict, lam: float = 0.2) -> dict:
    """Map local feature dependence to local response slope on source graphs.

    Uses linear heads only. No GNN. Held-out labels are not used.
    """
    deps = []
    slopes = []
    b2 = []
    intercepts = []
    for g in source:
        local_slope = fully_labeled_local_slopes(g)
        deps.append(g["dep"])
        slopes.append(local_slope)
        coef = ridge_coef(np.concatenate([np.ones((len(g["y"]), 1)), g["x"]], axis=1), g["y"], 0.2)
        intercepts.append(coef[0])
        b2.append(coef[2])
    dep = np.concatenate(deps)
    slope_src = np.concatenate(slopes)
    design = np.stack([np.ones_like(dep), dep, dep**2, dep**3], axis=1)
    coef = ridge_coef(design, slope_src, lam)
    dep_h = held["dep"]
    design_h = np.stack([np.ones_like(dep_h), dep_h, dep_h**2, dep_h**3], axis=1)
    slope = design_h @ coef
    pred = float(np.mean(intercepts)) + slope * held["x"][:, 0] + float(np.mean(b2)) * held["x"][:, 1]
    return {"slope": slope, "pred": pred}


def sign_accuracy(pred_slope: np.ndarray, true_slope: np.ndarray, min_abs: float = 0.20) -> float:
    keep = np.abs(true_slope) >= min_abs
    if not np.any(keep):
        return float("nan")
    return float(np.mean(np.sign(pred_slope[keep]) == np.sign(true_slope[keep])))


def slope_rmse(pred_slope: np.ndarray, true_slope: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred_slope - true_slope) ** 2)))


def boundary_scores_from_slope(slope: np.ndarray, hops: list[np.ndarray]) -> np.ndarray:
    scores = np.zeros(len(slope), dtype=np.float64)
    signed = np.where(slope >= 0.0, 1.0, -1.0)
    for i, nbrs in enumerate(hops):
        scores[i] = float(np.mean(signed[nbrs] != signed[i]))
    return scores


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(np.int32)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    total = 0.0
    for p in pos:
        total += np.mean(p > neg) + 0.5 * np.mean(p == neg)
    return float(total / len(pos))


def discovery_metrics(slope: np.ndarray, pred: np.ndarray, graph: dict, test_idx: np.ndarray) -> dict:
    bound = boundary_scores_from_slope(slope, graph["hops"])
    return {
        "slope_rmse": slope_rmse(slope, graph["slope"]),
        "sign_acc": sign_accuracy(slope, graph["slope"]),
        "boundary_auroc": auroc(bound, graph["boundary"]),
        "mse": float(np.mean((pred[test_idx] - graph["y"][test_idx]) ** 2)),
    }


@torch.no_grad()
def zero_shot_decode(encoder: MeanGNN, heads: DiscoveryHeads, graph: dict) -> dict:
    encoder.eval()
    heads.eval()
    out = heads(encoder(to_tensor(graph["feat"]), to_tensor(graph["agg"])))
    sign_prob = torch.sigmoid(out["sign"]).numpy()
    signed = np.where(sign_prob >= 0.5, 1.0, -1.0)
    return {
        "rel": out["rel"].numpy(),
        "sign_prob": sign_prob,
        "boundary_prob": torch.sigmoid(out["boundary"]).numpy(),
        "signed": signed,
    }


def paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean = float(d.mean())
    if len(d) < 2 or float(d.std(ddof=1)) < 1e-12:
        return mean, float("nan")
    t = mean / (float(d.std(ddof=1)) / np.sqrt(len(d)))
    return mean, float(t)


def summarize(values: list[float]) -> str:
    arr = np.asarray(values, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    return f"{arr.mean():.3f} ± {sd:.3f}"


def run_seed(
    seed: int,
    n_source: int,
    pre_epochs: int,
    held_kwargs: dict | None = None,
    source_kwargs: dict | None = None,
    n_train: int = 2,
    n_val: int = 2,
) -> dict:
    rng = np.random.default_rng(seed)
    source_kwargs = source_kwargs or {}
    held_kwargs = held_kwargs or {}
    source = [prepare_graph(rng, **source_kwargs) for _ in range(n_source)]
    held = prepare_graph(rng, **held_kwargs)
    in_dim = held["feat"].shape[1]

    four_enc, four_heads, four_loss = pretrain_discovery(
        source, in_dim, pre_epochs, seed, tasks=("mask", "rel", "sign", "boundary")
    )
    rel_enc, _, rel_loss = pretrain_discovery(source, in_dim, pre_epochs, seed + 1, tasks=("rel",))
    mask_enc, mask_loss = pretrain_mask(source, in_dim, pre_epochs, seed)

    split_rng = np.random.default_rng(seed + 1000)
    train_idx, val_idx, test_idx = split_labels(held["comm"], split_rng, n_train=n_train, n_val=n_val)

    neural = {
        "scratch": finetune_predictor(None, held, train_idx, val_idx, test_idx, in_dim, seed + 7),
        "mask": finetune_predictor(mask_enc, held, train_idx, val_idx, test_idx, in_dim, seed + 7),
        "dependence": finetune_predictor(four_enc, held, train_idx, val_idx, test_idx, in_dim, seed + 7),
        "rel_only": finetune_predictor(rel_enc, held, train_idx, val_idx, test_idx, in_dim, seed + 7),
    }
    head = local_linear_head(held, train_idx, dep_bandwidth=None)
    head_dep = local_linear_head(held, train_idx, dep_bandwidth=0.25)
    rule = source_dependence_rule(source, held)
    oracle_slope = fully_labeled_local_slopes(held)
    oracle_pred = held["x"][:, 0] * oracle_slope

    metrics = {}
    for name, pack in neural.items():
        metrics[name] = discovery_metrics(pack["slope"], pack["pred"], held, test_idx)
    metrics["local_head"] = discovery_metrics(head["slope"], head["pred"], held, test_idx)
    metrics["local_head_dependence"] = discovery_metrics(head_dep["slope"], head_dep["pred"], held, test_idx)
    metrics["source_rule"] = discovery_metrics(rule["slope"], rule["pred"], held, test_idx)
    metrics["oracle_full_label_head"] = {
        "slope_rmse": slope_rmse(oracle_slope, held["slope"]),
        "sign_acc": sign_accuracy(oracle_slope, held["slope"]),
        "boundary_auroc": auroc(
            boundary_scores_from_slope(oracle_slope, held["hops"]), held["boundary"]
        ),
        "mse": float(np.mean((oracle_pred[test_idx] - held["y"][test_idx]) ** 2)),
    }

    decoded = zero_shot_decode(four_enc, four_heads, held)
    rel_mse = float(np.mean((decoded["rel"] - held["rel"]) ** 2))
    mean_rel = np.concatenate([g["rel"] for g in source], axis=0).mean(axis=0, keepdims=True)
    mean_rel_mse = float(np.mean((held["rel"] - mean_rel) ** 2))
    sign_pred = (decoded["sign_prob"] >= 0.5).astype(np.float64)
    keep = np.abs(held["slope"]) >= 0.20
    zero_sign_acc = float(np.mean(sign_pred[keep] == held["sign"][keep])) if np.any(keep) else float("nan")
    mag = float(np.mean(np.abs(np.concatenate([g["slope"] for g in source]))))
    zero_slope = decoded["signed"] * mag
    zero_pred = held["x"][:, 0] * zero_slope
    metrics["dependence_zero_shot"] = {
        "slope_rmse": slope_rmse(zero_slope, held["slope"]),
        "sign_acc": zero_sign_acc,
        "boundary_auroc": auroc(decoded["boundary_prob"], held["boundary"]),
        "mse": float(np.mean((zero_pred[test_idx] - held["y"][test_idx]) ** 2)),
    }

    train_set = set(int(i) for i in train_idx.tolist())
    labeled_in_1hop = [
        sum(1 for j in held["hops"][i] if int(j) in train_set) for i in range(held["x"].shape[0])
    ]
    dep_corr = float(np.corrcoef(held["dep"], held["slope"])[0, 1])
    return {
        "seed": seed,
        "metrics": metrics,
        "four_loss": four_loss,
        "rel_loss": rel_loss,
        "mask_loss": mask_loss,
        "rel_recover_mse": rel_mse,
        "rel_source_mean_mse": mean_rel_mse,
        "mean_hop": float(np.mean([len(h) for h in held["hops"]])),
        "boundary_rate": float(held["boundary"].mean()),
        "mean_train_labels_in_1hop": float(np.mean(labeled_in_1hop)),
        "dep_slope_corr": dep_corr,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_nodes": int(held["x"].shape[0]),
        "held": {
            "n_comm": held["n_comm"],
            "p_in": held["p_in"],
            "noise": held["noise"],
            "form": held["form"],
        },
    }


METHODS = [
    "local_head_dependence",
    "local_head",
    "source_rule",
    "oracle_full_label_head",
    "dependence",
    "rel_only",
    "mask",
    "scratch",
    "dependence_zero_shot",
]


def collect_table(rows: list[dict], key: str) -> dict[str, np.ndarray]:
    return {m: np.array([r["metrics"][m][key] for r in rows], dtype=np.float64) for m in METHODS}


def write_summary(path: Path, title: str, args: argparse.Namespace, rows: list[dict], elapsed: float) -> dict:
    lines = [f"# {title}", ""]
    lines.append(f"seeds: {args.seeds}")
    lines.append(f"source graphs per seed: {args.source_graphs}")
    lines.append(f"pretrain epochs: {args.pre_epochs}")
    lines.append(f"elapsed_sec: {elapsed:.1f}")
    lines.append(f"held: {rows[0]['held']}")
    lines.append("")
    packed = {}
    for key, label in (
        ("slope_rmse", "Slope RMSE"),
        ("sign_acc", "Sign accuracy"),
        ("boundary_auroc", "Boundary AUROC"),
        ("mse", "Test MSE"),
    ):
        packed[key] = collect_table(rows, key)
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| method | value |")
        lines.append("|---|---:|")
        for m in METHODS:
            lines.append(f"| {m} | {summarize(packed[key][m].tolist())} |")
        lines.append("")

    comparisons = [
        ("dependence", "scratch"),
        ("dependence", "mask"),
        ("dependence", "rel_only"),
        ("dependence", "local_head"),
        ("dependence", "local_head_dependence"),
        ("dependence", "source_rule"),
        ("mask", "scratch"),
        ("local_head", "scratch"),
        ("local_head_dependence", "local_head"),
        ("source_rule", "dependence"),
        ("source_rule", "dependence_zero_shot"),
        ("local_head", "dependence"),
        ("oracle_full_label_head", "local_head"),
    ]
    diffs = {}
    for metric, better in (
        ("slope_rmse", "negative means first is better"),
        ("mse", "negative means first is better"),
        ("sign_acc", "positive means first is better"),
        ("boundary_auroc", "positive means first is better"),
    ):
        lines.append(f"## Paired differences on {metric} ({better})")
        lines.append("")
        lines.append("| comparison | mean diff | paired t |")
        lines.append("|---|---:|---:|")
        for a, b in comparisons:
            mean, t = paired_t(packed[metric][a], packed[metric][b])
            diffs[f"{metric}_{a}_minus_{b}"] = {"mean": mean, "t": t}
            lines.append(f"| {a} - {b} | {mean:.3f} | {t:.2f} |")
        lines.append("")

    lines.append("## Diagnostics")
    lines.append("")
    lines.append(f"- mean 1-hop size: {summarize([r['mean_hop'] for r in rows])}")
    lines.append(f"- boundary rate: {summarize([r['boundary_rate'] for r in rows])}")
    lines.append(
        f"- mean train labels inside 1-hop: {summarize([r['mean_train_labels_in_1hop'] for r in rows])}"
    )
    lines.append(f"- corr(local feature dependence, true slope): {summarize([r['dep_slope_corr'] for r in rows])}")
    lines.append(f"- held-out relationship recovery MSE: {summarize([r['rel_recover_mse'] for r in rows])}")
    lines.append(f"- source-mean relationship MSE: {summarize([r['rel_source_mean_mse'] for r in rows])}")
    lines.append("")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return {
        "diffs": diffs,
        "summary": text,
        "packed": {k: {m: v.tolist() for m, v in packed[k].items()} for k in packed},
    }


def run_block(
    args: argparse.Namespace, held_kwargs: dict, source_kwargs: dict, out: Path, title: str
) -> dict:
    t0 = time.time()
    rows = []
    for seed in range(args.seeds):
        row = run_seed(
            seed,
            args.source_graphs,
            args.pre_epochs,
            held_kwargs=held_kwargs,
            source_kwargs=source_kwargs,
        )
        rows.append(row)
        m = row["metrics"]
        print(
            f"seed {seed}: dep_rmse {m['dependence']['slope_rmse']:.3f} "
            f"mask {m['mask']['slope_rmse']:.3f} scratch {m['scratch']['slope_rmse']:.3f} "
            f"head {m['local_head']['slope_rmse']:.3f} "
            f"dephead {m['local_head_dependence']['slope_rmse']:.3f} "
            f"rule {m['source_rule']['slope_rmse']:.3f}",
            flush=True,
        )
    elapsed = time.time() - t0
    packed = write_summary(out / "summary.md", title, args, rows, elapsed)
    payload = {
        "elapsed_sec": elapsed,
        "seeds": args.seeds,
        "source_graphs": args.source_graphs,
        "pre_epochs": args.pre_epochs,
        "held_kwargs": held_kwargs,
        "source_kwargs": source_kwargs,
        "rows": rows,
        "diffs": packed["diffs"],
        "packed": packed["packed"],
    }
    (out / "runs.json").write_text(json.dumps(payload, indent=2))
    print(packed["summary"])
    print(f"elapsed {elapsed:.1f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=SEEDS_DEFAULT)
    parser.add_argument("--source-graphs", type=int, default=4)
    parser.add_argument("--pre-epochs", type=int, default=80)
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument(
        "--setting",
        type=str,
        default="main",
        choices=("main", "scale", "topology", "nonlinear", "noise", "all"),
    )
    args = parser.parse_args()
    torch.set_num_threads(4)

    base = {"n_comm": 8, "comm_size": 32, "p_in": 0.45, "p_out": 0.002, "noise": 0.35, "form": "linear"}
    settings = {
        "main": (base, base, "Idea 23 main: held-out graph, few labels"),
        "scale": (
            base,
            {**base, "n_comm": 12},
            "Idea 23 transfer: larger held-out graph",
        ),
        "topology": (
            base,
            {**base, "p_in": 0.22, "p_out": 0.01},
            "Idea 23 transfer: sparser held-out topology",
        ),
        "nonlinear": (
            base,
            {**base, "form": "nonlinear"},
            "Idea 23 transfer: nonlinear held-out response",
        ),
        "noise": (
            base,
            {**base, "noise": 0.70},
            "Idea 23 transfer: higher held-out noise",
        ),
    }

    root = Path(args.out)
    names = ["main", "scale", "topology", "nonlinear", "noise"] if args.setting == "all" else [args.setting]
    overview = {}
    for name in names:
        source_kwargs, held_kwargs, title = settings[name]
        out = root / name if args.setting == "all" else root
        out.mkdir(parents=True, exist_ok=True)
        overview[name] = run_block(args, held_kwargs, source_kwargs, out, title)
    if args.setting == "all":
        (root / "overview.json").write_text(
            json.dumps(
                {
                    name: {
                        "elapsed_sec": overview[name]["elapsed_sec"],
                        "diffs": overview[name]["diffs"],
                        "packed": overview[name]["packed"],
                    }
                    for name in names
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
