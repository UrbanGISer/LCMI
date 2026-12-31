#!/usr/bin/env python3
"""Idea #64: Mechanism-Aware Graph Pretraining.

The graph is a stochastic block model. It has no coordinates. A node's
neighborhood is its graph neighborhood, the same locality a local linear
head uses.

Each node has drivers x and a response
    y = x · beta_m + noise,
where m is the data-generating mechanism. Mechanism identity is not a
function of the covariates: driver means do not depend on m, and a
community context vector is drawn independently of m. Two nodes share a
mechanism when they share beta, not when they are adjacent and not when
their attributes are close.

Pretraining sees several fully observed source graphs. The mechanism label
is either the true mechanism (oracle pretext) or the cluster of a local
linear head fit on the graph neighborhood. The encoder itself sees only
covariates and the graph, so the same encoder can be applied to a held-out
graph whose responses are mostly hidden.

The held-out graph has a new mechanism assignment. Few responses are
labeled. The comparison is test MSE of:
  - mechanism-aware pretraining, then fine-tuning
  - ordinary graph pretraining (attribute masking, link prediction)
  - training from scratch
  - predictors that read a local linear head directly

A result that needs coordinates is outside the claim tested here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score


N_COMM = 8
COMM_SIZE = 40
N = N_COMM * COMM_SIZE
N_MECH = 4
DRIVER_DIM = 4
CONTEXT_DIM = 3
# Community one-hot is observed. It tells the predictor which nodes the graph
# already groups. It does not name the mechanism: the assignment changes on
# every graph. Without it, a neural slope model has to rediscover the block
# from a noisy context vector, and a failed comparison would mix that failure
# with the pretraining question.
IN_DIM = DRIVER_DIM + CONTEXT_DIM + N_COMM
HID = 32
EMB = 16
# Prediction must be able to change slope with the node representation.
# A linear map from [z, x] to y keeps one slope for every node, which
# cannot express two mechanisms with opposite coefficients.
NOISE = 0.45
P_IN = 0.28
P_OUT = 0.012
RIDGE = 1.0
LABELS_PER_COMM = 6

# Opposite signs, disjoint supports. Unsigned similarity cannot separate a
# mechanism from its sign flip; the local linear head can.
MECHANISMS = np.array(
    [
        [1.45, 1.15, 0.0, 0.0],
        [-1.45, -1.15, 0.0, 0.0],
        [0.0, 0.0, 1.35, -1.25],
        [0.0, 0.0, -1.35, 1.25],
    ],
    dtype=np.float64,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def stochastic_block_graph(rng: np.random.Generator, comm: np.ndarray) -> np.ndarray:
    A = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            p = P_IN if comm[i] == comm[j] else P_OUT
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    # Isolated nodes break a 1-hop head. Attach each one to its community.
    for i in range(N):
        if A[i].sum() < 1:
            mates = np.flatnonzero(comm == comm[i])
            mates = mates[mates != i]
            j = int(rng.choice(mates))
            A[i, j] = A[j, i] = 1.0
    return A


def normalized_adjacency(A: np.ndarray) -> np.ndarray:
    AH = A + np.eye(N, dtype=np.float64)
    deg = AH.sum(axis=1)
    inv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    return (inv[:, None] * AH) * inv[None, :]


def assign_communities(rng: np.random.Generator) -> np.ndarray:
    comm = np.repeat(np.arange(N_COMM), COMM_SIZE)
    rng.shuffle(comm)
    return comm


def community_mechanisms(rng: np.random.Generator, aligned: bool) -> np.ndarray:
    """Mechanism id per community. Aligned: each mechanism occupies two communities."""
    if aligned:
        labels = np.repeat(np.arange(N_MECH), N_COMM // N_MECH)
        rng.shuffle(labels)
        return labels
    # Unaligned: mechanism is not constant inside a community. Drawn later.
    return np.full(N_COMM, -1, dtype=np.int64)


def make_graph(rng: np.random.Generator, aligned: bool, leak_mechanism: bool) -> dict:
    comm = assign_communities(rng)
    A = stochastic_block_graph(rng, comm)
    mech_of_comm = community_mechanisms(rng, aligned=aligned)
    if aligned:
        mech = mech_of_comm[comm]
    else:
        mech = rng.integers(0, N_MECH, size=N)

    # Drivers are i.i.d. Mechanism is not written in E[x].
    drivers = rng.normal(size=(N, DRIVER_DIM))
    # Community context changes across communities and is independent of the
    # mechanism assignment. Attribute similarity follows the community, not m.
    context_mean = rng.normal(scale=1.6, size=(N_COMM, CONTEXT_DIM))
    if leak_mechanism:
        # Positive control: the context mean is a function of the mechanism.
        context_mean = MECHANISMS[mech_of_comm][:, :CONTEXT_DIM] + rng.normal(
            scale=0.15, size=(N_COMM, CONTEXT_DIM)
        )
    context = context_mean[comm] + rng.normal(scale=0.35, size=(N, CONTEXT_DIM))
    onehot = np.eye(N_COMM, dtype=np.float64)[comm]
    x = np.concatenate([drivers, context, onehot], axis=1)
    beta = MECHANISMS[mech]
    y = np.sum(drivers * beta, axis=1) + rng.normal(scale=NOISE, size=N)
    return {
        "A": A,
        "Ahat": normalized_adjacency(A),
        "comm": comm,
        "mech": mech.astype(np.int64),
        "mech_of_comm": mech_of_comm,
        "x": x.astype(np.float64),
        "drivers": drivers,
        "y": y.astype(np.float64),
        "aligned": aligned,
    }


def ridge_beta(drivers: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """Signed local linear head. Intercept is omitted: drivers are centered enough,
    and the coefficient vector is the mechanism."""
    if drivers.shape[0] == 0:
        return np.zeros(DRIVER_DIM, dtype=np.float64)
    xtx = drivers.T @ drivers + ridge * np.eye(DRIVER_DIM)
    xty = drivers.T @ y
    return np.linalg.solve(xtx, xty)


def local_heads(graph: dict, y_obs: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Fit one signed head per node on observed responses in the 1-hop neighborhood."""
    A = graph["A"]
    drivers = graph["drivers"]
    heads = np.zeros((N, DRIVER_DIM), dtype=np.float64)
    global_beta = ridge_beta(drivers[observed], y_obs[observed])
    for i in range(N):
        nbr = np.flatnonzero(A[i] > 0)
        idx = np.concatenate([[i], nbr])
        idx = idx[observed[idx]]
        if idx.size >= DRIVER_DIM + 2:
            heads[i] = ridge_beta(drivers[idx], y_obs[idx])
        elif observed[i]:
            # One labeled response cannot identify a 4-d head. Fall back, then
            # the community pool below is the estimator that can.
            heads[i] = global_beta
        else:
            heads[i] = global_beta
    return heads


def community_heads(graph: dict, y_obs: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """One head per community, using labeled nodes in that community.

    On an aligned graph the community is the mechanism neighborhood. This is
    the local linear head when locality is the block, not a geographic window.
    """
    heads = np.zeros((N_COMM, DRIVER_DIM), dtype=np.float64)
    global_beta = ridge_beta(graph["drivers"][observed], y_obs[observed])
    for c in range(N_COMM):
        idx = np.flatnonzero((graph["comm"] == c) & observed)
        if idx.size >= DRIVER_DIM + 1:
            heads[c] = ridge_beta(graph["drivers"][idx], y_obs[idx])
        else:
            heads[c] = global_beta
    return heads


def cluster_heads(heads: np.ndarray, k: int, seed: int) -> np.ndarray:
    km = KMeans(n_clusters=k, n_init=8, random_state=seed)
    return km.fit_predict(heads)


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w0 = nn.Linear(IN_DIM, HID)
        self.w1 = nn.Linear(HID, HID)
        self.w2 = nn.Linear(HID, EMB)
        # Hypernetwork: the node embedding chooses the signed slope.
        side = IN_DIM - DRIVER_DIM
        self.slope = nn.Linear(EMB + side, DRIVER_DIM)
        self.bias = nn.Linear(EMB + side, 1)
        self.recon = nn.Linear(EMB, IN_DIM)
        self.pair = nn.Sequential(
            nn.Linear(EMB * 2, HID),
            nn.ReLU(),
            nn.Linear(HID, 1),
        )

    def encode(self, x: torch.Tensor, ahat: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w0(x) + ahat @ self.w0(x))
        h = F.relu(self.w1(h) + ahat @ self.w1(h))
        return self.w2(h)

    def predict(self, x: torch.Tensor, ahat: torch.Tensor) -> torch.Tensor:
        z = self.encode(x, ahat)
        side = x[:, DRIVER_DIM:]
        drivers = x[:, :DRIVER_DIM]
        gate = torch.cat([z, side], dim=-1)
        beta = self.slope(gate)
        return (beta * drivers).sum(dim=-1) + self.bias(gate).squeeze(-1)


def tensors(graph: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.tensor(graph["x"], dtype=torch.float32)
    ahat = torch.tensor(graph["Ahat"], dtype=torch.float32)
    y = torch.tensor(graph["y"], dtype=torch.float32)
    return x, ahat, y


def link_loss(model: Encoder, graph: dict, rng: np.random.Generator) -> torch.Tensor:
    x, ahat, _ = tensors(graph)
    z = model.encode(x, ahat)
    A = graph["A"]
    edges = np.argwhere(np.triu(A, k=1) > 0)
    if len(edges) == 0:
        return z.sum() * 0.0
    take = min(256, len(edges))
    pos = edges[rng.choice(len(edges), size=take, replace=False)]
    neg_i = rng.integers(0, N, size=take)
    neg_j = rng.integers(0, N, size=take)
    logits_pos = (z[pos[:, 0]] * z[pos[:, 1]]).sum(dim=-1)
    logits_neg = (z[neg_i] * z[neg_j]).sum(dim=-1)
    logits = torch.cat([logits_pos, logits_neg])
    labels = torch.cat([torch.ones(take), torch.zeros(take)])
    return F.binary_cross_entropy_with_logits(logits, labels)


def mask_loss(model: Encoder, graph: dict, rng: np.random.Generator) -> torch.Tensor:
    x, ahat, _ = tensors(graph)
    mask = torch.tensor(rng.random(size=tuple(x.shape)) < 0.40)
    x_masked = x.clone()
    x_masked[mask] = 0.0
    z = model.encode(x_masked, ahat)
    recon = model.recon(z)
    if mask.sum() == 0:
        return F.mse_loss(recon, x)
    return F.mse_loss(recon[mask], x[mask])


def mechanism_pair_loss(
    model: Encoder,
    graph: dict,
    labels: np.ndarray,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Ask whether two nodes share a mechanism. Hard pairs follow AI4G #64.

    Near pairs share a community. Far pairs do not. Because context is drawn
    by community and independently of mechanism, a near pair can disagree on
    mechanism only in the unaligned control. On the aligned graphs used for
    pretraining, the hard cases are far pairs: same mechanism with different
    context, or different mechanism with unrelated context.
    """
    x, ahat, _ = tensors(graph)
    z = model.encode(x, ahat)
    comm = graph["comm"]
    pairs_i = []
    pairs_j = []
    # Balance the four cells as far as the graph allows.
    buckets = {("near", True): [], ("near", False): [], ("far", True): [], ("far", False): []}
    for _ in range(800):
        i = int(rng.integers(0, N))
        j = int(rng.integers(0, N))
        if i == j:
            continue
        near = "near" if comm[i] == comm[j] else "far"
        same = bool(labels[i] == labels[j])
        buckets[(near, same)].append((i, j))
    chosen = []
    for key, items in buckets.items():
        if not items:
            continue
        rng.shuffle(items)
        chosen.extend(items[:48])
    if len(chosen) < 8:
        return z.sum() * 0.0
    ii = torch.tensor([p[0] for p in chosen], dtype=torch.long)
    jj = torch.tensor([p[1] for p in chosen], dtype=torch.long)
    same = torch.tensor([labels[p[0]] == labels[p[1]] for p in chosen], dtype=torch.float32)
    zi, zj = z[ii], z[jj]
    logit = model.pair(torch.cat([zi, zj], dim=-1)).squeeze(-1)
    # Also keep the embedding geometry aligned with the pair decision.
    dist = ((zi - zj) ** 2).sum(dim=-1)
    contrast = same * dist + (1.0 - same) * F.relu(1.0 - dist)
    return F.binary_cross_entropy_with_logits(logit, same) + 0.25 * contrast.mean()


def pretrain(
    graphs: list[dict],
    mode: str,
    seed: int,
    epochs: int,
) -> Encoder:
    set_seed(seed)
    model = Encoder()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    rng = np.random.default_rng(seed + 17)
    label_sets = []
    for g in graphs:
        if mode == "mechanism_oracle":
            label_sets.append(g["mech"])
        elif mode == "mechanism_head":
            observed = np.ones(N, dtype=bool)
            heads = local_heads(g, g["y"], observed)
            # Cluster signed heads. The cluster id is a mechanism estimate,
            # not a community id: distant communities with similar heads meet.
            label_sets.append(cluster_heads(heads, N_MECH, seed))
        else:
            label_sets.append(None)
    model.train()
    for _ in range(epochs):
        for g, labels in zip(graphs, label_sets):
            opt.zero_grad()
            if mode == "mask":
                loss = mask_loss(model, g, rng)
            elif mode == "link":
                loss = link_loss(model, g, rng)
            elif mode in ("mechanism_oracle", "mechanism_head"):
                loss = mechanism_pair_loss(model, g, labels, rng)
            else:
                raise ValueError(mode)
            loss.backward()
            opt.step()
    return model


def split_labels(graph: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = np.zeros(N, dtype=bool)
    val = np.zeros(N, dtype=bool)
    for c in range(N_COMM):
        idx = np.flatnonzero(graph["comm"] == c)
        rng.shuffle(idx)
        train[idx[:LABELS_PER_COMM]] = True
        val[idx[LABELS_PER_COMM : LABELS_PER_COMM + 2]] = True
    test = ~(train | val)
    return train, val, test


def finetune(
    model: Encoder,
    graph: dict,
    train: np.ndarray,
    val: np.ndarray,
    epochs: int,
    seed: int,
) -> Encoder:
    set_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    x, ahat, y = tensors(graph)
    train_t = torch.tensor(train)
    val_t = torch.tensor(val)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    patience = 12
    stale = 0
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model.predict(x, ahat)
        loss = F.mse_loss(pred[train_t], y[train_t])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = model.predict(x, ahat)
            val_mse = float(F.mse_loss(pred[val_t], y[val_t]))
        model.train()
        if val_mse + 1e-5 < best_val:
            best_val = val_mse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model


def test_mse(model: Encoder, graph: dict, test: np.ndarray) -> float:
    model.eval()
    x, ahat, y = tensors(graph)
    with torch.no_grad():
        pred = model.predict(x, ahat).cpu().numpy()
    return float(np.mean((pred[test] - graph["y"][test]) ** 2))


def clone_model(model: Encoder | None) -> Encoder:
    fresh = Encoder()
    if model is not None:
        fresh.load_state_dict(model.state_dict())
    return fresh


def predict_global_ridge(graph: dict, train: np.ndarray, test: np.ndarray) -> float:
    beta = ridge_beta(graph["drivers"][train], graph["y"][train], ridge=1e-3)
    pred = graph["drivers"] @ beta
    return float(np.mean((pred[test] - graph["y"][test]) ** 2))


def predict_community_ridge(graph: dict, train: np.ndarray, test: np.ndarray) -> float:
    heads = community_heads(graph, graph["y"], train)
    pred = np.sum(graph["drivers"] * heads[graph["comm"]], axis=1)
    return float(np.mean((pred[test] - graph["y"][test]) ** 2))


def predict_graph_smooth(graph: dict, train: np.ndarray, test: np.ndarray) -> float:
    """GCR-style smoothing: adjacent communities pull coefficients together.

    Adjacency of communities is any cross edge. This is the assumption #64
    wants to replace: neighboring nodes, not shared mechanisms, are similar.
    """
    heads = community_heads(graph, graph["y"], train)
    comm_adj = np.zeros((N_COMM, N_COMM), dtype=np.float64)
    A = graph["A"]
    comm = graph["comm"]
    for i in range(N):
        nbr = np.flatnonzero(A[i] > 0)
        for j in nbr:
            if comm[i] != comm[j]:
                comm_adj[comm[i], comm[j]] += 1.0
    smooth = heads.copy()
    for c in range(N_COMM):
        w = comm_adj[c]
        if w.sum() <= 0:
            continue
        neigh = (w[:, None] * heads).sum(axis=0) / w.sum()
        smooth[c] = 0.5 * heads[c] + 0.5 * neigh
    pred = np.sum(graph["drivers"] * smooth[graph["comm"]], axis=1)
    return float(np.mean((pred[test] - graph["y"][test]) ** 2))


def predict_mechanism_pool(graph: dict, train: np.ndarray, test: np.ndarray, seed: int) -> float:
    """Extend the local linear head: pool communities whose heads match.

    Distant communities with the same signed head share labeled responses.
    The graph is used only to define the local neighborhood that produced
    the head. Edges are not treated as mechanism identity.
    """
    heads = community_heads(graph, graph["y"], train)
    labels = cluster_heads(heads, N_MECH, seed)
    pooled = np.zeros_like(heads)
    for k in range(N_MECH):
        comms = np.flatnonzero(labels == k)
        idx = np.flatnonzero(train & np.isin(graph["comm"], comms))
        beta = ridge_beta(graph["drivers"][idx], graph["y"][idx], ridge=1e-2)
        for c in comms:
            pooled[c] = beta
    pred = np.sum(graph["drivers"] * pooled[graph["comm"]], axis=1)
    return float(np.mean((pred[test] - graph["y"][test]) ** 2))


def predict_oracle_pool(graph: dict, train: np.ndarray, test: np.ndarray) -> float:
    pred = np.zeros(N, dtype=np.float64)
    for m in range(N_MECH):
        idx = np.flatnonzero(train & (graph["mech"] == m))
        beta = ridge_beta(graph["drivers"][idx], graph["y"][idx], ridge=1e-3)
        sel = graph["mech"] == m
        pred[sel] = graph["drivers"][sel] @ beta
    return float(np.mean((pred[test] - graph["y"][test]) ** 2))


def predict_mlp(graph: dict, train: np.ndarray, val: np.ndarray, test: np.ndarray, seed: int) -> float:
    """No graph. The slope is a function of the covariates, including context."""
    set_seed(seed)

    class SlopeMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(IN_DIM, HID),
                nn.ReLU(),
                nn.Linear(HID, HID),
                nn.ReLU(),
            )
            self.slope = nn.Linear(HID, DRIVER_DIM)
            self.bias = nn.Linear(HID, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.net(x)
            beta = self.slope(h)
            drivers = x[:, :DRIVER_DIM]
            return (beta * drivers).sum(dim=-1) + self.bias(h).squeeze(-1)

    model = SlopeMLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x = torch.tensor(graph["x"], dtype=torch.float32)
    y = torch.tensor(graph["y"], dtype=torch.float32)
    train_t = torch.tensor(train)
    val_t = torch.tensor(val)
    best = None
    best_val = float("inf")
    stale = 0
    for _ in range(120):
        opt.zero_grad()
        pred = model(x)
        loss = F.mse_loss(pred[train_t], y[train_t])
        loss.backward()
        opt.step()
        with torch.no_grad():
            val_mse = float(F.mse_loss(model(x)[val_t], y[val_t]))
        if val_mse + 1e-5 < best_val:
            best_val = val_mse
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 12:
                break
    model.load_state_dict(best)
    with torch.no_grad():
        pred = model(x).numpy()
    return float(np.mean((pred[test] - graph["y"][test]) ** 2))


def pair_auroc(score: np.ndarray, same: np.ndarray) -> float:
    if same.min() == same.max():
        return float("nan")
    return float(roc_auc_score(same.astype(np.int32), score))


def recognition_scores(graph: dict, model: Encoder | None, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    observed = np.ones(N, dtype=bool)
    heads = local_heads(graph, graph["y"], observed)
    n_pairs = 2500
    ii = rng.integers(0, N, size=n_pairs)
    jj = rng.integers(0, N, size=n_pairs)
    keep = ii != jj
    ii, jj = ii[keep], jj[keep]
    same = graph["mech"][ii] == graph["mech"][jj]
    far = graph["comm"][ii] != graph["comm"][jj]
    head_score = -np.linalg.norm(heads[ii] - heads[jj], axis=1)
    adj_score = graph["A"][ii, jj]
    # Context similarity: high when community contexts match.
    ctx = graph["x"][:, DRIVER_DIM : DRIVER_DIM + CONTEXT_DIM]
    ctx_score = -np.linalg.norm(ctx[ii] - ctx[jj], axis=1)
    out = {
        "head_all": pair_auroc(head_score, same),
        "head_far": pair_auroc(head_score[far], same[far]),
        "adjacency_all": pair_auroc(adj_score, same),
        "adjacency_far": pair_auroc(adj_score[far], same[far]),
        "context_all": pair_auroc(ctx_score, same),
        "context_far": pair_auroc(ctx_score[far], same[far]),
    }
    if model is not None:
        model.eval()
        x, ahat, _ = tensors(graph)
        with torch.no_grad():
            z = model.encode(x, ahat).cpu().numpy()
        emb = -np.linalg.norm(z[ii] - z[jj], axis=1)
        out["embed_all"] = pair_auroc(emb, same)
        out["embed_far"] = pair_auroc(emb[far], same[far])
    return out


def mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def paired_t(a: list[float], b: list[float]) -> tuple[float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mu = float(diff.mean())
    if len(diff) < 2 or diff.std(ddof=1) == 0:
        return mu, float("nan")
    t = mu / (diff.std(ddof=1) / np.sqrt(len(diff)))
    return mu, float(t)


def run_regime(
    name: str,
    aligned: bool,
    leak: bool,
    seeds: int,
    source_graphs: int,
    pre_epochs: int,
    ft_epochs: int,
) -> dict:
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        sources = [make_graph(rng, aligned=True, leak_mechanism=leak) for _ in range(source_graphs)]
        target = make_graph(rng, aligned=aligned, leak_mechanism=leak)
        train, val, test = split_labels(target, rng)

        pretrained = {}
        for mode in ("mask", "link", "mechanism_oracle", "mechanism_head"):
            pretrained[mode] = pretrain(sources, mode, seed=seed + 3, epochs=pre_epochs)

        record = {"seed": seed}
        # Recognition is asked on the held-out graph, before fine-tuning.
        record["recog_head"] = recognition_scores(target, None, seed)
        for mode, model in pretrained.items():
            record[f"recog_{mode}"] = recognition_scores(target, model, seed)

        scratch = finetune(clone_model(None), target, train, val, ft_epochs, seed + 11)
        record["mse_scratch"] = test_mse(scratch, target, test)
        record["mse_mlp"] = predict_mlp(target, train, val, test, seed + 19)
        for mode, model in pretrained.items():
            tuned = finetune(clone_model(model), target, train, val, ft_epochs, seed + 11)
            record[f"mse_{mode}"] = test_mse(tuned, target, test)

        record["mse_global_ridge"] = predict_global_ridge(target, train, test)
        record["mse_community_ridge"] = predict_community_ridge(target, train, test)
        record["mse_graph_smooth"] = predict_graph_smooth(target, train, test)
        record["mse_mechanism_pool"] = predict_mechanism_pool(target, train, test, seed)
        record["mse_oracle_pool"] = predict_oracle_pool(target, train, test)

        # Neighborhood purity: share of 1-hop neighbors with the same mechanism.
        same = []
        A = target["A"]
        for i in range(N):
            nbr = np.flatnonzero(A[i] > 0)
            if nbr.size:
                same.append(float(np.mean(target["mech"][nbr] == target["mech"][i])))
        record["neighbor_purity"] = float(np.mean(same))
        rows.append(record)
        print(f"  {name} seed {seed} scratch={record['mse_scratch']:.3f} "
              f"mech={record['mse_mechanism_oracle']:.3f} "
              f"pool={record['mse_mechanism_pool']:.3f}", flush=True)
    return {"name": name, "rows": rows}


def summarize(block: dict) -> dict:
    rows = block["rows"]
    keys = [k for k in rows[0] if k.startswith("mse_") or k == "neighbor_purity"]
    summary = {"name": block["name"], "n_seeds": len(rows)}
    for key in keys:
        mu, sd = mean_sd([r[key] for r in rows])
        summary[key] = {"mean": mu, "sd": sd}
    # Recognition means.
    for recog_key in rows[0]:
        if not recog_key.startswith("recog_"):
            continue
        summary[recog_key] = {}
        for metric in rows[0][recog_key]:
            mu, sd = mean_sd([r[recog_key][metric] for r in rows])
            summary[recog_key][metric] = {"mean": mu, "sd": sd}
    comparisons = [
        ("mse_mechanism_oracle", "mse_scratch"),
        ("mse_mechanism_oracle", "mse_mask"),
        ("mse_mechanism_oracle", "mse_link"),
        ("mse_mechanism_head", "mse_scratch"),
        ("mse_mechanism_head", "mse_mask"),
        ("mse_mask", "mse_scratch"),
        ("mse_link", "mse_scratch"),
        ("mse_mechanism_pool", "mse_community_ridge"),
        ("mse_mechanism_pool", "mse_graph_smooth"),
        ("mse_mechanism_pool", "mse_mechanism_oracle"),
        ("mse_community_ridge", "mse_scratch"),
        ("mse_oracle_pool", "mse_mechanism_pool"),
    ]
    summary["paired"] = {}
    for left, right in comparisons:
        mu, t = paired_t([r[left] for r in rows], [r[right] for r in rows])
        summary["paired"][f"{left}_minus_{right}"] = {"mean_diff": mu, "t": t}
    return summary


def fmt(stat: dict) -> str:
    return f"{stat['mean']:.3f} ± {stat['sd']:.3f}"


def write_summary(path: Path, summaries: list[dict], elapsed: float, args: argparse.Namespace) -> None:
    lines = [
        "# Idea 64 mechanism-aware graph pretraining",
        "",
        f"Seeds: {args.seeds}. Source graphs per seed: {args.source_graphs}. "
        f"CPU seconds: {elapsed:.1f}.",
        "",
        "Held-out test MSE, mean ± sd. Lower is better.",
        "",
    ]
    for summary in summaries:
        lines.append(f"## {summary['name']}")
        lines.append("")
        lines.append(f"Neighbor mechanism purity: {fmt(summary['neighbor_purity'])}")
        lines.append("")
        lines.append("| method | test MSE |")
        lines.append("|---|---:|")
        order = [
            "mse_oracle_pool",
            "mse_mechanism_pool",
            "mse_community_ridge",
            "mse_graph_smooth",
            "mse_global_ridge",
            "mse_mlp",
            "mse_scratch",
            "mse_mask",
            "mse_link",
            "mse_mechanism_head",
            "mse_mechanism_oracle",
        ]
        for key in order:
            lines.append(f"| {key} | {fmt(summary[key])} |")
        lines.append("")
        lines.append("| comparison (left minus right) | mean diff | t |")
        lines.append("|---|---:|---:|")
        for key, stat in summary["paired"].items():
            lines.append(f"| {key} | {stat['mean_diff']:.3f} | {stat['t']:.2f} |")
        lines.append("")
        lines.append("Same-mechanism pair AUROC on the held-out graph.")
        lines.append("")
        lines.append("| score | all pairs | far pairs |")
        lines.append("|---|---:|---:|")
        head = summary["recog_head"]
        lines.append(f"| local linear head | {fmt(head['head_all'])} | {fmt(head['head_far'])} |")
        lines.append(f"| adjacency | {fmt(head['adjacency_all'])} | {fmt(head['adjacency_far'])} |")
        lines.append(f"| context similarity | {fmt(head['context_all'])} | {fmt(head['context_far'])} |")
        for mode in ("mask", "link", "mechanism_head", "mechanism_oracle"):
            block = summary[f"recog_{mode}"]
            lines.append(
                f"| {mode} embedding | {fmt(block['embed_all'])} | {fmt(block['embed_far'])} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--source-graphs", type=int, default=6)
    parser.add_argument("--pre-epochs", type=int, default=30)
    parser.add_argument("--ft-epochs", type=int, default=160)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.seeds = 1
        args.source_graphs = 2
        args.pre_epochs = 4
        args.ft_epochs = 15

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    t0 = time.time()
    blocks = [
        run_regime("aligned_decoupled", True, False, args.seeds, args.source_graphs, args.pre_epochs, args.ft_epochs),
        run_regime("unaligned", False, False, args.seeds, args.source_graphs, args.pre_epochs, args.ft_epochs),
        run_regime("aligned_covariate_leak", True, True, args.seeds, args.source_graphs, args.pre_epochs, args.ft_epochs),
    ]
    elapsed = time.time() - t0
    summaries = [summarize(b) for b in blocks]
    payload = {"elapsed_sec": elapsed, "args": vars(args), "summaries": summaries, "blocks": blocks}
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(out_dir / "summary.md", summaries, elapsed, args)
    print(f"done in {elapsed:.1f}s", flush=True)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
