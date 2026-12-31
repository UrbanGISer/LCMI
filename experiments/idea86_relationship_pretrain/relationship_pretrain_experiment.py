#!/usr/bin/env python3
"""Idea #86: pretrain a GNN to recognize changes in local statistical relationships.

The test graph is not a lattice and carries no coordinates. Locality is the
graph neighborhood used by a local linear head, the same construction as a
local conditional regression: at each node, fit y on the covariates inside
the 2-hop neighborhood.

Pseudo-environments follow AI4G #86:
  covariate  - covariate distribution changes, response mechanism kept
  sign       - response direction of one covariate reverses on a graph subset
  shape      - that covariate's effect becomes nonlinear on the subset
  noise      - noise scale changes on the subset
  range      - the affected subset is a graph ball of a different radius
  correlation- covariate correlation changes, conditional mechanism kept

Three comparisons, each on a fresh graph:
  1. Can the pretext be read from covariates alone?
  2. With the response observed, does the pretrained detector beat a local
     linear head, ordinary masked-feature pretraining, and training from scratch?
  3. After pretraining, does few-label prediction of a new response beat
     ordinary pretraining and training from scratch?

A result that needs coordinates or a spatial window is not the claim being
tested here.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TYPE_NAMES = [
    "none",
    "covariate",
    "sign",
    "shape",
    "noise",
    "range",
    "correlation",
]
COVARIATE_TYPES = {0, 1, 6}

N = 240
N_COMM = 4
COV_DIM = 3
IN_DIM = COV_DIM
HID = 32
MIN_LOCAL = 10


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def stochastic_block_graph(rng: np.random.Generator):
    """Four blocks. Edges, not coordinates, define the neighborhood."""
    comm = np.repeat(np.arange(N_COMM), N // N_COMM)
    rng.shuffle(comm)
    # Sparse enough that a 2-hop ball stays local. Dense blocks make the
    # "local" head see most of the graph.
    p_in, p_out = 0.08, 0.008
    A = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            p = p_in if comm[i] == comm[j] else p_out
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    # Keep the graph connected enough for 2-hop neighborhoods to be usable.
    for i in range(N):
        if A[i].sum() < 2:
            same = np.where((comm == comm[i]) & (np.arange(N) != i))[0]
            pick = rng.choice(same, size=2, replace=False)
            A[i, pick] = A[pick, i] = 1.0
    hops = k_hop_sets(A, hops=2)
    A_loop = A + np.eye(N)
    deg = A_loop.sum(axis=1)
    dinv = 1.0 / np.sqrt(deg)
    A_hat = ((dinv[:, None] * A_loop) * dinv[None, :]).astype(np.float32)
    return A_hat, A, comm.astype(np.int64), hops


def k_hop_sets(A: np.ndarray, hops: int):
    n = A.shape[0]
    neigh = [set(np.where(A[i] > 0)[0].tolist()) | {i} for i in range(n)]
    frontier = [set(s) for s in neigh]
    for _ in range(hops - 1):
        new_frontier = []
        for i in range(n):
            grown = set(frontier[i])
            for j in frontier[i]:
                grown |= neigh[j]
            new_frontier.append(grown)
        frontier = new_frontier
    out = []
    for i in range(n):
        idx = np.fromiter(frontier[i], dtype=np.int64)
        if idx.size < MIN_LOCAL:
            # Fall back to the nearest nodes in hop order already included;
            # if the ball is still small, add the rest of the block later.
            pass
        out.append(idx)
    return out


def fill_small_neighborhoods(hops, A):
    """If a 2-hop ball is too small for the linear head, grow it by one hop."""
    filled = []
    for i, idx in enumerate(hops):
        if idx.size >= MIN_LOCAL:
            filled.append(idx)
            continue
        grown = set(idx.tolist())
        frontier = set(grown)
        while len(grown) < MIN_LOCAL and frontier:
            nxt = set()
            for j in frontier:
                nxt |= set(np.where(A[j] > 0)[0].tolist())
            nxt -= grown
            if not nxt:
                break
            grown |= nxt
            frontier = nxt
        filled.append(np.fromiter(grown, dtype=np.int64))
    return filled


def standardize_cols(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True) + 1e-6
    return (x - mu) / sd


def draw_covariates(rng: np.random.Generator, shifted: bool = False) -> np.ndarray:
    if not shifted:
        X = rng.normal(size=(N, 3))
        X[:, 1] = 0.35 * X[:, 0] + math.sqrt(1 - 0.35 ** 2) * X[:, 1]
    else:
        # Different marginal shape and a different correlation. Not removable
        # by a per-column affine map.
        X = rng.normal(size=(N, 3))
        X[:, 0] = np.tanh(1.6 * X[:, 0])
        X[:, 2] = np.square(X[:, 2])
        X[:, 1] = 0.75 * X[:, 0] + 0.40 * X[:, 1]
    return standardize_cols(X)


def draw_response(rng, X, slope1, shape, noise_sd):
    y = slope1 * X[:, 0] + 0.45 * X[:, 1] + 0.20 * X[:, 2] + shape
    y = y + rng.normal(scale=noise_sd)
    y = (y - y.mean()) / (y.std() + 1e-6)
    return y.astype(np.float32)


def graph_ball(A: np.ndarray, seed: int, radius: int) -> np.ndarray:
    seen = {seed}
    frontier = {seed}
    for _ in range(radius):
        nxt = set()
        for i in frontier:
            nxt |= set(np.where(A[i] > 0)[0].tolist())
        nxt -= seen
        seen |= nxt
        frontier = nxt
    mask = np.zeros(N, dtype=bool)
    mask[list(seen)] = True
    return mask


def apply_environment(rng, A, comm, kind: str, base_sign: float):
    """One pseudo-environment on a graph with no coordinates."""
    X = draw_covariates(rng, shifted=False)
    slope1 = np.full(N, base_sign * 1.1)
    shape = np.zeros(N)
    noise_sd = np.full(N, 0.35)
    region = np.zeros(N, dtype=bool)
    target_comm = int(rng.integers(0, N_COMM))

    if kind == "none":
        pass
    elif kind == "covariate":
        X = draw_covariates(rng, shifted=True)
    elif kind == "sign":
        region = comm == target_comm
        slope1 = np.where(region, -base_sign * 1.1, base_sign * 1.1)
    elif kind == "shape":
        region = comm == target_comm
        slope1 = np.where(region, 0.0, base_sign * 1.1)
        shape = np.where(region, base_sign * 1.15 * (X[:, 0] ** 2 - 1.0), 0.0)
    elif kind == "noise":
        region = comm == target_comm
        noise_sd = np.where(region, 1.20, 0.35)
    elif kind == "range":
        seed = int(rng.integers(0, N))
        region = graph_ball(A, seed, radius=2)
        # Keep the ball from swallowing the graph or collapsing to one node.
        if region.mean() < 0.08 or region.mean() > 0.45:
            region = comm == target_comm
        slope1 = np.where(region, -base_sign * 1.1, base_sign * 1.1)
    elif kind == "correlation":
        region = comm == target_comm
        X = X.copy()
        X[:, 1] = np.where(region, 0.90 * X[:, 0] + 0.20 * X[:, 1], X[:, 1])
        X = standardize_cols(X)
    else:
        raise ValueError(kind)

    y = draw_response(rng, X, slope1, shape, noise_sd)
    return X.astype(np.float32), y, region.astype(np.float32)


def local_linear_head(X, y, neighborhoods):
    """Local linear head: regress y on [1, x1, x2, x3] in each neighborhood."""
    slopes = np.zeros(N, dtype=np.float64)
    resid_sd = np.zeros(N, dtype=np.float64)
    for i, idx in enumerate(neighborhoods):
        A = np.column_stack([np.ones(len(idx)), X[idx, 0], X[idx, 1], X[idx, 2]])
        yi = y[idx]
        coef, *_ = np.linalg.lstsq(A, yi, rcond=None)
        slopes[i] = coef[1]
        resid = yi - A @ coef
        resid_sd[i] = float(resid.std())
    return slopes, resid_sd


def local_corr_x1_x2(X, neighborhoods):
    corr = np.zeros(N, dtype=np.float64)
    for i, idx in enumerate(neighborhoods):
        a = X[idx, 0] - X[idx, 0].mean()
        b = X[idx, 1] - X[idx, 1].mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-8
        corr[i] = float((a * b).sum() / denom)
    return corr


def deviation(score: np.ndarray) -> np.ndarray:
    return np.abs(score - np.median(score))


def linear_head_change_score(X, y, neighborhoods) -> np.ndarray:
    slopes, resid_sd = local_linear_head(X, y, neighborhoods)
    corr = local_corr_x1_x2(X, neighborhoods)
    parts = []
    for raw in (deviation(slopes), deviation(resid_sd), deviation(corr)):
        parts.append(raw / (np.median(raw) + 1e-6))
    return np.maximum(np.maximum(parts[0], parts[1]), parts[2])


class GCN(nn.Module):
    def __init__(self, in_dim: int, hid: int = HID):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hid)
        self.lin2 = nn.Linear(hid, hid)

    def forward(self, x, adj):
        h = adj @ F.relu(self.lin1(x))
        h = adj @ F.relu(self.lin2(h))
        return h


class MaskedPretrainer(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = GCN(IN_DIM)
        self.dec = nn.Linear(HID, COV_DIM)
        self.mask_token = nn.Parameter(torch.zeros(COV_DIM))

    def loss(self, feat, adj, mask_rate=0.4):
        n = feat.shape[0]
        mask = torch.rand(n) < mask_rate
        if int(mask.sum()) == 0:
            mask[0] = True
        feat_in = feat.clone()
        feat_in[mask] = self.mask_token
        recon = self.dec(self.enc(feat_in, adj))
        return F.mse_loss(recon[mask], feat[mask])


class ChangePretrainer(nn.Module):
    """mode='x' sees covariates. mode='xy' also sees the response."""

    def __init__(self, mode: str):
        super().__init__()
        if mode not in ("x", "xy"):
            raise ValueError(mode)
        self.mode = mode
        in_dim = IN_DIM if mode == "x" else IN_DIM + 1
        self.enc = GCN(in_dim)
        self.node_head = nn.Linear(HID, 1)
        self.type_head = nn.Linear(HID * 2 + 4, len(TYPE_NAMES))
        self.shift_head = nn.Linear(HID * 2 + 4, 2)

    def pack(self, feat, y):
        if self.mode == "x":
            return feat
        return torch.cat([feat, y[:, None]], dim=1)

    def pool(self, h, node_logit):
        score = torch.sigmoid(node_logit)
        stats = torch.stack(
            [score.mean(), score.max(), score.std(unbiased=False), node_logit.mean()]
        )
        return torch.cat([h.mean(dim=0), h.max(dim=0).values, stats], dim=0)

    def forward(self, feat, y, adj):
        h = self.enc(self.pack(feat, y), adj)
        node_logit = self.node_head(h).squeeze(-1)
        pooled = self.pool(h, node_logit)
        return h, node_logit, self.type_head(pooled), self.shift_head(pooled)

    def loss(self, feat, y, adj, region, type_id, shift_id):
        _, node_logit, type_logit, shift_logit = self.forward(feat, y, adj)
        if float(region.sum()) > 0:
            pos = region.sum()
            neg = region.numel() - pos
            weight = torch.where(region > 0.5, neg / pos, torch.ones_like(region))
            bce = F.binary_cross_entropy_with_logits(node_logit, region, weight=weight)
        else:
            bce = F.binary_cross_entropy_with_logits(node_logit, region)
        ce_type = F.cross_entropy(type_logit[None, :], torch.tensor([type_id]))
        ce_shift = F.cross_entropy(shift_logit[None, :], torch.tensor([shift_id]))
        return bce + 0.7 * ce_type + 0.7 * ce_shift


def train_module(model, graphs, epochs, lr, kind):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for j in np.random.permutation(len(graphs)):
            g = graphs[j]
            opt.zero_grad()
            feat = torch.from_numpy(g["X"])
            adj = torch.from_numpy(g["adj"])
            if kind == "mae":
                loss = model.loss(feat, adj)
            else:
                loss = model.loss(
                    feat,
                    torch.from_numpy(g["y"]),
                    adj,
                    torch.from_numpy(g["region"]),
                    g["type_id"],
                    g["shift_id"],
                )
            loss.backward()
            opt.step()
    model.eval()
    return model


def finetune_regressor(encoder, graph, epochs, lr):
    # The head sees the graph embedding and the node's own covariates.
    # A plain GCN averages neighbors and can wash out a node-wise interaction
    # that an MLP on the same covariates can fit.
    head = nn.Linear(HID + COV_DIM, 1)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-4
    )
    adj = torch.from_numpy(graph["adj"])
    feat = torch.from_numpy(graph["X"])
    y = torch.from_numpy(graph["y"])
    tr = torch.from_numpy(graph["train_idx"])
    va = torch.from_numpy(graph["val_idx"])
    best_val = float("inf")
    best_state = None
    stall = 0
    for _ in range(epochs):
        encoder.train()
        head.train()
        opt.zero_grad()
        pred = head(torch.cat([encoder(feat, adj), feat], dim=1)).squeeze(-1)
        loss = F.mse_loss(pred[tr], y[tr])
        loss.backward()
        opt.step()
        encoder.eval()
        head.eval()
        with torch.no_grad():
            pred_eval = head(torch.cat([encoder(feat, adj), feat], dim=1)).squeeze(-1)
            val = float(F.mse_loss(pred_eval[va], y[va]))
        if val + 1e-5 < best_val:
            best_val = val
            best_state = (
                {k: v.detach().clone() for k, v in encoder.state_dict().items()},
                {k: v.detach().clone() for k, v in head.state_dict().items()},
            )
            stall = 0
        else:
            stall += 1
            if stall >= 15:
                break
    if best_state is not None:
        encoder.load_state_dict(best_state[0])
        head.load_state_dict(best_state[1])
    encoder.eval()
    head.eval()
    with torch.no_grad():
        pred = head(torch.cat([encoder(feat, adj), feat], dim=1)).squeeze(-1).numpy()
    test_idx = graph["test_idx"]
    return float(np.mean((pred[test_idx] - graph["y"][test_idx]) ** 2))


def finetune_change_head(encoder, mode, graph, epochs, lr):
    head = nn.Linear(HID, 1)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=lr)
    adj = torch.from_numpy(graph["adj"])
    feat = torch.from_numpy(graph["X"])
    y = torch.from_numpy(graph["y"])
    region = torch.from_numpy(graph["region"])
    idx = torch.from_numpy(graph["train_idx"])
    inp = feat if mode == "x" else torch.cat([feat, y[:, None]], dim=1)
    for _ in range(epochs):
        encoder.train()
        head.train()
        opt.zero_grad()
        logit = head(encoder(inp, adj)).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logit[idx], region[idx])
        loss.backward()
        opt.step()
    encoder.eval()
    head.eval()
    with torch.no_grad():
        score = torch.sigmoid(head(encoder(inp, adj)).squeeze(-1)).numpy()
    return score


def auroc(y_true, score) -> float:
    y_true = np.asarray(y_true).astype(np.int32)
    score = np.asarray(score).astype(np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    sorted_score = score[order]
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    sum_pos = ranks[y_true == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def paired_t(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
    t = mean / (sd / math.sqrt(n)) if sd and sd > 0 else float("nan")
    return mean, sd, t


def ridge_predict(X, y, train_idx, test_idx, l2=1e-2):
    A = np.column_stack([np.ones(len(train_idx)), X[train_idx]])
    xtx = A.T @ A + l2 * np.eye(A.shape[1])
    coef = np.linalg.solve(xtx, A.T @ y[train_idx])
    At = np.column_stack([np.ones(len(test_idx)), X[test_idx]])
    pred = At @ coef
    return float(np.mean((pred - y[test_idx]) ** 2))


def split_indices(rng, n_train, n_val=0):
    perm = rng.permutation(N)
    train_idx = np.sort(perm[:n_train]).astype(np.int64)
    val_idx = np.sort(perm[n_train : n_train + n_val]).astype(np.int64)
    test_idx = np.sort(perm[n_train + n_val :]).astype(np.int64)
    return train_idx, val_idx, test_idx


def make_graph(rng, kind, n_train, n_val=0):
    adj, A, comm, hops = stochastic_block_graph(rng)
    hops = fill_small_neighborhoods(hops, A)
    base_sign = 1.0 if rng.random() < 0.5 else -1.0
    X, y, region = apply_environment(rng, A, comm, kind, base_sign)
    train_idx, val_idx, test_idx = split_indices(rng, n_train, n_val)
    type_id = TYPE_NAMES.index(kind)
    return {
        "X": X,
        "y": y,
        "region": region,
        "adj": adj,
        "A": A,
        "comm": comm,
        "hops": hops,
        "type_id": type_id,
        "shift_id": 0 if type_id in COVARIATE_TYPES else 1,
        "kind": kind,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


def clone_encoder(model) -> GCN:
    enc = GCN(model.enc.lin1.in_features)
    enc.load_state_dict(model.enc.state_dict())
    return enc


def widen_x_encoder(src: GCN) -> GCN:
    enc = GCN(IN_DIM + 1)
    with torch.no_grad():
        enc.lin1.weight.zero_()
        enc.lin1.weight[:, :IN_DIM] = src.lin1.weight
        enc.lin1.bias.copy_(src.lin1.bias)
        enc.lin2.load_state_dict(src.lin2.state_dict())
    return enc


def representation_shift(encoder, mode, feat0, y0, feat1, y1, adj):
    adj_t = torch.from_numpy(adj)
    encoder.eval()

    def embed(feat, y):
        x = torch.from_numpy(feat)
        inp = x if mode == "x" else torch.cat([x, torch.from_numpy(y)[:, None]], dim=1)
        with torch.no_grad():
            return encoder(inp, adj_t)

    h0 = embed(feat0, y0)
    h1 = embed(feat1, y1)
    n0 = h0.norm(dim=1)
    n1 = h1.norm(dim=1)
    both_zero = (n0 < 1e-8) & (n1 < 1e-8)
    cosine = (h0 * h1).sum(dim=1) / (n0 * n1).clamp_min(1e-8)
    cosine = torch.where(both_zero, torch.ones_like(cosine), cosine)
    return float(1.0 - cosine.mean().item())


def build_pretrain_set(rng, n_graphs):
    graphs = []
    for i in range(n_graphs):
        graphs.append(make_graph(rng, TYPE_NAMES[i % len(TYPE_NAMES)], n_train=8))
    return graphs


def safe_auc(region, score):
    s = float(np.sum(region))
    if s <= 0 or s >= len(region):
        return float("nan")
    return auroc(region, score)


def mean_or_nan(xs):
    xs = [float(v) for v in xs if v == v]
    return float(np.mean(xs)) if xs else float("nan")


def run_seed(seed, cfg):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    pre_graphs = build_pretrain_set(rng, cfg["n_pretrain"])

    mae = MaskedPretrainer()
    train_module(mae, pre_graphs, cfg["pre_epochs"], cfg["lr"], "mae")
    rel_x = ChangePretrainer("x")
    train_module(rel_x, pre_graphs, cfg["pre_epochs"], cfg["lr"], "rel")
    rel_xy = ChangePretrainer("xy")
    train_module(rel_xy, pre_graphs, cfg["pre_epochs"], cfg["lr"], "rel")

    probe = np.random.default_rng(seed + 10_000)
    pretext = {k: [] for k in (
        "type_x", "type_xy", "shift_x", "shift_xy", "loc_x", "loc_xy", "loc_head"
    )}
    per_type = {k: {"x": [], "xy": [], "head": []} for k in TYPE_NAMES}

    for kind in TYPE_NAMES:
        for _rep in range(2):
            g = make_graph(probe, kind, n_train=8)
            feat = torch.from_numpy(g["X"])
            y = torch.from_numpy(g["y"])
            adj = torch.from_numpy(g["adj"])
            head_score = linear_head_change_score(g["X"], g["y"], g["hops"])
            for mode, model, tkey, skey, lkey in (
                ("x", rel_x, "type_x", "shift_x", "loc_x"),
                ("xy", rel_xy, "type_xy", "shift_xy", "loc_xy"),
            ):
                with torch.no_grad():
                    _, node_logit, type_logit, shift_logit = model.forward(feat, y, adj)
                pretext[tkey].append(int(int(type_logit.argmax()) == g["type_id"]))
                pretext[skey].append(int(int(shift_logit.argmax()) == g["shift_id"]))
                auc = safe_auc(g["region"], node_logit.numpy())
                if auc == auc:
                    pretext[lkey].append(auc)
                    per_type[kind][mode].append(auc)
            auc_h = safe_auc(g["region"], head_score)
            if auc_h == auc_h:
                pretext["loc_head"].append(auc_h)
                per_type[kind]["head"].append(auc_h)

    # New response on a new graph. The slope of x1 changes sign with x3.
    # The change is a statistical relationship, not a spatial region, and the
    # model is given no coordinates.
    def make_target(rng_t, n_train, n_val):
        g = make_graph(rng_t, "none", n_train=n_train, n_val=n_val)
        slope = np.where(g["X"][:, 2] > 0.0, 1.0, -1.0)
        y = slope * g["X"][:, 0] + 0.45 * g["X"][:, 1]
        y = y + rng_t.normal(scale=0.30, size=N)
        y = ((y - y.mean()) / (y.std() + 1e-6)).astype(np.float32)
        g["y"] = y
        g["region"] = (g["X"][:, 2] > 0.0).astype(np.float32)
        return g

    target = make_target(np.random.default_rng(seed + 20_000), cfg["n_labels"], 16)
    mse = {
        "scratch": finetune_regressor(GCN(IN_DIM), target, cfg["ft_epochs"], cfg["ft_lr"]),
        "mae": finetune_regressor(clone_encoder(mae), target, cfg["ft_epochs"], cfg["ft_lr"]),
        "rel_x": finetune_regressor(clone_encoder(rel_x), target, cfg["ft_epochs"], cfg["ft_lr"]),
        "ridge": ridge_predict(target["X"], target["y"], target["train_idx"], target["test_idx"]),
        "mlp": fit_mlp(target, cfg["ft_epochs"], cfg["ft_lr"]),
    }

    change_g = make_graph(
        np.random.default_rng(seed + 30_000), "sign", cfg["n_change_labels"]
    )
    eval_mask = np.ones(N, dtype=bool)
    eval_mask[change_g["train_idx"]] = False

    def eval_auc(score):
        return auroc(change_g["region"][eval_mask], np.asarray(score)[eval_mask])

    change_auc = {
        "scratch_xy": eval_auc(
            finetune_change_head(GCN(IN_DIM + 1), "xy", change_g, cfg["ft_epochs"], cfg["lr"])
        ),
        "mae_xy": eval_auc(
            finetune_change_head(
                widen_x_encoder(mae.enc), "xy", change_g, cfg["ft_epochs"], cfg["lr"]
            )
        ),
        "rel_xy": eval_auc(
            finetune_change_head(clone_encoder(rel_xy), "xy", change_g, cfg["ft_epochs"], cfg["lr"])
        ),
        "scratch_x": eval_auc(
            finetune_change_head(GCN(IN_DIM), "x", change_g, cfg["ft_epochs"], cfg["lr"])
        ),
        "rel_x": eval_auc(
            finetune_change_head(clone_encoder(rel_x), "x", change_g, cfg["ft_epochs"], cfg["lr"])
        ),
    }
    change_auc["linear_head"] = eval_auc(
        linear_head_change_score(change_g["X"], change_g["y"], change_g["hops"])
    )
    with torch.no_grad():
        _, node_logit, _, _ = rel_xy.forward(
            torch.from_numpy(change_g["X"]),
            torch.from_numpy(change_g["y"]),
            torch.from_numpy(change_g["adj"]),
        )
        _, node_logit_x, _, _ = rel_x.forward(
            torch.from_numpy(change_g["X"]),
            torch.from_numpy(change_g["y"]),
            torch.from_numpy(change_g["adj"]),
        )
    change_auc["rel_xy_zeroshot"] = eval_auc(node_logit.numpy())
    change_auc["rel_x_zeroshot"] = eval_auc(node_logit_x.numpy())

    # Same graph, two shifts. Covariates redrawn with the mechanism kept,
    # versus covariates fixed and the response direction reversed on one block.
    stab = np.random.default_rng(seed + 40_000)
    adj, A, comm, hops = stochastic_block_graph(stab)
    hops = fill_small_neighborhoods(hops, A)
    Xb = draw_covariates(stab, shifted=False).astype(np.float32)
    y_ref = draw_response(stab, Xb, np.full(N, 1.1), np.zeros(N), np.full(N, 0.35))
    Xc = draw_covariates(np.random.default_rng(seed + 40_001), shifted=True).astype(np.float32)
    y_cov = draw_response(
        np.random.default_rng(seed + 40_002), Xc, np.full(N, 1.1), np.zeros(N), np.full(N, 0.35)
    )
    region = comm == 0
    slope_s = np.where(region, -1.1, 1.1)
    y_sign = draw_response(
        np.random.default_rng(seed + 40_004), Xb, slope_s, np.zeros(N), np.full(N, 0.35)
    )

    shifts = {}
    for name, model, mode in (("mae", mae, "x"), ("rel_x", rel_x, "x"), ("rel_xy", rel_xy, "xy")):
        d_cov = representation_shift(model.enc, mode, Xb, y_ref, Xc, y_cov, adj)
        d_sign = representation_shift(model.enc, mode, Xb, y_ref, Xb, y_sign, adj)
        shifts[name] = {"covariate": d_cov, "sign": d_sign, "gap": d_sign - d_cov}

    return {
        "seed": seed,
        "mse": mse,
        "change_auc": change_auc,
        "pretext": {k: mean_or_nan(v) for k, v in pretext.items()},
        "per_type": {
            kind: {m: mean_or_nan(per_type[kind][m]) for m in per_type[kind]}
            for kind in TYPE_NAMES
        },
        "shift": shifts,
        "mean_neighborhood": float(np.mean([len(h) for h in hops])),
    }


def fit_mlp(graph, epochs, lr):
    net = nn.Sequential(
        nn.Linear(COV_DIM, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
    )
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    feat = torch.from_numpy(graph["X"])
    y = torch.from_numpy(graph["y"])
    tr = torch.from_numpy(graph["train_idx"])
    va = torch.from_numpy(graph["val_idx"])
    best_val = float("inf")
    best_state = None
    stall = 0
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        pred = net(feat).squeeze(-1)
        loss = F.mse_loss(pred[tr], y[tr])
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            val = float(F.mse_loss(net(feat).squeeze(-1)[va], y[va]))
        if val + 1e-5 < best_val:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            stall = 0
        else:
            stall += 1
            if stall >= 15:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(feat).squeeze(-1).numpy()
    test_idx = graph["test_idx"]
    return float(np.mean((pred[test_idx] - graph["y"][test_idx]) ** 2))


def summarize(rows):
    def collect(getter):
        return np.asarray([getter(r) for r in rows], dtype=np.float64)

    def ms(getter):
        v = collect(getter)
        finite = np.sum(~np.isnan(v))
        return {
            "mean": float(np.nanmean(v)) if finite else float("nan"),
            "sd": float(np.nanstd(v, ddof=1)) if finite > 1 else float("nan"),
            "n": int(finite),
        }

    out = {"n_seeds": len(rows)}
    for key in ("scratch", "mae", "rel_x", "ridge", "mlp"):
        out[f"mse_{key}"] = ms(lambda r, key=key: r["mse"][key])
    for key in (
        "scratch_xy", "mae_xy", "rel_xy", "rel_xy_zeroshot",
        "scratch_x", "rel_x", "rel_x_zeroshot", "linear_head",
    ):
        out[f"auc_{key}"] = ms(lambda r, key=key: r["change_auc"][key])
    for key in ("type_x", "type_xy", "shift_x", "shift_xy", "loc_x", "loc_xy", "loc_head"):
        out[f"pretext_{key}"] = ms(lambda r, key=key: r["pretext"][key])
    for kind in TYPE_NAMES:
        for m in ("x", "xy", "head"):
            out[f"type_{kind}_{m}"] = ms(lambda r, kind=kind, m=m: r["per_type"][kind][m])
    for name in ("mae", "rel_x", "rel_xy"):
        for part in ("covariate", "sign", "gap"):
            out[f"shift_{name}_{part}"] = ms(
                lambda r, name=name, part=part: r["shift"][name][part]
            )
    out["mean_neighborhood"] = ms(lambda r: r["mean_neighborhood"])

    comparisons = {
        "mse_rel_x_minus_scratch": (lambda r: r["mse"]["rel_x"], lambda r: r["mse"]["scratch"]),
        "mse_rel_x_minus_mae": (lambda r: r["mse"]["rel_x"], lambda r: r["mse"]["mae"]),
        "mse_mae_minus_scratch": (lambda r: r["mse"]["mae"], lambda r: r["mse"]["scratch"]),
        "mse_scratch_minus_ridge": (lambda r: r["mse"]["scratch"], lambda r: r["mse"]["ridge"]),
        "mse_rel_x_minus_mlp": (lambda r: r["mse"]["rel_x"], lambda r: r["mse"]["mlp"]),
        "mse_scratch_minus_mlp": (lambda r: r["mse"]["scratch"], lambda r: r["mse"]["mlp"]),
        "auc_rel_xy_minus_scratch_xy": (
            lambda r: r["change_auc"]["rel_xy"], lambda r: r["change_auc"]["scratch_xy"]
        ),
        "auc_head_minus_rel_xy_zeroshot": (
            lambda r: r["change_auc"]["linear_head"],
            lambda r: r["change_auc"]["rel_xy_zeroshot"],
        ),
        "auc_scratch_xy_minus_scratch_x": (
            lambda r: r["change_auc"]["scratch_xy"], lambda r: r["change_auc"]["scratch_x"]
        ),
        "pretext_loc_xy_minus_head": (
            lambda r: r["pretext"]["loc_xy"], lambda r: r["pretext"]["loc_head"]
        ),
        "pretext_shift_xy_minus_shift_x": (
            lambda r: r["pretext"]["shift_xy"], lambda r: r["pretext"]["shift_x"]
        ),
        "sign_auc_head_minus_xy": (
            lambda r: r["per_type"]["sign"]["head"], lambda r: r["per_type"]["sign"]["xy"]
        ),
    }
    out["paired"] = {}
    for name, (ga, gb) in comparisons.items():
        mean, sd, t = paired_t(collect(ga), collect(gb))
        out["paired"][name] = {"mean_diff": mean, "sd": sd, "t": t}
    return out


def write_summary_md(path, summary, elapsed, cfg):
    def fmt(block):
        return f"{block['mean']:.4f} ± {block['sd']:.4f}"

    lines = [
        "# Idea 86 results",
        "",
        "setting: non-spatial stochastic block graph, local linear head on 2-hop neighborhoods",
        f"seeds: {summary['n_seeds']}",
        f"elapsed_s: {elapsed:.1f}",
        f"config: {json.dumps(cfg)}",
        "",
        "## Downstream regression MSE",
        "",
    ]
    for key in ("scratch", "mae", "rel_x", "ridge", "mlp"):
        lines.append(f"- {key}: {fmt(summary[f'mse_{key}'])}")
    lines += ["", "## Change localization AUROC", ""]
    for key in (
        "scratch_xy", "mae_xy", "rel_xy", "rel_xy_zeroshot",
        "scratch_x", "rel_x", "rel_x_zeroshot", "linear_head",
    ):
        lines.append(f"- {key}: {fmt(summary[f'auc_{key}'])}")
    lines += ["", "## Pretext", ""]
    for key in ("type_x", "type_xy", "shift_x", "shift_xy", "loc_x", "loc_xy", "loc_head"):
        lines.append(f"- pretext_{key}: {fmt(summary[f'pretext_{key}'])}")
    lines += ["", "## Per-type localization AUROC", ""]
    for kind in TYPE_NAMES:
        bits = [f"{m} {fmt(summary[f'type_{kind}_{m}'])}" for m in ("x", "xy", "head")]
        lines.append(f"- {kind}: " + "; ".join(bits))
    lines += ["", "## Representation distance", ""]
    lines.append(f"- mean 2-hop neighborhood: {fmt(summary['mean_neighborhood'])}")
    for name in ("mae", "rel_x", "rel_xy"):
        lines.append(
            f"- {name}: covariate {fmt(summary[f'shift_{name}_covariate'])}; "
            f"sign {fmt(summary[f'shift_{name}_sign'])}; "
            f"gap {fmt(summary[f'shift_{name}_gap'])}"
        )
    lines += ["", "## Paired differences", ""]
    for name, block in summary["paired"].items():
        lines.append(
            f"- {name}: {block['mean_diff']:+.4f} (sd {block['sd']:.4f}, t {block['t']:.2f})"
        )
    lines.append("")
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cfg = {
        "n_pretrain": 21,
        "pre_epochs": 36,
        "ft_epochs": 100,
        "ft_lr": 0.005,
        "lr": 0.01,
        "n_labels": 48,
        "n_change_labels": 24,
        "n": N,
    }
    if args.quick:
        cfg.update({"n_pretrain": 7, "pre_epochs": 4, "ft_epochs": 12})
        args.seeds = 1

    torch.set_num_threads(4)
    t0 = time.time()
    rows = []
    for s in range(args.seeds):
        row = run_seed(1000 + s, cfg)
        rows.append(row)
        print(
            f"seed {row['seed']}: mse scratch {row['mse']['scratch']:.3f} "
            f"mae {row['mse']['mae']:.3f} rel {row['mse']['rel_x']:.3f} | "
            f"auc0 xy {row['change_auc']['rel_xy_zeroshot']:.3f} "
            f"head {row['change_auc']['linear_head']:.3f} | "
            f"shift xy {row['pretext']['shift_xy']:.2f} x {row['pretext']['shift_x']:.2f} | "
            f"loc xy {row['pretext']['loc_xy']:.3f} head {row['pretext']['loc_head']:.3f}",
            flush=True,
        )
    elapsed = time.time() - t0
    summary = summarize(rows)
    summary["elapsed_s"] = elapsed
    summary["config"] = cfg
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "runs.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    write_summary_md(out_dir / "summary.md", summary, elapsed, cfg)
    print(f"elapsed_s {elapsed:.1f}")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
