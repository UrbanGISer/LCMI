#!/usr/bin/env python3
"""Idea 60: can a GNN choose the next computation from its internal state?

Non-spatial stochastic block graphs. No coordinates.
CPU, numpy/scipy only.

Each node starts from raw attributes. At every step a controller may
stop, continue mean aggregation, restore raw attributes, expand to a
two-hop mean, add neighborhood dispersion, or switch to median
aggregation. The internal-state controller sees linear-head
uncertainty, local Gaussian CMI of the pending message, message
inconsistency, representation change, and remaining budget.

Baselines named by the claim:
  - fixed-depth GNN
  - node-adaptive stopping
  - ordinary dynamic routing on the hidden state
  - a static model with the same average budget

This is not a depth-only stopping test and not a hop-wise information
curve. Those questions were already asked separately.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy import stats


ACTIONS = ("stop", "continue", "restore", "expand", "moments", "change_agg")
N_ACT = len(ACTIONS)
MAX_STEPS = 3
WINDOW = 24
MIN_TRAIN = 8
MAX_HOP = 2
RIDGE_GRID = (0.3, 1.0, 3.0, 10.0)
MECH_NAMES = ("private", "smooth", "far", "spread")


def sbm_graph(rng, n_comm=8, n_per=48, p_in=0.10, p_out=0.004):
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    same = comm[:, None] == comm[None, :]
    rnd = rng.random((n, n))
    upper = np.triu(rnd < np.where(same, p_in, p_out), 1)
    adj_mat = upper.astype(np.float64)
    adj_mat = adj_mat + adj_mat.T
    deg = adj_mat.sum(1)
    for i in np.flatnonzero(deg == 0):
        mates = np.flatnonzero(comm == comm[i])
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj_mat[i, j] = adj_mat[j, i] = 1.0
    return adj_mat, comm


def adjacency_lists(adj_mat):
    n = adj_mat.shape[0]
    return [np.flatnonzero(adj_mat[i]).astype(int) for i in range(n)]


def row_normalize(adj_mat):
    a = adj_mat + np.eye(adj_mat.shape[0])
    deg = a.sum(1, keepdims=True)
    return a / np.maximum(deg, 1.0)


def hop_windows(adj, train_mask, max_hop=MAX_HOP, window=WINDOW):
    n = len(adj)
    windows = []
    for i in range(n):
        seen = {i}
        q = deque([(i, 0)])
        found = []
        while q and len(found) < window:
            u, d = q.popleft()
            if d > 0 and train_mask[u]:
                found.append(u)
                if len(found) >= window:
                    break
            if d == max_hop:
                continue
            for v in adj[u]:
                v = int(v)
                if v not in seen:
                    seen.add(v)
                    q.append((v, d + 1))
        if len(found) < MIN_TRAIN:
            dist = np.full(n, 10**6, dtype=int)
            dist[i] = 0
            qq = deque([i])
            while qq:
                u = qq.popleft()
                for v in adj[u]:
                    v = int(v)
                    if dist[v] == 10**6:
                        dist[v] = dist[u] + 1
                        qq.append(v)
            order = np.argsort(dist)
            found = [int(j) for j in order if train_mask[j] and j != i][:window]
        windows.append(np.asarray(found, dtype=int))
    return windows


def neighbor_std(h, adj):
    out = np.zeros_like(h)
    for i, nbrs in enumerate(adj):
        if len(nbrs):
            out[i] = h[nbrs].std(axis=0)
    return out


def neighbor_median(h, adj):
    out = h.copy()
    for i, nbrs in enumerate(adj):
        if len(nbrs):
            out[i] = np.median(h[nbrs], axis=0)
    return out


def add_intercept(x):
    return np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)


def ridge_fit(x, y, lam):
    xb = add_intercept(np.asarray(x, dtype=np.float64))
    y = np.asarray(y, dtype=np.float64)
    d = xb.shape[1]
    a = xb.T @ xb + lam * np.eye(d)
    a[-1, -1] -= lam
    if y.ndim == 1:
        return np.linalg.solve(a, xb.T @ y)
    return np.linalg.solve(a, xb.T @ y)


def ridge_predict(x, w):
    return add_intercept(np.asarray(x, dtype=np.float64)) @ w


def mse(y, p):
    return float(np.mean((y - p) ** 2))


def gaussian_cmi(y, msg, cond, lam=3.0):
    if len(y) < MIN_TRAIN:
        return 0.0
    msg = np.asarray(msg, dtype=np.float64)
    if msg.ndim == 1:
        msg = msg.reshape(-1, 1)
    wy = ridge_fit(cond, y, lam)
    wm = ridge_fit(cond, msg, lam)
    ry = y - ridge_predict(cond, wy)
    rm = msg - ridge_predict(cond, wm)
    ry = ry - ry.mean()
    rm = rm - rm.mean(0, keepdims=True)
    denom = np.sqrt((ry ** 2).sum()) * np.sqrt((rm ** 2).sum(0))
    corr = np.zeros(rm.shape[1])
    ok = denom > 1e-12
    corr[ok] = (ry @ rm[:, ok]) / denom[ok]
    r2 = float(np.clip(np.mean(corr ** 2), 0.0, 0.999))
    return float(-0.5 * np.log(1.0 - r2))


def make_problem(seed, align="patch"):
    rng = np.random.default_rng(seed)
    adj_mat, comm = sbm_graph(rng)
    n = adj_mat.shape[0]
    n_comm = int(comm.max() + 1)
    if align == "patch":
        comm_mech = np.arange(n_comm) % 4
        rng.shuffle(comm_mech)
        mech = comm_mech[comm]
    elif align == "random":
        mech = rng.integers(0, 4, size=n)
    else:
        raise ValueError(align)

    proto = rng.normal(size=(n_comm, 2))
    private = rng.normal(size=(n, 2))
    community = proto[comm]
    disp = rng.normal(size=n)

    x = np.zeros((n, 6), dtype=np.float64)
    x[:, 0:2] = private + rng.normal(scale=0.25, size=(n, 2))
    noise_c = np.where(mech == 2, 1.25, 0.55)
    x[:, 2:4] = community + rng.normal(scale=noise_c[:, None], size=(n, 2))
    x[:, 4] = disp
    x[:, 5] = rng.normal(size=n)

    adj = adjacency_lists(adj_mat)
    local_std = neighbor_std(x[:, 4:5], adj)[:, 0]
    wp = np.array([1.20, -0.95])
    wc = np.array([1.10, -0.85])
    y = np.zeros(n)
    y[mech == 0] = private[mech == 0] @ wp
    y[mech == 1] = community[mech == 1] @ wc
    y[mech == 2] = community[mech == 2] @ wc
    y[mech == 3] = 1.35 * local_std[mech == 3]
    y = y + rng.normal(scale=0.28, size=n)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return {
        "adj_mat": adj_mat,
        "adj": adj,
        "comm": comm,
        "mech": mech,
        "x": x,
        "y": y,
        "P": row_normalize(adj_mat),
    }


def split_masks(rng, n, train_frac=0.50, val_frac=0.20):
    idx = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[idx[:n_train]] = True
    val[idx[n_train:n_train + n_val]] = True
    test[idx[n_train + n_val:]] = True
    return train, val, test


class Propagator:
    def __init__(self, problem):
        self.x = problem["x"]
        self.P = problem["P"]
        self.P2 = self.P @ self.P
        self.adj = problem["adj"]
        self.n, self.d = self.x.shape

    def init_state(self):
        return self.x.copy(), np.zeros_like(self.x)

    def pack(self, h, s):
        return np.concatenate([h, s], axis=1)

    def apply_all(self, h, s, action):
        if action == "stop":
            return h.copy(), s.copy()
        if action == "continue":
            return self.P @ h, s.copy()
        if action == "restore":
            return self.x.copy(), np.zeros_like(s)
        if action == "expand":
            return self.P2 @ h, s.copy()
        if action == "moments":
            return h.copy(), neighbor_std(h, self.adj)
        if action == "change_agg":
            return neighbor_median(h, self.adj), s.copy()
        raise ValueError(action)

    def apply_node(self, h, s, i, action):
        if action == "stop":
            return h[i].copy(), s[i].copy()
        if action == "continue":
            return self.P[i] @ h, s[i].copy()
        if action == "restore":
            return self.x[i].copy(), np.zeros(self.d)
        if action == "expand":
            return self.P2[i] @ h, s[i].copy()
        if action == "moments":
            nbrs = self.adj[i]
            std = h[nbrs].std(axis=0) if len(nbrs) else np.zeros(self.d)
            return h[i].copy(), std
        if action == "change_agg":
            nbrs = self.adj[i]
            med = np.median(h[nbrs], axis=0) if len(nbrs) else h[i].copy()
            return med, s[i].copy()
        raise ValueError(action)


def fit_head(z, y, mask, lam):
    return ridge_fit(z[mask], y[mask], lam)


def select_lam(z, y, train, val):
    best_w, best_err, best_lam = None, np.inf, RIDGE_GRID[0]
    for lam in RIDGE_GRID:
        w = fit_head(z, y, train, lam)
        err = mse(y[val], ridge_predict(z[val], w))
        if err < best_err:
            best_w, best_err, best_lam = w, err, lam
    return best_w, best_err, best_lam


def oof_sqerr(z, y, train_idx, lam=1.0):
    pred = np.zeros(len(train_idx))
    mid = len(train_idx) // 2
    folds = (np.arange(mid), np.arange(mid, len(train_idx)))
    for hold_pos, fit_pos in ((folds[0], folds[1]), (folds[1], folds[0])):
        w = ridge_fit(z[train_idx[fit_pos]], y[train_idx[fit_pos]], lam)
        pred[hold_pos] = ridge_predict(z[train_idx[hold_pos]], w)
    return (pred - y[train_idx]) ** 2


def local_uncertainty(z, y, windows, w, i):
    win = windows[i]
    if len(win) < MIN_TRAIN:
        return 1.0
    resid = y[win] - ridge_predict(z[win], w)
    return float(np.sqrt(np.mean(resid ** 2) + 1e-8))


def local_redundancy(z, y, pending, windows, i):
    win = windows[i]
    if len(win) < MIN_TRAIN:
        return 0.0
    return gaussian_cmi(y[win], pending[win], z[win])


def message_inconsistency(h, adj, i):
    nbrs = adj[i]
    if len(nbrs) == 0:
        return 0.0
    return float(h[nbrs].std(axis=0).mean())


def internal_features(i, h, h_prev, z, y, pending, windows, w, adj, budget_left):
    return np.array(
        [
            local_uncertainty(z, y, windows, w, i),
            local_redundancy(z, y, pending, windows, i),
            message_inconsistency(h, adj, i),
            float(np.linalg.norm(h[i] - h_prev[i])),
            budget_left,
        ],
        dtype=np.float64,
    )


def ordinary_features(i, z, deg, step):
    return np.concatenate([z[i], [deg[i], float(step)]])


class RiskRouter:
    """Predict each action's risk from the current state, then take the cheapest predicted risk."""

    def __init__(self, lam=1.0):
        self.lam = lam
        self.w = None
        self.mu = None
        self.sd = None

    def fit(self, x, risks):
        self.mu = x.mean(0)
        self.sd = x.std(0) + 1e-6
        xs = (x - self.mu) / self.sd
        self.w = ridge_fit(xs, risks, self.lam)
        return self

    def predict(self, x):
        xs = (x - self.mu) / self.sd
        risks = ridge_predict(xs, self.w)
        if risks.ndim == 1:
            risks = risks.reshape(-1, 1)
        return np.argmin(risks, axis=1)


def evaluate_repr(z, y, train, val, test):
    w, val_mse, lam = select_lam(z, y, train, val)
    return {
        "val_mse": val_mse,
        "test_mse": mse(y[test], ridge_predict(z[test], w)),
        "lam": lam,
    }


def rollout_static(prop, sequence):
    h, s = prop.init_state()
    cost = 0
    for action in sequence:
        if action == "stop":
            break
        h, s = prop.apply_all(h, s, action)
        cost += 1
    return prop.pack(h, s), cost


def fixed_depth_baseline(prop, y, train, val, test):
    best = None
    h, s = prop.init_state()
    for k in range(MAX_STEPS + 1):
        z = prop.pack(h, s)
        ev = evaluate_repr(z, y, train, val, test)
        rec = {"depth": k, "budget": float(k), **ev}
        if best is None or ev["val_mse"] < best["val_mse"]:
            best = rec
        if k < MAX_STEPS:
            h, s = prop.apply_all(h, s, "continue")
    return best


def node_adaptive_stopping(prop, y, train, val, test, windows):
    """Halt on the continue path when local uncertainty or change crosses a val threshold."""
    path = []
    h, s = prop.init_state()
    prev = h.copy()
    for step in range(MAX_STEPS + 1):
        z = prop.pack(h, s)
        w, _, _ = select_lam(z, y, train, val)
        unc = np.array([local_uncertainty(z, y, windows, w, i) for i in range(prop.n)])
        chg = np.linalg.norm(h - prev, axis=1)
        path.append({"h": h.copy(), "s": s.copy(), "unc": unc, "chg": chg})
        if step < MAX_STEPS:
            prev = h
            h, s = prop.apply_all(h, s, "continue")

    unc_grid = np.quantile(path[0]["unc"][val], [0.15, 0.35, 0.55, 0.75, 0.90])
    chg_grid = np.quantile(np.concatenate([p["chg"][val] for p in path[1:]]), [0.25, 0.50, 0.75])
    best = None
    for tu in list(unc_grid) + [np.inf]:
        for tc in list(chg_grid) + [np.inf]:
            h_stop = path[0]["h"].copy()
            s_stop = path[0]["s"].copy()
            taken = np.zeros(prop.n)
            alive = np.ones(prop.n, dtype=bool)
            for step in range(MAX_STEPS):
                stop = alive & (
                    (path[step]["unc"] <= tu) | ((step > 0) & (path[step]["chg"] <= tc))
                )
                alive = alive & ~stop
                if not np.any(alive):
                    break
                h_stop[alive] = path[step + 1]["h"][alive]
                s_stop[alive] = path[step + 1]["s"][alive]
                taken[alive] += 1.0
            ev = evaluate_repr(prop.pack(h_stop, s_stop), y, train, val, test)
            rec = {
                "val_mse": ev["val_mse"],
                "test_mse": ev["test_mse"],
                "budget": float(taken.mean()),
                "tu": float(tu),
                "tc": float(tc),
            }
            if best is None or rec["val_mse"] < best["val_mse"]:
                best = rec
    return best


def window_action_risks(prop, y, train_idx, windows, h, s):
    """Average train-node OOF error of each action inside the local window."""
    sq = np.zeros((len(train_idx), N_ACT))
    for k, action in enumerate(ACTIONS):
        h2, s2 = prop.apply_all(h, s, action)
        sq[:, k] = oof_sqerr(prop.pack(h2, s2), y, train_idx, 1.0)
    pos = {int(i): r for r, i in enumerate(train_idx)}
    risks = np.zeros((prop.n, N_ACT))
    fallback = sq.mean(0)
    for i in range(prop.n):
        rows = [pos[int(j)] for j in windows[i] if int(j) in pos]
        risks[i] = sq[rows].mean(0) if len(rows) >= MIN_TRAIN else fallback
    return risks


def collect_risk_table(prop, y, train, windows, mode, seed):
    train_idx = np.flatnonzero(train)
    rng = np.random.default_rng(seed)
    train_idx = rng.permutation(train_idx)
    deg = np.array([len(a) for a in prop.adj], dtype=np.float64)
    feats, risks = [], []
    branches = [
        ["continue"] * MAX_STEPS,
        ["moments", "continue", "continue"],
        ["expand", "continue", "stop"],
        ["continue", "restore", "continue"],
        ["change_agg", "moments", "continue"],
    ]
    for seq in branches:
        h, s = prop.init_state()
        h_prev = h.copy()
        for step, forced in enumerate(seq):
            z = prop.pack(h, s)
            pending = prop.P @ h
            w = fit_head(z, y, train, 1.0)
            step_risk = window_action_risks(prop, y, train_idx, windows, h, s)
            budget_left = float(MAX_STEPS - step)
            for i in train_idx:
                if mode == "internal":
                    feat = internal_features(
                        int(i), h, h_prev, z, y, pending, windows, w, prop.adj, budget_left
                    )
                else:
                    feat = ordinary_features(int(i), z, deg, step)
                feats.append(feat)
                risks.append(step_risk[int(i)])
            if forced == "stop":
                break
            h_prev = h
            h, s = prop.apply_all(h, s, forced)
    return np.vstack(feats), np.vstack(risks)


def run_controller(prop, y, train, val, test, windows, router, mode, mech=None):
    h, s = prop.init_state()
    h_prev = h.copy()
    done = np.zeros(prop.n, dtype=bool)
    taken = np.zeros(prop.n)
    deg = np.array([len(a) for a in prop.adj], dtype=np.float64)
    action_counts = np.zeros(N_ACT)
    mech_actions = None
    if mech is not None:
        mech_actions = {name: np.zeros(N_ACT) for name in MECH_NAMES}
    for step in range(MAX_STEPS):
        z = prop.pack(h, s)
        pending = prop.P @ h
        w = fit_head(z, y, train, 1.0)
        budget_left = float(MAX_STEPS - step)
        feats, idxs = [], []
        for i in range(prop.n):
            if done[i]:
                continue
            if mode == "internal":
                feat = internal_features(
                    i, h, h_prev, z, y, pending, windows, w, prop.adj, budget_left
                )
            else:
                feat = ordinary_features(i, z, deg, step)
            feats.append(feat)
            idxs.append(i)
        if not idxs:
            break
        pred = router.predict(np.vstack(feats))
        h_new, s_new = h.copy(), s.copy()
        for i, a_id in zip(idxs, pred):
            action = ACTIONS[int(a_id)]
            action_counts[int(a_id)] += 1
            if mech is not None:
                mech_actions[MECH_NAMES[int(mech[i])]][int(a_id)] += 1
            if action == "stop":
                done[i] = True
                continue
            hi, si = prop.apply_node(h, s, i, action)
            h_new[i] = hi
            s_new[i] = si
            taken[i] += 1.0
        h_prev = h
        h, s = h_new, s_new
    ev = evaluate_repr(prop.pack(h, s), y, train, val, test)
    out = {
        "val_mse": ev["val_mse"],
        "test_mse": ev["test_mse"],
        "budget": float(taken.mean()),
        "action_counts": action_counts.tolist(),
    }
    if mech_actions is not None:
        out["mech_actions"] = {k: v.tolist() for k, v in mech_actions.items()}
    return out


def same_budget_static(prop, y, train, val, test, budget):
    length = int(np.clip(np.round(budget), 0, MAX_STEPS))
    nonstop = [a for a in ACTIONS if a != "stop"]
    best = None
    for L in range(length + 1):
        seqs = [[]]
        for _ in range(L):
            seqs = [s + [a] for s in seqs for a in nonstop]
        for seq in seqs:
            z, cost = rollout_static(prop, seq)
            ev = evaluate_repr(z, y, train, val, test)
            rec = {
                "sequence": seq,
                "val_mse": ev["val_mse"],
                "test_mse": ev["test_mse"],
                "budget": float(cost),
            }
            if best is None or rec["val_mse"] < best["val_mse"]:
                best = rec
    return best


def mechanism_oracle(prop, y, train, val, test, mech):
    """Legal upper reference: validation chooses one static sequence per true mechanism."""
    nonstop = [a for a in ACTIONS if a != "stop"]
    seqs = [[]]
    for L in range(1, MAX_STEPS + 1):
        cur = [[]]
        for _ in range(L):
            cur = [s + [a] for s in cur for a in nonstop]
        seqs.extend(cur)
    pred = np.zeros(prop.n)
    chosen = {}
    for m, name in enumerate(MECH_NAMES):
        best = None
        for seq in seqs:
            z, _ = rollout_static(prop, seq)
            w = fit_head(z, y, train, 1.0)
            p = ridge_predict(z, w)
            err = mse(y[val & (mech == m)], p[val & (mech == m)])
            if best is None or err < best[0]:
                best = (err, seq, p)
        chosen[name] = best[1]
        pred[mech == m] = best[2][mech == m]
    return {"test_mse": mse(y[test], pred[test]), "sequences": chosen}


def mechanism_purity(mech, adj):
    vals = []
    for i, nbrs in enumerate(adj):
        if len(nbrs):
            vals.append(float(np.mean(mech[nbrs] == mech[i])))
    return float(np.mean(vals))


def run_seed(seed, align="patch"):
    problem = make_problem(seed, align=align)
    rng = np.random.default_rng(seed + 1000)
    n = problem["x"].shape[0]
    train, val, test = split_masks(rng, n)
    windows = hop_windows(problem["adj"], train)
    prop = Propagator(problem)
    y = problem["y"]
    mech = problem["mech"]

    fixed = fixed_depth_baseline(prop, y, train, val, test)
    stopping = node_adaptive_stopping(prop, y, train, val, test, windows)

    x_int, r_int = collect_risk_table(prop, y, train, windows, "internal", seed)
    x_ord, r_ord = collect_risk_table(prop, y, train, windows, "ordinary", seed)
    internal_router = RiskRouter(lam=1.0).fit(x_int, r_int)
    ordinary_router = RiskRouter(lam=1.0).fit(x_ord, r_ord)
    internal = run_controller(
        prop, y, train, val, test, windows, internal_router, "internal", mech
    )
    ordinary = run_controller(
        prop, y, train, val, test, windows, ordinary_router, "ordinary", mech
    )
    static = same_budget_static(prop, y, train, val, test, internal["budget"])
    oracle = mechanism_oracle(prop, y, train, val, test, mech)

    # train fit of the risk router: can internal state rank the labeled actions?
    pred_risk = ridge_predict(
        (x_int - internal_router.mu) / internal_router.sd, internal_router.w
    )
    rank_hit = float(np.mean(np.argmin(pred_risk, axis=1) == np.argmin(r_int, axis=1)))

    return {
        "seed": seed,
        "align": align,
        "n": n,
        "mean_degree": float(problem["adj_mat"].sum(1).mean()),
        "purity": mechanism_purity(mech, problem["adj"]),
        "fixed_depth": {
            "depth": fixed["depth"],
            "val_mse": fixed["val_mse"],
            "test_mse": fixed["test_mse"],
            "budget": fixed["budget"],
        },
        "node_stopping": {
            "val_mse": stopping["val_mse"],
            "test_mse": stopping["test_mse"],
            "budget": stopping["budget"],
        },
        "ordinary_routing": {
            "val_mse": ordinary["val_mse"],
            "test_mse": ordinary["test_mse"],
            "budget": ordinary["budget"],
            "action_counts": ordinary["action_counts"],
        },
        "internal_controller": {
            "val_mse": internal["val_mse"],
            "test_mse": internal["test_mse"],
            "budget": internal["budget"],
            "action_counts": internal["action_counts"],
            "mech_actions": internal.get("mech_actions"),
            "train_action_hit": rank_hit,
        },
        "same_budget_static": {
            "sequence": static["sequence"],
            "val_mse": static["val_mse"],
            "test_mse": static["test_mse"],
            "budget": static["budget"],
        },
        "mechanism_oracle": oracle,
        "internal_minus_fixed": internal["test_mse"] - fixed["test_mse"],
        "internal_minus_stopping": internal["test_mse"] - stopping["test_mse"],
        "internal_minus_ordinary": internal["test_mse"] - ordinary["test_mse"],
        "internal_minus_static": internal["test_mse"] - static["test_mse"],
    }


def summarize(runs):
    out = {}
    for group in (
        "fixed_depth",
        "node_stopping",
        "ordinary_routing",
        "internal_controller",
        "same_budget_static",
    ):
        vals = np.array([r[group]["test_mse"] for r in runs], dtype=float)
        out[group] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)),
            "values": vals.tolist(),
        }
    oracle = np.array([r["mechanism_oracle"]["test_mse"] for r in runs], dtype=float)
    out["mechanism_oracle"] = {
        "mean": float(oracle.mean()),
        "sd": float(oracle.std(ddof=1)),
    }
    for name, key in (
        ("budget_internal", "internal_controller"),
        ("budget_stopping", "node_stopping"),
        ("budget_ordinary", "ordinary_routing"),
        ("budget_static", "same_budget_static"),
    ):
        vals = np.array([r[key]["budget"] for r in runs], dtype=float)
        out[name] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
    hit = np.array([r["internal_controller"]["train_action_hit"] for r in runs])
    out["train_action_hit"] = {"mean": float(hit.mean()), "sd": float(hit.std(ddof=1))}
    out["purity"] = {
        "mean": float(np.mean([r["purity"] for r in runs])),
        "sd": float(np.std([r["purity"] for r in runs], ddof=1)),
    }
    out["mean_degree"] = {
        "mean": float(np.mean([r["mean_degree"] for r in runs])),
        "sd": float(np.std([r["mean_degree"] for r in runs], ddof=1)),
    }
    internal = np.array([r["internal_controller"]["test_mse"] for r in runs])
    for name, group in (
        ("internal_minus_fixed", "fixed_depth"),
        ("internal_minus_stopping", "node_stopping"),
        ("internal_minus_ordinary", "ordinary_routing"),
        ("internal_minus_static", "same_budget_static"),
        ("internal_minus_oracle", "mechanism_oracle"),
    ):
        if group == "mechanism_oracle":
            base = oracle
        else:
            base = np.array([r[group]["test_mse"] for r in runs])
        diff = internal - base
        t, p = stats.ttest_rel(internal, base)
        out[name] = {
            "mean": float(diff.mean()),
            "sd": float(diff.std(ddof=1)),
            "t": float(t),
            "p": float(p),
        }
    return out


def write_summary(path, main, control, elapsed, n_seeds):
    lines = [
        "# Idea 60 self-monitoring controller",
        "",
        f"seeds: {n_seeds}",
        f"elapsed_s: {elapsed:.1f}",
        "",
        "## patch mechanisms",
        "",
    ]
    for key in (
        "fixed_depth",
        "node_stopping",
        "ordinary_routing",
        "internal_controller",
        "same_budget_static",
        "mechanism_oracle",
        "budget_internal",
        "budget_stopping",
        "budget_ordinary",
        "budget_static",
        "train_action_hit",
        "purity",
        "mean_degree",
    ):
        rec = main[key]
        lines.append(f"- {key}: {rec['mean']:.4f} ± {rec['sd']:.4f}")
    lines.append("")
    for key in (
        "internal_minus_fixed",
        "internal_minus_stopping",
        "internal_minus_ordinary",
        "internal_minus_static",
        "internal_minus_oracle",
    ):
        rec = main[key]
        lines.append(f"- {key}: {rec['mean']:.4f}, t={rec['t']:.2f}, p={rec['p']:.4f}")
    lines.extend(["", "## random mechanisms", ""])
    for key in (
        "fixed_depth",
        "node_stopping",
        "ordinary_routing",
        "internal_controller",
        "same_budget_static",
        "mechanism_oracle",
        "train_action_hit",
    ):
        rec = control[key]
        lines.append(f"- {key}: {rec['mean']:.4f} ± {rec['sd']:.4f}")
    lines.append("")
    for key in (
        "internal_minus_fixed",
        "internal_minus_stopping",
        "internal_minus_ordinary",
        "internal_minus_static",
    ):
        rec = control[key]
        lines.append(f"- {key}: {rec['mean']:.4f}, t={rec['t']:.2f}, p={rec['p']:.4f}")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument(
        "--out", type=str, default=str(Path(__file__).resolve().parent / "results")
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    main_runs = [run_seed(seed, "patch") for seed in range(args.seeds)]
    control_runs = [run_seed(seed, "random") for seed in range(args.seeds)]
    elapsed = time.time() - t0
    main_sum = summarize(main_runs)
    control_sum = summarize(control_runs)
    (out / "runs.json").write_text(
        json.dumps({"patch": main_runs, "random": control_runs}, indent=2)
    )
    (out / "aggregate.json").write_text(
        json.dumps(
            {"patch": main_sum, "random": control_sum, "elapsed_s": elapsed}, indent=2
        )
    )
    write_summary(out / "summary.md", main_sum, control_sum, elapsed, args.seeds)
    print(f"elapsed_s {elapsed:.1f}")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
