#!/usr/bin/env python3
"""Idea 26 retest: task-induced graph modularity with local CMI.

The first test assigned one relation to every node of a task, then fitted a
global linear head. Local CMI cannot beat that head when the relevant module
does not change across nodes. This retest keeps a non-spatial overlapping
planted graph and adds a graph-smooth regime: inside one task, some nodes
need relation A and others need relation B. The regime is not a node feature.

Methods always include one shared union graph model, standard MMoE, and a
multi-module linear head that does not use CMI. Local CMI is allowed to
choose a module per node and to fit a local linear head. A local multi-module
head without CMI is the decisive locality control.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
WINDOW_SIZES = (16, 24, 32, 48, 64, 96)
N_COMM = 8
N_PER = 48
NOISE = 0.30
SIGNAL = 2.20
SELF_COEF = 0.25
N_FEAT = 4
SCENARIOS = ("global", "local")
SEEDS = (11, 23, 37, 41, 53, 67, 79, 83)


def make_graph(rng, n_comm=N_COMM, n_per=N_PER, p_in=0.36, p_bg=0.003, n_rel=2):
    n = n_comm * n_per
    partitions = [np.repeat(np.arange(n_comm), n_per)]
    for _ in range(1, n_rel):
        labels = np.tile(np.arange(n_comm), n_per)
        rng.shuffle(labels)
        partitions.append(labels)
    prob = np.full((n, n), p_bg)
    for labels in partitions:
        same = labels[:, None] == labels[None, :]
        prob = np.where(same, np.maximum(prob, p_in), prob)
    draw = rng.random((n, n)) < prob
    adj = np.triu(draw, 1).astype(np.float64)
    adj = adj + adj.T
    degree = adj.sum(1)
    for i in np.where(degree == 0)[0]:
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        adj[i, j] = adj[j, i] = 1.0
    return adj, partitions


def neighbor_mean(mask, values):
    values = np.asarray(values, dtype=np.float64)
    squeeze = values.ndim == 1
    if squeeze:
        values = values[:, None]
    degree = np.maximum(mask.sum(1, keepdims=True), 1.0)
    out = (mask @ values) / degree
    isolated = mask.sum(1) == 0
    if np.any(isolated):
        out[isolated] = 0.0
    return out[:, 0] if squeeze else out


def module_mask(adj, labels):
    same = labels[:, None] == labels[None, :]
    return adj * same


def ridge_fit(x, y, alpha):
    x1 = np.column_stack([np.ones(len(y)), x])
    reg = alpha * np.eye(x1.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(x1.T @ x1 + reg, x1.T @ y)


def ridge_pred_row(x_row, weights):
    return float(np.concatenate([[1.0], x_row]) @ weights)


def ridge_pred(x, weights):
    x1 = np.column_stack([np.ones(x.shape[0]), x])
    return x1 @ weights


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def split_indices(n, rng, train_frac=0.50, val_frac=0.25):
    idx = rng.permutation(n)
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def pick_alpha(x, y, fit_idx, val_idx):
    best = None
    for alpha in ALPHAS:
        weights = ridge_fit(x[fit_idx], y[fit_idx], alpha)
        score = mse(y[val_idx], ridge_pred(x[val_idx], weights))
        if best is None or score < best[0]:
            best = (score, alpha)
    return best[1]


def fit_ridge_selected(x, y, train_idx, val_idx):
    alpha = pick_alpha(x, y, train_idx, val_idx)
    weights = ridge_fit(x[train_idx], y[train_idx], alpha)
    return ridge_pred(x, weights), alpha


def gaussian_cmi(resid_y, resid_g):
    resid_y = np.asarray(resid_y, dtype=np.float64).ravel()
    resid_g = np.asarray(resid_g, dtype=np.float64)
    if resid_g.ndim == 1:
        resid_g = resid_g[:, None]
    if resid_y.std() < 1e-10 or np.all(resid_g.std(0) < 1e-10):
        return 0.0
    coef, *_ = np.linalg.lstsq(
        np.column_stack([np.ones(len(resid_y)), resid_g]), resid_y, rcond=None
    )
    fitted = np.column_stack([np.ones(len(resid_y)), resid_g]) @ coef
    ss_tot = float(np.sum((resid_y - resid_y.mean()) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    r2 = float(np.clip(1.0 - np.sum((resid_y - fitted) ** 2) / ss_tot, 0.0, 0.999))
    dof = max(len(resid_y) - resid_g.shape[1] - 1, 1)
    r2_adj = 1.0 - (1.0 - r2) * (len(resid_y) - 1) / dof
    r2_adj = float(np.clip(r2_adj, 0.0, 0.999))
    return float(-0.5 * np.log(1.0 - r2_adj))


def leftover_cmi(x_cond, y, module, train_idx, eval_idx, alpha=1.0):
    y_w = ridge_fit(x_cond[train_idx], y[train_idx], alpha)
    g_w = ridge_fit(x_cond[train_idx], module[train_idx], alpha)
    resid_y = y[eval_idx] - ridge_pred(x_cond[eval_idx], y_w)
    resid_g = module[eval_idx] - ridge_pred(x_cond[eval_idx], g_w)
    return gaussian_cmi(resid_y, resid_g)


def permutation_threshold(x_cond, y, module, train_idx, eval_idx, rng, n_perm=40):
    y_w = ridge_fit(x_cond[train_idx], y[train_idx], 1.0)
    g_w = ridge_fit(x_cond[train_idx], module[train_idx], 1.0)
    resid_y = y[eval_idx] - ridge_pred(x_cond[eval_idx], y_w)
    resid_g = module[eval_idx] - ridge_pred(x_cond[eval_idx], g_w)
    null = [gaussian_cmi(rng.permutation(resid_y), resid_g) for _ in range(n_perm)]
    return float(np.quantile(null, 0.95))


def graph_knn_order(adj):
    """Order every node by BFS distance on the observed graph. No coordinates."""
    n = adj.shape[0]
    neighbors = [np.where(adj[i] > 0)[0] for i in range(n)]
    order = np.empty((n, n), dtype=np.int32)
    dist = np.empty((n, n), dtype=np.int16)
    for src in range(n):
        seen = np.zeros(n, dtype=bool)
        seen[src] = True
        frontier = [src]
        ranked = [src]
        d = 0
        dist[src, src] = 0
        while frontier and len(ranked) < n:
            nxt = []
            d += 1
            for node in frontier:
                for dst in neighbors[node]:
                    dst = int(dst)
                    if not seen[dst]:
                        seen[dst] = True
                        nxt.append(dst)
                        ranked.append(dst)
                        dist[src, dst] = d
            frontier = nxt
        if len(ranked) < n:
            missing = np.where(~seen)[0]
            for dst in missing:
                ranked.append(int(dst))
                dist[src, dst] = d + 1
        order[src] = np.asarray(ranked, dtype=np.int32)
    return order, dist


def labelled_window(order_row, labelled_mask, size, exclude=None):
    picked = []
    for node in order_row:
        node = int(node)
        if exclude is not None and node == exclude:
            continue
        if labelled_mask[node]:
            picked.append(node)
            if len(picked) >= size:
                break
    return np.asarray(picked, dtype=int)


def spectral_labels(adj, k, seed):
    degree = np.maximum(adj.sum(1), 1e-8)
    scale = 1.0 / np.sqrt(degree)
    norm = adj * scale[:, None] * scale[None, :]
    _, evecs = np.linalg.eigh(norm)
    emb = evecs[:, -k:]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    emb = emb / norms
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(emb)


def refine_labels(adj, labels, k, iters=8):
    labels = labels.copy()
    for _ in range(iters):
        scores = np.zeros((len(labels), k))
        for community in range(k):
            scores[:, community] = adj[:, labels == community].sum(1)
        labels = scores.argmax(1)
    return labels


def recover_partitions(adj, k, seed, n_rel):
    recovered = []
    residual = adj.copy()
    for rel in range(n_rel):
        labels = spectral_labels(residual if rel else adj, k, seed + 3 * rel)
        labels = refine_labels(adj, labels, k)
        recovered.append(labels)
        residual = adj.copy()
        for prev in recovered:
            residual[prev[:, None] == prev[None, :]] = 0.0
    return recovered


def align_modules(pred, true):
    pred = list(pred)
    true = list(true)
    used = set()
    aligned = []
    aris = []
    for labels in true:
        best = None
        for idx, cand in enumerate(pred):
            if idx in used:
                continue
            score = adjusted_rand_score(labels, cand)
            if best is None or score > best[0]:
                best = (score, idx, cand)
        used.add(best[1])
        aligned.append(best[2])
        aris.append(best[0])
    return aligned, aris


def graph_regime(adj):
    """Fiedler split of the observed graph. Locality is graph locality, not coordinates."""
    degree = np.maximum(adj.sum(1), 1e-8)
    scale = 1.0 / np.sqrt(degree)
    norm = adj * scale[:, None] * scale[None, :]
    _, evecs = np.linalg.eigh(norm)
    field = evecs[:, -2]
    regime = (field > np.median(field)).astype(int)
    return regime, field


def make_tasks(rng, adj, partitions, scenario):
    n = adj.shape[0]
    x = rng.normal(size=(n, N_FEAT))
    means = {
        name: neighbor_mean(module_mask(adj, labels), x)
        for name, labels in zip(("A", "B"), partitions)
    }
    regime, field = graph_regime(adj)
    ys = []
    used = []
    # Two tasks. Global: task 0 uses A, task 1 uses B, everywhere.
    # Local: task 0 uses A on regime 0 and B on regime 1; task 1 is the reverse.
    # The regime is not stored in X.
    for task, channels in enumerate(((0, 1), (2, 3))):
        j_mod, j_self = channels
        choice = np.zeros(n, dtype=int)
        if scenario == "global":
            choice[:] = task
        elif scenario == "local":
            choice = regime.copy() if task == 0 else 1 - regime
        else:
            raise ValueError(scenario)
        signal = np.where(
            choice == 0,
            SIGNAL * means["A"][:, j_mod],
            SIGNAL * means["B"][:, j_mod],
        )
        y = signal + SELF_COEF * x[:, j_self] + rng.normal(scale=NOISE, size=n)
        ys.append(y)
        used.append(choice)
    return x, np.column_stack(ys), np.column_stack(used), means, regime, field


def design_union(x, union_mean):
    return np.column_stack([x, union_mean])


def design_modules(x, modules):
    return np.column_stack([x] + list(modules))


def fit_task_ridges(design, ys, train_idx, val_idx):
    preds = []
    for t in range(ys.shape[1]):
        pred, _ = fit_ridge_selected(design, ys[:, t], train_idx, val_idx)
        preds.append(pred)
    return np.column_stack(preds)


def mean_task_mse(ys, preds, idx):
    return float(np.mean([mse(ys[idx, t], preds[idx, t]) for t in range(ys.shape[1])]))


class LinearMMoE:
    """Standard multi-gate mixture of linear experts."""

    def __init__(self, d_in, n_tasks, n_experts, rng):
        self.experts = [
            rng.normal(scale=0.05, size=(d_in + 1, 1)) for _ in range(n_experts)
        ]
        self.gates = [
            rng.normal(scale=0.05, size=(d_in + 1, n_experts)) for _ in range(n_tasks)
        ]

    def _with_bias(self, x):
        return np.column_stack([np.ones(len(x)), x])

    def expert_preds(self, x):
        xb = self._with_bias(x)
        return np.column_stack([(xb @ w).ravel() for w in self.experts])

    def gate_weights(self, x, task):
        logits = self._with_bias(x) @ self.gates[task]
        logits = logits - logits.max(1, keepdims=True)
        exp = np.exp(logits)
        return exp / np.maximum(exp.sum(1, keepdims=True), 1e-12)

    def predict_task(self, x, task):
        return (self.expert_preds(x) * self.gate_weights(x, task)).sum(1)

    def fit(self, x, ys, train_idx, val_idx, epochs=50, alpha=1.0):
        x_train = x[train_idx]
        n_experts = len(self.experts)
        n_tasks = ys.shape[1]
        for k in range(n_experts):
            task = k % n_tasks
            self.experts[k] = ridge_fit(x_train, ys[train_idx, task], alpha)[:, None]
        for task in range(n_tasks):
            self.gates[task][:] = 0.0
            self.gates[task][0, task % n_experts] = 4.0
        best = float(np.mean([
            mse(ys[val_idx, t], self.predict_task(x[val_idx], t))
            for t in range(n_tasks)
        ]))
        best_state = self.state()
        xb = self._with_bias(x_train)
        for _ in range(epochs):
            experts = self.expert_preds(x_train)
            for task in range(n_tasks):
                gates = self.gate_weights(x_train, task)
                resid2 = (experts - ys[train_idx, task][:, None]) ** 2
                scale = max(float(np.median(resid2)), 1e-4)
                like = np.exp(-resid2 / (2.0 * scale))
                resp = gates * like
                resp = resp / np.maximum(resp.sum(1, keepdims=True), 1e-12)
                target = np.log(np.maximum(resp, 1e-8))
                target = target - target.mean(1, keepdims=True)
                gram = xb.T @ xb + alpha * np.eye(xb.shape[1])
                gram[0, 0] -= alpha
                self.gates[task] = np.linalg.solve(gram, xb.T @ target)
            experts = self.expert_preds(x_train)
            for k in range(n_experts):
                xtx = alpha * np.eye(xb.shape[1])
                xtx[0, 0] = 0.0
                xty = np.zeros(xb.shape[1])
                for task in range(n_tasks):
                    gates = self.gate_weights(x_train, task)
                    resid2 = (experts - ys[train_idx, task][:, None]) ** 2
                    scale = max(float(np.median(resid2)), 1e-4)
                    like = np.exp(-resid2 / (2.0 * scale))
                    resp = gates * like
                    resp = resp / np.maximum(resp.sum(1, keepdims=True), 1e-12)
                    weight = resp[:, k]
                    xtx += xb.T @ (xb * weight[:, None])
                    xty += xb.T @ (weight * ys[train_idx, task])
                self.experts[k] = np.linalg.solve(xtx, xty)[:, None]
            val_mse = float(np.mean([
                mse(ys[val_idx, t], self.predict_task(x[val_idx], t))
                for t in range(n_tasks)
            ]))
            if val_mse < best:
                best = val_mse
                best_state = self.state()
        self.load(best_state)
        return best

    def state(self):
        return (
            [w.copy() for w in self.experts],
            [w.copy() for w in self.gates],
        )

    def load(self, state):
        experts, gates = state
        self.experts = [w.copy() for w in experts]
        self.gates = [w.copy() for w in gates]


def fit_mmoe(design, ys, train_idx, val_idx, seed, n_experts=4):
    mean = design[train_idx].mean(0)
    scale = design[train_idx].std(0)
    scale[scale < 1e-6] = 1.0
    x = (design - mean) / scale
    y_mean = ys[train_idx].mean(0)
    y_scale = np.maximum(ys[train_idx].std(0), 1e-6)
    y_std = (ys - y_mean) / y_scale
    model = LinearMMoE(x.shape[1], ys.shape[1], n_experts, np.random.default_rng(seed))
    model.fit(x, y_std, train_idx, val_idx)
    preds = []
    for t in range(ys.shape[1]):
        preds.append(model.predict_task(x, t) * y_scale[t] + y_mean[t])
    return np.column_stack(preds)


def select_modules_by_cmi(x, ys, modules, train_idx, val_idx, rng):
    chosen = []
    scores = []
    others = []
    for module in modules:
        rest = [m for m in modules if m is not module]
        others.append(np.column_stack([x] + rest) if rest else x)
    for t in range(ys.shape[1]):
        task_scores = []
        keep = []
        for module, cond in zip(modules, others):
            cmi = leftover_cmi(cond, ys[:, t], module, train_idx, val_idx)
            cut = permutation_threshold(cond, ys[:, t], module, train_idx, val_idx, rng)
            task_scores.append(cmi)
            keep.append(cmi > cut)
        if not any(keep):
            keep[int(np.argmax(task_scores))] = True
        chosen.append(keep)
        scores.append(task_scores)
    return chosen, scores


def fit_cmi_task_split(x, ys, modules, train_idx, val_idx, rng):
    chosen, scores = select_modules_by_cmi(x, ys, modules, train_idx, val_idx, rng)
    preds = []
    for t in range(ys.shape[1]):
        used = [modules[k] for k, flag in enumerate(chosen[t]) if flag]
        design = design_modules(x, used)
        pred, _ = fit_ridge_selected(design, ys[:, t], train_idx, val_idx)
        preds.append(pred)
    return np.column_stack(preds), chosen, scores


def local_leftover_cmi(order, labelled_mask, x, y, module, other, size, alpha=3.0):
    n = x.shape[0]
    scores = np.zeros(n)
    cond = np.column_stack([x, other])
    min_n = cond.shape[1] + module.shape[1] + 3
    for node in range(n):
        members = labelled_window(order[node], labelled_mask, size)
        if len(members) < min_n:
            continue
        try:
            y_w = ridge_fit(cond[members], y[members], alpha)
            g_w = ridge_fit(cond[members], module[members], alpha)
        except np.linalg.LinAlgError:
            continue
        resid_y = y[members] - ridge_pred(cond[members], y_w)
        resid_g = module[members] - ridge_pred(cond[members], g_w)
        scores[node] = gaussian_cmi(resid_y, resid_g)
    return scores


def local_head_predict(order, labelled_mask, design, y, size, alpha):
    n = design.shape[0]
    pred = np.zeros(n)
    min_n = design.shape[1] + 2
    fallback = ridge_fit(design[labelled_mask], y[labelled_mask], alpha)
    for node in range(n):
        members = labelled_window(order[node], labelled_mask, size, exclude=node)
        if len(members) < min_n:
            pred[node] = ridge_pred_row(design[node], fallback)
            continue
        try:
            weights = ridge_fit(design[members], y[members], alpha)
            pred[node] = ridge_pred_row(design[node], weights)
        except np.linalg.LinAlgError:
            pred[node] = ridge_pred_row(design[node], fallback)
    return pred


def pick_local_config(order, labelled_mask, design, y, train_idx, val_idx):
    best = None
    train_mask = np.zeros(len(y), dtype=bool)
    train_mask[train_idx] = True
    for size in WINDOW_SIZES:
        for alpha in ALPHAS:
            pred = local_head_predict(order, train_mask, design, y, size, alpha)
            score = mse(y[val_idx], pred[val_idx])
            if best is None or score < best[0]:
                best = (score, size, alpha)
    return best[1], best[2]


def fit_local_heads(order, ys, designs, train_idx, val_idx):
    labelled_mask = np.zeros(ys.shape[0], dtype=bool)
    labelled_mask[np.concatenate([train_idx, val_idx])] = True
    preds = []
    configs = []
    for t, design in enumerate(designs):
        size, alpha = pick_local_config(
            order, labelled_mask, design, ys[:, t], train_idx, val_idx
        )
        pred = local_head_predict(order, labelled_mask, design, ys[:, t], size, alpha)
        preds.append(pred)
        configs.append({"size": int(size), "alpha": float(alpha)})
    return np.column_stack(preds), configs


def selected_module_design(x, modules, pick):
    mixed = np.zeros_like(modules[0])
    for node in range(x.shape[0]):
        mixed[node] = modules[int(pick[node])][node]
    return np.column_stack([x, mixed])


def fit_local_cmi_heads(order, x, ys, modules, train_idx, val_idx):
    """Local leftover CMI chooses a module per node, then a linear head reads it.

    Window size and the global-or-local head are chosen on validation MSE.
    """
    labelled_mask = np.zeros(x.shape[0], dtype=bool)
    labelled_mask[np.concatenate([train_idx, val_idx])] = True
    train_mask = np.zeros(x.shape[0], dtype=bool)
    train_mask[train_idx] = True
    preds = []
    chosen = []
    scores_out = []
    configs = []
    for t in range(ys.shape[1]):
        best = None
        best_pack = None
        for size in WINDOW_SIZES:
            # Select the window with train labels only, so validation MSE is not
            # scored with CMI windows that already contain validation labels.
            cmi_scores = []
            for k, module in enumerate(modules):
                other = modules[1 - k]
                cmi_scores.append(
                    local_leftover_cmi(
                        order, train_mask, x, ys[:, t], module, other, size
                    )
                )
            stacked = np.column_stack(cmi_scores)
            pick = stacked.argmax(1)
            design = selected_module_design(x, modules, pick)
            global_pred, global_alpha = fit_ridge_selected(
                design, ys[:, t], train_idx, val_idx
            )
            global_score = mse(ys[val_idx, t], global_pred[val_idx])
            local_best = None
            for alpha in ALPHAS:
                local_pred = local_head_predict(
                    order, train_mask, design, ys[:, t], size, alpha
                )
                score = mse(ys[val_idx, t], local_pred[val_idx])
                if local_best is None or score < local_best[0]:
                    local_best = (score, alpha)
            if best is None or global_score < best[0]:
                best = (global_score, size, "global", global_alpha)
            if local_best[0] < best[0]:
                best = (local_best[0], size, "local", local_best[1])
        size = best[1]
        cmi_scores = []
        for k, module in enumerate(modules):
            other = modules[1 - k]
            cmi_scores.append(
                local_leftover_cmi(
                    order, labelled_mask, x, ys[:, t], module, other, size
                )
            )
        stacked = np.column_stack(cmi_scores)
        pick = stacked.argmax(1)
        design = selected_module_design(x, modules, pick)
        if best[2] == "global":
            pred, _ = fit_ridge_selected(design, ys[:, t], train_idx, val_idx)
        else:
            pred = local_head_predict(
                order, labelled_mask, design, ys[:, t], size, best[3]
            )
        preds.append(pred)
        chosen.append(pick)
        scores_out.append(stacked)
        configs.append(
            {"size": int(best[1]), "head": best[2], "alpha": float(best[3])}
        )
    return np.column_stack(preds), chosen, scores_out, configs


def fit_oracle(x, ys, true_means, used, train_idx, val_idx):
    preds = []
    for t in range(ys.shape[1]):
        mixed = np.zeros_like(true_means["A"])
        for node in range(x.shape[0]):
            name = "A" if used[node, t] == 0 else "B"
            mixed[node] = true_means[name][node]
        design = np.column_stack([x, mixed])
        pred, _ = fit_ridge_selected(design, ys[:, t], train_idx, val_idx)
        preds.append(pred)
    return np.column_stack(preds)


def local_choice_accuracy(chosen, used):
    acc = []
    for t, pick in enumerate(chosen):
        acc.append(float(np.mean(pick == used[:, t])))
    return float(np.mean(acc))


def window_purity(order, labelled_mask, regime, size=24):
    scores = []
    for node in range(len(regime)):
        members = labelled_window(order[node], labelled_mask, size)
        if len(members) == 0:
            continue
        scores.append(float(np.mean(regime[members] == regime[node])))
    return float(np.mean(scores))


def run_one(seed, scenario):
    rng = np.random.default_rng(seed)
    adj, partitions = make_graph(rng, n_rel=2)
    x, ys, used, true_means, regime, _field = make_tasks(rng, adj, partitions, scenario)
    train_idx, val_idx, test_idx = split_indices(len(x), rng)
    order, _dist = graph_knn_order(adj)
    labelled_mask = np.zeros(len(x), dtype=bool)
    labelled_mask[np.concatenate([train_idx, val_idx])] = True

    union_mean = neighbor_mean(adj, x)
    union_design = design_union(x, union_mean)
    shared_pred = fit_task_ridges(union_design, ys, train_idx, val_idx)
    mmoe_pred = fit_mmoe(union_design, ys, train_idx, val_idx, seed + 17)

    recovered_labels = recover_partitions(adj, N_COMM, seed + 3, 2)
    recovered_labels, aris = align_modules(recovered_labels, partitions)
    recovered = [neighbor_mean(module_mask(adj, labels), x) for labels in recovered_labels]
    true_modules = [true_means["A"], true_means["B"]]

    multi_design = design_modules(x, recovered)
    multi_pred = fit_task_ridges(multi_design, ys, train_idx, val_idx)
    mmoe_mod_pred = fit_mmoe(multi_design, ys, train_idx, val_idx, seed + 29)

    cmi_pred, chosen, cmi_scores = fit_cmi_task_split(
        x, ys, recovered, train_idx, val_idx, rng
    )
    local_multi_pred, local_multi_cfg = fit_local_heads(
        order, ys, [multi_design, multi_design], train_idx, val_idx
    )
    local_cmi_pred, local_pick, local_scores, local_cmi_cfg = fit_local_cmi_heads(
        order, x, ys, recovered, train_idx, val_idx
    )
    local_cmi_true_pred, local_pick_true, _, _ = fit_local_cmi_heads(
        order, x, ys, true_modules, train_idx, val_idx
    )
    oracle_pred = fit_oracle(x, ys, true_means, used, train_idx, val_idx)

    row = {
        "seed": int(seed),
        "scenario": scenario,
        "mean_degree": float(adj.sum() / adj.shape[0]),
        "ari_mean": float(np.mean(aris)),
        "window_purity": window_purity(order, labelled_mask, regime, 24),
        "shared_mse": mean_task_mse(ys, shared_pred, test_idx),
        "mmoe_mse": mean_task_mse(ys, mmoe_pred, test_idx),
        "multi_module_mse": mean_task_mse(ys, multi_pred, test_idx),
        "mmoe_modules_mse": mean_task_mse(ys, mmoe_mod_pred, test_idx),
        "cmi_task_mse": mean_task_mse(ys, cmi_pred, test_idx),
        "local_multi_mse": mean_task_mse(ys, local_multi_pred, test_idx),
        "local_cmi_mse": mean_task_mse(ys, local_cmi_pred, test_idx),
        "local_cmi_true_mse": mean_task_mse(ys, local_cmi_true_pred, test_idx),
        "oracle_mse": mean_task_mse(ys, oracle_pred, test_idx),
        "local_cmi_acc": local_choice_accuracy(local_pick, used),
        "local_cmi_true_acc": local_choice_accuracy(local_pick_true, used),
        "cmi_scores": cmi_scores,
        "chosen": chosen,
        "local_multi_cfg": local_multi_cfg,
        "local_cmi_cfg": local_cmi_cfg,
        "aris": [float(v) for v in aris],
    }
    return row


def mean_sd(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def paired(a, b):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(diff) < 2 or np.allclose(diff, diff[0]):
        t_stat = float("nan")
        p_value = float("nan")
    else:
        t_stat, p_value = stats.ttest_rel(a, b)
        t_stat = float(t_stat)
        p_value = float(p_value)
    return {"mean_diff": float(diff.mean()), "t": t_stat, "p": p_value}


def summarize(rows, keys):
    out = {}
    for key in keys:
        mu, sd = mean_sd([row[key] for row in rows])
        out[key] = {"mean": mu, "sd": sd}
    return out


def fmt(block, key):
    item = block[key]
    return f"{item['mean']:.3f} ± {item['sd']:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS[: args.seeds]

    started = time.time()
    rows = []
    for scenario in SCENARIOS:
        for seed in seeds:
            print(f"run scenario={scenario} seed={seed}", flush=True)
            rows.append(run_one(seed, scenario))
    elapsed = time.time() - started

    metric_keys = [
        "mean_degree",
        "ari_mean",
        "window_purity",
        "shared_mse",
        "mmoe_mse",
        "multi_module_mse",
        "mmoe_modules_mse",
        "cmi_task_mse",
        "local_multi_mse",
        "local_cmi_mse",
        "local_cmi_true_mse",
        "oracle_mse",
        "local_cmi_acc",
        "local_cmi_true_acc",
    ]
    by_scenario = {}
    paired_by_scenario = {}
    for scenario in SCENARIOS:
        block_rows = [row for row in rows if row["scenario"] == scenario]
        by_scenario[scenario] = summarize(block_rows, metric_keys)
        paired_by_scenario[scenario] = {
            "local_cmi_minus_shared": paired(
                [row["local_cmi_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "local_cmi_minus_mmoe": paired(
                [row["local_cmi_mse"] for row in block_rows],
                [row["mmoe_mse"] for row in block_rows],
            ),
            "local_cmi_minus_multi": paired(
                [row["local_cmi_mse"] for row in block_rows],
                [row["multi_module_mse"] for row in block_rows],
            ),
            "local_cmi_minus_local_multi": paired(
                [row["local_cmi_mse"] for row in block_rows],
                [row["local_multi_mse"] for row in block_rows],
            ),
            "local_multi_minus_shared": paired(
                [row["local_multi_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "local_multi_minus_mmoe": paired(
                [row["local_multi_mse"] for row in block_rows],
                [row["mmoe_mse"] for row in block_rows],
            ),
            "local_multi_minus_multi": paired(
                [row["local_multi_mse"] for row in block_rows],
                [row["multi_module_mse"] for row in block_rows],
            ),
            "multi_minus_shared": paired(
                [row["multi_module_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "multi_minus_mmoe": paired(
                [row["multi_module_mse"] for row in block_rows],
                [row["mmoe_mse"] for row in block_rows],
            ),
            "cmi_task_minus_multi": paired(
                [row["cmi_task_mse"] for row in block_rows],
                [row["multi_module_mse"] for row in block_rows],
            ),
            "mmoe_minus_shared": paired(
                [row["mmoe_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "mmoe_modules_minus_multi": paired(
                [row["mmoe_modules_mse"] for row in block_rows],
                [row["multi_module_mse"] for row in block_rows],
            ),
            "local_cmi_minus_oracle": paired(
                [row["local_cmi_mse"] for row in block_rows],
                [row["oracle_mse"] for row in block_rows],
            ),
            "local_multi_minus_oracle": paired(
                [row["local_multi_mse"] for row in block_rows],
                [row["oracle_mse"] for row in block_rows],
            ),
            "local_cmi_true_minus_local_cmi": paired(
                [row["local_cmi_true_mse"] for row in block_rows],
                [row["local_cmi_mse"] for row in block_rows],
            ),
        }

    aggregate = {
        "seeds": list(seeds),
        "seconds": elapsed,
        "by_scenario": by_scenario,
        "paired_by_scenario": paired_by_scenario,
    }
    (args.out / "runs.json").write_text(json.dumps(rows, indent=2))
    (args.out / "aggregate.json").write_text(json.dumps(aggregate, indent=2))

    lines = [
        "# Idea 26 retest results",
        "",
        f"seeds: {list(seeds)}",
        f"seconds: {elapsed:.1f}",
        "",
    ]
    for scenario in SCENARIOS:
        block = by_scenario[scenario]
        pair = paired_by_scenario[scenario]
        lines.append(f"## {scenario}")
        for key in metric_keys:
            lines.append(f"- {key}: {fmt(block, key)}")
        for name, item in pair.items():
            lines.append(
                f"- {name}: diff {item['mean_diff']:.4f}, t {item['t']:.2f}, p {item['p']:.4f}"
            )
        lines.append("")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"elapsed {elapsed:.1f}s")


if __name__ == "__main__":
    main()
