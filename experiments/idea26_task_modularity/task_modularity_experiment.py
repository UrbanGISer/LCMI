#!/usr/bin/env python3
"""Idea 26: task-induced graph modularity through conditional information.

Non-spatial overlapping planted partitions. Two latent relations are mixed
into one observed graph. Shared tasks reuse one relation, independent tasks
use different relations, and the partial setting mixes a shared module with
a task-specific module. Models never see coordinates.

The claim under test: a task-conditioned modularity split, or a local
conditional-information split, predicts better than one shared graph model
and a standard mixture-of-experts.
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
N_COMM = 8
N_PER = 48
NOISE = 0.45
SCENARIOS = ("shared", "independent", "partial")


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


def ridge_pred(x, weights):
    x1 = np.column_stack([np.ones(x.shape[0]), x])
    return x1 @ weights


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def split_indices(n, rng, train_frac=0.50, val_frac=0.20):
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
    # Multiple residual channels: CMI from residual R^2.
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
    null = []
    for _ in range(n_perm):
        null.append(gaussian_cmi(rng.permutation(resid_y), resid_g))
    return float(np.quantile(null, 0.95))


def hop_window(adj, node, max_hop=2, cap=36):
    seen = {int(node)}
    frontier = [int(node)]
    ordered = [int(node)]
    for _ in range(max_hop):
        nxt = []
        for src in frontier:
            for dst in np.where(adj[src] > 0)[0]:
                dst = int(dst)
                if dst not in seen:
                    seen.add(dst)
                    nxt.append(dst)
                    ordered.append(dst)
        frontier = nxt
        if len(ordered) >= cap:
            break
    return ordered[:cap]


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


def within_density(adj, labels):
    same = labels[:, None] == labels[None, :]
    np.fill_diagonal(same, False)
    denom = max(float(same.sum()), 1.0)
    return float(adj[same].sum() / denom)


def peel_partition(adj, first, k, seed):
    residual = adj.copy()
    residual[first[:, None] == first[None, :]] = 0.0
    second = spectral_labels(residual, k, seed)
    return second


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


def refine_labels(adj, labels, k, iters=8):
    labels = labels.copy()
    for _ in range(iters):
        scores = np.zeros((len(labels), k))
        for community in range(k):
            scores[:, community] = adj[:, labels == community].sum(1)
        labels = scores.argmax(1)
    return labels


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


def task_targets(scenario):
    if scenario == "shared":
        return ("A", "A", "A")
    if scenario == "independent":
        return ("A", "B")
    if scenario == "partial":
        return ("A", "B", "AB")
    raise ValueError(scenario)


def n_relations(scenario):
    return 2


def make_tasks(rng, adj, partitions, scenario):
    n = adj.shape[0]
    x = rng.normal(size=(n, 6))
    means = {
        name: neighbor_mean(module_mask(adj, labels), x)
        for name, labels in zip(("A", "B", "C"), partitions)
    }
    targets = task_targets(scenario)
    ys = []
    channels = ((0, 1), (2, 3), (4, 5))
    for target, (j_mod, j_self) in zip(targets, channels):
        if target == "AB":
            signal = 1.05 * means["A"][:, j_mod] + 1.05 * means["B"][:, j_mod]
        else:
            signal = 1.45 * means[target][:, j_mod]
        y = signal + 0.30 * x[:, j_self] + rng.normal(scale=NOISE, size=n)
        ys.append(y)
    return x, np.column_stack(ys), targets, means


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
    """Standard multi-gate mixture of linear experts on a shared graph design."""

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
        experts = self.expert_preds(x)
        gates = self.gate_weights(x, task)
        return np.sum(experts * gates, axis=1)

    def fit(self, x, ys, train_idx, val_idx, epochs=12, alpha=1.0):
        """EM for a linear multi-gate mixture of experts.

        Experts are shared across tasks. Each task has its own gate.
        Weighted ridge is the M-step; responsibilities come from gate
        probability times a Gaussian residual likelihood.
        """
        x_train = x[train_idx]
        n_experts = len(self.experts)
        n_tasks = ys.shape[1]
        for k in range(n_experts):
            task = k % n_tasks
            self.experts[k] = ridge_fit(x_train, ys[train_idx, task], alpha)[:, None]
        # Start each task gate on the expert initialized for that task.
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
                # Gate M-step: ridge from features to log responsibilities.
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
    for t in range(ys.shape[1]):
        task_scores = []
        keep = []
        for module in modules:
            cmi = leftover_cmi(x, ys[:, t], module, train_idx, val_idx)
            cut = permutation_threshold(x, ys[:, t], module, train_idx, val_idx, rng)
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


def local_module_cmi(adj, x, y, module, labelled, min_n=12):
    labelled_set = set(int(i) for i in labelled)
    scores = np.zeros(adj.shape[0])
    for node in range(adj.shape[0]):
        members = [j for j in hop_window(adj, node) if j in labelled_set]
        if len(members) < min_n or x.shape[1] + module.shape[1] + 2 >= len(members):
            scores[node] = 0.0
            continue
        members = np.asarray(members, dtype=int)
        try:
            y_w = ridge_fit(x[members], y[members], 3.0)
            g_w = ridge_fit(x[members], module[members], 3.0)
        except np.linalg.LinAlgError:
            scores[node] = 0.0
            continue
        resid_y = y[members] - ridge_pred(x[members], y_w)
        resid_g = module[members] - ridge_pred(x[members], g_w)
        scores[node] = gaussian_cmi(resid_y, resid_g)
    return scores


def fit_cmi_local_split(adj, x, ys, modules, train_idx, val_idx):
    labelled = np.concatenate([train_idx, val_idx])
    preds = []
    local_scores = []
    for t in range(ys.shape[1]):
        scores = [local_module_cmi(adj, x, ys[:, t], module, labelled) for module in modules]
        stacked = np.column_stack(scores)
        weights = stacked / np.maximum(stacked.sum(1, keepdims=True), 1e-8)
        mixed = np.zeros_like(modules[0])
        for k, module in enumerate(modules):
            mixed = mixed + weights[:, k:k + 1] * module
        design = np.column_stack([x, mixed])
        pred, _ = fit_ridge_selected(design, ys[:, t], train_idx, val_idx)
        preds.append(pred)
        local_scores.append(stacked)
    return np.column_stack(preds), local_scores


def oracle_designs(x, means, targets):
    designs = []
    for target in targets:
        if target == "AB":
            designs.append(design_modules(x, [means["A"], means["B"]]))
        else:
            designs.append(design_modules(x, [means[target]]))
    return designs


def fit_oracle(x, ys, means, targets, train_idx, val_idx):
    preds = []
    designs = oracle_designs(x, means, targets)
    for t, design in enumerate(designs):
        pred, _ = fit_ridge_selected(design, ys[:, t], train_idx, val_idx)
        preds.append(pred)
    return np.column_stack(preds)


def module_choice_accuracy(chosen, targets, names):
    correct = []
    for flags, target in zip(chosen, targets):
        selected = {names[k] for k, flag in enumerate(flags) if flag}
        if target == "AB":
            correct.append(selected == {"A", "B"})
        else:
            correct.append(selected == {target})
    return float(np.mean(correct))


def run_one(seed, scenario):
    rng = np.random.default_rng(seed)
    n_rel = n_relations(scenario)
    adj, partitions = make_graph(rng, n_rel=n_rel)
    x, ys, targets, true_means = make_tasks(rng, adj, partitions, scenario)
    train_idx, val_idx, test_idx = split_indices(len(x), rng)
    names = ("A", "B", "C")[:n_rel]

    union_mean = neighbor_mean(adj, x)
    union_design = design_union(x, union_mean)
    shared_pred = fit_task_ridges(union_design, ys, train_idx, val_idx)
    mmoe_pred = fit_mmoe(union_design, ys, train_idx, val_idx, seed + 17)

    recovered_labels = recover_partitions(adj, N_COMM, seed + 3, n_rel)
    recovered_labels, aris = align_modules(recovered_labels, partitions)
    recovered = [neighbor_mean(module_mask(adj, labels), x) for labels in recovered_labels]

    # Unconditional modularity: one recovered partition for every task.
    uncond_candidates = []
    for module in recovered:
        design = design_modules(x, [module])
        pred = fit_task_ridges(design, ys, train_idx, val_idx)
        uncond_candidates.append((mean_task_mse(ys, pred, val_idx), pred))
    uncond_pred = min(uncond_candidates, key=lambda item: item[0])[1]

    multi_design = design_modules(x, recovered)
    multi_pred = fit_task_ridges(multi_design, ys, train_idx, val_idx)

    cmi_pred, chosen, cmi_scores = fit_cmi_task_split(
        x, ys, recovered, train_idx, val_idx, rng
    )
    local_pred, _ = fit_cmi_local_split(adj, x, ys, recovered, train_idx, val_idx)
    oracle_pred = fit_oracle(x, ys, true_means, targets, train_idx, val_idx)
    true_modules = [true_means[name] for name in names]
    cmi_true_pred, chosen_true, _ = fit_cmi_task_split(
        x, ys, true_modules, train_idx, val_idx, rng
    )

    # Single-task union heads equal shared task-specific ridges on the same design.
    # Kept as an explicit check that sharing the union operator is the constraint.
    stl_pred = fit_task_ridges(union_design, ys, train_idx, val_idx)

    row = {
        "seed": seed,
        "scenario": scenario,
        "mean_degree": float(adj.sum() / adj.shape[0]),
        "ari_mean": float(np.mean(aris)),
        "shared_mse": mean_task_mse(ys, shared_pred, test_idx),
        "stl_union_mse": mean_task_mse(ys, stl_pred, test_idx),
        "mmoe_mse": mean_task_mse(ys, mmoe_pred, test_idx),
        "uncond_mod_mse": mean_task_mse(ys, uncond_pred, test_idx),
        "multi_module_mse": mean_task_mse(ys, multi_pred, test_idx),
        "cmi_task_mse": mean_task_mse(ys, cmi_pred, test_idx),
        "cmi_local_mse": mean_task_mse(ys, local_pred, test_idx),
        "cmi_true_mse": mean_task_mse(ys, cmi_true_pred, test_idx),
        "oracle_mse": mean_task_mse(ys, oracle_pred, test_idx),
        "cmi_choice_acc": module_choice_accuracy(chosen, targets, names),
        "cmi_true_choice_acc": module_choice_accuracy(chosen_true, targets, names),
        "cmi_scores": cmi_scores,
        "chosen": chosen,
        "targets": list(targets),
        "aris": [float(v) for v in aris],
        "task_mse": {
            "shared": [mse(ys[test_idx, t], shared_pred[test_idx, t]) for t in range(ys.shape[1])],
            "mmoe": [mse(ys[test_idx, t], mmoe_pred[test_idx, t]) for t in range(ys.shape[1])],
            "cmi_task": [mse(ys[test_idx, t], cmi_pred[test_idx, t]) for t in range(ys.shape[1])],
            "multi_module": [mse(ys[test_idx, t], multi_pred[test_idx, t]) for t in range(ys.shape[1])],
            "oracle": [mse(ys[test_idx, t], oracle_pred[test_idx, t]) for t in range(ys.shape[1])],
        },
    }
    for name, ari in zip(names, aris):
        row[f"ari_{name.lower()}"] = float(ari)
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
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    rows = []
    for scenario in SCENARIOS:
        for seed in range(args.seeds):
            rows.append(run_one(seed, scenario))
    elapsed = time.time() - started

    metric_keys = [
        "mean_degree",
        "ari_mean",
        "shared_mse",
        "stl_union_mse",
        "mmoe_mse",
        "uncond_mod_mse",
        "multi_module_mse",
        "cmi_task_mse",
        "cmi_local_mse",
        "cmi_true_mse",
        "oracle_mse",
        "cmi_choice_acc",
        "cmi_true_choice_acc",
    ]
    by_scenario = {}
    paired_by_scenario = {}
    for scenario in SCENARIOS:
        block_rows = [row for row in rows if row["scenario"] == scenario]
        by_scenario[scenario] = summarize(block_rows, metric_keys)
        paired_by_scenario[scenario] = {
            "cmi_task_minus_shared": paired(
                [row["cmi_task_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "cmi_task_minus_mmoe": paired(
                [row["cmi_task_mse"] for row in block_rows],
                [row["mmoe_mse"] for row in block_rows],
            ),
            "cmi_local_minus_shared": paired(
                [row["cmi_local_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "cmi_local_minus_mmoe": paired(
                [row["cmi_local_mse"] for row in block_rows],
                [row["mmoe_mse"] for row in block_rows],
            ),
            "cmi_task_minus_multi": paired(
                [row["cmi_task_mse"] for row in block_rows],
                [row["multi_module_mse"] for row in block_rows],
            ),
            "cmi_local_minus_multi": paired(
                [row["cmi_local_mse"] for row in block_rows],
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
            "oracle_minus_shared": paired(
                [row["oracle_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "cmi_task_minus_oracle": paired(
                [row["cmi_task_mse"] for row in block_rows],
                [row["oracle_mse"] for row in block_rows],
            ),
            "cmi_true_minus_shared": paired(
                [row["cmi_true_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "cmi_true_minus_mmoe": paired(
                [row["cmi_true_mse"] for row in block_rows],
                [row["mmoe_mse"] for row in block_rows],
            ),
            "cmi_true_minus_oracle": paired(
                [row["cmi_true_mse"] for row in block_rows],
                [row["oracle_mse"] for row in block_rows],
            ),
            "mmoe_minus_shared": paired(
                [row["mmoe_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
            "uncond_minus_shared": paired(
                [row["uncond_mod_mse"] for row in block_rows],
                [row["shared_mse"] for row in block_rows],
            ),
        }

    aggregate = {
        "seeds": args.seeds,
        "seconds": elapsed,
        "by_scenario": by_scenario,
        "paired_by_scenario": paired_by_scenario,
    }
    (args.out / "runs.json").write_text(json.dumps(rows, indent=2))
    (args.out / "aggregate.json").write_text(json.dumps(aggregate, indent=2))

    lines = [
        "# Idea 26 task modularity results",
        "",
        f"seeds: {args.seeds}",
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
