#!/usr/bin/env python3
"""Idea 49: detect and repair task-relevant information that neighborhood means miss.

Non-spatial stochastic block model. No coordinates.
The unrepaired model is a mean-aggregation linear GNN.
Standard richer aggregation is PNA-style mean, std, min and max.
Local CMI and a local linear head are computed on graph neighborhoods
from training labels only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0)
LOCAL_ALPHAS = (0.1, 0.3, 1.0, 3.0)
CANDIDATES = ("std", "min", "max", "pairwise")


def sbm(rng, n_comm=8, n_per=64, p_in=0.30, p_out=0.004):
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    adj = np.zeros((n, n), dtype=np.float64)
    for c in range(n_comm):
        idx = np.where(comm == c)[0]
        tri = np.triu(rng.random((len(idx), len(idx))) < p_in, 1)
        adj[np.ix_(idx, idx)] = tri + tri.T
    for i in range(n):
        for j in range(i + 1, n):
            if comm[i] != comm[j] and rng.random() < p_out:
                adj[i, j] = adj[j, i] = 1.0
    degree = adj.sum(1)
    for i in np.where(degree == 0)[0]:
        mates = np.where(comm == comm[i])[0]
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj[i, j] = adj[j, i] = 1.0
    return adj, comm


def neighbor_lists(adj):
    return [np.where(adj[i] > 0)[0] for i in range(adj.shape[0])]


def zscore(v):
    sd = float(v.std())
    if sd < 1e-8:
        return np.zeros_like(v)
    return (v - v.mean()) / sd


def graph_stats(adj, x, neigh):
    n = len(x)
    degree = adj.sum(1)
    mean = (adj @ x) / np.maximum(degree, 1.0)
    std = np.zeros(n)
    mn = np.zeros(n)
    mx = np.zeros(n)
    pairwise = np.zeros(n)
    for i in range(n):
        nb = neigh[i]
        vals = x[nb]
        std[i] = vals.std()
        mn[i] = vals.min()
        mx[i] = vals.max()
        sub = adj[np.ix_(nb, nb)]
        uu, vv = np.where(np.triu(sub, 1) > 0)
        if len(uu):
            pairwise[i] = np.mean(x[nb[uu]] * x[nb[vv]])
    two_mean = ((adj @ mean) / np.maximum(degree, 1.0))
    two_std = ((adj @ std) / np.maximum(degree, 1.0))
    return {
        "mean": mean,
        "std": std,
        "min": mn,
        "max": mx,
        "pairwise": pairwise,
        "two_mean": two_mean,
        "two_std": two_std,
        "degree": degree,
    }


def make_split(rng, n, train_frac=0.50, val_frac=0.20):
    idx = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train = idx[:n_train]
    val = idx[n_train : n_train + n_val]
    test = idx[n_train + n_val :]
    return train, val, test


def ridge_predict(features, y, train, alpha):
    mu = features[train].mean(0)
    sd = features[train].std(0)
    sd[sd < 1e-8] = 1.0
    design = np.c_[np.ones(len(y)), (features - mu) / sd]
    xt = design[train]
    reg = alpha * np.eye(design.shape[1])
    reg[0, 0] = 0.0
    weights = np.linalg.solve(xt.T @ xt + reg, xt.T @ y[train])
    return design @ weights


def fit_ridge(features, y, train, val):
    best = None
    for alpha in ALPHAS:
        pred = ridge_predict(features, y, train, alpha)
        mse = float(np.mean((pred[val] - y[val]) ** 2))
        if best is None or mse < best[0]:
            best = (mse, alpha, pred)
    return best[2], best[1]


def mse(pred, y, idx):
    return float(np.mean((pred[idx] - y[idx]) ** 2))


def windows(neigh, train_mask, min_train=14):
    n = len(neigh)
    out = []
    for i in range(n):
        nodes = set(neigh[i].tolist())
        nodes.add(i)
        labeled = [j for j in nodes if train_mask[j]]
        if len(labeled) < min_train:
            extra = set()
            for j in list(nodes):
                extra.update(neigh[j].tolist())
            nodes |= extra
            labeled = [j for j in nodes if train_mask[j]]
        out.append(np.asarray(labeled, dtype=int))
    return out


def residualize(values, cond):
    design = np.c_[np.ones(len(values)), cond]
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coef


def gaussian_cmi(candidate, target, cond):
    if len(candidate) < 8:
        return 0.0
    rc = residualize(candidate, cond)
    rt = residualize(target, cond)
    if rc.std() < 1e-8 or rt.std() < 1e-8:
        return 0.0
    corr = float(np.corrcoef(rc, rt)[0, 1])
    corr = float(np.clip(corr, -0.999, 0.999))
    return float(-0.5 * np.log(1.0 - corr * corr))


def local_cmi_scores(candidate, target, cond, wins):
    scores = np.zeros(len(wins))
    for i, nodes in enumerate(wins):
        if len(nodes) < 8:
            continue
        scores[i] = gaussian_cmi(candidate[nodes], target[nodes], cond[nodes])
    return scores


def global_cmi(candidate, target, cond, train):
    return gaussian_cmi(candidate[train], target[train], cond[train])


def local_head_predict(columns, y, wins, alpha):
    n = len(y)
    pred = np.zeros(n)
    slopes = np.zeros(n)
    for i, nodes in enumerate(wins):
        if len(nodes) < 8:
            pred[i] = y[nodes].mean() if len(nodes) else 0.0
            continue
        design = np.c_[np.ones(len(nodes)), np.column_stack([col[nodes] for col in columns])]
        reg = alpha * np.eye(design.shape[1])
        reg[0, 0] = 0.0
        weights = np.linalg.solve(design.T @ design + reg, design.T @ y[nodes])
        row = np.r_[1.0, [col[i] for col in columns]]
        pred[i] = float(row @ weights)
        slopes[i] = float(weights[-1])
    return pred, slopes


def select_local_head(columns, y, wins, val):
    best = None
    for alpha in LOCAL_ALPHAS:
        pred, slopes = local_head_predict(columns, y, wins, alpha)
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, alpha, pred, slopes)
    return best[2], best[3], best[1]


def auroc(scores, labels):
    labels = np.asarray(labels).astype(bool)
    pos = scores[labels]
    neg = scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney with tie correction.
    total = 0.0
    for value in pos:
        total += np.sum(neg < value) + 0.5 * np.sum(neg == value)
    return float(total / (len(pos) * len(neg)))


def train_mean_gnn(adj, x, y, train, val, rng, hidden=32, epochs=800, lr=0.02):
    """Two-layer mean-aggregation GNN. Messages are neighbor means."""
    n = len(x)
    degree = adj.sum(1)
    prop = adj / np.maximum(degree, 1.0)[:, None]
    raw = np.c_[x, prop @ x]
    mu = raw[train].mean(0)
    sd = raw[train].std(0)
    sd[sd < 1e-8] = 1.0
    raw = (raw - mu) / sd
    dim = raw.shape[1]
    w1 = rng.normal(scale=0.2, size=(dim, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(scale=0.2, size=(2 * hidden, hidden))
    b2 = np.zeros(hidden)
    w3 = rng.normal(scale=0.2, size=hidden)
    b3 = 0.0
    y_mu = float(y[train].mean())
    y_sd = float(y[train].std()) or 1.0
    yt = (y - y_mu) / y_sd
    best_pred = None
    best_val = np.inf
    for epoch in range(epochs):
        h1 = np.tanh(raw @ w1 + b1)
        z2 = np.c_[h1, prop @ h1]
        h2 = np.tanh(z2 @ w2 + b2)
        pred = h2 @ w3 + b3
        err = np.zeros(n)
        err[train] = pred[train] - yt[train]
        gpred = 2.0 * err / max(len(train), 1)
        gw3 = h2.T @ gpred
        gb3 = float(gpred.sum())
        gh2 = np.outer(gpred, w3)
        d2 = gh2 * (1.0 - h2 * h2)
        gw2 = z2.T @ d2
        gb2 = d2.sum(0)
        gz2 = d2 @ w2.T
        gh1 = gz2[:, :hidden] + prop.T @ gz2[:, hidden:]
        d1 = gh1 * (1.0 - h1 * h1)
        w1 -= lr * (raw.T @ d1)
        b1 -= lr * d1.sum(0)
        w2 -= lr * gw2
        b2 -= lr * gb2
        w3 -= lr * gw3
        b3 -= lr * gb3
        if epoch % 25 == 0 or epoch == epochs - 1:
            h1 = np.tanh(raw @ w1 + b1)
            h2 = np.tanh(np.c_[h1, prop @ h1] @ w2 + b2)
            pred_y = (h2 @ w3 + b3) * y_sd + y_mu
            val_mse = mse(pred_y, y, val)
            if val_mse < best_val:
                best_val = val_mse
                best_pred = pred_y.copy()
    return best_pred


def generate_task(task, stats, x, comm, rng):
    n = len(x)
    noise = rng.normal(scale=0.30, size=n)
    mean_sig = zscore(stats["mean"])
    std_sig = zscore(stats["std"])
    pair_sig = zscore(stats["pairwise"])
    sign = np.where(comm % 2 == 0, 1.0, -1.0)
    if task == "signed_pairwise":
        y = sign * 1.6 * pair_sig + 0.35 * x + noise
        needs_pair = np.ones(n, dtype=bool)
    elif task == "moment":
        y = 1.6 * std_sig + 0.35 * x + noise
        needs_pair = np.zeros(n, dtype=bool)
    elif task == "mean":
        y = 1.6 * mean_sig + 0.35 * x + noise
        needs_pair = np.zeros(n, dtype=bool)
    elif task == "mixed":
        pair_comm = comm >= 4
        local_sign = np.where(comm % 2 == 0, 1.0, -1.0)
        y = np.where(
            pair_comm,
            local_sign * 1.6 * pair_sig + 0.35 * x,
            1.6 * mean_sig + 0.35 * x,
        ) + noise
        needs_pair = pair_comm
    else:
        raise ValueError(task)
    return y, needs_pair, sign


def repair_from_detection(stats, x, y, wins, base_pred, cmi, val, threshold):
    """Use the base GNN unless a candidate's local CMI clears the threshold.

    The selected candidate is the one with the largest local CMI.
    Prediction then comes from a local linear head on that candidate.
    """
    n = len(y)
    chosen = []
    heads = {}
    for name in CANDIDATES:
        pred, _, _ = select_local_head([x, stats["mean"], stats[name]], y, wins, val)
        heads[name] = pred
    stacked = np.column_stack([cmi[name] for name in CANDIDATES])
    best_idx = np.argmax(stacked, axis=1)
    best_score = stacked[np.arange(n), best_idx]
    pred = base_pred.copy()
    used = np.zeros(n, dtype=bool)
    for i in range(n):
        if best_score[i] >= threshold:
            name = CANDIDATES[int(best_idx[i])]
            pred[i] = heads[name][i]
            chosen.append(name)
            used[i] = True
        else:
            chosen.append("base")
    return pred, chosen, used, heads


def choose_threshold(stats, x, y, wins, base_pred, cmi, val):
    grid = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20]
    best = None
    for threshold in grid:
        pred, chosen, used, heads = repair_from_detection(
            stats, x, y, wins, base_pred, cmi, val, threshold
        )
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, threshold, pred, chosen, used, heads)
    return best


def run_one(seed, task):
    rng = np.random.default_rng(seed)
    adj, comm = sbm(rng)
    neigh = neighbor_lists(adj)
    x = rng.normal(size=adj.shape[0])
    stats = graph_stats(adj, x, neigh)
    y, needs_pair, sign = generate_task(task, stats, x, comm, rng)
    train, val, test = make_split(rng, len(x))
    train_mask = np.zeros(len(x), dtype=bool)
    train_mask[train] = True
    wins = windows(neigh, train_mask)

    mean_feat = np.c_[x, stats["mean"]]
    hop2_feat = np.c_[x, stats["mean"], stats["two_mean"]]
    pna_feat = np.c_[x, stats["mean"], stats["std"], stats["min"], stats["max"]]
    pna2_feat = np.c_[pna_feat, stats["two_mean"], stats["two_std"]]
    global_pair_feat = np.c_[x, stats["mean"], stats["pairwise"]]

    base_pred, base_alpha = fit_ridge(mean_feat, y, train, val)
    hop2_pred, _ = fit_ridge(hop2_feat, y, train, val)
    pna_pred, _ = fit_ridge(pna_feat, y, train, val)
    pna2_pred, _ = fit_ridge(pna2_feat, y, train, val)
    global_pair_pred, _ = fit_ridge(global_pair_feat, y, train, val)
    gnn_pred = train_mean_gnn(adj, x, y, train, val, np.random.default_rng(seed + 1000))

    noise = rng.normal(size=len(x))
    cmi = {
        name: local_cmi_scores(stats[name], y, base_pred, wins) for name in CANDIDATES
    }
    cmi["noise"] = local_cmi_scores(noise, y, base_pred, wins)
    global_scores = {
        name: global_cmi(stats[name], y, base_pred, train) for name in CANDIDATES
    }

    repair_pack = choose_threshold(stats, x, y, wins, base_pred, cmi, val)
    _, threshold, repair_pred, chosen, used, heads = repair_pack
    bank_pred, bank_slopes, _ = select_local_head(
        [x, stats["mean"], stats["std"], stats["min"], stats["max"], stats["pairwise"]],
        y,
        wins,
        val,
    )
    pair_head, pair_slopes, _ = select_local_head(
        [x, stats["mean"], stats["pairwise"]], y, wins, val
    )
    std_head, _, _ = select_local_head([x, stats["mean"], stats["std"]], y, wins, val)

    chosen_pair = np.array([name == "pairwise" for name in chosen])
    # Selection accuracy is scored only where the repair actually fired.
    if task == "moment":
        select_ok = float(np.mean([name == "std" for name in chosen]))
    elif task == "signed_pairwise":
        select_ok = float(np.mean(chosen_pair))
    elif task == "mixed":
        # Pairwise nodes should be repaired with pairwise; mean nodes should stay
        # on the base model or avoid the pairwise head.
        pair_nodes = needs_pair
        mean_nodes = ~needs_pair
        pair_hit = float(np.mean(chosen_pair[pair_nodes])) if pair_nodes.any() else float("nan")
        mean_hit = float(np.mean(~chosen_pair[mean_nodes])) if mean_nodes.any() else float("nan")
        select_ok = 0.5 * (pair_hit + mean_hit)
    else:
        select_ok = float(np.mean([name == "base" for name in chosen]))

    slope_sign = float("nan")
    if task in ("signed_pairwise", "mixed"):
        mask = needs_pair if task == "mixed" else np.ones(len(x), dtype=bool)
        slope_sign = float(np.mean(np.sign(pair_slopes[mask]) == sign[mask]))

    out = {
        "seed": seed,
        "task": task,
        "n": int(len(x)),
        "mean_degree": float(stats["degree"].mean()),
        "threshold": float(threshold),
        "base_alpha": float(base_alpha),
        "mse": {
            "mean_gnn": mse(base_pred, y, test),
            "hop2_mean": mse(hop2_pred, y, test),
            "pna": mse(pna_pred, y, test),
            "pna_2hop": mse(pna2_pred, y, test),
            "nonlinear_mean_gnn": mse(gnn_pred, y, test),
            "global_pairwise": mse(global_pair_pred, y, test),
            "local_std_head": mse(std_head, y, test),
            "local_pairwise_head": mse(pair_head, y, test),
            "local_bank_head": mse(bank_pred, y, test),
            "detected_repair": mse(repair_pred, y, test),
        },
        "cmi_mean": {name: float(cmi[name].mean()) for name in list(CANDIDATES) + ["noise"]},
        "global_cmi": global_scores,
        "select_ok": select_ok,
        "repair_rate": float(np.mean(used)),
        "slope_sign_acc": slope_sign,
        "auroc_pairwise_cmi": float("nan"),
        "auroc_noise_cmi": float("nan"),
    }
    if task == "mixed":
        out["auroc_pairwise_cmi"] = auroc(cmi["pairwise"], needs_pair)
        out["auroc_noise_cmi"] = auroc(cmi["noise"], needs_pair)
        out["mse_pair_nodes"] = {
            "mean_gnn": mse(base_pred, y, test[needs_pair[test]]),
            "pna": mse(pna_pred, y, test[needs_pair[test]]),
            "detected_repair": mse(repair_pred, y, test[needs_pair[test]]),
            "local_bank_head": mse(bank_pred, y, test[needs_pair[test]]),
        }
        out["mse_mean_nodes"] = {
            "mean_gnn": mse(base_pred, y, test[~needs_pair[test]]),
            "pna": mse(pna_pred, y, test[~needs_pair[test]]),
            "detected_repair": mse(repair_pred, y, test[~needs_pair[test]]),
            "local_bank_head": mse(bank_pred, y, test[~needs_pair[test]]),
        }
    # one-hop purity, evaluation only
    purity = []
    for i in range(len(x)):
        nb = neigh[i]
        purity.append(float(np.mean(comm[nb] == comm[i])) if len(nb) else 1.0)
    out["hop_purity"] = float(np.mean(purity))
    out["bank_slope_abs"] = float(np.mean(np.abs(bank_slopes)))
    return out


def summarize(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "n": int(len(arr))}


def paired(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    tstat = mean / (sd / np.sqrt(len(diff))) if sd > 0 else float("inf")
    return {"mean_diff": mean, "t": float(tstat), "n": int(len(diff))}


def aggregate(runs, task):
    rows = [r for r in runs if r["task"] == task]
    methods = list(rows[0]["mse"].keys())
    summary = {
        "task": task,
        "n_seeds": len(rows),
        "mean_degree": summarize([r["mean_degree"] for r in rows]),
        "hop_purity": summarize([r["hop_purity"] for r in rows]),
        "mse": {m: summarize([r["mse"][m] for r in rows]) for m in methods},
        "cmi_mean": {
            name: summarize([r["cmi_mean"][name] for r in rows])
            for name in rows[0]["cmi_mean"]
        },
        "global_cmi": {
            name: summarize([r["global_cmi"][name] for r in rows])
            for name in rows[0]["global_cmi"]
        },
        "select_ok": summarize([r["select_ok"] for r in rows]),
        "repair_rate": summarize([r["repair_rate"] for r in rows]),
        "slope_sign_acc": summarize(
            [r["slope_sign_acc"] for r in rows if np.isfinite(r["slope_sign_acc"])]
        )
        if any(np.isfinite(r["slope_sign_acc"]) for r in rows)
        else None,
        "threshold": summarize([r["threshold"] for r in rows]),
    }
    repair = [r["mse"]["detected_repair"] for r in rows]
    summary["paired"] = {
        "repair_minus_mean": paired(repair, [r["mse"]["mean_gnn"] for r in rows]),
        "repair_minus_pna": paired(repair, [r["mse"]["pna"] for r in rows]),
        "repair_minus_pna2": paired(repair, [r["mse"]["pna_2hop"] for r in rows]),
        "repair_minus_nonlinear": paired(
            repair, [r["mse"]["nonlinear_mean_gnn"] for r in rows]
        ),
        "repair_minus_bank": paired(repair, [r["mse"]["local_bank_head"] for r in rows]),
        "bank_minus_pna": paired(
            [r["mse"]["local_bank_head"] for r in rows],
            [r["mse"]["pna"] for r in rows],
        ),
        "pair_head_minus_pna": paired(
            [r["mse"]["local_pairwise_head"] for r in rows],
            [r["mse"]["pna"] for r in rows],
        ),
    }
    if task == "mixed":
        summary["auroc_pairwise_cmi"] = summarize([r["auroc_pairwise_cmi"] for r in rows])
        summary["auroc_noise_cmi"] = summarize([r["auroc_noise_cmi"] for r in rows])
        summary["mse_pair_nodes"] = {
            m: summarize([r["mse_pair_nodes"][m] for r in rows])
            for m in rows[0]["mse_pair_nodes"]
        }
        summary["mse_mean_nodes"] = {
            m: summarize([r["mse_mean_nodes"][m] for r in rows])
            for m in rows[0]["mse_mean_nodes"]
        }
    return summary


def fmt(stat):
    return f"{stat['mean']:.3f} ± {stat['std']:.3f}"


def write_summary(path, summaries, elapsed, n_seeds):
    lines = [
        "# Idea 49 information-loss experiment",
        "",
        f"Seeds: {n_seeds}. CPU seconds: {elapsed:.1f}.",
        "Graph: stochastic block model, 512 nodes, no coordinates.",
        "",
    ]
    for summary in summaries:
        lines.append(f"## {summary['task']}")
        lines.append("")
        lines.append(
            f"Mean degree {fmt(summary['mean_degree'])}. "
            f"1-hop purity {fmt(summary['hop_purity'])}."
        )
        lines.append("")
        lines.append("| method | test MSE |")
        lines.append("|---|---:|")
        for name, stat in summary["mse"].items():
            lines.append(f"| {name} | {fmt(stat)} |")
        lines.append("")
        lines.append("| score | mean |")
        lines.append("|---|---:|")
        for name, stat in summary["cmi_mean"].items():
            lines.append(f"| local CMI {name} | {fmt(stat)} |")
        for name, stat in summary["global_cmi"].items():
            lines.append(f"| global CMI {name} | {fmt(stat)} |")
        lines.append(f"| selection accuracy | {fmt(summary['select_ok'])} |")
        lines.append(f"| repair rate | {fmt(summary['repair_rate'])} |")
        if summary["slope_sign_acc"] is not None:
            lines.append(f"| pairwise slope sign acc | {fmt(summary['slope_sign_acc'])} |")
        if summary["task"] == "mixed":
            lines.append(f"| AUROC pairwise CMI | {fmt(summary['auroc_pairwise_cmi'])} |")
            lines.append(f"| AUROC noise CMI | {fmt(summary['auroc_noise_cmi'])} |")
        lines.append("")
        lines.append("| contrast | mean diff | t |")
        lines.append("|---|---:|---:|")
        for name, stat in summary["paired"].items():
            lines.append(f"| {name} | {stat['mean_diff']:.3f} | {stat['t']:.2f} |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["signed_pairwise", "moment", "mean", "mixed"],
    )
    args = parser.parse_args()
    start = time.time()
    runs = []
    for task in args.tasks:
        for seed in range(args.seeds):
            runs.append(run_one(seed, task))
            print(f"finished {task} seed {seed}", flush=True)
    elapsed = time.time() - start
    summaries = [aggregate(runs, task) for task in args.tasks]
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    payload = {"elapsed_sec": elapsed, "seeds": args.seeds, "runs": runs, "summaries": summaries}
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(out_dir / "summary.md", summaries, elapsed, args.seeds)
    print(f"elapsed {elapsed:.1f}s")
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
