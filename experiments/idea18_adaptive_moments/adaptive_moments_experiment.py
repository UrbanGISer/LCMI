#!/usr/bin/env python3
"""Idea 18: node-adaptive neighborhood moment order.

Non-spatial graphs. No coordinates.

Each node needs a different order of neighborhood statistic:
mean, residual variance, or residual skewness. Fixed mean aggregation
and fixed PNA use one representation for every node. The adaptive
rule uses local CMI on training labels to choose the moment order,
then fits a local linear head. The oracle is given the true order.

This script does not rebuild the pairwise matched-moment tasks from
ideas 31 and 49.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
LOCAL_ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0)
CMI_THRESHOLDS = (0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50, 0.70)
NOISE = 0.30
SIGNAL = 1.6
SELF = 0.35
MIN_TRAIN = 14


def mse(pred, y, idx):
    return float(np.mean((pred[idx] - y[idx]) ** 2))


def _group_mean(values, mask):
    if not np.any(mask):
        return float("nan")
    return float(np.mean(values[mask]))


def paired_t(diff):
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    if sd < 1e-12:
        tstat = 0.0 if abs(mean) < 1e-12 else float(np.sign(mean) * np.inf)
    else:
        tstat = mean / (sd / np.sqrt(n))
    return mean, tstat


def train_zscore(values, train):
    values = np.asarray(values, dtype=np.float64)
    mu = float(values[train].mean())
    sd = float(values[train].std())
    if sd < 1e-8:
        return np.zeros_like(values)
    return (values - mu) / sd


def residualize(values, cond):
    values = np.asarray(values, dtype=np.float64)
    if cond is None or np.size(cond) == 0:
        return values - values.mean()
    cond = np.asarray(cond, dtype=np.float64)
    if cond.ndim == 1:
        cond = cond[:, None]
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


def make_sbm(rng, n_comm=8, n_per=64, p_in=0.32, p_out=0.004):
    n = n_comm * n_per
    comm = np.repeat(np.arange(n_comm), n_per)
    neigh = [[] for _ in range(n)]
    for i in range(n):
        same = comm == comm[i]
        same[i] = False
        probs = np.where(same, p_in, p_out)
        hits = np.flatnonzero(rng.random(n) < probs)
        hits = hits[hits > i]
        for j in hits:
            neigh[i].append(int(j))
            neigh[int(j)].append(i)
    neigh = [np.asarray(sorted(v), dtype=int) for v in neigh]
    return neigh, comm


def make_split(rng, n, train_frac=0.50, val_frac=0.20):
    idx = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train = idx[:n_train]
    val = idx[n_train : n_train + n_val]
    test = idx[n_train + n_val :]
    return train, val, test


def neighborhood_stats(neigh, x):
    n = len(x)
    mean = np.zeros(n)
    std = np.zeros(n)
    skew = np.zeros(n)
    vmin = np.zeros(n)
    vmax = np.zeros(n)
    degree = np.zeros(n)
    for i, nb in enumerate(neigh):
        degree[i] = len(nb)
        if len(nb) == 0:
            mean[i] = x[i]
            vmin[i] = x[i]
            vmax[i] = x[i]
            continue
        vals = x[nb]
        mean[i] = float(vals.mean())
        std[i] = float(vals.std())
        vmin[i] = float(vals.min())
        vmax[i] = float(vals.max())
        if std[i] < 1e-8:
            skew[i] = 0.0
        else:
            z = (vals - mean[i]) / std[i]
            skew[i] = float(np.mean(z ** 3))
    return {
        "mean": mean,
        "std": std,
        "skew": skew,
        "min": vmin,
        "max": vmax,
        "degree": degree,
    }


def windows(neigh, train_mask, min_train=MIN_TRAIN):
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
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, alpha, pred)
    return best[2], best[1]


def local_head_predict(columns, y, wins, alpha):
    n = len(y)
    pred = np.zeros(n)
    for i, nodes in enumerate(wins):
        if len(nodes) < 8:
            pred[i] = float(y[nodes].mean()) if len(nodes) else 0.0
            continue
        design = np.c_[np.ones(len(nodes)), np.column_stack([col[nodes] for col in columns])]
        reg = alpha * np.eye(design.shape[1])
        reg[0, 0] = 0.0
        weights = np.linalg.solve(design.T @ design + reg, design.T @ y[nodes])
        row = np.r_[1.0, [col[i] for col in columns]]
        pred[i] = float(row @ weights)
    return pred


def select_local_head(columns, y, wins, val):
    best = None
    for alpha in LOCAL_ALPHAS:
        pred = local_head_predict(columns, y, wins, alpha)
        score = mse(pred, y, val)
        if best is None or score < best[0]:
            best = (score, alpha, pred)
    return best[2], best[1]


def local_cmi_scores(candidate, target, cond, wins):
    scores = np.zeros(len(wins))
    for i, nodes in enumerate(wins):
        if len(nodes) < 8:
            continue
        cond_i = None if cond is None else cond[nodes]
        scores[i] = gaussian_cmi(candidate[nodes], target[nodes], cond_i)
    return scores


def columns_for_order(order, x, stats):
    if order <= 1:
        return [x, stats["mean"]]
    if order == 2:
        return [x, stats["mean"], stats["std"]]
    return [x, stats["mean"], stats["std"], stats["skew"]]


def mix_order_predictions(orders, cache):
    pred = np.zeros(len(orders))
    for order in (1, 2, 3):
        mask = orders == order
        pred[mask] = cache[order][mask]
    return pred


def choose_orders(cmi_std, cmi_skew, t_std, t_skew):
    orders = np.ones(len(cmi_std), dtype=int)
    orders[cmi_std >= t_std] = 2
    # Fuller distribution overrides variance: a skew node need not
    # also carry leftover variance information.
    orders[cmi_skew >= t_skew] = 3
    return orders


def select_adaptive(cmi_std, cmi_skew, y, val, order_preds, noise_std, noise_skew):
    candidates = [(t_std, t_skew) for t_std in CMI_THRESHOLDS for t_skew in CMI_THRESHOLDS]
    for q in (0.80, 0.90, 0.95, 0.99):
        candidates.append((float(np.quantile(noise_std, q)), float(np.quantile(noise_skew, q))))
    best = None
    for alpha, cache in order_preds.items():
        for t_std, t_skew in candidates:
            orders = choose_orders(cmi_std, cmi_skew, t_std, t_skew)
            pred = mix_order_predictions(orders, cache)
            score = mse(pred, y, val)
            if best is None or score < best[0]:
                best = (score, alpha, t_std, t_skew, orders, pred)
    return best[5], best[4], best[1], best[2], best[3]


def auroc(score, positive):
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    pos = score[positive]
    neg = score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    correct = 0.0
    for value in pos:
        correct += float(np.mean(value > neg) + 0.5 * np.mean(value == neg))
    return correct / len(pos)


def assign_orders(comm, mode):
    if mode == "mixed":
        # 3 mean communities, 3 variance communities, 2 skew communities
        table = np.array([1, 1, 1, 2, 2, 2, 3, 3])
        return table[comm]
    if mode == "mean":
        return np.ones(len(comm), dtype=int)
    if mode == "variance":
        return np.full(len(comm), 2, dtype=int)
    if mode == "skew":
        return np.full(len(comm), 3, dtype=int)
    if mode == "random":
        # filled later with rng
        raise ValueError("random orders need an rng")
    raise ValueError(mode)


def make_target(rng, x, stats, orders, train):
    mean_z = train_zscore(stats["mean"], train)
    std_resid = residualize(stats["std"], stats["mean"][:, None])
    skew_resid = residualize(stats["skew"], np.column_stack([stats["mean"], stats["std"]]))
    std_z = train_zscore(std_resid, train)
    skew_z = train_zscore(skew_resid, train)
    signal = np.zeros(len(x))
    signal[orders == 1] = mean_z[orders == 1]
    signal[orders == 2] = std_z[orders == 2]
    signal[orders == 3] = skew_z[orders == 3]
    y = SIGNAL * signal + SELF * x + NOISE * rng.normal(size=len(x))
    return y, {"mean_z": mean_z, "std_z": std_z, "skew_z": skew_z}


def purity(neigh, orders):
    vals = []
    for i, nb in enumerate(neigh):
        if len(nb) == 0:
            continue
        vals.append(float(np.mean(orders[nb] == orders[i])))
    return float(np.mean(vals))


def run_task(rng, mode):
    neigh, comm = make_sbm(rng)
    n = len(neigh)
    x = rng.lognormal(mean=0.0, sigma=0.55, size=n)
    stats = neighborhood_stats(neigh, x)
    train, val, test = make_split(rng, n)
    if mode == "random":
        orders = rng.integers(1, 4, size=n)
    else:
        orders = assign_orders(comm, mode)
    y, zstats = make_target(rng, x, stats, orders, train)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train] = True
    wins = windows(neigh, train_mask)

    mean_feat = np.column_stack([x, stats["mean"]])
    pna_feat = np.column_stack([x, stats["mean"], stats["std"], stats["min"], stats["max"]])
    full_feat = np.column_stack([x, stats["mean"], stats["std"], stats["skew"]])
    pred_mean, _ = fit_ridge(mean_feat, y, train, val)
    pred_pna, _ = fit_ridge(pna_feat, y, train, val)
    pred_full, _ = fit_ridge(full_feat, y, train, val)

    pred_local_mean, _ = select_local_head([x, stats["mean"]], y, wins, val)
    pred_local_pna, _ = select_local_head(
        [x, stats["mean"], stats["std"], stats["min"], stats["max"]], y, wins, val
    )
    pred_local_full, _ = select_local_head(
        [x, stats["mean"], stats["std"], stats["skew"]], y, wins, val
    )

    cond_mean = np.column_stack([x, stats["mean"]])
    cond_var = np.column_stack([x, stats["mean"], stats["std"]])
    cmi_std = local_cmi_scores(stats["std"], y, cond_mean, wins)
    cmi_skew = local_cmi_scores(stats["skew"], y, cond_var, wins)
    noise_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
    noise_std = []
    noise_skew = []
    for _ in range(8):
        noise = noise_rng.normal(size=n)
        noise_std.append(local_cmi_scores(noise, y, cond_mean, wins))
        noise_skew.append(local_cmi_scores(noise, y, cond_var, wins))
    noise_std = np.concatenate(noise_std)
    noise_skew = np.concatenate(noise_skew)
    order_preds = {}
    for alpha in LOCAL_ALPHAS:
        order_preds[alpha] = {
            order: local_head_predict(columns_for_order(order, x, stats), y, wins, alpha)
            for order in (1, 2, 3)
        }
    pred_adapt, chosen, adapt_alpha, t_std, t_skew = select_adaptive(
        cmi_std, cmi_skew, y, val, order_preds, noise_std, noise_skew
    )

    best_oracle = None
    for alpha, cache in order_preds.items():
        pred = mix_order_predictions(orders, cache)
        score = mse(pred, y, val)
        if best_oracle is None or score < best_oracle[0]:
            best_oracle = (score, alpha, pred)
    pred_oracle = best_oracle[2]

    def pack(pred):
        out = {"test": mse(pred, y, test), "val": mse(pred, y, val)}
        for order, name in ((1, "mean"), (2, "variance"), (3, "skew")):
            idx = test[orders[test] == order]
            out[name] = float(np.mean((pred[idx] - y[idx]) ** 2)) if len(idx) else float("nan")
        return out

    order_acc = float(np.mean(chosen[test] == orders[test]))
    mean_window = float(np.mean([len(w) for w in wins]))
    return {
        "mode": mode,
        "n": n,
        "mean_degree": float(stats["degree"].mean()),
        "order_purity": purity(neigh, orders),
        "mean_window": mean_window,
        "order_accuracy": order_acc,
        "auroc_std_order2": auroc(cmi_std[test], orders[test] == 2),
        "auroc_skew_order3": auroc(cmi_skew[test], orders[test] == 3),
        "noise_cmi": {
            "std": float(np.mean(noise_std)),
            "skew": float(np.mean(noise_skew)),
        },
        "chosen_share": {
            "mean": float(np.mean(chosen == 1)),
            "variance": float(np.mean(chosen == 2)),
            "skew": float(np.mean(chosen == 3)),
        },
        "true_share": {
            "mean": float(np.mean(orders == 1)),
            "variance": float(np.mean(orders == 2)),
            "skew": float(np.mean(orders == 3)),
        },
        "thresholds": {"std": t_std, "skew": t_skew, "alpha": adapt_alpha},
        "cmi": {
            "std_order1": _group_mean(cmi_std, orders == 1),
            "std_order2": _group_mean(cmi_std, orders == 2),
            "std_order3": _group_mean(cmi_std, orders == 3),
            "skew_order1": _group_mean(cmi_skew, orders == 1),
            "skew_order2": _group_mean(cmi_skew, orders == 2),
            "skew_order3": _group_mean(cmi_skew, orders == 3),
        },
        "moment_sd": {
            "mean": float(stats["mean"].std()),
            "std": float(stats["std"].std()),
            "skew": float(stats["skew"].std()),
        },
        "methods": {
            "fixed_mean": pack(pred_mean),
            "fixed_pna": pack(pred_pna),
            "fixed_full": pack(pred_full),
            "local_mean": pack(pred_local_mean),
            "local_pna": pack(pred_local_pna),
            "local_full": pack(pred_local_full),
            "adaptive": pack(pred_adapt),
            "oracle": pack(pred_oracle),
        },
        "z_sd": {k: float(v.std()) for k, v in zstats.items()},
    }


def _sd(vals):
    vals = np.asarray(vals, dtype=np.float64)
    if len(vals) < 2:
        return float("nan")
    return float(np.nanstd(vals, ddof=1))


def summarize(runs, n_seeds):
    methods = list(runs[0]["methods"])
    summary = {"n_seeds": n_seeds, "modes": {}}
    modes = ("mixed", "mean", "variance", "skew", "random")
    for mode in modes:
        subset = [run for run in runs if run["mode"] == mode]
        block = {
            "mean_degree": float(np.mean([r["mean_degree"] for r in subset])),
            "order_purity": float(np.mean([r["order_purity"] for r in subset])),
            "order_accuracy": float(np.mean([r["order_accuracy"] for r in subset])),
            "order_accuracy_sd": _sd([r["order_accuracy"] for r in subset]),
            "auroc_std_order2": float(np.nanmean([r["auroc_std_order2"] for r in subset])),
            "auroc_std_order2_sd": _sd([r["auroc_std_order2"] for r in subset]),
            "auroc_skew_order3": float(np.nanmean([r["auroc_skew_order3"] for r in subset])),
            "auroc_skew_order3_sd": _sd([r["auroc_skew_order3"] for r in subset]),
            "noise_std": float(np.mean([r["noise_cmi"]["std"] for r in subset])),
            "noise_skew": float(np.mean([r["noise_cmi"]["skew"] for r in subset])),
            "methods": {},
            "cmi": {},
            "paired": {},
        }
        for key in subset[0]["cmi"]:
            vals = [r["cmi"][key] for r in subset]
            block["cmi"][key] = {
                "mean": float(np.nanmean(vals)),
                "sd": _sd(vals),
            }
        for method in methods:
            block["methods"][method] = {}
            for metric in ("test", "mean", "variance", "skew"):
                vals = [r["methods"][method][metric] for r in subset]
                block["methods"][method][metric] = {
                    "mean": float(np.nanmean(vals)),
                    "sd": _sd(vals),
                }
        adaptive = np.array([r["methods"]["adaptive"]["test"] for r in subset])
        for other in ("fixed_mean", "fixed_pna", "fixed_full", "local_pna", "local_full", "oracle"):
            base = np.array([r["methods"][other]["test"] for r in subset])
            diff, tstat = paired_t(adaptive - base)
            block["paired"][f"adaptive_minus_{other}"] = {
                "mean": diff,
                "t": tstat,
                "wins": int(np.sum(adaptive < base)),
            }
        summary["modes"][mode] = block
    return summary


def write_summary(path, summary, elapsed):
    lines = [
        "# Idea 18 adaptive moment order",
        "",
        f"Seeds: {summary['n_seeds']}. CPU seconds: {elapsed:.1f}.",
        "",
    ]
    for mode, block in summary["modes"].items():
        lines.append(f"## {mode}")
        lines.append("")
        lines.append(
            f"mean degree {block['mean_degree']:.3f}, order purity {block['order_purity']:.3f}, "
            f"adaptive order accuracy {block['order_accuracy']:.3f} ± {block['order_accuracy_sd']:.3f}, "
            f"AUROC std/order2 {block['auroc_std_order2']:.3f}, AUROC skew/order3 {block['auroc_skew_order3']:.3f}"
        )
        lines.append("")
        lines.append("| method | test MSE | mean nodes | variance nodes | skew nodes |")
        lines.append("|---|---:|---:|---:|---:|")
        for method, metrics in block["methods"].items():
            lines.append(
                "| {method} | {test:.3f} ± {test_sd:.3f} | {mean:.3f} | {var:.3f} | {skew:.3f} |".format(
                    method=method,
                    test=metrics["test"]["mean"],
                    test_sd=metrics["test"]["sd"],
                    mean=metrics["mean"]["mean"],
                    var=metrics["variance"]["mean"],
                    skew=metrics["skew"]["mean"],
                )
            )
        lines.append("")
        for name, pair in block["paired"].items():
            lines.append(
                f"- {name}: {pair['mean']:+.3f}, t = {pair['t']:.2f}, adaptive wins {pair['wins']}/{summary['n_seeds']}"
            )
        lines.append("")
        lines.append("local CMI:")
        for key, val in block["cmi"].items():
            lines.append(f"- {key}: {val['mean']:.3f} ± {val['sd']:.3f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=18)
    args = parser.parse_args()
    t0 = time.time()
    modes = ("mixed", "mean", "variance", "skew", "random")
    runs = []
    for seed in range(args.seed0, args.seed0 + args.seeds):
        for mode in modes:
            rng = np.random.default_rng(seed)
            runs.append(run_task(rng, mode))
            print(f"seed {seed} {mode} done", flush=True)
    elapsed = time.time() - t0
    summary = summarize(runs, args.seeds)
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    (out / "runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    (out / "aggregate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary(out / "summary.md", summary, elapsed)
    print(f"elapsed {elapsed:.1f}s")
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
