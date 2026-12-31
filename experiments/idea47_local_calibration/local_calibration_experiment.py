#!/usr/bin/env python3
"""Idea 47: local conditional calibration by residual CMI, attribute neighborhoods.

No coordinates. Locality is kNN in standardized attribute space.
The base model is a global ridge with a Gaussian predictive distribution.
Local residual CMI is the Gaussian mutual information of a neighborhood
linear head fit to the base residual. Correction is applied only where that
score exceeds a permutation-null threshold.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import erf


Z90 = 1.6448536269514722
TASKS = ("local_slope", "null", "local_scale")
METHODS = (
    "uncorrected",
    "ordinary",
    "global_residual",
    "global_interaction",
    "always_local",
    "cmi_gate",
    "mse_gate",
    "local_scale",
)


def norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def crps_gaussian(mu: np.ndarray, sig: np.ndarray, y: np.ndarray) -> np.ndarray:
    sig = np.maximum(sig, 1e-6)
    z = (y - mu) / sig
    return sig * (z * (2.0 * norm_cdf(z) - 1.0) + 2.0 * norm_pdf(z) - 1.0 / np.sqrt(np.pi))


def add_intercept(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    return np.column_stack([np.ones(len(x)), x])


def fit_ridge(x: np.ndarray, y: np.ndarray, penalty: float = 1.0) -> np.ndarray:
    xd = add_intercept(x)
    p = xd.shape[1]
    gram = xd.T @ xd
    reg = np.eye(p) * penalty
    reg[0, 0] = 0.0
    return np.linalg.solve(gram + reg, xd.T @ y)


def predict_ridge(x: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return add_intercept(x) @ beta


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    total = float(np.sum((y - y.mean()) ** 2))
    if total < 1e-12:
        return 0.0
    return float(1.0 - np.sum((y - yhat) ** 2) / total)


def gaussian_mi(r2: float) -> float:
    r2 = min(max(float(r2), 0.0), 0.999)
    return float(-0.5 * np.log(1.0 - r2))


def adjusted_r2(r2: float, n: int, p: int) -> float:
    if n <= p + 1:
        return 0.0
    return float(1.0 - (1.0 - r2) * (n - 1) / (n - p - 1))


def local_linear_mi(x_loc: np.ndarray, target: np.ndarray, penalty: float = 0.5) -> tuple[float, float, np.ndarray]:
    n, p = x_loc.shape
    if n < p + 6:
        return 0.0, 0.0, np.zeros(p + 1)
    beta = fit_ridge(x_loc, target, penalty=penalty)
    fitted = predict_ridge(x_loc, beta)
    r2 = r2_score(target, fitted)
    raw = gaussian_mi(r2)
    adj = gaussian_mi(max(adjusted_r2(r2, n, p), 0.0))
    return raw, adj, beta


def knn_indices(query: np.ndarray, reference: np.ndarray, k: int) -> np.ndarray:
    out = np.empty((len(query), k), dtype=int)
    ref2 = np.sum(reference * reference, axis=1)
    batch = 256
    for start in range(0, len(query), batch):
        q = query[start : start + batch]
        dist = np.sum(q * q, axis=1, keepdims=True) + ref2[None, :] - 2.0 * q @ reference.T
        out[start : start + batch] = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    return out


def make_data(rng: np.random.Generator, n: int, task: str) -> tuple[np.ndarray, np.ndarray]:
    x = rng.normal(size=n)
    u = rng.normal(size=n)
    z = rng.normal(size=n)
    noise_a = rng.normal(size=n)
    noise_b = rng.normal(size=n)
    features = np.column_stack([x, u, z, noise_a, noise_b])
    bad = z >= 1.0
    if task == "local_slope":
        slope = np.where(bad, -1.5, 1.25)
        scale = np.where(bad, 1.05, 0.55)
        y = slope * x + 0.40 * u + scale * rng.normal(size=n)
    elif task == "null":
        y = 1.25 * x + 0.40 * u + 0.55 * rng.normal(size=n)
    elif task == "local_scale":
        scale = np.where(bad, 1.40, 0.50)
        y = 1.25 * x + 0.40 * u + scale * rng.normal(size=n)
    else:
        raise ValueError(task)
    return features, y


def split_indices(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = rng.permutation(n)
    n_train = int(0.50 * n)
    n_cal = int(0.25 * n)
    return idx[:n_train], idx[n_train : n_train + n_cal], idx[n_train + n_cal :]


def coverage90(mu: np.ndarray, sig: np.ndarray, y: np.ndarray) -> float:
    sig = np.maximum(sig, 1e-6)
    return float(np.mean((y >= mu - Z90 * sig) & (y <= mu + Z90 * sig)))


def pit_ks(mu: np.ndarray, sig: np.ndarray, y: np.ndarray) -> float:
    pit = np.sort(norm_cdf((y - mu) / np.maximum(sig, 1e-6)))
    n = len(pit)
    upper = np.max(np.arange(1, n + 1) / n - pit)
    lower = np.max(pit - np.arange(0, n) / n)
    return float(max(upper, lower))


def auc_score(score: np.ndarray, label: np.ndarray) -> float:
    label = label.astype(bool)
    n_pos = int(label.sum())
    n_neg = int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def neighborhood_scores(
    neighbor_idx: np.ndarray,
    query_x: np.ndarray | None,
    cal_x: np.ndarray,
    cal_resid: np.ndarray,
    penalty: float = 0.5,
) -> dict[str, np.ndarray]:
    n_query = len(neighbor_idx)
    mean_cmi = np.zeros(n_query)
    scale_cmi = np.zeros(n_query)
    local_mse = np.zeros(n_query)
    local_correction = np.zeros(n_query)
    local_sd = np.zeros(n_query)
    local_raw_sd = np.zeros(n_query)
    for i, neigh in enumerate(neighbor_idx):
        x_loc = cal_x[neigh]
        resid = cal_resid[neigh]
        _, mean_cmi[i], beta = local_linear_mi(x_loc, resid, penalty=penalty)
        _, scale_cmi[i], _ = local_linear_mi(x_loc, resid ** 2, penalty=penalty)
        local_mse[i] = float(np.mean(resid ** 2))
        fitted = predict_ridge(x_loc, beta)
        local_sd[i] = float(np.std(resid - fitted, ddof=1))
        local_raw_sd[i] = float(np.std(resid, ddof=1))
        if query_x is not None:
            local_correction[i] = float(predict_ridge(query_x[i : i + 1], beta)[0])
    return {
        "mean_cmi": mean_cmi,
        "scale_cmi": scale_cmi,
        "local_mse": local_mse,
        "local_correction": local_correction,
        "local_sd": np.maximum(local_sd, 0.05),
        "local_raw_sd": np.maximum(local_raw_sd, 0.05),
    }


def permutation_thresholds(
    neighbor_idx: np.ndarray,
    cal_x: np.ndarray,
    cal_resid: np.ndarray,
    rng: np.random.Generator,
    n_perm: int,
    quantile: float = 0.95,
) -> tuple[float, float]:
    mean_null = []
    scale_null = []
    for _ in range(n_perm):
        shuffled = rng.permutation(cal_resid)
        scores = neighborhood_scores(neighbor_idx, None, cal_x, shuffled)
        mean_null.append(scores["mean_cmi"])
        scale_null.append(scores["scale_cmi"])
    mean_thr = float(np.quantile(np.concatenate(mean_null), quantile))
    scale_thr = float(np.quantile(np.concatenate(scale_null), quantile))
    return mean_thr, scale_thr


def evaluate(mu: np.ndarray, sig: np.ndarray, y: np.ndarray, bad: np.ndarray) -> dict[str, float]:
    sig = np.maximum(np.asarray(sig, dtype=float), 0.05)
    mu = np.asarray(mu, dtype=float)
    good = ~bad
    cov = coverage90(mu, sig, y)
    cov_bad = coverage90(mu[bad], sig[bad], y[bad]) if bad.any() else float("nan")
    cov_good = coverage90(mu[good], sig[good], y[good]) if good.any() else float("nan")
    cond_gap = 0.5 * (abs(cov_bad - 0.9) + abs(cov_good - 0.9))
    return {
        "mse": float(np.mean((y - mu) ** 2)),
        "crps": float(np.mean(crps_gaussian(mu, sig, y))),
        "coverage": cov,
        "coverage_gap": abs(cov - 0.9),
        "conditional_coverage_gap": float(cond_gap),
        "coverage_bad": float(cov_bad),
        "coverage_good": float(cov_good),
        "pit_ks": pit_ks(mu, sig, y),
        "width": float(np.mean(2.0 * Z90 * sig)),
        "mse_bad": float(np.mean((y[bad] - mu[bad]) ** 2)) if bad.any() else float("nan"),
        "mse_good": float(np.mean((y[good] - mu[good]) ** 2)) if good.any() else float("nan"),
    }


def conformal_coverage(abs_err: np.ndarray, radius: np.ndarray, bad: np.ndarray) -> dict[str, float]:
    covered = abs_err <= radius
    cov = float(np.mean(covered))
    cov_bad = float(np.mean(covered[bad])) if bad.any() else float("nan")
    cov_good = float(np.mean(covered[~bad])) if (~bad).any() else float("nan")
    return {
        "coverage": cov,
        "coverage_gap": abs(cov - 0.9),
        "conditional_coverage_gap": 0.5 * (abs(cov_bad - 0.9) + abs(cov_good - 0.9)),
        "coverage_bad": cov_bad,
        "coverage_good": cov_good,
        "width": float(np.mean(2.0 * radius)),
    }


def run_one(
    seed: int,
    task: str,
    n: int,
    k: int,
    n_perm: int,
    oracle_base: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    features, y = make_data(rng, n, task)
    train, cal, test = split_indices(n, rng)

    mu_x = features[train].mean(axis=0)
    sd_x = features[train].std(axis=0) + 1e-8
    features_std = (features - mu_x) / sd_x

    if oracle_base:
        majority = train[features[train, 2] < 1.0]
        beta = fit_ridge(features[majority], y[majority], penalty=1.0)
    else:
        beta = fit_ridge(features[train], y[train], penalty=1.0)
    mu_all = predict_ridge(features, beta)
    resid = y - mu_all

    sd_train = float(np.std(resid[train], ddof=1))
    bias = float(np.mean(resid[cal]))
    sd_cal = float(np.std(resid[cal] - bias, ddof=1))

    beta_resid = fit_ridge(features[cal], resid[cal], penalty=1.0)
    resid_hat_global = predict_ridge(features, beta_resid)
    sd_global = float(np.std(resid[cal] - resid_hat_global[cal], ddof=1))

    interaction = np.column_stack([features, features[:, 0] * features[:, 2]])
    beta_inter = fit_ridge(interaction[cal], resid[cal], penalty=1.0)
    resid_hat_inter = predict_ridge(interaction, beta_inter)
    sd_inter = float(np.std(resid[cal] - resid_hat_inter[cal], ddof=1))

    nn_test = knn_indices(features_std[test], features_std[cal], k)
    nn_cal = knn_indices(features_std[cal], features_std[cal], k)
    test_scores = neighborhood_scores(nn_test, features[test], features[cal], resid[cal])
    mean_thr, scale_thr = permutation_thresholds(nn_cal, features[cal], resid[cal], rng, n_perm)

    y_test = y[test]
    mu_test = mu_all[test]
    bad = features[test, 2] >= 1.0
    mean_gate = test_scores["mean_cmi"] > mean_thr
    scale_gate = test_scores["scale_cmi"] > scale_thr
    fire_rate = float(mean_gate.mean())
    mse_cut = float(np.quantile(test_scores["local_mse"], 1.0 - fire_rate)) if fire_rate > 0 else float("inf")
    mse_gate = test_scores["local_mse"] >= mse_cut if fire_rate > 0 else np.zeros(len(test), dtype=bool)

    ordinary_mu = mu_test + bias
    predictions = {
        "uncorrected": (mu_test, np.full(len(test), sd_train)),
        "ordinary": (ordinary_mu, np.full(len(test), sd_cal)),
        "global_residual": (mu_test + resid_hat_global[test], np.full(len(test), sd_global)),
        "global_interaction": (mu_test + resid_hat_inter[test], np.full(len(test), sd_inter)),
        "always_local": (mu_test + test_scores["local_correction"], test_scores["local_sd"]),
        "cmi_gate": (
            mu_test + np.where(mean_gate, test_scores["local_correction"], bias),
            np.where(mean_gate | scale_gate, test_scores["local_sd"], sd_cal),
        ),
        "mse_gate": (
            mu_test + np.where(mse_gate, test_scores["local_correction"], bias),
            np.where(mse_gate, test_scores["local_sd"], sd_cal),
        ),
        "local_scale": (ordinary_mu, test_scores["local_raw_sd"]),
    }

    metrics = {name: evaluate(mu, sig, y_test, bad) for name, (mu, sig) in predictions.items()}

    # Split-conformal radii on the ordinary mean. Local radius uses the attribute neighborhood.
    ordinary_abs_cal = np.abs(resid[cal] - bias)
    global_radius = float(np.quantile(ordinary_abs_cal, 0.9, method="higher"))
    local_radius = np.empty(len(test))
    for i, neigh in enumerate(nn_test):
        local_radius[i] = float(np.quantile(ordinary_abs_cal[neigh], 0.9, method="higher"))
    ordinary_abs_test = np.abs(y_test - ordinary_mu)
    # Gate the local conformal radius by residual CMI; otherwise keep the global radius.
    gated_radius = np.where(mean_gate | scale_gate, local_radius, global_radius)
    conformal = {
        "ordinary_conformal": conformal_coverage(ordinary_abs_test, np.full(len(test), global_radius), bad),
        "local_conformal": conformal_coverage(ordinary_abs_test, local_radius, bad),
        "cmi_conformal": conformal_coverage(ordinary_abs_test, gated_radius, bad),
    }

    return {
        "seed": seed,
        "task": task,
        "oracle_base": oracle_base,
        "n_test": int(len(test)),
        "bad_fraction": float(bad.mean()),
        "mean_threshold": mean_thr,
        "scale_threshold": scale_thr,
        "mean_gate_rate": fire_rate,
        "mean_gate_rate_bad": float(mean_gate[bad].mean()) if bad.any() else float("nan"),
        "mean_gate_rate_good": float(mean_gate[~bad].mean()) if (~bad).any() else float("nan"),
        "scale_gate_rate": float(scale_gate.mean()),
        "scale_gate_rate_bad": float(scale_gate[bad].mean()) if bad.any() else float("nan"),
        "scale_gate_rate_good": float(scale_gate[~bad].mean()) if (~bad).any() else float("nan"),
        "auc_mean_cmi": auc_score(test_scores["mean_cmi"], bad),
        "auc_scale_cmi": auc_score(test_scores["scale_cmi"], bad),
        "auc_local_mse": auc_score(test_scores["local_mse"], bad),
        "mean_cmi_bad": float(test_scores["mean_cmi"][bad].mean()) if bad.any() else float("nan"),
        "mean_cmi_good": float(test_scores["mean_cmi"][~bad].mean()) if (~bad).any() else float("nan"),
        "metrics": metrics,
        "conformal": conformal,
    }


def paired_t(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-15:
        return 0.0 if abs(float(np.mean(diff))) < 1e-15 else float("inf") * np.sign(np.mean(diff))
    return float(np.mean(diff) / (sd / np.sqrt(len(diff))))


def aggregate(runs: list[dict]) -> dict:
    summary: dict = {}
    for task in TASKS:
        task_runs = [run for run in runs if run["task"] == task and not run["oracle_base"]]
        block: dict = {"n_seeds": len(task_runs), "methods": {}, "conformal": {}, "diagnostics": {}}
        for key in (
            "bad_fraction",
            "mean_threshold",
            "scale_threshold",
            "mean_gate_rate",
            "mean_gate_rate_bad",
            "mean_gate_rate_good",
            "scale_gate_rate",
            "scale_gate_rate_bad",
            "scale_gate_rate_good",
            "auc_mean_cmi",
            "auc_scale_cmi",
            "auc_local_mse",
            "mean_cmi_bad",
            "mean_cmi_good",
        ):
            values = np.array([run[key] for run in task_runs], dtype=float)
            block["diagnostics"][key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}
        metric_names = list(task_runs[0]["metrics"]["uncorrected"].keys())
        for method in METHODS:
            block["methods"][method] = {}
            for metric in metric_names:
                values = np.array([run["metrics"][method][metric] for run in task_runs], dtype=float)
                block["methods"][method][metric] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}
        for method in task_runs[0]["conformal"]:
            block["conformal"][method] = {}
            for metric in task_runs[0]["conformal"][method]:
                values = np.array([run["conformal"][method][metric] for run in task_runs], dtype=float)
                block["conformal"][method][metric] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}

        comparisons = {}
        for metric in ("mse", "crps", "conditional_coverage_gap", "coverage_gap", "coverage_bad"):
            proposed = np.array([run["metrics"]["cmi_gate"][metric] for run in task_runs])
            for baseline in ("uncorrected", "ordinary", "always_local", "global_residual", "global_interaction", "mse_gate"):
                base = np.array([run["metrics"][baseline][metric] for run in task_runs])
                diff = proposed - base
                comparisons[f"{metric}:cmi_gate-{baseline}"] = {
                    "mean_diff": float(diff.mean()),
                    "t": paired_t(diff),
                }
        block["comparisons"] = comparisons
        summary[task] = block

    oracle_runs = [run for run in runs if run["oracle_base"]]
    if oracle_runs:
        oracle = {"n_seeds": len(oracle_runs), "diagnostics": {}, "methods": {}}
        for key in ("auc_mean_cmi", "auc_local_mse", "mean_gate_rate_bad", "mean_gate_rate_good", "mean_cmi_bad", "mean_cmi_good"):
            values = np.array([run[key] for run in oracle_runs], dtype=float)
            oracle["diagnostics"][key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}
        for method in ("uncorrected", "ordinary", "always_local", "cmi_gate", "global_interaction"):
            oracle["methods"][method] = {}
            for metric in ("mse", "crps", "conditional_coverage_gap", "coverage_bad"):
                values = np.array([run["metrics"][method][metric] for run in oracle_runs], dtype=float)
                oracle["methods"][method][metric] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}
        proposed = np.array([run["metrics"]["cmi_gate"]["mse"] for run in oracle_runs])
        always = np.array([run["metrics"]["always_local"]["mse"] for run in oracle_runs])
        ordinary = np.array([run["metrics"]["ordinary"]["mse"] for run in oracle_runs])
        oracle["mse_cmi_minus_always"] = {"mean_diff": float((proposed - always).mean()), "t": paired_t(proposed - always)}
        oracle["mse_cmi_minus_ordinary"] = {"mean_diff": float((proposed - ordinary).mean()), "t": paired_t(proposed - ordinary)}
        summary["oracle_local_slope"] = oracle
    return summary


def fmt(block: dict, digits: int = 3) -> str:
    return f"{block['mean']:.{digits}f} ± {block['sd']:.{digits}f}"


def write_summary(path: Path, summary: dict, elapsed: float, n: int, k: int, seeds: int) -> None:
    lines = [
        "# Idea 47 local calibration experiment",
        "",
        f"seeds={seeds}, n={n}, attribute kNN k={k}, CPU {elapsed:.1f} s. No coordinates.",
        "",
    ]
    for task in TASKS:
        block = summary[task]
        diag = block["diagnostics"]
        lines.append(f"## {task}")
        lines.append("")
        lines.append(
            "AUC mean residual CMI "
            f"{fmt(diag['auc_mean_cmi'])}; AUC local residual MSE {fmt(diag['auc_local_mse'])}; "
            f"mean-gate fire bad/good {fmt(diag['mean_gate_rate_bad'])} / {fmt(diag['mean_gate_rate_good'])}."
        )
        lines.append("")
        lines.append("| method | MSE | CRPS | coverage | cond. coverage gap | bad coverage |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for method in METHODS:
            m = block["methods"][method]
            lines.append(
                f"| {method} | {fmt(m['mse'])} | {fmt(m['crps'])} | {fmt(m['coverage'])} | "
                f"{fmt(m['conditional_coverage_gap'])} | {fmt(m['coverage_bad'])} |"
            )
        lines.append("")
        lines.append("| conformal | coverage | cond. coverage gap | bad coverage | width |")
        lines.append("|---|---:|---:|---:|---:|")
        for method, m in block["conformal"].items():
            lines.append(
                f"| {method} | {fmt(m['coverage'])} | {fmt(m['conditional_coverage_gap'])} | "
                f"{fmt(m['coverage_bad'])} | {fmt(m['width'])} |"
            )
        lines.append("")
        for key, comp in block["comparisons"].items():
            if key.startswith("mse:") or key.startswith("crps:") or key.startswith("conditional_coverage_gap:"):
                lines.append(f"- {key}: diff {comp['mean_diff']:+.3f}, t={comp['t']:.2f}")
        lines.append("")
    if "oracle_local_slope" in summary:
        oracle = summary["oracle_local_slope"]
        lines.append("## oracle base, local_slope")
        lines.append("")
        lines.append(
            "AUC mean residual CMI "
            f"{fmt(oracle['diagnostics']['auc_mean_cmi'])}; AUC local residual MSE "
            f"{fmt(oracle['diagnostics']['auc_local_mse'])}."
        )
        lines.append(
            f"CMI-gate MSE minus always-local MSE: {oracle['mse_cmi_minus_always']['mean_diff']:+.3f}, "
            f"t={oracle['mse_cmi_minus_always']['t']:.2f}."
        )
        lines.append(
            f"CMI-gate MSE minus ordinary MSE: {oracle['mse_cmi_minus_ordinary']['mean_diff']:+.3f}, "
            f"t={oracle['mse_cmi_minus_ordinary']['t']:.2f}."
        )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--permutations", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    started = time.time()
    runs = []
    for seed in range(args.seeds):
        for task in TASKS:
            runs.append(run_one(seed, task, args.n, args.k, args.permutations, oracle_base=False))
        runs.append(run_one(seed, "local_slope", args.n, args.k, args.permutations, oracle_base=True))
        print(f"finished seed {seed}", flush=True)
    elapsed = time.time() - started
    summary = aggregate(runs)
    summary["elapsed_seconds"] = elapsed
    summary["config"] = {"seeds": args.seeds, "n": args.n, "k": args.k, "permutations": args.permutations}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    (args.out / "aggregate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary(args.out / "summary.md", summary, elapsed, args.n, args.k, args.seeds)
    print(f"wrote {args.out} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
