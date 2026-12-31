#!/usr/bin/env python3
"""Idea 40: do local linear heads or local CMI turn correlation into counterfactuals?

Non-spatial stochastic block model. A node's outcome responds to its own
treatment with a community slope. An observed confounder and, in the second
regime, a hidden confounder make the observational slope differ from the
interventional response. The experiment asks whether a graph-local linear
head, or the signed slope behind local CMI, predicts the true change under
do(X := X + 1) better than a global model and a standard counterfactual
explanation of that model.

Local CMI itself is unsigned. The counterfactual change it can emit is the
residual slope used to compute it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


N_COMM = 4
COMM_SIZE = 80
P_IN = 0.34
P_OUT = 0.002
DELTA = 1.0
NOISE_Y = 0.40
MIN_WINDOW = 16
RIDGE = 1e-3
LIME_SAMPLES = 48
KNN_K = 25

# Community slopes change sign, so a global slope cannot match every node.
BETA = np.array([1.25, 0.35, -0.70, -1.15])


def make_sbm(rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray]]:
    n = N_COMM * COMM_SIZE
    labels = np.repeat(np.arange(N_COMM), COMM_SIZE)
    adj_sets = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            p = P_IN if labels[i] == labels[j] else P_OUT
            if rng.random() < p:
                adj_sets[i].add(j)
                adj_sets[j].add(i)
    adj = [np.fromiter(sorted(s), dtype=np.int32) for s in adj_sets]
    return labels, adj


def neighborhoods(adj: list[np.ndarray]) -> list[np.ndarray]:
    n = len(adj)
    out = []
    for i in range(n):
        seen = {i}
        frontier = {i}
        hops = 0
        while len(seen) < MIN_WINDOW and hops < 3:
            nxt = set()
            for u in frontier:
                nxt.update(int(v) for v in adj[u])
            nxt -= seen
            if not nxt:
                break
            seen |= nxt
            frontier = nxt
            hops += 1
        out.append(np.fromiter(sorted(seen), dtype=np.int32))
    return out


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float = RIDGE) -> np.ndarray:
    xtx = x.T @ x
    pen = lam * np.eye(x.shape[1])
    pen[0, 0] = 0.0
    return np.linalg.solve(xtx + pen, x.T @ y)


def slope_on(y: np.ndarray, x: np.ndarray, controls: np.ndarray | None) -> float:
    cols = [np.ones(len(y)), x]
    if controls is not None and controls.size:
        cols.append(controls)
    design = np.column_stack(cols)
    if len(y) <= design.shape[1] + 1:
        return float("nan")
    coef = ridge_fit(design, y)
    return float(coef[1])


def residualize(v: np.ndarray, controls: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(v)), controls])
    coef = ridge_fit(design, v, lam=1e-6)
    return v - design @ coef


def gaussian_cmi(y: np.ndarray, x: np.ndarray, controls: np.ndarray | None) -> tuple[float, float]:
    """Return (unsigned Gaussian CMI, signed residual slope)."""
    if controls is None or controls.size == 0:
        rx, ry = x - x.mean(), y - y.mean()
    else:
        rx = residualize(x, controls)
        ry = residualize(y, controls)
    vx = float(np.dot(rx, rx))
    if vx < 1e-10:
        return 0.0, float("nan")
    slope = float(np.dot(rx, ry) / vx)
    vy = float(np.dot(ry, ry))
    if vy < 1e-10:
        return 0.0, slope
    r2 = float(np.dot(rx, ry) ** 2 / (vx * vy))
    r2 = min(max(r2, 0.0), 1.0 - 1e-12)
    return float(-0.5 * np.log(1.0 - r2)), slope


def generate(rng: np.random.Generator, labels: np.ndarray, regime: str) -> dict[str, np.ndarray]:
    n = len(labels)
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    if regime == "hidden":
        # Observed Z does not block the backdoor through hidden U.
        x = 0.55 * z + 0.85 * u + 0.45 * rng.normal(size=n)
        y = BETA[labels] * x + 0.70 * z + 1.05 * u + NOISE_Y * rng.normal(size=n)
    elif regime == "unconfounded":
        # X is independent of Z. The local slope is already the interventional slope.
        x = rng.normal(size=n)
        y = BETA[labels] * x + 1.15 * z + NOISE_Y * rng.normal(size=n)
    else:
        x = 0.95 * z + 0.50 * rng.normal(size=n)
        y = BETA[labels] * x + 1.15 * z + NOISE_Y * rng.normal(size=n)
    # True interventional response: do(X := X + 1) holds Z and U fixed.
    true_delta = BETA[labels] * DELTA
    return {"z": z, "u": u, "x": x, "y": y, "true_delta": true_delta}


def knn_predict(train_f: np.ndarray, train_y: np.ndarray, query: np.ndarray, k: int = KNN_K) -> np.ndarray:
    # Standardized Euclidean kNN. train_f and query are already comparable.
    preds = np.empty(len(query))
    for i, q in enumerate(query):
        d = np.sum((train_f - q) ** 2, axis=1)
        idx = np.argpartition(d, k)[:k]
        preds[i] = float(train_y[idx].mean())
    return preds


def standardize_fit(feat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = feat.mean(axis=0)
    sd = feat.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def lime_slopes(
    rng: np.random.Generator,
    feat: np.ndarray,
    model_y: np.ndarray,
    predict,
) -> np.ndarray:
    """LIME slope of the black-box prediction with respect to X, holding other features."""
    n, d = feat.shape
    mu, sd = standardize_fit(feat)
    slopes = np.empty(n)
    scale = 0.75
    for i in range(n):
        noise = rng.normal(scale=scale, size=(LIME_SAMPLES, d))
        noise[:, 1:] *= 0.35  # perturb X most; other features move less
        pert = feat[i] + noise * sd
        # Keep the factual point.
        pert[0] = feat[i]
        pred = predict(pert)
        dist = np.sqrt(np.sum(((pert - feat[i]) / sd) ** 2, axis=1))
        weight = np.exp(-(dist ** 2) / (2 * 0.75 ** 2))
        design = np.column_stack([np.ones(LIME_SAMPLES), pert])
        sw = np.sqrt(weight)
        coef = ridge_fit(design * sw[:, None], pred * sw, lam=1e-2)
        slopes[i] = float(coef[1])  # column 1 is X; feat columns are [x, z, ...]
    return slopes


def wachter_delta(feat: np.ndarray, predict) -> np.ndarray:
    """Ceteris-paribus model counterfactual: shift X by DELTA, hold other inputs."""
    base = predict(feat)
    shifted = feat.copy()
    shifted[:, 0] = shifted[:, 0] + DELTA
    return predict(shifted) - base


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def sign_acc(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.sign(pred) == np.sign(target)))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def run_regime(rng: np.random.Generator, regime: str) -> dict:
    labels, adj = make_sbm(rng)
    neigh = neighborhoods(adj)
    data = generate(rng, labels, regime=regime)
    x, z, y = data["x"], data["z"], data["y"]
    true_delta = data["true_delta"]
    n = len(y)
    degree = np.array([len(a) for a in adj], dtype=float)
    win = np.array([len(w) for w in neigh], dtype=float)

    # Observational local slopes, with and without the observed confounder.
    local_unadj = np.empty(n)
    local_adj = np.empty(n)
    local_cmi = np.empty(n)
    local_cmi_slope = np.empty(n)
    global_cmi_adj, global_slope_adj = gaussian_cmi(y, x, z[:, None])
    global_cmi_unadj, global_slope_unadj = gaussian_cmi(y, x, None)
    for i in range(n):
        idx = neigh[i]
        local_unadj[i] = slope_on(y[idx], x[idx], None)
        local_adj[i] = slope_on(y[idx], x[idx], z[idx, None])
        cmi, slope = gaussian_cmi(y[idx], x[idx], z[idx, None])
        local_cmi[i] = cmi
        local_cmi_slope[i] = slope

    g_unadj = slope_on(y, x, None)
    g_adj = slope_on(y, x, z[:, None])

    # Community purity of the local window: locality is useful only if windows stay inside a slope.
    purity = []
    for i in range(n):
        purity.append(float(np.mean(labels[neigh[i]] == labels[i])))
    purity = np.array(purity)

    # Black-box predictor used by the standard explanation baselines.
    # Features are X and the observed confounder Z. Community is not a feature.
    feat = np.column_stack([x, z])
    mu, sd = standardize_fit(feat)
    feat_s = (feat - mu) / sd

    def predict_knn(query: np.ndarray) -> np.ndarray:
        q = (query - mu) / sd
        return knn_predict(feat_s, y, q, k=KNN_K)

    # Global linear model counterfactual, adjusted and unadjusted.
    global_unadj_delta = np.full(n, g_unadj * DELTA)
    global_adj_delta = np.full(n, g_adj * DELTA)

    # Standard counterfactual explanation of the black box: Wachter-style
    # ceteris paribus shift, and LIME's local X slope.
    wachter = wachter_delta(feat, predict_knn)
    lime = lime_slopes(rng, feat, y, predict_knn) * DELTA

    methods = {
        "global_unadjusted": global_unadj_delta,
        "global_adjusted": global_adj_delta,
        "local_head_unadjusted": local_unadj * DELTA,
        "local_head_adjusted": local_adj * DELTA,
        "local_cmi_slope": local_cmi_slope * DELTA,
        "local_cmi_unsigned": local_cmi,
        "knn_wachter": wachter,
        "lime": lime,
    }

    # Simulatability target: the black box's own change when X is shifted.
    # A method can match this and still miss the true intervention.
    scores = {}
    for name, pred in methods.items():
        scores[name] = {
            "mae_true": mae(pred, true_delta),
            "sign_true": sign_acc(pred, true_delta),
            "corr_true": corr(pred, true_delta),
            "mae_model": mae(pred, wachter),
            "corr_obs_unadj": corr(pred, local_unadj * DELTA),
        }

    # How close is each signed local estimate to the observational slope
    # versus the interventional slope?
    obs_gap = mae(local_unadj * DELTA, true_delta)
    adj_gap = mae(local_adj * DELTA, true_delta)

    # Community mean slopes: bias from confounding is visible even after localization.
    comm_unadj = [float(np.mean(local_unadj[labels == c])) for c in range(N_COMM)]
    comm_adj = [float(np.mean(local_adj[labels == c])) for c in range(N_COMM)]

    return {
        "regime": regime,
        "n": n,
        "comm_unadj": comm_unadj,
        "comm_adj": comm_adj,
        "mean_degree": float(degree.mean()),
        "mean_window": float(win.mean()),
        "mean_purity": float(purity.mean()),
        "global_slope_unadj": float(g_unadj),
        "global_slope_adj": float(g_adj),
        "global_cmi_unadj": float(global_cmi_unadj),
        "global_cmi_adj": float(global_cmi_adj),
        "mean_local_cmi_adj": float(np.mean(local_cmi)),
        "mean_abs_true": float(np.mean(np.abs(true_delta))),
        "local_unadj_mae": float(obs_gap),
        "local_adj_mae": float(adj_gap),
        "corr_local_unadj_vs_true": corr(local_unadj, true_delta),
        "corr_local_adj_vs_true": corr(local_adj, true_delta),
        "corr_local_unadj_vs_obs": corr(local_unadj, local_unadj),
        "scores": scores,
        "mean_true_by_comm": [float(BETA[c]) for c in range(N_COMM)],
    }


def paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = a - b
    mean = float(d.mean())
    if len(d) < 2 or float(d.std(ddof=1)) < 1e-15:
        return mean, float("nan")
    t = mean / (float(d.std(ddof=1)) / np.sqrt(len(d)))
    return mean, float(t)


def summarize(runs: list[dict], regime: str) -> dict:
    subset = [r for r in runs if r["regime"] == regime]
    names = list(subset[0]["scores"])
    out = {
        "n_seeds": len(subset),
        "mean_degree": float(np.mean([r["mean_degree"] for r in subset])),
        "sd_degree": float(np.std([r["mean_degree"] for r in subset], ddof=1)),
        "mean_window": float(np.mean([r["mean_window"] for r in subset])),
        "sd_window": float(np.std([r["mean_window"] for r in subset], ddof=1)),
        "mean_purity": float(np.mean([r["mean_purity"] for r in subset])),
        "global_cmi_unadj": float(np.mean([r["global_cmi_unadj"] for r in subset])),
        "global_cmi_adj": float(np.mean([r["global_cmi_adj"] for r in subset])),
        "mean_local_cmi_adj": float(np.mean([r["mean_local_cmi_adj"] for r in subset])),
        "sd_local_cmi_adj": float(np.std([r["mean_local_cmi_adj"] for r in subset], ddof=1)),
        "methods": {},
        "paired": {},
    }
    mae_by = {}
    for name in names:
        vals = np.array([r["scores"][name]["mae_true"] for r in subset])
        signs = np.array([r["scores"][name]["sign_true"] for r in subset])
        corrs = np.array([r["scores"][name]["corr_true"] for r in subset])
        model = np.array([r["scores"][name]["mae_model"] for r in subset])
        mae_by[name] = vals
        out["methods"][name] = {
            "mae_true_mean": float(vals.mean()),
            "mae_true_sd": float(vals.std(ddof=1)),
            "sign_true_mean": float(signs.mean()),
            "sign_true_sd": float(signs.std(ddof=1)),
            "corr_true_mean": float(np.nanmean(corrs)) if np.isfinite(corrs).any() else float("nan"),
            "corr_true_sd": float(np.nanstd(corrs, ddof=1)) if np.isfinite(corrs).sum() > 1 else float("nan"),
            "mae_model_mean": float(model.mean()),
            "mae_model_sd": float(model.std(ddof=1)),
        }
    # Local adjusted head versus the two required baselines.
    for base in ("global_adjusted", "global_unadjusted", "knn_wachter", "lime", "local_head_unadjusted"):
        diff, tstat = paired_t(mae_by["local_head_adjusted"], mae_by[base])
        out["paired"][f"local_head_adjusted_minus_{base}"] = {"mean_diff": diff, "t": tstat}
    diff, tstat = paired_t(mae_by["local_cmi_slope"], mae_by["local_head_adjusted"])
    out["paired"]["local_cmi_slope_minus_local_head_adjusted"] = {"mean_diff": diff, "t": tstat}
    diff, tstat = paired_t(mae_by["local_head_unadjusted"], mae_by["global_unadjusted"])
    out["paired"]["local_head_unadjusted_minus_global_unadjusted"] = {"mean_diff": diff, "t": tstat}
    out["comm_unadj"] = np.mean([r["comm_unadj"] for r in subset], axis=0).tolist()
    out["comm_adj"] = np.mean([r["comm_adj"] for r in subset], axis=0).tolist()
    out["true_beta"] = BETA.tolist()
    out["bias_unadj"] = float(np.mean(np.array(out["comm_unadj"]) - BETA))
    out["bias_adj"] = float(np.mean(np.array(out["comm_adj"]) - BETA))
    return out


def fmt(mean: float, sd: float) -> str:
    return f"{mean:.3f} ± {sd:.3f}"


def regime_block(title: str, block: dict) -> list[str]:
    lines = [
        f"## {title}",
        "",
        f"Mean degree {block['mean_degree']:.2f} ± {block['sd_degree']:.2f}. "
        f"Window {block['mean_window']:.1f} ± {block['sd_window']:.1f}. "
        f"Community purity {block['mean_purity']:.3f}.",
        f"Local adjusted CMI {fmt(block['mean_local_cmi_adj'], block['sd_local_cmi_adj'])}. "
        f"Global adjusted CMI {block['global_cmi_adj']:.3f}. "
        f"Global unadjusted CMI {block['global_cmi_unadj']:.3f}.",
        "True beta: " + ", ".join(f"{v:.2f}" for v in block["true_beta"]) + ".",
        "Mean local unadjusted slope: " + ", ".join(f"{v:.2f}" for v in block["comm_unadj"]) + ".",
        "Mean local adjusted slope: " + ", ".join(f"{v:.2f}" for v in block["comm_adj"]) + ".",
        f"Mean slope bias, unadjusted {block['bias_unadj']:.3f}, adjusted {block['bias_adj']:.3f}.",
        "",
        "| method | MAE vs true ΔY | sign accuracy | corr with true ΔY | MAE vs model CF |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in block["methods"].items():
        corr = "undefined" if not np.isfinite(row["corr_true_mean"]) else fmt(row["corr_true_mean"], row["corr_true_sd"])
        lines.append(
            f"| {name} | {fmt(row['mae_true_mean'], row['mae_true_sd'])} | "
            f"{fmt(row['sign_true_mean'], row['sign_true_sd'])} | "
            f"{corr} | "
            f"{fmt(row['mae_model_mean'], row['mae_model_sd'])} |"
        )
    lines += ["", f"Paired MAE differences, {title}:", ""]
    for key, row in block["paired"].items():
        lines.append(f"- {key}: {row['mean_diff']:.3f}, t = {row['t']:.2f}")
    lines.append("")
    return lines


def write_summary(path: Path, blocks: dict[str, dict], elapsed: float, seeds: int) -> None:
    lines = [
        "# Idea 40 counterfactual experiment",
        "",
        f"Seeds: {seeds}. CPU seconds: {elapsed:.1f}.",
        "Graph: stochastic block model, no coordinates.",
        "Intervention: do(X := X + 1), holding confounders fixed.",
        "",
    ]
    titles = {
        "observed": "Observed confounding",
        "hidden": "Hidden confounding",
        "unconfounded": "No confounding",
    }
    for key, title in titles.items():
        lines += regime_block(title, blocks[key])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    runs = []
    for seed in range(args.seeds):
        for regime in ("observed", "hidden", "unconfounded"):
            rng = np.random.default_rng(10_000 + seed * 17 + {"observed": 0, "hidden": 1, "unconfounded": 2}[regime])
            result = run_regime(rng, regime=regime)
            result["seed"] = seed
            runs.append(result)
            mae_adj = result["scores"]["local_head_adjusted"]["mae_true"]
            mae_un = result["scores"]["local_head_unadjusted"]["mae_true"]
            print(
                f"seed {seed} {regime}: degree {result['mean_degree']:.2f}, "
                f"window {result['mean_window']:.1f}, purity {result['mean_purity']:.3f}, "
                f"local adj MAE {mae_adj:.3f}, local unadj MAE {mae_un:.3f}",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    blocks = {regime: summarize(runs, regime) for regime in ("observed", "hidden", "unconfounded")}
    payload = {
        "seeds": args.seeds,
        "elapsed_sec": elapsed,
        "regimes": blocks,
        "runs": runs,
    }
    (args.out / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(args.out / "summary.md", blocks, elapsed, args.seeds)
    print(f"elapsed {elapsed:.1f}s", flush=True)
    print((args.out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
