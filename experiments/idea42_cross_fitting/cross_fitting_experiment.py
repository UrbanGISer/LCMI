#!/usr/bin/env python3
"""Idea 42: dependence-adaptive cross-fitting for local linear-head slopes.

Non-spatial stochastic block model. No coordinates.
Compares ordinary random folds, fixed graph buffers, a global residual-range
buffer, and a node-wise buffer chosen from local residual CMI.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

N_COMM = 8
COMM_SIZE = 64
N = N_COMM * COMM_SIZE
P_IN = 0.10
P_OUT = 0.001
HEAD_HOP = 2
NUIS_HOP = 3
HOP_MAX = 3
NUIS_RIDGE = 1e-2
HEAD_RIDGE = 1e-3
N_FOLDS = 5
MIN_TRAIN = 8


def sbm(rng: np.random.Generator):
    labels = np.repeat(np.arange(N_COMM), COMM_SIZE)
    same = labels[:, None] == labels[None, :]
    prob = np.where(same, P_IN, P_OUT)
    tri = np.triu(rng.random((N, N)) < prob, 1)
    adj = tri | tri.T
    deg = adj.sum(1)
    for i in np.where(deg == 0)[0]:
        cand = np.where((labels == labels[i]) & (np.arange(N) != i))[0]
        j = int(rng.choice(cand))
        adj[i, j] = adj[j, i] = True
    return adj, labels


def hop_distances(adj: np.ndarray, cap: int = 8) -> np.ndarray:
    dist = np.full((N, N), 99, dtype=np.int16)
    np.fill_diagonal(dist, 0)
    reach = np.eye(N, dtype=bool)
    frontier = adj.copy()
    dist[adj] = 1
    reach |= adj
    step = adj.astype(np.int32)
    for h in range(2, cap + 1):
        frontier = (frontier.astype(np.int32) @ step) > 0
        new = frontier & ~reach
        if not np.any(new):
            break
        dist[new] = h
        reach |= frontier
    return dist


def diffuse(adj: np.ndarray, x: np.ndarray, steps: int) -> np.ndarray:
    deg = adj.sum(1).astype(np.float64)
    deg[deg == 0] = 1.0
    out = np.asarray(x, dtype=np.float64).copy()
    for _ in range(steps):
        out = 0.30 * out + 0.70 * (adj @ out) / deg
    sd = float(out.std())
    if sd < 1e-12:
        return out * 0.0
    return (out - out.mean()) / sd


def make_graph_data(rng: np.random.Generator, regime: str):
    adj, labels = sbm(rng)
    dist = hop_distances(adj)
    if regime == "hetero":
        long = labels >= (N_COMM // 2)
    elif regime == "homo_long":
        long = np.ones(N, dtype=bool)
    elif regime == "homo_short":
        long = np.zeros(N, dtype=bool)
    elif regime == "iid":
        long = np.zeros(N, dtype=bool)
    else:
        raise ValueError(regime)

    beta = np.where(labels % 2 == 0, 1.0, -1.0).astype(np.float64)
    raw_u = rng.normal(size=N)
    raw_e = rng.normal(size=N)
    if regime == "iid":
        u = (raw_u - raw_u.mean()) / raw_u.std()
        e = 0.55 * raw_e
    else:
        u_short = diffuse(adj, raw_u, 1)
        u_long = diffuse(adj, raw_u, 3)
        u = np.where(long, u_long, u_short)
        e = np.where(long, 0.90 * diffuse(adj, raw_e, 3), 0.50 * raw_e)
    z = u + rng.normal(scale=0.20, size=N)
    x = 0.80 * u + rng.normal(scale=0.60, size=N)
    y = beta * x + 1.2 * z + 0.5 * z * z + e
    return {
        "adj": adj,
        "labels": labels,
        "dist": dist,
        "z": z,
        "x": x,
        "y": y,
        "beta": beta,
        "long": long,
        "mean_degree": float(adj.sum(1).mean()),
    }


def design(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.column_stack([np.ones(z.shape[0]), z, z * z])


def ridge_fit_predict(X: np.ndarray, y: np.ndarray, x_te: np.ndarray, lam: float) -> float:
    xtx = X.T @ X
    # intercept unpenalized
    pen = np.full(X.shape[1], lam)
    pen[0] = 0.0
    xtx = xtx + np.diag(pen)
    try:
        beta = np.linalg.solve(xtx, X.T @ y)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(x_te @ beta)


def local_predict(i, train, dist, z, target):
    near = train & (dist[i] <= NUIS_HOP) & (dist[i] > 0)
    idx = np.where(near)[0]
    if idx.size < MIN_TRAIN:
        idx = np.where(train & (np.arange(N) != i))[0]
    if idx.size < 4:
        return float(target.mean())
    X = design(z[idx])
    return ridge_fit_predict(X, target[idx], design(z[i : i + 1])[0], NUIS_RIDGE)


def crossfit(dist, z, y, x, radius, folds):
    yhat = np.empty(N)
    xhat = np.empty(N)
    radius = np.asarray(radius, dtype=np.int16)
    for i in range(N):
        if folds is None:
            train = dist[i] > radius[i]
        else:
            train = (folds != folds[i]) & (dist[i] > radius[i])
        train[i] = False
        yhat[i] = local_predict(i, train, dist, z, y)
        xhat[i] = local_predict(i, train, dist, z, x)
    return y - yhat, x - xhat


def insample_residuals(dist, z, y, x):
    yhat = np.empty(N)
    xhat = np.empty(N)
    for i in range(N):
        train = np.ones(N, dtype=bool)
        train[i] = False
        yhat[i] = local_predict(i, train, dist, z, y)
        xhat[i] = local_predict(i, train, dist, z, x)
    return y - yhat, x - xhat


def local_slopes(dist, y_res, x_res, hop=HEAD_HOP):
    slopes = np.empty(N)
    for i in range(N):
        idx = np.where(dist[i] <= hop)[0]
        if idx.size < 5:
            idx = np.where((dist[i] <= hop + 1) & (dist[i] < 99))[0]
        xx = x_res[idx] - x_res[idx].mean()
        yy = y_res[idx] - y_res[idx].mean()
        slopes[i] = float(xx @ yy) / (float(xx @ xx) + HEAD_RIDGE)
    return slopes


def gaussian_cmi(rho: float) -> float:
    rho = float(np.clip(rho, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - rho * rho))


def pair_corr(dist, resid, hop, mask=None):
    ii, jj = np.where(np.triu(dist == hop, 1))
    if mask is not None:
        keep = mask[ii] & mask[jj]
        ii, jj = ii[keep], jj[keep]
    if ii.size < 8:
        return 0.0
    a = resid[ii]
    b = resid[jj]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def local_residual_cmi(dist, resid, window_hop=HEAD_HOP):
    cmi = np.zeros((N, HOP_MAX))
    for i in range(N):
        win = np.where(dist[i] <= window_hop)[0]
        sub = dist[np.ix_(win, win)]
        for h in range(1, HOP_MAX + 1):
            ii, jj = np.where(np.triu(sub == h, 1))
            if ii.size < 6:
                cmi[i, h - 1] = 0.0
                continue
            a = resid[win[ii]]
            b = resid[win[jj]]
            if a.std() < 1e-12 or b.std() < 1e-12:
                rho = 0.0
            else:
                rho = float(np.corrcoef(a, b)[0, 1])
            cmi[i, h - 1] = gaussian_cmi(rho)
    return cmi


def radius_from_cmi(cmi_row, thresh):
    r = 0
    while r < HOP_MAX and np.any(cmi_row[r:] > thresh):
        r += 1
    return r


def global_radius(dist, resid, thresh):
    cmi = np.array([gaussian_cmi(pair_corr(dist, resid, h)) for h in range(1, HOP_MAX + 1)])
    return radius_from_cmi(cmi, thresh), cmi


def permutation_threshold(dist, resid, rng, n_perm=4):
    vals = []
    for _ in range(n_perm):
        perm = rng.permutation(resid)
        cmi = local_residual_cmi(dist, perm)
        vals.append(cmi.ravel())
    vals = np.concatenate(vals)
    return float(max(np.quantile(vals, 0.95), 1e-4))


def local_predict_mse(dist, y, x, z, radius, folds):
    """Held-out local linear prediction MSE.

    The local head is y ~ 1 + x + z on permitted nodes in the hop window.
    Random folds leave graph neighbors of the held-out node eligible.
    A buffer removes those neighbors. This measures evaluation optimism,
    which is a different target from slope RMSE.
    """
    radius = np.asarray(radius, dtype=np.int16)
    se = []
    skipped = 0
    for i in range(N):
        if folds is None:
            eligible = dist[i] > radius[i]
        else:
            eligible = (folds != folds[i]) & (dist[i] > radius[i])
        idx = np.where(eligible & (dist[i] <= HEAD_HOP) & (dist[i] > 0))[0]
        if idx.size < 6:
            # A buffer at least as wide as the local window empties that window.
            # Fall back to the nearest eligible nodes so the held-out error stays defined.
            far = np.where(eligible & (dist[i] > 0) & (dist[i] < 99))[0]
            if far.size >= 6:
                order = np.argsort(dist[i, far], kind="mergesort")
                idx = far[order[: max(6, min(24, far.size))]]
            else:
                skipped += 1
                continue
        X = np.column_stack([np.ones(idx.size), x[idx], z[idx]])
        xtx = X.T @ X + np.diag([0.0, HEAD_RIDGE, HEAD_RIDGE])
        try:
            coef = np.linalg.solve(xtx, X.T @ y[idx])
        except np.linalg.LinAlgError:
            skipped += 1
            continue
        pred = float(coef[0] + coef[1] * x[i] + coef[2] * z[i])
        se.append((y[i] - pred) ** 2)
    mse = float(np.mean(se)) if se else float("nan")
    return {"pred_mse": mse, "pred_coverage": float(len(se) / N), "pred_skipped": skipped}


def slope_metrics(slopes, beta, long_mask):
    err = slopes - beta
    out = {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "mae": float(np.mean(np.abs(err))),
    }
    if long_mask.any() and (~long_mask).any():
        out["rmse_short"] = float(np.sqrt(np.mean(err[~long_mask] ** 2)))
        out["rmse_long"] = float(np.sqrt(np.mean(err[long_mask] ** 2)))
    return out


def evaluate_slopes(dist, y_res, x_res, beta, long_mask):
    slopes = local_slopes(dist, y_res, x_res)
    metrics = slope_metrics(slopes, beta, long_mask)
    pilot = y_res - slopes * x_res
    metrics["resid_rho_h1"] = pair_corr(dist, pilot, 1)
    metrics["resid_rho_h2"] = pair_corr(dist, pilot, 2)
    return metrics, slopes, pilot


def run_one(seed: int, regime: str):
    rng = np.random.default_rng(seed)
    data = make_graph_data(rng, regime)
    dist, z, x, y = data["dist"], data["z"], data["x"], data["y"]
    beta, long = data["beta"], data["long"]
    folds = rng.integers(0, N_FOLDS, size=N)

    methods = {}

    y_in, x_in = insample_residuals(dist, z, y, x)
    methods["insample"], _, _ = evaluate_slopes(dist, y_in, x_in, beta, long)
    methods["insample"].update(local_predict_mse(dist, y, x, z, np.zeros(N, dtype=np.int16), None))

    y_r, x_r = crossfit(dist, z, y, x, np.zeros(N, dtype=np.int16), folds)
    methods["random"], slope_rand, pilot = evaluate_slopes(dist, y_r, x_r, beta, long)
    methods["random"].update(local_predict_mse(dist, y, x, z, np.zeros(N, dtype=np.int16), folds))

    thresh = permutation_threshold(dist, pilot, rng)
    cmi = local_residual_cmi(dist, pilot)
    r_adapt = np.array([radius_from_cmi(cmi[i], thresh) for i in range(N)], dtype=np.int16)
    r_global, global_cmi = global_radius(dist, pilot, thresh)

    for rfix in (1, 2, 3):
        rad = np.full(N, rfix, dtype=np.int16)
        yy, xx = crossfit(dist, z, y, x, rad, folds=None)
        methods[f"fixed{rfix}"], _, _ = evaluate_slopes(dist, yy, xx, beta, long)
        methods[f"fixed{rfix}"].update(local_predict_mse(dist, y, x, z, rad, None))

    rad_g = np.full(N, r_global, dtype=np.int16)
    yy, xx = crossfit(dist, z, y, x, rad_g, folds=None)
    methods["global_range"], _, _ = evaluate_slopes(dist, yy, xx, beta, long)
    methods["global_range"].update(local_predict_mse(dist, y, x, z, rad_g, None))

    yy, xx = crossfit(dist, z, y, x, r_adapt, folds=None)
    methods["adaptive"], _, _ = evaluate_slopes(dist, yy, xx, beta, long)
    methods["adaptive"].update(local_predict_mse(dist, y, x, z, r_adapt, None))

    # oracle: short dependence -> exclude hop 1; long -> exclude hops 1..2
    if regime == "iid":
        r_or = np.zeros(N, dtype=np.int16)
    elif regime == "homo_short":
        r_or = np.ones(N, dtype=np.int16)
    elif regime == "homo_long":
        r_or = np.full(N, 2, dtype=np.int16)
    else:
        r_or = np.where(long, 2, 1).astype(np.int16)
    yy, xx = crossfit(dist, z, y, x, r_or, folds=None)
    methods["oracle"], _, _ = evaluate_slopes(dist, yy, xx, beta, long)
    methods["oracle"].update(local_predict_mse(dist, y, x, z, r_or, None))

    # best fixed buffer on this seed's true slopes: diagnostic upper baseline, not deployable
    fixed_rmses = {r: methods[f"fixed{r}"]["rmse"] for r in (1, 2, 3)}
    best_r = min(fixed_rmses, key=fixed_rmses.get)

    window_same = float(np.mean([
        np.mean(data["labels"][dist[i] <= HEAD_HOP] == data["labels"][i]) for i in range(N)
    ]))
    return {
        "seed": seed,
        "regime": regime,
        "mean_degree": data["mean_degree"],
        "window_purity": window_same,
        "thresh": thresh,
        "r_global": int(r_global),
        "global_cmi": [float(v) for v in global_cmi],
        "r_adapt_mean": float(r_adapt.mean()),
        "r_adapt_short": float(r_adapt[~long].mean()) if (~long).any() else None,
        "r_adapt_long": float(r_adapt[long].mean()) if long.any() else None,
        "cmi_short": [float(cmi[~long, h].mean()) for h in range(HOP_MAX)] if (~long).any() else None,
        "cmi_long": [float(cmi[long, h].mean()) for h in range(HOP_MAX)] if long.any() else None,
        "best_fixed_r": int(best_r),
        "methods": methods,
    }


def paired_t(a, b):
    d = np.asarray(a) - np.asarray(b)
    n = d.size
    if n < 2 or np.allclose(d.std(ddof=1), 0):
        return float(d.mean()), float("nan")
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(n)))
    return float(d.mean()), t


def summarize(rows):
    methods = list(rows[0]["methods"].keys())
    summary = {"n_seeds": len(rows), "regime": rows[0]["regime"], "methods": {}}
    for m in methods:
        rmses = np.array([row["methods"][m]["rmse"] for row in rows])
        summary["methods"][m] = {
            "rmse_mean": float(rmses.mean()),
            "rmse_sd": float(rmses.std(ddof=1)) if len(rows) > 1 else 0.0,
            "bias_mean": float(np.mean([row["methods"][m]["bias"] for row in rows])),
            "resid_rho_h1": float(np.mean([row["methods"][m]["resid_rho_h1"] for row in rows])),
            "resid_rho_h2": float(np.mean([row["methods"][m]["resid_rho_h2"] for row in rows])),
            "pred_mse": float(np.nanmean([row["methods"][m]["pred_mse"] for row in rows])),
            "pred_coverage": float(np.mean([row["methods"][m]["pred_coverage"] for row in rows])),
        }
        if "rmse_short" in rows[0]["methods"][m]:
            summary["methods"][m]["rmse_short"] = float(np.mean([row["methods"][m]["rmse_short"] for row in rows]))
            summary["methods"][m]["rmse_long"] = float(np.mean([row["methods"][m]["rmse_long"] for row in rows]))
    adapt = [row["methods"]["adaptive"]["rmse"] for row in rows]
    for base in ("random", "fixed1", "fixed2", "fixed3", "global_range", "oracle", "insample"):
        delta, tstat = paired_t(adapt, [row["methods"][base]["rmse"] for row in rows])
        summary[f"adaptive_minus_{base}"] = {"delta": delta, "t": tstat}
    # known buffer correction: best of fixed/global vs random
    buf = []
    for row in rows:
        cand = [row["methods"][k]["rmse"] for k in ("fixed1", "fixed2", "fixed3", "global_range")]
        buf.append(min(cand))
    delta, tstat = paired_t(buf, [row["methods"]["random"]["rmse"] for row in rows])
    summary["best_buffer_minus_random"] = {"delta": delta, "t": tstat}
    delta, tstat = paired_t(adapt, buf)
    summary["adaptive_minus_best_buffer"] = {"delta": delta, "t": tstat}
    summary["r_adapt_mean"] = float(np.mean([row["r_adapt_mean"] for row in rows]))
    short_vals = [row["r_adapt_short"] for row in rows if row["r_adapt_short"] is not None]
    long_vals = [row["r_adapt_long"] for row in rows if row["r_adapt_long"] is not None]
    summary["r_adapt_short"] = float(np.mean(short_vals)) if short_vals else None
    summary["r_adapt_long"] = float(np.mean(long_vals)) if long_vals else None
    summary["r_global_mean"] = float(np.mean([row["r_global"] for row in rows]))
    summary["mean_degree"] = float(np.mean([row["mean_degree"] for row in rows]))
    summary["window_purity"] = float(np.mean([row["window_purity"] for row in rows]))
    summary["thresh_mean"] = float(np.mean([row["thresh"] for row in rows]))
    return summary


def write_markdown(path: Path, summaries, elapsed):
    lines = [
        "# Idea 42 experiment summary",
        "",
        f"CPU seconds: {elapsed:.1f}",
        "",
    ]
    for summary in summaries:
        lines.append(f"## regime `{summary['regime']}` ({summary['n_seeds']} seeds)")
        lines.append("")
        lines.append(
            f"mean degree {summary['mean_degree']:.2f}, "
            f"hop-{HEAD_HOP} window purity {summary['window_purity']:.3f}, "
            f"adaptive radius mean {summary['r_adapt_mean']:.2f}, "
            f"global radius mean {summary['r_global_mean']:.2f}"
        )
        lines.append("")
        lines.append("| method | slope RMSE | residual rho hop1 | residual rho hop2 | held-out local MSE | coverage |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, m in summary["methods"].items():
            lines.append(
                f"| {name} | {m['rmse_mean']:.3f} ± {m['rmse_sd']:.3f} | "
                f"{m['resid_rho_h1']:.3f} | {m['resid_rho_h2']:.3f} | "
                f"{m['pred_mse']:.3f} | {m['pred_coverage']:.3f} |"
            )
        lines.append("")
        for key in (
            "adaptive_minus_random",
            "adaptive_minus_global_range",
            "adaptive_minus_best_buffer",
            "best_buffer_minus_random",
            "adaptive_minus_oracle",
        ):
            item = summary[key]
            lines.append(f"- {key}: delta {item['delta']:+.3f}, t {item['t']:.2f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=42000)
    parser.add_argument(
        "--regimes",
        default="hetero,homo_short,homo_long,iid",
        help="comma-separated regimes",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    all_rows = []
    summaries = []
    for regime in [r.strip() for r in args.regimes.split(",") if r.strip()]:
        rows = []
        for s in range(args.seeds):
            row = run_one(args.seed0 + s, regime)
            rows.append(row)
            rmse = row["methods"]
            print(
                f"{regime} seed {row['seed']} "
                f"rand {rmse['random']['rmse']:.3f} "
                f"fix1 {rmse['fixed1']['rmse']:.3f} "
                f"fix2 {rmse['fixed2']['rmse']:.3f} "
                f"glob {rmse['global_range']['rmse']:.3f} "
                f"adap {rmse['adaptive']['rmse']:.3f} "
                f"rA {row['r_adapt_mean']:.2f} rG {row['r_global']} "
                f"thr {row['thresh']:.3f}",
                flush=True,
            )
        summaries.append(summarize(rows))
        all_rows.extend(rows)
    elapsed = time.time() - t0
    payload = {"elapsed_sec": elapsed, "summaries": summaries, "runs": all_rows}
    (args.out / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(args.out / "summary.md", summaries, elapsed)
    print(f"elapsed {elapsed:.1f}s")
    print((args.out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
