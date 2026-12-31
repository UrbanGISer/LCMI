#!/usr/bin/env python3
"""Idea 46: globally consistent local linear heads on a non-spatial graph.

Locality is a graph-hop window. There are no coordinates.
The question is whether a global consistency penalty recovers local slopes
better than independent local heads when each window is small, without
washing out a true slope contrast.

Methods
-------
independent : ridge linear head inside each graph window
global      : one ridge head on the whole graph
laplacian   : node-wise heads, penalty lambda * sum_(i,j in E) ||theta_i - theta_j||^2
overlap     : same heads, penalty only where the two window densities of x overlap
adaptive    : Laplacian with edge weights that fall when independent slopes disagree
fused       : Laplacian pre-smooth, then one scalar fusion strength chosen by prediction CV

lambda is chosen by 2-fold prediction CV. True slopes are not used for selection.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import ttest_rel


P = 3  # intercept, x, z
RIDGE = 1e-3
WINDOW = 16
N_PER_COMM = 60
N_COMM = 6
LAMBDAS = np.array([0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
X_GRID = np.linspace(-2.6, 2.6, 33)
Z_GRID = np.array([-0.8, 0.0, 0.8])


def make_sbm(rng: np.random.Generator) -> tuple[np.ndarray, sparse.csr_matrix, np.ndarray]:
    labels = np.repeat(np.arange(N_COMM), N_PER_COMM)
    n = labels.size
    same = labels[:, None] == labels[None, :]
    # Dense inside a community, rare across communities, so a 16-node hop
    # window stays inside one planted mechanism. Scarcity is the window size.
    p = np.where(same, 0.42, 0.0015)
    upper = rng.random((n, n)) < p
    adj = np.triu(upper, 1)
    adj = adj + adj.T
    # keep the graph connected enough for hop windows: add a ring of community bridges
    for c in range(N_COMM):
        a = c * N_PER_COMM
        b = ((c + 1) % N_COMM) * N_PER_COMM
        adj[a, b] = adj[b, a] = 1
    np.fill_diagonal(adj, 0)
    graph = sparse.csr_matrix(adj.astype(np.float64))
    return labels, graph, adj


def hop_windows(adj: np.ndarray, window: int) -> np.ndarray:
    """For each node, the `window` nearest nodes by hop distance, then index."""
    n = adj.shape[0]
    neigh = [np.flatnonzero(adj[i]) for i in range(n)]
    out = np.empty((n, window), dtype=np.int32)
    for i in range(n):
        seen = {i}
        order = [i]
        frontier = [i]
        while frontier and len(order) < window:
            nxt = []
            for u in frontier:
                for v in neigh[u]:
                    iv = int(v)
                    if iv not in seen:
                        seen.add(iv)
                        order.append(iv)
                        nxt.append(iv)
                        if len(order) >= window:
                            break
                if len(order) >= window:
                    break
            frontier = nxt
        if len(order) < window:
            # disconnected remainder: fill by index distance, deterministic
            for v in range(n):
                if v not in seen:
                    order.append(v)
                    if len(order) >= window:
                        break
        out[i] = np.asarray(order[:window], dtype=np.int32)
    return out


def design(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(x.size), x, z])


def window_grams(phi: np.ndarray, y: np.ndarray, windows: np.ndarray, mask: np.ndarray | None):
    n = windows.shape[0]
    grams = np.zeros((n, P, P))
    rhs = np.zeros((n, P))
    counts = np.zeros(n, dtype=np.int32)
    eye = np.eye(P)
    eye[0, 0] = 0.0  # do not ridge the intercept
    for i in range(n):
        idx = windows[i]
        if mask is not None:
            idx = idx[mask[idx]]
        if idx.size < P + 1:
            # fall back to any observed rows so the head stays defined
            pool = np.flatnonzero(mask) if mask is not None else np.arange(y.size)
            idx = pool[: max(P + 1, min(WINDOW, pool.size))]
        ph = phi[idx]
        grams[i] = ph.T @ ph + RIDGE * eye
        rhs[i] = ph.T @ y[idx]
        counts[i] = idx.size
    return grams, rhs, counts


def independent_heads(grams: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    theta = np.empty_like(rhs)
    for i in range(rhs.shape[0]):
        theta[i] = np.linalg.solve(grams[i], rhs[i])
    return theta


def global_head(phi: np.ndarray, y: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is not None:
        phi = phi[mask]
        y = y[mask]
    eye = np.eye(P)
    eye[0, 0] = 0.0
    gram = phi.T @ phi + RIDGE * eye
    coef = np.linalg.solve(gram, phi.T @ y)
    return np.repeat(coef[None, :], y.size if mask is None else mask.size, axis=0)


def edges_from_adj(adj: np.ndarray) -> np.ndarray:
    ii, jj = np.nonzero(np.triu(adj, 1))
    return np.column_stack([ii, jj]).astype(np.int32)


def solve_quadratic(grams: np.ndarray, rhs: np.ndarray, edges: np.ndarray, blocks: np.ndarray, lam: float) -> np.ndarray:
    """blocks[e] is the  P x P  penalty matrix for that edge, already including weight."""
    n = grams.shape[0]
    if lam <= 0:
        return independent_heads(grams, rhs)
    n_edge = edges.shape[0]
    nnz = n * P * P + n_edge * 4 * P * P
    rows = np.empty(nnz, dtype=np.int32)
    cols = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=np.float64)
    cursor = 0
    for i in range(n):
        for a in range(P):
            for b in range(P):
                rows[cursor] = i * P + a
                cols[cursor] = i * P + b
                data[cursor] = grams[i, a, b]
                cursor += 1
    for e in range(n_edge):
        i = int(edges[e, 0])
        j = int(edges[e, 1])
        m = lam * blocks[e]
        for a in range(P):
            for b in range(P):
                val = m[a, b]
                ia = i * P + a
                ib = i * P + b
                ja = j * P + a
                jb = j * P + b
                rows[cursor:cursor + 4] = (ia, ja, ia, ja)
                cols[cursor:cursor + 4] = (ib, jb, jb, ib)
                data[cursor:cursor + 4] = (val, val, -val, -val)
                cursor += 4
    mat = sparse.coo_matrix((data[:cursor], (rows[:cursor], cols[:cursor])), shape=(n * P, n * P)).tocsc()
    sol = spsolve(mat, rhs.reshape(-1))
    return sol.reshape(n, P)


def laplacian_blocks(n_edges: int, weights: np.ndarray | None = None) -> np.ndarray:
    blocks = np.repeat(np.eye(P)[None, :, :], n_edges, axis=0)
    if weights is not None:
        blocks *= weights[:, None, None]
    return blocks


def overlap_blocks(x: np.ndarray, windows: np.ndarray, edges: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Penalty matrix for agreement of the linear head on overlapping x support.

    Density of x is a Gaussian KDE on the window. z is integrated on a small grid
    with equal weight, because the planted z distribution does not shift.
    """
    n = windows.shape[0]
    dens = np.zeros((n, X_GRID.size))
    bw = 0.35
    for i in range(n):
        idx = windows[i]
        if mask is not None:
            idx = idx[mask[idx]]
            if idx.size == 0:
                idx = windows[i]
        # KDE
        diff = (X_GRID[None, :] - x[idx][:, None]) / bw
        dens[i] = np.exp(-0.5 * diff * diff).mean(axis=0)
    dx = float(X_GRID[1] - X_GRID[0])
    blocks = np.zeros((edges.shape[0], P, P))
    # feature outer products on the (x, z) grid, shared by every edge
    phis = []
    for xv in X_GRID:
        for zv in Z_GRID:
            phis.append(np.array([1.0, xv, zv]))
    phis = np.asarray(phis)  # (Gx * Gz, P)
    for e, (i, j) in enumerate(edges):
        w = np.minimum(dens[i], dens[j])
        mass = float(w.sum() * dx)
        if mass < 1e-8:
            continue
        acc = np.zeros((P, P))
        # each x grid point carries weight w(x) * dx / |Z_GRID|
        for g, xv_w in enumerate(w):
            if xv_w <= 0:
                continue
            base = g * Z_GRID.size
            for t in range(Z_GRID.size):
                ph = phis[base + t]
                acc += (xv_w * dx / Z_GRID.size) * np.outer(ph, ph)
        blocks[e] = acc
    return blocks


def adaptive_weights(edges: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    gap = np.abs(slopes[edges[:, 0]] - slopes[edges[:, 1]])
    scale = float(np.median(gap) + 1e-6)
    return np.exp(-0.5 * (gap / scale) ** 2)


def predict_mse(theta: np.ndarray, phi: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    pred = np.sum(theta[mask] * phi[mask], axis=1)
    err = pred - y[mask]
    return float(np.mean(err * err))


def slope_rmse(theta: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((theta[:, 1] - truth) ** 2)))


def contrast(theta: np.ndarray, labels: np.ndarray, high: set[int], low: set[int]) -> float:
    slopes = theta[:, 1]
    hi = slopes[np.isin(labels, list(high))]
    lo = slopes[np.isin(labels, list(low))]
    return float(hi.mean() - lo.mean())


def select_lambda(score_fn, lambdas: np.ndarray) -> tuple[float, float]:
    best_lam = float(lambdas[0])
    best = np.inf
    for lam in lambdas:
        score = score_fn(float(lam))
        if score < best - 1e-12:
            best = score
            best_lam = float(lam)
    return best_lam, best


def fit_penalized(grams, rhs, edges, blocks, lam):
    return solve_quadratic(grams, rhs, edges, blocks, lam)


def run_scenario(name: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    labels, graph, adj = make_sbm(rng)
    n = labels.size
    windows = hop_windows(adj, WINDOW)
    edges = edges_from_adj(adj)
    z = rng.normal(size=n)
    noise = rng.normal(scale=0.70, size=n)

    if name == "linear_homo":
        x = rng.normal(size=n)
        slope = np.full(n, 1.0)
        y = 0.4 + slope * x + 0.55 * z + noise
        high, low = {0, 2, 4}, {1, 3, 5}
        true_contrast = 0.0
    elif name == "linear_hetero":
        x = rng.normal(size=n)
        slope = np.where(np.isin(labels, [0, 2, 4]), 1.25, -0.75)
        y = 0.4 + slope * x + 0.55 * z + noise
        high, low = {0, 2, 4}, {1, 3, 5}
        true_contrast = 2.0
    elif name == "curve_shift":
        # same nonlinear curve everywhere; communities see different x ranges
        mean = np.where(np.isin(labels, [0, 2, 4]), -0.85, 0.85)
        x = rng.normal(loc=mean, scale=0.48)
        slope = np.full(n, np.nan)  # filled from the window linear projection
        y = x + 0.90 * x * x + 0.55 * z + noise
        high, low = {1, 3, 5}, {0, 2, 4}  # right support has the larger local slope
        true_contrast = None
    else:
        raise ValueError(name)

    phi = design(x, z)
    # Planted slope when the response is linear. When the shared curve is
    # nonlinear, the local linear slope is the community projection of that
    # curve: windows inside one community see the same x range, and the
    # realized window slope still jitters with the sampled x.
    window_truth = None
    if name == "curve_shift":
        mu = x + 0.90 * x * x + 0.55 * z
        truth = np.empty(n)
        for c in range(N_COMM):
            idx = np.flatnonzero(labels == c)
            coef = np.linalg.lstsq(phi[idx], mu[idx], rcond=None)[0]
            truth[idx] = coef[1]
        window_truth = np.empty(n)
        for i in range(n):
            idx = windows[i]
            coef = np.linalg.lstsq(phi[idx], mu[idx], rcond=None)[0]
            window_truth[i] = coef[1]
        true_contrast = contrast(
            np.column_stack([np.zeros(n), truth, np.zeros(n)]), labels, high, low
        )
    else:
        truth = slope

    # 2-fold prediction CV for lambda. Graph and features stay visible; labels do not.
    fold = np.arange(n) % 2
    grams_full, rhs_full, counts = window_grams(phi, y, windows, None)

    def cv_mse(method: str, lam: float) -> float:
        mses = []
        for f in (0, 1):
            train = fold != f
            valid = ~train
            grams, rhs, _ = window_grams(phi, y, windows, train)
            if method == "independent":
                theta = independent_heads(grams, rhs)
            elif method == "global":
                coef_theta = global_head(phi, y, train)
                # global_head repeats the coefficient; rebuild length n
                theta = np.repeat(coef_theta[:1], n, axis=0)
            elif method == "laplacian":
                theta = fit_penalized(grams, rhs, edges, laplacian_blocks(edges.shape[0]), lam)
            elif method == "overlap":
                blocks = overlap_blocks(x, windows, edges, train)
                theta = fit_penalized(grams, rhs, edges, blocks, lam)
            elif method == "adaptive":
                base = independent_heads(grams, rhs)
                w = adaptive_weights(edges, base[:, 1])
                theta = fit_penalized(grams, rhs, edges, laplacian_blocks(edges.shape[0], w), lam)
            else:
                raise ValueError(method)
            mses.append(predict_mse(theta, phi, y, valid))
        return float(np.mean(mses))

    chosen = {}
    # independent and global ignore lambda
    chosen["independent"] = 0.0
    chosen["global"] = 0.0
    for method in ("laplacian", "overlap", "adaptive"):
        lam, _ = select_lambda(lambda lam, method=method: cv_mse(method, lam), LAMBDAS)
        chosen[method] = lam

    ind = independent_heads(grams_full, rhs_full)
    glob_coef = np.linalg.solve(
        phi.T @ phi + RIDGE * np.diag([0.0, 1.0, 1.0]),
        phi.T @ y,
    )
    glob = np.repeat(glob_coef[None, :], n, axis=0)
    lap = fit_penalized(grams_full, rhs_full, edges, laplacian_blocks(edges.shape[0]), chosen["laplacian"])
    ov_blocks = overlap_blocks(x, windows, edges, None)
    ov = fit_penalized(grams_full, rhs_full, edges, ov_blocks, chosen["overlap"])
    adap_w = adaptive_weights(edges, ind[:, 1])
    adap = fit_penalized(
        grams_full, rhs_full, edges, laplacian_blocks(edges.shape[0], adap_w), chosen["adaptive"]
    )

    # fused: smooth independent slopes with a CV-chosen Laplacian step on the coefficient field.
    # This is the cheap "smooth the local heads" baseline, distinct from the joint penalty.
    def fused_theta(alpha: float, grams, rhs) -> np.ndarray:
        base = independent_heads(grams, rhs)
        if alpha <= 0:
            return base
        # (I + alpha L) smoothed coefficients, intercept included
        deg = adj.sum(axis=1)
        lap_mat = sparse.diags(deg.astype(np.float64)) - sparse.csr_matrix(adj, dtype=np.float64)
        system = sparse.eye(n) + alpha * lap_mat
        out = np.empty_like(base)
        for k in range(P):
            out[:, k] = spsolve(system.tocsc(), base[:, k])
        return out

    def fused_cv(alpha: float) -> float:
        mses = []
        for f in (0, 1):
            train = fold != f
            valid = ~train
            grams, rhs, _ = window_grams(phi, y, windows, train)
            theta = fused_theta(alpha, grams, rhs)
            mses.append(predict_mse(theta, phi, y, valid))
        return float(np.mean(mses))

    alphas = np.array([0.0, 0.05, 0.15, 0.4, 1.0, 2.5, 6.0])
    alpha, _ = select_lambda(fused_cv, alphas)
    fused = fused_theta(alpha, grams_full, rhs_full)
    chosen["fused"] = float(alpha)

    purity = float(np.mean(labels[windows] == labels[:, None]))
    same_edge = labels[edges[:, 0]] == labels[edges[:, 1]]
    traces = np.array([float(np.trace(ov_blocks[e])) for e in range(edges.shape[0])])
    overlap_within = float(traces[same_edge].mean()) if np.any(same_edge) else float("nan")
    overlap_cross = float(traces[~same_edge].mean()) if np.any(~same_edge) else float("nan")

    methods = {
        "independent": ind,
        "global": glob,
        "laplacian": lap,
        "overlap": ov,
        "adaptive": adap,
        "fused": fused,
    }
    out = {
        "scenario": name,
        "seed": seed,
        "n": n,
        "edges": int(edges.shape[0]),
        "mean_degree": float(adj.sum() / n),
        "window": WINDOW,
        "window_purity": purity,
        "mean_window_count": float(counts.mean()),
        "overlap_within": overlap_within,
        "overlap_cross": overlap_cross,
        "cross_edges": int((~same_edge).sum()),
        "true_contrast": float(true_contrast),
        "lambda": chosen,
        "methods": {},
    }
    for method, theta in methods.items():
        item = {
            "slope_rmse": slope_rmse(theta, truth),
            "contrast": contrast(theta, labels, high, low),
            "slope_sd": float(theta[:, 1].std()),
        }
        if window_truth is not None:
            item["window_slope_rmse"] = slope_rmse(theta, window_truth)
        out["methods"][method] = item
    return out


def summarize(rows: list[dict]) -> dict:
    scenarios = sorted({r["scenario"] for r in rows})
    methods = ["independent", "global", "laplacian", "overlap", "adaptive", "fused"]
    summary = {}
    for sc in scenarios:
        sub = [r for r in rows if r["scenario"] == sc]
        block = {
            "seeds": len(sub),
            "window_purity": float(np.mean([r["window_purity"] for r in sub])),
            "mean_degree": float(np.mean([r["mean_degree"] for r in sub])),
            "true_contrast": float(np.mean([r["true_contrast"] for r in sub])),
            "overlap_within": float(np.mean([r["overlap_within"] for r in sub])),
            "overlap_cross": float(np.mean([r["overlap_cross"] for r in sub])),
            "cross_edges": float(np.mean([r["cross_edges"] for r in sub])),
            "methods": {},
            "paired": {},
        }
        for method in methods:
            rmse = np.array([r["methods"][method]["slope_rmse"] for r in sub])
            contr = np.array([r["methods"][method]["contrast"] for r in sub])
            lams = [r["lambda"].get(method, 0.0) for r in sub]
            item = {
                "slope_rmse_mean": float(rmse.mean()),
                "slope_rmse_sd": float(rmse.std(ddof=1)),
                "contrast_mean": float(contr.mean()),
                "contrast_sd": float(contr.std(ddof=1)),
                "lambda_median": float(np.median(lams)),
            }
            if "window_slope_rmse" in sub[0]["methods"][method]:
                win = np.array([r["methods"][method]["window_slope_rmse"] for r in sub])
                item["window_slope_rmse_mean"] = float(win.mean())
                item["window_slope_rmse_sd"] = float(win.std(ddof=1))
            block["methods"][method] = item
        base = np.array([r["methods"]["independent"]["slope_rmse"] for r in sub])
        for method in methods:
            if method == "independent":
                continue
            other = np.array([r["methods"][method]["slope_rmse"] for r in sub])
            # positive delta means the method has lower RMSE than independent
            delta = base - other
            if len(sub) >= 2 and np.std(delta) > 0:
                stat = ttest_rel(base, other)
                t_stat = float(stat.statistic)
                p_val = float(stat.pvalue)
            else:
                t_stat = float("nan")
                p_val = float("nan")
            block["paired"][method] = {
                "rmse_drop_vs_independent": float(delta.mean()),
                "t": t_stat,
                "p": p_val,
            }
        # overlap versus laplacian
        lap = np.array([r["methods"]["laplacian"]["slope_rmse"] for r in sub])
        ov = np.array([r["methods"]["overlap"]["slope_rmse"] for r in sub])
        if len(sub) >= 2 and np.std(lap - ov) > 0:
            stat = ttest_rel(lap, ov)
            block["paired"]["overlap_vs_laplacian"] = {
                "rmse_drop": float((lap - ov).mean()),
                "t": float(stat.statistic),
                "p": float(stat.pvalue),
            }
        summary[sc] = block
    return summary


def write_summary_md(summary: dict, path: Path, elapsed: float) -> None:
    lines = [
        "# Idea 46 experiment summary",
        "",
        f"CPU seconds: {elapsed:.1f}",
        "",
    ]
    for sc, block in summary.items():
        lines.append(f"## {sc}")
        lines.append("")
        lines.append(
            f"seeds={block['seeds']}, window purity={block['window_purity']:.3f}, "
            f"mean degree={block['mean_degree']:.2f}, true contrast={block['true_contrast']:.3f}, "
            f"overlap within={block['overlap_within']:.3f}, overlap cross={block['overlap_cross']:.3f}, "
            f"cross edges={block['cross_edges']:.1f}"
        )
        lines.append("")
        lines.append("| method | slope RMSE | contrast | median lambda | RMSE drop vs independent | t |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for method, m in block["methods"].items():
            if method == "independent":
                drop, t_stat = "—", "—"
            else:
                pair = block["paired"][method]
                drop = f"{pair['rmse_drop_vs_independent']:.3f}"
                t_stat = f"{pair['t']:.2f}"
            extra = ""
            if "window_slope_rmse_mean" in m:
                extra = f" windowRMSE={m['window_slope_rmse_mean']:.3f}"
            lines.append(
                f"| {method} | {m['slope_rmse_mean']:.3f} ± {m['slope_rmse_sd']:.3f} | "
                f"{m['contrast_mean']:.3f} ± {m['contrast_sd']:.3f} | {m['lambda_median']:.3g} | {drop} | {t_stat} |{extra}"
            )
        if "overlap_vs_laplacian" in block["paired"]:
            pair = block["paired"]["overlap_vs_laplacian"]
            lines.append("")
            lines.append(
                f"overlap vs laplacian RMSE drop: {pair['rmse_drop']:.3f}, t={pair['t']:.2f}"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--scenarios", default="linear_homo,linear_hetero,curve_shift")
    parser.add_argument("--seed0", type=int, default=46)
    args = parser.parse_args()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    t0 = time.time()
    rows = []
    for seed in range(args.seed0, args.seed0 + args.seeds):
        for sc in scenarios:
            row = run_scenario(sc, seed)
            rows.append(row)
            brief = {m: round(row["methods"][m]["slope_rmse"], 3) for m in row["methods"]}
            print(f"seed={seed} {sc} purity={row['window_purity']:.3f} rmse={brief} lam={row['lambda']}", flush=True)
    elapsed = time.time() - t0
    summary = summarize(rows)
    (out_dir / "runs.json").write_text(json.dumps(rows, indent=2))
    (out_dir / "aggregate.json").write_text(json.dumps(summary, indent=2))
    write_summary_md(summary, out_dir / "summary.md", elapsed)
    print(f"elapsed_sec={elapsed:.1f}")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
