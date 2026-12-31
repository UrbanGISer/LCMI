#!/usr/bin/env python3
"""Idea #85 — Local Response Function Editing.

Question
--------
After one region's labels reveal that the local response has flipped, can a
local edit change that region's estimated response while leaving other nodes'
estimates stable?

The model is the quadratic graph smoother that the idea names as its analytic
base: node-wise intercept and slope, Laplacian penalty, fixed design. New labels
enter only as a changed right-hand side. Three updates:

  full_retrain   re-solve the smoother on the revised labels
  naive_local    refit a local window on the revised region only, paste those
                 coefficients back, leave every other node untouched
  local_edit     equality-constrained minimum-energy update (KKT) that forces
                 the region's intercept and slope to the same window targets
  local_edit_r   the same KKT update, but coefficients farther than radius r
                 from the region are frozen

A shared linear model is the contrast in which a local label change moves every
node's response, because the slope is one global parameter.

CPU. Writes results/summary.md and results/runs.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.stats import ttest_rel


# ---------------------------------------------------------------------------
# Graph and data
# ---------------------------------------------------------------------------

def grid_graph(side: int):
    n = side * side
    rows, cols, data = [], [], []
    for r in range(side):
        for c in range(side):
            i = r * side + c
            if c + 1 < side:
                rows.extend((i, i + 1))
                cols.extend((i + 1, i))
                data.extend((1.0, 1.0))
            if r + 1 < side:
                rows.extend((i, i + side))
                cols.extend((i + side, i))
                data.extend((1.0, 1.0))
    A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sparse.diags(deg) - A
    xs = np.linspace(0.0, 1.0, side)
    uu, vv = np.meshgrid(xs, xs, indexing="xy")
    # meshgrid xy: u varies along columns, v along rows. Node index is
    # r * side + c, and meshgrid ravel is row-major, matching that index.
    return L.tocsr(), uu.ravel(), vv.ravel(), n


def region_mask(u, v, center, radius):
    return (u - center[0]) ** 2 + (v - center[1]) ** 2 <= radius ** 2


def bfs_distance(L, sources):
    """Unweighted graph distance from the nearest source. sources is a boolean mask."""
    n = L.shape[0]
    dist = np.full(n, n + 1, dtype=np.int32)
    frontier = np.flatnonzero(sources)
    dist[frontier] = 0
    # Adjacency from the Laplacian off-diagonal.
    A = (-L).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    seen = sources.copy()
    depth = 0
    while frontier.size:
        depth += 1
        nxt = []
        for i in frontier:
            start, end = A.indptr[i], A.indptr[i + 1]
            for j in A.indices[start:end]:
                if not seen[j]:
                    seen[j] = True
                    dist[j] = depth
                    nxt.append(j)
        frontier = np.asarray(nxt, dtype=np.int32)
    return dist


def make_labels(u, v, rng, noise, flipped):
    """Smooth positive slope, constant -1 inside the edit region when flipped."""
    n = u.size
    x = rng.normal(size=n)
    intercept = 0.25 * v
    slope = 0.85 + 0.45 * u
    region = region_mask(u, v, (0.72, 0.46), 0.13)
    if flipped:
        slope = slope.copy()
        slope[region] = -1.0
    y = intercept + slope * x + noise * rng.normal(size=n)
    return x, y, intercept, slope, region


# ---------------------------------------------------------------------------
# Quadratic smoother
# ---------------------------------------------------------------------------

def pack(intercept, slope):
    return np.concatenate([intercept, slope])


def unpack(theta, n):
    return theta[:n], theta[n:]


def build_hessian(L, x, lam, ridge):
    """Hessian of sum (y - a - b x)^2 + lam (a' L a + b' L b) + ridge ||.||^2.

    The factor 1/2 is omitted consistently; only ratios matter for the solve
    and for the KKT update.
    """
    n = x.size
    # Data term: for each node, [[1, x], [x, x^2]].
    ii = np.arange(n)
    data_aa = sparse.csr_matrix((np.ones(n), (ii, ii)), shape=(n, n))
    data_ab = sparse.csr_matrix((x, (ii, ii)), shape=(n, n))
    data_bb = sparse.csr_matrix((x * x, (ii, ii)), shape=(n, n))
    pen = lam * L + ridge * sparse.eye(n, format="csr")
    top = sparse.hstack([data_aa + pen, data_ab], format="csr")
    bot = sparse.hstack([data_ab, data_bb + pen], format="csr")
    return sparse.vstack([top, bot], format="csc")


def rhs_from_labels(x, y):
    return np.concatenate([y, x * y])


def fit_smoother(lu, x, y):
    return lu.solve(rhs_from_labels(x, y))


def local_window_fit(u, v, x, y, nodes, bandwidth, ridge=1e-3, support=None):
    """Gaussian-window WLS of y on [1, x] at each requested node.

    If ``support`` is given, only those nodes enter the window. The edit uses
    the revised region as support, so the target response is not shrunk back
    toward the unchanged exterior.

    Returns intercept and slope arrays aligned with ``nodes``.
    """
    intercept = np.empty(nodes.size)
    slope = np.empty(nodes.size)
    if support is None:
        support = np.ones(u.size, dtype=bool)
    for k, i in enumerate(nodes):
        du = u - u[i]
        dv = v - v[i]
        w = np.exp(-0.5 * (du * du + dv * dv) / (bandwidth * bandwidth))
        w = np.where(support, w, 0.0)
        # Drop numerically empty weights.
        w = np.where(w < 1e-4, 0.0, w)
        sw = w.sum()
        wx = w * x
        # Weighted normal equations with a tiny ridge on the slope.
        s1 = sw
        sx = wx.sum()
        sxx = (wx * x).sum() + ridge
        sy = (w * y).sum()
        sxy = (wx * y).sum()
        det = s1 * sxx - sx * sx
        if det <= 1e-12:
            intercept[k] = sy / max(sw, 1e-12)
            slope[k] = 0.0
        else:
            intercept[k] = (sxx * sy - sx * sxy) / det
            slope[k] = (s1 * sxy - sx * sy) / det
    return intercept, slope


def kkt_edit(lu, theta, coords, target):
    """Minimum-energy update with theta[coords] equal to target."""
    coords = np.asarray(coords, dtype=np.int32)
    target = np.asarray(target, dtype=float)
    m = coords.size
    rhs = np.zeros((theta.size, m))
    rhs[coords, np.arange(m)] = 1.0
    Z = lu.solve(rhs)
    gram = Z[coords, :]
    gram = 0.5 * (gram + gram.T)
    delta = target - theta[coords]
    mu = np.linalg.solve(gram, delta)
    return theta + Z @ mu


def kkt_edit_reduced(H, theta, free_mask, coords, target):
    """KKT edit on the principal subproblem of free coefficients."""
    free = np.flatnonzero(free_mask)
    index = -np.ones(theta.size, dtype=np.int32)
    index[free] = np.arange(free.size)
    local_rows = index[coords]
    if np.any(local_rows < 0):
        raise RuntimeError("a constrained coefficient is frozen")
    Hff = H[free][:, free].tocsc()
    lu = splu(Hff)
    m = coords.size
    rhs = np.zeros((free.size, m))
    rhs[local_rows, np.arange(m)] = 1.0
    Z = lu.solve(rhs)
    gram = Z[local_rows, :]
    gram = 0.5 * (gram + gram.T)
    delta = np.asarray(target) - theta[coords]
    mu = np.linalg.solve(gram, delta)
    out = theta.copy()
    out[free] = theta[free] + Z @ mu
    return out


# ---------------------------------------------------------------------------
# Shared linear model
# ---------------------------------------------------------------------------

def fit_shared(x, y):
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef  # intercept, slope


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mean_abs(a):
    return float(np.mean(np.abs(a)))


def decay_profile(delta, dist, max_d):
    out = []
    for d in range(max_d + 1):
        sel = dist == d
        out.append(float(np.mean(np.abs(delta[sel]))) if np.any(sel) else float("nan"))
    return out


def paired_delta(a, b):
    """Positive delta means the first series is smaller (better) than the second."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = b - a
    if diff.size < 2 or np.allclose(diff, diff[0]):
        tstat = 0.0 if np.allclose(diff, 0.0) else float("nan")
    else:
        tstat = float(ttest_rel(b, a).statistic)
    return {
        "delta_mean": float(diff.mean()),
        "delta_std": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
        "t": tstat,
    }


# ---------------------------------------------------------------------------
# One seed
# ---------------------------------------------------------------------------

def run_seed(seed, side, lam, ridge, noise, bandwidth, radius, far_dist):
    rng = np.random.default_rng(seed)
    L, u, v, n = grid_graph(side)
    x, y0, _, slope0, region = make_labels(u, v, rng, noise, flipped=False)
    # Revised labels: same x and the same noise draw, slope flipped in the region.
    # Re-draw from the same seed path so the only change is the slope.
    rng_rev = np.random.default_rng(seed)
    x_rev, y1, _, slope1, region_rev = make_labels(u, v, rng_rev, noise, flipped=True)
    if not np.array_equal(x, x_rev) or not np.array_equal(region, region_rev):
        raise RuntimeError("revised labels changed the design")

    H = build_hessian(L, x, lam, ridge)
    lu = splu(H)
    theta0 = fit_smoother(lu, x, y0)
    a0, b0 = unpack(theta0, n)

    # Full retrain on revised labels.
    theta_full = fit_smoother(lu, x, y1)
    a_full, b_full = unpack(theta_full, n)

    region_idx = np.flatnonzero(region)
    # Local window targets from the revised labels, using only the region.
    a_loc, b_loc = local_window_fit(
        u, v, x, y1, region_idx, bandwidth, support=region
    )

    # Naive local refit: paste window coefficients into the region only.
    a_naive, b_naive = a0.copy(), b0.copy()
    a_naive[region_idx] = a_loc
    b_naive[region_idx] = b_loc

    # Local edit: force the regional response (intercept and slope) to the
    # window targets, minimum Hessian energy, other coefficients free.
    coords = np.concatenate([region_idx, n + region_idx])
    target = np.concatenate([a_loc, b_loc])
    theta_edit = kkt_edit(lu, theta0, coords, target)
    a_edit, b_edit = unpack(theta_edit, n)

    dist = bfs_distance(L, region)
    free_r = np.zeros(2 * n, dtype=bool)
    near = dist <= radius
    free_r[:n] = near
    free_r[n:] = near
    theta_rad = kkt_edit_reduced(H, theta0, free_r, coords, target)
    a_rad, b_rad = unpack(theta_rad, n)

    # Shared linear model.
    w0 = fit_shared(x, y0)
    w1 = fit_shared(x, y1)
    # Naive / adapter: region gets its own OLS on revised labels; others keep w0.
    Xr = np.column_stack([np.ones(region_idx.size), x[region_idx]])
    w_region, *_ = np.linalg.lstsq(Xr, y1[region_idx], rcond=None)
    b_shared_full = np.full(n, w1[1])
    b_shared_naive = np.full(n, w0[1])
    b_shared_naive[region] = w_region[1]
    # Constrained shared edit is infeasible as a single slope. The feasible
    # local correction is the adapter, identical to naive_local here.
    pred0 = w0[0] + w0[1] * x
    pred_full = w1[0] + w1[1] * x
    pred_naive = pred0.copy()
    pred_naive[region] = w_region[0] + w_region[1] * x[region]

    far = dist >= far_dist
    outside = ~region
    near_out = outside & (dist <= 2)
    true_new = slope1

    def pack_method(a, b, a_ref, b_ref):
        return {
            "edit_rmse": rmse(b[region], true_new[region]),
            "edit_sign": float(np.mean(b[region] < 0.0)),
            "region_slope": float(np.mean(b[region])),
            "d1_slope_change": mean_abs(b[dist == 1] - b_ref[dist == 1]),
            "far_slope_change": mean_abs(b[far] - b_ref[far]),
            "outside_slope_change": mean_abs(b[outside] - b_ref[outside]),
            "near_slope_change": mean_abs(b[near_out] - b_ref[near_out]),
            "far_pred_change": mean_abs((a[far] + b[far] * x[far]) - (a_ref[far] + b_ref[far] * x[far])),
            "boundary_jump": boundary_jump(b, L, region),
            "decay": decay_profile(b - b_ref, dist, 8),
        }

    methods = {
        "before": pack_method(a0, b0, a0, b0),
        "full_retrain": pack_method(a_full, b_full, a0, b0),
        "naive_local": pack_method(a_naive, b_naive, a0, b0),
        "local_edit": pack_method(a_edit, b_edit, a0, b0),
        f"local_edit_r{radius}": pack_method(a_rad, b_rad, a0, b0),
    }
    # before.edit_rmse is the pre-edit error against the NEW slope, a reference.
    methods["before"]["edit_rmse"] = rmse(b0[region], true_new[region])

    shared = {
        "full_retrain": {
            "edit_rmse": rmse(b_shared_full[region], true_new[region]),
            "far_slope_change": mean_abs(b_shared_full[far] - np.full(far.sum(), w0[1])),
            "region_slope": float(w1[1]),
            "global_slope_before": float(w0[1]),
            "global_slope_after": float(w1[1]),
            "far_pred_change": mean_abs(pred_full[far] - pred0[far]),
        },
        "naive_local": {
            "edit_rmse": rmse(b_shared_naive[region], true_new[region]),
            "far_slope_change": 0.0,
            "region_slope": float(w_region[1]),
            "far_pred_change": mean_abs(pred_naive[far] - pred0[far]),
        },
    }

    # Constraint residual of the unrestricted edit, and a null-edit check.
    null = kkt_edit(lu, theta0, coords, np.concatenate([a0[region_idx], b0[region_idx]]))
    constraint_resid = float(
        max(
            np.max(np.abs(a_edit[region_idx] - a_loc)),
            np.max(np.abs(b_edit[region_idx] - b_loc)),
        )
    )

    return {
        "seed": seed,
        "n": n,
        "region_size": int(region.sum()),
        "far_size": int(far.sum()),
        "pre_slope_rmse": rmse(b0, slope0),
        "constraint_resid": constraint_resid,
        "null_edit_max": float(np.max(np.abs(null - theta0))),
        "methods": methods,
        "shared": shared,
    }


def boundary_jump(slope, L, region):
    """Mean absolute slope gap across edges with exactly one endpoint in the region."""
    A = (-L).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    gaps = []
    n = slope.size
    for i in range(n):
        if not region[i]:
            continue
        start, end = A.indptr[i], A.indptr[i + 1]
        for j in A.indices[start:end]:
            if not region[j]:
                gaps.append(abs(slope[i] - slope[j]))
    return float(np.mean(gaps)) if gaps else float("nan")


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

METRIC_KEYS = [
    "edit_rmse",
    "edit_sign",
    "region_slope",
    "d1_slope_change",
    "far_slope_change",
    "outside_slope_change",
    "near_slope_change",
    "far_pred_change",
    "boundary_jump",
]


def summarize(runs, radius):
    methods = ["before", "full_retrain", "naive_local", "local_edit", f"local_edit_r{radius}"]
    lines = []
    lines.append("# Idea 85 local response editing experiment")
    lines.append("")
    lines.append(
        f"seeds={len(runs)}  n={runs[0]['n']}  region={runs[0]['region_size']}  "
        f"far_nodes={runs[0]['far_size']}"
    )
    lines.append("")
    lines.append(
        "Edit region slope flips from a smooth positive field to -1. "
        "d1_slope_change is the mean absolute slope change on the graph "
        "neighbors of the region. far_slope_change uses nodes at graph "
        "distance >= 4. Lower change is more stable. "
        "Lower edit_rmse means the region moved closer to the new slope."
    )
    lines.append("")
    header = "| method | " + " | ".join(METRIC_KEYS) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(METRIC_KEYS) + 1))
    table = {}
    for method in methods:
        table[method] = {}
        cells = [method]
        for key in METRIC_KEYS:
            vals = np.array([r["methods"][method][key] for r in runs], dtype=float)
            table[method][key] = vals
            cells.append(f"{vals.mean():.3f} ± {vals.std(ddof=1):.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Decay of absolute slope change, mean over seeds")
    lines.append("")
    lines.append("| method | " + " | ".join(f"d={d}" for d in range(9)) + " |")
    lines.append("|" + "---|" * 10)
    for method in methods[1:]:
        curves = np.array([r["methods"][method]["decay"] for r in runs], dtype=float)
        mean_curve = np.nanmean(curves, axis=0)
        cells = [method] + [f"{v:.4f}" for v in mean_curve]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Paired comparisons")
    lines.append("")
    lines.append(
        "Positive delta on edit_rmse means the first method has lower error. "
        "Positive delta on far_slope_change means the first method changed far nodes less."
    )
    lines.append("")
    pairs = [
        ("local_edit", "full_retrain"),
        ("local_edit", "naive_local"),
        ("naive_local", "full_retrain"),
        (f"local_edit_r{radius}", "full_retrain"),
        (f"local_edit_r{radius}", "naive_local"),
        (f"local_edit_r{radius}", "local_edit"),
    ]
    comparisons = {}
    for left, right in pairs:
        for key in ("edit_rmse", "d1_slope_change", "far_slope_change", "outside_slope_change", "boundary_jump"):
            stat = paired_delta(table[left][key], table[right][key])
            name = f"{left}_vs_{right}_{key}"
            comparisons[name] = stat
            lines.append(
                f"- {name}: Δ={stat['delta_mean']:+.4f} ± {stat['delta_std']:.4f}  t={stat['t']:+.2f}"
            )
    lines.append("")
    lines.append("## Shared linear model")
    lines.append("")
    shared_full_far = np.array([r["shared"]["full_retrain"]["far_slope_change"] for r in runs])
    shared_full_edit = np.array([r["shared"]["full_retrain"]["edit_rmse"] for r in runs])
    shared_naive_edit = np.array([r["shared"]["naive_local"]["edit_rmse"] for r in runs])
    slope_before = np.array([r["shared"]["full_retrain"]["global_slope_before"] for r in runs])
    slope_after = np.array([r["shared"]["full_retrain"]["global_slope_after"] for r in runs])
    lines.append(
        f"- full retrain global slope: {slope_before.mean():.3f} ± {slope_before.std(ddof=1):.3f}"
        f" -> {slope_after.mean():.3f} ± {slope_after.std(ddof=1):.3f}"
    )
    lines.append(
        f"- full retrain far slope change: {shared_full_far.mean():.3f} ± {shared_full_far.std(ddof=1):.3f}"
    )
    lines.append(
        f"- full retrain region edit RMSE vs new slope -1: {shared_full_edit.mean():.3f} ± {shared_full_edit.std(ddof=1):.3f}"
    )
    lines.append(
        f"- naive local region edit RMSE: {shared_naive_edit.mean():.3f} ± {shared_naive_edit.std(ddof=1):.3f}"
    )
    lines.append(
        f"- naive local far slope change: 0 by construction"
    )
    lines.append("")
    pre = np.array([r["pre_slope_rmse"] for r in runs])
    cres = np.array([r["constraint_resid"] for r in runs])
    nulls = np.array([r["null_edit_max"] for r in runs])
    lines.append("## Diagnostics")
    lines.append("")
    lines.append(f"- pre-edit slope RMSE vs true smooth field: {pre.mean():.3f} ± {pre.std(ddof=1):.3f}")
    lines.append(f"- local-edit constraint residual: {cres.max():.2e}")
    lines.append(f"- null edit max coefficient change: {nulls.max():.2e}")
    lines.append("")
    return "\n".join(lines) + "\n", comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--side", type=int, default=40)
    parser.add_argument("--lam", type=float, default=2.0)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--noise", type=float, default=0.35)
    parser.add_argument("--bandwidth", type=float, default=0.05)
    parser.add_argument("--radius", type=int, default=3)
    parser.add_argument("--far-dist", type=int, default=4)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    out_dir = args.out or os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    runs = []
    for seed in range(args.seeds):
        runs.append(
            run_seed(
                seed,
                args.side,
                args.lam,
                args.ridge,
                args.noise,
                args.bandwidth,
                args.radius,
                args.far_dist,
            )
        )
        print(f"seed {seed} done", flush=True)
    elapsed = time.time() - t0
    summary, comparisons = summarize(runs, args.radius)
    summary = summary.replace(
        f"seeds={len(runs)}",
        f"seeds={len(runs)}  elapsed_sec={elapsed:.1f}",
        1,
    )
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(summary)
    payload = {
        "elapsed_sec": elapsed,
        "args": vars(args),
        "comparisons": comparisons,
        "runs": runs,
    }
    with open(os.path.join(out_dir, "runs.json"), "w") as f:
        json.dump(payload, f)
    print(summary)
    print(f"elapsed_sec={elapsed:.1f}")


if __name__ == "__main__":
    main()
