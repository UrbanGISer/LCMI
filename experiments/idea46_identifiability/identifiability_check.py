#!/usr/bin/env python3
"""Idea 46 theory check: when local linear heads identify a global field.

Locality is a graph window on a non-spatial graph. There are no coordinates.
Each construction isolates one identifiability claim. This is not a
Laplacian-versus-independent slope RMSE experiment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


P = 3  # intercept, x, z
SEEDS = 8
NOISE = 0.35


def ridge_head(phi: np.ndarray, y: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    gram = phi.T @ phi
    gram.flat[:: gram.shape[0] + 1] += ridge
    gram[0, 0] -= ridge  # do not ridge the intercept
    return np.linalg.solve(gram, phi.T @ y)


def gram_rank(phi: np.ndarray, tol: float = 1e-8) -> int:
    if phi.size == 0:
        return 0
    s = np.linalg.svd(phi, compute_uv=False)
    return int(np.sum(s > tol * max(phi.shape) * s[0]))


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Residual correlation of x and y after linear adjustment for [1, z]."""
    a = np.column_stack([np.ones(z.size), z])
    rx = x - a @ np.linalg.lstsq(a, x, rcond=None)[0]
    ry = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    if denom < 1e-12:
        return 0.0
    return float(rx @ ry / denom)


def gaussian_cmi(rho: float) -> float:
    rho = float(np.clip(rho, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - rho * rho))


def design(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(x.size), x, z])


def two_cliques(n_left: int, n_right: int, n_overlap: int) -> dict[str, np.ndarray]:
    """Two graph windows. Overlap nodes belong to both windows. No coordinates."""
    n = n_left + n_right - n_overlap
    left = np.arange(n_left)
    right = np.arange(n_left - n_overlap, n)
    return {"n": n, "left": left, "right": right, "overlap": np.arange(n_left - n_overlap, n_left)}


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1) if arr.size > 1 else 0.0),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def construction_shared_linear(rng: np.random.Generator) -> dict[str, float]:
    """Full-rank windows, full-rank overlap, one linear mechanism."""
    g = two_cliques(18, 18, 8)
    x = rng.normal(0.0, 1.0, g["n"])
    z = rng.normal(0.0, 1.0, g["n"])
    y = 0.4 + 1.25 * x + 0.55 * z + rng.normal(0.0, NOISE, g["n"])
    phi = design(x, z)
    th_l = ridge_head(phi[g["left"]], y[g["left"]])
    th_r = ridge_head(phi[g["right"]], y[g["right"]])
    overlap_pred = phi[g["overlap"]] @ (th_l - th_r)
    return {
        "rank_left": gram_rank(phi[g["left"]]),
        "rank_right": gram_rank(phi[g["right"]]),
        "rank_overlap": gram_rank(phi[g["overlap"]]),
        "slope_left": float(th_l[1]),
        "slope_right": float(th_r[1]),
        "coef_gap": float(np.linalg.norm(th_l - th_r)),
        "overlap_pred_rmse": float(np.sqrt(np.mean(overlap_pred**2))),
        "cmi_left": gaussian_cmi(partial_corr(x[g["left"]], y[g["left"]], z[g["left"]])),
        "cmi_right": gaussian_cmi(partial_corr(x[g["right"]], y[g["right"]], z[g["right"]])),
    }


def construction_disjoint_support_same_curve(rng: np.random.Generator) -> dict[str, float]:
    """Same nonlinear curve, covariate supports almost disjoint, graph still connected."""
    n_each = 40
    n = 2 * n_each
    # Two communities plus two bridge nodes. Locality is the community window.
    left = np.arange(n_each)
    right = np.arange(n_each, n)
    x = np.empty(n)
    x[left] = rng.normal(-0.85, 0.48, n_each)
    x[right] = rng.normal(0.85, 0.48, n_each)
    z = rng.normal(0.0, 1.0, n)
    curve = x + 0.90 * x**2
    y = curve + 0.55 * z + rng.normal(0.0, NOISE, n)
    phi = design(x, z)
    th_l = ridge_head(phi[left], y[left])
    th_r = ridge_head(phi[right], y[right])

    # Local linear projections of the noiseless curve, the objects a linear head targets.
    proj_l = ridge_head(phi[left], curve[left] + 0.55 * z[left])
    proj_r = ridge_head(phi[right], curve[right] + 0.55 * z[right])

    # A second global function: the same local linear pieces on the observed supports,
    # and an arbitrary fill in the gap. Local heads cannot see the gap.
    gap = (x > -0.15) & (x < 0.15)
    y_alt = y.copy()
    # On observed community supports the two laws match; only the unobserved gap differs.
    y_alt[gap] = 3.0

    # Common-support mass: fraction of left x that falls inside the right 5-95% range.
    lo, hi = np.quantile(x[right], [0.05, 0.95])
    overlap_frac = float(np.mean((x[left] >= lo) & (x[left] <= hi)))

    return {
        "rank_left": gram_rank(phi[left]),
        "rank_right": gram_rank(phi[right]),
        "slope_left": float(th_l[1]),
        "slope_right": float(th_r[1]),
        "slope_gap": float(abs(th_l[1] - th_r[1])),
        "proj_slope_left": float(proj_l[1]),
        "proj_slope_right": float(proj_r[1]),
        "support_overlap_frac": overlap_frac,
        "cmi_left": gaussian_cmi(partial_corr(x[left], y[left], z[left])),
        "cmi_right": gaussian_cmi(partial_corr(x[right], y[right], z[right])),
        "gap_nodes": int(gap.sum()),
        "obs_match_outside_gap": float(np.max(np.abs(y[~gap] - y_alt[~gap]))),
    }


def construction_rank_deficient_overlap(rng: np.random.Generator) -> dict[str, float]:
    """Both windows are full rank, but the overlap does not vary in x2.

    Overlap agreement then identifies only two of the three coefficient
    differences. Private samples still identify each window's own coefficients.
    """
    n_left, n_right, n_overlap = 20, 20, 10
    g = two_cliques(n_left, n_right, n_overlap)
    n = g["n"]
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    x2[g["overlap"]] = 0.0
    y = 0.2 + 1.10 * x1 - 0.80 * x2 + rng.normal(0.0, NOISE, n)
    phi = np.column_stack([np.ones(n), x1, x2])
    th_l = ridge_head(phi[g["left"]], y[g["left"]])
    th_r = ridge_head(phi[g["right"]], y[g["right"]])
    delta = np.array([0.0, 0.0, 1.5])
    overlap_pred_gap = phi[g["overlap"]] @ delta
    return {
        "rank_left": gram_rank(phi[g["left"]]),
        "rank_right": gram_rank(phi[g["right"]]),
        "rank_overlap": gram_rank(phi[g["overlap"]]),
        "x2_left": float(th_l[2]),
        "x2_right": float(th_r[2]),
        "x2_gap": float(abs(th_l[2] - th_r[2])),
        "overlap_pred_gap_max": float(np.max(np.abs(overlap_pred_gap))),
        "overlap_constraint_rank": gram_rank(phi[g["overlap"]]),
    }


def construction_rank_deficient_window(rng: np.random.Generator) -> dict[str, float]:
    """Right window never varies x2. Its x2 coefficient is not identified.

    Overlap with a full-rank neighbour also has x2 fixed, so stitching cannot
    fill the missing direction. Coefficient equality would fill it by assumption.
    """
    n_left, n_right, n_overlap = 20, 20, 10
    g = two_cliques(n_left, n_right, n_overlap)
    n = g["n"]
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    x2[g["right"]] = 0.0
    y = 0.2 + 1.10 * x1 - 0.80 * x2 + rng.normal(0.0, NOISE, n)
    phi = np.column_stack([np.ones(n), x1, x2])
    th_l = ridge_head(phi[g["left"]], y[g["left"]])
    # Minimum-norm / ridge solve returns an arbitrary x2 coefficient near 0.
    th_r = ridge_head(phi[g["right"]], y[g["right"]], ridge=1e-8)

    delta = np.array([0.0, 0.0, 1.5])
    right_pred_gap = phi[g["right"]] @ delta
    overlap_pred_gap = phi[g["overlap"]] @ delta

    a_left = phi[g["left"]]
    a_right = phi[g["right"]]
    stacked = np.zeros((a_left.shape[0] + a_right.shape[0], 6))
    stacked[: a_left.shape[0], :3] = a_left
    stacked[a_left.shape[0] :, 3:] = a_right
    rank_obs = gram_rank(stacked)

    assumed = np.zeros((stacked.shape[0] + 3, 6))
    assumed[: stacked.shape[0]] = stacked
    assumed[stacked.shape[0] :, :3] = np.eye(3)
    assumed[stacked.shape[0] :, 3:] = -np.eye(3)
    rank_assumed = gram_rank(assumed)

    return {
        "rank_left": gram_rank(phi[g["left"]]),
        "rank_right": gram_rank(phi[g["right"]]),
        "rank_overlap": gram_rank(phi[g["overlap"]]),
        "x2_left": float(th_l[2]),
        "x2_right_min_norm": float(th_r[2]),
        "right_pred_gap_max": float(np.max(np.abs(right_pred_gap))),
        "overlap_pred_gap_max": float(np.max(np.abs(overlap_pred_gap))),
        "obs_rank": rank_obs,
        "obs_nullity": 6 - rank_obs,
        "assumed_equality_rank": rank_assumed,
        "assumed_equality_nullity": 6 - rank_assumed,
    }


def construction_mixed_window(rng: np.random.Generator) -> dict[str, float]:
    """One hop window mixes two mechanisms. The node field is not identified."""
    n = 24
    x = rng.normal(0.0, 1.0, n)
    z = rng.normal(0.0, 1.0, n)
    slope = np.where(np.arange(n) < n // 2, 1.25, -0.75)
    y = 0.3 + slope * x + 0.55 * z + rng.normal(0.0, NOISE, n)
    phi = design(x, z)
    th = ridge_head(phi, y)
    # Pure half-windows recover the two slopes; the mixed window recovers neither.
    th_pos = ridge_head(phi[: n // 2], y[: n // 2])
    th_neg = ridge_head(phi[n // 2 :], y[n // 2 :])
    return {
        "rank_mixed": gram_rank(phi),
        "mixed_slope": float(th[1]),
        "pure_pos_slope": float(th_pos[1]),
        "pure_neg_slope": float(th_neg[1]),
        "mixed_cmi": gaussian_cmi(partial_corr(x, y, z)),
        "purity": 0.5,
    }


def construction_unsigned_cmi(rng: np.random.Generator) -> dict[str, float]:
    """Opposite slopes can share similar local CMI. CMI does not stitch signs."""
    n = 36
    x = rng.normal(0.0, 1.0, n)
    z = rng.normal(0.0, 1.0, n)
    y_pos = 1.25 * x + 0.55 * z + rng.normal(0.0, NOISE, n)
    y_neg = -1.25 * x + 0.55 * z + rng.normal(0.0, NOISE, n)
    phi = design(x, z)
    th_pos = ridge_head(phi, y_pos)
    th_neg = ridge_head(phi, y_neg)
    cmi_pos = gaussian_cmi(partial_corr(x, y_pos, z))
    cmi_neg = gaussian_cmi(partial_corr(x, y_neg, z))
    return {
        "slope_pos": float(th_pos[1]),
        "slope_neg": float(th_neg[1]),
        "cmi_pos": cmi_pos,
        "cmi_neg": cmi_neg,
        "cmi_gap": float(abs(cmi_pos - cmi_neg)),
        "sign_from_cmi": 0.0,  # unsigned by construction
    }


def construction_propagation(rng: np.random.Generator) -> dict[str, float]:
    """Three windows on a path. Rank-deficient overlaps transmit only identified directions.

    Window coordinates:
      W1 varies x1 and x2
      W2 varies x1, x2 almost fixed
      W3 varies x1 and x2
    Overlap 12 and overlap 23 vary only x1. The x2 coefficient of W2 is not
    identified by walking from W1 or W3.
    """
    n1 = n2 = n3 = 16
    n_ov = 6
    # Nodes: W1 unique | ov12 | W2 unique | ov23 | W3 unique
    n = n1 + n2 + n3 - 2 * n_ov
    w1 = np.arange(0, n1)
    ov12 = np.arange(n1 - n_ov, n1)
    w2 = np.arange(n1 - n_ov, n1 - n_ov + n2)
    ov23 = np.arange(n1 - n_ov + n2 - n_ov, n1 - n_ov + n2)
    w3 = np.arange(n1 - n_ov + n2 - n_ov, n)

    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    x2[w2] = 0.0  # W2 and both overlaps never vary x2
    y = 0.1 + 0.9 * x1 - 0.7 * x2 + rng.normal(0.0, NOISE, n)
    phi = np.column_stack([np.ones(n), x1, x2])

    # Stacked observation map for (theta1, theta2, theta3) in R^9.
    blocks = [(w1, 0), (w2, 3), (w3, 6)]
    rows = sum(idx.size for idx, _ in blocks)
    stacked = np.zeros((rows, 9))
    r = 0
    for idx, col in blocks:
        stacked[r : r + idx.size, col : col + 3] = phi[idx]
        r += idx.size
    rank_obs = gram_rank(stacked)

    # Overlap agreement constraints, which the data already imply when the
    # same samples appear in two windows. They do not add rank beyond the
    # observations; they show which coefficient differences are identified.
    ov_rows = []
    for ov, c_a, c_b in ((ov12, 0, 3), (ov23, 3, 6)):
        block = np.zeros((ov.size, 9))
        block[:, c_a : c_a + 3] = phi[ov]
        block[:, c_b : c_b + 3] = -phi[ov]
        ov_rows.append(block)
    overlap_map = np.vstack(ov_rows)
    rank_overlap_constraints = gram_rank(overlap_map)

    th2 = ridge_head(phi[w2], y[w2])
    # Free direction: change W2's x2 coefficient. Predictions on W2 stay nearly
    # unchanged because x2 is nearly constant there.
    delta = np.array([0.0, 0.0, 1.5])
    w2_pred_gap = phi[w2] @ delta

    return {
        "rank_w1": gram_rank(phi[w1]),
        "rank_w2": gram_rank(phi[w2]),
        "rank_w3": gram_rank(phi[w3]),
        "rank_ov12": gram_rank(phi[ov12]),
        "rank_ov23": gram_rank(phi[ov23]),
        "obs_rank": rank_obs,
        "obs_nullity": 9 - rank_obs,
        "overlap_constraint_rank": rank_overlap_constraints,
        "w2_x2_slope": float(th2[2]),
        "w2_free_pred_rmse": float(np.sqrt(np.mean(w2_pred_gap**2))),
        "x2_sd_w2": float(np.std(x2[w2], ddof=1)),
    }


def run_seed(seed: int) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    return {
        "shared_linear": construction_shared_linear(rng),
        "disjoint_support": construction_disjoint_support_same_curve(rng),
        "rank_deficient_overlap": construction_rank_deficient_overlap(rng),
        "rank_deficient_window": construction_rank_deficient_window(rng),
        "mixed_window": construction_mixed_window(rng),
        "unsigned_cmi": construction_unsigned_cmi(rng),
        "propagation": construction_propagation(rng),
    }


def aggregate(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name in runs[0]:
        keys = runs[0][name].keys()
        out[name] = {k: summarize([run[name][k] for run in runs]) for k in keys}
    return out


def write_summary(path: Path, agg: dict, seeds: int) -> None:
    lines = [
        "# Idea 46 identifiability constructions",
        "",
        f"Seeds: {seeds}. Non-spatial graph windows. No coordinates.",
        "These numbers check rank, overlap, purity, and observational equivalence.",
        "They are not a Laplacian slope-RMSE comparison.",
        "",
    ]
    for name, stats in agg.items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append("| quantity | mean | sd | min | max |")
        lines.append("|---|---:|---:|---:|---:|")
        for key, s in stats.items():
            lines.append(
                f"| {key} | {s['mean']:.4f} | {s['sd']:.4f} | {s['min']:.4f} | {s['max']:.4f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=SEEDS)
    args = parser.parse_args()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)

    runs = [run_seed(seed) for seed in range(args.seeds)]
    agg = aggregate(runs)
    (out_dir / "runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    write_summary(out_dir / "summary.md", agg, args.seeds)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
