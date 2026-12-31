#!/usr/bin/env python3
"""Idea #56: partial identification of local linear-head fields from coarse data.

Non-spatial coarsening. Fine units sit in communities. Each community has its
own linear head y = alpha + beta * x + gamma * z. A coarse bag averages two
communities. The observer sees every fine (x, z) and only the bag mean of y.

The script checks:
  1. Two distinct local-head fields can share the same coarse observations.
  2. Perfect coarse prediction can broadcast the wrong local slope.
  3. Sharp identified bounds on each local beta, and whether assumptions used
     by ecological regression, coefficient bounds, smoothness, a crossed
     partition, a few fine labels, or oracle local CMI shrink that set.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


BETA_LO = -2.5
BETA_HI = 2.5
ALPHA_BOUND = 2.0
GAMMA_BOUND = 2.0
SMOOTH_TAU = 0.25
FIELD_C_HIGH = 1.5
FIELD_C_LOW = 0.5
FIELD_H = 1.0
GAMMA_TRUE = 0.6
NOISE_SD = 0.35
WIDE_BOUND = 50.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--communities", type=int, default=24)
    parser.add_argument("--community-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    return parser.parse_args()


def community_slices(n_communities: int, community_size: int) -> list[slice]:
    return [
        slice(c * community_size, (c + 1) * community_size) for c in range(n_communities)
    ]


def match_bag_predictor_means(x: np.ndarray, slices: list[slice]) -> None:
    """Force the two communities inside each bag to share the same mean x.

    With equal community sizes this makes a compensating slope contrast
    invisible to the bag mean of y = beta * x.
    """
    for bag in range(len(slices) // 2):
        left = slices[2 * bag]
        right = slices[2 * bag + 1]
        target = 0.5 * (x[left].mean() + x[right].mean())
        x[left] += target - x[left].mean()
        x[right] += target - x[right].mean()


def generate(seed: int, n_communities: int, community_size: int, noise_sd: float) -> dict:
    if n_communities % 2 != 0:
        raise ValueError("communities must be even so bags pair two communities")
    rng = np.random.default_rng(seed)
    n = n_communities * community_size
    slices = community_slices(n_communities, community_size)
    z = rng.normal(size=n)
    x = 0.45 * z + rng.normal(size=n)
    # Bag-specific predictor level so coarse regression is identified under homogeneity.
    for bag in range(n_communities // 2):
        level = rng.normal(scale=0.8)
        x[slices[2 * bag]] += level
        x[slices[2 * bag + 1]] += level
    match_bag_predictor_means(x, slices)
    noise = rng.normal(scale=noise_sd, size=n) if noise_sd > 0 else np.zeros(n)

    beta_h = np.full(n_communities, FIELD_H)
    beta_c = np.array(
        [FIELD_C_HIGH if c % 2 == 0 else FIELD_C_LOW for c in range(n_communities)],
        dtype=float,
    )
    # Smooth field: heterogeneity aligned with a slow cycle, used only as a
    # reference for the smoothness assumption. Its coarse means are not matched
    # to field H.
    beta_s = FIELD_H + 0.45 * np.cos(2.0 * np.pi * np.arange(n_communities) / n_communities)

    def response(beta: np.ndarray) -> np.ndarray:
        y = np.empty(n)
        for c, sl in enumerate(slices):
            y[sl] = beta[c] * x[sl] + GAMMA_TRUE * z[sl] + noise[sl]
        return y

    y_h = response(beta_h)
    y_c = response(beta_c)
    y_s = response(beta_s)
    bags = []
    for bag in range(n_communities // 2):
        bags.append(np.concatenate([np.arange(slices[2 * bag].start, slices[2 * bag].stop),
                                    np.arange(slices[2 * bag + 1].start, slices[2 * bag + 1].stop)]))
    crossed = []
    # Crossed bags pair community 2k+1 with community 2k+2, wrapping around.
    order = list(range(1, n_communities)) + [0]
    for bag in range(n_communities // 2):
        c_a = order[2 * bag]
        c_b = order[2 * bag + 1]
        crossed.append(
            np.concatenate(
                [
                    np.arange(slices[c_a].start, slices[c_a].stop),
                    np.arange(slices[c_b].start, slices[c_b].stop),
                ]
            )
        )
    return {
        "x": x,
        "z": z,
        "y_h": y_h,
        "y_c": y_c,
        "y_s": y_s,
        "beta_h": beta_h,
        "beta_c": beta_c,
        "beta_s": beta_s,
        "slices": slices,
        "bags": bags,
        "crossed": crossed,
        "n_communities": n_communities,
        "community_size": community_size,
    }


def bag_means(y: np.ndarray, bags: list[np.ndarray]) -> np.ndarray:
    return np.array([y[idx].mean() for idx in bags])


def coarse_design(x: np.ndarray, z: np.ndarray, bags: list[np.ndarray]) -> np.ndarray:
    rows = []
    for idx in bags:
        rows.append([1.0, x[idx].mean(), z[idx].mean()])
    return np.asarray(rows)


def fit_ols(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coef


def local_heads(x: np.ndarray, z: np.ndarray, y: np.ndarray, slices: list[slice]) -> np.ndarray:
    heads = []
    for sl in slices:
        design = np.column_stack([np.ones(sl.stop - sl.start), x[sl], z[sl]])
        heads.append(fit_ols(design, y[sl]))
    return np.asarray(heads)


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(z)), z])
    rx = x - design @ fit_ols(design, x)
    ry = y - design @ fit_ols(design, y)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def gaussian_cmi(rho: float) -> float:
    rho = float(np.clip(rho, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - rho * rho))


def local_cmi(x: np.ndarray, z: np.ndarray, y: np.ndarray, slices: list[slice]) -> np.ndarray:
    return np.array([gaussian_cmi(partial_corr(x[sl], y[sl], z[sl])) for sl in slices])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def constraint_row(
    n_communities: int,
    members: np.ndarray,
    slices: list[slice],
    x: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Row for mean(alpha + beta x + gamma z) over members, variables grouped by community."""
    row = np.zeros(3 * n_communities)
    inv = 1.0 / len(members)
    for c, sl in enumerate(slices):
        mask = (members >= sl.start) & (members < sl.stop)
        if not np.any(mask):
            continue
        idx = members[mask]
        row[3 * c] = inv * mask.sum()
        row[3 * c + 1] = inv * x[idx].sum()
        row[3 * c + 2] = inv * z[idx].sum()
    return row


def build_system(
    data: dict,
    y: np.ndarray,
    *,
    crossed: bool,
    alpha_zero: bool,
    homogeneous: bool,
    smooth: bool,
    fine_labels: int,
    beta_bound: float = BETA_HI,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float]]]:
    n_communities = data["n_communities"]
    x, z, slices = data["x"], data["z"], data["slices"]
    rows = []
    rhs = []
    for bag_idx in data["bags"]:
        rows.append(constraint_row(n_communities, bag_idx, slices, x, z))
        rhs.append(float(y[bag_idx].mean()))
    if crossed:
        for bag_idx in data["crossed"]:
            rows.append(constraint_row(n_communities, bag_idx, slices, x, z))
            rhs.append(float(y[bag_idx].mean()))
    if fine_labels > 0:
        # Observe the first fine_labels units of every community.
        for c, sl in enumerate(slices):
            for offset in range(fine_labels):
                i = sl.start + offset
                row = np.zeros(3 * n_communities)
                row[3 * c] = 1.0
                row[3 * c + 1] = x[i]
                row[3 * c + 2] = z[i]
                rows.append(row)
                rhs.append(float(y[i]))
    a_eq = np.asarray(rows, dtype=float)
    b_eq = np.asarray(rhs, dtype=float)

    bounds = []
    for _ in range(n_communities):
        if alpha_zero:
            bounds.append((0.0, 0.0))
        else:
            bounds.append((-ALPHA_BOUND, ALPHA_BOUND))
        bounds.append((-beta_bound, beta_bound))
        bounds.append((-GAMMA_BOUND, GAMMA_BOUND))

    a_ub = []
    b_ub = []
    if homogeneous:
        for c in range(1, n_communities):
            for k in range(3):
                row = np.zeros(3 * n_communities)
                row[k] = 1.0
                row[3 * c + k] = -1.0
                a_ub.append(row)
                b_ub.append(0.0)
                a_ub.append(-row)
                b_ub.append(0.0)
    if smooth:
        for c in range(n_communities):
            nxt = (c + 1) % n_communities
            row = np.zeros(3 * n_communities)
            row[3 * c + 1] = 1.0
            row[3 * nxt + 1] = -1.0
            a_ub.append(row)
            b_ub.append(SMOOTH_TAU)
            a_ub.append(-row)
            b_ub.append(SMOOTH_TAU)

    a_ub_arr = np.asarray(a_ub, dtype=float) if a_ub else None
    b_ub_arr = np.asarray(b_ub, dtype=float) if b_ub else None
    return a_eq, b_eq, a_ub_arr, b_ub_arr, bounds


def solve_bound(
    c_obj: np.ndarray,
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    a_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    bounds: list[tuple[float, float]],
    maximize: bool,
) -> float | None:
    objective = -c_obj if maximize else c_obj
    result = linprog(
        objective,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        return None
    value = float(c_obj @ result.x)
    return value


def pack_heads(heads: np.ndarray) -> np.ndarray:
    theta = np.zeros(3 * len(heads))
    for c, (alpha, beta, gamma) in enumerate(heads):
        theta[3 * c] = alpha
        theta[3 * c + 1] = beta
        theta[3 * c + 2] = gamma
    return theta


def joint_feasible(data: dict, y: np.ndarray, heads: np.ndarray, tol: float = 1e-6, **assumption) -> bool:
    a_eq, b_eq, a_ub, b_ub, bounds = build_system(data, y, **assumption)
    theta = pack_heads(heads)
    if np.max(np.abs(a_eq @ theta - b_eq)) > tol:
        return False
    for value, (lo, hi) in zip(theta, bounds):
        if value < lo - tol or value > hi + tol:
            return False
    if a_ub is not None and np.any(a_ub @ theta - b_ub > tol):
        return False
    return True


def identified_intervals(data: dict, y: np.ndarray, **assumption) -> dict:
    n_communities = data["n_communities"]
    a_eq, b_eq, a_ub, b_ub, bounds = build_system(data, y, **assumption)
    lows = []
    highs = []
    feasible = True
    for c in range(n_communities):
        c_obj = np.zeros(3 * n_communities)
        c_obj[3 * c + 1] = 1.0
        lo = solve_bound(c_obj, a_eq, b_eq, a_ub, b_ub, bounds, maximize=False)
        hi = solve_bound(c_obj, a_eq, b_eq, a_ub, b_ub, bounds, maximize=True)
        if lo is None or hi is None:
            feasible = False
            lows.append(np.nan)
            highs.append(np.nan)
        else:
            lows.append(lo)
            highs.append(hi)
    lows = np.asarray(lows)
    highs = np.asarray(highs)
    widths = highs - lows
    sign_known = np.logical_or(lows > 1e-8, highs < -1e-8)
    return {
        "feasible": feasible and bool(np.all(np.isfinite(widths))),
        "low": lows,
        "high": highs,
        "width": widths,
        "mean_width": float(np.nanmean(widths)) if np.any(np.isfinite(widths)) else float("nan"),
        "sign_known_frac": float(np.mean(sign_known)) if feasible else 0.0,
    }


def covers(interval: dict, beta: np.ndarray, tol: float = 1e-6) -> float:
    if not interval["feasible"]:
        return 0.0
    inside = (beta >= interval["low"] - tol) & (beta <= interval["high"] + tol)
    return float(np.mean(inside))


def nullspace_dim(data: dict, y: np.ndarray, crossed: bool) -> dict:
    a_eq, _, _, _, _ = build_system(
        data,
        y,
        crossed=crossed,
        alpha_zero=False,
        homogeneous=False,
        smooth=False,
        fine_labels=0,
    )
    rank = int(np.linalg.matrix_rank(a_eq, tol=1e-8))
    n_var = a_eq.shape[1]
    return {"n_constraints": int(a_eq.shape[0]), "rank": rank, "nullity": n_var - rank, "n_var": n_var}


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def assumption_specs() -> dict:
    return {
        "wide_bounds": dict(
            crossed=False,
            alpha_zero=False,
            homogeneous=False,
            smooth=False,
            fine_labels=0,
            beta_bound=WIDE_BOUND,
        ),
        "bounds_one_partition": dict(
            crossed=False, alpha_zero=False, homogeneous=False, smooth=False, fine_labels=0
        ),
        "alpha_zero": dict(
            crossed=False, alpha_zero=True, homogeneous=False, smooth=False, fine_labels=0
        ),
        "crossed_partition": dict(
            crossed=True, alpha_zero=False, homogeneous=False, smooth=False, fine_labels=0
        ),
        "alpha_zero_crossed": dict(
            crossed=True, alpha_zero=True, homogeneous=False, smooth=False, fine_labels=0
        ),
        "alpha_zero_crossed_smooth": dict(
            crossed=True, alpha_zero=True, homogeneous=False, smooth=True, fine_labels=0
        ),
        "smooth_tv": dict(
            crossed=False, alpha_zero=False, homogeneous=False, smooth=True, fine_labels=0
        ),
        "crossed_and_smooth": dict(
            crossed=True, alpha_zero=False, homogeneous=False, smooth=True, fine_labels=0
        ),
        "homogeneity": dict(
            crossed=False, alpha_zero=False, homogeneous=True, smooth=False, fine_labels=0
        ),
        "one_fine_label": dict(
            crossed=False, alpha_zero=False, homogeneous=False, smooth=False, fine_labels=1
        ),
        "three_fine_labels": dict(
            crossed=False, alpha_zero=False, homogeneous=False, smooth=False, fine_labels=3
        ),
    }


def run_seed(seed: int, n_communities: int, community_size: int) -> dict:
    # Identification is structural, so the coarse equalities use noiseless responses.
    data = generate(seed, n_communities, community_size, noise_sd=0.0)
    noisy = generate(seed, n_communities, community_size, noise_sd=NOISE_SD)
    x, z = data["x"], data["z"]
    bags = data["bags"]
    y_h, y_c = data["y_h"], data["y_c"]
    coarse_h = bag_means(y_h, bags)
    coarse_c = bag_means(y_c, bags)
    coarse_gap = float(np.max(np.abs(coarse_h - coarse_c)))
    crossed_gap = float(
        np.max(np.abs(bag_means(y_h, data["crossed"]) - bag_means(y_c, data["crossed"])))
    )

    design = coarse_design(x, z, bags)
    coef_h = fit_ols(design, coarse_h)
    coef_c = fit_ols(design, coarse_c)
    pred_h = design @ coef_h
    pred_c = design @ coef_c
    ss_tot_h = float(np.sum((coarse_h - coarse_h.mean()) ** 2))
    ss_tot_c = float(np.sum((coarse_c - coarse_c.mean()) ** 2))
    r2_h = 1.0 - float(np.sum((coarse_h - pred_h) ** 2)) / ss_tot_h
    r2_c = 1.0 - float(np.sum((coarse_c - pred_c) ** 2)) / ss_tot_c

    heads_h = local_heads(x, z, y_h, data["slices"])
    heads_c = local_heads(x, z, y_c, data["slices"])
    heads_s = local_heads(x, z, data["y_s"], data["slices"])
    noisy_heads_c = local_heads(noisy["x"], noisy["z"], noisy["y_c"], noisy["slices"])
    cmi_h = local_cmi(noisy["x"], noisy["z"], noisy["y_h"], noisy["slices"])
    cmi_c = local_cmi(noisy["x"], noisy["z"], noisy["y_c"], noisy["slices"])
    coarse_x = np.array([x[idx].mean() for idx in bags])
    coarse_z = np.array([z[idx].mean() for idx in bags])
    coarse_cmi_h = gaussian_cmi(partial_corr(coarse_x, coarse_h, coarse_z))
    coarse_cmi_c = gaussian_cmi(partial_corr(coarse_x, coarse_c, coarse_z))

    broadcast_h = np.full(n_communities, coef_h[1])
    broadcast_c = np.full(n_communities, coef_c[1])

    # Field C supplies the observed coarse table. Field H matches that table on
    # the original partition; the crossed gap records whether it still matches.
    y_obs = y_c
    assumptions = assumption_specs()
    intervals = {name: identified_intervals(data, y_obs, **spec) for name, spec in assumptions.items()}

    smooth_interval = identified_intervals(
        data,
        data["y_s"],
        crossed=False,
        alpha_zero=False,
        homogeneous=False,
        smooth=True,
        fine_labels=0,
    )
    smooth_bounds = identified_intervals(
        data,
        data["y_s"],
        crossed=False,
        alpha_zero=False,
        homogeneous=False,
        smooth=False,
        fine_labels=0,
    )

    nullity_one = nullspace_dim(data, y_obs, crossed=False)
    nullity_two = nullspace_dim(data, y_obs, crossed=True)

    out = {
        "seed": seed,
        "coarse_gap": coarse_gap,
        "crossed_gap": crossed_gap,
        "coarse_r2_h": r2_h,
        "coarse_r2_c": r2_c,
        "coarse_slope_h": float(coef_h[1]),
        "coarse_slope_c": float(coef_c[1]),
        "coarse_slope_gap": float(abs(coef_h[1] - coef_c[1])),
        "oracle_rmse_h": rmse(heads_h[:, 1], data["beta_h"]),
        "oracle_rmse_c": rmse(heads_c[:, 1], data["beta_c"]),
        "noisy_oracle_rmse_c": rmse(noisy_heads_c[:, 1], data["beta_c"]),
        "broadcast_rmse_h": rmse(broadcast_h, data["beta_h"]),
        "broadcast_rmse_c": rmse(broadcast_c, data["beta_c"]),
        "head_gap_hc": rmse(data["beta_h"], data["beta_c"]),
        "oracle_cmi_spearman_c": spearman(cmi_c, np.abs(data["beta_c"])),
        "oracle_cmi_gap": float(np.mean(np.abs(cmi_h - cmi_c))),
        "coarse_cmi_h": coarse_cmi_h,
        "coarse_cmi_c": coarse_cmi_c,
        "coarse_cmi_gap": abs(coarse_cmi_h - coarse_cmi_c),
        "nullity_one": nullity_one,
        "nullity_two": nullity_two,
        "smooth_field_width_bounds": smooth_bounds["mean_width"],
        "smooth_field_width_tv": smooth_interval["mean_width"],
        "smooth_field_tv_covers": covers(smooth_interval, heads_s[:, 1]),
        "smooth_field_tv_joint": joint_feasible(
            data,
            data["y_s"],
            heads_s,
            crossed=False,
            alpha_zero=False,
            homogeneous=False,
            smooth=True,
            fine_labels=0,
        ),
        "assumptions": {},
    }
    for name, interval in intervals.items():
        spec = assumptions[name]
        out["assumptions"][name] = {
            "feasible": interval["feasible"],
            "mean_width": interval["mean_width"],
            "sign_known_frac": interval["sign_known_frac"],
            "covers_h": covers(interval, heads_h[:, 1]),
            "covers_c": covers(interval, heads_c[:, 1]),
            "joint_h": joint_feasible(data, y_obs, heads_h, **spec),
            "joint_c": joint_feasible(data, y_obs, heads_c, **spec),
            "low_mean": float(np.nanmean(interval["low"])) if interval["feasible"] else float("nan"),
            "high_mean": float(np.nanmean(interval["high"])) if interval["feasible"] else float("nan"),
            "point_beta": float(np.nanmean(0.5 * (interval["low"] + interval["high"])))
            if interval["feasible"]
            else float("nan"),
        }
    return out


def mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def paired_t(a: list[float], b: list[float]) -> tuple[float, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    mean = float(np.mean(diff))
    if len(diff) < 2 or np.std(diff, ddof=1) < 1e-15:
        return mean, float("nan")
    t_stat = mean / (float(np.std(diff, ddof=1)) / np.sqrt(len(diff)))
    return mean, float(t_stat)


def summarize(runs: list[dict], elapsed: float) -> str:
    lines = []
    lines.append("# Idea 56 partial identification")
    lines.append("")
    lines.append(f"seeds: {len(runs)}")
    lines.append(f"elapsed_sec: {elapsed:.2f}")
    gap_m, gap_s = mean_sd([r["coarse_gap"] for r in runs])
    lines.append(f"coarse_gap_max: {gap_m:.3e} ± {gap_s:.3e}")
    cross_m, cross_s = mean_sd([r["crossed_gap"] for r in runs])
    lines.append(f"crossed_gap_max: {cross_m:.3e} ± {cross_s:.3e}")
    lines.append(
        "coarse_r2_h: {:.4f} ± {:.4f}".format(*mean_sd([r["coarse_r2_h"] for r in runs]))
    )
    lines.append(
        "coarse_r2_c: {:.4f} ± {:.4f}".format(*mean_sd([r["coarse_r2_c"] for r in runs]))
    )
    lines.append(
        "coarse_slope_h: {:.4f} ± {:.4f}".format(*mean_sd([r["coarse_slope_h"] for r in runs]))
    )
    lines.append(
        "broadcast_rmse_c: {:.4f} ± {:.4f}".format(*mean_sd([r["broadcast_rmse_c"] for r in runs]))
    )
    lines.append(
        "broadcast_rmse_h: {:.4f} ± {:.4f}".format(*mean_sd([r["broadcast_rmse_h"] for r in runs]))
    )
    lines.append(
        "oracle_rmse_c: {:.4f} ± {:.4f}".format(*mean_sd([r["oracle_rmse_c"] for r in runs]))
    )
    lines.append(
        "noisy_oracle_rmse_c: {:.4f} ± {:.4f}".format(
            *mean_sd([r["noisy_oracle_rmse_c"] for r in runs])
        )
    )
    lines.append(
        "oracle_cmi_spearman_c: {:.4f} ± {:.4f}".format(
            *mean_sd([r["oracle_cmi_spearman_c"] for r in runs])
        )
    )
    lines.append(
        "oracle_cmi_gap: {:.4f} ± {:.4f}".format(*mean_sd([r["oracle_cmi_gap"] for r in runs]))
    )
    lines.append(
        "coarse_cmi_gap: {:.3e} ± {:.3e}".format(*mean_sd([r["coarse_cmi_gap"] for r in runs]))
    )
    null1 = runs[0]["nullity_one"]
    null2 = runs[0]["nullity_two"]
    lines.append(
        f"nullity_one_partition: {null1['nullity']} (rank {null1['rank']} / {null1['n_var']})"
    )
    lines.append(
        f"nullity_two_partitions: {null2['nullity']} (rank {null2['rank']} / {null2['n_var']})"
    )
    lines.append("")
    lines.append(
        "assumption | mean width | sign known | covers H | covers C | joint H | joint C | feasible"
    )
    names = list(runs[0]["assumptions"])
    for name in names:
        widths = [r["assumptions"][name]["mean_width"] for r in runs]
        signs = [r["assumptions"][name]["sign_known_frac"] for r in runs]
        cov_h = [r["assumptions"][name]["covers_h"] for r in runs]
        cov_c = [r["assumptions"][name]["covers_c"] for r in runs]
        joint_h = [1.0 if r["assumptions"][name]["joint_h"] else 0.0 for r in runs]
        joint_c = [1.0 if r["assumptions"][name]["joint_c"] else 0.0 for r in runs]
        feas = [1.0 if r["assumptions"][name]["feasible"] else 0.0 for r in runs]
        wm, ws = mean_sd(widths)
        sm, ss = mean_sd(signs)
        hm, hs = mean_sd(cov_h)
        cm, cs = mean_sd(cov_c)
        jh, _ = mean_sd(joint_h)
        jc, _ = mean_sd(joint_c)
        fm, _ = mean_sd(feas)
        lines.append(
            f"{name} | {wm:.4f} ± {ws:.4f} | {sm:.4f} ± {ss:.4f} | "
            f"{hm:.4f} ± {hs:.4f} | {cm:.4f} ± {cs:.4f} | {jh:.2f} | {jc:.2f} | {fm:.2f}"
        )
    base = [r["assumptions"]["bounds_one_partition"]["mean_width"] for r in runs]
    cross = [r["assumptions"]["crossed_partition"]["mean_width"] for r in runs]
    smooth = [r["assumptions"]["smooth_tv"]["mean_width"] for r in runs]
    one = [r["assumptions"]["one_fine_label"]["mean_width"] for r in runs]
    combo = [r["assumptions"]["alpha_zero_crossed"]["mean_width"] for r in runs]
    d_cross, t_cross = paired_t(cross, base)
    d_smooth, t_smooth = paired_t(smooth, base)
    d_one, t_one = paired_t(one, base)
    d_combo, t_combo = paired_t(combo, base)
    lines.append("")
    lines.append(f"width_crossed_minus_bounds: {d_cross:.4f}, t={t_cross:.2f}")
    lines.append(f"width_smooth_minus_bounds: {d_smooth:.4f}, t={t_smooth:.2f}")
    lines.append(f"width_one_label_minus_bounds: {d_one:.4f}, t={t_one:.2f}")
    lines.append(f"width_alpha0_crossed_minus_bounds: {d_combo:.4f}, t={t_combo:.2f}")
    sign_combo = [r["assumptions"]["alpha_zero_crossed"]["sign_known_frac"] for r in runs]
    lines.append("sign_known_alpha0_crossed: {:.4f} ± {:.4f}".format(*mean_sd(sign_combo)))
    lines.append(
        "smooth_field_width_bounds: {:.4f} ± {:.4f}".format(
            *mean_sd([r["smooth_field_width_bounds"] for r in runs])
        )
    )
    lines.append(
        "smooth_field_width_tv: {:.4f} ± {:.4f}".format(
            *mean_sd([r["smooth_field_width_tv"] for r in runs])
        )
    )
    lines.append(
        "smooth_field_tv_covers: {:.4f} ± {:.4f}".format(
            *mean_sd([r["smooth_field_tv_covers"] for r in runs])
        )
    )
    lines.append(
        "smooth_field_tv_joint: {:.2f}".format(
            float(np.mean([1.0 if r["smooth_field_tv_joint"] else 0.0 for r in runs]))
        )
    )
    homog = [r["assumptions"]["homogeneity"]["point_beta"] for r in runs]
    lines.append("homogeneity_point_beta: {:.4f} ± {:.4f}".format(*mean_sd(homog)))
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    runs = [run_seed(seed, args.communities, args.community_size) for seed in range(args.seeds)]
    elapsed = time.perf_counter() - started
    summary = summarize(runs, elapsed)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    serializable = []
    for run in runs:
        serializable.append(run)
    (args.out / "runs.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(summary)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
