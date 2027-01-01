#!/usr/bin/env python3
"""Rare local dependence discovery on a non-spatial graph.

A dependence is planted in a few graph communities and left absent
elsewhere. Graph-local windows are scanned with local CMI, a global
dependence test, and local correlation / residual screens.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import digamma
from scipy.spatial import cKDTree
from scipy.stats import t as t_dist


def residualize(target: np.ndarray, z: np.ndarray) -> np.ndarray:
    target = np.asarray(target, float)
    z = np.asarray(z, float)
    if z.ndim == 1:
        z = z[:, None]
    design = np.column_stack([np.ones(len(target)), z])
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ coef


def ksg_mi(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """KSG algorithm 1, same formula as LCMI stage 1."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    if n < k + 2:
        return 0.0
    xy = np.column_stack([x, y])
    dists, _ = cKDTree(xy).query(xy, k=k + 1, p=np.inf)
    eps = dists[:, k]
    xs = np.sort(x)
    ys = np.sort(y)
    tie = eps <= 0
    eps_t = np.where(tie, 1e-12, eps)

    def _count(sorted_v, v):
        hi = np.where(
            tie,
            np.searchsorted(sorted_v, v + eps_t, side="right"),
            np.searchsorted(sorted_v, v + eps_t, side="left"),
        )
        lo = np.where(
            tie,
            np.searchsorted(sorted_v, v - eps_t, side="left"),
            np.searchsorted(sorted_v, v - eps_t, side="right"),
        )
        return hi - lo - 1

    cx = np.maximum(_count(xs, x), 0).astype(float)
    cy = np.maximum(_count(ys, y), 0).astype(float)
    mi = float(digamma(k) + digamma(n) - np.mean(digamma(cx + 1.0) + digamma(cy + 1.0)))
    return max(mi, 0.0)


def pearson_abs(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 4 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(abs(np.corrcoef(x, y)[0, 1]))


def distance_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Biased distance correlation. Generic nonlinear local screen."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    if n < 4:
        return 0.0
    ax = np.abs(x[:, None] - x[None, :])
    ay = np.abs(y[:, None] - y[None, :])
    ax = ax - ax.mean(0, keepdims=True) - ax.mean(1, keepdims=True) + ax.mean()
    ay = ay - ay.mean(0, keepdims=True) - ay.mean(1, keepdims=True) + ay.mean()
    dcov2 = float(np.mean(ax * ay))
    dvarx = float(np.mean(ax * ax))
    dvary = float(np.mean(ay * ay))
    if dvarx <= 0 or dvary <= 0 or dcov2 <= 0:
        return 0.0
    return math.sqrt(dcov2 / math.sqrt(dvarx * dvary))


def corr_pvalue(r_abs: float, n: int, n_cond: int = 1) -> float:
    df = n - n_cond - 2
    if df <= 1:
        return 1.0
    if r_abs >= 1.0:
        return 0.0
    t_stat = r_abs * math.sqrt(df / max(1e-15, 1.0 - r_abs * r_abs))
    return float(2.0 * t_dist.sf(t_stat, df))


def permutation_pvalue(stat_obs, x, y, stat_fn, n_perm, rng) -> float:
    ge = 0
    y_perm = np.array(y, copy=True)
    for _ in range(n_perm):
        rng.shuffle(y_perm)
        if stat_fn(x, y_perm) >= stat_obs - 1e-15:
            ge += 1
    return (1.0 + ge) / (n_perm + 1.0)


def bh_reject(pvals: np.ndarray, q: float) -> np.ndarray:
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    thresh = q * (np.arange(1, m + 1) / m)
    passed = ranked <= thresh
    reject = np.zeros(m, dtype=bool)
    if np.any(passed):
        kmax = int(np.max(np.where(passed)[0]))
        reject[order[: kmax + 1]] = True
    return reject


def higher_criticism(pvals: np.ndarray) -> float:
    p = np.sort(np.clip(np.asarray(pvals, float), 1e-12, 1.0 - 1e-12))
    m = len(p)
    half = max(1, m // 2)
    i = np.arange(1, half + 1)
    hc = np.sqrt(m) * (i / m - p[:half]) / np.sqrt(p[:half] * (1.0 - p[:half]))
    return float(np.max(hc))


def sample_sbm(n_comm, comm_size, p_in, p_out, rng):
    n = n_comm * comm_size
    labels = np.repeat(np.arange(n_comm), comm_size)
    neighbors = [[] for _ in range(n)]
    for c in range(n_comm):
        nodes = np.flatnonzero(labels == c)
        for a, i in enumerate(nodes):
            for j in nodes[a + 1 :]:
                if rng.random() < p_in:
                    neighbors[int(i)].append(int(j))
                    neighbors[int(j)].append(int(i))
    for c in range(n_comm):
        nodes_c = np.flatnonzero(labels == c)
        for d in range(c + 1, n_comm):
            nodes_d = np.flatnonzero(labels == d)
            ii, jj = np.where(rng.random((len(nodes_c), len(nodes_d))) < p_out)
            for a, b in zip(ii, jj):
                u = int(nodes_c[a])
                v = int(nodes_d[b])
                neighbors[u].append(v)
                neighbors[v].append(u)
    adj = [np.asarray(nb, dtype=int) for nb in neighbors]
    return adj, labels


def graph_distance_from(adj, start):
    n = len(adj)
    dist = np.full(n, n + 1, dtype=int)
    dist[start] = 0
    queue = [int(start)]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj[u]:
            v = int(v)
            if dist[v] > dist[u] + 1:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def bfs_order(adj, start):
    n = len(adj)
    seen = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=int)
    seen[start] = True
    order[0] = start
    head = 0
    tail = 1
    while head < tail and tail < n:
        u = int(order[head])
        head += 1
        for v in adj[u]:
            v = int(v)
            if not seen[v]:
                seen[v] = True
                order[tail] = v
                tail += 1
                if tail == n:
                    break
    if tail < n:
        for v in range(n):
            if not seen[v]:
                order[tail] = v
                tail += 1
    return order


def farthest_landmarks(adj, n_land, rng):
    n = len(adj)
    start = int(rng.integers(0, n))
    landmarks = [start]
    min_dist = graph_distance_from(adj, start)
    for _ in range(1, n_land):
        nxt = int(np.argmax(min_dist))
        landmarks.append(nxt)
        min_dist = np.minimum(min_dist, graph_distance_from(adj, nxt))
    return np.asarray(landmarks, dtype=int)


def landmark_windows(adj, landmarks, window):
    return [bfs_order(adj, int(s))[:window] for s in landmarks]


def generate_data(labels, rare_comms, amplitude, kind, rng, noise=1.0, z_coef=0.8):
    n = len(labels)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    eps = rng.normal(scale=noise, size=n)
    rare = np.isin(labels, rare_comms)
    y = z_coef * z + eps
    if kind == "linear":
        y = y + amplitude * x * rare
    elif kind == "quadratic":
        # Mean-neutral nonlinear dependence. Pearson correlation stays near 0.
        y = y + amplitude * (x * x - 1.0) * rare
    elif kind == "null":
        pass
    else:
        raise ValueError(kind)
    return x, z, y, rare


LOCAL_METHODS = ("corr", "quad", "dcor", "cmi")


def mc_pvalue(stat_obs: float, null_stats: np.ndarray) -> float:
    null_stats = np.asarray(null_stats, float)
    ge = int(np.sum(null_stats >= stat_obs - 1e-15))
    return (1.0 + ge) / (len(null_stats) + 1.0)


def build_null_bank(n: int, n_null: int, ksg_k: int, rng) -> dict:
    """Monte Carlo null for a window of size n.

    KSG is rank-based, so a Gaussian reference is the calibration used for
    local CMI, the quadratic residual screen, and distance correlation.
    Residual correlation keeps the analytic t p-value.
    """
    cmi = np.empty(n_null)
    quad = np.empty(n_null)
    dcor = np.empty(n_null)
    for b in range(n_null):
        x = rng.normal(size=n)
        y = rng.normal(size=n)
        x2 = x * x
        cmi[b] = ksg_mi(x, y, k=ksg_k)
        quad[b] = pearson_abs(x2, y)
        dcor[b] = distance_corr(x, y)
    return {"cmi": cmi, "quad": quad, "dcor": dcor}


def score_window(x, z, y, idx, null_bank, ksg_k):
    xr = residualize(x[idx], z[idx])
    yr = residualize(y[idx], z[idx])
    x2 = residualize(x[idx] ** 2, z[idx])
    n = len(idx)
    s_corr = pearson_abs(xr, yr)
    s_quad = pearson_abs(x2, yr)
    s_dcor = distance_corr(xr, yr)
    s_cmi = ksg_mi(xr, yr, k=ksg_k)
    return {
        "corr": (s_corr, corr_pvalue(s_corr, n, n_cond=1)),
        "quad": (s_quad, mc_pvalue(s_quad, null_bank["quad"])),
        "dcor": (s_dcor, mc_pvalue(s_dcor, null_bank["dcor"])),
        "cmi": (s_cmi, mc_pvalue(s_cmi, null_bank["cmi"])),
    }


def scan_windows(x, z, y, windows, null_bank, ksg_k):
    stats = {m: np.empty(len(windows)) for m in LOCAL_METHODS}
    pvals = {m: np.empty(len(windows)) for m in LOCAL_METHODS}
    for i, idx in enumerate(windows):
        scored = score_window(x, z, y, idx, null_bank, ksg_k)
        for m in LOCAL_METHODS:
            stats[m][i], pvals[m][i] = scored[m]
    return stats, pvals


def global_tests(x, z, y, n_perm, rng, ksg_k):
    xr = residualize(x, z)
    yr = residualize(y, z)
    x2 = residualize(x ** 2, z)
    out = {}
    r = pearson_abs(xr, yr)
    out["corr"] = {"stat": r, "p": corr_pvalue(r, len(x), 1)}
    r2 = pearson_abs(x2, yr)
    out["quad"] = {
        "stat": r2,
        "p": permutation_pvalue(r2, x2, yr, pearson_abs, n_perm, rng),
    }
    # Full-sample distance correlation is O(n^2) and is not used as a
    # global detector. Local distance correlation remains a scan screen.
    mi = ksg_mi(xr, yr, k=ksg_k)
    out["cmi"] = {
        "stat": mi,
        "p": permutation_pvalue(
            mi, xr, yr, lambda a, b: ksg_mi(a, b, k=ksg_k), n_perm, rng
        ),
    }
    for m in out:
        out[m]["reject"] = bool(out[m]["p"] < 0.05)
    return out


def evaluate_discoveries(reject, windows, labels, rare_comms, cover_frac=0.5):
    """Power: rare community recovered if a rejected window covers half of it.

    A rejected window is false if it covers half of no rare community.
    """
    rare_comms = [int(c) for c in rare_comms]
    hit = set()
    n_false = 0
    n_disc = int(np.sum(reject))
    for flag, idx in zip(reject, windows):
        if not flag:
            continue
        covered_rare = False
        for c in rare_comms:
            members = np.flatnonzero(labels == c)
            frac = np.isin(members, idx).mean() if len(members) else 0.0
            if frac >= cover_frac:
                hit.add(c)
                covered_rare = True
        if not covered_rare:
            n_false += 1
    power = len(hit) / max(1, len(rare_comms))
    fdp = (n_false / n_disc) if n_disc else 0.0
    return {
        "power": power,
        "fdp": fdp,
        "n_false": n_false,
        "n_discoveries": n_disc,
        "any_hit": power > 0,
        "n_hit": len(hit),
    }


def community_windows(labels, n_comm):
    return [np.flatnonzero(labels == c) for c in range(n_comm)]


def run_one(seed, n_comm, comm_size, n_rare, amplitude, kind, n_perm, fdr_q, p_in, p_out, ksg_k, n_null):
    rng = np.random.default_rng(seed)
    adj, labels = sample_sbm(n_comm, comm_size, p_in, p_out, rng)
    drawn = rng.choice(n_comm, size=n_rare, replace=False)
    rare_comms = np.array([], dtype=int) if kind == "null" else drawn
    x, z, y, rare = generate_data(labels, rare_comms, amplitude, kind, rng)
    landmarks = farthest_landmarks(adj, n_comm, rng)
    windows = landmark_windows(adj, landmarks, comm_size)
    null_bank = build_null_bank(comm_size, n_null, ksg_k, np.random.default_rng(seed + 9173))
    _stats, pvals = scan_windows(x, z, y, windows, null_bank, ksg_k)
    glob = global_tests(x, z, y, n_perm=n_perm, rng=rng, ksg_k=max(ksg_k, 5))
    scan = {}
    for m in LOCAL_METHODS:
        reject = bh_reject(pvals[m], fdr_q)
        metrics = evaluate_discoveries(reject, windows, labels, rare_comms)
        metrics["hc"] = higher_criticism(pvals[m])
        metrics["min_p"] = float(np.min(pvals[m]))
        scan[m] = metrics
    oracle_windows = community_windows(labels, n_comm)
    _ostats, opvals = scan_windows(x, z, y, oracle_windows, null_bank, ksg_k)
    oracle = {}
    for m in LOCAL_METHODS:
        reject = bh_reject(opvals[m], fdr_q)
        # Oracle windows are the true communities.
        n_disc = int(reject.sum())
        if kind == "null":
            n_true = 0
            n_false = n_disc
            power = 0.0
        else:
            true_rej = reject[rare_comms]
            n_true = int(true_rej.sum())
            n_false = n_disc - n_true
            power = n_true / max(1, n_rare)
        oracle[m] = {
            "power": power,
            "fdp": (n_false / n_disc) if n_disc else 0.0,
            "n_false": n_false,
            "n_discoveries": n_disc,
            "any_hit": power > 0,
            "hc": higher_criticism(opvals[m]),
        }
    # Window purity diagnostic, unused by the detectors.
    purities = []
    for w in windows:
        _vals, counts = np.unique(labels[w], return_counts=True)
        purities.append(float(counts.max() / len(w)))
    return {
        "seed": seed,
        "kind": kind,
        "amplitude": amplitude,
        "rare_comms": [int(c) for c in rare_comms],
        "rare_frac": float(np.isin(labels, rare_comms).mean()) if len(rare_comms) else 0.0,
        "window_purity_mean": float(np.mean(purities)),
        "global": {
            m: {"stat": float(glob[m]["stat"]), "p": float(glob[m]["p"]), "reject": bool(glob[m]["reject"])}
            for m in glob
        },
        "methods": scan,
        "oracle": oracle,
    }


def summarize_method_block(runs, key):
    out = {}
    for m in LOCAL_METHODS:
        powers = np.array([r[key][m]["power"] for r in runs], float)
        fdps = np.array([r[key][m]["fdp"] for r in runs], float)
        nf = np.array([r[key][m]["n_false"] for r in runs], float)
        nd = np.array([r[key][m]["n_discoveries"] for r in runs], float)
        hc = np.array([r[key][m]["hc"] for r in runs], float)
        out[m] = {
            "power_mean": float(powers.mean()),
            "power_sd": float(powers.std(ddof=1) if len(powers) > 1 else 0.0),
            "fdp_mean": float(fdps.mean()),
            "fdp_sd": float(fdps.std(ddof=1) if len(fdps) > 1 else 0.0),
            "n_false_mean": float(nf.mean()),
            "n_disc_mean": float(nd.mean()),
            "any_hit_rate": float(np.mean([r[key][m]["any_hit"] for r in runs])),
            "hc_mean": float(hc.mean()),
            "powers": powers.tolist(),
            "fdps": fdps.tolist(),
        }
    for m in ["corr", "quad", "cmi"]:
        out[f"global_{m}_reject"] = float(np.mean([r["global"][m]["reject"] for r in runs]))
    out["window_purity_mean"] = float(np.mean([r["window_purity_mean"] for r in runs]))
    return out


def paired_delta(runs, key, a, b, field="power"):
    xa = np.array([r[key][a][field] for r in runs], float)
    xb = np.array([r[key][b][field] for r in runs], float)
    d = xa - xb
    if len(d) < 2 or d.std(ddof=1) < 1e-15:
        return float(d.mean()), 0.0
    t = float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d))))
    return float(d.mean()), t


def run_block(seeds, **kwargs):
    runs = []
    for s in seeds:
        runs.append(run_one(seed=s, **kwargs))
        print(
            f"  seed {s}: scan cmi power={runs[-1]['methods']['cmi']['power']:.2f} "
            f"corr={runs[-1]['methods']['corr']['power']:.2f} "
            f"oracle cmi={runs[-1]['oracle']['cmi']['power']:.2f} "
            f"purity={runs[-1]['window_purity_mean']:.2f}",
            flush=True,
        )
    return runs


def detection_boundary(args):
    rows = []
    seeds = list(range(args.boundary_seeds))
    for kind in args.boundary_kinds:
        for k in args.boundary_sizes:
            for amp in args.boundary_amps:
                bucket = {m: {"power": [], "fdp": []} for m in LOCAL_METHODS}
                g_rej = {m: [] for m in ["corr", "quad", "cmi"]}
                for seed in seeds:
                    rng = np.random.default_rng(20_000 + 17 * k + seed + (0 if kind == "linear" else 1000))
                    _adj, labels = sample_sbm(args.n_comm, k, args.p_in, args.p_out, rng)
                    rare_comms = rng.choice(args.n_comm, size=args.n_rare, replace=False)
                    x, z, y, _rare = generate_data(labels, rare_comms, amp, kind, rng)
                    windows = community_windows(labels, args.n_comm)
                    null_bank = build_null_bank(k, args.n_null, args.ksg_k, np.random.default_rng(seed + 333 + k))
                    _stats, pvals = scan_windows(x, z, y, windows, null_bank, args.ksg_k)
                    glob = global_tests(x, z, y, n_perm=args.boundary_perm, rng=rng, ksg_k=max(args.ksg_k, 5))
                    for m in LOCAL_METHODS:
                        reject = bh_reject(pvals[m], args.fdr_q)
                        n_disc = int(reject.sum())
                        n_true = int(reject[rare_comms].sum())
                        n_false = n_disc - n_true
                        bucket[m]["power"].append(n_true / max(1, args.n_rare))
                        bucket[m]["fdp"].append((n_false / n_disc) if n_disc else 0.0)
                    for m in g_rej:
                        g_rej[m].append(1.0 if glob[m]["reject"] else 0.0)
                rho = amp / math.sqrt(amp * amp + 1.0)
                row = {
                    "kind": kind,
                    "k": int(k),
                    "amplitude": float(amp),
                    "rho_sqrt_k": float(rho * math.sqrt(k)),
                    "bonferroni_scale": float(math.sqrt(2.0 * math.log(args.n_comm))),
                }
                for m in LOCAL_METHODS:
                    row[f"{m}_power"] = float(np.mean(bucket[m]["power"]))
                    row[f"{m}_fdp"] = float(np.mean(bucket[m]["fdp"]))
                for m in g_rej:
                    row[f"{m}_global"] = float(np.mean(g_rej[m]))
                rows.append(row)
                print(
                    f"  {kind} k={k} a={amp:.2f} "
                    f"cmi={row['cmi_power']:.2f} corr={row['corr_power']:.2f} "
                    f"quad={row['quad_power']:.2f} dcor={row['dcor_power']:.2f} "
                    f"g_cmi={row['cmi_global']:.2f} g_corr={row['corr_global']:.2f} "
                    f"rho*sqrt(k)={row['rho_sqrt_k']:.2f}/{row['bonferroni_scale']:.2f}",
                    flush=True,
                )
    return rows


def write_summary(path, payload):
    lines = ["# Idea 20 rare local dependence", "", f"runtime_sec: {payload['runtime_sec']:.1f}", ""]
    for name, block in payload["blocks"].items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"window purity: {block['scan']['window_purity_mean']:.3f}")
        lines.append("")
        lines.append("| scan | power | FDP | false | discoveries | any-hit | HC |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in LOCAL_METHODS:
            s = block["scan"][m]
            lines.append(
                f"| {m} | {s['power_mean']:.3f} ± {s['power_sd']:.3f} | "
                f"{s['fdp_mean']:.3f} ± {s['fdp_sd']:.3f} | {s['n_false_mean']:.2f} | "
                f"{s['n_disc_mean']:.2f} | {s['any_hit_rate']:.2f} | {s['hc_mean']:.2f} |"
            )
        lines.append("")
        lines.append(
            "global reject: "
            + ", ".join(f"{m}={block['scan'][f'global_{m}_reject']:.2f}" for m in ["corr", "quad", "cmi"])
        )
        lines.append("")
        lines.append("| oracle | power | FDP | HC |")
        lines.append("|---|---:|---:|---:|")
        for m in LOCAL_METHODS:
            s = block["oracle"][m]
            lines.append(
                f"| {m} | {s['power_mean']:.3f} ± {s['power_sd']:.3f} | {s['fdp_mean']:.3f} | {s['hc_mean']:.2f} |"
            )
        lines.append("")
        for a, b in [("cmi", "corr"), ("cmi", "quad"), ("cmi", "dcor"), ("dcor", "corr")]:
            d, t = block["paired"][f"scan_{a}_minus_{b}"]
            lines.append(f"scan {a}-{b} power delta {d:+.3f}, t={t:+.2f}")
        lines.append("")
    if payload.get("boundary"):
        lines.append("## boundary")
        lines.append("")
        lines.append("| kind | k | a | cmi | corr | quad | dcor | g_cmi | g_corr | rho*sqrt(k) | scale |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in payload["boundary"]:
            lines.append(
                f"| {row['kind']} | {row['k']} | {row['amplitude']:.2f} | {row['cmi_power']:.2f} | "
                f"{row['corr_power']:.2f} | {row['quad_power']:.2f} | {row['dcor_power']:.2f} | "
                f"{row['cmi_global']:.2f} | {row['corr_global']:.2f} | {row['rho_sqrt_k']:.2f} | "
                f"{row['bonferroni_scale']:.2f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--n-comm", type=int, default=48)
    p.add_argument("--comm-size", type=int, default=64)
    p.add_argument("--n-rare", type=int, default=1)
    p.add_argument("--n-perm", type=int, default=399)
    p.add_argument("--n-null", type=int, default=1499)
    p.add_argument("--fdr-q", type=float, default=0.10)
    p.add_argument("--p-in", type=float, default=0.55)
    p.add_argument("--p-out", type=float, default=0.0010)
    p.add_argument("--ksg-k", type=int, default=3)
    p.add_argument("--linear-amp", type=float, default=0.75)
    p.add_argument("--quad-amp", type=float, default=0.90)
    p.add_argument("--boundary-kinds", nargs="+", default=["linear", "quadratic"])
    p.add_argument("--boundary-sizes", type=int, nargs="+", default=[32, 64])
    p.add_argument("--boundary-amps", type=float, nargs="+", default=[0.35, 0.55, 0.75, 1.00, 1.30])
    p.add_argument("--boundary-seeds", type=int, default=6)
    p.add_argument("--boundary-perm", type=int, default=199)
    p.add_argument("--skip-boundary", action="store_true")
    p.add_argument("--pilot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    common = dict(
        n_comm=args.n_comm,
        comm_size=args.comm_size,
        n_rare=args.n_rare,
        n_perm=args.n_perm,
        fdr_q=args.fdr_q,
        p_in=args.p_in,
        p_out=args.p_out,
        ksg_k=args.ksg_k,
        n_null=args.n_null,
    )

    if args.pilot:
        for kind, amps in [("linear", [0.55, 0.85, 1.15]), ("quadratic", [0.80, 1.10, 1.50])]:
            for amp in amps:
                print(f"PILOT {kind} a={amp}", flush=True)
                runs = run_block(list(range(4)), amplitude=amp, kind=kind, **common)
                scan = summarize_method_block(runs, "methods")
                ora = summarize_method_block(runs, "oracle")
                print(
                    "  scan "
                    + " ".join(f"{m}={scan[m]['power_mean']:.2f}/fdp{scan[m]['fdp_mean']:.2f}" for m in LOCAL_METHODS)
                    + " | oracle "
                    + " ".join(f"{m}={ora[m]['power_mean']:.2f}" for m in LOCAL_METHODS)
                    + " | global "
                    + " ".join(f"{m}={scan[f'global_{m}_reject']:.2f}" for m in ["corr", "quad", "cmi"]),
                    flush=True,
                )
        print(f"pilot seconds {time.time()-t0:.1f}", flush=True)
        return

    blocks = {}
    all_runs = {}
    settings = [("null", "null", 0.0), ("linear", "linear", args.linear_amp), ("quadratic", "quadratic", args.quad_amp)]
    for name, kind, amp in settings:
        print(f"Running {name} a={amp}", flush=True)
        runs = run_block(list(range(args.seeds)), amplitude=amp, kind=kind, **common)
        all_runs[name] = runs
        paired = {}
        for a, b in [("cmi", "corr"), ("cmi", "quad"), ("cmi", "dcor"), ("dcor", "corr"), ("quad", "cmi")]:
            paired[f"scan_{a}_minus_{b}"] = paired_delta(runs, "methods", a, b, "power")
            paired[f"oracle_{a}_minus_{b}"] = paired_delta(runs, "oracle", a, b, "power")
        blocks[name] = {
            "scan": summarize_method_block(runs, "methods"),
            "oracle": summarize_method_block(runs, "oracle"),
            "paired": paired,
        }

    boundary = []
    if not args.skip_boundary:
        print("Boundary sweep", flush=True)
        boundary = detection_boundary(args)

    runtime = time.time() - t0
    # Drop bulky per-seed arrays from the markdown path; keep them in JSON.
    payload = {
        "runtime_sec": runtime,
        "args": vars(args),
        "blocks": blocks,
        "boundary": boundary,
        "runs": all_runs,
    }
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2))
    write_summary(out_dir / "summary.md", payload)
    print(f"Done in {runtime:.1f}s", flush=True)


if __name__ == "__main__":
    main()
