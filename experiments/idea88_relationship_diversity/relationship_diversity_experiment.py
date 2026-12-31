#!/usr/bin/env python3
"""Idea #88/#89: relationship diversity as an active-learning objective.

Relationship of a labeled node is a local response fingerprint: the ridge
coefficients of y on phi(x) = [1, x0, x1, x0^2, x1^2, x0*x1], fit on labeled
nodes that are nearby in the scenario context.

Effective relationship diversity of those fingerprints is the participation ratio
    D_eff = (sum lambda_j)^2 / sum lambda_j^2
of the RBF kernel. D_eff = 1 when every fingerprint agrees; D_eff grows as the
labeled set covers distinct local responses.

The relationship-diversity selector never sees true regimes. The oracle does.

A fixed test set is held out before any labeling, so a method cannot improve
held-out MSE merely by labeling the test nodes. Label budget is 5% of all nodes,
drawn from the query pool.

CPU experiment. Writes results/summary.md and results/runs.json.

Reproduce:
    python3 relationship_diversity_experiment.py --seeds 10 --n 4000 --scenarios S,F,H
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


# Target masses are approximate; compact disks make the realized masses drift.
REGIME_NAMES = ["pos-linear", "neg-linear", "quadratic", "threshold", "interaction"]
HELD_OUT = (3, 4)
RARE = 4
NOISE = 0.35
MIN_LOCAL = 12
MAX_LOCAL = 36
RIDGE = 0.25
FINGER_K = 16


def phi(X: np.ndarray) -> np.ndarray:
    x0 = X[:, 0]
    x1 = X[:, 1]
    return np.column_stack([np.ones(len(X)), x0, x1, x0 ** 2, x1 ** 2, x0 * x1])


def apply_response(regime: np.ndarray, X: np.ndarray) -> np.ndarray:
    x0 = X[:, 0]
    x1 = X[:, 1]
    y = np.empty(len(X), dtype=np.float64)
    y[regime == 0] = 1.0 * x0[regime == 0] + 0.45 * x1[regime == 0]
    y[regime == 1] = -1.15 * x0[regime == 1] + 0.35 * x1[regime == 1]
    y[regime == 2] = 1.15 * (x0[regime == 2] ** 2) - 1.0
    y[regime == 3] = 1.35 * np.tanh(3.5 * x0[regime == 3])
    y[regime == 4] = 1.45 * x0[regime == 4] * x1[regime == 4]
    return y


def standardize(A: np.ndarray) -> np.ndarray:
    mu = A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True) + 1e-8
    return (A - mu) / sd


def paint_disks(points: np.ndarray, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Background regime 0. Later, smaller disks overwrite earlier ones."""
    regime = np.zeros(len(points), dtype=np.int64)
    for r in range(1, len(radii)):
        dist = np.linalg.norm(points - centers[r], axis=1)
        regime[dist <= radii[r]] = r
    return regime


def make_dataset(scenario: str, seed: int, n: int) -> dict:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1.0, size=(n, 2))
    X = rng.normal(size=(n, 4))

    if scenario == "S":
        # Mechanisms occupy compact spatial disks. Features are independent of
        # the mechanism, so feature diversity is blind to the relationship.
        centers = np.array(
            [[0.50, 0.50], [0.22, 0.24], [0.78, 0.24], [0.24, 0.78], [0.76, 0.76]],
            dtype=np.float64,
        )
        radii = np.array([0.0, 0.20, 0.16, 0.12, 0.09], dtype=np.float64)
        regime = paint_disks(coords, centers, radii)
        context = standardize(coords)
        radius = 0.45
    elif scenario == "F":
        # Mechanisms occupy compact regions of feature space and are spatially
        # mixed. The rare interaction sits in an interior feature disk, not on
        # a tail, so chasing feature extremes is not the same as covering it.
        feat2 = X[:, :2]
        # Rare interaction sits off the origin, where x0*x1 disagrees with the
        # linear mechanisms. A disk on the origin would make the wrong mechanism
        # look accurate, because both responses are near zero there.
        centers = np.array(
            [[0.0, 0.0], [-1.35, -1.15], [1.40, -1.20], [-1.25, 1.30], [0.15, 1.85]],
            dtype=np.float64,
        )
        radii = np.array([0.0, 0.78, 0.66, 0.52, 0.46], dtype=np.float64)
        regime = paint_disks(feat2, centers, radii)
        context = standardize(X)
        radius = 0.70
    elif scenario == "H":
        # Hidden mechanism: independent of coordinates and features.
        probs = np.array([0.68, 0.14, 0.10, 0.05, 0.03])
        regime = rng.choice(5, size=n, p=probs)
        context = standardize(np.hstack([coords, X]))
        radius = 0.85
    else:
        raise ValueError(scenario)

    y = apply_response(regime, X) + rng.normal(scale=NOISE, size=n)
    y = (y - y.mean()) / (y.std() + 1e-12)
    return {
        "coords": coords,
        "X": X,
        "y": y,
        "regime": regime,
        "context": context,
        "features": standardize(X),
        "scenario": scenario,
        "radius": radius,
    }


def ridge_weighted(Phi: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    Pw = Phi * w[:, None]
    A = Phi.T @ Pw + lam * np.eye(Phi.shape[1])
    b = Phi.T @ (w * y)
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def _neighborhood(context, labeled, query, radius):
    """Labeled neighbors inside radius, at least MIN_LOCAL, at most MAX_LOCAL."""
    labeled = np.asarray(labeled, dtype=np.int64)
    k = min(max(MAX_LOCAL, MIN_LOCAL), labeled.size)
    nn = NearestNeighbors(n_neighbors=k, algorithm="kd_tree")
    nn.fit(context[labeled])
    dist, idx = nn.kneighbors(query)
    picks = []
    for i in range(query.shape[0]):
        d = dist[i]
        take = np.where(d <= radius)[0]
        if take.size < MIN_LOCAL:
            take = np.arange(min(MIN_LOCAL, d.size))
        if take.size > MAX_LOCAL:
            take = take[:MAX_LOCAL]
        picks.append((labeled[idx[i, take]], d[take]))
    return picks


def local_predict(context, X, y, labeled, radius) -> np.ndarray:
    labeled = np.asarray(labeled, dtype=np.int64)
    Phi = phi(X)
    n = len(y)
    if labeled.size < 8:
        coef = np.zeros(Phi.shape[1])
        if labeled.size:
            coef = ridge_weighted(Phi[labeled], y[labeled], np.ones(labeled.size), RIDGE)
        return Phi @ coef

    lo, hi = np.quantile(y[labeled], [0.01, 0.99])
    span = float(hi - lo) + 1e-6
    lo -= 0.15 * span
    hi += 0.15 * span
    pred = np.empty(n, dtype=np.float64)
    for i, (nbr, dd) in enumerate(_neighborhood(context, labeled, context, radius)):
        bw = float(dd.max()) + 1e-6
        w = np.exp(-0.5 * (dd / (0.55 * bw)) ** 2)
        coef = ridge_weighted(Phi[nbr], y[nbr], w, RIDGE)
        pred[i] = float(np.clip(Phi[i] @ coef, lo, hi))
    return pred


def fingerprints(context, X, y, labeled, radius) -> np.ndarray:
    labeled = np.asarray(labeled, dtype=np.int64)
    Phi = phi(X)
    out = np.zeros((labeled.size, Phi.shape[1]), dtype=np.float64)
    if labeled.size == 0:
        return out
    for t, (nbr, dd) in enumerate(_neighborhood(context, labeled, context[labeled], radius)):
        bw = float(dd.max()) + 1e-6
        w = np.exp(-0.5 * (dd / (0.55 * bw)) ** 2)
        out[t] = ridge_weighted(Phi[nbr], y[nbr], w, RIDGE)
    return out


def effective_diversity(R: np.ndarray) -> float:
    if R.shape[0] <= 1:
        return float(max(R.shape[0], 0))
    Z = standardize(R)
    rng = np.random.default_rng(0)
    sample = Z if Z.shape[0] <= 90 else Z[rng.choice(Z.shape[0], size=90, replace=False)]
    d2 = ((sample[:, None, :] - sample[None, :, :]) ** 2).sum(axis=2)
    tri = d2[np.triu_indices(sample.shape[0], k=1)]
    med = float(np.median(tri)) if tri.size else 0.0
    if not np.isfinite(med) or med <= 1e-12:
        return 1.0
    gamma = 1.0 / med
    K = np.exp(-gamma * ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2))
    evals = np.clip(np.linalg.eigvalsh(K), 0.0, None)
    s2 = float(np.square(evals).sum())
    if s2 <= 1e-18:
        return 1.0
    s1 = float(evals.sum())
    return (s1 * s1) / s2


def evaluate(data, labeled, test_idx) -> dict:
    labeled = np.asarray(labeled, dtype=np.int64)
    pred = local_predict(data["context"], data["X"], data["y"], labeled, data["radius"])
    err = (pred - data["y"]) ** 2
    regime = data["regime"]
    test = np.zeros(len(regime), dtype=bool)
    test[test_idx] = True
    held = test & np.isin(regime, HELD_OUT)
    rare = test & (regime == RARE)
    per = []
    for r in range(5):
        m = test & (regime == r)
        per.append(float(err[m].mean()) if np.any(m) else float("nan"))
    counts = np.bincount(regime[labeled], minlength=5)
    R = fingerprints(data["context"], data["X"], data["y"], labeled, data["radius"])
    return {
        "mse_test": float(err[test].mean()),
        "mse_heldout": float(err[held].mean()) if np.any(held) else float("nan"),
        "mse_rare": float(err[rare].mean()) if np.any(rare) else float("nan"),
        "mse_majority": float(err[test & (regime == 0)].mean()),
        "mse_balanced": float(np.nanmean(per)),
        "mse_by_regime": per,
        "counts": counts.tolist(),
        "heldout_labels": int(counts[list(HELD_OUT)].sum()),
        "rare_labels": int(counts[RARE]),
        "regimes_ge8": int((counts >= 8).sum()),
        "min_regime_labels": int(counts.min()),
        "d_eff": float(effective_diversity(R)),
        "n_labeled": int(labeled.size),
        "test_heldout_n": int(held.sum()),
        "test_rare_n": int(rare.sum()),
    }


def split_test(n: int, seed: int, test_frac: float = 0.25):
    rng = np.random.default_rng(seed)
    test_idx = rng.choice(n, size=int(round(test_frac * n)), replace=False)
    pool = np.setdiff1d(np.arange(n), test_idx, assume_unique=False)
    return pool, test_idx


def kcenter_pool(points: np.ndarray, pool: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    """Greedy k-center restricted to the query pool."""
    sub = points[pool]
    budget = min(budget, len(pool))
    first = int(rng.integers(len(pool)))
    chosen_local = [first]
    diff = sub - sub[first]
    mind = np.einsum("ij,ij->i", diff, diff)
    mind[first] = -1.0
    while len(chosen_local) < budget:
        j = int(np.argmax(mind))
        chosen_local.append(j)
        diff = sub - sub[j]
        mind = np.minimum(mind, np.einsum("ij,ij->i", diff, diff))
        mind[j] = -1.0
    return pool[np.array(chosen_local, dtype=np.int64)]


def select_random(pool, budget, rng):
    return rng.choice(pool, size=budget, replace=False)


def select_feat_div(features, pool, budget, rng):
    sub = features[pool]
    km = KMeans(
        n_clusters=budget,
        init="k-means++",
        n_init=1,
        random_state=int(rng.integers(1_000_000_000)),
    )
    km.fit(sub)
    nn = NearestNeighbors(n_neighbors=min(6, len(pool)), algorithm="kd_tree")
    nn.fit(sub)
    _, idx = nn.kneighbors(km.cluster_centers_)
    used = set()
    chosen = []
    for row in idx:
        pick = None
        for j in row:
            if int(j) not in used:
                pick = int(j)
                break
        if pick is None:
            for j in range(len(pool)):
                if j not in used:
                    pick = j
                    break
        used.add(pick)
        chosen.append(int(pool[pick]))
    return np.array(chosen, dtype=np.int64)


def select_uncertainty(data, pool, budget, rng, batch=25, boot=4):
    context, X, y = data["context"], data["X"], data["y"]
    pool = np.asarray(pool, dtype=np.int64)
    labeled = list(map(int, rng.choice(pool, size=min(12, budget), replace=False)))
    labeled_set = set(labeled)
    pool_set_order = pool
    while len(labeled) < budget:
        lab = np.array(labeled, dtype=np.int64)
        preds = []
        for _ in range(boot):
            draw = np.unique(rng.choice(lab, size=lab.size, replace=True))
            if draw.size < 8:
                draw = lab
            preds.append(local_predict(context, X, y, draw, data["radius"]))
        var = np.var(np.stack(preds, axis=0), axis=0)
        score = np.full(len(y), -1.0)
        score[pool_set_order] = var[pool_set_order]
        for j in labeled_set:
            score[j] = -1.0
        take = min(batch, budget - len(labeled))
        cand = np.argpartition(-score, take - 1)[:take]
        for j in cand:
            j = int(j)
            if j not in labeled_set and score[j] >= 0:
                labeled.append(j)
                labeled_set.add(j)
        if len(labeled) == len(labeled_set) and len(labeled) < budget and take > 0:
            # If a round added nothing, fill randomly from the pool.
            if len(labeled) == lab.size:
                rest = [int(i) for i in pool if int(i) not in labeled_set]
                rng.shuffle(rest)
                for j in rest[: budget - len(labeled)]:
                    labeled.append(j)
                    labeled_set.add(j)
    return np.array(labeled[:budget], dtype=np.int64)


def select_oracle(data, pool, budget, rng):
    regime = data["regime"]
    context = data["context"]
    pool = np.asarray(pool, dtype=np.int64)
    sizes = np.array([(regime[pool] == r).sum() for r in range(5)])
    floor = np.minimum(sizes, 14)
    alloc = floor.copy()
    remain = budget - int(alloc.sum())
    if remain < 0:
        alloc[:] = 0
        remain = budget
        for r in np.argsort(sizes):
            if remain <= 0:
                break
            alloc[r] = min(1, int(sizes[r]))
            remain -= int(alloc[r])
    if remain > 0:
        cap = sizes - alloc
        weights = sizes.astype(np.float64)
        weights /= weights.sum()
        extra = np.minimum(np.floor(weights * remain).astype(np.int64), cap)
        short = remain - int(extra.sum())
        for r in np.argsort(sizes):
            if short <= 0:
                break
            room = int(sizes[r] - alloc[r] - extra[r])
            add = min(max(room, 0), short)
            extra[r] += add
            short -= add
        alloc = alloc + extra
    chosen = []
    for r in range(5):
        idx = pool[regime[pool] == r]
        k = int(min(alloc[r], idx.size))
        if k <= 0 or idx.size == 0:
            continue
        # k-center inside the regime, in context space
        local = kcenter_pool(context, idx, k, rng)
        chosen.extend(map(int, local))
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) < budget:
        rest = [int(i) for i in pool if int(i) not in set(chosen)]
        rng.shuffle(rest)
        chosen.extend(rest[: budget - len(chosen)])
    return np.array(chosen[:budget], dtype=np.int64)


def _small_fingerprints(data, labeled, k=6):
    """Short-window fingerprints. A wide window mixes mechanisms and hides rare ones."""
    labeled = np.asarray(labeled, dtype=np.int64)
    Phi = phi(data["X"])
    out = np.zeros((labeled.size, Phi.shape[1]), dtype=np.float64)
    context = data["context"]
    for t, i in enumerate(labeled):
        d = np.linalg.norm(context[labeled] - context[i], axis=1)
        take = np.argsort(d)[: min(k, labeled.size)]
        nbr = labeled[take]
        out[t] = ridge_weighted(Phi[nbr], data["y"][nbr], np.ones(nbr.size), 0.15)
    return out


def select_rel_div(data, pool, budget, rng, batch=20):
    """Relationship-diversity acquisition, blind to true regimes.

    Objective: increase coverage of local response fingerprints that differ from
    the dominant relationship. 35% of the budget is a context k-center pilot.
    Each later batch spends half its labels near labeled nodes whose short-window
    fingerprint is far from the median fingerprint, and half on context
    exploration so a mechanism missed by the pilot can still be discovered.
    """
    context = data["context"]
    pool = np.asarray(pool, dtype=np.int64)
    pool_set = set(map(int, pool))
    pilot_n = max(16, int(round(0.35 * budget)))
    labeled = list(map(int, kcenter_pool(context, pool, pilot_n, rng)))
    labeled_set = set(labeled)

    while len(labeled) < budget:
        lab = np.array(labeled, dtype=np.int64)
        Z = standardize(_small_fingerprints(data, lab, k=6))
        center = np.median(Z, axis=0)
        novelty = np.linalg.norm(Z - center, axis=1)
        n_anchor = max(4, lab.size // 5)
        anchors = lab[np.argsort(-novelty)[:n_anchor]]

        d_anchor = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(context[anchors]).kneighbors(context)[0][:, 0]
        d_lab = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(context[lab]).kneighbors(context)[0][:, 0]

        take = min(batch, budget - len(labeled))
        n_exploit = max(1, take // 2)
        exploit = []
        for j in np.argsort(d_anchor):
            j = int(j)
            if j in labeled_set or j not in pool_set:
                continue
            exploit.append(j)
            if len(exploit) >= n_exploit:
                break
        explore = []
        chosen = set(exploit)
        for j in np.argsort(-d_lab):
            j = int(j)
            if j in labeled_set or j not in pool_set or j in chosen:
                continue
            explore.append(j)
            if len(explore) >= take - n_exploit:
                break
        added = 0
        for j in exploit + explore:
            if j not in labeled_set and len(labeled) < budget:
                labeled.append(j)
                labeled_set.add(j)
                added += 1
        if added == 0:
            rest = [int(i) for i in pool if int(i) not in labeled_set]
            rng.shuffle(rest)
            for j in rest[: budget - len(labeled)]:
                labeled.append(j)
                labeled_set.add(j)

    return np.array(labeled[:budget], dtype=np.int64)


def mean_sd(xs):
    a = np.asarray(xs, dtype=np.float64)
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return float(np.nanmean(a)), sd


def paired_lower(a, b):
    """Positive delta means a has lower error than b."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    mu, sd = mean_sd(d)
    t = mu / (sd / math.sqrt(d.size)) if sd > 1e-15 else float("inf")
    return {"delta": mu, "sd": sd, "t": float(t), "n": int(d.size)}


METHODS = ["random", "uncertainty", "feat-div", "coreset", "rel-div", "oracle", "space-coreset"]


def run_scenario(scenario, seeds, n, label_frac):
    budget = int(round(label_frac * n))
    store = {m: [] for m in METHODS}
    regime_mass = []
    t0 = time.time()
    for s in range(seeds):
        data_seed = 1000 + 31 * s + 101 * (ord(scenario) - 64)
        data = make_dataset(scenario, data_seed, n)
        pool, test_idx = split_test(n, seed=5000 + s)
        regime_mass.append(np.bincount(data["regime"], minlength=5).tolist())
        selections = {
            "random": select_random(pool, budget, np.random.default_rng(6000 + s)),
            "feat-div": select_feat_div(data["features"], pool, budget, np.random.default_rng(7000 + s)),
            "coreset": kcenter_pool(data["features"], pool, budget, np.random.default_rng(8000 + s)),
            "space-coreset": kcenter_pool(standardize(data["coords"]), pool, budget, np.random.default_rng(9000 + s)),
            "oracle": select_oracle(data, pool, budget, np.random.default_rng(11000 + s)),
            "uncertainty": select_uncertainty(data, pool, budget, np.random.default_rng(12000 + s)),
            "rel-div": select_rel_div(data, pool, budget, np.random.default_rng(13000 + s)),
        }
        for m, lab in selections.items():
            if len(np.unique(lab)) != budget:
                raise RuntimeError(f"{scenario} {m} seed {s} produced {len(np.unique(lab))} labels, budget {budget}")
            if np.intersect1d(lab, test_idx).size:
                raise RuntimeError(f"{scenario} {m} labeled a test node")
            rec = evaluate(data, lab, test_idx)
            rec["seed"] = s
            store[m].append(rec)
        print(f"  {scenario} seed {s+1}/{seeds}  {time.time()-t0:.1f}s", flush=True)
    return {
        "scenario": scenario,
        "n": n,
        "budget": budget,
        "label_frac": label_frac,
        "regime_mass": regime_mass,
        "runs": store,
    }


def run_size_vs_diversity(seeds, n, label_frac):
    rows = []
    budget5 = int(round(label_frac * n))
    budget15 = int(round(0.15 * n))
    for s in range(seeds):
        data = make_dataset("S", 1000 + 31 * s + 101 * (ord("S") - 64), n)
        pool, test_idx = split_test(n, seed=5000 + s)
        rng = np.random.default_rng(14000 + s)
        majority = pool[np.isin(data["regime"][pool], [0, 1])]
        pack = {
            "rand-5": select_random(pool, budget5, np.random.default_rng(15000 + s)),
            "rand-15": select_random(pool, min(budget15, len(pool)), np.random.default_rng(16000 + s)),
            "majority-15": rng.choice(majority, size=min(budget15, len(majority)), replace=False),
            "oracle-5": select_oracle(data, pool, budget5, np.random.default_rng(17000 + s)),
            "rel-div-5": select_rel_div(data, pool, budget5, np.random.default_rng(18000 + s)),
        }
        rec = {"seed": s}
        for name, lab in pack.items():
            ev = evaluate(data, lab, test_idx)
            rec[name] = {k: ev[k] for k in [
                "mse_heldout", "mse_rare", "mse_balanced", "mse_test", "d_eff", "heldout_labels", "rare_labels", "n_labeled"
            ]}
        rows.append(rec)
        print(f"  size-vs-div seed {s+1}/{seeds}", flush=True)
    return {"n": n, "rows": rows}


METRICS = [
    "mse_test",
    "mse_heldout",
    "mse_rare",
    "mse_majority",
    "mse_balanced",
    "heldout_labels",
    "rare_labels",
    "regimes_ge8",
    "min_regime_labels",
    "d_eff",
]


def summarize(block):
    out = {
        "scenario": block["scenario"],
        "n": block["n"],
        "budget": block["budget"],
        "regime_mass_mean": np.mean(np.array(block["regime_mass"]), axis=0).tolist(),
        "methods": {},
        "paired": {},
    }
    for m, runs in block["runs"].items():
        out["methods"][m] = {}
        for k in METRICS:
            mu, sd = mean_sd([r[k] for r in runs])
            out["methods"][m][k] = {"mean": mu, "sd": sd}
    rd = block["runs"]["rel-div"]
    for m in block["runs"]:
        if m == "rel-div":
            continue
        for metric in ("mse_heldout", "mse_rare", "mse_balanced", "mse_test"):
            out["paired"][f"rel-div_vs_{m}_{metric}"] = paired_lower(
                [r[metric] for r in rd],
                [r[metric] for r in block["runs"][m]],
            )
    return out


def summarize_size(block):
    names = ["rand-5", "rand-15", "majority-15", "oracle-5", "rel-div-5"]
    out = {"n": block["n"], "methods": {}, "paired": {}}
    for name in names:
        out["methods"][name] = {}
        for k in ["mse_heldout", "mse_rare", "mse_balanced", "mse_test", "d_eff", "heldout_labels", "rare_labels"]:
            mu, sd = mean_sd([row[name][k] for row in block["rows"]])
            out["methods"][name][k] = {"mean": mu, "sd": sd}
    contrasts = [
        ("oracle-5", "rand-15"),
        ("oracle-5", "majority-15"),
        ("oracle-5", "rand-5"),
        ("rel-div-5", "rand-15"),
        ("rel-div-5", "rand-5"),
        ("rand-15", "majority-15"),
        ("rand-5", "majority-15"),
        ("rand-15", "rand-5"),
    ]
    for a, b in contrasts:
        for metric in ("mse_heldout", "mse_rare", "mse_balanced"):
            out["paired"][f"{a}_beats_{b}_{metric}"] = paired_lower(
                [row[a][metric] for row in block["rows"]],
                [row[b][metric] for row in block["rows"]],
            )
    return out


def fmt(mu, sd, digits=3):
    return f"{mu:.{digits}f} ± {sd:.{digits}f}"


def write_summary(path, summaries, size_sum, elapsed, seeds):
    lines = [
        "# Idea 88/89 relationship-diversity experiment",
        "",
        f"seeds={seeds}  elapsed_sec={elapsed:.1f}",
        "",
        "Held-out regimes: threshold and interaction. Rare regime: interaction.",
        "MSE is computed on a fixed test set that is never labeled.",
        "Positive paired delta means the first method has lower MSE.",
        "",
    ]
    for sm in summaries:
        mass = ", ".join(f"{v:.0f}" for v in sm["regime_mass_mean"])
        lines.append(f"## Scenario {sm['scenario']}  n={sm['n']}  budget={sm['budget']}  mean regime counts=[{mass}]")
        lines.append("")
        lines.append("| method | held-out MSE | rare MSE | balanced MSE | test MSE | held-out labels | rare labels | regimes≥8 | D_eff |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, rec in sm["methods"].items():
            lines.append(
                "| {m} | {h} | {r} | {b} | {t} | {hl} | {rl} | {rg} | {d} |".format(
                    m=m,
                    h=fmt(rec["mse_heldout"]["mean"], rec["mse_heldout"]["sd"]),
                    r=fmt(rec["mse_rare"]["mean"], rec["mse_rare"]["sd"]),
                    b=fmt(rec["mse_balanced"]["mean"], rec["mse_balanced"]["sd"]),
                    t=fmt(rec["mse_test"]["mean"], rec["mse_test"]["sd"]),
                    hl=fmt(rec["heldout_labels"]["mean"], rec["heldout_labels"]["sd"], 1),
                    rl=fmt(rec["rare_labels"]["mean"], rec["rare_labels"]["sd"], 1),
                    rg=fmt(rec["regimes_ge8"]["mean"], rec["regimes_ge8"]["sd"], 2),
                    d=fmt(rec["d_eff"]["mean"], rec["d_eff"]["sd"], 2),
                )
            )
        lines.append("")
        lines.append("Paired comparisons, rel-div versus others:")
        lines.append("")
        for k, v in sm["paired"].items():
            if k.endswith("mse_heldout") or k.endswith("mse_rare") or k.endswith("mse_balanced"):
                lines.append(f"- {k}: Δ={v['delta']:+.4f} ± {v['sd']:.4f}  t={v['t']:+.2f}")
        lines.append("")
    lines.append("## Size versus relationship diversity (Scenario S)")
    lines.append("")
    lines.append("| set | held-out MSE | rare MSE | balanced MSE | test MSE | held-out labels | D_eff |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m, rec in size_sum["methods"].items():
        lines.append(
            "| {m} | {h} | {r} | {b} | {t} | {hl} | {d} |".format(
                m=m,
                h=fmt(rec["mse_heldout"]["mean"], rec["mse_heldout"]["sd"]),
                r=fmt(rec["mse_rare"]["mean"], rec["mse_rare"]["sd"]),
                b=fmt(rec["mse_balanced"]["mean"], rec["mse_balanced"]["sd"]),
                t=fmt(rec["mse_test"]["mean"], rec["mse_test"]["sd"]),
                hl=fmt(rec["heldout_labels"]["mean"], rec["heldout_labels"]["sd"], 1),
                d=fmt(rec["d_eff"]["mean"], rec["d_eff"]["sd"], 2),
            )
        )
    lines.append("")
    for k, v in size_sum["paired"].items():
        lines.append(f"- {k}: Δ={v['delta']:+.4f} ± {v['sd']:.4f}  t={v['t']:+.2f}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--label-frac", type=float, default=0.05)
    p.add_argument("--scenarios", type=str, default="S,F,H")
    args = p.parse_args()

    outdir = Path(__file__).resolve().parent / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summaries = []
    raw = {}
    for sc in [s.strip() for s in args.scenarios.split(",") if s.strip()]:
        print(f"scenario {sc}", flush=True)
        block = run_scenario(sc, args.seeds, args.n, args.label_frac)
        raw[sc] = block
        summaries.append(summarize(block))
    print("size vs diversity", flush=True)
    size_block = run_size_vs_diversity(args.seeds, args.n, args.label_frac)
    size_sum = summarize_size(size_block)
    elapsed = time.time() - t0
    payload = {
        "seeds": args.seeds,
        "n": args.n,
        "label_frac": args.label_frac,
        "elapsed_sec": elapsed,
        "summaries": summaries,
        "size_vs_diversity": size_sum,
        "raw": raw,
        "size_raw": size_block,
    }
    (outdir / "runs.json").write_text(json.dumps(payload), encoding="utf-8")
    write_summary(outdir / "summary.md", summaries, size_sum, elapsed, args.seeds)
    print(f"done in {elapsed:.1f}s", flush=True)
    print((outdir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
