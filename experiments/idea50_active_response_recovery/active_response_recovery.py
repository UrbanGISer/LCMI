#!/usr/bin/env python3
"""Idea #50: active learning for graph-local linear-head slope recovery.

Non-spatial stochastic block model. Locality is a graph-hop window, not a
geographic coordinate. Each node has a local linear head. The label budget is
5% of nodes. Acquisition rules never see true slopes.

Methods
-------
random, uncertainty, feature-diversity, slope-aopt (deployable), oracle.

The deployable rule scores a candidate by the drop in local slope variance of
every graph window that contains it. The oracle sees the true community and
the true noise scale, and applies the same slope-variance criterion inside
those communities. It is a ceiling, not a deployable method.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats


COMMUNITY_SIZES = (420, 360, 320, 280, 240, 180)
COMMUNITY_SLOPES = (1.25, 0.70, -0.35, -1.15, 0.15, 1.60)
COMMUNITY_INTERCEPTS = (0.40, -0.20, 0.80, -0.50, 0.10, 0.30)
P_IN = 0.055
# Sparse cross-block edges so a 2-hop window stays inside one community.
# Locality is still graph hops; community ids are not given to deployable rules.
P_OUT = 5e-5
HOPS = 2
RIDGE = 1e-2
MIN_LABELS = 8
BUDGET_FRAC = 0.05
PILOT_FRAC = 0.01
SLOPE_INDEX = 1  # coefficient of x1 in [1, x1, x2]


def make_sbm(rng: np.random.Generator):
    sizes = np.asarray(COMMUNITY_SIZES, dtype=int)
    n = int(sizes.sum())
    comm = np.repeat(np.arange(len(sizes)), sizes)
    adj = [[] for _ in range(n)]
    # Dense enough that a Python edge loop stays small: ~n * 20 edges.
    for a in range(len(sizes)):
        idx_a = np.flatnonzero(comm == a)
        for b in range(a, len(sizes)):
            idx_b = np.flatnonzero(comm == b)
            p = P_IN if a == b else P_OUT
            if a == b:
                # Upper triangle within block.
                iu = np.triu_indices(len(idx_a), k=1)
                draw = rng.random(len(iu[0])) < p
                src = idx_a[iu[0][draw]]
                dst = idx_a[iu[1][draw]]
            else:
                draw = rng.random((len(idx_a), len(idx_b))) < p
                src_i, dst_i = np.nonzero(draw)
                src = idx_a[src_i]
                dst = idx_b[dst_i]
            for u, v in zip(src.tolist(), dst.tolist()):
                adj[u].append(v)
                adj[v].append(u)
    adj = [np.asarray(sorted(set(neis)), dtype=np.int32) for neis in adj]
    return adj, comm


def hop_windows(adj, hops: int):
    n = len(adj)
    windows = []
    for i in range(n):
        seen = {i}
        frontier = [i]
        for _ in range(hops):
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    iv = int(v)
                    if iv not in seen:
                        seen.add(iv)
                        nxt.append(iv)
            frontier = nxt
            if not frontier:
                break
        windows.append(np.fromiter(seen, dtype=np.int32))
    return windows


def invert_membership(windows, n: int):
    members = [[] for _ in range(n)]
    for i, win in enumerate(windows):
        for j in win:
            members[int(j)].append(i)
    return [np.asarray(m, dtype=np.int32) for m in members]


def design_matrix(x1, x2):
    return np.column_stack([np.ones(len(x1)), x1, x2])


def noise_scale(x1, scenario: str):
    if scenario == "hetero":
        # High noise and low leverage near x1 = 0, matching the Fisher example.
        return 0.40 + 1.70 * np.exp(-(x1 ** 2) / 0.45)
    if scenario == "homo":
        return np.full(len(x1), 0.85)
    raise ValueError(scenario)


def simulate(rng: np.random.Generator, scenario: str):
    adj, comm = make_sbm(rng)
    n = len(adj)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    beta = np.asarray(COMMUNITY_SLOPES)[comm]
    intercept = np.asarray(COMMUNITY_INTERCEPTS)[comm]
    sigma = noise_scale(x1, scenario)
    y = intercept + beta * x1 + 0.25 * x2 + sigma * rng.normal(0.0, 1.0, size=n)
    return {
        "adj": adj,
        "comm": comm,
        "x1": x1,
        "x2": x2,
        "X": design_matrix(x1, x2),
        "y": y,
        "beta": beta,
        "sigma": sigma,
        "n": n,
    }


def local_fit(X, y, idx, ridge=RIDGE):
    """Ridge local linear head. Returns beta, gram inverse, residual variance."""
    p = X.shape[1]
    if len(idx) == 0:
        gram = ridge * np.eye(p)
        ginv = np.linalg.inv(gram)
        return np.zeros(p), ginv, 1.0
    Xl = X[idx]
    yl = y[idx]
    gram = Xl.T @ Xl + ridge * np.eye(p)
    ginv = np.linalg.inv(gram)
    beta = ginv @ (Xl.T @ yl)
    resid = yl - Xl @ beta
    dof = max(len(idx) - p, 1)
    var = float(np.sum(resid ** 2) / dof)
    var = max(var, 1e-4)
    return beta, ginv, var


class LocalState:
    """Cached local heads on a fixed collection of windows."""

    def __init__(self, X, y, windows, labeled):
        self.X = X
        self.y = y
        self.windows = windows
        self.labeled = labeled
        self.n = len(y)
        self.beta = np.zeros((len(windows), X.shape[1]))
        self.ginv = np.zeros((len(windows), X.shape[1], X.shape[1]))
        self.var = np.ones(len(windows))
        self.count = np.zeros(len(windows), dtype=int)
        self.refresh_all()

    def labeled_in(self, i):
        win = self.windows[i]
        return win[self.labeled[win]]

    def refresh_one(self, i):
        idx = self.labeled_in(i)
        beta, ginv, var = local_fit(self.X, self.y, idx)
        self.beta[i] = beta
        self.ginv[i] = ginv
        self.var[i] = var
        self.count[i] = len(idx)

    def refresh_all(self):
        for i in range(len(self.windows)):
            self.refresh_one(i)

    def refresh_affected(self, node, membership):
        for i in membership[node]:
            self.refresh_one(int(i))


def slope_rmse(beta_hat, beta_true):
    return float(np.sqrt(np.mean((beta_hat - beta_true) ** 2)))


def recover_slopes(X, y, windows, labeled, membership, max_hops_windows=None):
    """Recover the x1 slope at every node from labeled nodes in its window.

    If a window has fewer than MIN_LABELS labeled nodes, borrow labeled nodes
    from neighboring windows until the minimum is met or nothing remains.
    The borrowing rule is shared by every acquisition method.
    """
    n = len(y)
    slopes = np.zeros(n)
    adj_windows = windows
    for i in range(n):
        idx = adj_windows[i][labeled[adj_windows[i]]]
        if len(idx) < MIN_LABELS and max_hops_windows is not None:
            # Expand by one extra hop through already-built wider windows.
            wide = max_hops_windows[i]
            idx = wide[labeled[wide]]
        if len(idx) < 3:
            idx = np.flatnonzero(labeled)
        beta, _, _ = local_fit(X, y, idx)
        slopes[i] = beta[SLOPE_INDEX]
    return slopes


def predict_unlabeled_mse(X, y, state: LocalState, labeled):
    unlabeled = np.flatnonzero(~labeled)
    pred = np.einsum("ij,ij->i", X[unlabeled], state.beta[unlabeled])
    return float(np.mean((pred - y[unlabeled]) ** 2))


def estimate_node_sigma(state: LocalState, labeled, membership, fallback):
    """Deployable noise scale: mean squared local residual of labeled graph neighbors."""
    n = state.n
    sigma = np.full(n, fallback)
    resid2 = np.full(n, np.nan)
    lab_idx = np.flatnonzero(labeled)
    for j in lab_idx:
        # Residual under the local head centered at the labeled node.
        pred = float(state.X[j] @ state.beta[j])
        resid2[j] = (state.y[j] - pred) ** 2
    for q in range(n):
        neigh = state.windows[q]
        lab = neigh[labeled[neigh]]
        if len(lab) >= 3:
            sigma[q] = float(np.sqrt(np.mean(resid2[lab])))
        elif state.count[q] >= 3:
            sigma[q] = float(np.sqrt(state.var[q]))
    return np.maximum(sigma, 0.15)


def slope_variance(ginv):
    return float(ginv[SLOPE_INDEX, SLOPE_INDEX])


def reduction_if_added(ginv, z, weight):
    """Drop in slope variance after adding one weighted design row."""
    gz = ginv @ z
    denom = 1.0 + weight * float(z @ gz)
    if denom <= 1e-12:
        return 0.0
    num = weight * float(gz[SLOPE_INDEX] ** 2)
    return num / denom


def score_slope_aopt(state: LocalState, membership, sigma_node, candidates):
    """Drop in local slope variance, summed over graph windows that contain q.

    This is the linear-head form of the goal-oriented update in the idea note:
    the quantity of interest is the local slope, not the predicted response.
    """
    scores = np.full(state.n, -np.inf)
    c_var = state.ginv[:, SLOPE_INDEX, SLOPE_INDEX]
    for q in candidates:
        wins = membership[q]
        z = state.X[q]
        w = 1.0 / (sigma_node[q] ** 2)
        ginv = state.ginv[wins]
        gz = ginv @ z
        quad = np.einsum("ij,j->i", gz, z)
        denom = np.maximum(1.0 + w * quad, 1e-12)
        red = (w * gz[:, SLOPE_INDEX] ** 2) / denom
        # Weight poorly identified windows more heavily.
        scores[q] = float(np.sum(red * (1.0 + c_var[wins])))
    return scores


def score_uncertainty(state: LocalState, candidates):
    scores = np.full(state.n, -np.inf)
    for q in candidates:
        z = state.X[q]
        # Predictive variance of the local head centered at q.
        lev = float(z @ state.ginv[q] @ z)
        scores[q] = state.var[q] * (1.0 + lev)
        if state.count[q] < 3:
            scores[q] += 10.0
    return scores


def score_feature_diversity(Xfeat, labeled, candidates):
    scores = np.full(len(labeled), -np.inf)
    lab = np.flatnonzero(labeled)
    if len(lab) == 0:
        scores[candidates] = 0.0
        return scores
    # Min distance to the labeled set.
    diff = Xfeat[candidates][:, None, :] - Xfeat[lab][None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2)).min(axis=1)
    scores[candidates] = dist
    return scores


class OracleState:
    """Local heads on true communities, weighted by the true noise scale."""

    def __init__(self, X, y, comm, sigma, labeled):
        self.X = X
        self.y = y
        self.comm = comm
        self.sigma = sigma
        self.labeled = labeled
        self.groups = [np.flatnonzero(comm == c) for c in range(int(comm.max()) + 1)]
        self.ginv = []
        self.refresh()

    def refresh(self):
        self.ginv = []
        p = self.X.shape[1]
        for nodes in self.groups:
            idx = nodes[self.labeled[nodes]]
            gram = RIDGE * np.eye(p)
            for j in idx:
                w = 1.0 / (self.sigma[j] ** 2)
                z = self.X[j]
                gram = gram + w * np.outer(z, z)
            self.ginv.append(np.linalg.inv(gram))

    def score(self, candidates):
        scores = np.full(len(self.labeled), -np.inf)
        for q in candidates:
            c = int(self.comm[q])
            ginv = self.ginv[c]
            z = self.X[q]
            w = 1.0 / (self.sigma[q] ** 2)
            scores[q] = reduction_if_added(ginv, z, w) * (1.0 + slope_variance(ginv))
        return scores


def acquire(method, data, windows, wide_windows, membership, pilot, budget, rng):
    n = data["n"]
    labeled = np.zeros(n, dtype=bool)
    labeled[pilot] = True
    state = LocalState(data["X"], data["y"], windows, labeled)
    Xfeat = np.column_stack([
        (data["x1"] - data["x1"].mean()) / (data["x1"].std() + 1e-8),
        (data["x2"] - data["x2"].mean()) / (data["x2"].std() + 1e-8),
    ])
    fallback_sigma = float(np.std(data["y"][pilot])) if len(pilot) else 1.0
    n_comm = int(data["comm"].max()) + 1
    oracle_state = None
    if method == "oracle":
        oracle_state = OracleState(
            data["X"], data["y"], data["comm"], data["sigma"], labeled
        )

    while int(labeled.sum()) < budget:
        candidates = np.flatnonzero(~labeled)
        if method == "random":
            q = int(rng.choice(candidates))
        elif method == "uncertainty":
            scores = score_uncertainty(state, candidates)
            q = int(np.argmax(scores))
        elif method == "feat-div":
            scores = score_feature_diversity(Xfeat, labeled, candidates)
            q = int(np.argmax(scores))
        elif method == "slope-aopt":
            sigma_hat = estimate_node_sigma(state, labeled, membership, fallback_sigma)
            scores = score_slope_aopt(state, membership, sigma_hat, candidates)
            q = int(np.argmax(scores))
        elif method == "oracle":
            scores = oracle_state.score(candidates)
            q = int(np.argmax(scores))
        else:
            raise ValueError(method)
        labeled[q] = True
        state.labeled = labeled
        state.refresh_affected(q, membership)
        if oracle_state is not None:
            oracle_state.labeled = labeled
            oracle_state.refresh()

    slopes = recover_slopes(
        data["X"], data["y"], windows, labeled, membership, wide_windows
    )
    # Prediction uses the same graph-hop local head, refit on the final labels.
    state.refresh_all()
    return {
        "slope_rmse": slope_rmse(slopes, data["beta"]),
        "pred_mse": predict_unlabeled_mse(data["X"], data["y"], state, labeled),
        "sign_acc": float(np.mean(np.sign(slopes) == np.sign(data["beta"]))),
        "mean_abs_x1": float(np.mean(np.abs(data["x1"][labeled]))),
        "mean_sigma": float(np.mean(data["sigma"][labeled])),
        "labels_by_comm": np.bincount(data["comm"][labeled], minlength=n_comm).tolist(),
        "n_labels": int(labeled.sum()),
    }


def paired_summary(a, b):
    """Positive delta means a has lower error than b. a and b are error arrays."""
    diff = np.asarray(b) - np.asarray(a)
    if len(diff) < 2 or np.allclose(diff, diff[0]):
        tstat = 0.0 if np.allclose(diff, 0) else float(np.sign(diff.mean()) * np.inf)
        p = 1.0 if np.allclose(diff, 0) else 0.0
    else:
        tstat, p = stats.ttest_rel(b, a)
    return {
        "delta": float(diff.mean()),
        "t": float(tstat),
        "p": float(p),
        "n": int(len(diff)),
    }


def run_scenario(scenario, seeds, rng_seed0=0):
    methods = ["random", "uncertainty", "feat-div", "slope-aopt", "oracle"]
    rows = {m: [] for m in methods}
    graph_stats = []
    for s in range(seeds):
        rng = np.random.default_rng(rng_seed0 + 1000 * s + (0 if scenario == "hetero" else 17))
        data = simulate(rng, scenario)
        windows = hop_windows(data["adj"], HOPS)
        wide = hop_windows(data["adj"], HOPS + 1)
        membership = invert_membership(windows, data["n"])
        sizes = np.array([len(w) for w in windows])
        purity = np.array([
            np.mean(data["comm"][w] == data["comm"][i]) for i, w in enumerate(windows)
        ])
        graph_stats.append({
            "n": data["n"],
            "median_window": float(np.median(sizes)),
            "mean_window": float(np.mean(sizes)),
            "mean_degree": float(np.mean([len(a) for a in data["adj"]])),
            "mean_purity": float(purity.mean()),
        })
        budget = int(round(BUDGET_FRAC * data["n"]))
        pilot_n = max(MIN_LABELS, int(round(PILOT_FRAC * data["n"])))
        pilot = rng.choice(data["n"], size=pilot_n, replace=False)
        for m in methods:
            method_rng = np.random.default_rng(
                rng_seed0 + 1000 * s + 50 + methods.index(m)
            )
            out = acquire(m, data, windows, wide, membership, pilot, budget, method_rng)
            out["seed"] = s
            rows[m].append(out)
            print(
                f"[{scenario} seed {s}] {m:12s} "
                f"slope_rmse={out['slope_rmse']:.3f} "
                f"pred_mse={out['pred_mse']:.3f} "
                f"|x1|={out['mean_abs_x1']:.3f} labels={out['labels_by_comm']}",
                flush=True,
            )
    return rows, graph_stats


def summarize(rows):
    summary = {}
    for m, items in rows.items():
        summary[m] = {}
        for key in ("slope_rmse", "pred_mse", "sign_acc", "mean_abs_x1", "mean_sigma"):
            vals = np.array([it[key] for it in items], dtype=float)
            summary[m][key] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            }
    comparisons = {}
    base = {
        "slope_rmse": np.array([it["slope_rmse"] for it in rows["random"]]),
        "pred_mse": np.array([it["pred_mse"] for it in rows["random"]]),
    }
    for m in rows:
        if m == "random":
            continue
        comparisons[m] = {}
        for key in ("slope_rmse", "pred_mse"):
            other = np.array([it[key] for it in rows[m]])
            comparisons[m][key] = paired_summary(other, base[key])
    # Direct comparisons against the deployable rule.
    deploy = np.array([it["slope_rmse"] for it in rows["slope-aopt"]])
    vs_deploy = {}
    for m in ("uncertainty", "feat-div", "oracle", "random"):
        other = np.array([it["slope_rmse"] for it in rows[m]])
        # delta > 0 means slope-aopt has lower slope RMSE than m
        vs_deploy[m] = paired_summary(deploy, other)
    return summary, comparisons, vs_deploy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--scenarios", type=str, default="hetero,homo")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    payload = {"seeds": args.seeds, "scenarios": {}}
    lines = []
    for scenario in [s.strip() for s in args.scenarios.split(",") if s.strip()]:
        rows, graph_stats = run_scenario(scenario, args.seeds)
        summary, comparisons, vs_deploy = summarize(rows)
        payload["scenarios"][scenario] = {
            "graph": {
                "n": graph_stats[0]["n"],
                "median_window": float(np.mean([g["median_window"] for g in graph_stats])),
                "mean_window": float(np.mean([g["mean_window"] for g in graph_stats])),
                "mean_degree": float(np.mean([g["mean_degree"] for g in graph_stats])),
                "mean_purity": float(np.mean([g["mean_purity"] for g in graph_stats])),
            },
            "budget": int(round(BUDGET_FRAC * graph_stats[0]["n"])),
            "summary": summary,
            "vs_random": comparisons,
            "slope_aopt_vs": vs_deploy,
            "runs": rows,
        }
        lines.append(f"## scenario {scenario}")
        g = payload["scenarios"][scenario]["graph"]
        lines.append(
            f"n={g['n']}, budget={payload['scenarios'][scenario]['budget']}, "
            f"mean degree={g['mean_degree']:.2f}, mean {HOPS}-hop window={g['mean_window']:.1f}, "
            f"mean window purity={g['mean_purity']:.3f}"
        )
        lines.append("method | slope RMSE | pred MSE | sign acc | mean |x1| | mean sigma")
        for m, sm in summary.items():
            lines.append(
                f"{m} | {sm['slope_rmse']['mean']:.3f} ± {sm['slope_rmse']['std']:.3f} | "
                f"{sm['pred_mse']['mean']:.3f} ± {sm['pred_mse']['std']:.3f} | "
                f"{sm['sign_acc']['mean']:.3f} | "
                f"{sm['mean_abs_x1']['mean']:.3f} | "
                f"{sm['mean_sigma']['mean']:.3f}"
            )
        lines.append("slope-aopt vs others on slope RMSE (delta>0 means slope-aopt better)")
        for m, st in vs_deploy.items():
            lines.append(f"  vs {m}: delta={st['delta']:.3f}, t={st['t']:.2f}, p={st['p']:.3f}")
        lines.append("")

    elapsed = time.time() - t0
    payload["elapsed_sec"] = elapsed
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2))
    lines.append(f"elapsed_sec={elapsed:.1f}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
