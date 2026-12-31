#!/usr/bin/env python3
"""Idea #73: recover sparse statistical mechanisms from scalar observations.

Non-spatial test. Each node carries covariates x and one scalar y. The
generating coefficient is a sparse mechanism, shared by many nodes and
not observed directly. Local linear heads estimate a signed coefficient
vector on a graph neighborhood; mechanisms are then read off those heads.

Baselines requested for the idea:
  - one global sparse model
  - ordinary graph smoothing of the scalar signal y

A mixture of sparse linear regressions is included because that is the
existing algorithm for unlabeled scalar observations. It does not use
the graph. The graph is a stochastic block model with no coordinates.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso


# Two supports, each with both signs. Unsigned local dependence cannot
# separate a mechanism from its sign flip; a signed linear head can.
MECHANISMS = np.array(
    [
        [1.45, 1.15, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [-1.45, -1.15, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.00, 1.35, -1.25, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.00, -1.35, 1.25, 0.00, 0.00, 0.00, 0.00],
    ],
    dtype=float,
)
N_MECH = MECHANISMS.shape[0]
N_FEAT = MECHANISMS.shape[1]


def sbm_graph(rng, n_comm, per_comm, p_in, p_out):
    n = n_comm * per_comm
    comm = np.repeat(np.arange(n_comm), per_comm)
    # Vectorized upper triangle.
    iu = np.triu_indices(n, k=1)
    same = comm[iu[0]] == comm[iu[1]]
    p = np.where(same, p_in, p_out)
    keep = rng.random(iu[0].shape[0]) < p
    rows = np.concatenate([iu[0][keep], iu[1][keep]])
    cols = np.concatenate([iu[1][keep], iu[0][keep]])
    data = np.ones(rows.shape[0], dtype=float)
    adj = csr_matrix((data, (rows, cols)), shape=(n, n))
    # Isolated nodes: attach to a same-community node so neighborhoods exist.
    deg = np.asarray(adj.sum(axis=1)).ravel()
    for i in np.where(deg == 0)[0]:
        mates = np.where(comm == comm[i])[0]
        mates = mates[mates != i]
        j = int(rng.choice(mates))
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    adj.eliminate_zeros()
    return adj, comm


def assign_mechanisms(rng, comm, n_comm, regime):
    """Mechanism label per node. Communities may reuse a mechanism."""
    n = comm.shape[0]
    labels = np.empty(n, dtype=int)
    if regime == "aligned":
        # Each mechanism occupies several blocks. The block-to-mechanism
        # map is a random balanced assignment, so recovering graph
        # communities is not the same as recovering mechanisms.
        if n_comm % N_MECH != 0:
            raise ValueError("aligned regime needs communities divisible by mechanism count")
        mech_of_comm = np.tile(np.arange(N_MECH), n_comm // N_MECH)
        rng.shuffle(mech_of_comm)
        labels = mech_of_comm[comm]
    elif regime == "unaligned":
        labels = rng.integers(0, N_MECH, size=n)
    elif regime == "smooth_scalar":
        # Negative control for the estimand: mechanism is constant, the
        # scalar mean varies by community. Smoothing y then clusters the
        # mean, not the mechanism.
        labels[:] = 0
    else:
        raise ValueError(regime)
    return labels


def generate_xy(rng, labels, noise, regime, comm):
    n = labels.shape[0]
    x = rng.normal(size=(n, N_FEAT))
    beta = MECHANISMS[labels]
    y = np.sum(x * beta, axis=1) + rng.normal(scale=noise, size=n)
    if regime == "smooth_scalar":
        # Community intercept, unrelated to any change of mechanism.
        intercept = (comm % 4) - 1.5
        y = y + intercept
    return x, y, beta


def spectral_labels(adj, k, rng):
    """Unnormalized spectral clustering of the graph. Ignores x and y."""
    n = adj.shape[0]
    deg = np.asarray(adj.sum(axis=1)).ravel()
    lap = np.diag(deg) - adj.toarray()
    # Smallest eigenvectors of the Laplacian.
    evals, evecs = np.linalg.eigh(lap)
    feat = evecs[:, :k]
    return kmeans_labels(feat, k, rng)


def graph_knn(adj, k):
    """k nearest nodes by unweighted shortest path, self first."""
    dist = shortest_path(adj, directed=False, unweighted=True)
    n = dist.shape[0]
    # Unreachable nodes get a large distance; fall back to index order.
    dist = np.where(np.isfinite(dist), dist, 1e6)
    order = np.argsort(dist, axis=1, kind="mergesort")
    return order[:, :k]


def ridge_fit(x, y, lam):
    """Ridge with intercept. Returns slope vector only."""
    n, p = x.shape
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean()
    gram = xc.T @ xc
    gram.flat[:: p + 1] += lam
    try:
        return np.linalg.solve(gram, xc.T @ yc)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, xc.T @ yc, rcond=None)[0]


def local_linear_heads(x, y, neigh, observed, lam):
    n, p = x.shape
    heads = np.zeros((n, p))
    for i in range(n):
        idx = neigh[i]
        idx = idx[observed[idx]]
        if idx.shape[0] < p + 2:
            # Widen by taking any observed nodes if the window is thin.
            idx = np.where(observed)[0]
        heads[i] = ridge_fit(x[idx], y[idx], lam)
    return heads


def local_unsigned_dependence(x, y, neigh, observed):
    """Absolute within-window correlation. Locality without a signed head."""
    n, p = x.shape
    feat = np.zeros((n, p))
    for i in range(n):
        idx = neigh[i]
        idx = idx[observed[idx]]
        if idx.shape[0] < 4:
            idx = np.where(observed)[0]
        yy = y[idx]
        yy = yy - yy.mean()
        ynorm = np.linalg.norm(yy) + 1e-12
        for j in range(p):
            xx = x[idx, j] - x[idx, j].mean()
            feat[i, j] = abs(float(xx @ yy) / ((np.linalg.norm(xx) + 1e-12) * ynorm))
    return feat


def cluster_accuracy(pred, truth, k):
    pred = np.asarray(pred, dtype=int)
    truth = np.asarray(truth, dtype=int)
    table = np.zeros((k, k), dtype=int)
    for a, b in zip(pred, truth):
        table[a, b] += 1
    ri, ci = linear_sum_assignment(-table)
    return float(table[ri, ci].sum() / truth.shape[0])


def kmeans_labels(feat, k, rng, n_init=10):
    km = KMeans(n_clusters=k, n_init=n_init, random_state=int(rng.integers(0, 1_000_000_000)))
    return km.fit_predict(feat)


def smooth_scalar(adj, y, steps, observed):
    """Random-walk smoothing of y. Missing labels are filled from neighbors."""
    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg = np.maximum(deg, 1.0)
    state = np.zeros_like(y)
    state[observed] = y[observed]
    # Diffuse only; observed nodes are re-anchored so the scalar stays a signal.
    anchor = state.copy()
    for _ in range(steps):
        neigh_mean = adj @ state / deg
        state = 0.15 * state + 0.85 * neigh_mean
        state[observed] = 0.5 * anchor[observed] + 0.5 * state[observed]
    return state


def global_lasso(x, y, observed, alpha):
    model = Lasso(alpha=alpha, fit_intercept=True, max_iter=20000)
    model.fit(x[observed], y[observed])
    return model.coef_


def sparse_mixture(x, y, observed, k, rng, alpha, restarts=6, iters=25):
    """Mixture of sparse linear regressions. No graph.

    Hard assignment by residual, sparse refit of each component. Multiple
    restarts; keep the run with the lowest assignment loss.
    """
    xo = x[observed]
    yo = y[observed]
    n = xo.shape[0]
    best_loss = np.inf
    best_coef = None
    best_lab = None
    for _ in range(restarts):
        # Initialize components from random partitions, then a sparse fit.
        lab = rng.integers(0, k, size=n)
        coef = np.zeros((k, x.shape[1]))
        intercept = np.zeros(k)
        for _it in range(iters):
            for c in range(k):
                mask = lab == c
                if mask.sum() < x.shape[1] + 2:
                    coef[c] = 0.0
                    intercept[c] = float(yo.mean())
                    continue
                model = Lasso(alpha=alpha, fit_intercept=True, max_iter=20000)
                model.fit(xo[mask], yo[mask])
                coef[c] = model.coef_
                intercept[c] = float(model.intercept_)
            resid = np.stack(
                [np.abs(yo - intercept[c] - xo @ coef[c]) for c in range(k)],
                axis=1,
            )
            new_lab = np.argmin(resid, axis=1)
            if np.array_equal(new_lab, lab):
                break
            lab = new_lab
        loss = 0.0
        for c in range(k):
            mask = lab == c
            if mask.any():
                loss += float(np.sum((yo[mask] - intercept[c] - xo[mask] @ coef[c]) ** 2))
        if loss < best_loss:
            best_loss = loss
            best_coef = coef.copy()
            best_lab = lab.copy()
    # Label every node, including unobserved ones, by the fitted components
    # only when y is present. Unobserved nodes stay unlabeled here; the
    # caller scores observed nodes, and all-node scores use a separate rule.
    full_lab = np.full(x.shape[0], -1, dtype=int)
    full_lab[np.where(observed)[0]] = best_lab
    return full_lab, best_coef


def nearest_atom(rows, dictionary):
    d = ((rows[:, None, :] - dictionary[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d, axis=1)


def match_atoms(estimated, truth):
    """Permute estimated atoms onto the true dictionary. Returns RMSE."""
    k = truth.shape[0]
    cost = ((estimated[:, None, :] - truth[None, :, :]) ** 2).sum(axis=2)
    ri, ci = linear_sum_assignment(cost)
    aligned = np.zeros_like(truth)
    aligned[ci] = estimated[ri]
    err = float(np.sqrt(np.mean((aligned - truth) ** 2)))
    return err, aligned


def cluster_means(feat, labels, k):
    means = np.zeros((k, feat.shape[1]))
    for c in range(k):
        mask = labels == c
        if mask.any():
            means[c] = feat[mask].mean(axis=0)
    return means


def slope_rmse(heads, beta):
    return float(np.sqrt(np.mean((heads - beta) ** 2)))


def run_shuffle(seed, args):
    """Break the x-y mechanism link. Labels stay, responses are permuted."""
    rng = np.random.default_rng(seed + 10_000)
    adj, comm = sbm_graph(rng, args.communities, args.per_community, args.p_in, args.p_out)
    labels = assign_mechanisms(rng, comm, args.communities, "aligned")
    x, y, beta = generate_xy(rng, labels, args.noise, "aligned", comm)
    y = rng.permutation(y)
    n = labels.shape[0]
    observed = np.ones(n, dtype=bool)
    neigh = graph_knn(adj, args.k_neighbors)
    heads = local_linear_heads(x, y, neigh, observed, args.ridge)
    head_lab = kmeans_labels(heads, N_MECH, rng)
    smooth = smooth_scalar(adj, y, args.smooth_steps, observed)
    smooth_lab = kmeans_labels(smooth.reshape(-1, 1), N_MECH, rng)
    mix_lab, _mix_coef = sparse_mixture(
        x, y, observed, N_MECH, rng, args.lasso_alpha, restarts=args.mix_restarts
    )
    graph_lab = spectral_labels(adj, N_MECH, rng)
    return {
        "seed": seed,
        "regime": "aligned_shuffle",
        "local_head_acc": cluster_accuracy(head_lab, labels, N_MECH),
        "smooth_y_acc": cluster_accuracy(smooth_lab, labels, N_MECH),
        "mixture_acc": cluster_accuracy(mix_lab, labels, N_MECH),
        "graph_only_acc": cluster_accuracy(graph_lab, labels, N_MECH),
        "local_head_slope_rmse": slope_rmse(heads, np.zeros_like(beta)),
    }


def run_one(seed, regime, args):
    rng = np.random.default_rng(seed)
    adj, comm = sbm_graph(rng, args.communities, args.per_community, args.p_in, args.p_out)
    labels = assign_mechanisms(rng, comm, args.communities, regime)
    x, y, beta = generate_xy(rng, labels, args.noise, regime, comm)
    n = labels.shape[0]
    observed = np.ones(n, dtype=bool)
    if args.observe_frac < 1.0:
        observed[:] = False
        n_obs = max(args.k_neighbors, int(round(args.observe_frac * n)))
        observed[rng.choice(n, size=n_obs, replace=False)] = True

    neigh = graph_knn(adj, args.k_neighbors)
    heads = local_linear_heads(x, y, neigh, observed, args.ridge)
    unsigned = local_unsigned_dependence(x, y, neigh, observed)

    # Mechanism count is 1 in the smooth-scalar control.
    k = 1 if regime == "smooth_scalar" else N_MECH

    head_lab = kmeans_labels(heads, k, rng) if k > 1 else np.zeros(n, dtype=int)
    unsigned_lab = kmeans_labels(unsigned, k, rng) if k > 1 else np.zeros(n, dtype=int)

    smooth = smooth_scalar(adj, y, args.smooth_steps, observed)
    smooth_lab = kmeans_labels(smooth.reshape(-1, 1), k, rng) if k > 1 else np.zeros(n, dtype=int)
    # Also cluster the raw scalar, with no graph, as a check that the
    # failure is about the estimand and not about the smoother.
    raw_lab = kmeans_labels(np.where(observed, y, 0.0).reshape(-1, 1), k, rng) if k > 1 else np.zeros(n, dtype=int)

    gcoef = global_lasso(x, y, observed, args.lasso_alpha)
    # One global sparse model: every node receives the single mechanism
    # whose atom is closest to the global coefficient.
    g_atom = int(np.argmin(np.sum((MECHANISMS - gcoef[None, :]) ** 2, axis=1)))
    global_lab = np.full(n, g_atom, dtype=int)

    mix_lab, mix_coef = sparse_mixture(
        x, y, observed, k, rng, args.lasso_alpha, restarts=args.mix_restarts
    )
    # Unobserved nodes: mixture has no scalar, so assign the majority
    # observed label. This is the non-graph rule.
    if not observed.all():
        maj = int(np.bincount(mix_lab[observed], minlength=k).argmax())
        mix_lab = mix_lab.copy()
        mix_lab[~observed] = maj

    # One scalar cannot name the mechanism even when the dictionary is known:
    # assign each observed node by residual against the true atoms.
    oracle_lab = np.zeros(n, dtype=int)
    if k > 1:
        resid = np.stack([np.abs(y - x @ MECHANISMS[c]) for c in range(k)], axis=1)
        oracle_obs = np.argmin(resid, axis=1)
        oracle_lab[observed] = oracle_obs[observed]
        if not observed.all():
            maj = int(np.bincount(oracle_lab[observed], minlength=k).argmax())
            oracle_lab[~observed] = maj
    else:
        oracle_lab[:] = 0

    if k > 1:
        head_dict_rmse, _ = match_atoms(cluster_means(heads, head_lab, k), MECHANISMS)
        mix_dict_rmse, _ = match_atoms(mix_coef, MECHANISMS)
    else:
        head_dict_rmse = float(np.sqrt(np.mean((heads.mean(axis=0) - MECHANISMS[0]) ** 2)))
        mix_dict_rmse = float(np.sqrt(np.mean((mix_coef[0] - MECHANISMS[0]) ** 2)))

    purity = float(np.mean([np.mean(labels[neigh[i]] == labels[i]) for i in range(n)]))
    # Graph communities alone, with no scalar response. On a balanced
    # random block-to-mechanism map this should sit near chance.
    comm_lab = comm % k if k > 1 else np.zeros(n, dtype=int)
    # Use raw community ids clustered... community id is not a mechanism.
    # Score the oracle that knows the block partition and nothing else:
    # majority mechanism inside each block, then read that label back.
    block_pred = np.zeros(n, dtype=int)
    for c in np.unique(comm):
        mask = comm == c
        vals, counts = np.unique(labels[mask], return_counts=True)
        block_pred[mask] = vals[np.argmax(counts)]
    # This oracle uses true labels, so it is only a partition check.
    # The honest graph-only baseline clusters the adjacency spectrum.
    graph_lab = spectral_labels(adj, k, rng) if k > 1 else np.zeros(n, dtype=int)

    out = {
        "seed": seed,
        "regime": regime,
        "n": n,
        "observe_frac": float(observed.mean()),
        "neighborhood_purity": purity,
        "graph_only_acc": cluster_accuracy(graph_lab, labels, k) if k > 1 else 1.0,
        "block_oracle_acc": float(np.mean(block_pred == labels)),
        "local_head_acc": cluster_accuracy(head_lab, labels, k) if k > 1 else 1.0,
        "unsigned_local_acc": cluster_accuracy(unsigned_lab, labels, k) if k > 1 else 1.0,
        "smooth_y_acc": cluster_accuracy(smooth_lab, labels, k) if k > 1 else float(np.mean(labels == 0)),
        "raw_y_acc": cluster_accuracy(raw_lab, labels, k) if k > 1 else 1.0,
        "global_sparse_acc": float(np.mean(global_lab == labels)),
        "mixture_acc": cluster_accuracy(mix_lab, labels, k) if k > 1 else 1.0,
        "oracle_scalar_acc": cluster_accuracy(oracle_lab, labels, k) if k > 1 else 1.0,
        "local_head_slope_rmse": slope_rmse(heads, beta),
        "global_slope_rmse": slope_rmse(np.repeat(gcoef[None, :], n, axis=0), beta),
        "mixture_slope_rmse": slope_rmse(mix_coef[np.clip(mix_lab, 0, k - 1)], beta) if k > 1 else slope_rmse(np.repeat(mix_coef[:1], n, axis=0), beta),
        "head_dict_rmse": head_dict_rmse,
        "mix_dict_rmse": mix_dict_rmse,
        "mean_abs_corr_y_smooth": float(np.corrcoef(y, smooth)[0, 1]) if np.std(smooth) > 0 else 0.0,
        "global_coef": gcoef.tolist(),
    }
    # Chance for balanced 4-way labels is 0.25; record empirical majority.
    counts = np.bincount(labels, minlength=max(k, 1))
    out["majority_acc"] = float(counts.max() / n)
    return out


def summarize(rows, key):
    vals = np.array([r[key] for r in rows], dtype=float)
    return {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1) if len(vals) > 1 else 0.0), "vals": vals.tolist()}


def paired(rows, a, b):
    da = np.array([r[a] for r in rows], dtype=float)
    db = np.array([r[b] for r in rows], dtype=float)
    diff = da - db
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    tstat = float(mean / (sd / np.sqrt(n))) if sd > 0 else 0.0
    return {"mean_diff": mean, "sd": sd, "t": tstat, "n": n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--communities", type=int, default=12)
    parser.add_argument("--per-community", type=int, default=40)
    parser.add_argument("--p-in", type=float, default=0.62)
    parser.add_argument("--p-out", type=float, default=0.008)
    parser.add_argument("--k-neighbors", type=int, default=28)
    parser.add_argument("--ridge", type=float, default=0.8)
    parser.add_argument("--noise", type=float, default=0.55)
    parser.add_argument("--lasso-alpha", type=float, default=0.04)
    parser.add_argument("--smooth-steps", type=int, default=12)
    parser.add_argument("--mix-restarts", type=int, default=6)
    parser.add_argument("--observe-frac", type=float, default=1.0)
    parser.add_argument("--regimes", nargs="+", default=["aligned", "unaligned", "smooth_scalar"])
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    all_rows = []
    for regime in args.regimes:
        for s in range(args.seeds):
            row = run_one(1000 + 17 * s + (0 if regime == "aligned" else 100 if regime == "unaligned" else 200), regime, args)
            all_rows.append(row)
            print(
                f"{regime:14s} seed={row['seed']}  "
                f"head={row['local_head_acc']:.3f}  "
                f"mix={row['mixture_acc']:.3f}  "
                f"oracle={row['oracle_scalar_acc']:.3f}  "
                f"unsigned={row['unsigned_local_acc']:.3f}  "
                f"smooth={row['smooth_y_acc']:.3f}  "
                f"global={row['global_sparse_acc']:.3f}  "
                f"graph={row['graph_only_acc']:.3f}  "
                f"head_rmse={row['local_head_slope_rmse']:.3f}",
                flush=True,
            )

    # Partial observation on the aligned regime only, same seeds.
    partial_rows = []
    shuffle_rows = []
    if args.observe_frac >= 1.0:
        partial_args = argparse.Namespace(**vars(args))
        partial_args.observe_frac = 0.40
        partial_args.k_neighbors = max(args.k_neighbors, 36)
        for s in range(args.seeds):
            row = run_one(1000 + 17 * s, "aligned", partial_args)
            row["regime"] = "aligned_partial"
            partial_rows.append(row)
            print(
                f"{'aligned_partial':14s} seed={row['seed']}  "
                f"head={row['local_head_acc']:.3f}  "
                f"mix={row['mixture_acc']:.3f}  "
                f"oracle={row['oracle_scalar_acc']:.3f}  "
                f"smooth={row['smooth_y_acc']:.3f}  "
                f"global={row['global_sparse_acc']:.3f}",
                flush=True,
            )
        for s in range(args.seeds):
            row = run_shuffle(1000 + 17 * s, args)
            shuffle_rows.append(row)
            print(
                f"{'aligned_shuffle':14s} seed={row['seed']}  "
                f"head={row['local_head_acc']:.3f}  "
                f"mix={row['mixture_acc']:.3f}  "
                f"smooth={row['smooth_y_acc']:.3f}",
                flush=True,
            )

    elapsed = time.time() - t0
    report = {
        "elapsed_sec": elapsed,
        "args": vars(args),
        "runs": all_rows,
        "partial": partial_rows,
        "shuffle": shuffle_rows,
    }

    lines = []
    lines.append(f"elapsed_sec {elapsed:.1f}")
    lines.append(f"n {args.communities * args.per_community} seeds {args.seeds}")
    extra = []
    if partial_rows:
        extra.append("aligned_partial")
    if shuffle_rows:
        extra.append("aligned_shuffle")
    for regime in list(args.regimes) + extra:
        if regime == "aligned_partial":
            rows = partial_rows
        elif regime == "aligned_shuffle":
            rows = shuffle_rows
        else:
            rows = [r for r in all_rows if r["regime"] == regime]
        lines.append("")
        lines.append(f"## {regime}")
        keys = [
            "local_head_acc",
            "mixture_acc",
            "oracle_scalar_acc",
            "unsigned_local_acc",
            "smooth_y_acc",
            "raw_y_acc",
            "global_sparse_acc",
            "graph_only_acc",
            "majority_acc",
            "neighborhood_purity",
            "local_head_slope_rmse",
            "mixture_slope_rmse",
            "global_slope_rmse",
            "head_dict_rmse",
            "mix_dict_rmse",
        ]
        if regime == "aligned_shuffle":
            keys = ["local_head_acc", "mixture_acc", "smooth_y_acc", "graph_only_acc", "local_head_slope_rmse"]
        for key in keys:
            if key not in rows[0]:
                continue
            sm = summarize(rows, key)
            lines.append(f"{key}: {sm['mean']:.4f} +/- {sm['sd']:.4f}")
        if rows and regime not in ("smooth_scalar", "aligned_shuffle"):
            for a, b in [
                ("local_head_acc", "global_sparse_acc"),
                ("local_head_acc", "smooth_y_acc"),
                ("local_head_acc", "mixture_acc"),
                ("local_head_acc", "oracle_scalar_acc"),
                ("local_head_acc", "unsigned_local_acc"),
                ("local_head_acc", "graph_only_acc"),
                ("mixture_acc", "oracle_scalar_acc"),
                ("mixture_acc", "smooth_y_acc"),
            ]:
                pr = paired(rows, a, b)
                lines.append(f"paired {a} - {b}: {pr['mean_diff']:+.4f}  t={pr['t']:.2f}")

    text = "\n".join(lines) + "\n"
    print("\n" + text)
    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(text)
    (out_dir / "runs.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
