#!/usr/bin/env python3
"""Idea 84: discrete relationship tokens for graph representation.

The test is whether a dictionary of local linear-head coefficients,
estimated in graph-local windows, represents held-out non-spatial graphs
better than continuous features or a standard graph embedding, and whether
those tokens transfer.

Graphs are stochastic block models or Erdos-Renyi graphs. There are no
coordinates. Locality is graph locality: the window of a node is its
graph neighborhood. The local relationship is a linear head on a fixed
basis, after residualizing the response on a confounder, which is the
linear-head / local-dependence construction.

Numpy only. CPU.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

MECHANISMS = ("pos", "neg", "ushape", "invu", "threshold", "null")
# Fixed basis for the linear head. Coefficients, not raw curves, are the
# relationship coordinates that get tokenized.
# g(x) = [x, x^2, relu(x)] on window-standardized x.


def response(mech: str, x: np.ndarray) -> np.ndarray:
    if mech == "pos":
        return 1.0 * x
    if mech == "neg":
        return -1.0 * x
    if mech == "ushape":
        return 0.70 * (x ** 2 - 1.0)
    if mech == "invu":
        return -0.70 * (x ** 2 - 1.0)
    if mech == "threshold":
        return 1.20 * np.maximum(x, 0.0)
    if mech == "null":
        return np.zeros_like(x)
    raise ValueError(mech)


def sbm_graph(rng, n, n_comm, p_in, p_out):
    comm = np.repeat(np.arange(n_comm), n // n_comm)
    if comm.size < n:
        comm = np.concatenate([comm, rng.integers(0, n_comm, size=n - comm.size)])
    rng.shuffle(comm)
    same = comm[:, None] == comm[None, :]
    probs = np.where(same, p_in, p_out)
    upper = rng.random((n, n)) < probs
    adj = np.triu(upper, 1)
    adj = adj | adj.T
    np.fill_diagonal(adj, False)
    return adj, comm


def er_graph(rng, n, p):
    upper = np.triu(rng.random((n, n)) < p, 1)
    adj = upper | upper.T
    np.fill_diagonal(adj, False)
    return adj, np.zeros(n, dtype=np.int64)


def neighborhoods(adj, hops, cap, rng):
    """Graph-local windows. No coordinates."""
    n = adj.shape[0]
    reach = adj.copy()
    frontier = adj.copy()
    for _ in range(hops - 1):
        frontier = (frontier.astype(np.int32) @ adj.astype(np.int32)) > 0
        reach = reach | frontier
    np.fill_diagonal(reach, False)
    windows = []
    for i in range(n):
        idx = np.flatnonzero(reach[i])
        if idx.size == 0:
            idx = np.array([i], dtype=np.int64)
        elif idx.size > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        windows.append(idx.astype(np.int64))
    return windows


def observe_x(x_lat, domain):
    if domain == "source":
        return x_lat
    if domain == "shift":
        return 0.85 + 1.70 * x_lat
    if domain == "warp":
        return x_lat + 0.35 * (x_lat ** 2)
    raise ValueError(domain)


def make_graph(rng, family, n, mech, domain, noise, mix_minor=0.0):
    if family == "sbm":
        adj, comm = sbm_graph(rng, n, 3, p_in=0.22, p_out=0.03)
    elif family == "sbm_sparse":
        adj, comm = sbm_graph(rng, n, 3, p_in=0.12, p_out=0.05)
    elif family == "er":
        adj, comm = er_graph(rng, n, p=0.08)
    else:
        raise ValueError(family)
    x_lat = rng.normal(0.0, 1.0, size=n)
    z = rng.normal(0.0, 1.0, size=n)
    # Optional within-graph mechanism mixture: one community follows a
    # second mechanism. The graph label stays the majority mechanism.
    node_mech = np.full(n, mech, dtype=object)
    if mix_minor > 0 and family.startswith("sbm"):
        others = [m for m in MECHANISMS if m != mech]
        minor = others[int(rng.integers(0, len(others)))]
        # flip one community
        target = int(rng.integers(0, 3))
        node_mech[comm == target] = minor
    y = np.empty(n, dtype=np.float64)
    for m in np.unique(node_mech):
        mask = node_mech == m
        y[mask] = response(str(m), x_lat[mask])
    y = y + 0.25 * z + rng.normal(0.0, noise, size=n)
    # Match marginal scale so a representation cannot read the class off sd(y).
    y = (y - y.mean()) / max(y.std(), 1e-6)
    x = observe_x(x_lat, domain)
    return {
        "adj": adj,
        "comm": comm,
        "x": x,
        "z": z,
        "y": y,
        "mech": mech,
        "node_mech": node_mech,
    }


def local_linear_head(x, y, z, windows, ridge=1e-2):
    """Linear head in each graph-local window, after residualizing on z.

    Returns coefficients on [x, x^2, relu(x)], local partial dependence,
    and a Gaussian local-CMI proxy from the partial correlation.
    """
    n = len(windows)
    coef = np.zeros((n, 3))
    partial = np.zeros(n)
    cmi = np.zeros(n)
    for i, idx in enumerate(windows):
        xb = x[idx]
        yb = y[idx]
        zb = z[idx]
        if idx.size < 6:
            continue
        # residualize y and x on [1, z]
        Z = np.column_stack([np.ones(idx.size), zb])
        try:
            by, *_ = np.linalg.lstsq(Z, yb, rcond=None)
            bx, *_ = np.linalg.lstsq(Z, xb, rcond=None)
        except np.linalg.LinAlgError:
            continue
        yr = yb - Z @ by
        xr = xb - Z @ bx
        sd = xr.std()
        if sd < 1e-6:
            continue
        xs = (xr - xr.mean()) / sd
        basis = np.column_stack([xs, xs ** 2, np.maximum(xs, 0.0)])
        bt = basis.T @ basis + ridge * np.eye(3)
        try:
            coef[i] = np.linalg.solve(bt, basis.T @ yr)
        except np.linalg.LinAlgError:
            continue
        denom = np.sqrt(np.sum(xr ** 2) * np.sum(yr ** 2))
        rho = float(np.sum(xr * yr) / denom) if denom > 1e-12 else 0.0
        rho = float(np.clip(rho, -0.999, 0.999))
        partial[i] = rho
        cmi[i] = -0.5 * np.log(1.0 - rho ** 2)
    rel = np.column_stack([coef, partial, cmi])
    return rel


def kmeans(X, k, rng, iters=30):
    n = X.shape[0]
    centers = X[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        for j in range(k):
            mask = labels == j
            if mask.any():
                centers[j] = X[mask].mean(axis=0)
            else:
                centers[j] = X[rng.integers(0, n)]
    return centers, labels


def assign(X, centers):
    d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def pool_mean_std(mat):
    return np.concatenate([mat.mean(axis=0), mat.std(axis=0)])


def graphsage_embed(node_feat, adj, hops=2):
    h = node_feat.astype(np.float64)
    deg = np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
    for _ in range(hops):
        neigh = (adj @ h) / deg
        h = np.concatenate([h, neigh], axis=1)
        scale = np.linalg.norm(h, axis=1, keepdims=True)
        h = h / np.maximum(scale, 1e-8)
    return np.concatenate([h.mean(axis=0), h.std(axis=0), h.max(axis=0)])


def graph_representations(g, rel, codebook):
    x, z, y, adj = g["x"], g["z"], g["y"], g["adj"]
    cont_feat = np.array([
        x.mean(), x.std(), np.mean(x ** 2),
        z.mean(), z.std(),
        y.mean(), y.std(),
        np.corrcoef(x, z)[0, 1],
    ])
    cont_rel = pool_mean_std(rel)
    tokens = assign(rel, codebook)
    k = codebook.shape[0]
    hist = np.bincount(tokens, minlength=k).astype(np.float64)
    hist /= hist.sum()
    node_raw = np.stack([x, z, x ** 2, z ** 2], axis=1)
    node_xy = np.stack([x, z, y, x * y, z * y], axis=1)
    return {
        "continuous_features": cont_feat,
        "continuous_linear_head": cont_rel,
        "tokens": hist,
        "graph_embedding": graphsage_embed(node_raw, adj, hops=2),
        "graph_embedding_xy": graphsage_embed(node_xy, adj, hops=2),
        "graph_embedding_head": graphsage_embed(rel, adj, hops=2),
        "token_ids": tokens,
    }


METHODS = [
    "continuous_features",
    "continuous_linear_head",
    "tokens",
    "graph_embedding",
    "graph_embedding_xy",
    "graph_embedding_head",
]


def standardize_fit(train, test):
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (train - mu) / sd, (test - mu) / sd


def nearest_centroid(Xtr, ytr, Xte):
    classes = np.unique(ytr)
    cents = np.stack([Xtr[ytr == c].mean(axis=0) for c in classes], axis=0)
    d = ((Xte[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
    return classes[d.argmin(axis=1)]


def retrieval_hit(Xtr, ytr, Xte, yte):
    d = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2)
    nn = d.argmin(axis=1)
    return float(np.mean(ytr[nn] == yte))


def build_graphs(rng, n_graphs_per_class, family, n, mech_domain, noise, hops, cap, mix_minor, shuffle_y=False):
    graphs, rels, labels, node_mechs = [], [], [], []
    for mi, mech in enumerate(MECHANISMS):
        for _ in range(n_graphs_per_class):
            g = make_graph(rng, family, n, mech, mech_domain, noise, mix_minor=mix_minor)
            if shuffle_y:
                # Break the relationship and the response marginal. A within-graph
                # permutation would keep skew and kurtosis, which still differ by
                # mechanism after a z-score.
                g["y"] = rng.normal(0.0, 1.0, size=g["y"].shape)
            wins = neighborhoods(g["adj"], hops, cap, rng)
            rel = local_linear_head(g["x"], g["y"], g["z"], wins)
            graphs.append(g)
            rels.append(rel)
            labels.append(mi)
            node_mechs.append(g["node_mech"])
    return graphs, rels, np.asarray(labels, dtype=np.int64), node_mechs


def stack_method(reps, name):
    return np.stack([r[name] for r in reps], axis=0)


def eval_reps(train_reps, ytr, test_reps, yte):
    out = {}
    for name in METHODS:
        Xtr = stack_method(train_reps, name)
        Xte = stack_method(test_reps, name)
        Xtr_s, Xte_s = standardize_fit(Xtr, Xte)
        pred = nearest_centroid(Xtr_s, ytr, Xte_s)
        out[name] = {
            "acc": float(np.mean(pred == yte)),
            "retrieval": retrieval_hit(Xtr_s, ytr, Xte_s, yte),
        }
    return out


def node_recovery(train_rels, train_node_mechs, test_rels, test_node_mechs, codebook):
    src_tok = []
    src_lab = []
    mech_index = {m: i for i, m in enumerate(MECHANISMS)}
    for rel, mechs in zip(train_rels, train_node_mechs):
        src_tok.append(assign(rel, codebook))
        src_lab.append(np.array([mech_index[str(m)] for m in mechs], dtype=np.int64))
    src_tok = np.concatenate(src_tok)
    src_lab = np.concatenate(src_lab)
    k = codebook.shape[0]
    token_mech = np.zeros(k, dtype=np.int64)
    for j in range(k):
        mask = src_tok == j
        if mask.any():
            token_mech[j] = int(np.bincount(src_lab[mask], minlength=len(MECHANISMS)).argmax())
    correct = 0
    total = 0
    used = set()
    for rel, mechs in zip(test_rels, test_node_mechs):
        tok = assign(rel, codebook)
        truth = np.array([mech_index[str(m)] for m in mechs], dtype=np.int64)
        correct += int(np.sum(token_mech[tok] == truth))
        total += tok.size
        used.update(int(t) for t in tok)
    return correct / total, len(used)


def quant_mse(rels, codebook):
    X = np.concatenate(rels, axis=0)
    recon = codebook[assign(X, codebook)]
    return float(np.mean((X - recon) ** 2))


def pca_mse(train_rels, test_rels, ncomp):
    src = np.concatenate(train_rels, axis=0)
    mu = src.mean(axis=0)
    _, _, vt = np.linalg.svd(src - mu, full_matrices=False)
    basis = vt[:ncomp]
    te = np.concatenate(test_rels, axis=0)
    recon = (te - mu) @ basis.T @ basis + mu
    return float(np.mean((te - recon) ** 2))


def run_setting(seed, family_train, family_test, n, n_dict, n_train, n_test, codebook_k, noise, hops, cap, mix_minor, domain_test):
    rng = np.random.default_rng(seed)
    dict_g, dict_rel, _, _ = build_graphs(
        rng, n_dict, family_train, n, "source", noise, hops, cap, mix_minor
    )
    pool = np.concatenate(dict_rel, axis=0)
    take = rng.choice(pool.shape[0], size=min(3000, pool.shape[0]), replace=False)
    codebook, _ = kmeans(pool[take], codebook_k, rng, iters=25)

    tr_g, tr_rel, ytr, tr_nodes = build_graphs(
        rng, n_train, family_train, n, "source", noise, hops, cap, mix_minor
    )
    te_g, te_rel, yte, te_nodes = build_graphs(
        rng, n_test, family_test, n, domain_test, noise, hops, cap, mix_minor
    )
    null_tr = build_graphs(
        rng, n_train, family_train, n, "source", noise, hops, cap, mix_minor, shuffle_y=True
    )
    null_te = build_graphs(
        rng, n_test, family_test, n, domain_test, noise, hops, cap, mix_minor, shuffle_y=True
    )

    def reps(graphs, rels):
        return [graph_representations(g, r, codebook) for g, r in zip(graphs, rels)]

    held = eval_reps(reps(tr_g, tr_rel), ytr, reps(te_g, te_rel), yte)
    null = eval_reps(reps(null_tr[0], null_tr[1]), null_tr[2], reps(null_te[0], null_te[1]), null_te[2])
    node_acc, used = node_recovery(tr_rel, tr_nodes, te_rel, te_nodes, codebook)
    return {
        "eval": held,
        "null": null,
        "node_token_acc": node_acc,
        "tokens_used": used,
        "quant_mse": quant_mse(te_rel, codebook),
        "pca_mse_3": pca_mse(tr_rel, te_rel, 3),
        "pca_mse_5": pca_mse(tr_rel, te_rel, 5),
    }


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return float(a.mean()), sd


def paired_t(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(d) < 2 or d.std(ddof=1) < 1e-12:
        return float(d.mean()), 0.0
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    return float(d.mean()), t


SETTINGS = (
    # name, family_train, family_test, domain_test, mix_minor
    ("sbm_heldout", "sbm", "sbm", "source", 0.0),
    ("sbm_mixed", "sbm", "sbm", "source", 1.0),
    ("sbm_transfer_shift", "sbm", "sbm", "shift", 0.0),
    ("sbm_transfer_sparse", "sbm", "sbm_sparse", "source", 0.0),
    ("er_heldout", "er", "er", "source", 0.0),
    ("sbm_to_er", "sbm", "er", "source", 0.0),
)


def summarize_setting(runs):
    summary = {}
    for split in ("eval", "null"):
        summary[split] = {}
        for name in METHODS:
            acc = [r[split][name]["acc"] for r in runs]
            ret = [r[split][name]["retrieval"] for r in runs]
            summary[split][name] = {
                "acc_mean": mean_std(acc)[0],
                "acc_std": mean_std(acc)[1],
                "retrieval_mean": mean_std(ret)[0],
                "retrieval_std": mean_std(ret)[1],
            }
        contrasts = {}
        pairs = [
            ("tokens", "continuous_features"),
            ("tokens", "graph_embedding"),
            ("tokens", "graph_embedding_xy"),
            ("tokens", "continuous_linear_head"),
            ("tokens", "graph_embedding_head"),
            ("continuous_linear_head", "continuous_features"),
            ("continuous_linear_head", "graph_embedding"),
            ("continuous_linear_head", "graph_embedding_xy"),
            ("graph_embedding_head", "tokens"),
        ]
        for a, b in pairs:
            delta, t = paired_t(
                [r[split][a]["acc"] for r in runs],
                [r[split][b]["acc"] for r in runs],
            )
            contrasts[f"{a}_minus_{b}"] = {"delta": delta, "t": t}
        summary[split]["contrasts"] = contrasts
    for key in ("node_token_acc", "tokens_used", "quant_mse", "pca_mse_3", "pca_mse_5"):
        m, s = mean_std([r[key] for r in runs])
        summary[key] = {"mean": m, "std": s}
    return summary


def write_markdown(all_summary, path, elapsed, args):
    lines = ["# Idea 84 relationship-token results", ""]
    lines.append(
        f"seeds={args.seeds}, n={args.n}, codebook={args.codebook}, "
        f"noise={args.noise}, hops={args.hops}, cap={args.cap}, elapsed_s={elapsed:.1f}"
    )
    lines.append("")
    for setting, summary in all_summary.items():
        lines.append(f"## {setting}")
        lines.append("")
        for split in ("eval", "null"):
            lines.append(f"### {split}")
            lines.append("")
            lines.append("| method | accuracy | retrieval |")
            lines.append("|---|---:|---:|")
            for name in METHODS:
                row = summary[split][name]
                lines.append(
                    f"| {name} | {row['acc_mean']:.3f} ± {row['acc_std']:.3f} | "
                    f"{row['retrieval_mean']:.3f} ± {row['retrieval_std']:.3f} |"
                )
            lines.append("")
            lines.append("| contrast | delta acc | t |")
            lines.append("|---|---:|---:|")
            for key, val in summary[split]["contrasts"].items():
                lines.append(f"| {key} | {val['delta']:.3f} | {val['t']:.2f} |")
            lines.append("")
        for key in ("node_token_acc", "tokens_used", "quant_mse", "pca_mse_3", "pca_mse_5"):
            row = summary[key]
            lines.append(f"- {key}: {row['mean']:.4f} ± {row['std']:.4f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--n-dict", type=int, default=3)
    p.add_argument("--n-train", type=int, default=6)
    p.add_argument("--n-test", type=int, default=5)
    p.add_argument("--codebook", type=int, default=8)
    p.add_argument("--noise", type=float, default=0.70)
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--cap", type=int, default=24)
    p.add_argument("--out", type=str, default="results")
    p.add_argument("--settings", type=str, default="all")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = SETTINGS if args.settings == "all" else tuple(
        s for s in SETTINGS if s[0] in set(args.settings.split(","))
    )
    t0 = time.time()
    payload = {"args": vars(args), "settings": {}}
    all_summary = {}
    for name, fam_tr, fam_te, domain, mix in chosen:
        runs = []
        for s in range(args.seeds):
            rec = run_setting(
                seed=2000 + 17 * s + 101 * chosen.index((name, fam_tr, fam_te, domain, mix)),
                family_train=fam_tr,
                family_test=fam_te,
                n=args.n,
                n_dict=args.n_dict,
                n_train=args.n_train,
                n_test=args.n_test,
                codebook_k=args.codebook,
                noise=args.noise,
                hops=args.hops,
                cap=args.cap,
                mix_minor=mix,
                domain_test=domain,
            )
            runs.append(rec)
            print(
                f"{name} seed {s}: tokens={rec['eval']['tokens']['acc']:.3f} "
                f"head={rec['eval']['continuous_linear_head']['acc']:.3f} "
                f"feat={rec['eval']['continuous_features']['acc']:.3f} "
                f"gnn={rec['eval']['graph_embedding']['acc']:.3f}",
                flush=True,
            )
        summary = summarize_setting(runs)
        all_summary[name] = summary
        payload["settings"][name] = {"summary": summary, "runs": runs}
    elapsed = time.time() - t0
    payload["elapsed_s"] = elapsed
    (out / "runs.json").write_text(json.dumps(payload, indent=2))
    write_markdown(all_summary, out / "summary.md", elapsed, args)
    print(f"elapsed {elapsed:.1f}s")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
