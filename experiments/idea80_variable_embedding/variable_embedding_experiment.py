#!/usr/bin/env python3
"""Idea 80: does a shared statistical variable embedding transfer?

Non-spatial block graphs. Column names are anonymous, column order is
shuffled, and each dataset draws its own feature count. A variable is
described by marginal statistics, or by statistics that keep the paired
relationship with y. A readout trained on source datasets scores variables
on a held-out dataset. Prediction then uses a per-dataset linear head.

The question is whether that shared embedding beats raw-feature transfer
and a linear head fit only on the target dataset.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


N_COMM = 20
COMM_SIZE = 24
P_MAX = 6
NOISE = 0.45
SLOPE = 1.4


def ridge_fit(X, y, lam):
    n, p = X.shape
    Xb = np.column_stack([np.ones(n), X])
    xtx = Xb.T @ Xb
    reg = np.eye(p + 1) * lam
    reg[0, 0] = 0.0
    xty = Xb.T @ y
    try:
        w = np.linalg.solve(xtx + reg, xty)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(xtx + reg, xty, rcond=None)[0]
    return w


def ridge_predict(w, X):
    return w[0] + X @ w[1:]


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    da = np.sqrt(np.dot(a, a))
    db = np.sqrt(np.dot(b, b))
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (da * db))


def ranks(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    return r


def observe(rng, latent, nonlinear):
    scale = float(rng.uniform(0.7, 1.6))
    sign = float(rng.choice([-1.0, 1.0]))
    shift = float(rng.uniform(-0.4, 0.4))
    v = np.sign(latent) * np.abs(latent) ** 3 if nonlinear else latent
    return sign * scale * v + shift


def make_dataset(rng, regime, train_per_comm):
    p = int(rng.integers(4, P_MAX + 1))
    n = N_COMM * COMM_SIZE
    comm = np.repeat(np.arange(N_COMM), COMM_SIZE)
    if regime == "aligned":
        slope_c = np.full(N_COMM, SLOPE)
    else:
        slope_c = np.array([SLOPE if i < N_COMM // 2 else -SLOPE for i in range(N_COMM)])
        rng.shuffle(slope_c)
    z = rng.normal(size=n)
    eps = rng.normal(size=n)
    slope = slope_c[comm]
    nonlinear = regime == "nonlinear"

    cols = []
    roles = []
    if regime == "confounded":
        u = rng.normal(size=n)
        z = 0.45 * u + np.sqrt(1.0 - 0.45**2) * z
        # Confounder dominates the marginal association, so univariate
        # screening can prefer the proxy. The local linear head can condition.
        y = slope * z + 1.85 * u + NOISE * eps
        cols.append(observe(rng, z, False))
        roles.append("driver")
        cols.append(observe(rng, u, False))
        roles.append("confounder")
        cols.append(observe(rng, u + 0.25 * rng.normal(size=n), False))
        roles.append("proxy")
    else:
        y = slope * z + NOISE * eps
        cols.append(observe(rng, z, nonlinear))
        roles.append("driver")

    while len(cols) < p:
        cols.append(observe(rng, rng.normal(size=n), nonlinear))
        roles.append("noise")

    X = np.column_stack(cols)
    order = rng.permutation(p)
    X = X[:, order]
    roles = [roles[i] for i in order]
    driver = int(roles.index("driver"))

    train = np.zeros(n, dtype=bool)
    for c in range(N_COMM):
        idx = np.flatnonzero(comm == c)
        chosen = rng.choice(idx, size=train_per_comm, replace=False)
        train[chosen] = True

    return {
        "X": X,
        "y": y,
        "comm": comm,
        "train": train,
        "roles": roles,
        "driver": driver,
        "p": p,
        "z": z,
        "slope": slope,
    }


def pad_raw(X):
    out = np.zeros((X.shape[0], P_MAX))
    out[:, : X.shape[1]] = X
    return out


def community_slices(data):
    return [np.flatnonzero(data["comm"] == c) for c in range(N_COMM)]


def local_stats(data, y, use_rank=False):
    """Per-variable local statistics on training nodes inside each community."""
    X = data["X"]
    p = data["p"]
    train = data["train"]
    abs_corr = np.zeros((N_COMM, p))
    uni_slope = np.zeros((N_COMM, p))
    partial = np.zeros((N_COMM, p))
    for c, idx in enumerate(community_slices(data)):
        tr = idx[train[idx]]
        yc = y[tr]
        Xc = X[tr].copy()
        if use_rank:
            for j in range(p):
                Xc[:, j] = ranks(Xc[:, j])
        # local multivariate head, ridge, for partial coefficients
        Xstd, _ = _standardize_fit(Xc, Xc)
        w = ridge_fit(Xstd, yc, lam=0.4)
        partial[c] = w[1:]
        yc0 = yc - yc.mean()
        for j in range(p):
            xj = Xc[:, j]
            abs_corr[c, j] = abs(pearson(xj, yc))
            v = np.dot(xj - xj.mean(), xj - xj.mean())
            uni_slope[c, j] = 0.0 if v < 1e-12 else float(np.dot(xj - xj.mean(), yc0) / v)
    return {
        "mean_abs_corr": abs_corr.mean(axis=0),
        "mean_abs_uni": np.abs(uni_slope).mean(axis=0),
        "mean_abs_partial": np.abs(partial).mean(axis=0),
        "sign_consistency": np.abs(np.sign(uni_slope).mean(axis=0)),
    }


def global_stats(data, y):
    X = data["X"]
    p = data["p"]
    train = data["train"]
    Xt = X[train]
    yt = y[train]
    abs_corr = np.array([abs(pearson(Xt[:, j], yt)) for j in range(p)])
    # partial correlation via residual ridge
    w = ridge_fit(Xt, yt, lam=0.2)
    cross = np.zeros(p)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        if not others:
            cross[j] = 0.0
        else:
            cross[j] = float(np.mean([abs(pearson(Xt[:, j], Xt[:, k])) for k in others]))
    return {
        "abs_corr": abs_corr,
        "abs_coef": np.abs(w[1:]),
        "cross": cross,
    }


def marginal_embedding(data):
    """Marginal description. Does not use y."""
    X = data["X"]
    train = data["train"]
    Xt = X[train]
    rows = []
    for j in range(data["p"]):
        x = Xt[:, j]
        q = np.quantile(x, [0.1, 0.5, 0.9])
        sd = float(x.std())
        if sd < 1e-12:
            skew = 0.0
            kurt = 0.0
        else:
            z = (x - x.mean()) / sd
            skew = float(np.mean(z**3))
            kurt = float(np.mean(z**4) - 3.0)
        rows.append([q[0], q[1], q[2], sd, skew, kurt])
    return np.asarray(rows, dtype=float)


def joint_global_embedding(data, y):
    marg = marginal_embedding(data)
    g = global_stats(data, y)
    extra = np.column_stack([g["abs_corr"], g["abs_coef"], g["cross"]])
    return np.column_stack([marg, extra])


def local_embedding(data, y, use_rank=False):
    marg = marginal_embedding(data)
    loc = local_stats(data, y, use_rank=use_rank)
    g = global_stats(data, y)
    extra = np.column_stack(
        [
            loc["mean_abs_corr"],
            loc["mean_abs_uni"],
            loc["mean_abs_partial"],
            loc["sign_consistency"],
            g["abs_corr"],
            g["cross"],
        ]
    )
    return np.column_stack([marg, extra])


def fit_readout(embeddings, labels):
    E = np.vstack(embeddings)
    y = np.concatenate(labels)
    mu = E.mean(axis=0)
    sd = E.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = (E - mu) / sd
    w = ridge_fit(Z, y, lam=1.0)
    return {"w": w, "mu": mu, "sd": sd}


def score_readout(model, E):
    Z = (E - model["mu"]) / model["sd"]
    return ridge_predict(model["w"], Z)


def pick_feature(scores):
    return int(np.argmax(scores))


def mse(pred, y):
    return float(np.mean((pred - y) ** 2))


def predict_mean(data, y):
    pred = np.full(len(y), y[data["train"]].mean())
    return pred


def _standardize_fit(Xtr, Xte):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def predict_global_ridge(data, y, feature_idx=None, use_rank=False, lam=0.3):
    X = data["X"].copy()
    if use_rank:
        for j in range(data["p"]):
            X[:, j] = ranks(X[:, j])
    if feature_idx is not None:
        X = X[:, [feature_idx]]
    train = data["train"]
    Xtr, Xall = _standardize_fit(X[train], X)
    w = ridge_fit(Xtr, y[train], lam=lam)
    return ridge_predict(w, Xall)


def predict_local_head(data, y, cols=None, use_rank=False, lam=0.4):
    X = data["X"].copy()
    p = data["p"]
    if use_rank:
        # Rank inside each community. Ranks use features only, not y.
        for idx in community_slices(data):
            for j in range(p):
                X[idx, j] = ranks(X[idx, j])
    if cols is None:
        cols = list(range(p))
    elif isinstance(cols, (int, np.integer)):
        cols = [int(cols)]
    pred = np.zeros(len(y))
    train = data["train"]
    test = ~train
    for idx in community_slices(data):
        tr = idx[train[idx]]
        te = idx[test[idx]]
        Xtr, Xall = _standardize_fit(X[tr][:, cols], X[idx][:, cols])
        w = ridge_fit(Xtr, y[tr], lam=lam)
        fitted = ridge_predict(w, Xall)
        pred[idx] = fitted
    return pred


def select_by_score(scores, thresh=0.45):
    keep = [j for j, s in enumerate(scores) if s >= thresh]
    if not keep:
        keep = [int(np.argmax(scores))]
    return keep


def predict_raw_transfer(sources, target, y_sources, y_target):
    Xs = np.vstack([pad_raw(s["X"][s["train"]]) for s in sources])
    ys = np.concatenate([ys_[s["train"]] for s, ys_ in zip(sources, y_sources)])
    # column-wise standardize using source train moments
    mu = Xs.mean(axis=0)
    sd = Xs.std(axis=0)
    sd[sd < 1e-8] = 1.0
    w = ridge_fit((Xs - mu) / sd, ys, lam=0.5)
    Xt = pad_raw(target["X"])
    raw = ridge_predict(w, (Xt - mu) / sd)
    # intercept calibration on the target training labels
    shift = y_target[target["train"]].mean() - raw[target["train"]].mean()
    return raw + shift


def test_mse(pred, data, y):
    te = ~data["train"]
    return mse(pred[te], y[te])


def driver_hit(pick, data):
    return float(pick == data["driver"])


def run_regime(rng, regime, n_source, train_per_comm, source_train_per_comm):
    sources = [
        make_dataset(rng, regime, source_train_per_comm) for _ in range(n_source)
    ]
    target = make_dataset(rng, regime, train_per_comm)
    y_sources = [s["y"] for s in sources]
    y_t = target["y"].copy()

    # readouts trained only on source datasets
    marg_E, marg_y = [], []
    glob_E, glob_y = [], []
    loc_E, loc_y = [], []
    locrank_E, locrank_y = [], []
    rel_E, rel_y = [], []
    for s in sources:
        lab = np.zeros(s["p"])
        lab[s["driver"]] = 1.0
        # Relevant columns are the ones a local linear head must keep.
        # On confounded datasets that includes the observed confounder.
        rel = np.array(
            [1.0 if role in ("driver", "confounder") else 0.0 for role in s["roles"]]
        )
        marg_E.append(marginal_embedding(s))
        marg_y.append(lab)
        glob_E.append(joint_global_embedding(s, s["y"]))
        glob_y.append(lab)
        loc_E.append(local_embedding(s, s["y"], use_rank=False))
        loc_y.append(lab)
        locrank_E.append(local_embedding(s, s["y"], use_rank=True))
        locrank_y.append(lab)
        rel_E.append(local_embedding(s, s["y"], use_rank=False))
        rel_y.append(rel)
    marg_model = fit_readout(marg_E, marg_y)
    glob_model = fit_readout(glob_E, glob_y)
    loc_model = fit_readout(loc_E, loc_y)
    locrank_model = fit_readout(locrank_E, locrank_y)
    rel_model = fit_readout(rel_E, rel_y)

    y_shuf = y_t.copy()
    y_shuf[target["train"]] = rng.permutation(y_shuf[target["train"]])

    picks = {}
    picks["marginal"] = pick_feature(score_readout(marg_model, marginal_embedding(target)))
    picks["global_joint"] = pick_feature(
        score_readout(glob_model, joint_global_embedding(target, y_t))
    )
    target_local_E = local_embedding(target, y_t, use_rank=False)
    local_scores = score_readout(loc_model, target_local_E)
    rel_scores = score_readout(rel_model, target_local_E)
    local_rank_scores = score_readout(
        locrank_model, local_embedding(target, y_t, use_rank=True)
    )
    picks["local_embed"] = pick_feature(local_scores)
    picks["local_embed_rank"] = pick_feature(local_rank_scores)
    # target-only screens, no source readout
    loc = local_stats(target, y_t, use_rank=False)
    loc_r = local_stats(target, y_t, use_rank=True)
    gstat = global_stats(target, y_t)
    picks["screen_local_corr"] = int(np.argmax(loc["mean_abs_corr"]))
    picks["screen_local_partial"] = int(np.argmax(loc["mean_abs_partial"]))
    picks["screen_global_corr"] = int(np.argmax(gstat["abs_corr"]))
    picks["screen_rank_corr"] = int(np.argmax(loc_r["mean_abs_corr"]))
    picks["oracle"] = target["driver"]
    partial_keep = [
        j for j in range(target["p"]) if loc["mean_abs_partial"][j] >= 0.35
    ]
    if not partial_keep:
        partial_keep = [int(np.argmax(loc["mean_abs_partial"]))]
    top2_partial = list(np.argsort(-loc["mean_abs_partial"])[:2])
    rel_keep = select_by_score(rel_scores, thresh=0.45)
    oracle_keep = [
        j
        for j, role in enumerate(target["roles"])
        if role in ("driver", "confounder")
    ]
    shuf_loc = local_stats(target, y_shuf, use_rank=False)
    picks["shuffled_local"] = int(np.argmax(shuf_loc["mean_abs_corr"]))

    preds = {
        "mean": predict_mean(target, y_t),
        "raw_transfer": predict_raw_transfer(sources, target, y_sources, y_t),
        "target_ridge": predict_global_ridge(target, y_t),
        "target_local_head": predict_local_head(target, y_t),
        "target_local_head_rank": predict_local_head(target, y_t, use_rank=True),
        "marginal_embed": predict_local_head(target, y_t, cols=picks["marginal"]),
        "global_joint_embed": predict_local_head(
            target, y_t, cols=picks["global_joint"]
        ),
        "local_embed_transfer": predict_local_head(
            target, y_t, cols=picks["local_embed"]
        ),
        "local_embed_transfer_rank": predict_local_head(
            target, y_t, cols=picks["local_embed_rank"], use_rank=True
        ),
        "local_embed_subset": predict_local_head(
            target, y_t, cols=select_by_score(local_scores)
        ),
        "relevant_embed_subset": predict_local_head(target, y_t, cols=rel_keep),
        "target_partial_subset": predict_local_head(target, y_t, cols=partial_keep),
        "target_top2_partial": predict_local_head(target, y_t, cols=top2_partial),
        "screen_rank_corr": predict_local_head(
            target, y_t, cols=picks["screen_rank_corr"], use_rank=True
        ),
        "oracle_relevant": predict_local_head(target, y_t, cols=oracle_keep),
        "screen_local_corr": predict_local_head(
            target, y_t, cols=picks["screen_local_corr"]
        ),
        "screen_local_partial": predict_local_head(
            target, y_t, cols=picks["screen_local_partial"]
        ),
        "oracle_local": predict_local_head(target, y_t, cols=picks["oracle"]),
        "shuffled_local_embed": predict_local_head(
            target, y_shuf, cols=picks["shuffled_local"]
        ),
    }

    out = {"p": target["p"], "driver": target["driver"]}
    for name, pred in preds.items():
        # shuffled method is evaluated on the unshuffled test labels
        out[f"mse_{name}"] = test_mse(pred, target, y_t)
    for name, pick in picks.items():
        out[f"hit_{name}"] = driver_hit(pick, target)
    # global correlation of the true driver, diagnostic for slope flips
    tr = target["train"]
    out["driver_global_abs_corr"] = abs(pearson(target["X"][tr, target["driver"]], y_t[tr]))
    out["driver_local_abs_corr"] = float(loc["mean_abs_corr"][target["driver"]])
    out["score_corr_with_local"] = pearson(local_scores, loc["mean_abs_corr"])
    out["subset_size"] = float(len(select_by_score(local_scores)))
    out["relevant_subset_size"] = float(len(rel_keep))
    out["partial_subset_size"] = float(len(partial_keep))
    out["rank_readout_matches_screen"] = float(
        picks["local_embed_rank"] == picks["screen_rank_corr"]
    )
    conf_idx = [j for j, role in enumerate(target["roles"]) if role == "confounder"]
    out["kept_confounder"] = float(conf_idx[0] in rel_keep) if conf_idx else None
    # does the readout ranking match the target-only local screen?
    out["readout_matches_screen"] = float(
        picks["local_embed"] == picks["screen_local_corr"]
    )
    return out


def summarize(rows, methods):
    summary = {}
    for m in methods:
        vals = np.array([r[m] for r in rows], dtype=float)
        summary[m] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary


def paired(rows, a, b):
    d = np.array([r[a] - r[b] for r in rows], dtype=float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    t = 0.0 if sd < 1e-12 else mean / (sd / np.sqrt(n))
    return {"mean_diff": mean, "sd": sd, "t": float(t), "n": n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--sources", type=int, default=6)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    regimes = {
        "aligned": {"train": 12, "source_train": 12},
        "flip": {"train": 12, "source_train": 12},
        "confounded": {"train": 12, "source_train": 12},
        "nonlinear": {"train": 12, "source_train": 12},
        "flip_scarce": {"train": 4, "source_train": 12},
        "confounded_scarce": {"train": 4, "source_train": 12},
    }
    mse_methods = [
        "mse_mean",
        "mse_raw_transfer",
        "mse_target_ridge",
        "mse_target_local_head",
        "mse_target_local_head_rank",
        "mse_marginal_embed",
        "mse_global_joint_embed",
        "mse_local_embed_transfer",
        "mse_local_embed_transfer_rank",
        "mse_local_embed_subset",
        "mse_relevant_embed_subset",
        "mse_target_partial_subset",
        "mse_target_top2_partial",
        "mse_screen_local_corr",
        "mse_screen_local_partial",
        "mse_screen_rank_corr",
        "mse_oracle_local",
        "mse_oracle_relevant",
        "mse_shuffled_local_embed",
    ]
    hit_methods = [
        "hit_marginal",
        "hit_global_joint",
        "hit_local_embed",
        "hit_local_embed_rank",
        "hit_screen_local_corr",
        "hit_screen_local_partial",
        "hit_screen_global_corr",
        "hit_screen_rank_corr",
        "hit_shuffled_local",
    ]

    t0 = time.time()
    all_rows = {}
    for regime, cfg in regimes.items():
        base = {
            "flip_scarce": "flip",
            "confounded_scarce": "confounded",
        }.get(regime, regime)
        rows = []
        for seed in range(args.seeds):
            code = {
                "aligned": 1,
                "flip": 2,
                "confounded": 3,
                "nonlinear": 4,
                "flip_scarce": 5,
                "confounded_scarce": 6,
            }[regime]
            rng = np.random.default_rng(10_000 + 1000 * seed + code)
            row = run_regime(
                rng,
                base,
                n_source=args.sources,
                train_per_comm=cfg["train"],
                source_train_per_comm=cfg["source_train"],
            )
            row["seed"] = seed
            row["regime"] = regime
            rows.append(row)
        all_rows[regime] = rows

    elapsed = time.time() - t0
    report = {"seeds": args.seeds, "sources": args.sources, "seconds": elapsed, "regimes": {}}
    lines = [
        f"seeds={args.seeds} sources={args.sources} seconds={elapsed:.1f}",
        "",
    ]
    for regime, rows in all_rows.items():
        block = {
            "mse": summarize(rows, mse_methods),
            "hit": summarize(rows, hit_methods),
            "driver_global_abs_corr": summarize(rows, ["driver_global_abs_corr"])[
                "driver_global_abs_corr"
            ],
            "driver_local_abs_corr": summarize(rows, ["driver_local_abs_corr"])[
                "driver_local_abs_corr"
            ],
            "score_corr_with_local": summarize(rows, ["score_corr_with_local"])[
                "score_corr_with_local"
            ],
            "readout_matches_screen": summarize(rows, ["readout_matches_screen"])[
                "readout_matches_screen"
            ],
            "subset_size": summarize(rows, ["subset_size"])["subset_size"],
            "relevant_subset_size": summarize(rows, ["relevant_subset_size"])[
                "relevant_subset_size"
            ],
            "partial_subset_size": summarize(rows, ["partial_subset_size"])[
                "partial_subset_size"
            ],
            "rank_readout_matches_screen": summarize(
                rows, ["rank_readout_matches_screen"]
            )["rank_readout_matches_screen"],
            "paired": {
                "local_embed_minus_local_head": paired(
                    rows, "mse_local_embed_transfer", "mse_target_local_head"
                ),
                "local_embed_minus_screen": paired(
                    rows, "mse_local_embed_transfer", "mse_screen_local_corr"
                ),
                "local_embed_minus_ridge": paired(
                    rows, "mse_local_embed_transfer", "mse_target_ridge"
                ),
                "local_head_minus_ridge": paired(
                    rows, "mse_target_local_head", "mse_target_ridge"
                ),
                "rank_embed_minus_rank_head": paired(
                    rows, "mse_local_embed_transfer_rank", "mse_target_local_head_rank"
                ),
                "raw_transfer_minus_ridge": paired(
                    rows, "mse_raw_transfer", "mse_target_ridge"
                ),
                "marginal_minus_local_head": paired(
                    rows, "mse_marginal_embed", "mse_target_local_head"
                ),
                "global_embed_minus_local_head": paired(
                    rows, "mse_global_joint_embed", "mse_target_local_head"
                ),
                "partial_screen_minus_local_head": paired(
                    rows, "mse_screen_local_partial", "mse_target_local_head"
                ),
                "subset_minus_local_head": paired(
                    rows, "mse_local_embed_subset", "mse_target_local_head"
                ),
                "relevant_subset_minus_local_head": paired(
                    rows, "mse_relevant_embed_subset", "mse_target_local_head"
                ),
                "relevant_subset_minus_partial_subset": paired(
                    rows, "mse_relevant_embed_subset", "mse_target_partial_subset"
                ),
                "relevant_subset_minus_top2_partial": paired(
                    rows, "mse_relevant_embed_subset", "mse_target_top2_partial"
                ),
                "rank_embed_minus_rank_screen": paired(
                    rows, "mse_local_embed_transfer_rank", "mse_screen_rank_corr"
                ),
            },
        }
        report["regimes"][regime] = block
        lines.append(f"## {regime}")
        lines.append(
            "driver |global corr| "
            f"{block['driver_global_abs_corr']['mean']:.3f}  "
            "local |corr| "
            f"{block['driver_local_abs_corr']['mean']:.3f}  "
            "score~local corr "
            f"{block['score_corr_with_local']['mean']:.3f}  "
            "readout=screen "
            f"{block['readout_matches_screen']['mean']:.3f}  "
            "subset "
            f"{block['subset_size']['mean']:.2f}  "
            "rel subset "
            f"{block['relevant_subset_size']['mean']:.2f}  "
            "partial subset "
            f"{block['partial_subset_size']['mean']:.2f}  "
            "rank readout=screen "
            f"{block['rank_readout_matches_screen']['mean']:.3f}"
        )
        lines.append("MSE")
        for m in mse_methods:
            s = block["mse"][m]
            lines.append(f"  {m:32s} {s['mean']:.3f} ± {s['sd']:.3f}")
        lines.append("driver hit")
        for m in hit_methods:
            s = block["hit"][m]
            lines.append(f"  {m:32s} {s['mean']:.3f} ± {s['sd']:.3f}")
        lines.append("paired")
        for name, p in block["paired"].items():
            lines.append(
                f"  {name:36s} diff {p['mean_diff']:+.3f}  t {p['t']:+.2f}"
            )
        lines.append("")

    (args.out / "runs.json").write_text(json.dumps(all_rows, indent=2))
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    (args.out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
