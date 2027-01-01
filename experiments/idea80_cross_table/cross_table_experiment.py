#!/usr/bin/env python3
"""Idea 80 follow-up: does a cross-table variable representation transfer?

Non-spatial synthetic tables. Column names are unused, column order is
shuffled, and each table draws its own feature count and affine transforms.
A neural encoder is trained on source tables, then applied to a held-out
table whose columns differ. The decisive comparison is the target table's
own linear head. TabPFN and TabICL are included when they run on CPU.

A missing latent variable is never given to any predictor. Recovery is
scored only after fitting, by a probe that asks whether the representation
or the residual reconstructs that latent.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn


P_MIN = 4
P_MAX = 8
NOISE = 0.45
SLOPE = 1.5
LATENT_Z = 1.2
LATENT_U = 1.6
SOURCE_TRAIN = 128
SOURCE_QUERY = 64
TARGET_TEST = 160
LAMBDAS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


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


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def pearson(a, b):
    a = np.asarray(a, dtype=float) - np.mean(a)
    b = np.asarray(b, dtype=float) - np.mean(b)
    da = np.sqrt(np.dot(a, a))
    db = np.sqrt(np.dot(b, b))
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (da * db))


def standardize_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def standardize_apply(X, mu, sd):
    return (X - mu) / sd


def ridge_cv(X, y, lambdas=LAMBDAS):
    n = len(y)
    if n < 4:
        return ridge_fit(X, y, 1.0), 1.0
    folds = min(4, n)
    idx = np.arange(n)
    best_lam = lambdas[0]
    best_score = np.inf
    for lam in lambdas:
        scores = []
        for f in range(folds):
            te = idx[f::folds]
            tr = np.setdiff1d(idx, te, assume_unique=False)
            if len(tr) < 2 or len(te) < 1:
                continue
            w = ridge_fit(X[tr], y[tr], lam)
            scores.append(mse(y[te], ridge_predict(w, X[te])))
        score = float(np.mean(scores)) if scores else np.inf
        if score < best_score:
            best_score = score
            best_lam = lam
    return ridge_fit(X, y, best_lam), best_lam


def affine(rng, latent):
    scale = float(rng.uniform(0.7, 1.6))
    sign = float(rng.choice([-1.0, 1.0]))
    shift = float(rng.uniform(-0.4, 0.4))
    return sign * scale * latent + shift


def make_table(rng, regime, n_train, n_test):
    n = n_train + n_test
    p = int(rng.integers(P_MIN, P_MAX + 1))
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    eps = rng.normal(size=n)
    cols = []
    roles = []
    if regime in ("latent_missing", "latent_proxy"):
        y = LATENT_Z * z + LATENT_U * u + NOISE * eps
        cols.append(affine(rng, z))
        roles.append("driver")
        if regime == "latent_proxy":
            cols.append(affine(rng, u + 0.35 * rng.normal(size=n)))
            roles.append("proxy")
    else:
        y = SLOPE * z + NOISE * eps
        cols.append(affine(rng, z))
        roles.append("driver")
    while len(cols) < p:
        cols.append(affine(rng, rng.normal(size=n)))
        roles.append("noise")
    X = np.column_stack(cols)
    order = rng.permutation(p)
    X = X[:, order]
    roles = [roles[i] for i in order]
    train = np.zeros(n, dtype=bool)
    train[:n_train] = True
    return {
        "X": X.astype(np.float64),
        "y": y.astype(np.float64),
        "u": u.astype(np.float64),
        "z": z.astype(np.float64),
        "train": train,
        "roles": roles,
        "driver": int(roles.index("driver")),
        "proxy": int(roles.index("proxy")) if "proxy" in roles else -1,
        "p": p,
        "n_train": n_train,
        "n_test": n_test,
    }


def split_xy(table):
    tr = table["train"]
    te = ~tr
    return table["X"][tr], table["y"][tr], table["X"][te], table["y"][te]


class ColumnEncoder(nn.Module):
    """Permutation-equivariant in-context encoder over anonymous columns."""

    def __init__(self, dim=32):
        super().__init__()
        self.pair = nn.Sequential(
            nn.Linear(3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
        )
        self.col = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.col_attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.col_ff = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.query = nn.Sequential(
            nn.Linear(dim + 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
        )
        self.query_attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.score = nn.Linear(dim, 1)

    def encode_columns(self, x_ctx, y_ctx):
        # x_ctx: (n_ctx, p), y_ctx: (n_ctx,)
        yb = y_ctx[:, None].expand_as(x_ctx)
        pair = torch.stack([x_ctx, yb, x_ctx * yb], dim=-1)
        h = self.pair(pair)
        pooled = torch.cat([h.mean(dim=0), h.amax(dim=0)], dim=-1)
        col = self.col(pooled).unsqueeze(0)
        attn, _ = self.col_attn(col, col, col, need_weights=False)
        col = col + attn
        col = col + self.col_ff(col)
        return col.squeeze(0)

    def forward(self, x_ctx, y_ctx, x_qry):
        col = self.encode_columns(x_ctx, y_ctx)
        p = col.shape[0]
        q = x_qry.shape[0]
        col_exp = col.unsqueeze(0).expand(q, p, col.shape[-1])
        tok = torch.cat([col_exp, x_qry.unsqueeze(-1), (x_qry.unsqueeze(-1) * col_exp[..., :1])], dim=-1)
        h = self.query(tok)
        attn, _ = self.query_attn(h, h, h, need_weights=False)
        h = h + attn
        pred = self.head(h.mean(dim=1)).squeeze(-1)
        scores = self.score(col).squeeze(-1)
        return pred, scores, h.mean(dim=1), col


def table_tensors(table, y_override=None):
    Xtr, ytr, Xte, yte = split_xy(table)
    if y_override is not None:
        ytr = y_override
    mu, sd = standardize_fit(Xtr)
    y_mu = float(ytr.mean())
    y_sd = float(ytr.std())
    if y_sd < 1e-8:
        y_sd = 1.0
    pack = {
        "x_tr": torch.tensor(standardize_apply(Xtr, mu, sd), dtype=torch.float32),
        "y_tr": torch.tensor((ytr - y_mu) / y_sd, dtype=torch.float32),
        "x_te": torch.tensor(standardize_apply(Xte, mu, sd), dtype=torch.float32),
        "y_mu": y_mu,
        "y_sd": y_sd,
        "mu": mu,
        "sd": sd,
    }
    return pack


def train_encoder(tables, epochs, seed, query_from_train=False):
    torch.manual_seed(seed)
    model = ColumnEncoder()
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    packs = []
    for table in tables:
        Xtr, ytr, _, _ = split_xy(table)
        if query_from_train:
            n = len(ytr)
            cut = max(4, n // 2)
            ctx = {
                "X": Xtr[:cut],
                "y": ytr[:cut],
            }
            qry_X = Xtr[cut:]
            qry_y = ytr[cut:]
        else:
            # source tables store query rows after the train block
            n_tr = table["n_train"]
            ctx = {"X": table["X"][:n_tr], "y": table["y"][:n_tr]}
            qry_X = table["X"][n_tr:]
            qry_y = table["y"][n_tr:]
        mu, sd = standardize_fit(ctx["X"])
        y_mu = float(ctx["y"].mean())
        y_sd = float(ctx["y"].std()) or 1.0
        packs.append(
            {
                "x_ctx": torch.tensor(standardize_apply(ctx["X"], mu, sd), dtype=torch.float32),
                "y_ctx": torch.tensor((ctx["y"] - y_mu) / y_sd, dtype=torch.float32),
                "x_qry": torch.tensor(standardize_apply(qry_X, mu, sd), dtype=torch.float32),
                "y_qry": torch.tensor((qry_y - y_mu) / y_sd, dtype=torch.float32),
            }
        )
    model.train()
    for _ in range(epochs):
        for pack in packs:
            opt.zero_grad()
            pred, scores, _, _ = model(pack["x_ctx"], pack["y_ctx"], pack["x_qry"])
            loss = torch.mean((pred - pack["y_qry"]) ** 2)
            # mild ranking pressure: the true driver is unknown to the loss;
            # prediction loss is the training objective.
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def apply_encoder(model, table, y_train=None):
    pack = table_tensors(table, y_override=y_train)
    pred_z, scores, row_h, col = model(pack["x_tr"], pack["y_tr"], pack["x_te"])
    pred = pred_z.numpy() * pack["y_sd"] + pack["y_mu"]
    pred_tr_z, _, row_h_tr, _ = model(pack["x_tr"], pack["y_tr"], pack["x_tr"])
    pred_tr = pred_tr_z.numpy() * pack["y_sd"] + pack["y_mu"]
    return {
        "pred": pred,
        "pred_tr": pred_tr,
        "scores": scores.numpy(),
        "row_h": row_h.numpy(),
        "row_h_tr": row_h_tr.numpy(),
        "col": col.numpy(),
        "pack": pack,
    }


def calibrate_affine(pred_tr, y_tr, pred_te):
    A = np.column_stack([np.ones(len(y_tr)), pred_tr])
    coef, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
    return coef[0] + coef[1] * pred_te


def target_linear_head(table, y_train=None):
    Xtr, ytr, Xte, yte = split_xy(table)
    if y_train is not None:
        ytr = y_train
    mu, sd = standardize_fit(Xtr)
    w, lam = ridge_cv(standardize_apply(Xtr, mu, sd), ytr)
    pred = ridge_predict(w, standardize_apply(Xte, mu, sd))
    return pred, w, lam


def screen_then_head(table, scores, y_train=None):
    Xtr, ytr, Xte, _ = split_xy(table)
    if y_train is not None:
        ytr = y_train
    j = int(np.argmax(scores))
    w, _ = ridge_cv(Xtr[:, [j]], ytr)
    pred = ridge_predict(w, Xte[:, [j]])
    return pred, j


def corr_scores(table, y_train=None):
    Xtr, ytr, _, _ = split_xy(table)
    if y_train is not None:
        ytr = y_train
    return np.array([abs(pearson(Xtr[:, j], ytr)) for j in range(table["p"])])


def raw_transfer(sources, target):
    xs = []
    ys = []
    for table in sources:
        Xtr, ytr, _, _ = split_xy(table)
        pad = np.zeros((Xtr.shape[0], P_MAX))
        pad[:, : table["p"]] = Xtr
        xs.append(pad)
        ys.append(ytr)
    Xtr_t, ytr_t, Xte_t, _ = split_xy(target)
    pad_tr = np.zeros((Xtr_t.shape[0], P_MAX))
    pad_te = np.zeros((Xte_t.shape[0], P_MAX))
    pad_tr[:, : target["p"]] = Xtr_t
    pad_te[:, : target["p"]] = Xte_t
    Xsrc = np.vstack(xs)
    ysrc = np.concatenate(ys)
    mu, sd = standardize_fit(Xsrc)
    w, _ = ridge_cv(standardize_apply(Xsrc, mu, sd), ysrc)
    raw = ridge_predict(w, standardize_apply(pad_te, mu, sd))
    # intercept recalibration on target train, slope kept from source
    raw_tr = ridge_predict(w, standardize_apply(pad_tr, mu, sd))
    shift = float(ytr_t.mean() - raw_tr.mean())
    return raw + shift


def embed_gated_head(table, scores, y_train=None):
    Xtr, ytr, Xte, _ = split_xy(table)
    if y_train is not None:
        ytr = y_train
    gate = 1.0 / (1.0 + np.exp(-scores))
    gate = gate / (gate.mean() + 1e-8)
    Xtr_g = Xtr * gate
    Xte_g = Xte * gate
    mu, sd = standardize_fit(np.hstack([Xtr, Xtr_g]))
    feats_tr = standardize_apply(np.hstack([Xtr, Xtr_g]), mu, sd)
    feats_te = standardize_apply(np.hstack([Xte, Xte_g]), mu, sd)
    w, _ = ridge_cv(feats_tr, ytr)
    return ridge_predict(w, feats_te)


def probe_corr(features_tr, features_te, u_tr, u_te):
    mu, sd = standardize_fit(features_tr)
    w, _ = ridge_cv(standardize_apply(features_tr, mu, sd), u_tr)
    pred = ridge_predict(w, standardize_apply(features_te, mu, sd))
    return abs(pearson(pred, u_te)), mse(u_te, pred)


def try_tabpfn(Xtr, ytr, Xte):
    try:
        from tabpfn import TabPFNRegressor
    except Exception as exc:
        return None, f"import failed: {exc}"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = TabPFNRegressor(device="cpu", n_estimators=2)
            reg.fit(Xtr.astype(np.float32), ytr.astype(np.float32))
            pred = np.asarray(reg.predict(Xte.astype(np.float32)), dtype=float)
        return pred, None
    except Exception as exc:
        return None, f"run failed: {exc}"


def try_tabicl(Xtr, ytr, Xte):
    try:
        from tabicl import TabICLRegressor
    except Exception as exc:
        return None, f"import failed: {exc}"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = TabICLRegressor(n_estimators=2, device="cpu", n_jobs=2, verbose=False)
            reg.fit(Xtr, ytr)
            pred = np.asarray(reg.predict(Xte), dtype=float)
        return pred, None
    except Exception as exc:
        return None, f"run failed: {exc}"


def mean_sd(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def paired_t(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    if n < 2:
        return float(d.mean()), 0.0
    sd = float(d.std(ddof=1))
    if sd < 1e-12:
        return float(d.mean()), 0.0
    t = float(d.mean() / (sd / np.sqrt(n)))
    return float(d.mean()), t


def run_regime(rng, regime, n_target_train, n_sources, epochs, seed, use_tabpfn, use_tabicl):
    sources = [
        make_table(rng, regime, SOURCE_TRAIN, SOURCE_QUERY) for _ in range(n_sources)
    ]
    target = make_table(rng, regime, n_target_train, TARGET_TEST)
    Xtr, ytr, Xte, yte = split_xy(target)
    ute = target["u"][~target["train"]]
    utr = target["u"][target["train"]]

    model = train_encoder(sources, epochs=epochs, seed=seed + 17)
    applied = apply_encoder(model, target)
    neural_pred = applied["pred"]
    neural_cal = calibrate_affine(applied["pred_tr"], ytr, applied["pred"])
    neural_scores = applied["scores"]

    target_only = train_encoder(
        [target], epochs=max(12, epochs // 2), seed=seed + 31, query_from_train=True
    )
    target_applied = apply_encoder(target_only, target)
    target_neural_cal = calibrate_affine(target_applied["pred_tr"], ytr, target_applied["pred"])

    ridge_pred, _, _ = target_linear_head(target)
    corr = corr_scores(target)
    screen_pred, screen_j = screen_then_head(target, corr)
    embed_pred, embed_j = screen_then_head(target, neural_scores)
    gated_pred = embed_gated_head(target, applied["scores"])
    raw_pred = raw_transfer(sources, target)
    mean_pred = np.full_like(yte, ytr.mean())

    oracle_cols = [target["driver"]]
    if target["proxy"] >= 0:
        oracle_cols.append(target["proxy"])
    w_or, _ = ridge_cv(Xtr[:, oracle_cols], ytr)
    oracle_obs = ridge_predict(w_or, Xte[:, oracle_cols])
    if regime in ("latent_missing", "latent_proxy"):
        Xtr_u = np.column_stack([Xtr[:, target["driver"]], utr])
        Xte_u = np.column_stack([Xte[:, target["driver"]], ute])
        w_u, _ = ridge_cv(Xtr_u, ytr)
        oracle_latent = ridge_predict(w_u, Xte_u)
    else:
        oracle_latent = oracle_obs

    shuffled = ytr.copy()
    rng.shuffle(shuffled)
    shuf_applied = apply_encoder(model, target, y_train=shuffled)
    shuf_model_pred = calibrate_affine(shuf_applied["pred_tr"], shuffled, shuf_applied["pred"])
    shuf_ridge, _, _ = target_linear_head(target, y_train=shuffled)
    shuf_corr = corr_scores(target, y_train=shuffled)
    _, shuf_j = screen_then_head(target, shuf_corr, y_train=shuffled)

    tabpfn_pred, tabpfn_err = (None, "skipped")
    tabicl_pred, tabicl_err = (None, "skipped")
    if use_tabpfn:
        tabpfn_pred, tabpfn_err = try_tabpfn(Xtr, ytr, Xte)
    if use_tabicl:
        tabicl_pred, tabicl_err = try_tabicl(Xtr, ytr, Xte)

    probe_x, _ = probe_corr(Xtr, Xte, utr, ute)
    probe_h, _ = probe_corr(applied["row_h_tr"], applied["row_h"], utr, ute)
    mu_r, sd_r = standardize_fit(Xtr)
    w_res, _ = ridge_cv(standardize_apply(Xtr, mu_r, sd_r), ytr)
    resid_tr = ytr - ridge_predict(w_res, standardize_apply(Xtr, mu_r, sd_r))
    resid_te = yte - ridge_pred
    probe_resid, _ = probe_corr(resid_tr[:, None], resid_te[:, None], utr, ute)

    out = {
        "p": target["p"],
        "driver": target["driver"],
        "mean": mse(yte, mean_pred),
        "raw_transfer": mse(yte, raw_pred),
        "target_ridge": mse(yte, ridge_pred),
        "target_corr_screen": mse(yte, screen_pred),
        "neural_zeroshot": mse(yte, neural_pred),
        "neural_calibrated": mse(yte, neural_cal),
        "neural_target_only": mse(yte, target_neural_cal),
        "embed_screen": mse(yte, embed_pred),
        "embed_gated_head": mse(yte, gated_pred),
        "oracle_observed": mse(yte, oracle_obs),
        "oracle_latent": mse(yte, oracle_latent),
        "shuffled_neural": mse(yte, shuf_model_pred),
        "shuffled_ridge": mse(yte, shuf_ridge),
        "screen_hit": float(screen_j == target["driver"]),
        "embed_hit": float(embed_j == target["driver"]),
        "shuffled_hit": float(shuf_j == target["driver"]),
        "probe_x": probe_x,
        "probe_embed": probe_h,
        "probe_resid": probe_resid,
        "tabpfn_error": tabpfn_err,
        "tabicl_error": tabicl_err,
    }
    if tabpfn_pred is not None:
        out["tabpfn"] = mse(yte, tabpfn_pred)
    if tabicl_pred is not None:
        out["tabicl"] = mse(yte, tabicl_pred)
    return out


def summarize(runs, methods):
    summary = {}
    for regime, rows in runs.items():
        block = {}
        for method in methods:
            vals = [row[method] for row in rows if method in row]
            if not vals:
                continue
            mu, sd = mean_sd(vals)
            block[method] = {"mean": mu, "sd": sd, "n": len(vals)}
        if "neural_calibrated" in block and "target_ridge" in block:
            diff, tstat = paired_t(
                [row["neural_calibrated"] for row in rows],
                [row["target_ridge"] for row in rows],
            )
            block["neural_minus_ridge"] = {"mean": diff, "t": tstat}
        if "embed_gated_head" in block and "target_ridge" in block:
            diff, tstat = paired_t(
                [row["embed_gated_head"] for row in rows],
                [row["target_ridge"] for row in rows],
            )
            block["gated_minus_ridge"] = {"mean": diff, "t": tstat}
        if "embed_screen" in block and "target_corr_screen" in block:
            diff, tstat = paired_t(
                [row["embed_screen"] for row in rows],
                [row["target_corr_screen"] for row in rows],
            )
            block["embed_minus_screen"] = {"mean": diff, "t": tstat}
        if "tabpfn" in block and "target_ridge" in block:
            paired_rows = [row for row in rows if "tabpfn" in row]
            diff, tstat = paired_t(
                [row["tabpfn"] for row in paired_rows],
                [row["target_ridge"] for row in paired_rows],
            )
            block["tabpfn_minus_ridge"] = {"mean": diff, "t": tstat}
        if "tabicl" in block and "target_ridge" in block:
            paired_rows = [row for row in rows if "tabicl" in row]
            diff, tstat = paired_t(
                [row["tabicl"] for row in paired_rows],
                [row["target_ridge"] for row in paired_rows],
            )
            block["tabicl_minus_ridge"] = {"mean": diff, "t": tstat}
        if "neural_calibrated" in block and "tabpfn" in block:
            paired_rows = [row for row in rows if "tabpfn" in row]
            diff, tstat = paired_t(
                [row["neural_calibrated"] for row in paired_rows],
                [row["tabpfn"] for row in paired_rows],
            )
            block["neural_minus_tabpfn"] = {"mean": diff, "t": tstat}
        summary[regime] = block
    return summary


def write_summary_md(path, summary, meta):
    lines = [
        "# Idea 80 cross-table transfer",
        "",
        f"seeds: {meta['seeds']}",
        f"sources per seed: {meta['sources']}",
        f"epochs: {meta['epochs']}",
        f"seconds: {meta['seconds']:.1f}",
        f"tabpfn: {meta['tabpfn_status']}",
        f"tabicl: {meta['tabicl_status']}",
        "",
    ]
    for regime, block in summary.items():
        lines.append(f"## {regime}")
        lines.append("")
        lines.append("| method | test MSE |")
        lines.append("|---|---:|")
        for method, stats in block.items():
            if "sd" in stats:
                lines.append(f"| {method} | {stats['mean']:.3f} ± {stats['sd']:.3f} |")
            else:
                lines.append(f"| {method} | {stats['mean']:.3f} (t = {stats['t']:.2f}) |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--sources", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--skip-tabpfn", action="store_true")
    parser.add_argument("--skip-tabicl", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(4)
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = [
        ("linear", 96),
        ("linear_scarce", 16),
        ("latent_missing", 96),
        ("latent_proxy", 96),
    ]
    methods = [
        "mean",
        "raw_transfer",
        "target_ridge",
        "target_corr_screen",
        "neural_zeroshot",
        "neural_calibrated",
        "neural_target_only",
        "embed_screen",
        "embed_gated_head",
        "tabpfn",
        "tabicl",
        "oracle_observed",
        "oracle_latent",
        "shuffled_neural",
        "shuffled_ridge",
        "screen_hit",
        "embed_hit",
        "shuffled_hit",
        "probe_x",
        "probe_embed",
        "probe_resid",
    ]

    t0 = time.time()
    runs = {name: [] for name, _ in regimes}
    tabpfn_status = "not attempted"
    tabicl_status = "not attempted"
    use_tabpfn = not args.skip_tabpfn
    use_tabicl = not args.skip_tabicl

    for seed in range(args.seeds):
        rng = np.random.default_rng(80_000 + seed)
        for regime, n_train in regimes:
            source_regime = "linear" if regime == "linear_scarce" else regime
            row = run_regime(
                rng,
                source_regime,
                n_train,
                args.sources,
                args.epochs,
                seed=seed + 100 * (1 + ["linear", "linear_scarce", "latent_missing", "latent_proxy"].index(regime)),
                use_tabpfn=use_tabpfn,
                use_tabicl=use_tabicl,
            )
            runs[regime].append(row)
            if use_tabpfn:
                if row.get("tabpfn_error"):
                    tabpfn_status = row["tabpfn_error"]
                    use_tabpfn = False
                else:
                    tabpfn_status = "ran on CPU"
            if use_tabicl:
                if row.get("tabicl_error"):
                    tabicl_status = row["tabicl_error"]
                    use_tabicl = False
                else:
                    tabicl_status = "ran on CPU"
            print(
                f"seed {seed} {regime}: ridge {row['target_ridge']:.3f} "
                f"neural {row['neural_calibrated']:.3f} "
                f"gated {row['embed_gated_head']:.3f} "
                f"tabpfn {row.get('tabpfn', float('nan')):.3f} "
                f"tabicl {row.get('tabicl', float('nan')):.3f}",
                flush=True,
            )

    seconds = time.time() - t0
    summary = summarize(runs, methods)
    meta = {
        "seeds": args.seeds,
        "sources": args.sources,
        "epochs": args.epochs,
        "seconds": seconds,
        "tabpfn_status": tabpfn_status,
        "tabicl_status": tabicl_status,
    }
    (out_dir / "runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2), encoding="utf-8"
    )
    write_summary_md(out_dir / "summary.md", summary, meta)
    print(json.dumps(meta, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
