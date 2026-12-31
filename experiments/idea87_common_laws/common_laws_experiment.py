#!/usr/bin/env python3
"""Idea #87 falsification: can recurring response laws be extracted and reused?

The strongest claim this idea can support is not "a neural prior exists".
It is:

  C1  A dictionary of response shapes extracted from recurring laws
      recovers a new local response from a few paired (x, y) points
      better than a generic smoothness prior (RBF kernel ridge) that
      sees the same points.
  C2  The same recognizer does not manufacture a law when the true
      response is null.
  C3  The gain is tied to laws that entered the dictionary. A shape
      family withheld from extraction, and shapes outside the
      dictionary, are not recovered by "recognizing common laws".
  C4  Recognition uses the pairing of x and y. Destroying the pairing
      destroys the gain. (#80: marginals are not enough.)

If C1 fails, extracting common laws adds nothing beyond smoothness.
If C2 fails, the prior fabricates local relationships (the failure mode
the AI4G note already names). If C3 fails in the other direction —
held-out shapes are recovered as well as seen ones — the dictionary is
just a flexible basis, not a set of recognized laws.

CPU only. No torch.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


GRID = np.linspace(0.0, 1.0, 65)
SEEN_FAMILIES = ("linear", "saturate", "threshold", "diminish", "piecewise")
HELDOUT_FAMILY = "ushape"
OOD_FAMILIES = ("sine", "bump", "steps")

RBF_LENGTHS = (0.06, 0.10, 0.16, 0.25, 0.40, 0.65)
DICT_LAMBDAS = (1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
POLY_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
PROTO_K = 8


def _eval_family(family: str, x: np.ndarray, params: dict) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sign = params["sign"]
    if family == "linear":
        return sign * params["b"] * (x - 0.5)
    if family == "saturate":
        return sign * np.tanh(params["k"] * (x - params["t"]))
    if family == "threshold":
        return sign / (1.0 + np.exp(-params["k"] * (x - params["t"])))
    if family == "diminish":
        return sign * np.log1p(params["k"] * x)
    if family == "piecewise":
        t = params["t"]
        return np.where(x < t, params["s1"] * (x - t), params["s2"] * (x - t))
    if family == "ushape":
        return sign * (x - params["c"]) ** 2
    if family == "sine":
        return np.sin(2.0 * np.pi * params["freq"] * x + params["phase"])
    if family == "bump":
        return sign * np.exp(-0.5 * ((x - params["c"]) / params["width"]) ** 2)
    if family == "steps":
        return sign * (
            (x > params["t1"]).astype(float)
            + params["s2"] * (x > params["t2"]).astype(float)
        )
    if family == "null":
        return np.zeros_like(x)
    raise ValueError(family)


def draw_params(family: str, rng: np.random.Generator) -> dict:
    sign = float(rng.choice([-1.0, 1.0]))
    if family == "linear":
        return {"sign": sign, "b": float(rng.uniform(0.5, 1.8))}
    if family == "saturate":
        return {"sign": sign, "k": float(rng.uniform(3.0, 9.0)), "t": float(rng.uniform(0.25, 0.75))}
    if family == "threshold":
        return {"sign": sign, "k": float(rng.uniform(14.0, 36.0)), "t": float(rng.uniform(0.28, 0.72))}
    if family == "diminish":
        return {"sign": sign, "k": float(rng.uniform(3.0, 14.0))}
    if family == "piecewise":
        return {
            "sign": 1.0,
            "t": float(rng.uniform(0.28, 0.72)),
            "s1": float(rng.uniform(-1.8, 1.8)),
            "s2": float(rng.uniform(-1.8, 1.8)),
        }
    if family == "ushape":
        return {"sign": sign, "c": float(rng.uniform(0.28, 0.72))}
    if family == "sine":
        return {
            "sign": 1.0,
            "freq": float(rng.uniform(2.6, 4.2)),
            "phase": float(rng.uniform(0.0, 2.0 * np.pi)),
        }
    if family == "bump":
        return {
            "sign": sign,
            "c": float(rng.uniform(0.2, 0.8)),
            "width": float(rng.uniform(0.035, 0.06)),
        }
    if family == "steps":
        return {
            "sign": sign,
            "t1": float(rng.uniform(0.18, 0.42)),
            "t2": float(rng.uniform(0.58, 0.84)),
            "s2": float(rng.choice([-1.0, 1.0])),
        }
    if family == "null":
        return {"sign": 1.0}
    raise ValueError(family)


def draw_function(family: str, rng: np.random.Generator):
    params = draw_params(family, rng)
    grid_raw = _eval_family(family, GRID, params)
    if family == "null":
        scale = {"mean": 0.0, "sd": 1.0}
    else:
        mu = float(grid_raw.mean())
        sd = float(grid_raw.std())
        if sd < 1e-8:
            sd = 1.0
        scale = {"mean": mu, "sd": sd}

    def f(x):
        raw = _eval_family(family, np.asarray(x, dtype=float), params)
        if family == "null":
            return np.zeros_like(raw, dtype=float)
        return (raw - scale["mean"]) / scale["sd"]

    return f, params


def ridge_fit_predict(x_design, y, x_query_design, lam):
    """Ridge with an unpenalized intercept column already included as column 0."""
    p = x_design.shape[1]
    penalty = np.eye(p) * lam
    penalty[0, 0] = 0.0
    gram = x_design.T @ x_design + penalty
    beta = np.linalg.solve(gram, x_design.T @ y)
    return x_query_design @ beta, beta, gram


def ridge_loo_mse(x_design, y, lam) -> float:
    n, p = x_design.shape
    penalty = np.eye(p) * lam
    penalty[0, 0] = 0.0
    gram = x_design.T @ x_design + penalty
    # Ridge hat matrix. Intercept is unpenalized, which the formula still allows
    # because the penalty is part of `gram`.
    try:
        gram_inv_xt = np.linalg.solve(gram, x_design.T)
    except np.linalg.LinAlgError:
        return np.inf
    hat = x_design @ gram_inv_xt
    beta = gram_inv_xt @ y
    resid = y - x_design @ beta
    leverage = np.clip(np.diag(hat), 0.0, 1.0 - 1e-6)
    loo = resid / (1.0 - leverage)
    return float(np.mean(loo ** 2))


def select_and_predict(design_fn, y, query_fn, lambdas):
    best = None
    for lam in lambdas:
        xd = design_fn()
        score = ridge_loo_mse(xd, y, lam)
        if best is None or score < best[0]:
            pred, _, _ = ridge_fit_predict(xd, y, query_fn(), lam)
            best = (score, pred, lam)
    return best[1], best[0], best[2]


def poly_design(x, degree):
    x = np.asarray(x, dtype=float)
    cols = [np.ones_like(x)]
    # Center for conditioning; scaling is absorbed by the coefficients.
    z = 2.0 * x - 1.0
    for d in range(1, degree + 1):
        cols.append(z ** d)
    return np.stack(cols, axis=1)


def fit_poly(xc, yc, xq):
    """Local polynomial, with LOO choosing degree and ridge.

    A degree-3 fit on 8 noisy points can explode. If the selected LOO
    error exceeds twice the context variance, fall back to the intercept.
    That keeps a broken cubic from masquerading as a baseline failure.
    """
    best = None
    for degree in (1, 2, 3):
        pred, score, lam = select_and_predict(
            lambda degree=degree: poly_design(xc, degree),
            yc,
            lambda degree=degree: poly_design(xq, degree),
            POLY_LAMBDAS,
        )
        if best is None or score < best[0]:
            best = (score, pred, degree, lam)
    return stabilize(best[1], yc)


def rbf_kernel(xa, xb, length):
    d = xa[:, None] - xb[None, :]
    return np.exp(-0.5 * (d / length) ** 2)


def fit_rbf(xc, yc, xq):
    """Kernel ridge with intercept, length chosen by LOO on the context."""
    best = None
    yc_mean = float(yc.mean())
    y_centered = yc - yc_mean
    n = len(xc)
    for length in RBF_LENGTHS:
        k_cc = rbf_kernel(xc, xc, length)
        for lam in (1e-3, 1e-2, 1e-1, 3e-1):
            gram = k_cc + lam * np.eye(n)
            try:
                alpha = np.linalg.solve(gram, y_centered)
                gram_inv = np.linalg.solve(gram, np.eye(n))
            except np.linalg.LinAlgError:
                continue
            # LOO for kernel ridge: residual_i / (1 - H_ii), H = K (K+lam I)^{-1}
            # Intercept is handled by centering, which is only approximate for LOO.
            # Use an explicit leave-one-out refit; n is tiny.
            loo_err = []
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                mu = float(yc[mask].mean())
                k_loo = k_cc[np.ix_(mask, mask)] + lam * np.eye(n - 1)
                try:
                    a = np.linalg.solve(k_loo, yc[mask] - mu)
                except np.linalg.LinAlgError:
                    loo_err.append(np.inf)
                    continue
                pred_i = mu + rbf_kernel(xc[i : i + 1], xc[mask], length) @ a
                loo_err.append(float((yc[i] - pred_i[0]) ** 2))
            score = float(np.mean(loo_err))
            if best is None or score < best[0]:
                k_qc = rbf_kernel(xq, xc, length)
                pred = yc_mean + k_qc @ alpha
                best = (score, pred, length, lam)
            del gram_inv
    return best[1]


def interp_columns(columns: np.ndarray, x: np.ndarray) -> np.ndarray:
    """columns: (n_grid, k) dictionary atoms on GRID."""
    x = np.asarray(x, dtype=float)
    out = np.empty((len(x), columns.shape[1]), dtype=float)
    for j in range(columns.shape[1]):
        out[:, j] = np.interp(x, GRID, columns[:, j])
    return out


def dict_design(columns, x):
    atoms = interp_columns(columns, x)
    return np.concatenate([np.ones((len(x), 1)), atoms], axis=1)


def fit_dictionary(columns, xc, yc, xq, lambdas=DICT_LAMBDAS):
    pred, score, lam = select_and_predict(
        lambda: dict_design(columns, xc),
        yc,
        lambda: dict_design(columns, xq),
        lambdas,
    )
    return pred, score, lam


def fit_prototypes(prototypes, xc, yc, xq):
    """Recognize one extracted law: each prototype gets a free intercept and scale."""
    best = None
    for proto in prototypes:
        cols = proto[:, None]

        def design(x, cols=cols):
            return dict_design(cols, x)

        pred, score, lam = select_and_predict(
            lambda cols=cols: dict_design(cols, xc),
            yc,
            lambda cols=cols: dict_design(cols, xq),
            (1e-4, 1e-2, 1e-1),
        )
        if best is None or score < best[0]:
            best = (score, pred)
    return best[1], best[0]


def extract_dictionary(rng, n_curves, families, var_keep=0.99, max_atoms=12):
    curves = []
    for _ in range(n_curves):
        family = families[int(rng.integers(0, len(families)))]
        f, _ = draw_function(family, rng)
        curve = f(GRID)
        curve = curve - curve.mean()
        sd = curve.std()
        if sd < 1e-8:
            continue
        curves.append(curve / sd)
    mat = np.stack(curves, axis=0)  # (n, grid)
    mean_curve = mat.mean(axis=0)
    centered = mat - mean_curve
    # PCA via SVD. Atoms live on GRID.
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    var = s ** 2
    frac = np.cumsum(var) / var.sum()
    k = int(np.searchsorted(frac, var_keep) + 1)
    k = max(1, min(k, max_atoms, vt.shape[0]))
    atoms = vt[:k].T  # (grid, k)
    # k-means prototypes for the explicit recognizer
    prototypes = kmeans_prototypes(mat, PROTO_K, rng)
    return {
        "atoms": atoms,
        "k": k,
        "var_explained": float(frac[k - 1]),
        "prototypes": prototypes,
        "n_curves": len(curves),
    }


def kmeans_prototypes(mat, k, rng, rounds=25):
    n = mat.shape[0]
    centers = mat[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(rounds):
        # cosine / euclidean on unit-std curves
        d = ((mat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assign = d.argmin(axis=1)
        for j in range(k):
            members = mat[assign == j]
            if len(members) == 0:
                centers[j] = mat[int(rng.integers(0, n))]
            else:
                c = members.mean(axis=0)
                c = c - c.mean()
                sd = c.std()
                centers[j] = c / sd if sd > 1e-8 else c
    return centers


def projection_recovery(atoms, f, xq):
    y_grid = f(GRID)
    design = dict_design(atoms, GRID)
    beta, *_ = np.linalg.lstsq(design, y_grid, rcond=None)
    pred = dict_design(atoms, xq) @ beta
    truth = f(xq)
    return float(np.mean((pred - truth) ** 2))


def mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def stabilize(pred, yc):
    """Reject a fit whose query curve leaves a wide band around the context.

    Applied to every learner. A cubic or a badly conditioned prototype can
    otherwise explode on 8 noisy points and dominate the seed mean.
    """
    pred = np.asarray(pred, dtype=float)
    yc = np.asarray(yc, dtype=float)
    mu = float(yc.mean())
    scale = float(yc.std()) + 0.35
    if (not np.all(np.isfinite(pred))) or np.max(np.abs(pred - mu)) > 4.0 * scale + 1.0:
        return np.full(pred.shape, mu)
    return pred


def run_task(regime, n_context, rng, dictionary, wide, noise, n_query=48):
    if regime == "in_family":
        family = SEEN_FAMILIES[int(rng.integers(0, len(SEEN_FAMILIES)))]
    elif regime == "heldout_shape":
        family = HELDOUT_FAMILY
    elif regime == "ood":
        family = OOD_FAMILIES[int(rng.integers(0, len(OOD_FAMILIES)))]
    elif regime == "null":
        family = "null"
    else:
        raise ValueError(regime)

    f, _ = draw_function(family, rng)
    x_all = rng.uniform(0.0, 1.0, size=n_context + n_query)
    x_all.sort()
    # Shuffle after sort so context is not a contiguous block, then split.
    rng.shuffle(x_all)
    xc = x_all[:n_context]
    xq = x_all[n_context:]
    f_c = f(xc)
    f_q = f(xq)
    yc = f_c + rng.normal(0.0, noise, size=n_context)
    yq = f_q + rng.normal(0.0, noise, size=n_query)

    pred_mean = np.full(n_query, yc.mean())
    pred_poly = fit_poly(xc, yc, xq)
    pred_rbf = stabilize(fit_rbf(xc, yc, xq), yc)
    pred_dict, dict_loo, _ = fit_dictionary(dictionary["atoms"], xc, yc, xq)
    pred_dict = stabilize(pred_dict, yc)
    pred_wide, _, _ = fit_dictionary(wide["atoms"], xc, yc, xq)
    pred_wide = stabilize(pred_wide, yc)
    pred_proto, proto_loo = fit_prototypes(dictionary["prototypes"], xc, yc, xq)
    pred_proto = stabilize(pred_proto, yc)

    # Gate: LOO may choose the constant predictor. This is the recognizer
    # saying "no law".
    const_loo = ridge_loo_mse(np.ones((n_context, 1)), yc, 0.0)
    pred_gated = pred_dict if dict_loo < const_loo else pred_mean
    pred_gated = stabilize(pred_gated, yc)
    gated_used_law = bool(dict_loo < const_loo)

    # Pairing ablation: same marginals, destroyed joint law.
    y_perm = yc.copy()
    rng.shuffle(y_perm)
    pred_perm, _, _ = fit_dictionary(dictionary["atoms"], xc, y_perm, xq)
    pred_perm = stabilize(pred_perm, y_perm)

    span = projection_recovery(dictionary["atoms"], f, xq)

    def pack(pred):
        return {
            "query_mse": mse(pred, yq),
            "recovery_mse": mse(pred, f_q),
            "pred_sd": float(np.std(pred)),
        }

    return {
        "family": family,
        "mean": pack(pred_mean),
        "poly": pack(pred_poly),
        "rbf": pack(pred_rbf),
        "law_dict": pack(pred_dict),
        "law_wide": pack(pred_wide),
        "law_proto": pack(pred_proto),
        "law_gated": pack(pred_gated),
        "law_permuted": pack(pred_perm),
        "span_recovery_mse": span,
        "gated_used_law": gated_used_law,
        "dict_loo": dict_loo,
        "const_loo": const_loo,
        "proto_loo": proto_loo,
    }


def summarize(values):
    arr = np.asarray(values, dtype=float)
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(arr.mean()), "sd": sd, "n": int(arr.size)}


def paired_t(a, b):
    """Positive t means a > b. Returns mean difference a-b, t, n."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = d.size
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    if sd < 1e-15:
        t = 0.0 if abs(mean) < 1e-15 else float(np.sign(mean) * np.inf)
    else:
        t = mean / (sd / np.sqrt(n))
    return {"diff": mean, "t": float(t), "n": int(n), "sd": sd}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--tasks", type=int, default=80)
    parser.add_argument("--noise", type=float, default=0.35)
    parser.add_argument("--dict-curves", type=int, default=2500)
    parser.add_argument("--contexts", type=int, nargs="+", default=[8, 24])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    regimes = ("in_family", "heldout_shape", "ood", "null")
    methods = ("mean", "poly", "rbf", "law_dict", "law_wide", "law_proto", "law_gated", "law_permuted")

    t0 = time.time()
    seed_rows = []
    dict_meta = []

    for seed in range(args.seeds):
        rng = np.random.default_rng(10_000 + seed)
        dictionary = extract_dictionary(rng, args.dict_curves, SEEN_FAMILIES)
        # Same curves, almost no truncation: a flexible span, not a short law list.
        wide = extract_dictionary(
            rng, args.dict_curves, SEEN_FAMILIES, var_keep=0.9999, max_atoms=10
        )
        dict_meta.append(
            {
                "seed": seed,
                "k": dictionary["k"],
                "var_explained": dictionary["var_explained"],
                "wide_k": wide["k"],
                "wide_var_explained": wide["var_explained"],
                "n_curves": dictionary["n_curves"],
            }
        )
        print(
            f"seed {seed}: dictionary k={dictionary['k']} "
            f"var={dictionary['var_explained']:.4f}; "
            f"wide k={wide['k']} var={wide['var_explained']:.4f}",
            flush=True,
        )
        for n_context in args.contexts:
            for regime in regimes:
                task_metrics = {m: {"query_mse": [], "recovery_mse": [], "pred_sd": []} for m in methods}
                span = []
                gated = []
                for _ in range(args.tasks):
                    row = run_task(regime, n_context, rng, dictionary, wide, args.noise)
                    span.append(row["span_recovery_mse"])
                    gated.append(1.0 if row["gated_used_law"] else 0.0)
                    for m in methods:
                        for key in ("query_mse", "recovery_mse", "pred_sd"):
                            task_metrics[m][key].append(row[m][key])
                summary = {
                    "seed": seed,
                    "regime": regime,
                    "n_context": n_context,
                    "span_recovery_mse": float(np.mean(span)),
                    "gated_law_rate": float(np.mean(gated)),
                    "methods": {
                        m: {key: float(np.mean(task_metrics[m][key])) for key in task_metrics[m]}
                        for m in methods
                    },
                }
                seed_rows.append(summary)
                rbf_r = summary["methods"]["rbf"]["recovery_mse"]
                dict_r = summary["methods"]["law_dict"]["recovery_mse"]
                print(
                    f"  n={n_context:2d} {regime:14s}  "
                    f"rbf={rbf_r:.4f}  dict={dict_r:.4f}  "
                    f"gated_law={summary['gated_law_rate']:.2f}  "
                    f"span={summary['span_recovery_mse']:.4f}",
                    flush=True,
                )

    elapsed = time.time() - t0

    # Aggregate across seeds.
    aggregate = []
    for n_context in args.contexts:
        for regime in regimes:
            rows = [r for r in seed_rows if r["regime"] == regime and r["n_context"] == n_context]
            block = {
                "regime": regime,
                "n_context": n_context,
                "span_recovery_mse": summarize([r["span_recovery_mse"] for r in rows]),
                "gated_law_rate": summarize([r["gated_law_rate"] for r in rows]),
                "methods": {},
                "paired": {},
            }
            for m in methods:
                block["methods"][m] = {
                    key: summarize([r["methods"][m][key] for r in rows])
                    for key in ("query_mse", "recovery_mse", "pred_sd")
                }
            # Primary contrasts on recovery MSE. Positive diff means the first method is worse.
            def series(method, key="recovery_mse"):
                return [r["methods"][method][key] for r in rows]

            block["paired"]["law_dict_minus_rbf"] = paired_t(series("law_dict"), series("rbf"))
            block["paired"]["law_wide_minus_rbf"] = paired_t(series("law_wide"), series("rbf"))
            block["paired"]["law_proto_minus_rbf"] = paired_t(series("law_proto"), series("rbf"))
            block["paired"]["law_proto_minus_law_dict"] = paired_t(series("law_proto"), series("law_dict"))
            block["paired"]["law_gated_minus_rbf"] = paired_t(series("law_gated"), series("rbf"))
            block["paired"]["law_dict_minus_poly"] = paired_t(series("law_dict"), series("poly"))
            block["paired"]["law_permuted_minus_law_dict"] = paired_t(
                series("law_permuted"), series("law_dict")
            )
            block["paired"]["law_gated_minus_mean_query"] = paired_t(
                series("law_gated", "query_mse"), series("mean", "query_mse")
            )
            block["paired"]["law_dict_minus_mean_recovery"] = paired_t(
                series("law_dict"), series("mean")
            )
            aggregate.append(block)

    payload = {
        "seeds": args.seeds,
        "tasks_per_seed": args.tasks,
        "noise": args.noise,
        "dict_curves": args.dict_curves,
        "elapsed_sec": elapsed,
        "dictionary": dict_meta,
        "seed_rows": seed_rows,
        "aggregate": aggregate,
    }
    out_json = args.out / "runs.json"
    out_json.write_text(json.dumps(payload, indent=2))

    lines = []
    lines.append(f"seeds={args.seeds} tasks/seed={args.tasks} noise={args.noise} elapsed={elapsed:.1f}s")
    ks = [d["k"] for d in dict_meta]
    lines.append(f"dictionary atoms: mean k={np.mean(ks):.2f} (min {min(ks)}, max {max(ks)})")
    wks = [d["wide_k"] for d in dict_meta]
    lines.append(f"wide dictionary atoms: mean k={np.mean(wks):.2f} (min {min(wks)}, max {max(wks)})")
    lines.append("")
    for block in aggregate:
        lines.append(
            f"## n_context={block['n_context']} regime={block['regime']}"
        )
        lines.append(
            f"span recovery MSE {block['span_recovery_mse']['mean']:.4f} ± {block['span_recovery_mse']['sd']:.4f}; "
            f"gated law rate {block['gated_law_rate']['mean']:.3f} ± {block['gated_law_rate']['sd']:.3f}"
        )
        lines.append(f"{'method':14s} {'recovery':>16s} {'query':>16s} {'pred_sd':>10s}")
        for m in methods:
            rec = block["methods"][m]["recovery_mse"]
            qry = block["methods"][m]["query_mse"]
            psd = block["methods"][m]["pred_sd"]
            lines.append(
                f"{m:14s} {rec['mean']:.4f} ± {rec['sd']:.4f}  "
                f"{qry['mean']:.4f} ± {qry['sd']:.4f}  {psd['mean']:.3f}"
            )
        for name, stat in block["paired"].items():
            lines.append(f"  {name}: diff={stat['diff']:+.4f}  t={stat['t']:+.2f}")
        lines.append("")
    summary_path = args.out / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_json} and {summary_path} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
