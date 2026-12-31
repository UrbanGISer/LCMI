#!/usr/bin/env python3
"""Idea #62: does an invariant or neural local-CMI estimator keep the ranking
of local CMI under monotone transforms and residual misspecification?

Non-spatial design. Each local unit is one community of a stochastic block
model. A community shares one data-generating mechanism. There are no
coordinates. Local CMI is I(X; Y | Z) inside the community. The signed
local linear head is the ridge slope of Y on X after controlling Z.

Population CMI is invariant to strictly monotone transforms of X, Y and Z.
The experiment asks whether finite-sample estimators keep the ranking of
that CMI, and whether they keep it when the residual regression is wrong.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.special import digamma
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr, t as t_dist
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import SplineTransformer


# ---------------------------------------------------------------------------
# KSG, matching the LCMI stage-1 estimator (algorithm 1, Chebyshev distance)
# ---------------------------------------------------------------------------

def mi_ksg(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(x)
    if n < k + 2:
        return 0.0
    xy = np.stack([x, y], axis=1)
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

    cx = np.maximum(_count(xs, x), 0).astype(np.float64)
    cy = np.maximum(_count(ys, y), 0).astype(np.float64)
    return max(0.0, float(digamma(k) + digamma(n) - np.mean(digamma(cx + 1) + digamma(cy + 1))))


def _ranks(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    # Average ranks, scaled to (0, 1). Strictly monotone transforms leave this unchanged.
    return rankdata(v, method="average") / (len(v) + 1.0)


def _standardize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    s = v.std()
    if s < 1e-12:
        return v - v.mean()
    return (v - v.mean()) / s


def _ols_resid(target: np.ndarray, design: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Residual of target on design, after the same column standardization LCMI uses."""
    y = _standardize(target)
    z = np.asarray(design, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    z = np.column_stack([_standardize(z[:, j]) for j in range(z.shape[1])])
    d = np.column_stack([np.ones(len(y)), z])
    xtx = d.T @ d
    pen = np.eye(d.shape[1])
    pen[0, 0] = 0.0
    beta = np.linalg.solve(xtx + ridge * pen + 1e-12 * np.eye(d.shape[1]), d.T @ y)
    resid = y - d @ beta
    return _standardize(resid)


def linear_head(x: np.ndarray, y: np.ndarray, z: np.ndarray, ridge: float = 1e-2) -> float:
    """Signed local linear head: ridge slope of standardized Y on standardized X, controlling Z."""
    yy = _standardize(y)
    xx = _standardize(x)
    zz = _standardize(z)
    design = np.column_stack([xx, zz])
    model = Ridge(alpha=ridge, fit_intercept=True)
    model.fit(design, yy)
    return float(model.coef_[0])


# ---------------------------------------------------------------------------
# Estimators. Each maps one local sample (x, y, z) to an unsigned local score.
# ---------------------------------------------------------------------------

def est_linear_ksg(x, y, z, k=5) -> float:
    """Current LCMI path: linear residualization on Z, then KSG."""
    xr = _ols_resid(x, z)
    yr = _ols_resid(y, z)
    return mi_ksg(xr, yr, k=k)


def est_rank_linear_ksg(x, y, z, k=5) -> float:
    """Linear residualization of marginal ranks, then KSG.

    Marginal ranks make the score exactly invariant to strictly monotone
    transforms of X, Y and Z separately. The residual step is still linear.
    """
    xr = _ols_resid(_ranks(x), _ranks(z))
    yr = _ols_resid(_ranks(y), _ranks(z))
    return mi_ksg(xr, yr, k=k)


def est_spline_ksg(x, y, z, k=5) -> float:
    """Nonlinear residualization with a cubic spline in Z, then KSG.

    This can follow a misspecified conditional mean. It is not invariant to
    monotone transforms of the raw variables.
    """
    zz = np.asarray(z, dtype=np.float64).reshape(-1, 1)
    spline = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    basis = spline.fit_transform(zz)
    xr = _ols_resid(x, basis)
    yr = _ols_resid(y, basis)
    return mi_ksg(xr, yr, k=k)


def est_rank_spline_ksg(x, y, z, k=5) -> float:
    """Spline residualization after marginal ranks. Invariant, and nonlinear in rank(Z)."""
    zz = _ranks(z).reshape(-1, 1)
    spline = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    basis = spline.fit_transform(zz)
    xr = _ols_resid(_ranks(x), basis)
    yr = _ols_resid(_ranks(y), basis)
    return mi_ksg(xr, yr, k=k)


def _conditional_pit(v: np.ndarray, z: np.ndarray, k_nn: int = 16) -> np.ndarray:
    """Local conditional rank of v given z.

    Neighbors are chosen by rank distance in z, and the local rank uses only
    the order of v. A strictly monotone transform of v or of z therefore leaves
    the conditional ranks unchanged.
    """
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    n = len(v)
    k_nn = int(min(max(k_nn, 4), n - 1))
    zr = _ranks(z)
    tree = cKDTree(zr.reshape(-1, 1))
    _, idx = tree.query(zr.reshape(-1, 1), k=k_nn + 1)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        neigh = idx[i]
        neigh = neigh[neigh != i][:k_nn]
        if len(neigh) == 0:
            out[i] = 0.5
            continue
        out[i] = (np.sum(v[neigh] < v[i]) + 0.5 * np.sum(v[neigh] == v[i]) + 0.5) / (len(neigh) + 1.0)
    return out


def est_partial_copula_ksg(x, y, z, k=5) -> float:
    """Partial-copula local CMI: conditional ranks given Z, then KSG.

    Invariant to strictly monotone transforms. The conditioning is local in Z,
    so a nonlinear dependence of X or Y on Z can be removed without a linear model.
    """
    u = _conditional_pit(x, z)
    v = _conditional_pit(y, z)
    return mi_ksg(u, v, k=k)


def est_rank_head(x, y, z) -> float:
    """Unsigned score from the linear head fitted on marginal ranks."""
    return abs(linear_head(_ranks(x), _ranks(y), _ranks(z)))


def est_linear_head(x, y, z) -> float:
    return abs(linear_head(x, y, z))


def _mlp_resid(target, z, seed: int) -> np.ndarray:
    zz = _standardize(z).reshape(-1, 1)
    yy = _standardize(target)
    model = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="lbfgs",
        alpha=1e-2,
        max_iter=400,
        random_state=seed,
    )
    model.fit(zz, yy)
    resid = yy - model.predict(zz)
    return _standardize(resid)


def est_neural_resid_ksg(x, y, z, k=5, seed: int = 0) -> float:
    """Neural residualization of raw X and Y on Z, then KSG. Not rank-invariant."""
    xr = _mlp_resid(x, z, seed=seed)
    yr = _mlp_resid(y, z, seed=seed + 17)
    return mi_ksg(xr, yr, k=k)


def est_rank_neural_resid_ksg(x, y, z, k=5, seed: int = 0) -> float:
    """Same neural residualizer, after marginal ranks. Invariant by construction."""
    xr = _mlp_resid(_ranks(x), _ranks(z), seed=seed)
    yr = _mlp_resid(_ranks(y), _ranks(z), seed=seed + 17)
    return mi_ksg(xr, yr, k=k)


ESTIMATORS = {
    "linear_ksg": est_linear_ksg,
    "rank_linear_ksg": est_rank_linear_ksg,
    "spline_ksg": est_spline_ksg,
    "rank_spline_ksg": est_rank_spline_ksg,
    "partial_copula_ksg": est_partial_copula_ksg,
    "linear_head": est_linear_head,
    "rank_head": est_rank_head,
    "neural_resid_ksg": est_neural_resid_ksg,
    "rank_neural_resid_ksg": est_rank_neural_resid_ksg,
}

INVARIANT = {
    "rank_linear_ksg",
    "rank_spline_ksg",
    "partial_copula_ksg",
    "rank_head",
    "rank_neural_resid_ksg",
}


# ---------------------------------------------------------------------------
# Data. One community is one local sample. No coordinates.
# ---------------------------------------------------------------------------

def true_cmi(beta: float, sx: float, sy: float) -> float:
    """Gaussian CMI when Y = beta * X + f(Z) + noise and X = a*Z + noise.

    f(Z) drops out of the conditional law given Z, so the same formula covers
    the linear and the misspecified conditional-mean settings used here.
    """
    rho = beta * sx / np.sqrt(beta * beta * sx * sx + sy * sy)
    rho = float(np.clip(rho, -0.999999, 0.999999))
    return float(-0.5 * np.log(1.0 - rho * rho))


def draw_community(rng, n, beta, a, sx, sy, conf, nonlinear: bool):
    z = rng.normal(size=n)
    x = a * z + rng.normal(scale=sx, size=n)
    if nonlinear:
        # Mean-zero quadratic confounding. Linear residualization on Z leaves it in.
        f = conf * (z * z - 1.0)
    else:
        f = conf * z
    y = beta * x + f + rng.normal(scale=sy, size=n)
    return x, y, z


def monotone_transform(x, y, z):
    """Strictly monotone maps. Population CMI and its ranking are unchanged."""
    return np.power(x, 3), np.sinh(y), np.power(z, 3)


def spearman(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return 0.0
    rho = spearmanr(a, b).correlation
    if rho is None or not np.isfinite(rho):
        return 0.0
    return float(rho)


def paired_t(diff: np.ndarray):
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    if sd < 1e-15:
        t = 0.0 if abs(mean) < 1e-15 else float(np.sign(mean) * np.inf)
        p = 1.0 if abs(mean) < 1e-15 else 0.0
    else:
        t = mean / (sd / np.sqrt(n))
        p = float(2 * t_dist.sf(abs(t), n - 1))
    return mean, sd, float(t), p


def score_communities(samples, estimator, seed: int):
    scores = []
    for i, (x, y, z) in enumerate(samples):
        if estimator in (est_neural_resid_ksg, est_rank_neural_resid_ksg):
            scores.append(estimator(x, y, z, seed=seed + 1009 * i))
        else:
            scores.append(estimator(x, y, z))
    return np.asarray(scores, dtype=np.float64)


def run_setting(rng, n_comm, n_local, nonlinear: bool, seed: int):
    # Betas increase with community index. Confounding is deliberately not
    # aligned with beta, so a residual that leaves confounding in can reorder
    # the local CMI ranking.
    betas = np.linspace(0.15, 1.35, n_comm)
    if nonlinear:
        # Stronger confounding on the communities whose true CMI is middling.
        conf = 0.35 + 1.45 * (0.5 + 0.5 * np.sin(np.linspace(0.0, 3.0 * np.pi, n_comm)))
    else:
        conf = np.full(n_comm, 0.85)
    a, sx, sy = 0.85, 0.70, 0.55
    truth = np.array([true_cmi(b, sx, sy) for b in betas])

    raw = []
    transformed = []
    heads = []
    for c in range(n_comm):
        x, y, z = draw_community(rng, n_local, betas[c], a, sx, sy, float(conf[c]), nonlinear)
        raw.append((x, y, z))
        transformed.append(monotone_transform(x, y, z))
        heads.append(linear_head(x, y, z))

    out = {"truth": truth.tolist(), "betas": betas.tolist(), "conf": conf.tolist(), "linear_head_raw": heads}
    for name, fn in ESTIMATORS.items():
        raw_scores = score_communities(raw, fn, seed)
        tr_scores = score_communities(transformed, fn, seed)
        out[name] = {
            "spearman_raw": spearman(raw_scores, truth),
            "spearman_transformed": spearman(tr_scores, truth),
            "rank_stability": spearman(raw_scores, tr_scores),
            "raw_scores": raw_scores.tolist(),
            "transformed_scores": tr_scores.tolist(),
        }
    # Signed linear head ranking against |beta|, on raw and transformed data.
    head_tr = [linear_head(*sample) for sample in transformed]
    out["linear_head_signed"] = {
        "spearman_raw": spearman(np.abs(heads), np.abs(betas)),
        "spearman_transformed": spearman(np.abs(head_tr), np.abs(betas)),
        "rank_stability": spearman(np.abs(heads), np.abs(head_tr)),
        "sign_agreement_raw": float(np.mean(np.sign(heads) == np.sign(betas))),
    }
    return out


def summarize(runs, setting: str):
    names = list(ESTIMATORS) + ["linear_head_signed"]
    summary = {}
    for name in names:
        block = {}
        for metric in ("spearman_raw", "spearman_transformed", "rank_stability"):
            vals = np.array([r[setting][name][metric] for r in runs], dtype=np.float64)
            block[metric] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)), "values": vals.tolist()}
        summary[name] = block
    return summary


def contrast(runs, setting, left, right, metric):
    a = np.array([r[setting][left][metric] for r in runs])
    b = np.array([r[setting][right][metric] for r in runs])
    mean, sd, t, p = paired_t(a - b)
    return {"left": left, "right": right, "metric": metric, "mean_diff": mean, "sd": sd, "t": t, "p": p}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--communities", type=int, default=24)
    parser.add_argument("--local-n", type=int, default=80)
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()
    runs = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(6200 + seed)
        linear = run_setting(rng, args.communities, args.local_n, nonlinear=False, seed=seed)
        rng_m = np.random.default_rng(8200 + seed)
        misspec = run_setting(rng_m, args.communities, args.local_n, nonlinear=True, seed=seed)
        runs.append({"seed": seed, "linear": linear, "misspec": misspec})
        print(f"seed {seed} done", flush=True)

    elapsed = time.time() - t0
    summary = {
        "seeds": args.seeds,
        "communities": args.communities,
        "local_n": args.local_n,
        "elapsed_sec": elapsed,
        "linear": summarize(runs, "linear"),
        "misspec": summarize(runs, "misspec"),
        "contrasts": [],
    }

    # Pre-declared contrasts. Positive mean_diff means the left estimator ranks higher.
    pairs = [
        ("linear", "rank_linear_ksg", "linear_ksg", "spearman_transformed"),
        ("linear", "partial_copula_ksg", "linear_ksg", "spearman_transformed"),
        ("linear", "rank_neural_resid_ksg", "linear_ksg", "spearman_transformed"),
        ("linear", "neural_resid_ksg", "linear_ksg", "spearman_transformed"),
        ("linear", "rank_linear_ksg", "linear_ksg", "rank_stability"),
        ("linear", "partial_copula_ksg", "rank_neural_resid_ksg", "spearman_transformed"),
        ("misspec", "spline_ksg", "linear_ksg", "spearman_raw"),
        ("misspec", "partial_copula_ksg", "linear_ksg", "spearman_raw"),
        ("misspec", "neural_resid_ksg", "linear_ksg", "spearman_raw"),
        ("misspec", "rank_spline_ksg", "linear_ksg", "spearman_transformed"),
        ("misspec", "partial_copula_ksg", "linear_ksg", "spearman_transformed"),
        ("misspec", "rank_neural_resid_ksg", "linear_ksg", "spearman_transformed"),
        ("misspec", "partial_copula_ksg", "spline_ksg", "spearman_raw"),
        ("misspec", "rank_neural_resid_ksg", "partial_copula_ksg", "spearman_transformed"),
        ("misspec", "linear_ksg", "linear_head", "spearman_raw"),
    ]
    for setting, left, right, metric in pairs:
        summary["contrasts"].append({"setting": setting, **contrast(runs, setting, left, right, metric)})

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "runs": runs}
    (out_dir / "runs.json").write_text(json.dumps(payload, indent=2))

    lines = []
    lines.append(f"seeds={args.seeds} communities={args.communities} local_n={args.local_n} elapsed_sec={elapsed:.1f}")
    for setting in ("linear", "misspec"):
        lines.append("")
        lines.append(f"## {setting}")
        lines.append(f"{'estimator':<24} {'rho_raw':>14} {'rho_mono':>14} {'stability':>14}")
        for name, block in summary[setting].items():
            def fmt(metric):
                m = block[metric]
                return f"{m['mean']:.3f}±{m['sd']:.3f}"
            lines.append(
                f"{name:<24} {fmt('spearman_raw'):>14} {fmt('spearman_transformed'):>14} {fmt('rank_stability'):>14}"
            )
    lines.append("")
    lines.append("## contrasts")
    for c in summary["contrasts"]:
        lines.append(
            f"{c['setting']:8} {c['left']} - {c['right']} [{c['metric']}]: "
            f"{c['mean_diff']:+.3f}  t={c['t']:.2f}  p={c['p']:.4f}"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
