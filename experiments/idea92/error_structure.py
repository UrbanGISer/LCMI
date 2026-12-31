"""Why per-node precision weighting cannot work for a local-smoothing teacher.

Inverse-variance weighting is optimal for labels whose noise is independent across
examples.  A teacher built by local smoothing violates that in two ways, both
measured here:

  1. the bias component b_i is a smooth function of position, so it is strongly
     autocorrelated and cannot be averaged away by the student;
  2. neighbouring nodes' teacher estimates are fitted from overlapping sets of
     labelled observations, so even the zero-mean part e_i is autocorrelated.

Reports Moran's I of the teacher's total error, of its bias part and of its noise
part on the kNN graph, plus how well the estimated sd ranks the realised error.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy import stats

from teacher_sim import local_teacher, make_data, select_bandwidth, teacher_bias_mc


def morans_i(z: np.ndarray, adj: np.ndarray) -> float:
    w = (adj > 0).astype(float)
    np.fill_diagonal(w, 0.0)
    z = z - z.mean()
    num = (w * np.outer(z, z)).sum()
    return float(len(z) / w.sum() * num / (z ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--label-frac", type=float, default=0.10)
    args = ap.parse_args()

    h_grid = [0.035, 0.05, 0.07, 0.10, 0.14, 0.20, 0.28]
    rows = []
    for regime in ["anticorr", "het_noise", "homog"]:
        acc = []
        for seed in range(args.seeds):
            data = make_data(args.n, regime, args.label_frac, 0.5, seed)
            h = select_bandwidth(data, h_grid)
            bias = teacher_bias_mc(data, h, 12, seed)
            theta, var, _ = local_teacher(data, h)
            err = theta - data.beta
            noise = err - bias
            acc.append([
                np.mean([morans_i(err[:, j], data.adj) for j in range(err.shape[1])]),
                np.mean([morans_i(bias[:, j], data.adj) for j in range(err.shape[1])]),
                np.mean([morans_i(noise[:, j], data.adj) for j in range(err.shape[1])]),
                stats.spearmanr(np.sqrt(var).ravel(), np.abs(err).ravel()).statistic,
                stats.spearmanr(np.sqrt(var).ravel(), np.abs(noise).ravel()).statistic,
                float((bias ** 2).mean() / ((bias ** 2).mean() + (noise ** 2).mean())),
            ])
        rows.append((regime, np.array(acc)))

    hdr = ["MoranI(err)", "MoranI(bias)", "MoranI(noise)", "rho(sd,|err|)", "rho(sd,|noise|)", "bias2 share"]
    print(f"{'regime':<12}" + "".join(f"{h:>18}" for h in hdr))
    for regime, a in rows:
        m, se = a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a))
        print(f"{regime:<12}" + "".join(f"{m[i]:11.3f}+-{se[i]:<5.3f}" for i in range(len(hdr))))


if __name__ == "__main__":
    main()
