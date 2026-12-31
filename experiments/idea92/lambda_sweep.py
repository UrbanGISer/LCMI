"""Check that the headline result is not an artefact of fixing lambda = 1.

Sweeps the teacher-loss weight lambda for the unweighted and inverse-variance-weighted
arms, so the comparison between weighting schemes can be read at each lambda rather
than at one arbitrary value.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from teacher_sim import build_arms, make_data, run_student, select_bandwidth, teacher_bias_mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--regime", default="anticorr")
    ap.add_argument("--label-frac", type=float, default=0.10)
    ap.add_argument("--sigma-y", type=float, default=0.5)
    ap.add_argument("--out", default="lambda_sweep.json")
    args = ap.parse_args()

    h_grid = [0.035, 0.05, 0.07, 0.10, 0.14, 0.20, 0.28]
    lams = [0.1, 0.3, 1.0, 3.0, 10.0]
    recs = []
    for seed in range(args.seeds):
        data = make_data(args.n, args.regime, args.label_frac, args.sigma_y, seed)
        h = select_bandwidth(data, h_grid)
        bias_true = teacher_bias_mc(data, h, 12, seed)
        arms, _ = build_arms(data, h, 0.6 * h, bias_true)
        for lam in lams:
            for name in ["teacher_unweighted", "teacher_ivw", "teacher_oracle_w"]:
                theta_t, w = arms[name]
                ry, rb = run_student(data, theta_t, w, lam, seed)
                recs.append(dict(seed=seed, lam=lam, arm=name, rmse_y=ry, rmse_beta=rb))
        print(f"seed {seed} done", flush=True)

    json.dump(recs, open(args.out, "w"), indent=1)
    print(f"\n{'lambda':>8}  " + "  ".join(f"{a:>26}" for a in
                                           ["teacher_unweighted", "teacher_ivw", "teacher_oracle_w"]))
    for lam in lams:
        row = [f"{lam:8.1f}"]
        for name in ["teacher_unweighted", "teacher_ivw", "teacher_oracle_w"]:
            v = np.array([r["rmse_beta"] for r in recs if r["lam"] == lam and r["arm"] == name])
            row.append(f"{v.mean():18.4f}+-{v.std(ddof=1)/np.sqrt(len(v)):<7.4f}")
        print("  ".join(row))


if __name__ == "__main__":
    main()
