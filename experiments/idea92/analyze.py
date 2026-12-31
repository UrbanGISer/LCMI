"""Aggregate the idea-92 experiment: means, error bars and paired contrasts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy import stats

ARMS = [
    "y_only",
    "teacher_unweighted",
    "teacher_ivw",
    "teacher_lepski",
    "teacher_oracle_w",
    "teacher_undersmoothed_ivw",
    "oracle_teacher",
]


def paired(by_arm, a, b, metric):
    """Paired difference a - b across seeds, with a paired t-test."""
    seeds = sorted(set(by_arm[a]) & set(by_arm[b]))
    d = np.array([by_arm[a][s][metric] - by_arm[b][s][metric] for s in seeds])
    t, p = stats.ttest_rel(
        [by_arm[a][s][metric] for s in seeds], [by_arm[b][s][metric] for s in seeds]
    )
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results.json")
    args = ap.parse_args()
    blob = json.load(open(args.inp))

    cells = defaultdict(lambda: defaultdict(dict))
    for r in blob["records"]:
        cells[(r["regime"], r["label_frac"])][r["arm"]][r["seed"]] = r

    diag = defaultdict(list)
    for d in blob["diagnostics"]:
        diag[(d["regime"], d["label_frac"])].append(d)

    for key in sorted(cells):
        regime, lf = key
        by_arm = cells[key]
        n_seeds = len(by_arm["y_only"])
        ds = diag[key]
        print(f"\n=== regime={regime}  label_frac={lf}  seeds={n_seeds} ===")
        print(
            "    teacher: rmse={:.3f}  bias_rmse={:.3f}  sd={:.3f}  bias2_share={:.2f}  "
            "corr(log var, log bias^2)={:+.2f}  h_cv={:.3f}".format(
                np.mean([d["teacher_rmse"] for d in ds]),
                np.mean([d["teacher_bias_rmse"] for d in ds]),
                np.mean([d["teacher_sd_mean"] for d in ds]),
                np.mean([d["bias2_share"] for d in ds]),
                np.mean([d["corr_logvar_bias2"] for d in ds]),
                np.mean([d["h_cv"] for d in ds]),
            )
        )
        print(f"    {'arm':<28}{'RMSE(y)':>18}{'RMSE(beta)':>18}")
        for arm in ARMS:
            if arm not in by_arm:
                continue
            ry = np.array([by_arm[arm][s]["rmse_y"] for s in by_arm[arm]])
            rb = np.array([by_arm[arm][s]["rmse_beta"] for s in by_arm[arm]])
            print(
                f"    {arm:<28}{ry.mean():8.4f}+-{ry.std(ddof=1)/np.sqrt(len(ry)):<8.4f}"
                f"{rb.mean():8.4f}+-{rb.std(ddof=1)/np.sqrt(len(rb)):<8.4f}"
            )

        print("    paired contrasts (negative favours the first arm):")
        for a, b in [
            ("teacher_unweighted", "y_only"),
            ("teacher_ivw", "y_only"),
            ("teacher_ivw", "teacher_unweighted"),
            ("teacher_lepski", "teacher_unweighted"),
            ("teacher_oracle_w", "teacher_unweighted"),
            ("teacher_undersmoothed_ivw", "teacher_ivw"),
            ("oracle_teacher", "teacher_ivw"),
        ]:
            if a not in by_arm or b not in by_arm:
                continue
            for metric, label in [("rmse_beta", "beta"), ("rmse_y", "y   ")]:
                m, se, p = paired(by_arm, a, b, metric)
                star = "*" if p < 0.05 else " "
                print(f"      {label}  {a:<28} - {b:<22} {m:+.4f} +- {se:.4f}  p={p:.3f}{star}")


if __name__ == "__main__":
    main()
