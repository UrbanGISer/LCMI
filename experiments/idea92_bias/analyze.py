"""Aggregate idea-92 bias-correction runs: means, SEs, paired contrasts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy import stats

ARMS = [
    "y_only",
    "teacher_unweighted",
    "teacher_undersmooth",
    "teacher_debiased",
    "teacher_sign",
    "teacher_rank",
    "residual_distill",
    "oracle_teacher",
]

CORRECTIONS = [
    "teacher_undersmooth",
    "teacher_debiased",
    "teacher_sign",
    "teacher_rank",
    "residual_distill",
]


def paired(by_arm, a, b, metric):
    seeds = sorted(set(by_arm[a]) & set(by_arm[b]))
    d = np.array([by_arm[a][s][metric] - by_arm[b][s][metric] for s in seeds])
    t, p = stats.ttest_rel(
        [by_arm[a][s][metric] for s in seeds],
        [by_arm[b][s][metric] for s in seeds],
    )
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), float(t), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/runs.json")
    ap.add_argument("--out", default="results/summary.txt")
    args = ap.parse_args()
    blob = json.load(open(args.inp))

    cells = defaultdict(lambda: defaultdict(dict))
    for r in blob["records"]:
        cells[(r["regime"], r["label_frac"])][r["arm"]][r["seed"]] = r

    diag = defaultdict(list)
    for d in blob["diagnostics"]:
        diag[(d["regime"], d["label_frac"])].append(d)

    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"seconds={blob.get('seconds', float('nan')):.1f}  n={blob.get('n')}  d={blob.get('d')}")
    for key in sorted(cells):
        regime, lf = key
        by_arm = cells[key]
        n_seeds = len(by_arm["y_only"])
        ds = diag[key]
        emit(f"\n=== regime={regime}  label_frac={lf}  seeds={n_seeds} ===")
        emit(
            "    teacher: rmse={:.3f}  undersmooth={:.3f}  debiased={:.3f}  "
            "bias_rmse={:.3f}  bias2_share={:.2f}  moran_err={:.3f}  "
            "purity={:.3f}  k_cv={:.1f}  local_cmi={:.3f}  "
            "sign_acc={:.3f}  debias_sign={:.3f}".format(
                np.mean([d["teacher_rmse"] for d in ds]),
                np.mean([d["undersmooth_rmse"] for d in ds]),
                np.mean([d["debiased_rmse"] for d in ds]),
                np.mean([d["teacher_bias_rmse"] for d in ds]),
                np.mean([d["bias2_share"] for d in ds]),
                np.mean([d["moran_error"] for d in ds]),
                np.mean([d["window_purity"] for d in ds]),
                np.mean([d["k_cv"] for d in ds]),
                np.mean([d["local_cmi_mean"] for d in ds]),
                np.mean([d["teacher_sign_acc"] for d in ds]),
                np.mean([d["debiased_sign_acc"] for d in ds]),
            )
        )
        emit(f"    {'arm':<24}{'RMSE(y)':>18}{'RMSE(beta)':>18}")
        for arm in ARMS:
            ry = np.array([by_arm[arm][s]["rmse_y"] for s in by_arm[arm]])
            rb = np.array([by_arm[arm][s]["rmse_beta"] for s in by_arm[arm]])
            emit(
                f"    {arm:<24}{ry.mean():8.4f}+-{ry.std(ddof=1)/np.sqrt(len(ry)):<8.4f}"
                f"{rb.mean():8.4f}+-{rb.std(ddof=1)/np.sqrt(len(rb)):<8.4f}"
            )

        emit("    paired contrasts on RMSE(beta); negative favours the first arm:")
        contrasts = [("teacher_unweighted", "y_only")]
        for arm in CORRECTIONS:
            contrasts.append((arm, "teacher_unweighted"))
        contrasts.append(("oracle_teacher", "teacher_unweighted"))
        for a, b in contrasts:
            m, se, t, p = paired(by_arm, a, b, "rmse_beta")
            star = "*" if p < 0.05 else " "
            emit(f"      {a:<22} - {b:<22} {m:+.4f} +- {se:.4f}  t={t:+.2f}  p={p:.3f}{star}")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
