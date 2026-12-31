#!/usr/bin/env python3
"""Diagnostic: is slope-aopt more than leverage plus graph-window coverage?

These rules are not part of the required comparison. They check whether the
linear-head variance score is doing work beyond |x1| and window coverage.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from active_response_recovery import (
    BUDGET_FRAC,
    HOPS,
    MIN_LABELS,
    PILOT_FRAC,
    hop_windows,
    invert_membership,
    recover_slopes,
    simulate,
    slope_rmse,
)


def acquire_rule(rule, data, windows, wide, membership, pilot, budget, rng):
    n = data["n"]
    labeled = np.zeros(n, dtype=bool)
    labeled[pilot] = True
    # labeled count in each node's window, updated as labels arrive
    win_count = np.array([int(labeled[w].sum()) for w in windows])
    while int(labeled.sum()) < budget:
        candidates = np.flatnonzero(~labeled)
        if rule == "leverage":
            q = int(candidates[np.argmax(np.abs(data["x1"][candidates]))])
        elif rule == "cover-leverage":
            # Prefer windows with few labels, then high |x1|.
            counts = win_count[candidates]
            score = np.abs(data["x1"][candidates]) - 0.35 * counts
            q = int(candidates[np.argmax(score)])
        elif rule == "fisher-cover":
            # Deployable Fisher proxy: |x1| / local residual scale is unavailable
            # here; use true sigma only as a diagnostic ceiling on the Fisher rule.
            fisher = (data["x1"][candidates] ** 2) / (data["sigma"][candidates] ** 2)
            counts = win_count[candidates]
            score = fisher - 2.0 * counts
            q = int(candidates[np.argmax(score)])
        else:
            raise ValueError(rule)
        labeled[q] = True
        for i in membership[q]:
            win_count[int(i)] += 1
    slopes = recover_slopes(data["X"], data["y"], windows, labeled, membership, wide)
    return {
        "slope_rmse": slope_rmse(slopes, data["beta"]),
        "mean_abs_x1": float(np.mean(np.abs(data["x1"][labeled]))),
        "min_comm": int(np.bincount(data["comm"][labeled]).min()),
    }


def main():
    seeds = 10
    out = {}
    for scenario, offset in (("hetero", 0), ("homo", 17)):
        out[scenario] = {}
        rows = {r: [] for r in ("leverage", "cover-leverage", "fisher-cover")}
        for s in range(seeds):
            rng = np.random.default_rng(1000 * s + offset)
            data = simulate(rng, scenario)
            windows = hop_windows(data["adj"], HOPS)
            wide = hop_windows(data["adj"], HOPS + 1)
            membership = invert_membership(windows, data["n"])
            budget = int(round(BUDGET_FRAC * data["n"]))
            pilot_n = max(MIN_LABELS, int(round(PILOT_FRAC * data["n"])))
            pilot = rng.choice(data["n"], size=pilot_n, replace=False)
            for rule in rows:
                rec = acquire_rule(rule, data, windows, wide, membership, pilot, budget, rng)
                rec["seed"] = s
                rows[rule].append(rec)
                print(f"[{scenario} {s}] {rule:16s} rmse={rec['slope_rmse']:.3f} |x1|={rec['mean_abs_x1']:.3f}")
        out[scenario] = {
            rule: {
                "mean": float(np.mean([r["slope_rmse"] for r in items])),
                "std": float(np.std([r["slope_rmse"] for r in items], ddof=1)),
                "runs": items,
            }
            for rule, items in rows.items()
        }
        # Compare with the main experiment's slope-aopt on the same seeds.
        main = json.loads((Path(__file__).parent / "results" / "runs.json").read_text())
        aopt = np.array([it["slope_rmse"] for it in main["scenarios"][scenario]["runs"]["slope-aopt"]])
        for rule, items in rows.items():
            other = np.array([it["slope_rmse"] for it in items])
            # positive delta: slope-aopt better
            t, p = stats.ttest_rel(other, aopt)
            print(
                f"{scenario} slope-aopt vs {rule}: "
                f"delta={(other - aopt).mean():.3f} t={t:.2f} p={p:.3f} "
                f"rule={other.mean():.3f}±{other.std(ddof=1):.3f}"
            )
    dest = Path(__file__).parent / "results" / "diagnostic_leverage.json"
    dest.write_text(json.dumps(out, indent=2))
    print("wrote", dest)


if __name__ == "__main__":
    main()
