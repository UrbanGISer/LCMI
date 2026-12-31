# Idea #97 — MLP/GNN weak-strong experts gated by local conditional mutual information

A falsification experiment, not a method release. It asks whether an LCMI-style local
estimate of `I(Y; WX | X)` is a usable per-node gate between a weak expert (MLP, self
features) and a strong expert (GraphSAGE, self + neighbourhood).

```bash
python3 moe_cmi_experiment.py --seeds 10 --scenarios A,B,C --ksg   # ~250 s on 4 CPU cores
```

Needs `numpy`, `scipy`, `scikit-learn` and CPU `torch`. Results land in `results/`:
`summary.md` (tables, paired t-tests, per-block diagnostics), `runs.json` (per-seed raw
numbers) and `run_log.txt`.

## Scenarios

| | setting | purpose |
|---|---|---|
| A | 2x2 spatial blocks, self-driven vs neighbourhood-driven, equal function complexity | the regime the idea assumes; the gate should work here or the idea is dead |
| B | one block carries the *most* neighbourhood information inside a high-frequency function no expert can fit | separates population CMI from realizable gain |
| C | 32 features, regime driven by feature directions instead of location, windows found in feature space | the setting standard graph benchmarks live in |

Scenarios A and B are each run twice, with and without the coordinates handed to the
experts, which tests whether a single model can learn the gating by itself.

## Gates

`gate-cmi` is the idea. `gate-cmi-true` uses the analytic population CMI and isolates
estimator error from the concept. `gate-conf` is the regression analogue of Mowst's
confidence gate. `gate-risk` is the information-free competitor: a local mean of the
out-of-sample risk difference. `oracle-block` knows the true generating regime and is the
honest ceiling; `oracle-node` picks per node on test labels and is inflated by noise.

Findings are written up in the report `docs/idea-97-moe-mlp-gnn.md` in the project store.
In short: the gate reaches the regime-oracle ceiling in scenario A, population CMI is a
*worse* gating signal than the capacity-limited estimate in scenario B, and the estimator
collapses in scenario C (Spearman with the realized per-node gap falls from +0.35 to +0.02).
