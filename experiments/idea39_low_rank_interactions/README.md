# Idea 39: low-rank local interactions

CPU experiment for the claim that a graph-local linear head with low-rank pairwise interactions beats a local main-effects head and a global interaction model, and that the fitted interactions are recovered.

The graph is a stochastic block model. There are no coordinates.

```bash
python3 low_rank_interactions.py --seeds 8
```

Results are written to `results/summary.md` and `results/runs.json`. The `k = 80` sensitivity check is in `results/sensitivity_k80.md`.
