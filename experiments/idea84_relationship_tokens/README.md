# Idea 84: relationship tokens on non-spatial graphs

Tests whether a discrete dictionary of local linear-head relationships represents held-out graphs better than continuous features or a standard graph embedding, and whether the tokens transfer.

Graphs are stochastic block models or Erdos-Renyi graphs. There are no coordinates. Each local window is a graph neighborhood. The local relationship is a linear head after residualizing on a confounder.

```bash
python3 relationship_tokens_experiment.py --seeds 8 --out results
```

Requires numpy. Results are in `results/summary.md`.
