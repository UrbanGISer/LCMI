# Idea 40: counterfactual simulatability

CPU experiment for whether a graph-local linear head, or local CMI, predicts the true response to `do(X := X + 1)`.

The graph is a stochastic block model with no coordinates. Three regimes use the same graph family: observed confounding, hidden confounding, and no confounding.

```bash
python3 counterfactual_experiment.py --seeds 8
```

Results are written to `results/summary.md` and `results/runs.json`.
