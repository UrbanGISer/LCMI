# Idea 77: automated selection of local specifications

Non-spatial test of whether a specification selector trained on simulated local-slope error recovers the true local relationship more reliably than a fixed linear head and than selection by held-out prediction error.

```bash
python3 automated_selection_experiment.py --seeds 8 --meta-per-regime 4 --communities 12 --per-community 48
```

The graph is a stochastic block model. There are no coordinates. Each local linear head is a ridge fit on a graph neighborhood. Results are written to `results/summary.md` and `results/runs.json`.
