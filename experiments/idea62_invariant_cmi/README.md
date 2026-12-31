# Idea 62: invariant local CMI ranking

Non-spatial check of whether a neural or rank-invariant estimator keeps the ranking of local conditional mutual information under strictly monotone transforms and residual misspecification, relative to the current linear-residual plus KSG estimator.

```bash
python3 invariant_cmi_experiment.py --seeds 8 --communities 24 --local-n 80
```

Results are written to `results/summary.md` and `results/runs.json`.
