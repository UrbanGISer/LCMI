# Idea 22 retest: local CMI estimators under distributional heterogeneity

Non-spatial comparison of local conditional mutual information estimators. Each window is one community with its own distribution and local sample size. There are no coordinates.

The panel includes the regimes from the first test, plus small Gaussian windows and nonlinear confounding. The candidate set includes residual plus KSG, Gaussian CMI, Gaussian-copula CMI, Frenzel-Pompe CMI, ridge residual plus KSG, spline residual plus KSG, and a cross-fitted neural conditional-density estimator.

```bash
python3 heterogeneous_cmi_retest.py
```

Results are written to `results/summary.md` and `results/runs.json`. Evaluation seeds are fixed at 2201–2212.
