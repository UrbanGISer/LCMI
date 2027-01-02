# Idea 25 retest: local effects from coarse observations

Non-spatial retest of whether graph-local linear heads extend ecological
regression or Learning from Aggregate Observations.

```bash
python3 retest_experiment.py
```

Fixed seeds: 2501–2508. Observations are fine covariates, the graph, and bag
means of `y`. Fine `y` is used only by the fine-label local head.
