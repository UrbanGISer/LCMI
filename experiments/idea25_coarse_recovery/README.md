# Idea 25: coarse recovery of local effects

Non-spatial test of when community-level local linear heads can be recovered
from bag-mean outcomes, fine covariates, and the graph.

```bash
python3 coarse_recovery_experiment.py --seeds 8
```

The recoverable regime gives each graph community four aligned coarse bags.
The unrecoverable regime gives each community one coarse bag, so the local
design is rank-deficient. Baselines are coarse regression and a local head
that sees fine labels.
