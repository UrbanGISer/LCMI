# Idea 23 retest

CPU falsification of four-task graph pretraining for local statistical dependency discovery.

Non-spatial stochastic block model. Fixed seeds 0-7. Compares dependence pretraining with training from scratch, masked-feature pretraining, and a direct local linear head.

```bash
python3 dependency_discovery_experiment.py --seeds 8 --source-graphs 4 --pre-epochs 80 --setting all --out results
```
