# Idea 42: evaluation radius

Non-spatial stochastic block model. A local linear head is fit once on a fixed training set. Held-out MSE is then scored under random holdout, network-neighbor exclusion, h-block / fixed graph buffers, a global residual-range buffer, and a node-wise radius from local residual CMI. Scores are compared with a known population risk on independent graphs.

```bash
python3 eval_radius_experiment.py --seeds 8
```

CPU, a few minutes. Results land in `results/`.
