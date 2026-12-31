# Idea 46: globally consistent local linear heads

Non-spatial stochastic block model. Each node fits a ridge linear head in a 16-node graph-hop window. A global consistency penalty is compared with independent local heads.

```bash
python3 global_local_experiment.py --seeds 8
```

Dependencies: numpy, scipy. Results are written to `results/`.
