# Idea 50: active learning for graph-local response recovery

Non-spatial stochastic block model. Locality is a 2-hop graph window. The recovery model is a local linear head. Label budget is 5% of nodes.

```bash
python3 active_response_recovery.py --seeds 10 --scenarios hetero,homo
python3 diagnostic_leverage.py
```

`results/summary.md` is the required comparison: random, uncertainty, feature diversity, slope-aopt, and an oracle that sees the true community and true noise. `diagnostic_leverage.py` checks whether the slope-variance score is doing more than leverage and window coverage.
