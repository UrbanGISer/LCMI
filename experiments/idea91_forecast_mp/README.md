# Idea 91 — Forecasting Message Passing

CPU experiment for AI4G idea #91. It tests whether a learned jump

`H_{t+k} = F(H_t, Z_k, k)` with multi-scale summaries `Z_k`

can replace long-range message passing at a matched sparse-matvec budget.

```bash
cd experiments/idea91_forecast_mp
python3 forecast_mp_experiment.py --seeds 8
```

About 45 seconds on CPU. Writes `results/summary.md` and `results/runs.json`.

Dependencies: numpy, scipy, torch (CPU).
