# Idea #92 follow-up: bias-corrected teacher supervision

Non-spatial test of whether a bias-corrected local linear-head teacher can
beat unweighted distillation. Inverse-variance weighting is not reused.

The graph is a stochastic block model with no coordinates. The teacher is a
leave-one-out neighborhood ridge. The student is a varying-coefficient GNN.

## Reproduce

```bash
pip install numpy scipy torch
python bias_correction_experiment.py --seeds 8 --out results/runs.json
python analyze.py --inp results/runs.json --out results/summary.txt
```

CPU only. The full grid is a few minutes.

## Headline result

Unweighted teacher supervision still lowers coefficient RMSE. No tested bias
correction beats it reliably. Undersmoothing helps only at 25% labels and
ties unweighted distillation at 40% labels. Neighborhood residual debiasing
worsens the teacher itself. Sign, rank, and residual distillation lose.

See `/cursor/stores/self/docs/idea-92-bias-correction.md`.
