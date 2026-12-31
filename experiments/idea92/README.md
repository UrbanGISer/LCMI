# Idea #92 — Learning from Uncertain Statistical Teachers on Graphs

Falsification experiment for the proposal of turning LCMI from a standalone
statistical estimator into an uncertainty-weighted supervision signal for a GNN.

## Files

| file | what it does |
|---|---|
| `teacher_sim.py` | main experiment: DGP, LCMI-style local-WLS teacher, varying-coefficient GNN student, 7 arms |
| `analyze.py` | aggregates `results.json` into means, standard errors and paired contrasts |
| `error_structure.py` | measures the teacher's error structure (Moran's I, rank correlation of reported sd with realised error) |
| `whitened.py` | adds the GLS arm that whitens by the teacher's full error covariance |
| `lambda_sweep.py` | checks the conclusion is not an artefact of the teacher-loss weight |

## Reproduce

```bash
pip install numpy scipy torch
python teacher_sim.py --seeds 8 --out results.json   # ~5 min, CPU
python analyze.py --inp results.json
python error_structure.py --seeds 5
python whitened.py --seeds 6
python lambda_sweep.py --seeds 5
```

## Headline result

Supervising the GNN with the noisy teacher beats outcome-only training in every
cell (14-24% lower coefficient RMSE). But weighting that supervision by the
teacher's estimated precision never helps: inverse-variance weighting is worse
than unweighted supervision in 5 of 6 cells, GLS whitening by the teacher's full
error covariance is also worse, and even an oracle weighting that knows the true
bias and variance recovers at most 7% of the gap to a perfect teacher.

The cause is measured in `error_structure.py`: the teacher's error is
bias-dominated (bias^2 is 72-84% of its MSE) and its reported standard error has
Spearman correlation of only ~0.12 with its realised error.

See `/cursor/stores/self/docs/idea-92-uncertain-teachers.md` for the full writeup.
