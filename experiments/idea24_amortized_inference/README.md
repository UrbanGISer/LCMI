# Idea 24: amortized local-effect inference

CPU falsification on a non-spatial stochastic block model.

```bash
python3 amortized_inference_experiment.py --seeds 8
```

The amortized model is trained on simulated graphs with known local slopes.
On a new graph it estimates local effects by one forward pass. The comparison
is a local linear head fit on the observed graph, and generic models trained
without the local-effect target.

Results are written to `results/`.
