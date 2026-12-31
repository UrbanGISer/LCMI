# Idea 41 graph residual results

seeds: 8
seconds: 12.9

## complement lambda=0.0
- baseline_mse: 0.195 ± 0.023
- residual_mse: 0.195 ± 0.024
- local_residual_mse: 0.209 ± 0.025
- scratch_linear_mse: 0.201 ± 0.024
- scratch_mlp_mse: 0.226 ± 0.035
- residual_mlp_mse: 0.199 ± 0.030
- mlp_baseline_mse: 0.209 ± 0.027
- mlp_baseline_residual_mse: 0.210 ± 0.027
- leftover_cmi: 0.002 ± 0.002
- local_cmi: 0.056 ± 0.016
- mlp_baseline_leftover_cmi: 0.003 ± 0.002
- local_windows: 61.000 ± 4.504
- test_gain: -0.001 ± 0.002
- shapley_graph: 0.104 ± 0.054
- marginal_graph: -0.006 ± 0.003
- mean_degree: 16.400 ± 0.410
- cmi_above_null_rate: 0.000
- residual_minus_baseline: diff 0.0008, t 0.94, p 0.3769
- residual_minus_scratch_linear: diff -0.0050, t -3.92, p 0.0057
- residual_mlp_minus_scratch_mlp: diff -0.0264, t -3.23, p 0.0145
- residual_mlp_minus_scratch_linear: diff -0.0012, t -0.37, p 0.7258
- local_minus_global_residual: diff 0.0133, t 3.01, p 0.0197
- mlp_baseline_residual_minus_mlp_baseline: diff 0.0011, t 1.46, p 0.1885
- residual_minus_scratch_mlp: diff -0.0302, t -3.50, p 0.0100

## complement lambda=0.8
- baseline_mse: 0.226 ± 0.031
- residual_mse: 0.210 ± 0.028
- local_residual_mse: 0.222 ± 0.032
- scratch_linear_mse: 0.213 ± 0.025
- scratch_mlp_mse: 0.244 ± 0.035
- residual_mlp_mse: 0.216 ± 0.031
- mlp_baseline_mse: 0.243 ± 0.026
- mlp_baseline_residual_mse: 0.231 ± 0.027
- leftover_cmi: 0.068 ± 0.028
- local_cmi: 0.084 ± 0.013
- mlp_baseline_leftover_cmi: 0.056 ± 0.030
- local_windows: 61.000 ± 4.504
- test_gain: 0.016 ± 0.010
- shapley_graph: 0.126 ± 0.064
- marginal_graph: 0.017 ± 0.010
- mean_degree: 16.400 ± 0.410
- cmi_above_null_rate: 1.000
- residual_minus_baseline: diff -0.0159, t -4.42, p 0.0031
- residual_minus_scratch_linear: diff -0.0027, t -1.93, p 0.0945
- residual_mlp_minus_scratch_mlp: diff -0.0285, t -2.56, p 0.0376
- residual_mlp_minus_scratch_linear: diff 0.0028, t 1.07, p 0.3193
- local_minus_global_residual: diff 0.0116, t 2.29, p 0.0560
- mlp_baseline_residual_minus_mlp_baseline: diff -0.0125, t -2.78, p 0.0273
- residual_minus_scratch_mlp: diff -0.0339, t -3.28, p 0.0134

## complement lambda=1.6
- baseline_mse: 0.331 ± 0.048
- residual_mse: 0.249 ± 0.034
- local_residual_mse: 0.281 ± 0.040
- scratch_linear_mse: 0.247 ± 0.028
- scratch_mlp_mse: 0.282 ± 0.032
- residual_mlp_mse: 0.252 ± 0.036
- mlp_baseline_mse: 0.365 ± 0.030
- mlp_baseline_residual_mse: 0.280 ± 0.027
- leftover_cmi: 0.194 ± 0.061
- local_cmi: 0.160 ± 0.026
- mlp_baseline_leftover_cmi: 0.170 ± 0.065
- local_windows: 61.000 ± 4.504
- test_gain: 0.082 ± 0.027
- shapley_graph: 0.178 ± 0.071
- marginal_graph: 0.077 ± 0.027
- mean_degree: 16.400 ± 0.410
- cmi_above_null_rate: 1.000
- residual_minus_baseline: diff -0.0820, t -8.52, p 0.0001
- residual_minus_scratch_linear: diff 0.0017, t 0.71, p 0.5017
- residual_mlp_minus_scratch_mlp: diff -0.0300, t -3.29, p 0.0133
- residual_mlp_minus_scratch_linear: diff 0.0048, t 1.35, p 0.2200
- local_minus_global_residual: diff 0.0321, t 5.11, p 0.0014
- mlp_baseline_residual_minus_mlp_baseline: diff -0.0847, t -8.62, p 0.0001
- residual_minus_scratch_mlp: diff -0.0331, t -3.63, p 0.0084

## identification
- leftover CMI AUROC: 1.000
- local CMI AUROC: 0.938
- Shapley AUROC: 0.695
- val gain AUROC: 1.000
- Spearman leftover CMI vs test gain: 0.914
- null gate accuracy: 1.000
- gated MSE: 0.218 ± 0.036

## shuffled lambda=1.6
- baseline_mse: 0.331 ± 0.048
- residual_mse: 0.334 ± 0.048
- leftover_cmi: 0.011 ± 0.013
- test_gain: -0.003 ± 0.004

## redundant
- baseline_mse: 0.139 ± 0.016
- residual_mse: 0.138 ± 0.016
- scratch_linear_mse: 0.142 ± 0.015
- leftover_cmi: 0.008 ± 0.006
- shapley_graph: 0.259 ± 0.070
- marginal_graph: 0.000 ± 0.001
- v_graph: 0.517 ± 0.140
- test_gain: 0.001 ± 0.001
