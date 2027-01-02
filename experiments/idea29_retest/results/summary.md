# Idea 29 retest summary

CPU seconds: 101.4

## setting=compromise

mean degree 12.65, window purity 0.926
fixed_k [3, 0, 2, 2, 2, 0, 2, 4], validation_stop_k [0, 0, 0, 0, 2, 0, 0, 0]
no-skip hop test MSE: h0 0.589, h1 0.499, h2 0.356, h3 0.336, h4 0.313
skip hop test MSE: h0 0.589, h1 0.446, h2 0.322, h3 0.289, h4 0.277
kind self hop MSE: 0.725, 2.387, 1.807, 2.323, 2.285
kind near hop MSE: 0.395, 0.205, 0.129, 0.097, 0.083
kind far hop MSE: 0.611, 0.318, 0.171, 0.118, 0.098

| method | test MSE | mean depth |
|---|---:|---:|
| fixed_depth | 0.360 ± 0.141 | 1.88 ± 1.36 |
| validation_stop | 0.573 ± 0.316 | 0.25 ± 0.71 |
| residual_threshold | 0.428 ± 0.189 | 1.54 ± 0.94 |
| residual_improve | 0.313 ± 0.093 | 1.65 ± 0.27 |
| leftover_cmi | 0.309 ± 0.106 | 1.37 ± 0.59 |
| later_cmi | 0.317 ± 0.122 | 1.35 ± 0.76 |
| state_diagnostics | 0.420 ± 0.156 | 1.26 ± 0.58 |
| full_diagnostic | 0.332 ± 0.113 | 1.92 ± 0.56 |
| oracle | 0.107 ± 0.050 | 2.08 ± 0.14 |
| fixed_depth_skip | 0.277 ± 0.098 | 4.00 ± 0.00 |
| validation_stop_skip | 0.366 ± 0.167 | 2.50 ± 2.07 |
| residual_threshold_skip | 0.309 ± 0.106 | 2.77 ± 0.73 |
| residual_improve_skip | 0.328 ± 0.093 | 1.76 ± 0.49 |
| leftover_cmi_skip | 0.297 ± 0.080 | 2.40 ± 0.88 |
| full_diagnostic_skip | 0.300 ± 0.098 | 2.48 ± 0.47 |
| skip_all_hops | 0.277 ± 0.098 | 4.00 ± 0.00 |
| oracle_skip | 0.158 ± 0.063 | 1.92 ± 0.11 |
| fixed_moments | 0.527 ± 0.149 | 1.88 ± 1.73 |
| joint_diagnostic | 0.367 ± 0.137 | 1.22 ± 0.71 |
| joint_oracle | 0.075 ± 0.039 | nan ± 0.00 |

- full_diagnostic_minus_fixed_depth: diff -0.028, t = -1.13, p = 0.296
- full_diagnostic_minus_validation_stop: diff -0.241, t = -2.89, p = 0.023
- full_diagnostic_minus_residual_threshold: diff -0.096, t = -2.82, p = 0.026
- full_diagnostic_minus_residual_improve: diff +0.019, t = 0.88, p = 0.407
- leftover_cmi_minus_fixed_depth: diff -0.051, t = -1.07, p = 0.319
- leftover_cmi_minus_residual_threshold: diff -0.118, t = -2.08, p = 0.076
- later_cmi_minus_fixed_depth: diff -0.043, t = -1.09, p = 0.311
- oracle_minus_fixed_depth: diff -0.253, t = -7.31, p = 0.000
- full_diagnostic_skip_minus_fixed_depth_skip: diff +0.023, t = 2.01, p = 0.084
- full_diagnostic_skip_minus_validation_stop_skip: diff -0.067, t = -1.05, p = 0.331
- full_diagnostic_skip_minus_residual_threshold_skip: diff -0.009, t = -0.99, p = 0.356
- leftover_cmi_skip_minus_skip_all_hops: diff +0.020, t = 1.37, p = 0.213
- skip_all_hops_minus_fixed_depth: diff -0.083, t = -1.74, p = 0.126
- skip_all_hops_minus_oracle_skip: diff +0.119, t = 6.88, p = 0.000
- joint_diagnostic_minus_fixed_depth: diff +0.006, t = 0.13, p = 0.901
- joint_diagnostic_minus_fixed_moments: diff -0.160, t = -4.97, p = 0.002
- joint_diagnostic_minus_validation_stop: diff -0.206, t = -2.61, p = 0.035
- joint_diagnostic_minus_residual_threshold: diff -0.061, t = -1.15, p = 0.287
- fixed_moments_minus_fixed_depth: diff +0.166, t = 4.39, p = 0.003
- joint_oracle_minus_fixed_moments: diff -0.452, t = -10.11, p = 0.000

rank AUROC: leftover_hop1 0.569, leftover_later 0.640, uncertainty_later 0.524, delta_later 0.552, neigh_later 0.578, cond_later 0.510, skip_leftover_later 0.581, moment_cmi_var 0.566
oracle mean depth: self 1.01, near 2.19, far 2.27
hop0 leftover CMI: self 0.210, near 0.406, far 0.406
hop0 later CMI: self 0.301, near 0.677, far 0.716
hop0 uncertainty: self 1.180, near 1.029, far 1.092
hop0 moment CMI: self 0.329, near 0.427, far 0.418

## setting=moments

mean degree 12.65, window purity 0.919
fixed_k [2, 4, 2, 3, 1, 0, 0, 1], validation_stop_k [2, 4, 2, 3, 1, 0, 0, 1]
no-skip hop test MSE: h0 2.600, h1 1.696, h2 2.023, h3 1.867, h4 1.911
skip hop test MSE: h0 2.600, h1 1.651, h2 1.517, h3 1.351, h4 1.317
kind self hop MSE: 0.885, 2.725, 1.849, 2.423, 2.310
kind mean hop MSE: 0.838, 0.529, 0.352, 0.214, 0.151
kind var hop MSE: 5.438, 2.536, 3.278, 2.888, 2.967

| method | test MSE | mean depth |
|---|---:|---:|
| fixed_depth | 1.555 ± 0.859 | 1.62 ± 1.41 |
| validation_stop | 1.555 ± 0.859 | 1.62 ± 1.41 |
| residual_threshold | 1.443 ± 0.735 | 1.48 ± 0.98 |
| residual_improve | 1.510 ± 1.134 | 1.22 ± 0.29 |
| leftover_cmi | 1.802 ± 1.616 | 1.51 ± 1.01 |
| later_cmi | 1.940 ± 1.788 | 1.79 ± 1.04 |
| state_diagnostics | 1.883 ± 1.768 | 0.91 ± 0.45 |
| full_diagnostic | 1.841 ± 1.899 | 1.60 ± 0.56 |
| oracle | 0.534 ± 0.414 | 1.82 ± 0.09 |
| fixed_depth_skip | 1.335 ± 1.005 | 3.25 ± 1.16 |
| validation_stop_skip | 1.453 ± 1.122 | 2.50 ± 1.69 |
| residual_threshold_skip | 1.335 ± 0.972 | 2.30 ± 0.77 |
| residual_improve_skip | 1.552 ± 1.165 | 1.29 ± 0.43 |
| leftover_cmi_skip | 1.414 ± 1.006 | 2.29 ± 0.81 |
| full_diagnostic_skip | 1.374 ± 0.986 | 2.28 ± 0.42 |
| skip_all_hops | 1.317 ± 1.012 | 4.00 ± 0.00 |
| oracle_skip | 0.621 ± 0.483 | 1.87 ± 0.11 |
| fixed_moments | 1.111 ± 0.335 | 1.50 ± 1.77 |
| joint_diagnostic | 0.920 ± 0.199 | 0.74 ± 0.75 |
| joint_oracle | 0.119 ± 0.062 | nan ± 0.00 |

- full_diagnostic_minus_fixed_depth: diff +0.287, t = 0.67, p = 0.526
- full_diagnostic_minus_validation_stop: diff +0.287, t = 0.67, p = 0.526
- full_diagnostic_minus_residual_threshold: diff +0.398, t = 0.86, p = 0.421
- full_diagnostic_minus_residual_improve: diff +0.331, t = 0.80, p = 0.447
- leftover_cmi_minus_fixed_depth: diff +0.248, t = 0.77, p = 0.465
- leftover_cmi_minus_residual_threshold: diff +0.359, t = 1.00, p = 0.350
- later_cmi_minus_fixed_depth: diff +0.385, t = 1.01, p = 0.348
- oracle_minus_fixed_depth: diff -1.020, t = -5.99, p = 0.001
- full_diagnostic_skip_minus_fixed_depth_skip: diff +0.039, t = 1.04, p = 0.332
- full_diagnostic_skip_minus_validation_stop_skip: diff -0.080, t = -0.89, p = 0.402
- full_diagnostic_skip_minus_residual_threshold_skip: diff +0.038, t = 1.42, p = 0.199
- leftover_cmi_skip_minus_skip_all_hops: diff +0.098, t = 2.92, p = 0.022
- skip_all_hops_minus_fixed_depth: diff -0.238, t = -1.51, p = 0.174
- skip_all_hops_minus_oracle_skip: diff +0.696, t = 3.64, p = 0.008
- joint_diagnostic_minus_fixed_depth: diff -0.635, t = -2.30, p = 0.055
- joint_diagnostic_minus_fixed_moments: diff -0.192, t = -1.90, p = 0.100
- joint_diagnostic_minus_validation_stop: diff -0.635, t = -2.30, p = 0.055
- joint_diagnostic_minus_residual_threshold: diff -0.524, t = -2.32, p = 0.053
- fixed_moments_minus_fixed_depth: diff -0.443, t = -1.67, p = 0.138
- joint_oracle_minus_fixed_moments: diff -0.992, t = -8.82, p = 0.000

rank AUROC: leftover_hop1 0.543, leftover_later 0.550, uncertainty_later 0.540, delta_later 0.504, neigh_later 0.526, cond_later 0.538, skip_leftover_later 0.543, moment_cmi_var 0.753
oracle mean depth: self 1.06, mean 2.31, var 1.84
hop0 leftover CMI: self 0.270, mean 0.352, var 0.324
hop0 later CMI: self 0.393, mean 0.545, var 0.394
hop0 uncertainty: self 1.629, mean 1.695, var 2.276
hop0 moment CMI: self 0.551, mean 0.648, var 0.931

## setting=random

mean degree 12.58, window purity 0.338
fixed_k [2, 0, 0, 2, 3, 4, 2, 4], validation_stop_k [2, 0, 0, 0, 3, 2, 2, 0]
no-skip hop test MSE: h0 1.097, h1 1.277, h2 1.101, h3 1.149, h4 1.119
skip hop test MSE: h0 1.097, h1 1.170, h2 1.193, h3 1.204, h4 1.214
kind self hop MSE: 1.558, 2.656, 2.322, 2.595, 2.584
kind near hop MSE: 0.856, 0.595, 0.454, 0.365, 0.325
kind far hop MSE: 0.965, 0.518, 0.435, 0.347, 0.310

| method | test MSE | mean depth |
|---|---:|---:|
| fixed_depth | 1.064 ± 0.367 | 2.12 ± 1.55 |
| validation_stop | 1.024 ± 0.364 | 1.12 ± 1.25 |
| residual_threshold | 1.069 ± 0.359 | 1.69 ± 1.07 |
| residual_improve | 1.131 ± 0.347 | 0.99 ± 0.29 |
| leftover_cmi | 1.145 ± 0.400 | 1.90 ± 1.01 |
| later_cmi | 1.142 ± 0.395 | 1.98 ± 1.16 |
| state_diagnostics | 1.074 ± 0.363 | 1.27 ± 0.57 |
| full_diagnostic | 1.106 ± 0.388 | 2.11 ± 0.57 |
| oracle | 0.529 ± 0.211 | 1.69 ± 0.10 |
| fixed_depth_skip | 1.120 ± 0.350 | 1.50 ± 1.51 |
| validation_stop_skip | 1.105 ± 0.358 | 0.75 ± 0.89 |
| residual_threshold_skip | 1.130 ± 0.354 | 1.72 ± 0.99 |
| residual_improve_skip | 1.124 ± 0.352 | 0.91 ± 0.40 |
| leftover_cmi_skip | 1.159 ± 0.354 | 1.52 ± 0.85 |
| full_diagnostic_skip | 1.158 ± 0.355 | 1.68 ± 0.38 |
| skip_all_hops | 1.214 ± 0.341 | 4.00 ± 0.00 |
| oracle_skip | 0.685 ± 0.230 | 1.51 ± 0.12 |
| fixed_moments | 1.452 ± 0.390 | 1.88 ± 1.13 |
| joint_diagnostic | 1.187 ± 0.409 | 1.26 ± 0.81 |
| joint_oracle | 0.397 ± 0.180 | nan ± 0.00 |

- full_diagnostic_minus_fixed_depth: diff +0.042, t = 1.36, p = 0.215
- full_diagnostic_minus_validation_stop: diff +0.082, t = 2.94, p = 0.022
- full_diagnostic_minus_residual_threshold: diff +0.037, t = 1.19, p = 0.272
- full_diagnostic_minus_residual_improve: diff -0.025, t = -0.66, p = 0.532
- leftover_cmi_minus_fixed_depth: diff +0.080, t = 2.15, p = 0.069
- leftover_cmi_minus_residual_threshold: diff +0.076, t = 1.82, p = 0.112
- later_cmi_minus_fixed_depth: diff +0.078, t = 1.63, p = 0.146
- oracle_minus_fixed_depth: diff -0.536, t = -9.04, p = 0.000
- full_diagnostic_skip_minus_fixed_depth_skip: diff +0.039, t = 1.15, p = 0.288
- full_diagnostic_skip_minus_validation_stop_skip: diff +0.053, t = 1.60, p = 0.154
- full_diagnostic_skip_minus_residual_threshold_skip: diff +0.028, t = 3.19, p = 0.015
- leftover_cmi_skip_minus_skip_all_hops: diff -0.055, t = -2.05, p = 0.080
- skip_all_hops_minus_fixed_depth: diff +0.149, t = 3.09, p = 0.018
- skip_all_hops_minus_oracle_skip: diff +0.529, t = 12.30, p = 0.000
- joint_diagnostic_minus_fixed_depth: diff +0.122, t = 3.09, p = 0.017
- joint_diagnostic_minus_fixed_moments: diff -0.266, t = -3.82, p = 0.007
- joint_diagnostic_minus_validation_stop: diff +0.163, t = 5.39, p = 0.001
- joint_diagnostic_minus_residual_threshold: diff +0.118, t = 2.61, p = 0.035
- fixed_moments_minus_fixed_depth: diff +0.388, t = 7.21, p = 0.000
- joint_oracle_minus_fixed_moments: diff -1.055, t = -11.54, p = 0.000

rank AUROC: leftover_hop1 0.503, leftover_later 0.524, uncertainty_later 0.502, delta_later 0.554, neigh_later 0.557, cond_later 0.507, skip_leftover_later 0.515, moment_cmi_var 0.509
oracle mean depth: self 1.01, near 2.02, far 2.04
hop0 leftover CMI: self 0.219, near 0.223, far 0.221
hop0 later CMI: self 0.273, near 0.276, far 0.275
hop0 uncertainty: self 1.236, near 1.250, far 1.226
hop0 moment CMI: self 0.299, near 0.297, far 0.297

