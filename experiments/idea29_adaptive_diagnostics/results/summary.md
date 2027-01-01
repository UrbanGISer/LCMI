# Idea 29 experiment summary

CPU seconds: 15.5

## align=patch

| method | test MSE | mean depth |
|---|---:|---:|
| fixed_depth | 0.953 ± 0.305 | 0.00 ± 0.00 |
| validation_stop | 0.953 ± 0.305 | 0.00 ± 0.00 |
| residual_threshold | 0.970 ± 0.280 | 0.23 ± 0.37 |
| residual_improve | 0.911 ± 0.281 | 0.72 ± 0.16 |
| leftover_cmi | 0.981 ± 0.286 | 0.57 ± 0.48 |
| state_diagnostics | 1.017 ± 0.268 | 0.45 ± 0.29 |
| full_diagnostic | 0.956 ± 0.255 | 0.30 ± 0.18 |
| oracle | 0.357 ± 0.088 | 1.63 ± 0.14 |

- full_minus_fixed_depth: diff +0.003, t = 0.08, p = 0.941
- full_minus_validation_stop: diff +0.003, t = 0.08, p = 0.941
- full_minus_residual_threshold: diff -0.013, t = -0.43, p = 0.679
- full_minus_residual_improve: diff +0.045, t = 1.11, p = 0.303
- full_minus_leftover_cmi: diff -0.025, t = -0.65, p = 0.535
- full_minus_state_diagnostics: diff -0.061, t = -1.70, p = 0.132
- cmi_minus_fixed: diff +0.028, t = 0.75, p = 0.478
- cmi_minus_residual: diff +0.011, t = 0.32, p = 0.756
- oracle_minus_fixed: diff -0.595, t = -6.09, p = 0.000

rank AUROC: leftover_cmi_auroc 0.567, uncertainty_auroc 0.504, delta_auroc 0.558, neigh_auroc 0.576, cond_auroc 0.493
hop0 uncertainty: clean 1.121, noisy 1.533, smooth 1.159
hop0 leftover CMI: clean 0.041, noisy 0.034, smooth 0.122
oracle mean depth: clean 0.80, noisy 1.26, smooth 2.23

## align=random

| method | test MSE | mean depth |
|---|---:|---:|
| fixed_depth | 1.791 ± 0.391 | 0.00 ± 0.00 |
| validation_stop | 1.791 ± 0.391 | 0.00 ± 0.00 |
| residual_threshold | 1.867 ± 0.437 | 0.59 ± 0.65 |
| residual_improve | 1.918 ± 0.409 | 0.28 ± 0.17 |
| leftover_cmi | 1.862 ± 0.450 | 0.18 ± 0.20 |
| state_diagnostics | 1.848 ± 0.449 | 0.55 ± 0.38 |
| full_diagnostic | 1.833 ± 0.439 | 0.24 ± 0.32 |
| oracle | 0.939 ± 0.317 | 1.42 ± 0.06 |

- full_minus_fixed_depth: diff +0.041, t = 1.46, p = 0.188
- full_minus_validation_stop: diff +0.041, t = 1.46, p = 0.188
- full_minus_residual_threshold: diff -0.034, t = -0.83, p = 0.435
- full_minus_residual_improve: diff -0.086, t = -1.41, p = 0.203
- full_minus_leftover_cmi: diff -0.029, t = -0.50, p = 0.630
- full_minus_state_diagnostics: diff -0.015, t = -0.43, p = 0.681
- cmi_minus_fixed: diff +0.070, t = 1.61, p = 0.151
- cmi_minus_residual: diff -0.005, t = -0.07, p = 0.945
- oracle_minus_fixed: diff -0.852, t = -12.06, p = 0.000

rank AUROC: leftover_cmi_auroc 0.498, uncertainty_auroc 0.496, delta_auroc 0.517, neigh_auroc 0.510, cond_auroc 0.512
hop0 uncertainty: clean 1.388, noisy 1.400, smooth 1.386
hop0 leftover CMI: clean 0.028, noisy 0.028, smooth 0.028
oracle mean depth: clean 1.10, noisy 1.24, smooth 1.91

