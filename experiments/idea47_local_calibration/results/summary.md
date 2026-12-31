# Idea 47 local calibration experiment

seeds=8, n=2000, attribute kNN k=40, CPU 25.9 s. No coordinates.

## local_slope

AUC mean residual CMI 0.655 ± 0.114; AUC local residual MSE 0.941 ± 0.015; mean-gate fire bad/good 0.690 ± 0.105 / 0.508 ± 0.087.

| method | MSE | CRPS | coverage | cond. coverage gap | bad coverage |
|---|---:|---:|---:|---:|---:|
| uncorrected | 1.431 ± 0.138 | 0.617 ± 0.023 | 0.926 ± 0.008 | 0.207 ± 0.018 | 0.581 ± 0.036 |
| ordinary | 1.431 ± 0.137 | 0.616 ± 0.023 | 0.924 ± 0.008 | 0.208 ± 0.022 | 0.577 ± 0.044 |
| global_residual | 1.456 ± 0.158 | 0.613 ± 0.033 | 0.924 ± 0.009 | 0.217 ± 0.019 | 0.563 ± 0.037 |
| global_interaction | 0.988 ± 0.115 | 0.535 ± 0.027 | 0.910 ± 0.015 | 0.149 ± 0.033 | 0.662 ± 0.061 |
| always_local | 0.950 ± 0.086 | 0.499 ± 0.021 | 0.842 ± 0.020 | 0.096 ± 0.040 | 0.747 ± 0.079 |
| cmi_gate | 1.011 ± 0.084 | 0.531 ± 0.018 | 0.871 ± 0.021 | 0.093 ± 0.037 | 0.731 ± 0.068 |
| mse_gate | 0.976 ± 0.091 | 0.532 ± 0.024 | 0.912 ± 0.021 | 0.100 ± 0.042 | 0.747 ± 0.079 |
| local_scale | 1.431 ± 0.137 | 0.582 ± 0.022 | 0.861 ± 0.018 | 0.118 ± 0.025 | 0.676 ± 0.048 |

| conformal | coverage | cond. coverage gap | bad coverage | width |
|---|---:|---:|---:|---:|
| ordinary_conformal | 0.904 ± 0.015 | 0.233 ± 0.020 | 0.517 ± 0.043 | 3.420 ± 0.275 |
| local_conformal | 0.899 ± 0.018 | 0.100 ± 0.026 | 0.733 ± 0.055 | 3.193 ± 0.142 |
| cmi_conformal | 0.917 ± 0.014 | 0.115 ± 0.024 | 0.725 ± 0.051 | 3.505 ± 0.201 |

- mse:cmi_gate-uncorrected: diff -0.420, t=-10.25
- mse:cmi_gate-ordinary: diff -0.420, t=-10.25
- mse:cmi_gate-always_local: diff +0.062, t=3.85
- mse:cmi_gate-global_residual: diff -0.444, t=-9.84
- mse:cmi_gate-global_interaction: diff +0.023, t=0.80
- mse:cmi_gate-mse_gate: diff +0.035, t=2.31
- crps:cmi_gate-uncorrected: diff -0.086, t=-18.23
- crps:cmi_gate-ordinary: diff -0.086, t=-16.74
- crps:cmi_gate-always_local: diff +0.032, t=8.84
- crps:cmi_gate-global_residual: diff -0.082, t=-9.72
- crps:cmi_gate-global_interaction: diff -0.004, t=-0.66
- crps:cmi_gate-mse_gate: diff -0.002, t=-0.46
- conditional_coverage_gap:cmi_gate-uncorrected: diff -0.115, t=-9.92
- conditional_coverage_gap:cmi_gate-ordinary: diff -0.116, t=-15.95
- conditional_coverage_gap:cmi_gate-always_local: diff -0.004, t=-0.50
- conditional_coverage_gap:cmi_gate-global_residual: diff -0.124, t=-13.43
- conditional_coverage_gap:cmi_gate-global_interaction: diff -0.056, t=-5.25
- conditional_coverage_gap:cmi_gate-mse_gate: diff -0.007, t=-0.88

## null

AUC mean residual CMI 0.508 ± 0.088; AUC local residual MSE 0.539 ± 0.118; mean-gate fire bad/good 0.046 ± 0.043 / 0.050 ± 0.014.

| method | MSE | CRPS | coverage | cond. coverage gap | bad coverage |
|---|---:|---:|---:|---:|---:|
| uncorrected | 0.308 ± 0.017 | 0.313 ± 0.007 | 0.898 ± 0.020 | 0.020 ± 0.013 | 0.904 ± 0.034 |
| ordinary | 0.307 ± 0.016 | 0.312 ± 0.007 | 0.911 ± 0.019 | 0.024 ± 0.009 | 0.915 ± 0.032 |
| global_residual | 0.309 ± 0.017 | 0.314 ± 0.008 | 0.909 ± 0.020 | 0.021 ± 0.011 | 0.912 ± 0.027 |
| global_interaction | 0.311 ± 0.019 | 0.315 ± 0.009 | 0.907 ± 0.021 | 0.021 ± 0.012 | 0.911 ± 0.029 |
| always_local | 0.349 ± 0.017 | 0.335 ± 0.009 | 0.848 ± 0.015 | 0.046 ± 0.021 | 0.864 ± 0.032 |
| cmi_gate | 0.311 ± 0.018 | 0.315 ± 0.008 | 0.905 ± 0.017 | 0.021 ± 0.011 | 0.910 ± 0.033 |
| mse_gate | 0.311 ± 0.017 | 0.314 ± 0.007 | 0.911 ± 0.017 | 0.023 ± 0.007 | 0.915 ± 0.032 |
| local_scale | 0.307 ± 0.016 | 0.313 ± 0.007 | 0.901 ± 0.021 | 0.023 ± 0.010 | 0.912 ± 0.035 |

| conformal | coverage | cond. coverage gap | bad coverage | width |
|---|---:|---:|---:|---:|
| ordinary_conformal | 0.911 ± 0.018 | 0.025 ± 0.006 | 0.918 ± 0.028 | 1.853 ± 0.069 |
| local_conformal | 0.911 ± 0.020 | 0.027 ± 0.013 | 0.926 ± 0.035 | 1.916 ± 0.087 |
| cmi_conformal | 0.911 ± 0.018 | 0.024 ± 0.006 | 0.918 ± 0.028 | 1.858 ± 0.072 |

- mse:cmi_gate-uncorrected: diff +0.003, t=6.15
- mse:cmi_gate-ordinary: diff +0.004, t=5.45
- mse:cmi_gate-always_local: diff -0.038, t=-9.70
- mse:cmi_gate-global_residual: diff +0.002, t=2.57
- mse:cmi_gate-global_interaction: diff +0.000, t=0.09
- mse:cmi_gate-mse_gate: diff +0.001, t=0.54
- crps:cmi_gate-uncorrected: diff +0.002, t=9.59
- crps:cmi_gate-ordinary: diff +0.002, t=6.33
- crps:cmi_gate-always_local: diff -0.020, t=-9.65
- crps:cmi_gate-global_residual: diff +0.001, t=2.81
- crps:cmi_gate-global_interaction: diff +0.000, t=0.05
- crps:cmi_gate-mse_gate: diff +0.001, t=1.76
- conditional_coverage_gap:cmi_gate-uncorrected: diff +0.001, t=0.27
- conditional_coverage_gap:cmi_gate-ordinary: diff -0.003, t=-1.60
- conditional_coverage_gap:cmi_gate-always_local: diff -0.025, t=-3.47
- conditional_coverage_gap:cmi_gate-global_residual: diff -0.001, t=-0.19
- conditional_coverage_gap:cmi_gate-global_interaction: diff -0.000, t=-0.09
- conditional_coverage_gap:cmi_gate-mse_gate: diff -0.002, t=-1.03

## local_scale

AUC mean residual CMI 0.512 ± 0.104; AUC local residual MSE 0.961 ± 0.013; mean-gate fire bad/good 0.055 ± 0.066 / 0.067 ± 0.022.

| method | MSE | CRPS | coverage | cond. coverage gap | bad coverage |
|---|---:|---:|---:|---:|---:|
| uncorrected | 0.532 ± 0.056 | 0.386 ± 0.016 | 0.917 ± 0.013 | 0.187 ± 0.034 | 0.606 ± 0.066 |
| ordinary | 0.532 ± 0.056 | 0.387 ± 0.015 | 0.921 ± 0.015 | 0.181 ± 0.033 | 0.620 ± 0.065 |
| global_residual | 0.538 ± 0.058 | 0.389 ± 0.016 | 0.920 ± 0.014 | 0.178 ± 0.032 | 0.624 ± 0.063 |
| global_interaction | 0.542 ± 0.061 | 0.391 ± 0.018 | 0.918 ± 0.016 | 0.184 ± 0.034 | 0.613 ± 0.068 |
| always_local | 0.613 ± 0.055 | 0.407 ± 0.016 | 0.842 ± 0.017 | 0.122 ± 0.031 | 0.681 ± 0.058 |
| cmi_gate | 0.540 ± 0.057 | 0.389 ± 0.015 | 0.911 ± 0.018 | 0.159 ± 0.031 | 0.646 ± 0.066 |
| mse_gate | 0.553 ± 0.061 | 0.390 ± 0.016 | 0.928 ± 0.014 | 0.161 ± 0.031 | 0.661 ± 0.063 |
| local_scale | 0.532 ± 0.056 | 0.376 ± 0.014 | 0.897 ± 0.023 | 0.080 ± 0.019 | 0.765 ± 0.050 |

| conformal | coverage | cond. coverage gap | bad coverage | width |
|---|---:|---:|---:|---:|
| ordinary_conformal | 0.908 ± 0.018 | 0.189 ± 0.029 | 0.593 ± 0.057 | 2.219 ± 0.162 |
| local_conformal | 0.907 ± 0.019 | 0.068 ± 0.022 | 0.794 ± 0.050 | 2.269 ± 0.096 |
| cmi_conformal | 0.916 ± 0.020 | 0.151 ± 0.036 | 0.666 ± 0.072 | 2.329 ± 0.174 |

- mse:cmi_gate-uncorrected: diff +0.007, t=2.87
- mse:cmi_gate-ordinary: diff +0.007, t=2.99
- mse:cmi_gate-always_local: diff -0.073, t=-8.53
- mse:cmi_gate-global_residual: diff +0.002, t=0.89
- mse:cmi_gate-global_interaction: diff -0.003, t=-0.58
- mse:cmi_gate-mse_gate: diff -0.013, t=-2.29
- crps:cmi_gate-uncorrected: diff +0.003, t=2.53
- crps:cmi_gate-ordinary: diff +0.001, t=1.35
- crps:cmi_gate-always_local: diff -0.018, t=-5.54
- crps:cmi_gate-global_residual: diff -0.000, t=-0.48
- crps:cmi_gate-global_interaction: diff -0.002, t=-1.21
- crps:cmi_gate-mse_gate: diff -0.001, t=-1.23
- conditional_coverage_gap:cmi_gate-uncorrected: diff -0.027, t=-4.14
- conditional_coverage_gap:cmi_gate-ordinary: diff -0.022, t=-4.17
- conditional_coverage_gap:cmi_gate-always_local: diff +0.037, t=3.16
- conditional_coverage_gap:cmi_gate-global_residual: diff -0.019, t=-3.20
- conditional_coverage_gap:cmi_gate-global_interaction: diff -0.024, t=-3.65
- conditional_coverage_gap:cmi_gate-mse_gate: diff -0.001, t=-0.23

## oracle base, local_slope

AUC mean residual CMI 0.902 ± 0.021; AUC local residual MSE 0.951 ± 0.011.
CMI-gate MSE minus always-local MSE: -0.005, t=-0.66.
CMI-gate MSE minus ordinary MSE: -0.693, t=-14.38.

