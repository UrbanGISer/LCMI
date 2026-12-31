# Idea 40 counterfactual experiment

Seeds: 8. CPU seconds: 8.2.
Graph: stochastic block model, no coordinates.
Intervention: do(X := X + 1), holding confounders fixed.

## Observed confounding

Mean degree 27.27 ± 0.26. Window 28.3 ± 0.2. Community purity 0.985.
Local adjusted CMI 0.359 ± 0.026. Global adjusted CMI 0.004. Global unadjusted CMI 0.232.
True beta: 1.25, 0.35, -0.70, -1.15.
Mean local unadjusted slope: 2.14, 1.31, 0.31, -0.20.
Mean local adjusted slope: 1.17, 0.37, -0.67, -1.14.
Mean slope bias, unadjusted 0.954, adjusted -0.005.

| method | MAE vs true ΔY | sign accuracy | corr with true ΔY | MAE vs model CF |
|---|---:|---:|---:|---:|
| global_unadjusted | 1.115 ± 0.056 | 0.500 ± 0.000 | undefined | 0.706 ± 0.136 |
| global_adjusted | 0.863 ± 0.000 | 0.500 ± 0.000 | undefined | 0.335 ± 0.112 |
| local_head_unadjusted | 0.954 ± 0.023 | 0.739 ± 0.011 | 0.987 ± 0.006 | 0.951 ± 0.027 |
| local_head_adjusted | 0.148 ± 0.015 | 0.994 ± 0.004 | 0.979 ± 0.003 | 0.861 ± 0.052 |
| local_cmi_slope | 0.148 ± 0.015 | 0.994 ± 0.004 | 0.979 ± 0.003 | 0.861 ± 0.052 |
| local_cmi_unsigned | 0.923 ± 0.038 | 0.500 ± 0.000 | -0.120 ± 0.170 | 0.333 ± 0.027 |
| knn_wachter | 0.877 ± 0.010 | 0.496 ± 0.015 | 0.023 ± 0.040 | 0.000 ± 0.000 |
| lime | 0.861 ± 0.004 | 0.506 ± 0.011 | 0.037 ± 0.051 | 0.184 ± 0.012 |

Paired MAE differences, Observed confounding:

- local_head_adjusted_minus_global_adjusted: -0.715, t = -131.55
- local_head_adjusted_minus_global_unadjusted: -0.967, t = -46.58
- local_head_adjusted_minus_knn_wachter: -0.730, t = -140.00
- local_head_adjusted_minus_lime: -0.714, t = -125.71
- local_head_adjusted_minus_local_head_unadjusted: -0.806, t = -85.46
- local_cmi_slope_minus_local_head_adjusted: 0.000, t = 2.02
- local_head_unadjusted_minus_global_unadjusted: -0.161, t = -8.27

## Hidden confounding

Mean degree 27.29 ± 0.48. Window 28.3 ± 0.5. Community purity 0.985.
Local adjusted CMI 0.541 ± 0.041. Global adjusted CMI 0.189. Global unadjusted CMI 0.279.
True beta: 1.25, 0.35, -0.70, -1.15.
Mean local unadjusted slope: 2.29, 1.38, 0.32, -0.13.
Mean local adjusted slope: 2.20, 1.29, 0.27, -0.21.
Mean slope bias, unadjusted 1.030, adjusted 0.951.

| method | MAE vs true ΔY | sign accuracy | corr with true ΔY | MAE vs model CF |
|---|---:|---:|---:|---:|
| global_unadjusted | 1.172 ± 0.048 | 0.500 ± 0.000 | undefined | 0.376 ± 0.045 |
| global_adjusted | 1.115 ± 0.053 | 0.500 ± 0.000 | undefined | 0.314 ± 0.036 |
| local_head_unadjusted | 1.030 ± 0.043 | 0.711 ± 0.035 | 0.992 ± 0.002 | 0.888 ± 0.048 |
| local_head_adjusted | 0.951 ± 0.048 | 0.739 ± 0.015 | 0.990 ± 0.003 | 0.874 ± 0.042 |
| local_cmi_slope | 0.951 ± 0.048 | 0.739 ± 0.015 | 0.989 ± 0.003 | 0.874 ± 0.042 |
| local_cmi_unsigned | 0.654 ± 0.029 | 0.500 ± 0.000 | 0.945 ± 0.016 | 0.525 ± 0.038 |
| knn_wachter | 1.033 ± 0.040 | 0.496 ± 0.006 | 0.004 ± 0.037 | 0.000 ± 0.000 |
| lime | 1.016 ± 0.040 | 0.500 ± 0.002 | 0.025 ± 0.044 | 0.218 ± 0.025 |

Paired MAE differences, Hidden confounding:

- local_head_adjusted_minus_global_adjusted: -0.164, t = -8.29
- local_head_adjusted_minus_global_unadjusted: -0.221, t = -10.67
- local_head_adjusted_minus_knn_wachter: -0.082, t = -4.10
- local_head_adjusted_minus_lime: -0.065, t = -3.45
- local_head_adjusted_minus_local_head_unadjusted: -0.079, t = -10.11
- local_cmi_slope_minus_local_head_adjusted: 0.000, t = 14.62
- local_head_unadjusted_minus_global_unadjusted: -0.142, t = -7.98

## No confounding

Mean degree 27.36 ± 0.25. Window 28.5 ± 0.2. Community purity 0.983.
Local adjusted CMI 0.806 ± 0.052. Global adjusted CMI 0.005. Global unadjusted CMI 0.003.
True beta: 1.25, 0.35, -0.70, -1.15.
Mean local unadjusted slope: 1.21, 0.36, -0.72, -1.16.
Mean local adjusted slope: 1.21, 0.34, -0.69, -1.11.
Mean slope bias, unadjusted -0.017, adjusted 0.001.

| method | MAE vs true ΔY | sign accuracy | corr with true ΔY | MAE vs model CF |
|---|---:|---:|---:|---:|
| global_unadjusted | 0.863 ± 0.000 | 0.500 ± 0.000 | undefined | 0.206 ± 0.028 |
| global_adjusted | 0.863 ± 0.000 | 0.500 ± 0.000 | undefined | 0.207 ± 0.025 |
| local_head_unadjusted | 0.190 ± 0.025 | 0.978 ± 0.032 | 0.972 ± 0.008 | 0.869 ± 0.067 |
| local_head_adjusted | 0.078 ± 0.014 | 0.998 ± 0.002 | 0.994 ± 0.001 | 0.833 ± 0.044 |
| local_cmi_slope | 0.078 ± 0.014 | 0.998 ± 0.002 | 0.994 ± 0.001 | 0.833 ± 0.044 |
| local_cmi_unsigned | 0.996 ± 0.056 | 0.500 ± 0.000 | -0.008 ± 0.154 | 0.873 ± 0.064 |
| knn_wachter | 0.856 ± 0.018 | 0.526 ± 0.031 | 0.038 ± 0.057 | 0.000 ± 0.000 |
| lime | 0.860 ± 0.007 | 0.496 ± 0.020 | 0.016 ± 0.058 | 0.173 ± 0.018 |

Paired MAE differences, No confounding:

- local_head_adjusted_minus_global_adjusted: -0.784, t = -164.03
- local_head_adjusted_minus_global_unadjusted: -0.784, t = -164.03
- local_head_adjusted_minus_knn_wachter: -0.778, t = -101.10
- local_head_adjusted_minus_lime: -0.782, t = -132.19
- local_head_adjusted_minus_local_head_unadjusted: -0.112, t = -10.59
- local_cmi_slope_minus_local_head_adjusted: -0.000, t = -1.35
- local_head_unadjusted_minus_global_unadjusted: -0.672, t = -76.93

