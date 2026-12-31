# Idea 34 regime segmentation

seeds: 8
elapsed_sec: 43.0

## piecewise|true
degree 22.660 ± 0.306; window purity 0.863 ± 0.004; slope neighbor corr 0.806 ± 0.006
global_mse: 1.103 ± 0.152
smooth_mse: 0.666 ± 0.183
laplacian_mse: 0.457 ± 0.057
hard_mse: 0.386 ± 0.100
within_mse: 0.388 ± 0.057
cut_mse: 0.462 ± 0.144
global_slope_rmse: 0.895 ± 0.020
smooth_slope_rmse: 0.469 ± 0.072
laplacian_slope_rmse: 0.348 ± 0.042
hard_slope_rmse: 0.216 ± 0.130
within_slope_rmse: 0.253 ± 0.063
cut_slope_rmse: 0.330 ± 0.175
hard_ari: 0.833 ± 0.194
within_ari: 0.782 ± 0.208
cut_ari: 0.709 ± 0.233
oracle_mse: 0.321 ± 0.043
oracle_within_mse: 0.379 ± 0.048
selected k hard/within: 3.875 ± 0.991 / 4.250 ± 1.035; CMI selected hard 0/8, within 2/8
hard_minus_smooth: -0.280 ± 0.161, t = -4.94
hard_minus_global: -0.718 ± 0.206, t = -9.85
within_minus_smooth: -0.278 ± 0.164, t = -4.81
within_minus_hard: +0.002 ± 0.055, t = 0.10
within_minus_global: -0.716 ± 0.162, t = -12.48
cut_minus_smooth: -0.204 ± 0.155, t = -3.72
cut_minus_hard: +0.076 ± 0.096, t = 2.24
laplacian_minus_smooth: -0.208 ± 0.146, t = -4.03
hard_slope_minus_smooth: -0.253 ± 0.125, t = -5.72
within_slope_minus_smooth: -0.216 ± 0.062, t = -9.85
within_slope_minus_hard: +0.037 ± 0.080, t = 1.31

## piecewise_within|true
degree 22.660 ± 0.306; window purity 0.863 ± 0.004; slope neighbor corr 0.672 ± 0.004
global_mse: 1.338 ± 0.245
smooth_mse: 0.828 ± 0.112
laplacian_mse: 0.657 ± 0.083
hard_mse: 0.673 ± 0.104
within_mse: 0.610 ± 0.094
cut_mse: 0.860 ± 0.342
global_slope_rmse: 1.014 ± 0.038
smooth_slope_rmse: 0.634 ± 0.067
laplacian_slope_rmse: 0.578 ± 0.042
hard_slope_rmse: 0.627 ± 0.054
within_slope_rmse: 0.550 ± 0.045
cut_slope_rmse: 0.733 ± 0.158
hard_ari: 0.617 ± 0.103
within_ari: 0.441 ± 0.285
cut_ari: 0.456 ± 0.265
oracle_mse: 0.570 ± 0.088
oracle_within_mse: 0.589 ± 0.069
selected k hard/within: 4.000 ± 0.926 / 3.000 ± 1.690; CMI selected hard 1/8, within 1/8
hard_minus_smooth: -0.155 ± 0.181, t = -2.42
hard_minus_global: -0.665 ± 0.191, t = -9.86
within_minus_smooth: -0.218 ± 0.157, t = -3.93
within_minus_hard: -0.063 ± 0.076, t = -2.34
within_minus_global: -0.728 ± 0.189, t = -10.90
cut_minus_smooth: +0.032 ± 0.362, t = 0.25
cut_minus_hard: +0.187 ± 0.288, t = 1.84
laplacian_minus_smooth: -0.171 ± 0.117, t = -4.12
hard_slope_minus_smooth: -0.008 ± 0.062, t = -0.36
within_slope_minus_smooth: -0.084 ± 0.060, t = -3.98
within_slope_minus_hard: -0.076 ± 0.056, t = -3.83

## smooth|true
degree 19.793 ± 0.383; window purity n/a; slope neighbor corr 0.932 ± 0.002
global_mse: 0.863 ± 0.125
smooth_mse: 0.456 ± 0.080
laplacian_mse: 0.382 ± 0.047
hard_mse: 0.477 ± 0.060
within_mse: 0.386 ± 0.045
cut_mse: 0.548 ± 0.118
global_slope_rmse: 0.751 ± 0.017
smooth_slope_rmse: 0.320 ± 0.047
laplacian_slope_rmse: 0.227 ± 0.024
hard_slope_rmse: 0.387 ± 0.069
within_slope_rmse: 0.238 ± 0.027
cut_slope_rmse: 0.435 ± 0.069
selected k hard/within: 4.250 ± 1.165 / 3.250 ± 2.188; CMI selected hard 1/8, within 1/8
hard_minus_smooth: +0.020 ± 0.090, t = 0.64
hard_minus_global: -0.387 ± 0.120, t = -9.10
within_minus_smooth: -0.070 ± 0.050, t = -4.00
within_minus_hard: -0.090 ± 0.055, t = -4.68
within_minus_global: -0.477 ± 0.103, t = -13.15
cut_minus_smooth: +0.091 ± 0.054, t = 4.81
cut_minus_hard: +0.071 ± 0.118, t = 1.70
laplacian_minus_smooth: -0.075 ± 0.055, t = -3.86
hard_slope_minus_smooth: +0.067 ± 0.077, t = 2.49
within_slope_minus_smooth: -0.081 ± 0.042, t = -5.40
within_slope_minus_hard: -0.148 ± 0.061, t = -6.83

## piecewise_shuffled|shuffled
degree 22.660 ± 0.306; window purity 0.334 ± 0.006; slope neighbor corr 0.094 ± 0.009
global_mse: 1.124 ± 0.157
smooth_mse: 1.521 ± 0.301
laplacian_mse: 1.140 ± 0.170
hard_mse: 1.148 ± 0.156
within_mse: 1.164 ± 0.185
cut_mse: 1.144 ± 0.172
global_slope_rmse: 0.919 ± 0.025
smooth_slope_rmse: 1.063 ± 0.077
laplacian_slope_rmse: 0.927 ± 0.030
hard_slope_rmse: 0.933 ± 0.041
within_slope_rmse: 0.938 ± 0.031
cut_slope_rmse: 0.931 ± 0.033
hard_ari: -0.003 ± 0.005
within_ari: -0.001 ± 0.003
cut_ari: -0.000 ± 0.001
selected k hard/within: 2.375 ± 1.685 / 2.250 ± 1.581; CMI selected hard 2/8, within 2/8
hard_minus_smooth: -0.372 ± 0.256, t = -4.12
hard_minus_global: +0.024 ± 0.064, t = 1.06
within_minus_smooth: -0.357 ± 0.217, t = -4.65
within_minus_hard: +0.016 ± 0.105, t = 0.42
within_minus_global: +0.040 ± 0.077, t = 1.45
cut_minus_smooth: -0.376 ± 0.245, t = -4.34
cut_minus_hard: -0.004 ± 0.055, t = -0.20
laplacian_minus_smooth: -0.381 ± 0.247, t = -4.37
hard_slope_minus_smooth: -0.130 ± 0.057, t = -6.39
within_slope_minus_smooth: -0.124 ± 0.082, t = -4.28
within_slope_minus_hard: +0.005 ± 0.044, t = 0.35
