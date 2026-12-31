# Idea 32 experiment summary

seeds: 8
elapsed_sec: 106.9

## piecewise

mean degree 21.57, 1-hop purity 0.834, mean hop 1.50

- global_mse: 0.973 ± 0.139
- local_mse: 0.634 ± 0.143
- laplacian_mse: 0.629 ± 0.144
- generic_mse: 0.527 ± 0.095
- ds_broad_mse: 0.521 ± 0.099
- ds_class_mse: 0.526 ± 0.098
- ds_head_mse: 0.523 ± 0.102
- ds_mismatch_mse: 0.778 ± 0.179
- ds_oracle_mse: 0.519 ± 0.105
- ds_broad_tuned_mse: 0.532 ± 0.106
- sim_only_mse: 1.138 ± 0.424
- oracle_mean_mse: 0.306 ± 0.027
- local_slope_rmse: 0.544 ± 0.140
- laplacian_slope_rmse: 0.518 ± 0.170
- ds_broad_slope_rmse: 0.402 ± 0.054
- ds_oracle_slope_rmse: 0.395 ± 0.047
- ds_mismatch_slope_rmse: 0.673 ± 0.039

- ds_broad_minus_local: -0.113 ± 0.104, t = -3.07, wins 8/8
- ds_broad_minus_generic: -0.006 ± 0.017, t = -0.95, wins 5/8
- ds_broad_minus_laplacian: -0.107 ± 0.117, t = -2.60, wins 7/8
- generic_minus_local: -0.107 ± 0.114, t = -2.66, wins 6/8
- ds_class_minus_local: -0.108 ± 0.118, t = -2.60, wins 6/8
- ds_oracle_minus_local: -0.115 ± 0.123, t = -2.65, wins 6/8
- ds_head_minus_local: -0.111 ± 0.115, t = -2.74, wins 7/8
- ds_mismatch_minus_local: +0.144 ± 0.205, t = 1.98, wins 1/8
- ds_broad_nocmi_minus_ds_broad: +0.001 ± 0.012, t = 0.21, wins 3/8
- ds_broad_tuned_minus_local: -0.102 ± 0.105, t = -2.75, wins 7/8
- ds_oracle_minus_generic: -0.008 ± 0.026, t = -0.89, wins 6/8
- ds_class_minus_generic: -0.001 ± 0.012, t = -0.24, wins 5/8
- ds_broad_slope_minus_local: -0.141 ± 0.118, t = -3.38, wins 8/8
- ds_oracle_slope_minus_broad: -0.007 ± 0.015, t = -1.29, wins 5/8

## smooth

mean degree 21.57, 1-hop purity 0.834, mean hop 1.12

- global_mse: 1.213 ± 0.217
- local_mse: 0.743 ± 0.119
- laplacian_mse: 0.683 ± 0.104
- generic_mse: 0.696 ± 0.194
- ds_broad_mse: 0.702 ± 0.192
- ds_class_mse: 0.685 ± 0.206
- ds_head_mse: 0.664 ± 0.154
- ds_mismatch_mse: 1.084 ± 0.207
- ds_oracle_mse: 0.654 ± 0.134
- ds_broad_tuned_mse: 0.702 ± 0.185
- sim_only_mse: 1.220 ± 0.383
- oracle_mean_mse: 0.313 ± 0.044
- local_slope_rmse: 0.529 ± 0.078
- laplacian_slope_rmse: 0.472 ± 0.114
- ds_broad_slope_rmse: 0.475 ± 0.057
- ds_oracle_slope_rmse: 0.439 ± 0.045
- ds_mismatch_slope_rmse: 0.761 ± 0.031

- ds_broad_minus_local: -0.040 ± 0.124, t = -0.92, wins 5/8
- ds_broad_minus_generic: +0.006 ± 0.017, t = 0.96, wins 2/8
- ds_broad_minus_laplacian: +0.019 ± 0.153, t = 0.35, wins 2/8
- generic_minus_local: -0.046 ± 0.121, t = -1.08, wins 5/8
- ds_class_minus_local: -0.057 ± 0.128, t = -1.26, wins 6/8
- ds_oracle_minus_local: -0.089 ± 0.103, t = -2.44, wins 7/8
- ds_head_minus_local: -0.079 ± 0.090, t = -2.48, wins 8/8
- ds_mismatch_minus_local: +0.342 ± 0.159, t = 6.07, wins 0/8
- ds_broad_nocmi_minus_ds_broad: -0.014 ± 0.014, t = -2.88, wins 7/8
- ds_broad_tuned_minus_local: -0.041 ± 0.117, t = -0.99, wins 4/8
- ds_oracle_minus_generic: -0.043 ± 0.074, t = -1.62, wins 6/8
- ds_class_minus_generic: -0.011 ± 0.034, t = -0.91, wins 6/8
- ds_broad_slope_minus_local: -0.055 ± 0.112, t = -1.39, wins 7/8
- ds_oracle_slope_minus_broad: -0.035 ± 0.040, t = -2.49, wins 7/8

