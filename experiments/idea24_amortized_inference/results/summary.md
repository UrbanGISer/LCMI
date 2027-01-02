# Idea 24 amortized inference summary

seeds: 8
elapsed_sec: 409.9

## main_piecewise

mean degree 21.55, 1-hop purity 0.830, mean hop 1.12, primary amort_head

- local: slope RMSE 0.446 ± 0.111, MSE 0.562 ± 0.119
- laplacian: slope RMSE 0.405 ± 0.118, MSE 0.526 ± 0.083
- shrink: slope RMSE 0.447 ± 0.112, MSE 0.564 ± 0.121
- global: slope RMSE 0.828 ± 0.018, MSE 1.005 ± 0.159
- amort_raw: slope RMSE 0.423 ± 0.070, MSE 0.566 ± 0.136
- amort_head: slope RMSE 0.360 ± 0.053, MSE 0.519 ± 0.094
- generic_node: slope RMSE 0.815 ± 0.034, MSE 1.067 ± 0.220
- generic_raw_y: slope RMSE 0.825 ± 0.018, MSE 1.071 ± 0.185
- generic_obs: slope RMSE 0.805 ± 0.037, MSE 1.047 ± 0.215
- generic_finetune: slope RMSE 0.780 ± 0.040, MSE 1.010 ± 0.215
- generic_head_y: slope RMSE 0.841 ± 0.022, MSE 1.101 ± 0.184
- generic_cmi: slope RMSE 0.735 ± 0.060, MSE 0.903 ± 0.209
- amort_mismatch: slope RMSE 0.675 ± 0.031, MSE 0.816 ± 0.136
- amort_shuffled: slope RMSE 0.831 ± 0.026, MSE 1.076 ± 0.174
- amort_noy: slope RMSE 0.877 ± 0.090, MSE 1.146 ± 0.224

- amort_head_slope_minus_local: -0.086 ± 0.105, t = -2.31, wins 8/8
- amort_raw_slope_minus_local: -0.023 ± 0.151, t = -0.43, wins 4/8
- amort_head_slope_minus_generic_node: -0.455 ± 0.077, t = -16.77, wins 8/8
- amort_raw_slope_minus_generic_node: -0.392 ± 0.083, t = -13.40, wins 8/8
- amort_head_slope_minus_generic_raw_y: -0.465 ± 0.062, t = -21.36, wins 8/8
- amort_head_slope_minus_generic_obs: -0.445 ± 0.056, t = -22.61, wins 8/8
- amort_raw_slope_minus_generic_obs: -0.382 ± 0.081, t = -13.31, wins 8/8
- amort_head_slope_minus_generic_finetune: -0.420 ± 0.072, t = -16.48, wins 8/8
- amort_head_slope_minus_generic_head_y: -0.480 ± 0.063, t = -21.42, wins 8/8
- amort_raw_slope_minus_generic_head_y: -0.417 ± 0.080, t = -14.73, wins 8/8
- generic_head_y_slope_minus_local: +0.394 ± 0.120, t = 9.31, wins 0/8
- amort_head_mse_minus_local: -0.043 ± 0.036, t = -3.35, wins 8/8
- amort_raw_mse_minus_local: +0.004 ± 0.063, t = 0.17, wins 3/8
- amort_head_mse_minus_generic_node: -0.548 ± 0.178, t = -8.71, wins 8/8
- amort_head_mse_minus_generic_obs: -0.528 ± 0.158, t = -9.48, wins 8/8
- generic_node_slope_minus_local: +0.369 ± 0.131, t = 7.95, wins 0/8
- generic_obs_slope_minus_local: +0.359 ± 0.107, t = 9.49, wins 0/8
- generic_finetune_slope_minus_local: +0.334 ± 0.119, t = 7.97, wins 0/8
- amort_head_slope_minus_laplacian: -0.045 ± 0.130, t = -0.98, wins 4/8
- amort_head_slope_minus_shrink: -0.087 ± 0.105, t = -2.35, wins 8/8
- amort_mismatch_slope_minus_local: +0.228 ± 0.109, t = 5.91, wins 1/8
- amort_noy_slope_minus_local: +0.430 ± 0.160, t = 7.61, wins 0/8
- amort_shuffled_slope_minus_local: +0.385 ± 0.123, t = 8.87, wins 0/8
- primary_slope_minus_local: -0.086 ± 0.105, t = -2.31, wins 8/8
- primary_slope_minus_generic_node: -0.455 ± 0.077, t = -16.77, wins 8/8
- primary_slope_minus_generic_obs: -0.445 ± 0.056, t = -22.61, wins 8/8
- primary_slope_minus_generic_head_y: -0.480 ± 0.063, t = -21.42, wins 8/8
- primary_mse_minus_local: -0.043 ± 0.036, t = -3.35, wins 8/8

- shuffle local slope RMSE 0.846, shuffle amort 0.934
- generic y MSE: sim 1.004, obs 1.396, finetune 1.148, head-y 1.101, raw-y 1.071

## main_smooth

mean degree 21.36, 1-hop purity 0.832, mean hop 1.12, primary amort_head

- local: slope RMSE 0.531 ± 0.131, MSE 0.789 ± 0.293
- laplacian: slope RMSE 0.489 ± 0.162, MSE 0.797 ± 0.309
- shrink: slope RMSE 0.534 ± 0.130, MSE 0.792 ± 0.291
- global: slope RMSE 0.947 ± 0.051, MSE 1.364 ± 0.247
- amort_raw: slope RMSE 0.487 ± 0.041, MSE 0.794 ± 0.086
- amort_head: slope RMSE 0.464 ± 0.064, MSE 0.727 ± 0.086
- generic_node: slope RMSE 0.926 ± 0.069, MSE 1.585 ± 0.222
- generic_raw_y: slope RMSE 0.924 ± 0.056, MSE 1.568 ± 0.211
- generic_obs: slope RMSE 0.918 ± 0.058, MSE 1.565 ± 0.247
- generic_finetune: slope RMSE 0.898 ± 0.080, MSE 1.525 ± 0.286
- generic_head_y: slope RMSE 0.940 ± 0.053, MSE 1.612 ± 0.211
- generic_cmi: slope RMSE 0.872 ± 0.115, MSE 1.424 ± 0.377
- amort_mismatch: slope RMSE 0.762 ± 0.045, MSE 1.224 ± 0.149
- amort_shuffled: slope RMSE 0.955 ± 0.052, MSE 1.670 ± 0.216
- amort_noy: slope RMSE 0.960 ± 0.071, MSE 1.665 ± 0.188

- amort_head_slope_minus_local: -0.067 ± 0.087, t = -2.16, wins 7/8
- amort_raw_slope_minus_local: -0.044 ± 0.104, t = -1.19, wins 6/8
- amort_head_slope_minus_generic_node: -0.462 ± 0.074, t = -17.56, wins 8/8
- amort_raw_slope_minus_generic_node: -0.439 ± 0.062, t = -20.02, wins 8/8
- amort_head_slope_minus_generic_raw_y: -0.460 ± 0.076, t = -17.10, wins 8/8
- amort_head_slope_minus_generic_obs: -0.454 ± 0.072, t = -17.94, wins 8/8
- amort_raw_slope_minus_generic_obs: -0.431 ± 0.044, t = -27.68, wins 8/8
- amort_head_slope_minus_generic_finetune: -0.434 ± 0.078, t = -15.73, wins 8/8
- amort_head_slope_minus_generic_head_y: -0.476 ± 0.070, t = -19.15, wins 8/8
- amort_raw_slope_minus_generic_head_y: -0.453 ± 0.041, t = -31.49, wins 8/8
- generic_head_y_slope_minus_local: +0.409 ± 0.122, t = 9.48, wins 0/8
- amort_head_mse_minus_local: -0.061 ± 0.240, t = -0.72, wins 4/8
- amort_raw_mse_minus_local: +0.005 ± 0.282, t = 0.05, wins 2/8
- amort_head_mse_minus_generic_node: -0.858 ± 0.154, t = -15.76, wins 8/8
- amort_head_mse_minus_generic_obs: -0.838 ± 0.187, t = -12.65, wins 8/8
- generic_node_slope_minus_local: +0.396 ± 0.113, t = 9.91, wins 0/8
- generic_obs_slope_minus_local: +0.387 ± 0.117, t = 9.34, wins 0/8
- generic_finetune_slope_minus_local: +0.368 ± 0.106, t = 9.81, wins 0/8
- amort_head_slope_minus_laplacian: -0.025 ± 0.123, t = -0.57, wins 4/8
- amort_head_slope_minus_shrink: -0.071 ± 0.088, t = -2.27, wins 7/8
- amort_mismatch_slope_minus_local: +0.232 ± 0.099, t = 6.60, wins 0/8
- amort_noy_slope_minus_local: +0.429 ± 0.146, t = 8.29, wins 0/8
- amort_shuffled_slope_minus_local: +0.425 ± 0.123, t = 9.73, wins 0/8
- primary_slope_minus_local: -0.067 ± 0.087, t = -2.16, wins 7/8
- primary_slope_minus_generic_node: -0.462 ± 0.074, t = -17.56, wins 8/8
- primary_slope_minus_generic_obs: -0.454 ± 0.072, t = -17.94, wins 8/8
- primary_slope_minus_generic_head_y: -0.476 ± 0.070, t = -19.15, wins 8/8
- primary_mse_minus_local: -0.061 ± 0.240, t = -0.72, wins 4/8

- shuffle local slope RMSE 0.952, shuffle amort 1.076
- generic y MSE: sim 1.318, obs 1.686, finetune 1.475, head-y 1.612, raw-y 1.568

## sparse_piecewise

mean degree 21.47, 1-hop purity 0.831, mean hop 2.00, primary amort_head

- local: slope RMSE 0.690 ± 0.036, MSE 1.233 ± 0.117
- laplacian: slope RMSE 0.692 ± 0.035, MSE 1.234 ± 0.112
- shrink: slope RMSE 0.690 ± 0.036, MSE 1.233 ± 0.117
- global: slope RMSE 0.826 ± 0.023, MSE 1.401 ± 0.164
- amort_raw: slope RMSE 0.693 ± 0.179, MSE 1.264 ± 0.397
- amort_head: slope RMSE 0.593 ± 0.040, MSE 1.099 ± 0.140
- generic_node: slope RMSE 0.822 ± 0.012, MSE 1.430 ± 0.120
- generic_raw_y: slope RMSE 0.826 ± 0.016, MSE 1.435 ± 0.131
- generic_obs: slope RMSE 0.808 ± 0.014, MSE 1.398 ± 0.135
- generic_finetune: slope RMSE 0.801 ± 0.011, MSE 1.386 ± 0.124
- generic_head_y: slope RMSE 0.829 ± 0.013, MSE 1.440 ± 0.132
- generic_cmi: slope RMSE 0.676 ± 0.063, MSE 1.229 ± 0.152
- amort_mismatch: slope RMSE 0.688 ± 0.039, MSE 1.229 ± 0.125
- amort_shuffled: slope RMSE 0.827 ± 0.014, MSE 1.439 ± 0.119
- amort_noy: slope RMSE 0.824 ± 0.019, MSE 1.433 ± 0.115

- amort_head_slope_minus_local: -0.097 ± 0.027, t = -10.02, wins 8/8
- amort_raw_slope_minus_local: +0.003 ± 0.153, t = 0.06, wins 5/8
- amort_head_slope_minus_generic_node: -0.229 ± 0.036, t = -17.94, wins 8/8
- amort_raw_slope_minus_generic_node: -0.129 ± 0.176, t = -2.07, wins 7/8
- amort_head_slope_minus_generic_raw_y: -0.233 ± 0.043, t = -15.27, wins 8/8
- amort_head_slope_minus_generic_obs: -0.215 ± 0.045, t = -13.61, wins 8/8
- amort_raw_slope_minus_generic_obs: -0.115 ± 0.175, t = -1.85, wins 7/8
- amort_head_slope_minus_generic_finetune: -0.208 ± 0.040, t = -14.79, wins 8/8
- amort_head_slope_minus_generic_head_y: -0.236 ± 0.041, t = -16.19, wins 8/8
- amort_raw_slope_minus_generic_head_y: -0.135 ± 0.175, t = -2.18, wins 7/8
- generic_head_y_slope_minus_local: +0.139 ± 0.032, t = 12.29, wins 0/8
- amort_head_mse_minus_local: -0.134 ± 0.058, t = -6.53, wins 8/8
- amort_raw_mse_minus_local: +0.032 ± 0.306, t = 0.29, wins 6/8
- amort_head_mse_minus_generic_node: -0.331 ± 0.071, t = -13.18, wins 8/8
- amort_head_mse_minus_generic_obs: -0.299 ± 0.086, t = -9.88, wins 8/8
- generic_node_slope_minus_local: +0.132 ± 0.032, t = 11.83, wins 0/8
- generic_obs_slope_minus_local: +0.118 ± 0.035, t = 9.66, wins 0/8
- generic_finetune_slope_minus_local: +0.111 ± 0.033, t = 9.51, wins 0/8
- amort_head_slope_minus_laplacian: -0.099 ± 0.025, t = -11.46, wins 8/8
- amort_head_slope_minus_shrink: -0.097 ± 0.027, t = -10.02, wins 8/8
- amort_mismatch_slope_minus_local: -0.002 ± 0.007, t = -0.86, wins 5/8
- amort_noy_slope_minus_local: +0.134 ± 0.051, t = 7.38, wins 0/8
- amort_shuffled_slope_minus_local: +0.137 ± 0.026, t = 15.13, wins 0/8
- primary_slope_minus_local: -0.097 ± 0.027, t = -10.02, wins 8/8
- primary_slope_minus_generic_node: -0.229 ± 0.036, t = -17.94, wins 8/8
- primary_slope_minus_generic_obs: -0.215 ± 0.045, t = -13.61, wins 8/8
- primary_slope_minus_generic_head_y: -0.236 ± 0.041, t = -16.19, wins 8/8
- primary_mse_minus_local: -0.134 ± 0.058, t = -6.53, wins 8/8

- shuffle local slope RMSE 0.859, shuffle amort 0.946
- generic y MSE: sim 1.399, obs 1.886, finetune 1.574, head-y 1.440, raw-y 1.435

## sparse_smooth

mean degree 21.60, 1-hop purity 0.834, mean hop 1.75, primary amort_head

- local: slope RMSE 0.805 ± 0.065, MSE 1.605 ± 0.320
- laplacian: slope RMSE 0.782 ± 0.107, MSE 1.575 ± 0.284
- shrink: slope RMSE 0.804 ± 0.066, MSE 1.606 ± 0.323
- global: slope RMSE 0.986 ± 0.031, MSE 1.738 ± 0.202
- amort_raw: slope RMSE 0.818 ± 0.154, MSE 1.771 ± 0.402
- amort_head: slope RMSE 0.712 ± 0.147, MSE 1.517 ± 0.291
- generic_node: slope RMSE 0.968 ± 0.019, MSE 1.880 ± 0.422
- generic_raw_y: slope RMSE 0.960 ± 0.021, MSE 1.864 ± 0.408
- generic_obs: slope RMSE 0.926 ± 0.027, MSE 1.791 ± 0.352
- generic_finetune: slope RMSE 0.928 ± 0.022, MSE 1.780 ± 0.353
- generic_head_y: slope RMSE 0.965 ± 0.019, MSE 1.885 ± 0.428
- generic_cmi: slope RMSE 0.878 ± 0.167, MSE 1.776 ± 0.574
- amort_mismatch: slope RMSE 0.775 ± 0.055, MSE 1.586 ± 0.328
- amort_shuffled: slope RMSE 0.973 ± 0.027, MSE 1.892 ± 0.443
- amort_noy: slope RMSE 0.989 ± 0.050, MSE 1.889 ± 0.420

- amort_head_slope_minus_local: -0.092 ± 0.103, t = -2.54, wins 7/8
- amort_raw_slope_minus_local: +0.014 ± 0.098, t = 0.39, wins 5/8
- amort_head_slope_minus_generic_node: -0.256 ± 0.151, t = -4.79, wins 7/8
- amort_raw_slope_minus_generic_node: -0.150 ± 0.163, t = -2.60, wins 6/8
- amort_head_slope_minus_generic_raw_y: -0.247 ± 0.151, t = -4.62, wins 7/8
- amort_head_slope_minus_generic_obs: -0.214 ± 0.148, t = -4.09, wins 7/8
- amort_raw_slope_minus_generic_obs: -0.108 ± 0.161, t = -1.89, wins 5/8
- amort_head_slope_minus_generic_finetune: -0.216 ± 0.148, t = -4.13, wins 7/8
- amort_head_slope_minus_generic_head_y: -0.252 ± 0.154, t = -4.63, wins 7/8
- amort_raw_slope_minus_generic_head_y: -0.146 ± 0.165, t = -2.50, wins 5/8
- generic_head_y_slope_minus_local: +0.160 ± 0.074, t = 6.12, wins 0/8
- amort_head_mse_minus_local: -0.089 ± 0.260, t = -0.97, wins 6/8
- amort_raw_mse_minus_local: +0.166 ± 0.198, t = 2.37, wins 2/8
- amort_head_mse_minus_generic_node: -0.363 ± 0.437, t = -2.35, wins 7/8
- amort_head_mse_minus_generic_obs: -0.274 ± 0.402, t = -1.93, wins 6/8
- generic_node_slope_minus_local: +0.163 ± 0.071, t = 6.49, wins 0/8
- generic_obs_slope_minus_local: +0.121 ± 0.068, t = 5.06, wins 0/8
- generic_finetune_slope_minus_local: +0.123 ± 0.065, t = 5.36, wins 0/8
- amort_head_slope_minus_laplacian: -0.069 ± 0.087, t = -2.25, wins 7/8
- amort_head_slope_minus_shrink: -0.091 ± 0.101, t = -2.55, wins 7/8
- amort_mismatch_slope_minus_local: -0.029 ± 0.045, t = -1.86, wins 7/8
- amort_noy_slope_minus_local: +0.184 ± 0.094, t = 5.53, wins 0/8
- amort_shuffled_slope_minus_local: +0.168 ± 0.082, t = 5.81, wins 0/8
- primary_slope_minus_local: -0.092 ± 0.103, t = -2.54, wins 7/8
- primary_slope_minus_generic_node: -0.256 ± 0.151, t = -4.79, wins 7/8
- primary_slope_minus_generic_obs: -0.214 ± 0.148, t = -4.09, wins 7/8
- primary_slope_minus_generic_head_y: -0.252 ± 0.154, t = -4.63, wins 7/8
- primary_mse_minus_local: -0.089 ± 0.260, t = -0.97, wins 6/8

- shuffle local slope RMSE 0.969, shuffle amort 1.072
- generic y MSE: sim 1.638, obs 2.300, finetune 2.013, head-y 1.885, raw-y 1.864

