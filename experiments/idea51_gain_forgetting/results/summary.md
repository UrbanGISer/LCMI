# Idea 51 gain and forgetting

seeds: 8
elapsed_sec: 94.6

## task both

mean degree: 6.32 ± 0.16
best val hop: 1.75 ± 0.71; worsening hop: 2.75 ± 0.71
test MSE hop0 1.269 ± 0.429; best 0.880 ± 0.279; last 1.163 ± 0.420
skip test MSE best 0.471; last 0.475
local MI gain-then-loss rate: 0.875; global MI rise-then-fall rate: 0.875
forget exceeds gain at worsening hop: 1.0
Dirichlet already lower at best hop: 0.875

hop curves (mean):
- test_mse: 1.269, 1.199, 0.891, 1.027, 1.019, 1.078, 1.105, 1.139, 1.163
- val_mse: 1.232, 1.234, 0.921, 1.068, 1.051, 1.123, 1.145, 1.186, 1.210
- train_mse: 1.129, 1.112, 0.827, 0.964, 0.957, 1.016, 1.039, 1.072, 1.093
- skip_test_mse: 1.269, 0.683, 0.514, 0.498, 0.490, 0.482, 0.478, 0.476, 0.475
- local_mi: 0.300, 0.250, 0.385, 0.304, 0.311, 0.285, 0.278, 0.269, 0.264
- global_mi: 0.464, 0.458, 0.596, 0.537, 0.530, 0.505, 0.478, 0.455, 0.462
- local_gain: 0.300, 0.392, 0.275, 0.173, 0.118, 0.163, 0.098, 0.138, 0.097
- local_forget: 0.000, 0.448, 0.106, 0.266, 0.103, 0.200, 0.106, 0.152, 0.104
- global_gain: 0.464, 0.313, 0.166, 0.088, 0.025, 0.097, 0.036, 0.089, 0.058
- global_forget: 0.000, 0.324, 0.017, 0.164, 0.020, 0.126, 0.047, 0.104, 0.068
- dirichlet: 13.596, 2.031, 0.866, 0.526, 0.361, 0.258, 0.189, 0.139, 0.104
- mad: 0.740, 0.389, 0.267, 0.222, 0.199, 0.184, 0.171, 0.157, 0.144
- rank: 5.744, 5.044, 4.449, 4.070, 3.790, 3.598, 3.456, 3.355, 3.280
- coverage: 0.002, 0.014, 0.079, 0.309, 0.758, 0.982, 0.999, 1.000, 1.000
- private_r2: 0.944, 0.153, 0.367, 0.127, 0.118, 0.040, 0.021, -0.008, -0.013

worsening-hop absolute error:
- local_mi: 0.000 ± 0.000; exact 1.000; pred hop 2.75
- global_mi: 0.000 ± 0.000; exact 1.000; pred hop 2.75
- local_r2: 0.000 ± 0.000; exact 1.000; pred hop 2.75
- local_net: 0.000 ± 0.000; exact 1.000; pred hop 2.75
- forget_dominates: 1.000 ± 1.069; exact 0.500; pred hop 1.75
- dirichlet_min: 5.250 ± 0.707; exact 0.000; pred hop 8.00
- dirichlet_half: 1.750 ± 0.707; exact 0.125; pred hop 1.00
- dirichlet_tenth: 1.000 ± 0.000; exact 0.000; pred hop 2.00
- dirichlet_drop: 2.750 ± 0.707; exact 0.000; pred hop 0.00
- mad_half: 1.125 ± 0.354; exact 0.000; pred hop 1.88
- rank_half: 5.250 ± 0.707; exact 0.000; pred hop 8.00
- coverage_90: 2.250 ± 0.707; exact 0.000; pred hop 5.00
- private_peak: 1.750 ± 0.707; exact 0.125; pred hop 1.00
- train_mse: 0.000 ± 0.000; exact 1.000; pred hop 2.75

paired abs-error differences:
- local_mi_minus_dirichlet_half: -1.750, t=-7.00, p=0.0002
- local_mi_minus_dirichlet_tenth: -1.000, t=-inf, p=0.0000
- local_mi_minus_dirichlet_drop: -2.750, t=-11.00, p=0.0000
- local_mi_minus_mad_half: -1.125, t=-9.00, p=0.0000
- local_mi_minus_rank_half: -5.250, t=-21.00, p=0.0000
- local_mi_minus_coverage_90: -2.250, t=-9.00, p=0.0000
- local_mi_minus_dirichlet_min: -5.250, t=-21.00, p=0.0000
- global_mi_minus_dirichlet_half: -1.750, t=-7.00, p=0.0002
- local_r2_minus_dirichlet_half: -1.750, t=-7.00, p=0.0002
- forget_dominates_minus_dirichlet_half: -0.750, t=-2.05, p=0.0796
- local_net_minus_dirichlet_half: -1.750, t=-7.00, p=0.0002
- local_mi_minus_global_mi: 0.000, t=0.00, p=1.0000
- local_mi_minus_train_mse: 0.000, t=0.00, p=1.0000
- global_mi_minus_train_mse: 0.000, t=0.00, p=1.0000

Spearman vs negative val MSE:
- local_mi: 0.804 ± 0.177
- global_mi: 0.806 ± 0.134
- local_net: 0.850 ± 0.091
- dirichlet: 0.327 ± 0.380
- mad: 0.327 ± 0.380
- rank: 0.327 ± 0.380
- coverage: -0.322 ± 0.381
- private_r2: 0.404 ± 0.332

## task community

mean degree: 6.32 ± 0.16
best val hop: 3.75 ± 1.91; worsening hop: 4.62 ± 1.60
test MSE hop0 1.429 ± 0.496; best 0.501 ± 0.231; last 0.612 ± 0.366
skip test MSE best 0.504; last 0.510
local MI gain-then-loss rate: 0.875; global MI rise-then-fall rate: 1.000
forget exceeds gain at worsening hop: 0.875
Dirichlet already lower at best hop: 1.000

hop curves (mean):
- test_mse: 1.429, 0.735, 0.545, 0.539, 0.546, 0.564, 0.582, 0.598, 0.612
- val_mse: 1.413, 0.792, 0.617, 0.611, 0.616, 0.635, 0.650, 0.666, 0.679
- train_mse: 1.278, 0.702, 0.508, 0.507, 0.505, 0.524, 0.537, 0.553, 0.566
- skip_test_mse: 1.429, 0.745, 0.558, 0.537, 0.528, 0.519, 0.514, 0.511, 0.510
- local_mi: 0.185, 0.418, 0.547, 0.547, 0.547, 0.533, 0.523, 0.513, 0.505
- global_mi: 0.346, 0.644, 0.798, 0.830, 0.808, 0.810, 0.798, 0.778, 0.767
- local_gain: 0.185, 0.421, 0.263, 0.144, 0.133, 0.122, 0.120, 0.116, 0.112
- local_forget: 0.000, 0.139, 0.100, 0.129, 0.116, 0.137, 0.127, 0.128, 0.120
- global_gain: 0.346, 0.335, 0.174, 0.045, 0.038, 0.049, 0.055, 0.073, 0.074
- global_forget: 0.000, 0.041, 0.012, 0.034, 0.031, 0.062, 0.064, 0.085, 0.085
- dirichlet: 13.596, 2.031, 0.866, 0.526, 0.361, 0.258, 0.189, 0.139, 0.104
- mad: 0.740, 0.389, 0.267, 0.222, 0.199, 0.184, 0.171, 0.157, 0.144
- rank: 5.744, 5.044, 4.449, 4.070, 3.790, 3.598, 3.456, 3.355, 3.280
- coverage: 0.002, 0.014, 0.079, 0.309, 0.758, 0.982, 0.999, 1.000, 1.000
- private_r2: 0.944, 0.153, 0.367, 0.127, 0.118, 0.040, 0.021, -0.008, -0.013

worsening-hop absolute error:
- local_mi: 1.250 ± 1.488; exact 0.375; pred hop 4.38
- global_mi: 0.875 ± 0.991; exact 0.375; pred hop 5.00
- local_r2: 1.250 ± 1.488; exact 0.375; pred hop 4.38
- local_net: 0.375 ± 0.518; exact 0.625; pred hop 4.50
- forget_dominates: 0.625 ± 1.061; exact 0.625; pred hop 4.25
- dirichlet_min: 3.375 ± 1.598; exact 0.125; pred hop 8.00
- dirichlet_half: 3.625 ± 1.598; exact 0.000; pred hop 1.00
- dirichlet_tenth: 2.625 ± 1.598; exact 0.000; pred hop 2.00
- dirichlet_drop: 4.625 ± 1.598; exact 0.000; pred hop 0.00
- mad_half: 2.750 ± 1.669; exact 0.000; pred hop 1.88
- rank_half: 3.375 ± 1.598; exact 0.125; pred hop 8.00
- coverage_90: 1.125 ± 1.126; exact 0.375; pred hop 5.00
- private_peak: 3.625 ± 1.598; exact 0.000; pred hop 1.00
- train_mse: 0.375 ± 0.518; exact 0.625; pred hop 4.75

paired abs-error differences:
- local_mi_minus_dirichlet_half: -2.375, t=-4.20, p=0.0040
- local_mi_minus_dirichlet_tenth: -1.375, t=-2.43, p=0.0452
- local_mi_minus_dirichlet_drop: -3.375, t=-5.97, p=0.0006
- local_mi_minus_mad_half: -1.500, t=-2.39, p=0.0479
- local_mi_minus_rank_half: -2.125, t=-2.27, p=0.0571
- local_mi_minus_coverage_90: 0.125, t=0.22, p=0.8357
- local_mi_minus_dirichlet_min: -2.125, t=-2.27, p=0.0571
- global_mi_minus_dirichlet_half: -2.750, t=-5.23, p=0.0012
- local_r2_minus_dirichlet_half: -2.375, t=-4.20, p=0.0040
- forget_dominates_minus_dirichlet_half: -3.000, t=-9.17, p=0.0000
- local_net_minus_dirichlet_half: -3.250, t=-6.62, p=0.0003
- local_mi_minus_global_mi: 0.375, t=0.60, p=0.5674
- local_mi_minus_train_mse: 0.875, t=1.70, p=0.1334
- global_mi_minus_train_mse: 0.500, t=1.53, p=0.1705

Spearman vs negative val MSE:
- local_mi: 0.696 ± 0.295
- global_mi: 0.762 ± 0.151
- local_net: 0.877 ± 0.146
- dirichlet: -0.281 ± 0.476
- mad: -0.281 ± 0.476
- rank: -0.281 ± 0.476
- coverage: 0.283 ± 0.471
- private_r2: -0.233 ± 0.454

## task long

mean degree: 6.32 ± 0.16
best val hop: 6.75 ± 1.16; worsening hop: 7.38 ± 0.74
test MSE hop0 0.759 ± 0.288; best 0.120 ± 0.017; last 0.123 ± 0.024
skip test MSE best 0.119; last 0.119
local MI gain-then-loss rate: 0.875; global MI rise-then-fall rate: 0.625
forget exceeds gain at worsening hop: 0.5
Dirichlet already lower at best hop: 1.000

hop curves (mean):
- test_mse: 0.759, 0.331, 0.192, 0.152, 0.133, 0.126, 0.123, 0.123, 0.123
- val_mse: 0.740, 0.287, 0.177, 0.131, 0.116, 0.109, 0.107, 0.107, 0.108
- train_mse: 0.675, 0.282, 0.171, 0.129, 0.115, 0.109, 0.108, 0.108, 0.110
- skip_test_mse: 0.759, 0.340, 0.182, 0.147, 0.134, 0.127, 0.123, 0.121, 0.119
- local_mi: 0.130, 0.466, 0.662, 0.761, 0.788, 0.795, 0.790, 0.783, 0.775
- global_mi: 0.270, 0.692, 0.936, 1.079, 1.133, 1.155, 1.171, 1.158, 1.153
- local_gain: 0.130, 0.502, 0.332, 0.234, 0.156, 0.132, 0.115, 0.112, 0.105
- local_forget: 0.000, 0.101, 0.100, 0.095, 0.102, 0.108, 0.113, 0.117, 0.114
- global_gain: 0.270, 0.428, 0.264, 0.166, 0.080, 0.057, 0.043, 0.052, 0.057
- global_forget: 0.000, 0.012, 0.017, 0.025, 0.023, 0.028, 0.037, 0.052, 0.062
- dirichlet: 13.596, 2.031, 0.866, 0.526, 0.361, 0.258, 0.189, 0.139, 0.104
- mad: 0.740, 0.389, 0.267, 0.222, 0.199, 0.184, 0.171, 0.157, 0.144
- rank: 5.744, 5.044, 4.449, 4.070, 3.790, 3.598, 3.456, 3.355, 3.280
- coverage: 0.002, 0.014, 0.079, 0.309, 0.758, 0.982, 0.999, 1.000, 1.000
- private_r2: 0.944, 0.153, 0.367, 0.127, 0.118, 0.040, 0.021, -0.008, -0.013

worsening-hop absolute error:
- local_mi: 1.250 ± 0.886; exact 0.125; pred hop 6.12
- global_mi: 0.750 ± 0.886; exact 0.500; pred hop 7.12
- local_r2: 1.000 ± 0.535; exact 0.125; pred hop 6.38
- local_net: 1.000 ± 0.756; exact 0.250; pred hop 6.88
- forget_dominates: 1.000 ± 0.756; exact 0.250; pred hop 6.88
- dirichlet_min: 0.625 ± 0.744; exact 0.500; pred hop 8.00
- dirichlet_half: 6.375 ± 0.744; exact 0.000; pred hop 1.00
- dirichlet_tenth: 5.375 ± 0.744; exact 0.000; pred hop 2.00
- dirichlet_drop: 7.375 ± 0.744; exact 0.000; pred hop 0.00
- mad_half: 5.500 ± 0.926; exact 0.000; pred hop 1.88
- rank_half: 0.625 ± 0.744; exact 0.500; pred hop 8.00
- coverage_90: 2.375 ± 0.744; exact 0.000; pred hop 5.00
- private_peak: 6.375 ± 0.744; exact 0.000; pred hop 1.00
- train_mse: 0.500 ± 0.535; exact 0.500; pred hop 7.38

paired abs-error differences:
- local_mi_minus_dirichlet_half: -5.125, t=-11.63, p=0.0000
- local_mi_minus_dirichlet_tenth: -4.125, t=-9.36, p=0.0000
- local_mi_minus_dirichlet_drop: -6.125, t=-13.90, p=0.0000
- local_mi_minus_mad_half: -4.250, t=-8.66, p=0.0001
- local_mi_minus_rank_half: 0.625, t=1.67, p=0.1395
- local_mi_minus_coverage_90: -1.125, t=-2.55, p=0.0379
- local_mi_minus_dirichlet_min: 0.625, t=1.67, p=0.1395
- global_mi_minus_dirichlet_half: -5.625, t=-10.56, p=0.0000
- local_r2_minus_dirichlet_half: -5.375, t=-16.59, p=0.0000
- forget_dominates_minus_dirichlet_half: -5.375, t=-14.33, p=0.0000
- local_net_minus_dirichlet_half: -5.375, t=-14.33, p=0.0000
- local_mi_minus_global_mi: 0.500, t=1.53, p=0.1705
- local_mi_minus_train_mse: 0.750, t=2.39, p=0.0479
- global_mi_minus_train_mse: 0.250, t=1.53, p=0.1705

Spearman vs negative val MSE:
- local_mi: 0.842 ± 0.127
- global_mi: 0.890 ± 0.083
- local_net: 0.894 ± 0.102
- dirichlet: -0.890 ± 0.108
- mad: -0.890 ± 0.108
- rank: -0.890 ± 0.108
- coverage: 0.896 ± 0.104
- private_r2: -0.815 ± 0.097

## task private

mean degree: 6.32 ± 0.16
best val hop: 0.00 ± 0.00; worsening hop: 1.00 ± 0.00
test MSE hop0 0.199 ± 0.021; best 0.199 ± 0.021; last 2.137 ± 0.390
skip test MSE best 0.198; last 0.220
local MI gain-then-loss rate: 0.000; global MI rise-then-fall rate: 0.000
forget exceeds gain at worsening hop: 1.0
Dirichlet already lower at best hop: 0.000

hop curves (mean):
- test_mse: 0.199, 1.941, 1.411, 1.902, 1.868, 2.016, 2.048, 2.108, 2.137
- val_mse: 0.194, 1.888, 1.280, 1.796, 1.718, 1.886, 1.909, 1.983, 2.017
- train_mse: 0.189, 1.728, 1.285, 1.744, 1.723, 1.861, 1.893, 1.948, 1.975
- skip_test_mse: 0.199, 0.204, 0.210, 0.215, 0.217, 0.218, 0.219, 0.219, 0.220
- local_mi: 0.956, 0.014, 0.090, 0.013, 0.017, 0.008, 0.007, 0.005, 0.004
- global_mi: 1.154, 0.059, 0.206, 0.045, 0.062, 0.026, 0.015, 0.009, 0.004
- local_gain: 0.956, 0.098, 0.290, 0.210, 0.114, 0.193, 0.082, 0.141, 0.080
- local_forget: 0.000, 1.193, 0.113, 0.388, 0.095, 0.240, 0.087, 0.155, 0.085
- global_gain: 1.154, 0.011, 0.170, 0.143, 0.019, 0.131, 0.023, 0.091, 0.042
- global_forget: 0.000, 1.118, 0.021, 0.296, 0.012, 0.170, 0.032, 0.106, 0.048
- dirichlet: 13.596, 2.031, 0.866, 0.526, 0.361, 0.258, 0.189, 0.139, 0.104
- mad: 0.740, 0.389, 0.267, 0.222, 0.199, 0.184, 0.171, 0.157, 0.144
- rank: 5.744, 5.044, 4.449, 4.070, 3.790, 3.598, 3.456, 3.355, 3.280
- coverage: 0.002, 0.014, 0.079, 0.309, 0.758, 0.982, 0.999, 1.000, 1.000
- private_r2: 0.944, 0.153, 0.367, 0.127, 0.118, 0.040, 0.021, -0.008, -0.013

worsening-hop absolute error:
- local_mi: 0.000 ± 0.000; exact 1.000; pred hop 1.00
- global_mi: 0.000 ± 0.000; exact 1.000; pred hop 1.00
- local_r2: 0.000 ± 0.000; exact 1.000; pred hop 1.00
- local_net: 0.000 ± 0.000; exact 1.000; pred hop 1.00
- forget_dominates: 0.000 ± 0.000; exact 1.000; pred hop 1.00
- dirichlet_min: 7.000 ± 0.000; exact 0.000; pred hop 8.00
- dirichlet_half: 0.000 ± 0.000; exact 1.000; pred hop 1.00
- dirichlet_tenth: 1.000 ± 0.000; exact 0.000; pred hop 2.00
- dirichlet_drop: 1.000 ± 0.000; exact 0.000; pred hop 0.00
- mad_half: 0.875 ± 0.354; exact 0.125; pred hop 1.88
- rank_half: 7.000 ± 0.000; exact 0.000; pred hop 8.00
- coverage_90: 4.000 ± 0.000; exact 0.000; pred hop 5.00
- private_peak: 0.000 ± 0.000; exact 1.000; pred hop 1.00
- train_mse: 0.000 ± 0.000; exact 1.000; pred hop 1.00

paired abs-error differences:
- local_mi_minus_dirichlet_half: 0.000, t=0.00, p=1.0000
- local_mi_minus_dirichlet_tenth: -1.000, t=-inf, p=0.0000
- local_mi_minus_dirichlet_drop: -1.000, t=-inf, p=0.0000
- local_mi_minus_mad_half: -0.875, t=-7.00, p=0.0002
- local_mi_minus_rank_half: -7.000, t=-inf, p=0.0000
- local_mi_minus_coverage_90: -4.000, t=-inf, p=0.0000
- local_mi_minus_dirichlet_min: -7.000, t=-inf, p=0.0000
- global_mi_minus_dirichlet_half: 0.000, t=0.00, p=1.0000
- local_r2_minus_dirichlet_half: 0.000, t=0.00, p=1.0000
- forget_dominates_minus_dirichlet_half: 0.000, t=0.00, p=1.0000
- local_net_minus_dirichlet_half: 0.000, t=0.00, p=1.0000
- local_mi_minus_global_mi: 0.000, t=0.00, p=1.0000
- local_mi_minus_train_mse: 0.000, t=0.00, p=1.0000
- global_mi_minus_train_mse: 0.000, t=0.00, p=1.0000

Spearman vs negative val MSE:
- local_mi: 0.879 ± 0.112
- global_mi: 0.827 ± 0.157
- local_net: 0.887 ± 0.116
- dirichlet: 0.769 ± 0.144
- mad: 0.769 ± 0.144
- rank: 0.769 ± 0.144
- coverage: -0.767 ± 0.147
- private_r2: 0.819 ± 0.107

