# Idea 21 retest

CPU seconds: 935.1
Seeds: [2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108]
Nodes: 384; train labels: 144; val labels: 36

## sage_varying

window slope sd 0.389 ± 0.018; |beta| 0.809 ± 0.070; GraphLIME window 18.384 ± 0.272; direct labeled support 6.624 ± 0.140; val MSE 0.143 ± 0.044; epochs 82.875 ± 28.995; GNN |nb| 0.241 ± 0.055; true |nb| 0.000 ± 0.000; |mixed partial| 0.376 ± 0.055; corr(mix, GraphLIME err) 0.120 ± 0.092; leftover AUROC 0.479 ± 0.045; mix AUROC 0.551 ± 0.025

| method | test MSE | slope RMSE | sign acc | nb RMSE | pred fid | resp fid | nb fid | joint fid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gnn | 0.143 ± 0.026 | 0.372 ± 0.026 | 0.944 ± 0.030 | 0.309 ± 0.063 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| graphlime | 0.146 ± 0.022 | 0.212 ± 0.022 | 0.965 ± 0.034 | 0.514 ± 0.039 | 0.231 ± 0.028 | 0.380 ± 0.030 | 0.559 ± 0.061 | 0.413 ± 0.030 |
| graphlime2 | 0.315 ± 0.053 | 0.501 ± 0.044 | 0.953 ± 0.039 | 0.322 ± 0.043 | 0.464 ± 0.031 | 0.560 ± 0.036 | 0.413 ± 0.076 | 0.484 ± 0.032 |
| perturb_surrogate | 0.136 ± 0.024 | 0.203 ± 0.018 | 0.969 ± 0.026 | 0.391 ± 0.031 | 0.139 ± 0.012 | 0.352 ± 0.031 | 0.415 ± 0.039 | 0.325 ± 0.020 |
| retrofit | 0.191 ± 0.042 | 0.254 ± 0.017 | 0.971 ± 0.021 | 0.301 ± 0.061 | 0.255 ± 0.022 | 0.163 ± 0.012 | 0.021 ± 0.002 | 0.175 ± 0.012 |
| old_window_match | 0.139 ± 0.020 | 0.200 ± 0.022 | 0.969 ± 0.027 | 0.158 ± 0.030 | 0.230 ± 0.028 | 0.364 ± 0.027 | 0.255 ± 0.053 | 0.291 ± 0.014 |
| hard_response | 0.298 ± 0.085 | 0.372 ± 0.026 | 0.944 ± 0.030 | 0.309 ± 0.063 | 0.366 ± 0.040 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.211 ± 0.023 |
| direct_head | 0.497 ± 0.093 | 0.477 ± 0.044 | 0.875 ± 0.042 | 1.011 ± 0.104 | 0.663 ± 0.079 | 0.560 ± 0.047 | 1.048 ± 0.092 | 0.788 ± 0.042 |
| dnx_sgc | 0.919 ± 0.095 | 0.883 ± 0.052 | 0.582 ± 0.098 | 0.238 ± 0.114 | 0.888 ± 0.024 | 0.894 ± 0.046 | 0.384 ± 0.077 | 0.762 ± 0.030 |
| lime | 0.134 ± 0.026 | 0.294 ± 0.037 | 0.959 ± 0.025 | 0.000 ± 0.000 | 0.061 ± 0.011 | 0.184 ± 0.029 | 0.309 ± 0.063 | 0.212 ± 0.032 |

Paired differences, first minus second (negative means first is better):

- retrofit vs graphlime: test_mse diff 0.045, t = 4.25; slope_rmse diff 0.042, t = 5.14; pred_fid diff 0.024, t = 4.44; resp_fid diff -0.218, t = -29.87; nb_fid diff -0.537, t = -25.14; joint_fid diff -0.238, t = -24.46
- retrofit vs graphlime2: test_mse diff -0.124, t = -8.17; slope_rmse diff -0.247, t = -14.03; pred_fid diff -0.208, t = -16.93; resp_fid diff -0.397, t = -27.88; nb_fid diff -0.392, t = -14.77; joint_fid diff -0.309, t = -23.72
- retrofit vs perturb_surrogate: test_mse diff 0.055, t = 7.27; slope_rmse diff 0.051, t = 7.64; pred_fid diff 0.116, t = 20.04; resp_fid diff -0.189, t = -22.81; nb_fid diff -0.394, t = -29.40; joint_fid diff -0.150, t = -20.26
- perturb_surrogate vs graphlime: test_mse diff -0.010, t = -2.18; slope_rmse diff -0.009, t = -3.20; pred_fid diff -0.091, t = -13.41; resp_fid diff -0.028, t = -15.98; nb_fid diff -0.144, t = -11.52; joint_fid diff -0.088, t = -15.23
- retrofit vs old_window_match: test_mse diff 0.052, t = 4.75; slope_rmse diff 0.054, t = 7.70; pred_fid diff 0.025, t = 4.12; resp_fid diff -0.201, t = -30.91; nb_fid diff -0.234, t = -12.70; joint_fid diff -0.115, t = -25.09
- retrofit vs hard_response: test_mse diff -0.107, t = -6.86; slope_rmse diff -0.118, t = -24.44; pred_fid diff -0.111, t = -12.46; resp_fid diff 0.163, t = 37.22; nb_fid diff 0.021, t = 25.81; joint_fid diff -0.036, t = -6.75
- retrofit vs lime: test_mse diff 0.057, t = 8.29; slope_rmse diff -0.040, t = -4.07; pred_fid diff 0.194, t = 27.98; resp_fid diff -0.021, t = -2.14; nb_fid diff -0.287, t = -13.09; joint_fid diff -0.036, t = -2.84
- retrofit vs dnx_sgc: test_mse diff -0.728, t = -29.19; slope_rmse diff -0.629, t = -33.19; pred_fid diff -0.633, t = -91.17; resp_fid diff -0.732, t = -40.12; nb_fid diff -0.363, t = -13.54; joint_fid diff -0.587, t = -46.90
- retrofit vs direct_head: test_mse diff -0.305, t = -12.11; slope_rmse diff -0.223, t = -18.42; pred_fid diff -0.408, t = -14.87; resp_fid diff -0.397, t = -24.38; nb_fid diff -1.027, t = -31.55; joint_fid diff -0.612, t = -42.79
- retrofit vs gnn: test_mse diff 0.048, t = 7.09; slope_rmse diff -0.118, t = -24.44; pred_fid diff 0.255, t = 33.22; resp_fid diff 0.163, t = 37.22; nb_fid diff 0.021, t = 25.81; joint_fid diff 0.175, t = 40.53
- hard_response vs graphlime: test_mse diff 0.152, t = 5.92; slope_rmse diff 0.159, t = 13.85; pred_fid diff 0.135, t = 12.53; resp_fid diff -0.380, t = -36.28; nb_fid diff -0.559, t = -25.91; joint_fid diff -0.202, t = -16.71
- hard_response vs lime: test_mse diff 0.164, t = 7.46; slope_rmse diff 0.078, t = 7.75; pred_fid diff 0.305, t = 20.43; resp_fid diff -0.184, t = -17.66; nb_fid diff -0.309, t = -13.82; joint_fid diff -0.000, t = -0.03
- graphlime vs dnx_sgc: test_mse diff -0.772, t = -23.29; slope_rmse diff -0.671, t = -29.35; pred_fid diff -0.658, t = -64.49; resp_fid diff -0.514, t = -29.16; nb_fid diff 0.175, t = 4.61; joint_fid diff -0.349, t = -22.77
- graphlime vs direct_head: test_mse diff -0.350, t = -11.38; slope_rmse diff -0.264, t = -17.43; pred_fid diff -0.432, t = -15.69; resp_fid diff -0.180, t = -13.87; nb_fid diff -0.489, t = -13.54; joint_fid diff -0.374, t = -24.53
- old_window_match vs graphlime: test_mse diff -0.007, t = -5.44; slope_rmse diff -0.013, t = -3.06; pred_fid diff -0.001, t = -0.37; resp_fid diff -0.017, t = -9.22; nb_fid diff -0.303, t = -15.74; joint_fid diff -0.123, t = -16.21
- lime vs graphlime: test_mse diff -0.012, t = -1.83; slope_rmse diff 0.082, t = 5.28; pred_fid diff -0.170, t = -18.56; resp_fid diff -0.197, t = -23.70; nb_fid diff -0.250, t = -9.66; joint_fid diff -0.202, t = -15.35

## sage_interaction

window slope sd 0.654 ± 0.032; |beta| 0.619 ± 0.043; GraphLIME window 18.384 ± 0.272; direct labeled support 6.624 ± 0.140; val MSE 0.224 ± 0.088; epochs 100.375 ± 26.235; GNN |nb| 1.914 ± 0.186; true |nb| 2.483 ± 0.097; |mixed partial| 2.200 ± 0.244; corr(mix, GraphLIME err) 0.133 ± 0.112; leftover AUROC 0.517 ± 0.035; mix AUROC 0.515 ± 0.054

| method | test MSE | slope RMSE | sign acc | nb RMSE | pred fid | resp fid | nb fid | joint fid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gnn | 0.211 ± 0.037 | 0.496 ± 0.035 | 0.801 ± 0.037 | 1.332 ± 0.189 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| graphlime | 0.449 ± 0.083 | 0.736 ± 0.063 | 0.629 ± 0.054 | 3.176 ± 0.103 | 0.510 ± 0.053 | 0.731 ± 0.040 | 2.429 ± 0.239 | 1.494 ± 0.136 |
| graphlime2 | 0.491 ± 0.078 | 0.712 ± 0.035 | 0.651 ± 0.046 | 3.142 ± 0.108 | 0.557 ± 0.038 | 0.704 ± 0.014 | 2.343 ± 0.235 | 1.449 ± 0.129 |
| perturb_surrogate | 0.233 ± 0.053 | 0.681 ± 0.061 | 0.673 ± 0.052 | 2.428 ± 0.130 | 0.247 ± 0.020 | 0.679 ± 0.036 | 1.639 ± 0.145 | 1.035 ± 0.082 |
| retrofit | 0.309 ± 0.075 | 0.517 ± 0.039 | 0.790 ± 0.039 | 1.368 ± 0.191 | 0.417 ± 0.069 | 0.338 ± 0.034 | 0.099 ± 0.015 | 0.316 ± 0.043 |
| old_window_match | 0.496 ± 0.096 | 0.718 ± 0.057 | 0.636 ± 0.058 | 3.084 ± 0.131 | 0.554 ± 0.072 | 0.709 ± 0.036 | 2.282 ± 0.264 | 1.417 ± 0.151 |
| hard_response | 0.567 ± 0.245 | 0.496 ± 0.035 | 0.801 ± 0.037 | 1.332 ± 0.189 | 0.660 ± 0.145 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.381 ± 0.084 |
| direct_head | 1.361 ± 0.207 | 0.868 ± 0.046 | 0.581 ± 0.036 | 3.609 ± 0.155 | 1.063 ± 0.074 | 0.854 ± 0.030 | 2.920 ± 0.201 | 1.861 ± 0.110 |
| dnx_sgc | 0.676 ± 0.095 | 0.767 ± 0.039 | 0.535 ± 0.070 | 3.117 ± 0.119 | 0.706 ± 0.048 | 0.750 ± 0.038 | 2.340 ± 0.220 | 1.477 ± 0.116 |
| lime | 0.198 ± 0.039 | 0.393 ± 0.023 | 0.854 ± 0.026 | 3.110 ± 0.114 | 0.074 ± 0.008 | 0.248 ± 0.028 | 2.313 ± 0.217 | 1.344 ± 0.124 |

Paired differences, first minus second (negative means first is better):

- retrofit vs graphlime: test_mse diff -0.140, t = -4.02; slope_rmse diff -0.218, t = -16.76; pred_fid diff -0.092, t = -5.09; resp_fid diff -0.393, t = -87.31; nb_fid diff -2.330, t = -28.59; joint_fid diff -1.178, t = -27.61
- retrofit vs graphlime2: test_mse diff -0.182, t = -5.02; slope_rmse diff -0.195, t = -36.02; pred_fid diff -0.140, t = -8.59; resp_fid diff -0.366, t = -31.26; nb_fid diff -2.245, t = -27.68; joint_fid diff -1.134, t = -25.79
- retrofit vs perturb_surrogate: test_mse diff 0.076, t = 2.23; slope_rmse diff -0.163, t = -13.31; pred_fid diff 0.171, t = 7.15; resp_fid diff -0.341, t = -106.28; nb_fid diff -1.541, t = -32.20; joint_fid diff -0.719, t = -32.70
- perturb_surrogate vs graphlime: test_mse diff -0.216, t = -13.66; slope_rmse diff -0.055, t = -18.30; pred_fid diff -0.263, t = -19.03; resp_fid diff -0.052, t = -18.14; nb_fid diff -0.789, t = -19.69; joint_fid diff -0.459, t = -19.69
- retrofit vs old_window_match: test_mse diff -0.187, t = -5.18; slope_rmse diff -0.201, t = -18.54; pred_fid diff -0.136, t = -7.69; resp_fid diff -0.370, t = -80.36; nb_fid diff -2.183, t = -24.18; joint_fid diff -1.101, t = -23.29
- retrofit vs hard_response: test_mse diff -0.258, t = -4.17; slope_rmse diff 0.021, t = 1.54; pred_fid diff -0.243, t = -8.89; resp_fid diff 0.338, t = 27.89; nb_fid diff 0.099, t = 19.09; joint_fid diff -0.066, t = -4.47
- retrofit vs lime: test_mse diff 0.111, t = 3.28; slope_rmse diff 0.124, t = 10.37; pred_fid diff 0.343, t = 13.12; resp_fid diff 0.090, t = 5.12; nb_fid diff -2.214, t = -29.51; joint_fid diff -1.028, t = -23.33
- retrofit vs dnx_sgc: test_mse diff -0.367, t = -7.83; slope_rmse diff -0.250, t = -21.04; pred_fid diff -0.288, t = -12.65; resp_fid diff -0.412, t = -20.98; nb_fid diff -2.241, t = -30.00; joint_fid diff -1.161, t = -31.50
- retrofit vs direct_head: test_mse diff -1.052, t = -14.10; slope_rmse diff -0.351, t = -43.19; pred_fid diff -0.645, t = -26.68; resp_fid diff -0.516, t = -103.18; nb_fid diff -2.821, t = -40.91; joint_fid diff -1.546, t = -43.36
- retrofit vs gnn: test_mse diff 0.098, t = 2.92; slope_rmse diff 0.021, t = 1.54; pred_fid diff 0.417, t = 17.04; resp_fid diff 0.338, t = 27.89; nb_fid diff 0.099, t = 19.09; joint_fid diff 0.316, t = 20.92
- hard_response vs graphlime: test_mse diff 0.118, t = 1.39; slope_rmse diff -0.240, t = -9.26; pred_fid diff 0.151, t = 3.67; resp_fid diff -0.731, t = -51.20; nb_fid diff -2.429, t = -28.74; joint_fid diff -1.113, t = -24.74
- hard_response vs lime: test_mse diff 0.369, t = 3.93; slope_rmse diff 0.103, t = 15.24; pred_fid diff 0.586, t = 11.17; resp_fid diff -0.248, t = -24.72; nb_fid diff -2.313, t = -30.10; joint_fid diff -0.963, t = -18.74
- graphlime vs dnx_sgc: test_mse diff -0.226, t = -6.24; slope_rmse diff -0.032, t = -1.46; pred_fid diff -0.196, t = -8.35; resp_fid diff -0.019, t = -0.85; nb_fid diff 0.089, t = 2.94; joint_fid diff 0.017, t = 1.15
- graphlime vs direct_head: test_mse diff -0.912, t = -15.90; slope_rmse diff -0.133, t = -11.64; pred_fid diff -0.553, t = -21.01; resp_fid diff -0.123, t = -16.92; nb_fid diff -0.491, t = -9.76; joint_fid diff -0.367, t = -13.07
- old_window_match vs graphlime: test_mse diff 0.047, t = 5.22; slope_rmse diff -0.018, t = -4.55; pred_fid diff 0.044, t = 5.14; resp_fid diff -0.023, t = -6.40; nb_fid diff -0.147, t = -7.29; joint_fid diff -0.077, t = -7.01
- lime vs graphlime: test_mse diff -0.251, t = -10.97; slope_rmse diff -0.342, t = -15.29; pred_fid diff -0.435, t = -21.52; resp_fid diff -0.484, t = -26.64; nb_fid diff -0.116, t = -3.58; joint_fid diff -0.150, t = -7.55

## gcn_varying

window slope sd 0.389 ± 0.018; |beta| 0.809 ± 0.070; GraphLIME window 18.384 ± 0.272; direct labeled support 6.624 ± 0.140; val MSE 0.582 ± 0.138; epochs 76.125 ± 17.192; GNN |nb| 1.357 ± 0.677; true |nb| 0.000 ± 0.000; |mixed partial| 0.215 ± 0.196; corr(mix, GraphLIME err) 0.077 ± 0.311; leftover AUROC 0.569 ± 0.059; mix AUROC 0.519 ± 0.120

| method | test MSE | slope RMSE | sign acc | nb RMSE | pred fid | resp fid | nb fid | joint fid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gnn | 0.750 ± 0.162 | 0.593 ± 0.147 | 0.925 ± 0.112 | 1.547 ± 0.771 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| graphlime | 0.678 ± 0.229 | 0.664 ± 0.136 | 0.916 ± 0.104 | 0.579 ± 0.236 | 0.268 ± 0.139 | 0.148 ± 0.083 | 1.257 ± 0.659 | 0.748 ± 0.391 |
| graphlime2 | 0.738 ± 0.190 | 0.755 ± 0.088 | 0.883 ± 0.130 | 0.354 ± 0.125 | 0.327 ± 0.157 | 0.210 ± 0.117 | 1.350 ± 0.713 | 0.812 ± 0.425 |
| perturb_surrogate | 0.697 ± 0.207 | 0.653 ± 0.136 | 0.917 ± 0.112 | 0.747 ± 0.330 | 0.150 ± 0.078 | 0.142 ± 0.085 | 0.983 ± 0.543 | 0.580 ± 0.320 |
| retrofit | 0.798 ± 0.156 | 0.611 ± 0.152 | 0.925 ± 0.111 | 1.504 ± 0.745 | 0.395 ± 0.229 | 0.063 ± 0.037 | 0.049 ± 0.031 | 0.233 ± 0.135 |
| old_window_match | 0.780 ± 0.171 | 0.637 ± 0.145 | 0.924 ± 0.112 | 1.286 ± 0.631 | 0.362 ± 0.202 | 0.117 ± 0.077 | 0.462 ± 0.248 | 0.346 ± 0.189 |
| hard_response | 0.790 ± 0.155 | 0.593 ± 0.147 | 0.925 ± 0.112 | 1.547 ± 0.771 | 0.414 ± 0.246 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.239 ± 0.142 |
| direct_head | 0.497 ± 0.093 | 0.477 ± 0.044 | 0.875 ± 0.042 | 1.011 ± 0.104 | 0.899 ± 0.064 | 0.594 ± 0.113 | 1.890 ± 0.563 | 1.274 ± 0.242 |
| dnx_sgc | 0.958 ± 0.106 | 0.882 ± 0.053 | 0.607 ± 0.065 | 0.281 ± 0.134 | 0.435 ± 0.203 | 0.331 ± 0.191 | 1.513 ± 0.788 | 0.931 ± 0.478 |
| lime | 0.749 ± 0.162 | 0.596 ± 0.148 | 0.928 ± 0.115 | 0.000 ± 0.000 | 0.006 ± 0.005 | 0.023 ± 0.021 | 1.547 ± 0.771 | 0.893 ± 0.445 |

Paired differences, first minus second (negative means first is better):

- retrofit vs graphlime: test_mse diff 0.119, t = 2.71; slope_rmse diff -0.053, t = -6.18; pred_fid diff 0.127, t = 3.86; resp_fid diff -0.085, t = -5.20; nb_fid diff -1.209, t = -5.43; joint_fid diff -0.515, t = -5.60
- retrofit vs graphlime2: test_mse diff 0.059, t = 2.09; slope_rmse diff -0.144, t = -5.18; pred_fid diff 0.068, t = 2.57; resp_fid diff -0.148, t = -5.09; nb_fid diff -1.301, t = -5.38; joint_fid diff -0.580, t = -5.56
- retrofit vs perturb_surrogate: test_mse diff 0.100, t = 3.04; slope_rmse diff -0.042, t = -6.03; pred_fid diff 0.244, t = 4.53; resp_fid diff -0.080, t = -4.62; nb_fid diff -0.934, t = -5.15; joint_fid diff -0.348, t = -5.24
- perturb_surrogate vs graphlime: test_mse diff 0.019, t = 1.51; slope_rmse diff -0.011, t = -4.62; pred_fid diff -0.118, t = -5.45; resp_fid diff -0.005, t = -2.53; nb_fid diff -0.274, t = -6.39; joint_fid diff -0.167, t = -6.39
- retrofit vs old_window_match: test_mse diff 0.017, t = 1.41; slope_rmse diff -0.026, t = -5.80; pred_fid diff 0.033, t = 3.38; resp_fid diff -0.055, t = -3.84; nb_fid diff -0.413, t = -5.37; joint_fid diff -0.113, t = -5.65
- retrofit vs hard_response: test_mse diff 0.007, t = 0.63; slope_rmse diff 0.018, t = 2.31; pred_fid diff -0.019, t = -2.90; resp_fid diff 0.063, t = 4.79; nb_fid diff 0.049, t = 4.50; joint_fid diff -0.006, t = -2.24
- retrofit vs lime: test_mse diff 0.048, t = 2.22; slope_rmse diff 0.015, t = 2.39; pred_fid diff 0.389, t = 4.90; resp_fid diff 0.040, t = 5.90; nb_fid diff -1.498, t = -5.71; joint_fid diff -0.661, t = -5.81
- retrofit vs dnx_sgc: test_mse diff -0.160, t = -4.33; slope_rmse diff -0.271, t = -4.92; pred_fid diff -0.040, t = -2.73; resp_fid diff -0.269, t = -4.86; nb_fid diff -1.465, t = -5.46; joint_fid diff -0.698, t = -5.61
- retrofit vs direct_head: test_mse diff 0.301, t = 4.39; slope_rmse diff 0.135, t = 2.27; pred_fid diff -0.504, t = -5.23; resp_fid diff -0.532, t = -10.27; nb_fid diff -1.841, t = -9.74; joint_fid diff -1.041, t = -23.32
- retrofit vs gnn: test_mse diff 0.048, t = 2.21; slope_rmse diff 0.018, t = 2.31; pred_fid diff 0.395, t = 4.88; resp_fid diff 0.063, t = 4.79; nb_fid diff 0.049, t = 4.50; joint_fid diff 0.233, t = 4.88
- hard_response vs graphlime: test_mse diff 0.112, t = 2.10; slope_rmse diff -0.071, t = -5.21; pred_fid diff 0.146, t = 3.75; resp_fid diff -0.148, t = -5.06; nb_fid diff -1.257, t = -5.40; joint_fid diff -0.508, t = -5.66
- hard_response vs lime: test_mse diff 0.041, t = 1.45; slope_rmse diff -0.003, t = -1.15; pred_fid diff 0.408, t = 4.78; resp_fid diff -0.023, t = -3.11; nb_fid diff -1.547, t = -5.68; joint_fid diff -0.654, t = -5.84
- graphlime vs dnx_sgc: test_mse diff -0.279, t = -4.41; slope_rmse diff -0.218, t = -4.57; pred_fid diff -0.166, t = -6.95; resp_fid diff -0.184, t = -4.56; nb_fid diff -0.256, t = -3.75; joint_fid diff -0.184, t = -4.47
- graphlime vs direct_head: test_mse diff 0.182, t = 1.90; slope_rmse diff 0.187, t = 3.56; pred_fid diff -0.630, t = -9.58; resp_fid diff -0.447, t = -6.69; nb_fid diff -0.632, t = -8.86; joint_fid diff -0.527, t = -8.20
- old_window_match vs graphlime: test_mse diff 0.102, t = 3.00; slope_rmse diff -0.027, t = -5.65; pred_fid diff 0.093, t = 4.01; resp_fid diff -0.030, t = -6.94; nb_fid diff -0.795, t = -5.39; joint_fid diff -0.402, t = -5.49
- lime vs graphlime: test_mse diff 0.071, t = 2.37; slope_rmse diff -0.068, t = -5.58; pred_fid diff -0.262, t = -5.54; resp_fid diff -0.125, t = -5.56; nb_fid diff 0.290, t = 4.49; joint_fid diff 0.146, t = 4.07

## gcn_interaction

window slope sd 0.654 ± 0.032; |beta| 0.619 ± 0.043; GraphLIME window 18.384 ± 0.272; direct labeled support 6.624 ± 0.140; val MSE 0.795 ± 0.236; epochs 114.250 ± 57.123; GNN |nb| 0.807 ± 0.587; true |nb| 2.483 ± 0.097; |mixed partial| 0.386 ± 0.407; corr(mix, GraphLIME err) 0.127 ± 0.175; leftover AUROC 0.532 ± 0.065; mix AUROC 0.514 ± 0.051

| method | test MSE | slope RMSE | sign acc | nb RMSE | pred fid | resp fid | nb fid | joint fid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gnn | 0.738 ± 0.106 | 0.743 ± 0.054 | 0.640 ± 0.039 | 3.064 ± 0.214 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| graphlime | 0.658 ± 0.136 | 0.747 ± 0.047 | 0.605 ± 0.051 | 3.114 ± 0.108 | 0.257 ± 0.170 | 0.169 ± 0.132 | 1.000 ± 0.754 | 0.605 ± 0.451 |
| graphlime2 | 0.634 ± 0.150 | 0.755 ± 0.045 | 0.610 ± 0.050 | 3.109 ± 0.120 | 0.304 ± 0.192 | 0.173 ± 0.140 | 0.988 ± 0.757 | 0.608 ± 0.454 |
| perturb_surrogate | 0.672 ± 0.130 | 0.746 ± 0.047 | 0.615 ± 0.044 | 3.058 ± 0.138 | 0.143 ± 0.094 | 0.155 ± 0.118 | 0.769 ± 0.569 | 0.461 ± 0.339 |
| retrofit | 0.648 ± 0.141 | 0.738 ± 0.051 | 0.644 ± 0.041 | 3.058 ± 0.209 | 0.326 ± 0.222 | 0.072 ± 0.056 | 0.037 ± 0.028 | 0.194 ± 0.133 |
| old_window_match | 0.664 ± 0.129 | 0.738 ± 0.052 | 0.640 ± 0.043 | 3.170 ± 0.158 | 0.295 ± 0.197 | 0.150 ± 0.126 | 0.548 ± 0.481 | 0.374 ± 0.304 |
| hard_response | 0.667 ± 0.138 | 0.743 ± 0.054 | 0.640 ± 0.039 | 3.064 ± 0.214 | 0.347 ± 0.238 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.200 ± 0.138 |
| direct_head | 1.361 ± 0.207 | 0.868 ± 0.046 | 0.581 ± 0.036 | 3.609 ± 0.155 | 0.964 ± 0.070 | 0.530 ± 0.077 | 1.907 ± 0.295 | 1.275 ± 0.144 |
| dnx_sgc | 0.713 ± 0.117 | 0.770 ± 0.042 | 0.536 ± 0.069 | 3.109 ± 0.110 | 0.322 ± 0.202 | 0.211 ± 0.154 | 1.009 ± 0.756 | 0.626 ± 0.456 |
| lime | 0.736 ± 0.106 | 0.740 ± 0.054 | 0.642 ± 0.042 | 3.110 ± 0.114 | 0.012 ± 0.013 | 0.037 ± 0.036 | 1.045 ± 0.773 | 0.604 ± 0.447 |

Paired differences, first minus second (negative means first is better):

- retrofit vs graphlime: test_mse diff -0.011, t = -0.61; slope_rmse diff -0.009, t = -1.48; pred_fid diff 0.069, t = 3.59; resp_fid diff -0.097, t = -3.58; nb_fid diff -0.963, t = -3.75; joint_fid diff -0.411, t = -3.61
- retrofit vs graphlime2: test_mse diff 0.014, t = 0.56; slope_rmse diff -0.016, t = -2.28; pred_fid diff 0.022, t = 1.62; resp_fid diff -0.101, t = -3.39; nb_fid diff -0.952, t = -3.69; joint_fid diff -0.414, t = -3.60
- retrofit vs perturb_surrogate: test_mse diff -0.024, t = -1.40; slope_rmse diff -0.007, t = -1.37; pred_fid diff 0.183, t = 4.05; resp_fid diff -0.083, t = -3.74; nb_fid diff -0.732, t = -3.83; joint_fid diff -0.267, t = -3.61
- perturb_surrogate vs graphlime: test_mse diff 0.014, t = 4.16; slope_rmse diff -0.002, t = -0.87; pred_fid diff -0.114, t = -4.24; resp_fid diff -0.014, t = -2.76; nb_fid diff -0.231, t = -3.45; joint_fid diff -0.144, t = -3.57
- retrofit vs old_window_match: test_mse diff -0.016, t = -2.22; slope_rmse diff 0.000, t = 0.01; pred_fid diff 0.031, t = 3.02; resp_fid diff -0.078, t = -3.12; nb_fid diff -0.512, t = -3.19; joint_fid diff -0.179, t = -2.90
- retrofit vs hard_response: test_mse diff -0.019, t = -1.24; slope_rmse diff -0.005, t = -0.63; pred_fid diff -0.021, t = -3.30; resp_fid diff 0.072, t = 3.67; nb_fid diff 0.037, t = 3.75; joint_fid diff -0.006, t = -2.69
- retrofit vs lime: test_mse diff -0.089, t = -3.95; slope_rmse diff -0.002, t = -0.37; pred_fid diff 0.315, t = 4.22; resp_fid diff 0.035, t = 4.11; nb_fid diff -1.008, t = -3.82; joint_fid diff -0.410, t = -3.63
- retrofit vs dnx_sgc: test_mse diff -0.065, t = -2.67; slope_rmse diff -0.031, t = -3.63; pred_fid diff 0.004, t = 0.21; resp_fid diff -0.138, t = -3.93; nb_fid diff -0.972, t = -3.78; joint_fid diff -0.432, t = -3.72
- retrofit vs direct_head: test_mse diff -0.713, t = -10.93; slope_rmse diff -0.130, t = -13.03; pred_fid diff -0.638, t = -7.71; resp_fid diff -0.458, t = -11.03; nb_fid diff -1.871, t = -19.45; joint_fid diff -1.081, t = -32.24
- retrofit vs gnn: test_mse diff -0.090, t = -3.93; slope_rmse diff -0.005, t = -0.63; pred_fid diff 0.326, t = 4.15; resp_fid diff 0.072, t = 3.67; nb_fid diff 0.037, t = 3.75; joint_fid diff 0.194, t = 4.13
- hard_response vs graphlime: test_mse diff 0.009, t = 0.29; slope_rmse diff -0.005, t = -0.37; pred_fid diff 0.090, t = 3.63; resp_fid diff -0.169, t = -3.63; nb_fid diff -1.000, t = -3.75; joint_fid diff -0.404, t = -3.59
- hard_response vs lime: test_mse diff -0.069, t = -3.36; slope_rmse diff 0.003, t = 1.19; pred_fid diff 0.336, t = 4.19; resp_fid diff -0.037, t = -2.91; nb_fid diff -1.045, t = -3.82; joint_fid diff -0.403, t = -3.60
- graphlime vs dnx_sgc: test_mse diff -0.055, t = -2.71; slope_rmse diff -0.022, t = -3.83; pred_fid diff -0.065, t = -3.07; resp_fid diff -0.041, t = -3.12; nb_fid diff -0.009, t = -0.22; joint_fid diff -0.022, t = -0.83
- graphlime vs direct_head: test_mse diff -0.703, t = -11.31; slope_rmse diff -0.121, t = -10.35; pred_fid diff -0.707, t = -10.84; resp_fid diff -0.361, t = -5.54; nb_fid diff -0.908, t = -4.75; joint_fid diff -0.671, t = -5.39
- old_window_match vs graphlime: test_mse diff 0.005, t = 0.43; slope_rmse diff -0.009, t = -2.86; pred_fid diff 0.038, t = 3.56; resp_fid diff -0.019, t = -5.03; nb_fid diff -0.451, t = -3.82; joint_fid diff -0.231, t = -3.70
- lime vs graphlime: test_mse diff 0.078, t = 3.06; slope_rmse diff -0.007, t = -0.66; pred_fid diff -0.245, t = -4.38; resp_fid diff -0.132, t = -3.81; nb_fid diff 0.046, t = 1.72; joint_fid diff -0.001, t = -0.05

