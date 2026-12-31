# Idea 76 explanation-preserving coarsening

seeds=8, n=512, CPU seconds=15.5

## regime = aligned
fine local-head slope RMSE vs true: 0.219 ± 0.011
fine local-head sign accuracy: 0.997 ± 0.002
mean training nodes in the local neighborhood: 15.170 ± 0.172

### target coarse size 32
fine-graph local head test MSE: 0.273 ± 0.039

| method | test MSE | slope RMSE vs true | slope RMSE vs fine head | sign acc | mixed-node frac | partition RMSE | coarse nbr |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 0.984 ± 0.336 | 0.795 ± 0.104 | 0.762 ± 0.101 | 0.831 ± 0.075 | 0.693 ± 0.102 | 0.620 ± 0.068 | 10.227 ± 1.501 |
| spectral | 0.496 ± 0.147 | 0.440 ± 0.149 | 0.442 ± 0.121 | 0.936 ± 0.054 | 0.000 ± 0.000 | 0.000 ± 0.000 | 4.879 ± 0.575 |
| variation | 0.452 ± 0.180 | 0.385 ± 0.099 | 0.417 ± 0.094 | 0.961 ± 0.060 | 0.063 ± 0.046 | 0.121 ± 0.055 | 4.305 ± 0.145 |
| response_variation | 1.665 ± 0.758 | 0.783 ± 0.186 | 0.758 ± 0.162 | 0.852 ± 0.072 | 0.670 ± 0.071 | 0.598 ± 0.090 | 8.457 ± 0.747 |
| explanation | 0.473 ± 0.235 | 0.393 ± 0.152 | 0.408 ± 0.125 | 0.978 ± 0.041 | 0.098 ± 0.054 | 0.107 ± 0.071 | 5.332 ± 0.350 |

explanation minus baseline (negative = explanation better):
- spectral:test_mse: diff -0.0229, t -0.36
- spectral:slope_rmse_true: diff -0.0469, t -0.77
- spectral:slope_rmse_fine: diff -0.0334, t -0.67
- variation:test_mse: diff 0.0217, t 0.27
- variation:slope_rmse_true: diff 0.0084, t 0.15
- variation:slope_rmse_fine: diff -0.0086, t -0.17
- response_variation:test_mse: diff -1.1912, t -4.28
- response_variation:slope_rmse_true: diff -0.3896, t -5.09
- response_variation:slope_rmse_fine: diff -0.3495, t -5.13
- random:test_mse: diff -0.5103, t -3.06
- random:slope_rmse_true: diff -0.4016, t -4.88
- random:slope_rmse_fine: diff -0.3535, t -5.01

### target coarse size 64
fine-graph local head test MSE: 0.273 ± 0.039

| method | test MSE | slope RMSE vs true | slope RMSE vs fine head | sign acc | mixed-node frac | partition RMSE | coarse nbr |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 0.640 ± 0.192 | 0.568 ± 0.102 | 0.550 ± 0.096 | 0.924 ± 0.043 | 0.384 ± 0.066 | 0.449 ± 0.043 | 13.416 ± 0.937 |
| spectral | 0.311 ± 0.083 | 0.296 ± 0.084 | 0.339 ± 0.065 | 0.994 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 | 6.961 ± 0.307 |
| variation | 0.270 ± 0.055 | 0.231 ± 0.060 | 0.303 ± 0.033 | 0.997 ± 0.002 | 0.021 ± 0.016 | 0.089 ± 0.039 | 7.936 ± 0.254 |
| response_variation | 0.773 ± 0.191 | 0.520 ± 0.099 | 0.529 ± 0.090 | 0.940 ± 0.025 | 0.350 ± 0.059 | 0.445 ± 0.080 | 10.086 ± 0.683 |
| explanation | 0.261 ± 0.085 | 0.232 ± 0.082 | 0.277 ± 0.047 | 0.998 ± 0.002 | 0.052 ± 0.030 | 0.085 ± 0.060 | 9.340 ± 0.547 |

explanation minus baseline (negative = explanation better):
- spectral:test_mse: diff -0.0498, t -1.08
- spectral:slope_rmse_true: diff -0.0647, t -1.41
- spectral:slope_rmse_fine: diff -0.0629, t -2.09
- variation:test_mse: diff -0.0083, t -0.24
- variation:slope_rmse_true: diff 0.0004, t 0.01
- variation:slope_rmse_fine: diff -0.0261, t -1.20
- response_variation:test_mse: diff -0.5118, t -6.94
- response_variation:slope_rmse_true: diff -0.2884, t -5.56
- response_variation:slope_rmse_fine: diff -0.2523, t -6.02
- random:test_mse: diff -0.3784, t -4.85
- random:slope_rmse_true: diff -0.3366, t -8.84
- random:slope_rmse_fine: diff -0.2730, t -7.74
## regime = crossed
fine local-head slope RMSE vs true: 0.286 ± 0.018
fine local-head sign accuracy: 0.984 ± 0.007
mean training nodes in the local neighborhood: 15.170 ± 0.172

### target coarse size 32
fine-graph local head test MSE: 0.330 ± 0.053

| method | test MSE | slope RMSE vs true | slope RMSE vs fine head | sign acc | mixed-node frac | partition RMSE | coarse nbr |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 1.463 ± 0.322 | 1.055 ± 0.158 | 0.983 ± 0.147 | 0.688 ± 0.094 | 0.859 ± 0.059 | 0.757 ± 0.088 | 10.418 ± 0.912 |
| spectral | 1.025 ± 0.552 | 0.751 ± 0.273 | 0.732 ± 0.250 | 0.878 ± 0.102 | 0.002 ± 0.005 | 0.004 ± 0.010 | 4.703 ± 0.218 |
| variation | 1.063 ± 0.817 | 0.599 ± 0.156 | 0.596 ± 0.140 | 0.920 ± 0.051 | 0.101 ± 0.054 | 0.185 ± 0.042 | 4.305 ± 0.145 |
| response_variation | 3.498 ± 1.066 | 1.174 ± 0.209 | 1.106 ± 0.215 | 0.686 ± 0.039 | 0.842 ± 0.050 | 0.837 ± 0.037 | 8.164 ± 0.812 |
| explanation | 0.655 ± 0.290 | 0.531 ± 0.183 | 0.523 ± 0.165 | 0.913 ± 0.065 | 0.257 ± 0.070 | 0.198 ± 0.062 | 4.445 ± 0.275 |

explanation minus baseline (negative = explanation better):
- spectral:test_mse: diff -0.3699, t -2.55
- spectral:slope_rmse_true: diff -0.2204, t -2.51
- spectral:slope_rmse_fine: diff -0.2091, t -2.40
- variation:test_mse: diff -0.4082, t -1.19
- variation:slope_rmse_true: diff -0.0686, t -0.66
- variation:slope_rmse_fine: diff -0.0729, t -0.79
- response_variation:test_mse: diff -2.8428, t -7.93
- response_variation:slope_rmse_true: diff -0.6431, t -6.64
- response_variation:slope_rmse_fine: diff -0.5828, t -6.11
- random:test_mse: diff -0.8079, t -7.83
- random:slope_rmse_true: diff -0.5245, t -12.83
- random:slope_rmse_fine: diff -0.4596, t -11.46

### target coarse size 64
fine-graph local head test MSE: 0.330 ± 0.053

| method | test MSE | slope RMSE vs true | slope RMSE vs fine head | sign acc | mixed-node frac | partition RMSE | coarse nbr |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 1.042 ± 0.270 | 0.832 ± 0.083 | 0.771 ± 0.069 | 0.785 ± 0.050 | 0.562 ± 0.071 | 0.613 ± 0.038 | 13.416 ± 0.937 |
| spectral | 0.596 ± 0.283 | 0.475 ± 0.236 | 0.511 ± 0.182 | 0.942 ± 0.083 | 0.000 ± 0.000 | 0.000 ± 0.000 | 6.961 ± 0.307 |
| variation | 0.362 ± 0.181 | 0.295 ± 0.063 | 0.388 ± 0.050 | 0.987 ± 0.025 | 0.034 ± 0.015 | 0.144 ± 0.040 | 7.936 ± 0.254 |
| response_variation | 1.515 ± 0.351 | 0.803 ± 0.080 | 0.772 ± 0.063 | 0.842 ± 0.027 | 0.557 ± 0.026 | 0.628 ± 0.040 | 10.105 ± 0.409 |
| explanation | 0.316 ± 0.056 | 0.278 ± 0.057 | 0.320 ± 0.027 | 0.986 ± 0.011 | 0.132 ± 0.048 | 0.153 ± 0.052 | 8.262 ± 0.379 |

explanation minus baseline (negative = explanation better):
- spectral:test_mse: diff -0.2798, t -2.51
- spectral:slope_rmse_true: diff -0.1971, t -2.51
- spectral:slope_rmse_fine: diff -0.1913, t -3.30
- variation:test_mse: diff -0.0463, t -0.92
- variation:slope_rmse_true: diff -0.0172, t -1.23
- variation:slope_rmse_fine: diff -0.0682, t -4.36
- response_variation:test_mse: diff -1.1991, t -8.85
- response_variation:slope_rmse_true: diff -0.5250, t -13.32
- response_variation:slope_rmse_fine: diff -0.4522, t -17.43
- random:test_mse: diff -0.7256, t -7.37
- random:slope_rmse_true: diff -0.5542, t -15.90
- random:slope_rmse_fine: diff -0.4509, t -19.74
## regime = smooth
fine local-head slope RMSE vs true: 0.215 ± 0.020
fine local-head sign accuracy: 0.924 ± 0.051
mean training nodes in the local neighborhood: 15.190 ± 0.102

### target coarse size 32
fine-graph local head test MSE: 0.277 ± 0.054

| method | test MSE | slope RMSE vs true | slope RMSE vs fine head | sign acc | mixed-node frac | partition RMSE | coarse nbr |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 1.125 ± 0.535 | 0.837 ± 0.235 | 0.795 ± 0.202 | 0.652 ± 0.120 | 0.998 ± 0.001 | 0.577 ± 0.085 | 10.223 ± 1.221 |
| spectral | 0.686 ± 0.182 | 0.673 ± 0.185 | 0.669 ± 0.184 | 0.745 ± 0.093 | 0.998 ± 0.002 | 0.105 ± 0.009 | 4.824 ± 0.518 |
| variation | 0.712 ± 0.231 | 0.540 ± 0.167 | 0.527 ± 0.150 | 0.807 ± 0.134 | 0.998 ± 0.001 | 0.174 ± 0.047 | 4.305 ± 0.145 |
| response_variation | 1.441 ± 0.525 | 0.803 ± 0.154 | 0.783 ± 0.145 | 0.725 ± 0.044 | 0.997 ± 0.002 | 0.606 ± 0.092 | 8.523 ± 1.290 |
| explanation | 0.525 ± 0.241 | 0.397 ± 0.107 | 0.408 ± 0.102 | 0.900 ± 0.055 | 0.996 ± 0.001 | 0.163 ± 0.016 | 4.816 ± 0.163 |

explanation minus baseline (negative = explanation better):
- spectral:test_mse: diff -0.1614, t -1.92
- spectral:slope_rmse_true: diff -0.2764, t -4.01
- spectral:slope_rmse_fine: diff -0.2612, t -3.90
- variation:test_mse: diff -0.1869, t -1.56
- variation:slope_rmse_true: diff -0.1430, t -1.96
- variation:slope_rmse_fine: diff -0.1184, t -1.72
- response_variation:test_mse: diff -0.9166, t -4.97
- response_variation:slope_rmse_true: diff -0.4066, t -6.31
- response_variation:slope_rmse_fine: diff -0.3744, t -6.25
- random:test_mse: diff -0.6003, t -2.90
- random:slope_rmse_true: diff -0.4396, t -5.04
- random:slope_rmse_fine: diff -0.3866, t -4.79

### target coarse size 64
fine-graph local head test MSE: 0.277 ± 0.054

| method | test MSE | slope RMSE vs true | slope RMSE vs fine head | sign acc | mixed-node frac | partition RMSE | coarse nbr |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 0.641 ± 0.101 | 0.623 ± 0.038 | 0.596 ± 0.048 | 0.775 ± 0.067 | 0.995 ± 0.003 | 0.465 ± 0.043 | 13.527 ± 1.320 |
| spectral | 0.436 ± 0.255 | 0.345 ± 0.164 | 0.383 ± 0.139 | 0.893 ± 0.106 | 0.992 ± 0.003 | 0.099 ± 0.008 | 6.834 ± 0.474 |
| variation | 0.326 ± 0.066 | 0.305 ± 0.086 | 0.325 ± 0.068 | 0.897 ± 0.101 | 0.997 ± 0.003 | 0.138 ± 0.025 | 7.938 ± 0.251 |
| response_variation | 1.316 ± 0.634 | 0.572 ± 0.099 | 0.577 ± 0.096 | 0.839 ± 0.044 | 0.996 ± 0.003 | 0.452 ± 0.058 | 10.219 ± 0.963 |
| explanation | 0.289 ± 0.066 | 0.282 ± 0.044 | 0.299 ± 0.051 | 0.915 ± 0.050 | 0.993 ± 0.003 | 0.140 ± 0.010 | 8.686 ± 0.520 |

explanation minus baseline (negative = explanation better):
- spectral:test_mse: diff -0.1474, t -1.63
- spectral:slope_rmse_true: diff -0.0624, t -1.06
- spectral:slope_rmse_fine: diff -0.0841, t -1.65
- variation:test_mse: diff -0.0371, t -0.90
- variation:slope_rmse_true: diff -0.0225, t -0.57
- variation:slope_rmse_fine: diff -0.0266, t -0.77
- response_variation:test_mse: diff -1.0270, t -4.88
- response_variation:slope_rmse_true: diff -0.2901, t -7.83
- response_variation:slope_rmse_fine: diff -0.2780, t -6.53
- random:test_mse: diff -0.3519, t -9.47
- random:slope_rmse_true: diff -0.3405, t -15.17
- random:slope_rmse_fine: diff -0.2976, t -10.54
