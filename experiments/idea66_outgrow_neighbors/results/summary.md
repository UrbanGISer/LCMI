# Idea 66 experiment summary

seeds = 8, elapsed_sec = 56.4

## patch, no-skip, linear, train 50%

| metric | mean ± sd |
|---|---:|
| mse_best_fixed | 1.168 ± 0.311 |
| mse_depth0 | 1.220 ± 0.314 |
| mse_unc_depth | 1.164 ± 0.311 |
| mse_head_depth | 1.148 ± 0.247 |
| mse_cmi_depth | 1.177 ± 0.303 |
| mse_unc_binary | 1.163 ± 0.305 |
| mse_head_binary | 1.131 ± 0.279 |
| mse_cmi_binary | 1.070 ± 0.184 |
| mse_head_local | 0.705 ± 0.113 |
| mse_cmi_local | 0.738 ± 0.095 |
| mse_selfmse_local | 0.762 ± 0.188 |
| mse_selfmse_binary | 1.196 ± 0.306 |
| mse_local_self | 0.730 ± 0.091 |
| mse_oracle | 0.450 ± 0.173 |
| auroc_head_help0 | 0.529 ± 0.040 |
| auroc_cmi_help0 | 0.631 ± 0.056 |
| auroc_unc_help0 | 0.572 ± 0.031 |
| auroc_selfmse_help0 | 0.408 ± 0.046 |
| auroc_head_helpfixed | 0.532 ± 0.054 |
| auroc_cmi_helpfixed | 0.655 ± 0.065 |
| auroc_unc_helpfixed | 0.584 ± 0.028 |
| auroc_selfmse_helpfixed | 0.392 ± 0.048 |
| spearman_head_gain0 | 0.069 ± 0.087 |
| spearman_cmi_gain0 | 0.269 ± 0.098 |
| spearman_unc_gain0 | 0.117 ± 0.073 |
| spearman_head_gainfixed | 0.067 ± 0.100 |
| spearman_cmi_gainfixed | 0.342 ± 0.087 |
| spearman_unc_gainfixed | 0.164 ± 0.076 |
| window_purity_test | 0.916 ± 0.014 |
| frac_help0_test | 0.476 ± 0.055 |
| frac_help0_private | 0.213 ± 0.050 |
| frac_help0_shared | 0.732 ± 0.061 |
| frac_helpfixed_test | 0.502 ± 0.051 |
| frac_helpfixed_private | 0.228 ± 0.040 |
| frac_helpfixed_shared | 0.770 ± 0.068 |
| mean_depth_head | 0.997 ± 1.311 |
| mean_depth_cmi | 0.432 ± 0.425 |
| mean_depth_unc | 1.205 ± 1.240 |
| mse_depth0_private | 0.944 ± 0.377 |
| mse_depth0_shared | 1.467 ± 0.549 |
| mse_fixed_private | 1.900 ± 1.000 |
| mse_fixed_shared | 0.499 ± 0.358 |

validation-selected fixed depth: [2, 0, 4, 0, 2, 2, 3, 0]

| comparison (negative means first MSE is lower) | mean diff | sd | t | p |
|---|---:|---:|---:|---:|
| head_depth_vs_fixed | -0.0203 | 0.0871 | -0.66 | 0.5316 |
| cmi_depth_vs_fixed | 0.0081 | 0.2094 | 0.11 | 0.9155 |
| unc_depth_vs_fixed | -0.0041 | 0.0387 | -0.30 | 0.7712 |
| head_depth_vs_unc | -0.0161 | 0.0950 | -0.48 | 0.6459 |
| cmi_depth_vs_unc | 0.0123 | 0.1972 | 0.18 | 0.8651 |
| head_binary_vs_fixed | -0.0375 | 0.0375 | -2.83 | 0.0254 |
| cmi_binary_vs_fixed | -0.0987 | 0.1795 | -1.55 | 0.1639 |
| unc_binary_vs_fixed | -0.0056 | 0.0605 | -0.26 | 0.8000 |
| head_binary_vs_unc_binary | -0.0319 | 0.0706 | -1.28 | 0.2426 |
| cmi_binary_vs_unc_binary | -0.0930 | 0.1717 | -1.53 | 0.1693 |
| head_local_vs_fixed | -0.4632 | 0.2668 | -4.91 | 0.0017 |
| cmi_local_vs_fixed | -0.4300 | 0.2712 | -4.48 | 0.0029 |
| selfmse_local_vs_fixed | -0.4064 | 0.1954 | -5.88 | 0.0006 |
| head_local_vs_unc_binary | -0.4576 | 0.2556 | -5.06 | 0.0015 |
| cmi_local_vs_unc_binary | -0.4244 | 0.2616 | -4.59 | 0.0025 |
| selfmse_local_vs_unc_binary | -0.4008 | 0.1931 | -5.87 | 0.0006 |
| local_self_vs_fixed | -0.4382 | 0.2911 | -4.26 | 0.0038 |
| oracle_vs_fixed | -0.7187 | 0.2650 | -7.67 | 0.0001 |

## random regimes, no-skip, linear, train 50%

| metric | mean ± sd |
|---|---:|
| mse_best_fixed | 1.510 ± 0.244 |
| mse_depth0 | 1.510 ± 0.244 |
| mse_unc_depth | 1.583 ± 0.295 |
| mse_head_depth | 1.572 ± 0.227 |
| mse_cmi_depth | 1.540 ± 0.272 |
| mse_unc_binary | 1.510 ± 0.244 |
| mse_head_binary | 1.510 ± 0.244 |
| mse_cmi_binary | 1.510 ± 0.244 |
| mse_head_local | 1.506 ± 0.252 |
| mse_cmi_local | 1.601 ± 0.298 |
| mse_selfmse_local | 1.552 ± 0.297 |
| mse_selfmse_binary | 1.510 ± 0.244 |
| mse_local_self | 2.732 ± 0.650 |
| mse_oracle | 0.751 ± 0.158 |
| auroc_head_help0 | 0.494 ± 0.057 |
| auroc_cmi_help0 | 0.470 ± 0.035 |
| auroc_unc_help0 | 0.543 ± 0.047 |
| auroc_selfmse_help0 | 0.485 ± 0.032 |
| auroc_head_helpfixed | 0.494 ± 0.057 |
| auroc_cmi_helpfixed | 0.470 ± 0.035 |
| auroc_unc_helpfixed | 0.543 ± 0.047 |
| auroc_selfmse_helpfixed | 0.485 ± 0.032 |
| spearman_head_gain0 | -0.022 ± 0.088 |
| spearman_cmi_gain0 | -0.034 ± 0.040 |
| spearman_unc_gain0 | 0.045 ± 0.076 |
| spearman_head_gainfixed | NA |
| spearman_cmi_gainfixed | NA |
| spearman_unc_gainfixed | NA |
| window_purity_test | 0.501 ± 0.005 |
| frac_help0_test | 0.433 ± 0.020 |
| frac_help0_private | 0.158 ± 0.028 |
| frac_help0_shared | 0.716 ± 0.023 |
| frac_helpfixed_test | 0.433 ± 0.020 |
| frac_helpfixed_private | 0.158 ± 0.028 |
| frac_helpfixed_shared | 0.716 ± 0.023 |
| mean_depth_head | 0.180 ± 0.266 |
| mean_depth_cmi | 0.057 ± 0.086 |
| mean_depth_unc | 0.422 ± 0.636 |
| mse_depth0_private | 1.066 ± 0.248 |
| mse_depth0_shared | 1.962 ± 0.456 |
| mse_fixed_private | 1.066 ± 0.248 |
| mse_fixed_shared | 1.962 ± 0.456 |

validation-selected fixed depth: [0, 0, 0, 0, 0, 0, 0, 0]

| comparison (negative means first MSE is lower) | mean diff | sd | t | p |
|---|---:|---:|---:|---:|
| head_depth_vs_fixed | 0.0614 | 0.1073 | 1.62 | 0.1495 |
| cmi_depth_vs_fixed | 0.0297 | 0.0512 | 1.64 | 0.1452 |
| unc_depth_vs_fixed | 0.0729 | 0.1179 | 1.75 | 0.1239 |
| head_depth_vs_unc | -0.0114 | 0.1956 | -0.17 | 0.8734 |
| cmi_depth_vs_unc | -0.0432 | 0.1080 | -1.13 | 0.2950 |
| head_binary_vs_fixed | 0.0000 | 0.0000 | nan | nan |
| cmi_binary_vs_fixed | 0.0000 | 0.0000 | nan | nan |
| unc_binary_vs_fixed | 0.0000 | 0.0000 | nan | nan |
| head_binary_vs_unc_binary | 0.0000 | 0.0000 | nan | nan |
| cmi_binary_vs_unc_binary | 0.0000 | 0.0000 | nan | nan |
| head_local_vs_fixed | -0.0047 | 0.0262 | -0.51 | 0.6279 |
| cmi_local_vs_fixed | 0.0906 | 0.1937 | 1.32 | 0.2274 |
| selfmse_local_vs_fixed | 0.0418 | 0.0850 | 1.39 | 0.2065 |
| head_local_vs_unc_binary | -0.0047 | 0.0262 | -0.51 | 0.6279 |
| cmi_local_vs_unc_binary | 0.0906 | 0.1937 | 1.32 | 0.2274 |
| selfmse_local_vs_unc_binary | 0.0418 | 0.0850 | 1.39 | 0.2065 |
| local_self_vs_fixed | 1.2216 | 0.4947 | 6.98 | 0.0002 |
| oracle_vs_fixed | -0.7593 | 0.1330 | -16.15 | 0.0000 |

## patch, skip readout, linear, train 50%

| metric | mean ± sd |
|---|---:|
| mse_best_fixed | 0.888 ± 0.182 |
| mse_depth0 | 1.220 ± 0.314 |
| mse_unc_depth | 0.889 ± 0.181 |
| mse_head_depth | 0.886 ± 0.180 |
| mse_cmi_depth | 0.977 ± 0.245 |
| mse_unc_binary | 0.900 ± 0.180 |
| mse_head_binary | 0.885 ± 0.181 |
| mse_cmi_binary | 0.888 ± 0.186 |
| mse_head_local | 0.697 ± 0.114 |
| mse_cmi_local | 0.778 ± 0.163 |
| mse_selfmse_local | 0.707 ± 0.163 |
| mse_selfmse_binary | 0.897 ± 0.177 |
| mse_local_self | 0.730 ± 0.091 |
| mse_oracle | 0.604 ± 0.120 |
| auroc_head_help0 | 0.522 ± 0.063 |
| auroc_cmi_help0 | 0.573 ± 0.062 |
| auroc_unc_help0 | 0.506 ± 0.035 |
| auroc_selfmse_help0 | 0.481 ± 0.082 |
| auroc_head_helpfixed | 0.533 ± 0.050 |
| auroc_cmi_helpfixed | 0.578 ± 0.083 |
| auroc_unc_helpfixed | 0.510 ± 0.032 |
| auroc_selfmse_helpfixed | 0.513 ± 0.064 |
| spearman_head_gain0 | 0.041 ± 0.081 |
| spearman_cmi_gain0 | 0.130 ± 0.094 |
| spearman_unc_gain0 | 0.007 ± 0.074 |
| spearman_head_gainfixed | 0.053 ± 0.098 |
| spearman_cmi_gainfixed | 0.110 ± 0.180 |
| spearman_unc_gainfixed | 0.025 ± 0.077 |
| window_purity_test | 0.916 ± 0.014 |
| frac_help0_test | 0.528 ± 0.052 |
| frac_help0_private | 0.466 ± 0.085 |
| frac_help0_shared | 0.588 ± 0.043 |
| frac_helpfixed_test | 0.558 ± 0.057 |
| frac_helpfixed_private | 0.514 ± 0.051 |
| frac_helpfixed_shared | 0.601 ± 0.075 |
| mean_depth_head | 3.896 ± 0.128 |
| mean_depth_cmi | 2.985 ± 0.121 |
| mean_depth_unc | 3.926 ± 0.103 |
| mse_depth0_private | 0.944 ± 0.377 |
| mse_depth0_shared | 1.467 ± 0.549 |
| mse_fixed_private | 0.886 ± 0.393 |
| mse_fixed_shared | 0.882 ± 0.191 |

validation-selected fixed depth: [4, 4, 4, 4, 4, 4, 4, 4]

| comparison (negative means first MSE is lower) | mean diff | sd | t | p |
|---|---:|---:|---:|---:|
| head_depth_vs_fixed | -0.0017 | 0.0092 | -0.53 | 0.6153 |
| cmi_depth_vs_fixed | 0.0892 | 0.0969 | 2.60 | 0.0352 |
| unc_depth_vs_fixed | 0.0009 | 0.0022 | 1.17 | 0.2795 |
| head_depth_vs_unc | -0.0026 | 0.0085 | -0.87 | 0.4127 |
| cmi_depth_vs_unc | 0.0883 | 0.0975 | 2.56 | 0.0374 |
| head_binary_vs_fixed | -0.0028 | 0.0088 | -0.92 | 0.3878 |
| cmi_binary_vs_fixed | -0.0001 | 0.0111 | -0.04 | 0.9728 |
| unc_binary_vs_fixed | 0.0124 | 0.0199 | 1.76 | 0.1213 |
| head_binary_vs_unc_binary | -0.0152 | 0.0211 | -2.05 | 0.0799 |
| cmi_binary_vs_unc_binary | -0.0125 | 0.0242 | -1.46 | 0.1864 |
| head_local_vs_fixed | -0.1907 | 0.1030 | -5.24 | 0.0012 |
| cmi_local_vs_fixed | -0.1102 | 0.0859 | -3.63 | 0.0084 |
| selfmse_local_vs_fixed | -0.1811 | 0.0963 | -5.32 | 0.0011 |
| head_local_vs_unc_binary | -0.2032 | 0.0980 | -5.86 | 0.0006 |
| cmi_local_vs_unc_binary | -0.1226 | 0.0782 | -4.43 | 0.0030 |
| selfmse_local_vs_unc_binary | -0.1935 | 0.1035 | -5.29 | 0.0011 |
| local_self_vs_fixed | -0.1574 | 0.1487 | -3.00 | 0.0201 |
| oracle_vs_fixed | -0.2834 | 0.1124 | -7.13 | 0.0002 |

## patch, no-skip, nonlinear, train 50%

| metric | mean ± sd |
|---|---:|
| mse_best_fixed | 0.486 ± 0.098 |
| mse_depth0 | 0.611 ± 0.143 |
| mse_unc_depth | 0.492 ± 0.103 |
| mse_head_depth | 0.515 ± 0.097 |
| mse_cmi_depth | 0.520 ± 0.111 |
| mse_unc_binary | 0.517 ± 0.096 |
| mse_head_binary | 0.483 ± 0.089 |
| mse_cmi_binary | 0.505 ± 0.092 |
| mse_head_local | 0.479 ± 0.100 |
| mse_cmi_local | 0.479 ± 0.132 |
| mse_selfmse_local | 0.491 ± 0.123 |
| mse_selfmse_binary | 0.491 ± 0.098 |
| mse_local_self | 0.481 ± 0.097 |
| mse_oracle | 0.229 ± 0.065 |
| auroc_head_help0 | 0.530 ± 0.037 |
| auroc_cmi_help0 | 0.605 ± 0.039 |
| auroc_unc_help0 | 0.577 ± 0.039 |
| auroc_selfmse_help0 | 0.439 ± 0.074 |
| auroc_head_helpfixed | 0.544 ± 0.039 |
| auroc_cmi_helpfixed | 0.623 ± 0.058 |
| auroc_unc_helpfixed | 0.591 ± 0.043 |
| auroc_selfmse_helpfixed | 0.434 ± 0.065 |
| spearman_head_gain0 | 0.055 ± 0.058 |
| spearman_cmi_gain0 | 0.220 ± 0.085 |
| spearman_unc_gain0 | 0.149 ± 0.045 |
| spearman_head_gainfixed | 0.091 ± 0.071 |
| spearman_cmi_gainfixed | 0.242 ± 0.093 |
| spearman_unc_gainfixed | 0.149 ± 0.063 |
| window_purity_test | 0.916 ± 0.014 |
| frac_help0_test | 0.476 ± 0.040 |
| frac_help0_private | 0.263 ± 0.090 |
| frac_help0_shared | 0.682 ± 0.072 |
| frac_helpfixed_test | 0.525 ± 0.073 |
| frac_helpfixed_private | 0.288 ± 0.117 |
| frac_helpfixed_shared | 0.757 ± 0.070 |
| mean_depth_head | 2.233 ± 1.877 |
| mean_depth_cmi | 1.286 ± 1.270 |
| mean_depth_unc | 1.508 ± 1.311 |
| mse_depth0_private | 0.517 ± 0.118 |
| mse_depth0_shared | 0.710 ± 0.249 |
| mse_fixed_private | 0.702 ± 0.230 |
| mse_fixed_shared | 0.265 ± 0.142 |

validation-selected fixed depth: [2, 0, 2, 2, 2, 0, 0, 3]

| comparison (negative means first MSE is lower) | mean diff | sd | t | p |
|---|---:|---:|---:|---:|
| head_depth_vs_fixed | 0.0289 | 0.0499 | 1.64 | 0.1451 |
| cmi_depth_vs_fixed | 0.0336 | 0.0732 | 1.30 | 0.2354 |
| unc_depth_vs_fixed | 0.0056 | 0.0207 | 0.76 | 0.4712 |
| head_depth_vs_unc | 0.0233 | 0.0582 | 1.13 | 0.2944 |
| cmi_depth_vs_unc | 0.0280 | 0.0581 | 1.36 | 0.2147 |
| head_binary_vs_fixed | -0.0031 | 0.0103 | -0.84 | 0.4282 |
| cmi_binary_vs_fixed | 0.0181 | 0.0425 | 1.20 | 0.2684 |
| unc_binary_vs_fixed | 0.0304 | 0.0595 | 1.44 | 0.1923 |
| head_binary_vs_unc_binary | -0.0334 | 0.0556 | -1.70 | 0.1329 |
| cmi_binary_vs_unc_binary | -0.0123 | 0.0327 | -1.06 | 0.3226 |
| head_local_vs_fixed | -0.0075 | 0.0884 | -0.24 | 0.8178 |
| cmi_local_vs_fixed | -0.0077 | 0.0932 | -0.23 | 0.8215 |
| selfmse_local_vs_fixed | 0.0050 | 0.1095 | 0.13 | 0.9015 |
| head_local_vs_unc_binary | -0.0379 | 0.1017 | -1.05 | 0.3274 |
| cmi_local_vs_unc_binary | -0.0381 | 0.1190 | -0.91 | 0.3953 |
| selfmse_local_vs_unc_binary | -0.0254 | 0.0943 | -0.76 | 0.4709 |
| local_self_vs_fixed | -0.0054 | 0.1403 | -0.11 | 0.9162 |
| oracle_vs_fixed | -0.2575 | 0.0590 | -12.34 | 0.0000 |

## patch, no-skip, linear, train 25%

| metric | mean ± sd |
|---|---:|
| mse_best_fixed | 1.277 ± 0.325 |
| mse_depth0 | 1.274 ± 0.326 |
| mse_unc_depth | 1.247 ± 0.309 |
| mse_head_depth | 1.220 ± 0.164 |
| mse_cmi_depth | 1.191 ± 0.188 |
| mse_unc_binary | 1.253 ± 0.331 |
| mse_head_binary | 1.157 ± 0.232 |
| mse_cmi_binary | 1.160 ± 0.219 |
| mse_head_local | 0.944 ± 0.156 |
| mse_cmi_local | 1.053 ± 0.202 |
| mse_selfmse_local | 0.912 ± 0.132 |
| mse_selfmse_binary | 1.314 ± 0.323 |
| mse_local_self | 1.007 ± 0.145 |
| mse_oracle | 0.514 ± 0.166 |
| auroc_head_help0 | 0.575 ± 0.065 |
| auroc_cmi_help0 | 0.594 ± 0.050 |
| auroc_unc_help0 | 0.557 ± 0.042 |
| auroc_selfmse_help0 | 0.459 ± 0.111 |
| auroc_head_helpfixed | 0.580 ± 0.065 |
| auroc_cmi_helpfixed | 0.602 ± 0.047 |
| auroc_unc_helpfixed | 0.555 ± 0.037 |
| auroc_selfmse_helpfixed | 0.490 ± 0.108 |
| spearman_head_gain0 | 0.162 ± 0.116 |
| spearman_cmi_gain0 | 0.208 ± 0.104 |
| spearman_unc_gain0 | 0.083 ± 0.076 |
| spearman_head_gainfixed | 0.162 ± 0.127 |
| spearman_cmi_gainfixed | 0.244 ± 0.096 |
| spearman_unc_gainfixed | 0.077 ± 0.019 |
| window_purity_test | 0.791 ± 0.022 |
| frac_help0_test | 0.484 ± 0.044 |
| frac_help0_private | 0.238 ± 0.053 |
| frac_help0_shared | 0.730 ± 0.051 |
| frac_helpfixed_test | 0.515 ± 0.041 |
| frac_helpfixed_private | 0.259 ± 0.057 |
| frac_helpfixed_shared | 0.772 ± 0.040 |
| mean_depth_head | 0.505 ± 0.405 |
| mean_depth_cmi | 0.850 ± 1.223 |
| mean_depth_unc | 0.472 ± 0.719 |
| mse_depth0_private | 1.083 ± 0.426 |
| mse_depth0_shared | 1.459 ± 0.548 |
| mse_fixed_private | 1.743 ± 1.059 |
| mse_fixed_shared | 0.798 ± 0.812 |

validation-selected fixed depth: [0, 0, 4, 2, 2, 0, 2, 0]

| comparison (negative means first MSE is lower) | mean diff | sd | t | p |
|---|---:|---:|---:|---:|
| head_depth_vs_fixed | -0.0575 | 0.2113 | -0.77 | 0.4670 |
| cmi_depth_vs_fixed | -0.0861 | 0.1966 | -1.24 | 0.2553 |
| unc_depth_vs_fixed | -0.0301 | 0.0877 | -0.97 | 0.3639 |
| head_depth_vs_unc | -0.0273 | 0.1900 | -0.41 | 0.6960 |
| cmi_depth_vs_unc | -0.0560 | 0.1656 | -0.96 | 0.3705 |
| head_binary_vs_fixed | -0.1195 | 0.1924 | -1.76 | 0.1223 |
| cmi_binary_vs_fixed | -0.1171 | 0.2036 | -1.63 | 0.1477 |
| unc_binary_vs_fixed | -0.0235 | 0.0617 | -1.08 | 0.3171 |
| head_binary_vs_unc_binary | -0.0960 | 0.1762 | -1.54 | 0.1672 |
| cmi_binary_vs_unc_binary | -0.0936 | 0.1906 | -1.39 | 0.2072 |
| head_local_vs_fixed | -0.3328 | 0.3017 | -3.12 | 0.0168 |
| cmi_local_vs_fixed | -0.2235 | 0.2644 | -2.39 | 0.0481 |
| selfmse_local_vs_fixed | -0.3653 | 0.3196 | -3.23 | 0.0144 |
| head_local_vs_unc_binary | -0.3093 | 0.3065 | -2.85 | 0.0245 |
| cmi_local_vs_unc_binary | -0.2000 | 0.2462 | -2.30 | 0.0552 |
| selfmse_local_vs_unc_binary | -0.3418 | 0.3181 | -3.04 | 0.0189 |
| local_self_vs_fixed | -0.2701 | 0.2641 | -2.89 | 0.0232 |
| oracle_vs_fixed | -0.7635 | 0.2728 | -7.92 | 0.0001 |
