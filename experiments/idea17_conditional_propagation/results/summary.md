# Idea 17 experiment summary

Seeds: 8. Elapsed seconds: 28.4.

## variable

- degree: 10.359 ± 0.149
- window purity: 1.000 ± 0.000
- fixed-depth no-skip test MSE: 0.704 ± 0.198; depths [0, 2, 2, 2, 2, 0, 2, 0]
- fixed-depth skip test MSE: 0.209 ± 0.049; depths [3, 4, 4, 4, 4, 3, 4, 4]
- AP-GCN-style test MSE: 0.771 ± 0.193; mean hop 1.603 ± 1.812
- node incremental CMI test MSE: 0.755 ± 0.213; mean hop 1.500 ± 2.070
- lookahead node CMI test MSE: 0.755 ± 0.213
- skip node CMI test MSE: 0.209 ± 0.049
- variable incremental CMI test MSE: 0.763 ± 0.210; mean hop 1.128 ± 1.792
- variable CMI mean hops: [1.078125, 1.1927083333333333, 1.1878255208333335, 1.0514322916666665]
- per-variable tau CMI test MSE: 0.215 ± 0.054
- per-variable tau mean hops: [0.00390625, 4.0, 4.0, 2.6829427083333335]
- per-variable tau always-continue fraction: [0.0, 0.875, 1.0, 0.5]
- variable lookahead CMI test MSE: 0.789 ± 0.236
- global variable hops test MSE: 0.215 ± 0.055; hops [[0, 2, 4, 3], [0, 2, 3, 4], [0, 4, 4, 4], [0, 3, 4, 4], [0, 2, 4, 1], [0, 2, 4, 4], [0, 2, 4, 3], [0, 2, 4, 0]]
- global incremental CMI test MSE: 0.704 ± 0.198
- local error stop test MSE: 0.755 ± 0.213
- node oracle test MSE: 0.207 ± 0.030
- CMI AUROC: 0.508 ± 0.020; local error-gain AUROC: 0.550 ± 0.048
- mean local incremental CMI by hop: [0.0, 0.07411072222293602, 0.0661231705740904, 0.05229026448890584, 0.046791237206910335]

- cmi_node_minus_fixed: +0.051, t = 1.28, p = 0.242
- cmi_node_minus_ap: -0.015, t = -0.53, p = 0.614
- ap_minus_fixed: +0.067, t = 3.16, p = 0.016
- cmi_var_minus_fixed: +0.058, t = 1.28, p = 0.243
- cmi_var_minus_ap: -0.008, t = -0.24, p = 0.816
- cmi_var_minus_var_global: +0.547, t = 9.66, p = 0.000
- cmi_var_sep_minus_fixed: -0.489, t = -8.66, p = 0.000
- cmi_var_sep_minus_ap: -0.556, t = -10.55, p = 0.000
- cmi_var_sep_minus_var_global: -0.000, t = -0.15, p = 0.884
- var_global_minus_fixed: -0.489, t = -8.78, p = 0.000
- var_global_minus_ap: -0.556, t = -10.74, p = 0.000
- cmi_look_minus_fixed: +0.051, t = 1.28, p = 0.242
- cmi_look_minus_ap: -0.015, t = -0.53, p = 0.614
- cmi_skip_minus_fixed_skip: -0.000, t = -1.05, p = 0.327
- cmi_global_minus_fixed: +0.000, t = 0.00, p = 1.000
- cmi_node_minus_global: +0.051, t = 1.28, p = 0.242
- err_minus_fixed: +0.051, t = 1.28, p = 0.242
- cmi_node_minus_err: +0.000, t = 0.00, p = 1.000
- oracle_minus_fixed: -0.497, t = -8.14, p = 0.000
- cmi_var_look_minus_ap: +0.018, t = 0.41, p = 0.696

## local_range

- degree: 10.359 ± 0.149
- window purity: 0.728 ± 0.010
- fixed-depth no-skip test MSE: 0.703 ± 0.114; depths [2, 2, 2, 2, 2, 0, 2, 2]
- fixed-depth skip test MSE: 0.234 ± 0.064; depths [3, 4, 4, 4, 4, 3, 4, 3]
- AP-GCN-style test MSE: 0.791 ± 0.129; mean hop 2.290 ± 1.106
- node incremental CMI test MSE: 0.876 ± 0.237; mean hop 3.000 ± 1.852
- lookahead node CMI test MSE: 0.873 ± 0.235
- skip node CMI test MSE: 0.232 ± 0.065
- variable incremental CMI test MSE: 0.832 ± 0.204; mean hop 2.585 ± 1.959
- variable CMI mean hops: [2.5771484375, 2.71484375, 2.5309244791666665, 2.5166015624999996]
- per-variable tau CMI test MSE: 0.225 ± 0.072
- per-variable tau mean hops: [0.00390625, 4.0, 4.0, 2.562174479166667]
- per-variable tau always-continue fraction: [0.0, 0.875, 1.0, 0.625]
- variable lookahead CMI test MSE: 0.966 ± 0.306
- global variable hops test MSE: 0.231 ± 0.072; hops [[0, 2, 4, 4], [0, 4, 3, 4], [0, 4, 4, 4], [0, 3, 3, 0], [0, 4, 4, 1], [0, 4, 4, 3], [0, 2, 3, 4], [0, 3, 4, 0]]
- global incremental CMI test MSE: 0.703 ± 0.114
- local error stop test MSE: 0.876 ± 0.237
- node oracle test MSE: 0.238 ± 0.034
- CMI AUROC: 0.521 ± 0.025; local error-gain AUROC: 0.549 ± 0.036
- mean local incremental CMI by hop: [0.0, 0.07894125805322712, 0.07187932815060843, 0.0562648714586993, 0.05044087890618174]

- cmi_node_minus_fixed: +0.173, t = 3.14, p = 0.016
- cmi_node_minus_ap: +0.084, t = 1.50, p = 0.178
- ap_minus_fixed: +0.089, t = 3.61, p = 0.009
- cmi_var_minus_fixed: +0.129, t = 2.54, p = 0.039
- cmi_var_minus_ap: +0.040, t = 0.82, p = 0.441
- cmi_var_minus_var_global: +0.601, t = 11.60, p = 0.000
- cmi_var_sep_minus_fixed: -0.477, t = -13.92, p = 0.000
- cmi_var_sep_minus_ap: -0.566, t = -14.85, p = 0.000
- cmi_var_sep_minus_var_global: -0.006, t = -2.74, p = 0.029
- var_global_minus_fixed: -0.472, t = -13.56, p = 0.000
- var_global_minus_ap: -0.561, t = -14.59, p = 0.000
- cmi_look_minus_fixed: +0.170, t = 3.10, p = 0.017
- cmi_look_minus_ap: +0.082, t = 1.45, p = 0.190
- cmi_skip_minus_fixed_skip: -0.002, t = -0.93, p = 0.385
- cmi_global_minus_fixed: +0.000, t = 0.00, p = 1.000
- cmi_node_minus_global: +0.173, t = 3.14, p = 0.016
- err_minus_fixed: +0.173, t = 3.14, p = 0.016
- cmi_node_minus_err: +0.000, t = 0.00, p = 1.000
- oracle_minus_fixed: -0.465, t = -14.82, p = 0.000
- cmi_var_look_minus_ap: +0.175, t = 2.37, p = 0.049

## delayed

- degree: 10.713 ± 0.204
- window purity: 0.624 ± 0.007
- fixed-depth no-skip test MSE: 0.424 ± 0.117; depths [2, 2, 0, 2, 0, 2, 2, 2]
- fixed-depth skip test MSE: 0.127 ± 0.022; depths [3, 4, 3, 2, 3, 4, 4, 4]
- AP-GCN-style test MSE: 0.464 ± 0.133; mean hop 1.645 ± 1.014
- node incremental CMI test MSE: 0.586 ± 0.209; mean hop 1.772 ± 1.634
- lookahead node CMI test MSE: 0.582 ± 0.205
- skip node CMI test MSE: 0.132 ± 0.028
- variable incremental CMI test MSE: 0.456 ± 0.182; mean hop 1.206 ± 1.059
- variable CMI mean hops: [0.8356119791666666, 1.548828125, 1.7073567708333333, 0.7317708333333333]
- per-variable tau CMI test MSE: 0.128 ± 0.028
- per-variable tau mean hops: [0.0013020833333333333, 3.9309895833333335, 1.9557291666666665, 1.6051432291666667]
- per-variable tau always-continue fraction: [0.0, 0.875, 0.375, 0.125]
- variable lookahead CMI test MSE: 0.550 ± 0.207
- global variable hops test MSE: 0.128 ± 0.027; hops [[0, 3, 0, 1], [0, 1, 3, 0], [0, 3, 0, 1], [0, 2, 3, 4], [0, 3, 1, 2], [0, 4, 2, 3], [0, 4, 1, 0], [0, 4, 1, 0]]
- global incremental CMI test MSE: 0.424 ± 0.117
- local error stop test MSE: 0.572 ± 0.194
- node oracle test MSE: 0.205 ± 0.082
- CMI AUROC: 0.567 ± 0.076; local error-gain AUROC: 0.518 ± 0.038
- mean local incremental CMI by hop: [0.0, 0.14227873317263937, 0.0502245242256758, 0.03114233850333075, 0.024802865803426107]

- cmi_node_minus_fixed: +0.162, t = 4.24, p = 0.004
- cmi_node_minus_ap: +0.121, t = 3.68, p = 0.008
- ap_minus_fixed: +0.041, t = 4.72, p = 0.002
- cmi_var_minus_fixed: +0.032, t = 0.54, p = 0.605
- cmi_var_minus_ap: -0.009, t = -0.14, p = 0.891
- cmi_var_minus_var_global: +0.328, t = 5.20, p = 0.001
- cmi_var_sep_minus_fixed: -0.296, t = -7.93, p = 0.000
- cmi_var_sep_minus_ap: -0.337, t = -7.93, p = 0.000
- cmi_var_sep_minus_var_global: -0.000, t = -0.16, p = 0.879
- var_global_minus_fixed: -0.296, t = -8.06, p = 0.000
- var_global_minus_ap: -0.336, t = -8.04, p = 0.000
- cmi_look_minus_fixed: +0.158, t = 4.18, p = 0.004
- cmi_look_minus_ap: +0.118, t = 3.58, p = 0.009
- cmi_skip_minus_fixed_skip: +0.004, t = 1.04, p = 0.335
- cmi_global_minus_fixed: +0.000, t = 0.00, p = 1.000
- cmi_node_minus_global: +0.162, t = 4.24, p = 0.004
- err_minus_fixed: +0.148, t = 4.05, p = 0.005
- cmi_node_minus_err: +0.014, t = 0.94, p = 0.377
- oracle_minus_fixed: -0.219, t = -9.66, p = 0.000
- cmi_var_look_minus_ap: +0.085, t = 1.64, p = 0.145

## random

- degree: 10.359 ± 0.149
- window purity: 0.500 ± 0.004
- fixed-depth no-skip test MSE: 0.600 ± 0.113; depths [2, 2, 2, 2, 2, 0, 2, 2]
- fixed-depth skip test MSE: 0.237 ± 0.055; depths [4, 4, 4, 3, 4, 4, 4, 4]
- AP-GCN-style test MSE: 0.666 ± 0.106; mean hop 2.307 ± 1.155
- node incremental CMI test MSE: 0.764 ± 0.186; mean hop 3.349 ± 1.418
- lookahead node CMI test MSE: 0.758 ± 0.158
- skip node CMI test MSE: 0.237 ± 0.055
- variable incremental CMI test MSE: 0.749 ± 0.162; mean hop 2.716 ± 1.797
- variable CMI mean hops: [2.732421875, 2.8284505208333335, 2.733723958333333, 2.5712890625]
- per-variable tau CMI test MSE: 0.244 ± 0.063
- per-variable tau mean hops: [0.06380208333333333, 4.0, 4.0, 2.1207682291666665]
- per-variable tau always-continue fraction: [0.0, 1.0, 1.0, 0.5]
- variable lookahead CMI test MSE: 0.846 ± 0.277
- global variable hops test MSE: 0.232 ± 0.039; hops [[0, 4, 4, 2], [0, 2, 4, 3], [0, 3, 4, 1], [0, 2, 3, 3], [0, 4, 4, 0], [0, 4, 3, 3], [0, 4, 4, 3], [0, 4, 4, 2]]
- global incremental CMI test MSE: 0.600 ± 0.113
- local error stop test MSE: 0.733 ± 0.139
- node oracle test MSE: 0.221 ± 0.054
- CMI AUROC: 0.522 ± 0.025; local error-gain AUROC: 0.554 ± 0.025
- mean local incremental CMI by hop: [0.0, 0.07903954052027146, 0.07115725917007995, 0.058788118659916476, 0.052757648340471364]

- cmi_node_minus_fixed: +0.164, t = 3.43, p = 0.011
- cmi_node_minus_ap: +0.099, t = 2.10, p = 0.074
- ap_minus_fixed: +0.066, t = 3.23, p = 0.015
- cmi_var_minus_fixed: +0.148, t = 4.33, p = 0.003
- cmi_var_minus_ap: +0.083, t = 2.45, p = 0.044
- cmi_var_minus_var_global: +0.517, t = 9.71, p = 0.000
- cmi_var_sep_minus_fixed: -0.356, t = -9.86, p = 0.000
- cmi_var_sep_minus_ap: -0.422, t = -10.78, p = 0.000
- cmi_var_sep_minus_var_global: +0.012, t = 1.23, p = 0.258
- var_global_minus_fixed: -0.369, t = -11.11, p = 0.000
- var_global_minus_ap: -0.434, t = -12.86, p = 0.000
- cmi_look_minus_fixed: +0.158, t = 4.73, p = 0.002
- cmi_look_minus_ap: +0.092, t = 2.61, p = 0.035
- cmi_skip_minus_fixed_skip: -0.000, t = -1.00, p = 0.351
- cmi_global_minus_fixed: +0.000, t = 0.00, p = 1.000
- cmi_node_minus_global: +0.164, t = 3.43, p = 0.011
- err_minus_fixed: +0.133, t = 5.16, p = 0.001
- cmi_node_minus_err: +0.031, t = 1.00, p = 0.351
- oracle_minus_fixed: -0.379, t = -13.40, p = 0.000
- cmi_var_look_minus_ap: +0.180, t = 2.04, p = 0.080

