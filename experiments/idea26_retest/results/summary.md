# Idea 26 retest results

seeds: [11, 23, 37, 41, 53, 67, 79, 83]
seconds: 100.7

## global
- mean_degree: 32.584 ± 0.232
- ari_mean: 1.000 ± 0.000
- window_purity: 0.703 ± 0.010
- shared_mse: 0.247 ± 0.025
- mmoe_mse: 0.249 ± 0.027
- multi_module_mse: 0.102 ± 0.008
- mmoe_modules_mse: 0.102 ± 0.008
- cmi_task_mse: 0.101 ± 0.008
- local_multi_mse: 0.109 ± 0.011
- local_cmi_mse: 0.104 ± 0.010
- local_cmi_true_mse: 0.104 ± 0.010
- oracle_mse: 0.101 ± 0.008
- local_cmi_acc: 0.996 ± 0.006
- local_cmi_true_acc: 0.996 ± 0.006
- local_cmi_minus_shared: diff -0.1425, t -17.51, p 0.0000
- local_cmi_minus_mmoe: diff -0.1444, t -16.76, p 0.0000
- local_cmi_minus_multi: diff 0.0025, t 1.30, p 0.2354
- local_cmi_minus_local_multi: diff -0.0045, t -1.79, p 0.1164
- local_multi_minus_shared: diff -0.1381, t -19.03, p 0.0000
- local_multi_minus_mmoe: diff -0.1399, t -17.37, p 0.0000
- local_multi_minus_multi: diff 0.0069, t 3.10, p 0.0174
- multi_minus_shared: diff -0.1450, t -17.36, p 0.0000
- multi_minus_mmoe: diff -0.1469, t -16.03, p 0.0000
- cmi_task_minus_multi: diff -0.0013, t -1.44, p 0.1943
- mmoe_minus_shared: diff 0.0018, t 0.81, p 0.4457
- mmoe_modules_minus_multi: diff 0.0004, t 1.68, p 0.1367
- local_cmi_minus_oracle: diff 0.0039, t 2.74, p 0.0289
- local_multi_minus_oracle: diff 0.0083, t 3.56, p 0.0092
- local_cmi_true_minus_local_cmi: diff 0.0000, t nan, p nan

## local
- mean_degree: 32.584 ± 0.232
- ari_mean: 1.000 ± 0.000
- window_purity: 0.703 ± 0.010
- shared_mse: 0.249 ± 0.036
- mmoe_mse: 0.248 ± 0.036
- multi_module_mse: 0.238 ± 0.031
- mmoe_modules_mse: 0.240 ± 0.031
- cmi_task_mse: 0.238 ± 0.031
- local_multi_mse: 0.222 ± 0.029
- local_cmi_mse: 0.233 ± 0.031
- local_cmi_true_mse: 0.233 ± 0.031
- oracle_mse: 0.102 ± 0.009
- local_cmi_acc: 0.762 ± 0.020
- local_cmi_true_acc: 0.762 ± 0.020
- local_cmi_minus_shared: diff -0.0153, t -1.35, p 0.2202
- local_cmi_minus_mmoe: diff -0.0151, t -1.32, p 0.2273
- local_cmi_minus_multi: diff -0.0044, t -0.44, p 0.6698
- local_cmi_minus_local_multi: diff 0.0111, t 1.32, p 0.2271
- local_multi_minus_shared: diff -0.0263, t -2.93, p 0.0221
- local_multi_minus_mmoe: diff -0.0261, t -2.96, p 0.0212
- local_multi_minus_multi: diff -0.0154, t -1.89, p 0.1013
- multi_minus_shared: diff -0.0109, t -4.40, p 0.0032
- multi_minus_mmoe: diff -0.0107, t -3.81, p 0.0067
- cmi_task_minus_multi: diff 0.0000, t nan, p nan
- mmoe_minus_shared: diff -0.0002, t -0.19, p 0.8510
- mmoe_modules_minus_multi: diff 0.0029, t 1.03, p 0.3390
- local_cmi_minus_oracle: diff 0.1313, t 13.49, p 0.0000
- local_multi_minus_oracle: diff 0.1202, t 13.36, p 0.0000
- local_cmi_true_minus_local_cmi: diff 0.0000, t nan, p nan

