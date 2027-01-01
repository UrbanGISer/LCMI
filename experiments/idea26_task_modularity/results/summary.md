# Idea 26 task modularity results

seeds: 8
seconds: 20.6

## shared
- mean_degree: 32.568 ± 0.372
- ari_mean: 0.992 ± 0.023
- shared_mse: 0.298 ± 0.019
- stl_union_mse: 0.298 ± 0.019
- mmoe_mse: 0.294 ± 0.018
- uncond_mod_mse: 0.233 ± 0.021
- multi_module_mse: 0.241 ± 0.025
- cmi_task_mse: 0.235 ± 0.024
- cmi_local_mse: 0.263 ± 0.017
- cmi_true_mse: 0.233 ± 0.020
- oracle_mse: 0.232 ± 0.021
- cmi_choice_acc: 0.958 ± 0.118
- cmi_true_choice_acc: 0.917 ± 0.154
- cmi_task_minus_shared: diff -0.0631, t -7.17, p 0.0002
- cmi_task_minus_mmoe: diff -0.0589, t -7.05, p 0.0002
- cmi_local_minus_shared: diff -0.0353, t -4.92, p 0.0017
- cmi_local_minus_mmoe: diff -0.0311, t -4.99, p 0.0016
- cmi_task_minus_multi: diff -0.0059, t -2.50, p 0.0413
- cmi_local_minus_multi: diff 0.0219, t 6.18, p 0.0005
- multi_minus_shared: diff -0.0572, t -7.24, p 0.0002
- multi_minus_mmoe: diff -0.0530, t -7.29, p 0.0002
- oracle_minus_shared: diff -0.0655, t -8.00, p 0.0001
- cmi_task_minus_oracle: diff 0.0025, t 1.22, p 0.2603
- cmi_true_minus_shared: diff -0.0653, t -8.14, p 0.0001
- cmi_true_minus_mmoe: diff -0.0611, t -8.02, p 0.0001
- cmi_true_minus_oracle: diff 0.0002, t 0.99, p 0.3554
- mmoe_minus_shared: diff -0.0042, t -2.17, p 0.0671
- uncond_minus_shared: diff -0.0651, t -7.82, p 0.0001

## independent
- mean_degree: 32.568 ± 0.372
- ari_mean: 0.992 ± 0.023
- shared_mse: 0.274 ± 0.029
- stl_union_mse: 0.274 ± 0.029
- mmoe_mse: 0.280 ± 0.024
- uncond_mod_mse: 0.264 ± 0.022
- multi_module_mse: 0.212 ± 0.016
- cmi_task_mse: 0.204 ± 0.016
- cmi_local_mse: 0.236 ± 0.022
- cmi_true_mse: 0.205 ± 0.016
- oracle_mse: 0.203 ± 0.013
- cmi_choice_acc: 0.938 ± 0.177
- cmi_true_choice_acc: 0.938 ± 0.177
- cmi_task_minus_shared: diff -0.0702, t -9.33, p 0.0000
- cmi_task_minus_mmoe: diff -0.0754, t -9.63, p 0.0000
- cmi_local_minus_shared: diff -0.0389, t -5.46, p 0.0009
- cmi_local_minus_mmoe: diff -0.0441, t -5.95, p 0.0006
- cmi_task_minus_multi: diff -0.0072, t -4.17, p 0.0042
- cmi_local_minus_multi: diff 0.0240, t 4.29, p 0.0036
- multi_minus_shared: diff -0.0629, t -8.11, p 0.0001
- multi_minus_mmoe: diff -0.0681, t -8.67, p 0.0001
- oracle_minus_shared: diff -0.0714, t -9.82, p 0.0000
- cmi_task_minus_oracle: diff 0.0013, t 0.79, p 0.4575
- cmi_true_minus_shared: diff -0.0699, t -9.27, p 0.0000
- cmi_true_minus_mmoe: diff -0.0751, t -9.81, p 0.0000
- cmi_true_minus_oracle: diff 0.0015, t 1.00, p 0.3506
- mmoe_minus_shared: diff 0.0052, t 0.83, p 0.4322
- uncond_minus_shared: diff -0.0105, t -3.00, p 0.0199

## partial
- mean_degree: 32.568 ± 0.372
- ari_mean: 0.992 ± 0.023
- shared_mse: 0.280 ± 0.018
- stl_union_mse: 0.280 ± 0.018
- mmoe_mse: 0.280 ± 0.018
- uncond_mod_mse: 0.295 ± 0.023
- multi_module_mse: 0.240 ± 0.024
- cmi_task_mse: 0.236 ± 0.026
- cmi_local_mse: 0.264 ± 0.017
- cmi_true_mse: 0.236 ± 0.026
- oracle_mse: 0.235 ± 0.025
- cmi_choice_acc: 0.917 ± 0.236
- cmi_true_choice_acc: 0.875 ± 0.248
- cmi_task_minus_shared: diff -0.0439, t -8.87, p 0.0000
- cmi_task_minus_mmoe: diff -0.0439, t -7.95, p 0.0001
- cmi_local_minus_shared: diff -0.0164, t -3.38, p 0.0118
- cmi_local_minus_mmoe: diff -0.0165, t -3.12, p 0.0168
- cmi_task_minus_multi: diff -0.0036, t -1.44, p 0.1941
- cmi_local_minus_multi: diff 0.0238, t 6.82, p 0.0002
- multi_minus_shared: diff -0.0403, t -7.41, p 0.0001
- multi_minus_mmoe: diff -0.0403, t -7.28, p 0.0002
- oracle_minus_shared: diff -0.0458, t -9.60, p 0.0000
- cmi_task_minus_oracle: diff 0.0019, t 1.29, p 0.2393
- cmi_true_minus_shared: diff -0.0444, t -9.10, p 0.0000
- cmi_true_minus_mmoe: diff -0.0445, t -8.10, p 0.0001
- cmi_true_minus_oracle: diff 0.0014, t 0.92, p 0.3861
- mmoe_minus_shared: diff 0.0001, t 0.06, p 0.9548
- uncond_minus_shared: diff 0.0142, t 2.48, p 0.0424

