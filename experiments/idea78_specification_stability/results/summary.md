# Idea 78 specification stability

seeds: 8
elapsed_sec: 55.4

## sbm_aligned
sign_accuracy: 0.956 ± 0.018
sign_error_rate: 0.044 ± 0.018
error_low_t_rate: 0.922 ± 0.105
error_small_flip_rate: 0.694 ± 0.210
confident_rate: 0.704 ± 0.051
any_flip_rate: 0.107 ± 0.020
confident_any_flip_rate: 0.011 ± 0.012
unconfident_any_flip_rate: 0.340 ± 0.060
wrong_confident_rate: 0.004 ± 0.005
wrong_confident_small_flip_rate: 0.250 ± 0.500
error_rate_confident: 0.005 ± 0.006
error_rate_confident_flip: 0.111 ± 0.272
error_rate_confident_stable: 0.004 ± 0.006
spearman_invt_flip: 0.254 ± 0.070
spearman_se_flip: 0.149 ± 0.084
auroc_se: 0.789 ± 0.076
auroc_invt: 0.917 ± 0.031
auroc_flip: 0.814 ± 0.110
auroc_specsd: 0.677 ± 0.100
auroc_combo: 0.900 ± 0.049
auroc_cmi_sd: 0.153 ± 0.063
partial_spearman_flip_error_given_t: 0.759 ± 0.085
selective_t_acc: 0.995 ± 0.006
selective_t_cov: 0.704 ± 0.051
selective_flip_acc: 0.982 ± 0.016
selective_flip_cov: 0.893 ± 0.020
selective_both_acc: 0.996 ± 0.006
selective_both_cov: 0.696 ± 0.055
selective_matched_t_acc: 0.983 ± 0.014
selective_matched_t_cov: 0.893 ± 0.020
mean_window_foreign: 0.258 ± 0.008
mixed_confident_flip: 0.021 ± 0.020
pure_confident_flip: 0.009 ± 0.013
quadratic_flip_rate: 0.022 ± 0.012
alt_flip_rate: 0.008 ± 0.004
alt_confident_flip_rate: 0.000 ± 0.000
alt_sign_accuracy: 0.951 ± 0.016
wrong_confident_alt_flip_rate: 0.000 ± 0.000
alt_sign_accuracy_on_wrong_confident: 0.000 ± 0.000
block2_default_sign_accuracy: 0.994 ± 0.007
block2_alt_sign_accuracy: 0.992 ± 0.013
block2_confident_rate: 0.839 ± 0.107
block2_wrong_confident_rate: 0.000 ± 0.000
block2_alt_flip_rate: 0.005 ± 0.009
block01_sign_accuracy: 0.937 ± 0.027
block01_confident_any_flip_rate: 0.016 ± 0.016
attr_knn_flip_rate: 0.418 ± 0.033
attr_knn_confident_flip_rate: 0.385 ± 0.040
attr_knn_sign_accuracy: 0.572 ± 0.035
median_abs_t: 3.007 ± 0.344
mean_cmi: 0.193 ± 0.035
auroc_combo_minus_invt: -0.017, t=-0.97
auroc_flip_minus_invt: -0.103, t=-2.81
selective_flip_minus_matched_t: -0.000, t=-0.03

## sbm_suppressor
sign_accuracy: 0.697 ± 0.055
sign_error_rate: 0.303 ± 0.055
error_low_t_rate: 0.688 ± 0.119
error_small_flip_rate: 0.197 ± 0.079
confident_rate: 0.522 ± 0.034
any_flip_rate: 0.136 ± 0.035
confident_any_flip_rate: 0.015 ± 0.015
unconfident_any_flip_rate: 0.270 ± 0.067
wrong_confident_rate: 0.099 ± 0.048
wrong_confident_small_flip_rate: 0.037 ± 0.069
error_rate_confident: 0.188 ± 0.088
error_rate_confident_flip: 0.207 ± 0.217
error_rate_confident_stable: 0.187 ± 0.089
spearman_invt_flip: 0.282 ± 0.055
spearman_se_flip: 0.151 ± 0.068
auroc_se: 0.608 ± 0.109
auroc_invt: 0.706 ± 0.073
auroc_flip: 0.542 ± 0.038
auroc_specsd: 0.450 ± 0.063
auroc_combo: 0.655 ± 0.065
auroc_cmi_sd: 0.287 ± 0.063
partial_spearman_flip_error_given_t: 0.191 ± 0.201
selective_t_acc: 0.812 ± 0.088
selective_t_cov: 0.522 ± 0.034
selective_flip_acc: 0.717 ± 0.063
selective_flip_cov: 0.864 ± 0.035
selective_both_acc: 0.813 ± 0.089
selective_both_cov: 0.514 ± 0.031
selective_matched_t_acc: 0.732 ± 0.069
selective_matched_t_cov: 0.864 ± 0.035
mean_window_foreign: 0.262 ± 0.007
mixed_confident_flip: 0.016 ± 0.035
pure_confident_flip: 0.014 ± 0.013
quadratic_flip_rate: 0.030 ± 0.012
alt_flip_rate: 0.166 ± 0.039
alt_confident_flip_rate: 0.051 ± 0.037
alt_sign_accuracy: 0.859 ± 0.052
wrong_confident_alt_flip_rate: 0.281 ± 0.177
alt_sign_accuracy_on_wrong_confident: 0.281 ± 0.177
block2_default_sign_accuracy: 0.180 ± 0.170
block2_alt_sign_accuracy: 0.642 ± 0.148
block2_confident_rate: 0.300 ± 0.135
block2_wrong_confident_rate: 0.295 ± 0.142
block2_alt_flip_rate: 0.463 ± 0.124
block01_sign_accuracy: 0.956 ± 0.014
block01_confident_any_flip_rate: 0.013 ± 0.013
median_abs_t: 2.090 ± 0.160
mean_cmi: 0.119 ± 0.012
auroc_combo_minus_invt: -0.051, t=-7.35
auroc_flip_minus_invt: -0.164, t=-7.44
selective_flip_minus_matched_t: -0.015, t=-1.87

## er_aligned
sign_accuracy: 0.632 ± 0.026
sign_error_rate: 0.368 ± 0.026
error_low_t_rate: 0.675 ± 0.098
error_small_flip_rate: 0.339 ± 0.066
confident_rate: 0.358 ± 0.101
any_flip_rate: 0.274 ± 0.058
confident_any_flip_rate: 0.026 ± 0.021
unconfident_any_flip_rate: 0.412 ± 0.058
wrong_confident_rate: 0.119 ± 0.036
wrong_confident_small_flip_rate: 0.026 ± 0.036
error_rate_confident: 0.333 ± 0.033
error_rate_confident_flip: 0.286 ± 0.393
error_rate_confident_stable: 0.333 ± 0.029
spearman_invt_flip: 0.434 ± 0.065
spearman_se_flip: 0.126 ± 0.104
auroc_se: 0.525 ± 0.030
auroc_invt: 0.562 ± 0.016
auroc_flip: 0.555 ± 0.021
auroc_specsd: 0.540 ± 0.047
auroc_combo: 0.536 ± 0.067
auroc_cmi_sd: 0.473 ± 0.046
partial_spearman_flip_error_given_t: 0.061 ± 0.140
selective_t_acc: 0.667 ± 0.033
selective_t_cov: 0.358 ± 0.101
selective_flip_acc: 0.665 ± 0.029
selective_flip_cov: 0.726 ± 0.058
selective_both_acc: 0.667 ± 0.029
selective_both_cov: 0.348 ± 0.099
selective_matched_t_acc: 0.669 ± 0.029
selective_matched_t_cov: 0.726 ± 0.058
mean_window_foreign: 0.649 ± 0.004
mixed_confident_flip: 0.026 ± 0.021
pure_confident_flip: NA
quadratic_flip_rate: 0.053 ± 0.027
median_abs_t: 1.568 ± 0.311
mean_cmi: 0.077 ± 0.018
auroc_combo_minus_invt: -0.026, t=-1.09
auroc_flip_minus_invt: -0.007, t=-1.31
selective_flip_minus_matched_t: -0.004, t=-0.79

## homogeneous
sign_accuracy: 1.000 ± 0.000
sign_error_rate: 0.000 ± 0.000
error_low_t_rate: NA
error_small_flip_rate: NA
confident_rate: 0.973 ± 0.033
any_flip_rate: 0.003 ± 0.003
confident_any_flip_rate: 0.001 ± 0.002
unconfident_any_flip_rate: 0.276 ± 0.401
wrong_confident_rate: 0.000 ± 0.000
wrong_confident_small_flip_rate: NA
error_rate_confident: 0.000 ± 0.000
error_rate_confident_flip: 0.000 ± 0.000
error_rate_confident_stable: 0.000 ± 0.000
spearman_invt_flip: 0.014 ± 0.019
spearman_se_flip: 0.009 ± 0.042
auroc_se: NA
auroc_invt: NA
auroc_flip: NA
auroc_specsd: NA
auroc_combo: NA
auroc_cmi_sd: NA
partial_spearman_flip_error_given_t: NA
selective_t_acc: 1.000 ± 0.000
selective_t_cov: 0.973 ± 0.033
selective_flip_acc: 1.000 ± 0.000
selective_flip_cov: 0.997 ± 0.003
selective_both_acc: 1.000 ± 0.000
selective_both_cov: 0.973 ± 0.033
selective_matched_t_acc: 1.000 ± 0.000
selective_matched_t_cov: 0.997 ± 0.003
mean_window_foreign: 0.257 ± 0.006
mixed_confident_flip: 0.000 ± 0.000
pure_confident_flip: 0.001 ± 0.002
quadratic_flip_rate: 0.000 ± 0.000
median_abs_t: 5.049 ± 0.527
mean_cmi: 0.376 ± 0.056
auroc_combo_minus_invt: nan, t=nan
auroc_flip_minus_invt: nan, t=nan
selective_flip_minus_matched_t: 0.000, t=0.00

## null
sign_accuracy: NA
sign_error_rate: NA
error_low_t_rate: NA
error_small_flip_rate: NA
confident_rate: 0.054 ± 0.033
any_flip_rate: 0.378 ± 0.073
confident_any_flip_rate: 0.005 ± 0.015
unconfident_any_flip_rate: 0.399 ± 0.074
wrong_confident_rate: NA
wrong_confident_small_flip_rate: NA
error_rate_confident: NA
error_rate_confident_flip: NA
error_rate_confident_stable: NA
spearman_invt_flip: 0.505 ± 0.047
spearman_se_flip: 0.043 ± 0.065
auroc_se: NA
auroc_invt: NA
auroc_flip: NA
auroc_specsd: NA
auroc_combo: NA
auroc_cmi_sd: NA
partial_spearman_flip_error_given_t: NA
selective_t_acc: NA
selective_t_cov: NA
selective_flip_acc: NA
selective_flip_cov: NA
selective_both_acc: NA
selective_both_cov: NA
selective_matched_t_acc: NA
selective_matched_t_cov: NA
mean_window_foreign: 0.258 ± 0.007
mixed_confident_flip: 0.000 ± 0.000
pure_confident_flip: 0.008 ± 0.022
quadratic_flip_rate: 0.074 ± 0.026
median_abs_t: 0.668 ± 0.123
mean_cmi: 0.021 ± 0.005

