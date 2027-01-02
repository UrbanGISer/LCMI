# Idea 28 CPU falsification

8 seeds, n = 240, 6 reruns, 5 bootstraps. CPU 32.4 s. Graph is a non-spatial SBM.

## aligned

| quantity | mean ± sd |
|---|---:|
| n_matched_reruns | 4.500 ± 0.756 |
| mean_pair_rmse_frac | 0.306 ± 0.039 |
| mean_pair_corr | 0.955 ± 0.016 |
| ref_test_mse | 0.238 ± 0.037 |
| surr_flip_rate | 0.000 ± 0.000 |
| fd_flip_rate | 0.034 ± 0.023 |
| mlp_surr_sign_acc | 1.000 ± 0.000 |
| head_sign_acc | 1.000 ± 0.000 |
| proposed_replace_sign_acc | 1.000 ± 0.000 |
| mlp_surr_rerun_agree | 1.000 ± 0.000 |
| head_bootstrap_agree | 1.000 ± 0.000 |
| flip_among_head_|t|>=2 | 0.000 ± 0.000 |
| flip_among_head_|t|<2 | 0.000 ± 0.000 |
| head_sign_acc_all | 1.000 ± 0.000 |
| mlp_sign_acc_all | 1.000 ± 0.000 |
| test_node_close_frac | 0.729 ± 0.034 |
| surr_flip_rate_close_test | 0.000 ± 0.000 |

AUROC for detecting surrogate sign flips on prediction-matched test nodes:

| score | AUROC |
|---|---:|
| proposed_|t|xCMI | nan ± nan |
| head_|t| | nan ± nan |
| head_bootstrap_agree | nan ± nan |
| mlp_bootstrap_agree | nan ± nan |
| surrogate_|t| | nan ± nan |
| abs_surrogate_slope | nan ± nan |
| abs_fd | nan ± nan |
| local_cmi | nan ± nan |
| head_|t|_only_gate | nan ± nan |

Paired AUROC, proposed minus baseline:

- head_|t|: diff nan, t = nan
- head_bootstrap_agree: diff nan, t = nan
- mlp_bootstrap_agree: diff nan, t = nan
- surrogate_|t|: diff nan, t = nan
- abs_surrogate_slope: diff nan, t = nan
- abs_fd: diff nan, t = nan
- local_cmi: diff nan, t = nan

Head sign acc minus MLP surrogate: 0.000, t = 0.00
Proposed replace acc minus head: 0.000, t = 0.00
Selective proposed minus head |t|: 0.000, t = 0.00

## collinear

| quantity | mean ± sd |
|---|---:|
| n_matched_reruns | 3.375 ± 1.188 |
| mean_pair_rmse_frac | 0.330 ± 0.033 |
| mean_pair_corr | 0.940 ± 0.018 |
| ref_test_mse | 0.285 ± 0.086 |
| surr_flip_rate | 0.325 ± 0.140 |
| fd_flip_rate | 0.087 ± 0.045 |
| mlp_surr_sign_acc | 0.891 ± 0.071 |
| head_sign_acc | 0.941 ± 0.043 |
| proposed_replace_sign_acc | 0.893 ± 0.073 |
| mlp_surr_rerun_agree | 0.827 ± 0.062 |
| head_bootstrap_agree | 0.886 ± 0.024 |
| flip_among_head_|t|>=2 | 0.170 ± 0.120 |
| flip_among_head_|t|<2 | 0.350 ± 0.160 |
| head_sign_acc_all | 0.943 ± 0.028 |
| mlp_sign_acc_all | 0.902 ± 0.044 |
| test_node_close_frac | 0.714 ± 0.035 |
| surr_flip_rate_close_test | 0.171 ± 0.052 |

AUROC for detecting surrogate sign flips on prediction-matched test nodes:

| score | AUROC |
|---|---:|
| proposed_|t|xCMI | 0.578 ± 0.095 |
| head_|t| | 0.634 ± 0.089 |
| head_bootstrap_agree | 0.565 ± 0.063 |
| mlp_bootstrap_agree | 0.712 ± 0.080 |
| surrogate_|t| | 0.738 ± 0.079 |
| abs_surrogate_slope | 0.737 ± 0.100 |
| abs_fd | 0.504 ± 0.119 |
| local_cmi | 0.519 ± 0.087 |
| head_|t|_only_gate | 0.634 ± 0.089 |

Paired AUROC, proposed minus baseline:

- head_|t|: diff -0.055, t = -3.30
- head_bootstrap_agree: diff 0.013, t = 0.42
- mlp_bootstrap_agree: diff -0.134, t = -5.05
- surrogate_|t|: diff -0.159, t = -4.88
- abs_surrogate_slope: diff -0.159, t = -4.35
- abs_fd: diff 0.075, t = 1.98
- local_cmi: diff 0.060, t = 3.43

Head sign acc minus MLP surrogate: 0.051, t = 2.13
Proposed replace acc minus head: -0.049, t = -1.98
Selective proposed minus head |t|: -0.029, t = -4.42

## weak

| quantity | mean ± sd |
|---|---:|
| n_matched_reruns | 0.000 ± 0.000 |
| mean_pair_rmse_frac | 0.896 ± 0.131 |
| mean_pair_corr | 0.653 ± 0.065 |
| ref_test_mse | 0.640 ± 0.161 |
| surr_flip_rate | nan ± nan |
| fd_flip_rate | nan ± nan |
| mlp_surr_sign_acc | nan ± nan |
| head_sign_acc | nan ± nan |
| proposed_replace_sign_acc | nan ± nan |
| mlp_surr_rerun_agree | nan ± nan |
| head_bootstrap_agree | nan ± nan |
| flip_among_head_|t|>=2 | nan ± nan |
| flip_among_head_|t|<2 | nan ± nan |
| head_sign_acc_all | 0.911 ± 0.032 |
| mlp_sign_acc_all | 0.855 ± 0.070 |
| test_node_close_frac | 0.308 ± 0.035 |
| surr_flip_rate_close_test | 0.153 ± 0.049 |

AUROC for detecting surrogate sign flips on prediction-matched test nodes:

| score | AUROC |
|---|---:|
| proposed_|t|xCMI | nan ± nan |
| head_|t| | nan ± nan |
| head_bootstrap_agree | nan ± nan |
| mlp_bootstrap_agree | nan ± nan |
| surrogate_|t| | nan ± nan |
| abs_surrogate_slope | nan ± nan |
| abs_fd | nan ± nan |
| local_cmi | nan ± nan |
| head_|t|_only_gate | nan ± nan |

Paired AUROC, proposed minus baseline:

- head_|t|: diff nan, t = nan
- head_bootstrap_agree: diff nan, t = nan
- mlp_bootstrap_agree: diff nan, t = nan
- surrogate_|t|: diff nan, t = nan
- abs_surrogate_slope: diff nan, t = nan
- abs_fd: diff nan, t = nan
- local_cmi: diff nan, t = nan

Head sign acc minus MLP surrogate: nan, t = nan
Proposed replace acc minus head: nan, t = nan
Selective proposed minus head |t|: nan, t = nan

