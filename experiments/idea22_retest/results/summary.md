# Idea 22 retest: heterogeneous local CMI estimators

Seeds: 12 (2201–2212). Windows: 28. CPU seconds: 82.4.

## Truth checks

- gaussian_closed: 0.247348
- gaussian_numeric: 0.247348
- gaussian_abs_diff: 0.000000
- heavy_cmi_beta_0.8: 0.370753
- nonlinear_cmi_beta_0.9: 0.383570
- misspec_closed_beta_0.8: 0.171653
- misspec_sample_beta_0.8: 0.170576
- misspec_abs_diff: 0.001077
- student_t_entropy_df3: 1.773478

## Overall RMSE against known local CMI

| method | RMSE | MAE | Spearman |
|---|---:|---:|---:|
| resid_ksg | 0.1070 ± 0.0121 | 0.0810 ± 0.0072 | 0.844 ± 0.059 |
| gaussian_cmi | 0.1604 ± 0.0119 | 0.1006 ± 0.0097 | 0.588 ± 0.056 |
| gcmi | 0.1613 ± 0.0093 | 0.1009 ± 0.0097 | 0.551 ± 0.058 |
| fp_cmi | 0.1488 ± 0.0080 | 0.1114 ± 0.0079 | 0.803 ± 0.037 |
| ridge_resid_ksg | 0.1059 ± 0.0121 | 0.0805 ± 0.0073 | 0.848 ± 0.057 |
| spline_resid_ksg | 0.1249 ± 0.0109 | 0.0900 ± 0.0085 | 0.795 ± 0.065 |
| neural_cmi | 0.1298 ± 0.0191 | 0.0970 ± 0.0113 | 0.789 ± 0.044 |
| head | 0.1032 ± 0.0149 | 0.0780 ± 0.0085 | 0.854 ± 0.036 |
| switch | 0.1041 ± 0.0108 | 0.0775 ± 0.0064 | 0.852 ± 0.049 |
| cf | 0.0994 ± 0.0149 | 0.0732 ± 0.0092 | 0.862 ± 0.046 |
| loso | 0.0969 ± 0.0137 | 0.0735 ± 0.0077 | 0.867 ± 0.043 |
| oracle | 0.0578 ± 0.0110 | 0.0353 ± 0.0070 | 0.956 ± 0.014 |
| linear_head_abs | — | — | 0.493 ± 0.087 |

Best single estimator by mean RMSE: `ridge_resid_ksg`.

Transfer selector, trained on seeds 2201–2206 and scored on seeds 2207–2212: RMSE 0.1044 ± 0.0132. On the same held-out seeds, residual + KSG is 0.1098 and the best single estimator is 0.1086.

Idea-table switch with the true regime label: RMSE 0.1032 ± 0.0165, Spearman 0.851.
Regime-winner switch with the true regime label: RMSE 0.0872 ± 0.0127, Spearman 0.884.
Regime winners: {'collinear': 'gaussian_cmi', 'gaussian': 'gaussian_cmi', 'gaussian_small': 'gaussian_cmi', 'heavy': 'ridge_resid_ksg', 'highdim': 'gaussian_cmi', 'misspec': 'spline_resid_ksg', 'nonlinear': 'neural_cmi'}.

## Paired RMSE differences

- gaussian_cmi_minus_resid_ksg_rmse: +0.0534, t = 11.07
- gaussian_cmi_minus_best_single_rmse: +0.0544, t = 10.61
- gcmi_minus_resid_ksg_rmse: +0.0543, t = 12.85
- gcmi_minus_best_single_rmse: +0.0554, t = 12.15
- fp_cmi_minus_resid_ksg_rmse: +0.0419, t = 15.90
- fp_cmi_minus_best_single_rmse: +0.0429, t = 14.60
- ridge_resid_ksg_minus_resid_ksg_rmse: -0.0010, t = -1.31
- spline_resid_ksg_minus_resid_ksg_rmse: +0.0180, t = 5.08
- spline_resid_ksg_minus_best_single_rmse: +0.0190, t = 5.70
- neural_cmi_minus_resid_ksg_rmse: +0.0228, t = 4.10
- neural_cmi_minus_best_single_rmse: +0.0239, t = 3.98
- head_minus_resid_ksg_rmse: -0.0037, t = -0.86
- head_minus_best_single_rmse: -0.0027, t = -0.60
- switch_minus_resid_ksg_rmse: -0.0029, t = -1.62
- switch_minus_best_single_rmse: -0.0019, t = -1.06
- cf_minus_resid_ksg_rmse: -0.0076, t = -1.73
- cf_minus_best_single_rmse: -0.0065, t = -1.47
- loso_minus_resid_ksg_rmse: -0.0101, t = -3.14
- loso_minus_best_single_rmse: -0.0090, t = -3.04
- oracle_minus_resid_ksg_rmse: -0.0491, t = -14.85
- oracle_minus_best_single_rmse: -0.0481, t = -14.51
- transfer_minus_resid_ksg_rmse: -0.0054, t = -1.13
- transfer_minus_ridge_resid_ksg_rmse: -0.0042, t = -0.84
- transfer_minus_head_rmse: +0.0007, t = 0.09
- transfer_minus_switch_rmse: -0.0013, t = -0.22
- transfer_minus_cf_rmse: +0.0068, t = 0.79
- idea_table_minus_resid_ksg_rmse: -0.0038, t = -0.82
- idea_table_minus_ridge_resid_ksg_rmse: -0.0028, t = -0.56
- regime_winner_minus_resid_ksg_rmse: -0.0198, t = -5.81
- regime_winner_minus_ridge_resid_ksg_rmse: -0.0187, t = -6.16

## Regime MAE

| regime | n | resid_ksg | gaussian_cmi | gcmi | fp_cmi | ridge_resid_ksg | spline_resid_ksg | neural_cmi | winner | spline switch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| collinear | 4 | 0.0427 | 0.0256 | 0.0279 | 0.0397 | 0.0397 | 0.0405 | 0.0365 | gaussian_cmi | 0.021 |
| gaussian | 4 | 0.0683 | 0.0464 | 0.0501 | 0.0723 | 0.0701 | 0.0649 | 0.0618 | gaussian_cmi | 0.042 |
| gaussian_small | 4 | 0.0989 | 0.0743 | 0.0803 | 0.1059 | 0.0986 | 0.1040 | 0.1305 | gaussian_cmi | 0.021 |
| heavy | 4 | 0.0677 | 0.1056 | 0.0938 | 0.0923 | 0.0667 | 0.0817 | 0.1473 | ridge_resid_ksg | 0.042 |
| highdim | 4 | 0.0655 | 0.0471 | 0.0487 | 0.2044 | 0.0646 | 0.0731 | 0.0883 | gaussian_cmi | 0.000 |
| misspec | 4 | 0.0784 | 0.0772 | 0.0661 | 0.0698 | 0.0779 | 0.0536 | 0.0906 | spline_resid_ksg | 0.979 |
| nonlinear | 4 | 0.1453 | 0.3280 | 0.3391 | 0.1955 | 0.1461 | 0.2124 | 0.1242 | neural_cmi | 0.021 |

## Oracle choice rate

- resid_ksg: 0.104
- gaussian_cmi: 0.158
- gcmi: 0.161
- fp_cmi: 0.134
- ridge_resid_ksg: 0.080
- spline_resid_ksg: 0.202
- neural_cmi: 0.161

Head rule matches the oracle on 0.170 of windows. Cross-fitted loss rule matches on 0.190. Leave-one-seed-out selector matches on 0.277.

