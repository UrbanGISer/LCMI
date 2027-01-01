# Idea 22 heterogeneous local CMI estimators

Seeds: 8. Windows: 24. Local n: 80. CPU seconds: 1.0.

## Truth checks

- gaussian_closed: 0.247348
- gaussian_numeric: 0.247348
- gaussian_abs_diff: 0.000000
- heavy_cmi_beta_0.8: 0.370753
- nonlinear_cmi_beta_0.9: 0.383570
- student_t_entropy_df3: 1.773478

## Overall RMSE against known local CMI

| method | RMSE | MAE | Spearman |
|---|---:|---:|---:|
| resid_ksg | 0.0964 ± 0.0215 | 0.0725 ± 0.0152 | 0.865 ± 0.058 |
| gaussian_cmi | 0.1781 ± 0.0162 | 0.1086 ± 0.0091 | 0.468 ± 0.096 |
| gcmi | 0.1770 ± 0.0029 | 0.1065 ± 0.0049 | 0.411 ± 0.051 |
| fp_cmi | 0.1334 ± 0.0229 | 0.0983 ± 0.0152 | 0.811 ± 0.054 |
| ridge_resid_ksg | 0.0970 ± 0.0214 | 0.0723 ± 0.0142 | 0.858 ± 0.057 |
| rule | 0.1642 ± 0.0147 | 0.0967 ± 0.0090 | 0.559 ± 0.106 |
| trained | 0.0955 ± 0.0195 | 0.0693 ± 0.0125 | 0.888 ± 0.030 |
| oracle | 0.0725 ± 0.0206 | 0.0436 ± 0.0110 | 0.943 ± 0.029 |
| linear_head_abs | — | — | 0.332 ± 0.112 |

Best single estimator by mean RMSE: `resid_ksg`.

Idea-table switch with the true regime label: RMSE 0.0946 ± 0.0162, Spearman 0.876.
Regime-winner switch with the true regime label: RMSE 0.0917 ± 0.0186, Spearman 0.885.
Regime winners: {'collinear': 'gaussian_cmi', 'gaussian': 'gcmi', 'heavy': 'gcmi', 'highdim': 'gcmi', 'nonlinear': 'resid_ksg'}.

## Paired RMSE differences

- gaussian_cmi_minus_resid_ksg_rmse: +0.0817, t = 9.62
- gcmi_minus_resid_ksg_rmse: +0.0806, t = 10.66
- fp_cmi_minus_resid_ksg_rmse: +0.0370, t = 8.18
- ridge_resid_ksg_minus_resid_ksg_rmse: +0.0005, t = 0.96
- rule_minus_resid_ksg_rmse: +0.0678, t = 7.61
- trained_minus_resid_ksg_rmse: -0.0009, t = -0.18
- oracle_minus_resid_ksg_rmse: -0.0240, t = -8.69
- rule_minus_best_single_rmse: +0.0678, t = 7.61
- trained_minus_best_single_rmse: -0.0009, t = -0.18
- oracle_minus_best_single_rmse: -0.0240, t = -8.69
- idea_table_minus_resid_ksg_rmse: -0.0019, t = -0.57
- regime_winner_minus_resid_ksg_rmse: -0.0047, t = -1.39

## Regime MAE

| regime | n | resid_ksg | gaussian_cmi | gcmi | fp_cmi | ridge_resid_ksg | winner |
|---|---:|---:|---:|---:|---:|---:|---|
| collinear | 5 | 0.0345 | 0.0259 | 0.0310 | 0.0359 | 0.0345 | gaussian_cmi |
| gaussian | 5 | 0.0610 | 0.0430 | 0.0403 | 0.0560 | 0.0603 | gcmi |
| heavy | 5 | 0.0820 | 0.0976 | 0.0772 | 0.0972 | 0.0805 | gcmi |
| highdim | 4 | 0.0530 | 0.0528 | 0.0483 | 0.1474 | 0.0532 | gcmi |
| nonlinear | 5 | 0.1283 | 0.3127 | 0.3241 | 0.1646 | 0.1292 | resid_ksg |

## Oracle choice rate

- resid_ksg: 0.182
- gaussian_cmi: 0.198
- gcmi: 0.234
- fp_cmi: 0.208
- ridge_resid_ksg: 0.177

Rule selector matches the oracle choice on 0.219 of windows. Trained selector matches on 0.307.

