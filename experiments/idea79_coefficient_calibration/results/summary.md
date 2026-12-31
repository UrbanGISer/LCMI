# Idea 79 coefficient calibration

Seeds: 8. CPU seconds: 4.1.
Mean 2-hop neighborhood: 107.3 ± 2.4.

## Slope recovery and checks

| model | test MSE | slope RMSE | Spearman | cal slope | conformal coverage | conformal width |
|---|---:|---:|---:|---:|---:|---:|
| local_head | 0.393 ± 0.112 | 0.361 ± 0.066 | 0.954 ± 0.009 | 0.749 ± 0.045 | 0.921 ± 0.048 | 2.113 ± 0.302 |
| pred_selected | 0.393 ± 0.112 | 0.361 ± 0.066 | 0.954 ± 0.009 | 0.749 ± 0.045 | 0.921 ± 0.048 | 2.113 ± 0.302 |
| proxy_selected | 0.393 ± 0.112 | 0.361 ± 0.066 | 0.954 ± 0.009 | 0.748 ± 0.045 | 0.921 ± 0.048 | 2.113 ± 0.304 |
| oversmooth | 1.091 ± 0.234 | 1.070 ± 0.057 | 0.965 ± 0.003 | 0.029 ± 0.005 | 0.929 ± 0.044 | 4.067 ± 0.593 |
| oracle_slope | 0.393 ± 0.112 | 0.361 ± 0.066 | 0.954 ± 0.009 | 0.749 ± 0.045 | 0.921 ± 0.048 | 2.112 ± 0.302 |
| global OLS | 1.172 ± 0.226 | 1.103 ± 0.056 | — | — | 0.929 ± 0.039 |

## Calibration without true coefficients

- LCC slope RMSE 0.361 ± 0.066, cal slope 0.748 ± 0.045, test MSE 0.396 ± 0.112.
- Graph-smoothed calibration slope RMSE 0.361 ± 0.066, cal slope 0.748 ± 0.045, test MSE 0.396 ± 0.112.
- Affine prediction recalibration of the prediction-selected model: test MSE 0.400 ± 0.111, affine slope 1.114 ± 0.070.
- Isotonic prediction recalibration test MSE 0.471 ± 0.077.
- Held-out prediction choice of a global slope multiplier: scale 1.163 ± 0.052, slope RMSE 0.327 ± 0.072, test MSE 0.384 ± 0.104.

## Checks that do not use true coefficients

- Bootstrap 90% coverage, local head 0.462 ± 0.036, width 0.478 ± 0.049.
- Bootstrap 90% coverage, prediction-selected 0.462 ± 0.036, width 0.478 ± 0.049.
- Bootstrap 90% coverage, oversmooth 0.000 ± 0.000, width 0.209 ± 0.047.
- Pure 0.4 scale, intercepts frozen, test MSE 0.869 ± 0.166.
- Pure 0.4 scale, local intercepts refit, test MSE 0.880 ± 0.173.

## Constant slope, varying noise

- Local slope RMSE 0.143 ± 0.037.
- Spearman(local dependence, noise sd) -0.818 ± 0.070.
- Spearman(|local slope|, noise sd) 0.032 ± 0.544.
- Block dependence: 0.850 ± 0.030, 0.777 ± 0.052, 0.695 ± 0.065, 0.509 ± 0.067.

## Paired differences

- lcc_rmse_minus_local: mean 0.000, t = 6.36, p = 0.000382.
- lcc_rmse_minus_pred_selected: mean 0.000, t = 6.36, p = 0.000382.
- graph_rmse_minus_pred_selected: mean 0.000, t = 2.42, p = 0.0459.
- pred_selected_mse_minus_local: mean 0.000, t = 0.00, p = 1.
- pred_selected_rmse_minus_oracle: mean 0.000, t = 1.00, p = 0.351.
- lcc_rmse_minus_oversmooth: mean -0.708, t = -37.35, p = 2.57e-09.
- graph_rmse_minus_local: mean 0.000, t = 2.42, p = 0.0459.
- graph_rmse_minus_oversmooth: mean -0.709, t = -37.33, p = 2.57e-09.
- pred_selected_rmse_minus_local: mean 0.000, t = 0.00, p = 1.
- oversmooth_mse_minus_local: mean 0.698, t = 11.82, p = 7.02e-06.
- proxy_rmse_minus_pred_rmse: mean 0.000, t = 6.42, p = 0.00036.
- oracle_rmse_minus_pred_rmse: mean -0.000, t = -1.00, p = 0.351.
- affine_mse_minus_oversmooth_mse: mean -0.691, t = -11.35, p = 9.24e-06.
- intercept_refit_mse_minus_deployed: mean 0.487, t = 15.01, p = 1.4e-06.
- scale_cal_rmse_minus_deployed: mean -0.034, t = -7.51, p = 0.000137.
- scale_cal_mse_minus_deployed: mean -0.009, t = -1.73, p = 0.128.

## Selection

- Prediction-selected smooth 0.000 ± 0.000.
- Oracle slope-selected smooth 0.000 ± 0.000.
- Proxy-selected smooth 0.000 ± 0.000.
