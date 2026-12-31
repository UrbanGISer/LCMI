# Idea 85 local response editing experiment

seeds=10  elapsed_sec=4.1  n=1600  region=82  far_nodes=1413

Edit region slope flips from a smooth positive field to -1. d1_slope_change is the mean absolute slope change on the graph neighbors of the region. far_slope_change uses nodes at graph distance >= 4. Lower change is more stable. Lower edit_rmse means the region moved closer to the new slope.

| method | edit_rmse | edit_sign | region_slope | d1_slope_change | far_slope_change | outside_slope_change | near_slope_change | far_pred_change | boundary_jump |
|---|---|---|---|---|---|---|---|---|---|
| before | 2.175 ± 0.015 | 0.000 ± 0.000 | 1.175 ± 0.015 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.012 ± 0.002 |
| full_retrain | 1.099 ± 0.087 | 0.389 ± 0.174 | 0.078 ± 0.092 | 0.617 ± 0.060 | 0.033 ± 0.004 | 0.062 ± 0.007 | 0.522 ± 0.053 | 0.024 ± 0.003 | 0.229 ± 0.022 |
| naive_local | 0.065 ± 0.026 | 1.000 ± 0.000 | -0.998 ± 0.030 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 2.169 ± 0.027 |
| local_edit | 0.065 ± 0.026 | 1.000 ± 0.000 | -0.998 ± 0.030 | 1.545 ± 0.038 | 0.083 ± 0.005 | 0.155 ± 0.007 | 1.308 ± 0.040 | 0.060 ± 0.003 | 0.585 ± 0.040 |
| local_edit_r3 | 0.065 ± 0.026 | 1.000 ± 0.000 | -0.998 ± 0.030 | 1.388 ± 0.029 | 0.000 ± 0.000 | 0.056 ± 0.001 | 1.073 ± 0.026 | 0.000 ± 0.000 | 0.734 ± 0.031 |

## Decay of absolute slope change, mean over seeds

| method | d=0 | d=1 | d=2 | d=3 | d=4 | d=5 | d=6 | d=7 | d=8 |
|---|---|---|---|---|---|---|---|---|---|
| full_retrain | 1.0971 | 0.6173 | 0.4380 | 0.3148 | 0.2299 | 0.1710 | 0.1306 | 0.0988 | 0.0738 |
| naive_local | 2.1727 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| local_edit | 2.1727 | 1.5446 | 1.0981 | 0.7885 | 0.5753 | 0.4278 | 0.3267 | 0.2471 | 0.1844 |
| local_edit_r3 | 2.1727 | 1.3882 | 0.7943 | 0.3449 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Paired comparisons

Positive delta on edit_rmse means the first method has lower error. Positive delta on far_slope_change means the first method changed far nodes less.

- local_edit_vs_full_retrain_edit_rmse: Δ=+1.0331 ± 0.0762  t=+42.88
- local_edit_vs_full_retrain_d1_slope_change: Δ=-0.9273 ± 0.0573  t=-51.18
- local_edit_vs_full_retrain_far_slope_change: Δ=-0.0499 ± 0.0033  t=-48.38
- local_edit_vs_full_retrain_outside_slope_change: Δ=-0.0928 ± 0.0055  t=-53.01
- local_edit_vs_full_retrain_boundary_jump: Δ=-0.3555 ± 0.0365  t=-30.77
- local_edit_vs_naive_local_edit_rmse: Δ=+0.0000 ± 0.0000  t=+0.00
- local_edit_vs_naive_local_d1_slope_change: Δ=-1.5446 ± 0.0384  t=-127.27
- local_edit_vs_naive_local_far_slope_change: Δ=-0.0832 ± 0.0048  t=-54.67
- local_edit_vs_naive_local_outside_slope_change: Δ=-0.1546 ± 0.0068  t=-72.26
- local_edit_vs_naive_local_boundary_jump: Δ=+1.5843 ± 0.0389  t=+128.69
- naive_local_vs_full_retrain_edit_rmse: Δ=+1.0331 ± 0.0762  t=+42.88
- naive_local_vs_full_retrain_d1_slope_change: Δ=+0.6173 ± 0.0596  t=+32.77
- naive_local_vs_full_retrain_far_slope_change: Δ=+0.0333 ± 0.0041  t=+25.43
- naive_local_vs_full_retrain_outside_slope_change: Δ=+0.0618 ± 0.0070  t=+27.94
- naive_local_vs_full_retrain_boundary_jump: Δ=-1.9398 ± 0.0355  t=-172.64
- local_edit_r3_vs_full_retrain_edit_rmse: Δ=+1.0331 ± 0.0762  t=+42.88
- local_edit_r3_vs_full_retrain_d1_slope_change: Δ=-0.7708 ± 0.0595  t=-40.98
- local_edit_r3_vs_full_retrain_far_slope_change: Δ=+0.0333 ± 0.0041  t=+25.43
- local_edit_r3_vs_full_retrain_outside_slope_change: Δ=+0.0063 ± 0.0067  t=+2.97
- local_edit_r3_vs_full_retrain_boundary_jump: Δ=-0.5048 ± 0.0287  t=-55.68
- local_edit_r3_vs_naive_local_edit_rmse: Δ=+0.0000 ± 0.0000  t=+0.00
- local_edit_r3_vs_naive_local_d1_slope_change: Δ=-1.3882 ± 0.0292  t=-150.08
- local_edit_r3_vs_naive_local_far_slope_change: Δ=+0.0000 ± 0.0000  t=+0.00
- local_edit_r3_vs_naive_local_outside_slope_change: Δ=-0.0555 ± 0.0014  t=-124.82
- local_edit_r3_vs_naive_local_boundary_jump: Δ=+1.4349 ± 0.0302  t=+150.45
- local_edit_r3_vs_local_edit_edit_rmse: Δ=+0.0000 ± 0.0000  t=+0.00
- local_edit_r3_vs_local_edit_d1_slope_change: Δ=+0.1564 ± 0.0125  t=+39.47
- local_edit_r3_vs_local_edit_far_slope_change: Δ=+0.0832 ± 0.0048  t=+54.67
- local_edit_r3_vs_local_edit_outside_slope_change: Δ=+0.0991 ± 0.0059  t=+52.97
- local_edit_r3_vs_local_edit_boundary_jump: Δ=-0.1494 ± 0.0121  t=-39.14

## Shared linear model

- full retrain global slope: 1.077 ± 0.011 -> 0.963 ± 0.020
- full retrain far slope change: 0.114 ± 0.021
- full retrain region edit RMSE vs new slope -1: 1.963 ± 0.020
- naive local region edit RMSE: 0.025 ± 0.019
- naive local far slope change: 0 by construction

## Diagnostics

- pre-edit slope RMSE vs true smooth field: 0.038 ± 0.003
- local-edit constraint residual: 3.11e-15
- null edit max coefficient change: 0.00e+00

