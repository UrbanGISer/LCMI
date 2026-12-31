# Idea 85 local response editing experiment

seeds=10  elapsed_sec=2.6  n=1600  region=82  far_nodes=1413

Edit region slope flips from a smooth positive field to -1. d1_slope_change is the mean absolute slope change on the graph neighbors of the region. far_slope_change uses nodes at graph distance >= 4. Lower change is more stable. Lower edit_rmse means the region moved closer to the new slope.

| method | edit_rmse | edit_sign | region_slope | d1_slope_change | far_slope_change | outside_slope_change | near_slope_change | far_pred_change | boundary_jump |
|---|---|---|---|---|---|---|---|---|---|
| before | 2.173 ± 0.019 | 0.000 ± 0.000 | 1.172 ± 0.019 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.032 ± 0.004 |
| full_retrain | 0.739 ± 0.061 | 0.822 ± 0.055 | -0.330 ± 0.065 | 0.668 ± 0.063 | 0.012 ± 0.002 | 0.039 ± 0.005 | 0.518 ± 0.055 | 0.007 ± 0.001 | 0.444 ± 0.038 |
| naive_local | 0.065 ± 0.026 | 1.000 ± 0.000 | -0.998 ± 0.030 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 2.166 ± 0.031 |
| local_edit | 0.065 ± 0.026 | 1.000 ± 0.000 | -0.998 ± 0.030 | 1.253 ± 0.069 | 0.022 ± 0.003 | 0.073 ± 0.006 | 0.973 ± 0.065 | 0.013 ± 0.001 | 0.862 ± 0.077 |
| local_edit_r3 | 0.065 ± 0.026 | 1.000 ± 0.000 | -0.998 ± 0.030 | 1.200 ± 0.060 | 0.000 ± 0.000 | 0.045 ± 0.003 | 0.890 ± 0.052 | 0.000 ± 0.000 | 0.913 ± 0.070 |

## Decay of absolute slope change, mean over seeds

| method | d=0 | d=1 | d=2 | d=3 | d=4 | d=5 | d=6 | d=7 | d=8 |
|---|---|---|---|---|---|---|---|---|---|
| full_retrain | 1.5015 | 0.6683 | 0.3857 | 0.2242 | 0.1324 | 0.0798 | 0.0499 | 0.0313 | 0.0197 |
| naive_local | 2.1695 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| local_edit | 2.1695 | 1.2532 | 0.7243 | 0.4198 | 0.2474 | 0.1490 | 0.0933 | 0.0585 | 0.0368 |
| local_edit_r3 | 2.1695 | 1.2001 | 0.6155 | 0.2473 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Paired comparisons

Positive delta on edit_rmse means the first method has lower error. Positive delta on far_slope_change means the first method changed far nodes less.

- local_edit_vs_full_retrain_edit_rmse: Δ=+0.6731 ± 0.0541  t=+39.32
- local_edit_vs_full_retrain_d1_slope_change: Δ=-0.5848 ± 0.0400  t=-46.18
- local_edit_vs_full_retrain_far_slope_change: Δ=-0.0102 ± 0.0011  t=-28.90
- local_edit_vs_full_retrain_outside_slope_change: Δ=-0.0342 ± 0.0026  t=-41.02
- local_edit_vs_full_retrain_boundary_jump: Δ=-0.4180 ± 0.0555  t=-23.79
- local_edit_vs_naive_local_edit_rmse: Δ=+0.0000 ± 0.0000  t=+0.00
- local_edit_vs_naive_local_d1_slope_change: Δ=-1.2532 ± 0.0687  t=-57.71
- local_edit_vs_naive_local_far_slope_change: Δ=-0.0219 ± 0.0026  t=-26.93
- local_edit_vs_naive_local_outside_slope_change: Δ=-0.0734 ± 0.0060  t=-38.65
- local_edit_vs_naive_local_boundary_jump: Δ=+1.3038 ± 0.0723  t=+57.06
- naive_local_vs_full_retrain_edit_rmse: Δ=+0.6731 ± 0.0541  t=+39.32
- naive_local_vs_full_retrain_d1_slope_change: Δ=+0.6683 ± 0.0633  t=+33.39
- naive_local_vs_full_retrain_far_slope_change: Δ=+0.0117 ± 0.0017  t=+21.44
- naive_local_vs_full_retrain_outside_slope_change: Δ=+0.0392 ± 0.0047  t=+26.62
- naive_local_vs_full_retrain_boundary_jump: Δ=-1.7218 ± 0.0431  t=-126.47
- local_edit_r3_vs_full_retrain_edit_rmse: Δ=+0.6731 ± 0.0541  t=+39.32
- local_edit_r3_vs_full_retrain_d1_slope_change: Δ=-0.5318 ± 0.0399  t=-42.18
- local_edit_r3_vs_full_retrain_far_slope_change: Δ=+0.0117 ± 0.0017  t=+21.44
- local_edit_r3_vs_full_retrain_outside_slope_change: Δ=-0.0059 ± 0.0029  t=-6.34
- local_edit_r3_vs_full_retrain_boundary_jump: Δ=-0.4693 ± 0.0479  t=-30.95
- local_edit_r3_vs_naive_local_edit_rmse: Δ=+0.0000 ± 0.0000  t=+0.00
- local_edit_r3_vs_naive_local_d1_slope_change: Δ=-1.2001 ± 0.0603  t=-62.91
- local_edit_r3_vs_naive_local_far_slope_change: Δ=+0.0000 ± 0.0000  t=+0.00
- local_edit_r3_vs_naive_local_outside_slope_change: Δ=-0.0451 ± 0.0028  t=-50.45
- local_edit_r3_vs_naive_local_boundary_jump: Δ=+1.2525 ± 0.0639  t=+61.96
- local_edit_r3_vs_local_edit_edit_rmse: Δ=-0.0000 ± 0.0000  t=+0.00
- local_edit_r3_vs_local_edit_d1_slope_change: Δ=+0.0531 ± 0.0101  t=+16.68
- local_edit_r3_vs_local_edit_far_slope_change: Δ=+0.0219 ± 0.0026  t=+26.93
- local_edit_r3_vs_local_edit_outside_slope_change: Δ=+0.0284 ± 0.0036  t=+24.81
- local_edit_r3_vs_local_edit_boundary_jump: Δ=-0.0513 ± 0.0100  t=-16.30

## Shared linear model

- full retrain global slope: 1.077 ± 0.011 -> 0.963 ± 0.020
- full retrain far slope change: 0.114 ± 0.021
- full retrain region edit RMSE vs new slope -1: 1.963 ± 0.020
- naive local region edit RMSE: 0.025 ± 0.019
- naive local far slope change: 0 by construction

## Diagnostics

- pre-edit slope RMSE vs true smooth field: 0.066 ± 0.003
- local-edit constraint residual: 3.66e-15
- null edit max coefficient change: 0.00e+00

