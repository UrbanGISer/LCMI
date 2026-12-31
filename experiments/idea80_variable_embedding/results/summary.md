seeds=8 sources=6 seconds=5.9

## aligned
driver |global corr| 0.955  local |corr| 0.951  score~local corr 0.998  readout=screen 1.000  subset 1.00  rel subset 1.00  partial subset 1.00  rank readout=screen 1.000
MSE
  mse_mean                         2.067 ± 0.241
  mse_raw_transfer                 2.426 ± 0.662
  mse_target_ridge                 0.202 ± 0.016
  mse_target_local_head            0.387 ± 0.067
  mse_target_local_head_rank       0.637 ± 0.080
  mse_marginal_embed               1.949 ± 1.078
  mse_global_joint_embed           0.229 ± 0.014
  mse_local_embed_transfer         0.229 ± 0.014
  mse_local_embed_transfer_rank    0.390 ± 0.029
  mse_local_embed_subset           0.229 ± 0.014
  mse_relevant_embed_subset        0.229 ± 0.014
  mse_target_partial_subset        0.229 ± 0.014
  mse_target_top2_partial          0.255 ± 0.027
  mse_screen_local_corr            0.229 ± 0.014
  mse_screen_local_partial         0.229 ± 0.014
  mse_screen_rank_corr             0.390 ± 0.029
  mse_oracle_local                 0.229 ± 0.014
  mse_oracle_relevant              0.229 ± 0.014
  mse_shuffled_local_embed         2.633 ± 0.348
driver hit
  hit_marginal                     0.250 ± 0.463
  hit_global_joint                 1.000 ± 0.000
  hit_local_embed                  1.000 ± 0.000
  hit_local_embed_rank             1.000 ± 0.000
  hit_screen_local_corr            1.000 ± 0.000
  hit_screen_local_partial         1.000 ± 0.000
  hit_screen_global_corr           1.000 ± 0.000
  hit_screen_rank_corr             1.000 ± 0.000
  hit_shuffled_local               0.125 ± 0.354
paired
  local_embed_minus_local_head         diff -0.158  t -7.39
  local_embed_minus_screen             diff +0.000  t +0.00
  local_embed_minus_ridge              diff +0.028  t +9.18
  local_head_minus_ridge               diff +0.186  t +9.22
  rank_embed_minus_rank_head           diff -0.247  t -8.14
  raw_transfer_minus_ridge             diff +2.224  t +9.57
  marginal_minus_local_head            diff +1.561  t +4.15
  global_embed_minus_local_head        diff -0.158  t -7.39
  partial_screen_minus_local_head      diff -0.158  t -7.39
  subset_minus_local_head              diff -0.158  t -7.39
  relevant_subset_minus_local_head     diff -0.158  t -7.39
  relevant_subset_minus_partial_subset diff +0.000  t +0.00
  relevant_subset_minus_top2_partial   diff -0.026  t -4.47
  rank_embed_minus_rank_screen         diff +0.000  t +0.00

## flip
driver |global corr| 0.079  local |corr| 0.946  score~local corr 0.997  readout=screen 1.000  subset 1.00  rel subset 1.00  partial subset 1.00  rank readout=screen 1.000
MSE
  mse_mean                         2.181 ± 0.211
  mse_raw_transfer                 2.186 ± 0.200
  mse_target_ridge                 2.238 ± 0.174
  mse_target_local_head            0.461 ± 0.138
  mse_target_local_head_rank       0.658 ± 0.117
  mse_marginal_embed               2.296 ± 0.865
  mse_global_joint_embed           2.268 ± 0.811
  mse_local_embed_transfer         0.268 ± 0.041
  mse_local_embed_transfer_rank    0.420 ± 0.057
  mse_local_embed_subset           0.268 ± 0.041
  mse_relevant_embed_subset        0.268 ± 0.041
  mse_target_partial_subset        0.268 ± 0.041
  mse_target_top2_partial          0.302 ± 0.055
  mse_screen_local_corr            0.268 ± 0.041
  mse_screen_local_partial         0.268 ± 0.041
  mse_screen_rank_corr             0.420 ± 0.057
  mse_oracle_local                 0.268 ± 0.041
  mse_oracle_relevant              0.268 ± 0.041
  mse_shuffled_local_embed         2.757 ± 0.257
driver hit
  hit_marginal                     0.125 ± 0.354
  hit_global_joint                 0.125 ± 0.354
  hit_local_embed                  1.000 ± 0.000
  hit_local_embed_rank             1.000 ± 0.000
  hit_screen_local_corr            1.000 ± 0.000
  hit_screen_local_partial         1.000 ± 0.000
  hit_screen_global_corr           0.500 ± 0.535
  hit_screen_rank_corr             1.000 ± 0.000
  hit_shuffled_local               0.125 ± 0.354
paired
  local_embed_minus_local_head         diff -0.193  t -5.07
  local_embed_minus_screen             diff +0.000  t +0.00
  local_embed_minus_ridge              diff -1.970  t -37.97
  local_head_minus_ridge               diff -1.777  t -39.62
  rank_embed_minus_rank_head           diff -0.238  t -8.52
  raw_transfer_minus_ridge             diff -0.052  t -3.37
  marginal_minus_local_head            diff +1.835  t +6.46
  global_embed_minus_local_head        diff +1.807  t +6.57
  partial_screen_minus_local_head      diff -0.193  t -5.07
  subset_minus_local_head              diff -0.193  t -5.07
  relevant_subset_minus_local_head     diff -0.193  t -5.07
  relevant_subset_minus_partial_subset diff +0.000  t +0.00
  relevant_subset_minus_top2_partial   diff -0.034  t -5.29
  rank_embed_minus_rank_screen         diff +0.000  t +0.00

## confounded
driver |global corr| 0.347  local |corr| 0.559  score~local corr 0.074  readout=screen 0.000  subset 1.00  rel subset 2.00  partial subset 3.00  rank readout=screen 0.000
MSE
  mse_mean                         5.436 ± 0.529
  mse_raw_transfer                 8.017 ± 4.645
  mse_target_ridge                 2.138 ± 0.103
  mse_target_local_head            0.397 ± 0.076
  mse_target_local_head_rank       0.982 ± 0.263
  mse_marginal_embed               3.235 ± 1.782
  mse_global_joint_embed           3.526 ± 1.611
  mse_local_embed_transfer         3.376 ± 0.224
  mse_local_embed_transfer_rank    3.570 ± 0.274
  mse_local_embed_subset           3.376 ± 0.224
  mse_relevant_embed_subset        0.279 ± 0.042
  mse_target_partial_subset        0.310 ± 0.041
  mse_target_top2_partial          0.279 ± 0.042
  mse_screen_local_corr            2.032 ± 0.076
  mse_screen_local_partial         3.019 ± 0.608
  mse_screen_rank_corr             2.354 ± 0.193
  mse_oracle_local                 3.376 ± 0.224
  mse_oracle_relevant              0.279 ± 0.042
  mse_shuffled_local_embed         6.913 ± 0.815
driver hit
  hit_marginal                     0.375 ± 0.518
  hit_global_joint                 0.625 ± 0.518
  hit_local_embed                  1.000 ± 0.000
  hit_local_embed_rank             1.000 ± 0.000
  hit_screen_local_corr            0.000 ± 0.000
  hit_screen_local_partial         0.750 ± 0.463
  hit_screen_global_corr           0.000 ± 0.000
  hit_screen_rank_corr             0.000 ± 0.000
  hit_shuffled_local               0.250 ± 0.463
paired
  local_embed_minus_local_head         diff +2.979  t +39.33
  local_embed_minus_screen             diff +1.343  t +17.92
  local_embed_minus_ridge              diff +1.238  t +21.31
  local_head_minus_ridge               diff -1.741  t -47.79
  rank_embed_minus_rank_head           diff +2.588  t +21.01
  raw_transfer_minus_ridge             diff +5.879  t +3.59
  marginal_minus_local_head            diff +2.838  t +4.51
  global_embed_minus_local_head        diff +3.129  t +5.53
  partial_screen_minus_local_head      diff +2.622  t +12.00
  subset_minus_local_head              diff +2.979  t +39.33
  relevant_subset_minus_local_head     diff -0.117  t -3.77
  relevant_subset_minus_partial_subset diff -0.031  t -6.52
  relevant_subset_minus_top2_partial   diff -0.000  t +0.00
  rank_embed_minus_rank_screen         diff +1.216  t +12.90

## nonlinear
driver |global corr| 0.147  local |corr| 0.842  score~local corr 0.994  readout=screen 1.000  subset 1.00  rel subset 1.00  partial subset 1.00  rank readout=screen 1.000
MSE
  mse_mean                         2.143 ± 0.113
  mse_raw_transfer                 2.167 ± 0.148
  mse_target_ridge                 2.193 ± 0.198
  mse_target_local_head            5.972 ± 3.870
  mse_target_local_head_rank       0.634 ± 0.093
  mse_marginal_embed               3.110 ± 0.854
  mse_global_joint_embed           3.163 ± 1.389
  mse_local_embed_transfer         4.342 ± 5.427
  mse_local_embed_transfer_rank    0.403 ± 0.029
  mse_local_embed_subset           4.342 ± 5.427
  mse_relevant_embed_subset        4.342 ± 5.427
  mse_target_partial_subset        4.342 ± 5.427
  mse_target_top2_partial          4.483 ± 4.211
  mse_screen_local_corr            4.342 ± 5.427
  mse_screen_local_partial         4.342 ± 5.427
  mse_screen_rank_corr             0.403 ± 0.029
  mse_oracle_local                 4.342 ± 5.427
  mse_oracle_relevant              4.342 ± 5.427
  mse_shuffled_local_embed         3.703 ± 0.569
driver hit
  hit_marginal                     0.125 ± 0.354
  hit_global_joint                 0.250 ± 0.463
  hit_local_embed                  1.000 ± 0.000
  hit_local_embed_rank             1.000 ± 0.000
  hit_screen_local_corr            1.000 ± 0.000
  hit_screen_local_partial         1.000 ± 0.000
  hit_screen_global_corr           0.750 ± 0.463
  hit_screen_rank_corr             1.000 ± 0.000
  hit_shuffled_local               0.125 ± 0.354
paired
  local_embed_minus_local_head         diff -1.630  t -1.50
  local_embed_minus_screen             diff +0.000  t +0.00
  local_embed_minus_ridge              diff +2.149  t +1.10
  local_head_minus_ridge               diff +3.779  t +2.67
  rank_embed_minus_rank_head           diff -0.231  t -7.49
  raw_transfer_minus_ridge             diff -0.026  t -0.61
  marginal_minus_local_head            diff -2.861  t -2.05
  global_embed_minus_local_head        diff -2.809  t -1.95
  partial_screen_minus_local_head      diff -1.630  t -1.50
  subset_minus_local_head              diff -1.630  t -1.50
  relevant_subset_minus_local_head     diff -1.630  t -1.50
  relevant_subset_minus_partial_subset diff +0.000  t +0.00
  relevant_subset_minus_top2_partial   diff -0.141  t -0.15
  rank_embed_minus_rank_screen         diff +0.000  t +0.00

## flip_scarce
driver |global corr| 0.098  local |corr| 0.928  score~local corr 0.988  readout=screen 1.000  subset 1.00  rel subset 1.00  partial subset 1.00  rank readout=screen 1.000
MSE
  mse_mean                         2.119 ± 0.184
  mse_raw_transfer                 2.129 ± 0.189
  mse_target_ridge                 2.297 ± 0.268
  mse_target_local_head            2.304 ± 0.595
  mse_target_local_head_rank       2.289 ± 0.366
  mse_marginal_embed               3.732 ± 1.476
  mse_global_joint_embed           3.168 ± 1.818
  mse_local_embed_transfer         0.440 ± 0.092
  mse_local_embed_transfer_rank    0.664 ± 0.150
  mse_local_embed_subset           0.440 ± 0.092
  mse_relevant_embed_subset        0.440 ± 0.092
  mse_target_partial_subset        0.440 ± 0.092
  mse_target_top2_partial          0.877 ± 0.185
  mse_screen_local_corr            0.440 ± 0.092
  mse_screen_local_partial         0.440 ± 0.092
  mse_screen_rank_corr             0.664 ± 0.150
  mse_oracle_local                 0.440 ± 0.092
  mse_oracle_relevant              0.440 ± 0.092
  mse_shuffled_local_embed         4.360 ± 0.995
driver hit
  hit_marginal                     0.125 ± 0.354
  hit_global_joint                 0.250 ± 0.463
  hit_local_embed                  1.000 ± 0.000
  hit_local_embed_rank             1.000 ± 0.000
  hit_screen_local_corr            1.000 ± 0.000
  hit_screen_local_partial         1.000 ± 0.000
  hit_screen_global_corr           0.250 ± 0.463
  hit_screen_rank_corr             1.000 ± 0.000
  hit_shuffled_local               0.125 ± 0.354
paired
  local_embed_minus_local_head         diff -1.864  t -8.57
  local_embed_minus_screen             diff +0.000  t +0.00
  local_embed_minus_ridge              diff -1.857  t -19.07
  local_head_minus_ridge               diff +0.007  t +0.04
  rank_embed_minus_rank_head           diff -1.625  t -10.53
  raw_transfer_minus_ridge             diff -0.169  t -2.41
  marginal_minus_local_head            diff +1.428  t +3.43
  global_embed_minus_local_head        diff +0.863  t +1.33
  partial_screen_minus_local_head      diff -1.864  t -8.57
  subset_minus_local_head              diff -1.864  t -8.57
  relevant_subset_minus_local_head     diff -1.864  t -8.57
  relevant_subset_minus_partial_subset diff +0.000  t +0.00
  relevant_subset_minus_top2_partial   diff -0.437  t -7.38
  rank_embed_minus_rank_screen         diff +0.000  t +0.00

## confounded_scarce
driver |global corr| 0.402  local |corr| 0.641  score~local corr -0.430  readout=screen 0.000  subset 1.12  rel subset 1.00  partial subset 3.50  rank readout=screen 0.000
MSE
  mse_mean                         5.780 ± 0.701
  mse_raw_transfer                 8.264 ± 2.988
  mse_target_ridge                 2.387 ± 0.221
  mse_target_local_head            3.551 ± 1.633
  mse_target_local_head_rank       3.433 ± 0.951
  mse_marginal_embed               7.179 ± 3.125
  mse_global_joint_embed           7.015 ± 2.592
  mse_local_embed_transfer         13.048 ± 15.035
  mse_local_embed_transfer_rank    6.643 ± 2.801
  mse_local_embed_subset           13.552 ± 14.795
  mse_relevant_embed_subset        6.439 ± 2.614
  mse_target_partial_subset        1.657 ± 0.692
  mse_target_top2_partial          2.395 ± 2.557
  mse_screen_local_corr            4.001 ± 1.691
  mse_screen_local_partial         6.312 ± 3.540
  mse_screen_rank_corr             4.197 ± 1.360
  mse_oracle_local                 6.693 ± 3.032
  mse_oracle_relevant              1.065 ± 0.648
  mse_shuffled_local_embed         12.003 ± 1.693
driver hit
  hit_marginal                     0.125 ± 0.354
  hit_global_joint                 0.500 ± 0.535
  hit_local_embed                  0.750 ± 0.463
  hit_local_embed_rank             0.875 ± 0.354
  hit_screen_local_corr            0.000 ± 0.000
  hit_screen_local_partial         0.625 ± 0.518
  hit_screen_global_corr           0.000 ± 0.000
  hit_screen_rank_corr             0.000 ± 0.000
  hit_shuffled_local               0.375 ± 0.518
paired
  local_embed_minus_local_head         diff +9.497  t +1.91
  local_embed_minus_screen             diff +9.048  t +1.64
  local_embed_minus_ridge              diff +10.661  t +2.01
  local_head_minus_ridge               diff +1.164  t +2.09
  rank_embed_minus_rank_head           diff +3.209  t +3.01
  raw_transfer_minus_ridge             diff +5.877  t +5.43
  marginal_minus_local_head            diff +3.627  t +4.59
  global_embed_minus_local_head        diff +3.463  t +4.35
  partial_screen_minus_local_head      diff +2.760  t +2.07
  subset_minus_local_head              diff +10.001  t +2.04
  relevant_subset_minus_local_head     diff +2.888  t +2.68
  relevant_subset_minus_partial_subset diff +4.782  t +5.25
  relevant_subset_minus_top2_partial   diff +4.044  t +2.75
  rank_embed_minus_rank_screen         diff +2.446  t +1.96
