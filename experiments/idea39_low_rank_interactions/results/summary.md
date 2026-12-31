seeds: 8
window purity: 0.995 ± 0.001

## vary_sign
test MSE
  local_main    2.1060 ± 0.4364
  local_pair    2.3714 ± 0.3637
  local_fm      2.1457 ± 0.4674
  global_main   1.6054 ± 0.2722
  global_pair   2.1353 ± 0.2495
  global_fm     1.7967 ± 0.2668
  shared_lr     2.0489 ± 0.4730
recovery
  local_pair    pearson 0.441 ± 0.020  sign 0.849 ± 0.036  rmse 0.102 ± 0.002  mean|g| 0.065 ± 0.002  true|g| 0.046
  local_fm      pearson 0.392 ± 0.044  sign 0.751 ± 0.022  rmse 0.106 ± 0.008  mean|g| 0.056 ± 0.008  true|g| 0.046
  global_pair   pearson 0.001 ± 0.005  sign 0.502 ± 0.006  rmse 0.126 ± 0.004  mean|g| 0.053 ± 0.005  true|g| 0.046
  global_fm     pearson 0.001 ± 0.004  sign 0.500 ± 0.001  rmse 0.115 ± 0.004  mean|g| 0.026 ± 0.004  true|g| 0.046
  shared_lr     pearson 0.123 ± 0.133  sign 0.572 ± 0.099  rmse 0.108 ± 0.007  mean|g| 0.021 ± 0.003  true|g| 0.046
contrasts (positive: local_fm has lower test MSE)
  local_main_minus_local_fm: -0.0397 ± 0.1801  t=-0.62
  global_fm_minus_local_fm: -0.3490 ± 0.3703  t=-2.67
  global_pair_minus_local_fm: -0.0104 ± 0.3386  t=-0.09
  local_pair_minus_local_fm: 0.2256 ± 0.2522  t=2.53
  shared_lr_minus_local_fm: -0.0968 ± 0.1227  t=-2.23

## module_switch
test MSE
  local_main    2.1934 ± 0.2686
  local_pair    2.4546 ± 0.3124
  local_fm      1.1599 ± 0.1185
  global_main   1.7018 ± 0.1646
  global_pair   1.2263 ± 0.1785
  global_fm     1.0296 ± 0.1226
  shared_lr     0.9962 ± 0.2215
recovery
  local_pair    pearson 0.431 ± 0.021  sign 0.903 ± 0.026  rmse 0.104 ± 0.004  mean|g| 0.065 ± 0.004  true|g| 0.030
  local_fm      pearson 0.768 ± 0.022  sign 0.982 ± 0.011  rmse 0.068 ± 0.003  mean|g| 0.045 ± 0.003  true|g| 0.030
  global_pair   pearson 0.585 ± 0.019  sign 1.000 ± 0.000  rmse 0.091 ± 0.005  mean|g| 0.061 ± 0.006  true|g| 0.030
  global_fm     pearson 0.660 ± 0.010  sign 1.000 ± 0.000  rmse 0.081 ± 0.003  mean|g| 0.044 ± 0.005  true|g| 0.030
  shared_lr     pearson 0.804 ± 0.083  sign 1.000 ± 0.000  rmse 0.062 ± 0.012  mean|g| 0.045 ± 0.004  true|g| 0.030
contrasts (positive: local_fm has lower test MSE)
  local_main_minus_local_fm: 1.0335 ± 0.3261  t=8.96
  global_fm_minus_local_fm: -0.1303 ± 0.2258  t=-1.63
  global_pair_minus_local_fm: 0.0665 ± 0.2723  t=0.69
  local_pair_minus_local_fm: 1.2948 ± 0.2543  t=14.40
  shared_lr_minus_local_fm: -0.1637 ± 0.2474  t=-1.87

## constant
test MSE
  local_main    2.1929 ± 0.1464
  local_pair    2.4636 ± 0.3416
  local_fm      1.8203 ± 0.2577
  global_main   1.6432 ± 0.0946
  global_pair   0.4026 ± 0.0280
  global_fm     0.5805 ± 0.1196
  shared_lr     0.6122 ± 0.1905
recovery
  local_pair    pearson 0.441 ± 0.024  sign 0.849 ± 0.031  rmse 0.103 ± 0.005  mean|g| 0.067 ± 0.006  true|g| 0.044
  local_fm      pearson 0.510 ± 0.049  sign 0.816 ± 0.046  rmse 0.094 ± 0.006  mean|g| 0.052 ± 0.003  true|g| 0.044
  global_pair   pearson 0.971 ± 0.004  sign 1.000 ± 0.000  rmse 0.026 ± 0.001  mean|g| 0.058 ± 0.006  true|g| 0.044
  global_fm     pearson 0.906 ± 0.055  sign 0.846 ± 0.078  rmse 0.043 ± 0.012  mean|g| 0.042 ± 0.004  true|g| 0.044
  shared_lr     pearson 0.932 ± 0.056  sign 1.000 ± 0.000  rmse 0.037 ± 0.013  mean|g| 0.052 ± 0.011  true|g| 0.044
contrasts (positive: local_fm has lower test MSE)
  local_main_minus_local_fm: 0.3726 ± 0.2895  t=3.64
  global_fm_minus_local_fm: -1.2398 ± 0.2583  t=-13.58
  global_pair_minus_local_fm: -1.4177 ± 0.2797  t=-14.34
  local_pair_minus_local_fm: 0.6433 ± 0.3264  t=5.57
  shared_lr_minus_local_fm: -1.2081 ± 0.3676  t=-9.29

## high_rank
test MSE
  local_main    2.3495 ± 0.2043
  local_pair    2.3439 ± 0.2196
  local_fm      2.2477 ± 0.1629
  global_main   1.7614 ± 0.1450
  global_pair   0.4137 ± 0.0563
  global_fm     1.0440 ± 0.1484
  shared_lr     1.5619 ± 0.1266
recovery
  local_pair    pearson 0.430 ± 0.018  sign 0.974 ± 0.009  rmse 0.100 ± 0.003  mean|g| 0.065 ± 0.003  true|g| 0.023
  local_fm      pearson 0.328 ± 0.015  sign 0.867 ± 0.015  rmse 0.105 ± 0.004  mean|g| 0.052 ± 0.002  true|g| 0.023
  global_pair   pearson 0.966 ± 0.003  sign 1.000 ± 0.000  rmse 0.027 ± 0.001  mean|g| 0.042 ± 0.002  true|g| 0.023
  global_fm     pearson 0.685 ± 0.020  sign 0.938 ± 0.124  rmse 0.075 ± 0.003  mean|g| 0.025 ± 0.003  true|g| 0.023
  shared_lr     pearson 0.597 ± 0.007  sign 0.997 ± 0.005  rmse 0.083 ± 0.004  mean|g| 0.018 ± 0.003  true|g| 0.023
contrasts (positive: local_fm has lower test MSE)
  local_main_minus_local_fm: 0.1018 ± 0.3218  t=0.89
  global_fm_minus_local_fm: -1.2037 ± 0.2727  t=-12.49
  global_pair_minus_local_fm: -1.8340 ± 0.1554  t=-33.38
  local_pair_minus_local_fm: 0.0962 ± 0.1938  t=1.40
  shared_lr_minus_local_fm: -0.6858 ± 0.2111  t=-9.19

## null
test MSE
  local_main    0.4444 ± 0.0572
  local_pair    1.5408 ± 0.2275
  local_fm      0.6356 ± 0.0921
  global_main   0.3282 ± 0.0337
  global_pair   0.4265 ± 0.0655
  global_fm     0.3478 ± 0.0465
  shared_lr     0.4675 ± 0.0673
recovery
  local_pair    pearson nan ± nan  sign nan ± nan  rmse 0.062 ± 0.003  mean|g| 0.049 ± 0.002  true|g| 0.000
  local_fm      pearson nan ± nan  sign nan ± nan  rmse 0.026 ± 0.007  mean|g| 0.019 ± 0.005  true|g| 0.000
  global_pair   pearson nan ± nan  sign nan ± nan  rmse 0.027 ± 0.001  mean|g| 0.022 ± 0.001  true|g| 0.000
  global_fm     pearson nan ± nan  sign nan ± nan  rmse 0.014 ± 0.002  mean|g| 0.010 ± 0.002  true|g| 0.000
  shared_lr     pearson nan ± nan  sign nan ± nan  rmse 0.016 ± 0.002  mean|g| 0.011 ± 0.001  true|g| 0.000
contrasts (positive: local_fm has lower test MSE)
  local_main_minus_local_fm: -0.1912 ± 0.0632  t=-8.56
  global_fm_minus_local_fm: -0.2879 ± 0.0613  t=-13.29
  global_pair_minus_local_fm: -0.2091 ± 0.0737  t=-8.02
  local_pair_minus_local_fm: 0.9051 ± 0.1630  t=15.71
  shared_lr_minus_local_fm: -0.1681 ± 0.0556  t=-8.55

seconds: 475.2
