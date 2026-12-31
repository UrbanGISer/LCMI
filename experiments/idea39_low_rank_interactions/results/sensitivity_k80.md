seeds: 4
window purity: 0.888 ± 0.003

## vary_sign
test MSE
  local_main    1.9827 ± 0.5144
  local_pair    2.2426 ± 0.1626
  local_fm      2.0748 ± 0.4699
  global_main   1.5889 ± 0.2572
  global_pair   2.1708 ± 0.2322
  global_fm     1.7878 ± 0.2524
  shared_lr     1.9209 ± 0.5309
recovery
  local_pair    pearson 0.455 ± 0.012  sign 0.849 ± 0.030  rmse 0.107 ± 0.003  mean|g| 0.076 ± 0.004  true|g| 0.045
  local_fm      pearson 0.439 ± 0.068  sign 0.763 ± 0.028  rmse 0.109 ± 0.019  mean|g| 0.063 ± 0.013  true|g| 0.045
  global_pair   pearson -0.000 ± 0.000  sign 0.500 ± 0.000  rmse 0.126 ± 0.004  mean|g| 0.052 ± 0.007  true|g| 0.045
  global_fm     pearson -0.000 ± 0.000  sign 0.500 ± 0.000  rmse 0.114 ± 0.004  mean|g| 0.025 ± 0.003  true|g| 0.045
  shared_lr     pearson 0.092 ± 0.109  sign 0.539 ± 0.055  rmse 0.108 ± 0.005  mean|g| 0.021 ± 0.003  true|g| 0.045
contrasts (positive: local_fm has lower test MSE)
  local_main_minus_local_fm: -0.0921 ± 0.6857  t=-0.27
  global_fm_minus_local_fm: -0.2870 ± 0.3937  t=-1.46
  global_pair_minus_local_fm: 0.0960 ± 0.4988  t=0.38
  local_pair_minus_local_fm: 0.1678 ± 0.5526  t=0.61
  shared_lr_minus_local_fm: -0.1539 ± 0.6525  t=-0.47

## constant
test MSE
  local_main    2.0246 ± 0.3107
  local_pair    2.1604 ± 0.0940
  local_fm      1.5611 ± 0.2944
  global_main   1.6176 ± 0.2891
  global_pair   0.4291 ± 0.0556
  global_fm     0.5765 ± 0.1077
  shared_lr     0.5363 ± 0.0957
recovery
  local_pair    pearson 0.543 ± 0.037  sign 0.919 ± 0.036  rmse 0.097 ± 0.005  mean|g| 0.076 ± 0.008  true|g| 0.045
  local_fm      pearson 0.661 ± 0.080  sign 0.842 ± 0.084  rmse 0.079 ± 0.010  mean|g| 0.053 ± 0.006  true|g| 0.045
  global_pair   pearson 0.970 ± 0.004  sign 1.000 ± 0.000  rmse 0.026 ± 0.001  mean|g| 0.058 ± 0.006  true|g| 0.045
  global_fm     pearson 0.904 ± 0.036  sign 0.799 ± 0.099  rmse 0.045 ± 0.009  mean|g| 0.041 ± 0.005  true|g| 0.045
  shared_lr     pearson 0.957 ± 0.030  sign 0.969 ± 0.063  rmse 0.029 ± 0.009  mean|g| 0.051 ± 0.012  true|g| 0.045
contrasts (positive: local_fm has lower test MSE)
  local_main_minus_local_fm: 0.4635 ± 0.5167  t=1.79
  global_fm_minus_local_fm: -0.9846 ± 0.2061  t=-9.55
  global_pair_minus_local_fm: -1.1321 ± 0.3176  t=-7.13
  local_pair_minus_local_fm: 0.5992 ± 0.3777  t=3.17
  shared_lr_minus_local_fm: -1.0249 ± 0.3564  t=-5.75

seconds: 138.6
