# Idea 77 experiment summary

seeds=8, meta graphs=24, nodes=576, elapsed=206.7s
best fixed spec on meta-training graphs: `quad|k=24|lam=0.05`

## Pooled slope RMSE

| method | slope RMSE | sign accuracy | pred MSE |
|---|---:|---:|---:|
| fixed | 0.605 ± 0.267 | 0.942 ± 0.043 | 1.594 ± 1.666 |
| pred | 0.277 ± 0.116 | 0.984 ± 0.034 | 0.655 ± 0.168 |
| plugin | 0.987 ± 0.500 | 0.733 ± 0.169 | 1.840 ± 1.079 |
| meta | 0.275 ± 0.117 | 0.983 ± 0.038 | 0.674 ± 0.179 |
| best_fixed | 0.295 ± 0.079 | 0.983 ± 0.035 | 0.726 ± 0.167 |
| oracle | 0.270 ± 0.118 | 0.985 ± 0.033 | 0.682 ± 0.181 |

meta − fixed = -0.330 (t=-14.36); meta − pred = -0.002 (t=-0.95); meta − best_fixed = -0.021 (t=-2.94)

## aligned

| method | slope RMSE | sign accuracy | pred MSE |
|---|---:|---:|---:|
| fixed | 0.110 ± 0.010 | 1.000 ± 0.000 | 0.520 ± 0.047 |
| pred | 0.055 ± 0.020 | 1.000 ± 0.000 | 0.495 ± 0.036 |
| plugin | 0.048 ± 0.011 | 1.000 ± 0.000 | 0.484 ± 0.043 |
| meta | 0.048 ± 0.011 | 1.000 ± 0.000 | 0.485 ± 0.044 |
| meta_shift | 0.048 ± 0.011 | 1.000 ± 0.000 | 0.485 ± 0.044 |
| best_fixed | 0.174 ± 0.011 | 1.000 ± 0.000 | 0.621 ± 0.064 |
| oracle | 0.043 ± 0.008 | 1.000 ± 0.000 | 0.509 ± 0.066 |

meta − fixed = -0.062 (t=-23.34); meta − pred = -0.007 (t=-1.92); pred − fixed = -0.055 (t=-10.89)

pred choices: quad|k=96|lam=2, quad|k=96|lam=0.05, linear|k=192|lam=2, quad|k=192|lam=0.05, linear|k=192|lam=0.05, linear|k=192|lam=0.05, quad|k=96|lam=2, linear|k=192|lam=2

meta choices: linear|k=192|lam=0.05, linear|k=192|lam=0.05, quad|k=192|lam=0.05, linear|k=192|lam=0.05, quad|k=192|lam=0.05, linear|k=192|lam=0.05, linear|k=192|lam=0.05, linear|k=192|lam=0.05

## flip

| method | slope RMSE | sign accuracy | pred MSE |
|---|---:|---:|---:|
| fixed | 0.794 ± 0.026 | 0.966 ± 0.013 | 1.177 ± 0.178 |
| pred | 0.328 ± 0.035 | 0.999 ± 0.002 | 0.704 ± 0.093 |
| plugin | 1.289 ± 0.011 | 0.723 ± 0.018 | 2.280 ± 0.248 |
| meta | 0.329 ± 0.033 | 0.999 ± 0.002 | 0.723 ± 0.100 |
| meta_shift | 0.333 ± 0.034 | 0.999 ± 0.002 | 0.759 ± 0.130 |
| best_fixed | 0.329 ± 0.033 | 0.999 ± 0.002 | 0.786 ± 0.107 |
| oracle | 0.326 ± 0.035 | 0.999 ± 0.002 | 0.755 ± 0.057 |

meta − fixed = -0.466 (t=-49.31); meta − pred = +0.001 (t=1.09); pred − fixed = -0.466 (t=-47.03)

pred choices: linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05

meta choices: linear|k=24|lam=0.05, quad|k=24|lam=0.05, linear|k=24|lam=0.05, quad|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05

## confound_weak

| method | slope RMSE | sign accuracy | pred MSE |
|---|---:|---:|---:|
| fixed | 0.755 ± 0.039 | 0.949 ± 0.026 | 1.177 ± 0.100 |
| pred | 0.346 ± 0.045 | 0.999 ± 0.003 | 0.695 ± 0.072 |
| plugin | 1.296 ± 0.067 | 0.548 ± 0.095 | 2.299 ± 0.261 |
| meta | 0.347 ± 0.043 | 0.999 ± 0.003 | 0.713 ± 0.049 |
| meta_shift | 0.348 ± 0.043 | 0.998 ± 0.004 | 0.763 ± 0.075 |
| best_fixed | 0.350 ± 0.044 | 0.998 ± 0.004 | 0.780 ± 0.086 |
| oracle | 0.343 ± 0.044 | 0.999 ± 0.003 | 0.733 ± 0.087 |

meta − fixed = -0.408 (t=-55.36); meta − pred = +0.001 (t=0.40); pred − fixed = -0.409 (t=-60.38)

pred choices: linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05

meta choices: linear|k=24|lam=0.05, quad|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, quad|k=24|lam=0.05

## confound_strong

| method | slope RMSE | sign accuracy | pred MSE |
|---|---:|---:|---:|
| fixed | 0.759 ± 0.050 | 0.940 ± 0.035 | 1.039 ± 0.172 |
| pred | 0.350 ± 0.047 | 0.995 ± 0.007 | 0.617 ± 0.075 |
| plugin | 1.420 ± 0.255 | 0.597 ± 0.113 | 2.819 ± 1.181 |
| meta | 0.352 ± 0.047 | 0.995 ± 0.007 | 0.632 ± 0.089 |
| meta_shift | 0.352 ± 0.047 | 0.995 ± 0.007 | 0.658 ± 0.094 |
| best_fixed | 0.351 ± 0.045 | 0.995 ± 0.007 | 0.683 ± 0.062 |
| oracle | 0.347 ± 0.046 | 0.995 ± 0.007 | 0.640 ± 0.087 |

meta − fixed = -0.407 (t=-30.29); meta − pred = +0.001 (t=1.50); pred − fixed = -0.409 (t=-29.45)

pred choices: quad|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05

meta choices: quad|k=24|lam=0.05, linear|k=24|lam=0.05, quad|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, quad|k=24|lam=0.05, linear|k=24|lam=0.05

## quad

| method | slope RMSE | sign accuracy | pred MSE |
|---|---:|---:|---:|
| fixed | 0.811 ± 0.041 | 0.905 ± 0.024 | 4.980 ± 1.555 |
| pred | 0.358 ± 0.047 | 0.996 ± 0.006 | 0.827 ± 0.304 |
| plugin | 1.205 ± 0.027 | 0.666 ± 0.061 | 2.232 ± 1.217 |
| meta | 0.350 ± 0.037 | 0.996 ± 0.006 | 0.839 ± 0.334 |
| meta_shift | 0.350 ± 0.037 | 0.996 ± 0.006 | 0.839 ± 0.334 |
| best_fixed | 0.350 ± 0.037 | 0.996 ± 0.006 | 0.839 ± 0.334 |
| oracle | 0.350 ± 0.037 | 0.996 ± 0.006 | 0.839 ± 0.334 |

meta − fixed = -0.461 (t=-27.00); meta − pred = -0.008 (t=-1.00); pred − fixed = -0.454 (t=-22.91)

pred choices: quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=2

meta choices: quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05, quad|k=24|lam=0.05

## smooth

| method | slope RMSE | sign accuracy | pred MSE |
|---|---:|---:|---:|
| fixed | 0.399 ± 0.017 | 0.893 ± 0.033 | 0.672 ± 0.046 |
| pred | 0.222 ± 0.023 | 0.913 ± 0.028 | 0.589 ± 0.044 |
| plugin | 0.664 ± 0.024 | 0.861 ± 0.035 | 0.923 ± 0.088 |
| meta | 0.223 ± 0.027 | 0.911 ± 0.048 | 0.651 ± 0.055 |
| meta_shift | 0.237 ± 0.025 | 0.907 ± 0.050 | 0.746 ± 0.091 |
| best_fixed | 0.219 ± 0.013 | 0.909 ± 0.029 | 0.648 ± 0.067 |
| oracle | 0.213 ± 0.015 | 0.918 ± 0.033 | 0.620 ± 0.082 |

meta − fixed = -0.176 (t=-14.28); meta − pred = +0.001 (t=0.22); pred − fixed = -0.177 (t=-22.32)

pred choices: linear|k=24|lam=2, linear|k=24|lam=2, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05

meta choices: marginal|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, linear|k=24|lam=0.05, marginal|k=24|lam=0.05, marginal|k=24|lam=0.05, quad|k=24|lam=0.05

## Shuffled y on flip graphs

- fixed: slope RMSE 0.232 ± 0.020, pred MSE 2.948
- pred: slope RMSE 0.134 ± 0.057, pred MSE 2.839
- plugin: slope RMSE 0.109 ± 0.036, pred MSE 2.788
- meta: slope RMSE 0.310 ± 0.024, pred MSE 2.953
- best_fixed: slope RMSE 0.338 ± 0.032, pred MSE 3.521
