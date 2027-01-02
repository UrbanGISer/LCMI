# Idea 23 main: held-out graph, few labels

seeds: 8
source graphs per seed: 4
pretrain epochs: 80
elapsed_sec: 29.3
held: {'n_comm': 8, 'p_in': 0.45, 'noise': 0.35, 'form': 'linear'}

## Slope RMSE

| method | value |
|---|---:|
| local_head_dependence | 0.562 ± 0.065 |
| local_head | 0.968 ± 0.075 |
| source_rule | 0.331 ± 0.049 |
| oracle_full_label_head | 0.208 ± 0.032 |
| dependence | 0.409 ± 0.216 |
| rel_only | 0.365 ± 0.076 |
| mask | 0.499 ± 0.212 |
| scratch | 0.630 ± 0.275 |
| dependence_zero_shot | 0.450 ± 0.151 |

## Sign accuracy

| method | value |
|---|---:|
| local_head_dependence | 0.968 ± 0.024 |
| local_head | 0.609 ± 0.076 |
| source_rule | 0.962 ± 0.023 |
| oracle_full_label_head | 0.994 ± 0.005 |
| dependence | 0.927 ± 0.130 |
| rel_only | 0.978 ± 0.024 |
| mask | 0.930 ± 0.125 |
| scratch | 0.850 ± 0.189 |
| dependence_zero_shot | 0.938 ± 0.078 |

## Boundary AUROC

| method | value |
|---|---:|
| local_head_dependence | 0.856 ± 0.070 |
| local_head | 0.510 ± 0.023 |
| source_rule | 0.853 ± 0.066 |
| oracle_full_label_head | 0.919 ± 0.078 |
| dependence | 0.868 ± 0.161 |
| rel_only | 0.914 ± 0.066 |
| mask | 0.803 ± 0.134 |
| scratch | 0.744 ± 0.183 |
| dependence_zero_shot | 0.628 ± 0.061 |

## Test MSE

| method | value |
|---|---:|
| local_head_dependence | 0.543 ± 0.058 |
| local_head | 0.894 ± 0.142 |
| source_rule | 0.507 ± 0.064 |
| oracle_full_label_head | 0.357 ± 0.055 |
| dependence | 0.497 ± 0.380 |
| rel_only | 0.382 ± 0.080 |
| mask | 0.624 ± 0.555 |
| scratch | 0.890 ± 0.726 |
| dependence_zero_shot | 0.556 ± 0.145 |

## Paired differences on slope_rmse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.221 | -2.73 |
| dependence - mask | -0.090 | -0.82 |
| dependence - rel_only | 0.044 | 0.53 |
| dependence - local_head | -0.559 | -6.93 |
| dependence - local_head_dependence | -0.153 | -1.68 |
| dependence - source_rule | 0.078 | 0.88 |
| mask - scratch | -0.131 | -0.98 |
| local_head - scratch | 0.338 | 3.55 |
| local_head_dependence - local_head | -0.406 | -19.40 |
| source_rule - dependence | -0.078 | -0.88 |
| source_rule - dependence_zero_shot | -0.119 | -2.13 |
| local_head - dependence | 0.559 | 6.93 |
| oracle_full_label_head - local_head | -0.760 | -33.10 |

## Paired differences on mse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.392 | -1.79 |
| dependence - mask | -0.127 | -0.52 |
| dependence - rel_only | 0.115 | 0.78 |
| dependence - local_head | -0.396 | -2.49 |
| dependence - local_head_dependence | -0.045 | -0.31 |
| dependence - source_rule | -0.009 | -0.08 |
| mask - scratch | -0.266 | -0.75 |
| local_head - scratch | 0.004 | 0.01 |
| local_head_dependence - local_head | -0.351 | -8.87 |
| source_rule - dependence | 0.009 | 0.08 |
| source_rule - dependence_zero_shot | -0.049 | -0.77 |
| local_head - dependence | 0.396 | 2.49 |
| oracle_full_label_head - local_head | -0.537 | -8.96 |

## Paired differences on sign_acc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.077 | 1.45 |
| dependence - mask | -0.003 | -0.05 |
| dependence - rel_only | -0.052 | -1.05 |
| dependence - local_head | 0.318 | 5.96 |
| dependence - local_head_dependence | -0.041 | -0.85 |
| dependence - source_rule | -0.035 | -0.78 |
| mask - scratch | 0.080 | 0.86 |
| local_head - scratch | -0.241 | -4.17 |
| local_head_dependence - local_head | 0.359 | 16.77 |
| source_rule - dependence | 0.035 | 0.78 |
| source_rule - dependence_zero_shot | 0.024 | 1.12 |
| local_head - dependence | -0.318 | -5.96 |
| oracle_full_label_head - local_head | 0.385 | 14.99 |

## Paired differences on boundary_auroc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.124 | 2.94 |
| dependence - mask | 0.065 | 0.71 |
| dependence - rel_only | -0.045 | -0.64 |
| dependence - local_head | 0.359 | 6.26 |
| dependence - local_head_dependence | 0.012 | 0.22 |
| dependence - source_rule | 0.015 | 0.24 |
| mask - scratch | 0.059 | 0.56 |
| local_head - scratch | -0.235 | -3.62 |
| local_head_dependence - local_head | 0.347 | 13.79 |
| source_rule - dependence | -0.015 | -0.24 |
| source_rule - dependence_zero_shot | 0.225 | 7.72 |
| local_head - dependence | -0.359 | -6.26 |
| oracle_full_label_head - local_head | 0.410 | 14.82 |

## Diagnostics

- mean 1-hop size: 15.426 ± 0.283
- boundary rate: 0.230 ± 0.050
- mean train labels inside 1-hop: 0.961 ± 0.035
- corr(local feature dependence, true slope): 0.933 ± 0.017
- held-out relationship recovery MSE: 0.070 ± 0.013
- source-mean relationship MSE: 0.205 ± 0.021

