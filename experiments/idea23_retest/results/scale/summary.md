# Idea 23 transfer: larger held-out graph

seeds: 8
source graphs per seed: 4
pretrain epochs: 80
elapsed_sec: 31.6
held: {'n_comm': 12, 'p_in': 0.45, 'noise': 0.35, 'form': 'linear'}

## Slope RMSE

| method | value |
|---|---:|
| local_head_dependence | 0.512 ± 0.035 |
| local_head | 0.895 ± 0.062 |
| source_rule | 0.378 ± 0.032 |
| oracle_full_label_head | 0.223 ± 0.025 |
| dependence | 0.325 ± 0.045 |
| rel_only | 0.332 ± 0.053 |
| mask | 0.416 ± 0.094 |
| scratch | 0.382 ± 0.087 |
| dependence_zero_shot | 0.474 ± 0.131 |

## Sign accuracy

| method | value |
|---|---:|
| local_head_dependence | 0.950 ± 0.031 |
| local_head | 0.673 ± 0.119 |
| source_rule | 0.941 ± 0.031 |
| oracle_full_label_head | 0.992 ± 0.003 |
| dependence | 0.956 ± 0.044 |
| rel_only | 0.960 ± 0.037 |
| mask | 0.949 ± 0.039 |
| scratch | 0.953 ± 0.035 |
| dependence_zero_shot | 0.942 ± 0.062 |

## Boundary AUROC

| method | value |
|---|---:|
| local_head_dependence | 0.836 ± 0.057 |
| local_head | 0.561 ± 0.077 |
| source_rule | 0.811 ± 0.049 |
| oracle_full_label_head | 0.937 ± 0.019 |
| dependence | 0.916 ± 0.068 |
| rel_only | 0.893 ± 0.039 |
| mask | 0.856 ± 0.042 |
| scratch | 0.862 ± 0.057 |
| dependence_zero_shot | 0.633 ± 0.071 |

## Test MSE

| method | value |
|---|---:|
| local_head_dependence | 0.488 ± 0.068 |
| local_head | 0.769 ± 0.109 |
| source_rule | 0.540 ± 0.121 |
| oracle_full_label_head | 0.374 ± 0.034 |
| dependence | 0.324 ± 0.066 |
| rel_only | 0.317 ± 0.054 |
| mask | 0.423 ± 0.084 |
| scratch | 0.369 ± 0.063 |
| dependence_zero_shot | 0.543 ± 0.131 |

## Paired differences on slope_rmse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.058 | -1.52 |
| dependence - mask | -0.091 | -2.89 |
| dependence - rel_only | -0.007 | -0.30 |
| dependence - local_head | -0.571 | -17.88 |
| dependence - local_head_dependence | -0.188 | -9.14 |
| dependence - source_rule | -0.053 | -3.20 |
| mask - scratch | 0.033 | 1.45 |
| local_head - scratch | 0.513 | 21.23 |
| local_head_dependence - local_head | -0.383 | -13.69 |
| source_rule - dependence | 0.053 | 3.20 |
| source_rule - dependence_zero_shot | -0.096 | -2.48 |
| local_head - dependence | 0.571 | 17.88 |
| oracle_full_label_head - local_head | -0.673 | -39.61 |

## Paired differences on mse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.045 | -1.47 |
| dependence - mask | -0.099 | -2.80 |
| dependence - rel_only | 0.007 | 0.32 |
| dependence - local_head | -0.445 | -8.40 |
| dependence - local_head_dependence | -0.164 | -4.97 |
| dependence - source_rule | -0.216 | -4.00 |
| mask - scratch | 0.054 | 1.67 |
| local_head - scratch | 0.400 | 8.61 |
| local_head_dependence - local_head | -0.280 | -6.75 |
| source_rule - dependence | 0.216 | 4.00 |
| source_rule - dependence_zero_shot | -0.004 | -0.06 |
| local_head - dependence | 0.445 | 8.40 |
| oracle_full_label_head - local_head | -0.395 | -10.17 |

## Paired differences on sign_acc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.002 | 0.17 |
| dependence - mask | 0.007 | 0.55 |
| dependence - rel_only | -0.005 | -0.36 |
| dependence - local_head | 0.283 | 5.53 |
| dependence - local_head_dependence | 0.006 | 0.32 |
| dependence - source_rule | 0.015 | 0.88 |
| mask - scratch | -0.005 | -0.99 |
| local_head - scratch | -0.281 | -5.99 |
| local_head_dependence - local_head | 0.277 | 6.88 |
| source_rule - dependence | -0.015 | -0.88 |
| source_rule - dependence_zero_shot | -0.000 | -0.03 |
| local_head - dependence | -0.283 | -5.53 |
| oracle_full_label_head - local_head | 0.319 | 7.54 |

## Paired differences on boundary_auroc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.054 | 2.15 |
| dependence - mask | 0.060 | 2.61 |
| dependence - rel_only | 0.023 | 1.16 |
| dependence - local_head | 0.356 | 8.92 |
| dependence - local_head_dependence | 0.080 | 3.08 |
| dependence - source_rule | 0.106 | 4.64 |
| mask - scratch | -0.006 | -0.75 |
| local_head - scratch | -0.302 | -6.94 |
| local_head_dependence - local_head | 0.275 | 10.29 |
| source_rule - dependence | -0.106 | -4.64 |
| source_rule - dependence_zero_shot | 0.178 | 5.39 |
| local_head - dependence | -0.356 | -8.92 |
| oracle_full_label_head - local_head | 0.376 | 11.73 |

## Diagnostics

- mean 1-hop size: 15.645 ± 0.280
- boundary rate: 0.329 ± 0.044
- mean train labels inside 1-hop: 0.989 ± 0.050
- corr(local feature dependence, true slope): 0.906 ± 0.024
- held-out relationship recovery MSE: 0.070 ± 0.007
- source-mean relationship MSE: 0.186 ± 0.015

