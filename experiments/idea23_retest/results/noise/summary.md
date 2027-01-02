# Idea 23 transfer: higher held-out noise

seeds: 8
source graphs per seed: 4
pretrain epochs: 80
elapsed_sec: 26.7
held: {'n_comm': 8, 'p_in': 0.45, 'noise': 0.7, 'form': 'linear'}

## Slope RMSE

| method | value |
|---|---:|
| local_head_dependence | 0.591 ± 0.096 |
| local_head | 0.997 ± 0.098 |
| source_rule | 0.331 ± 0.049 |
| oracle_full_label_head | 0.301 ± 0.037 |
| dependence | 0.473 ± 0.224 |
| rel_only | 0.486 ± 0.179 |
| mask | 0.732 ± 0.255 |
| scratch | 0.729 ± 0.246 |
| dependence_zero_shot | 0.450 ± 0.151 |

## Sign accuracy

| method | value |
|---|---:|
| local_head_dependence | 0.949 ± 0.032 |
| local_head | 0.595 ± 0.080 |
| source_rule | 0.962 ± 0.023 |
| oracle_full_label_head | 0.982 ± 0.015 |
| dependence | 0.914 ± 0.123 |
| rel_only | 0.929 ± 0.111 |
| mask | 0.832 ± 0.135 |
| scratch | 0.826 ± 0.142 |
| dependence_zero_shot | 0.938 ± 0.078 |

## Boundary AUROC

| method | value |
|---|---:|
| local_head_dependence | 0.811 ± 0.064 |
| local_head | 0.511 ± 0.015 |
| source_rule | 0.853 ± 0.066 |
| oracle_full_label_head | 0.879 ± 0.067 |
| dependence | 0.830 ± 0.146 |
| rel_only | 0.830 ± 0.133 |
| mask | 0.675 ± 0.121 |
| scratch | 0.700 ± 0.154 |
| dependence_zero_shot | 0.628 ± 0.061 |

## Test MSE

| method | value |
|---|---:|
| local_head_dependence | 1.031 ± 0.119 |
| local_head | 1.401 ± 0.246 |
| source_rule | 0.881 ± 0.083 |
| oracle_full_label_head | 0.724 ± 0.114 |
| dependence | 1.078 ± 0.402 |
| rel_only | 1.004 ± 0.376 |
| mask | 1.480 ± 0.739 |
| scratch | 1.436 ± 0.629 |
| dependence_zero_shot | 0.911 ± 0.148 |

## Paired differences on slope_rmse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.256 | -3.60 |
| dependence - mask | -0.259 | -4.91 |
| dependence - rel_only | -0.013 | -0.14 |
| dependence - local_head | -0.525 | -5.97 |
| dependence - local_head_dependence | -0.118 | -1.17 |
| dependence - source_rule | 0.142 | 1.52 |
| mask - scratch | 0.003 | 0.08 |
| local_head - scratch | 0.268 | 3.02 |
| local_head_dependence - local_head | -0.406 | -11.95 |
| source_rule - dependence | -0.142 | -1.52 |
| source_rule - dependence_zero_shot | -0.119 | -2.13 |
| local_head - dependence | 0.525 | 5.97 |
| oracle_full_label_head - local_head | -0.696 | -22.14 |

## Paired differences on mse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.357 | -2.12 |
| dependence - mask | -0.402 | -2.22 |
| dependence - rel_only | 0.074 | 0.38 |
| dependence - local_head | -0.323 | -1.84 |
| dependence - local_head_dependence | 0.047 | 0.30 |
| dependence - source_rule | 0.197 | 1.58 |
| mask - scratch | 0.044 | 0.48 |
| local_head - scratch | -0.034 | -0.16 |
| local_head_dependence - local_head | -0.370 | -5.15 |
| source_rule - dependence | -0.197 | -1.58 |
| source_rule - dependence_zero_shot | -0.030 | -0.48 |
| local_head - dependence | 0.323 | 1.84 |
| oracle_full_label_head - local_head | -0.677 | -6.12 |

## Paired differences on sign_acc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.089 | 1.95 |
| dependence - mask | 0.082 | 1.88 |
| dependence - rel_only | -0.014 | -0.21 |
| dependence - local_head | 0.319 | 5.64 |
| dependence - local_head_dependence | -0.035 | -0.68 |
| dependence - source_rule | -0.048 | -1.11 |
| mask - scratch | 0.007 | 0.27 |
| local_head - scratch | -0.230 | -3.97 |
| local_head_dependence - local_head | 0.354 | 16.79 |
| source_rule - dependence | 0.048 | 1.11 |
| source_rule - dependence_zero_shot | 0.024 | 1.12 |
| local_head - dependence | -0.319 | -5.64 |
| oracle_full_label_head - local_head | 0.387 | 15.86 |

## Paired differences on boundary_auroc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.130 | 2.25 |
| dependence - mask | 0.155 | 3.00 |
| dependence - rel_only | 0.000 | 0.00 |
| dependence - local_head | 0.319 | 6.00 |
| dependence - local_head_dependence | 0.019 | 0.32 |
| dependence - source_rule | -0.023 | -0.40 |
| mask - scratch | -0.025 | -0.72 |
| local_head - scratch | -0.189 | -3.55 |
| local_head_dependence - local_head | 0.300 | 15.62 |
| source_rule - dependence | 0.023 | 0.40 |
| source_rule - dependence_zero_shot | 0.225 | 7.72 |
| local_head - dependence | -0.319 | -6.00 |
| oracle_full_label_head - local_head | 0.368 | 13.81 |

## Diagnostics

- mean 1-hop size: 15.426 ± 0.283
- boundary rate: 0.230 ± 0.050
- mean train labels inside 1-hop: 0.961 ± 0.035
- corr(local feature dependence, true slope): 0.933 ± 0.017
- held-out relationship recovery MSE: 0.070 ± 0.013
- source-mean relationship MSE: 0.205 ± 0.021

