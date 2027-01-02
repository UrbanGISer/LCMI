# Idea 23 transfer: nonlinear held-out response

seeds: 8
source graphs per seed: 4
pretrain epochs: 80
elapsed_sec: 27.2
held: {'n_comm': 8, 'p_in': 0.45, 'noise': 0.35, 'form': 'nonlinear'}

## Slope RMSE

| method | value |
|---|---:|
| local_head_dependence | 0.706 ± 0.067 |
| local_head | 0.966 ± 0.048 |
| source_rule | 0.331 ± 0.049 |
| oracle_full_label_head | 0.472 ± 0.048 |
| dependence | 0.525 ± 0.196 |
| rel_only | 0.509 ± 0.136 |
| mask | 0.624 ± 0.184 |
| scratch | 0.712 ± 0.188 |
| dependence_zero_shot | 0.450 ± 0.151 |

## Sign accuracy

| method | value |
|---|---:|
| local_head_dependence | 0.963 ± 0.024 |
| local_head | 0.617 ± 0.071 |
| source_rule | 0.962 ± 0.023 |
| oracle_full_label_head | 0.990 ± 0.008 |
| dependence | 0.917 ± 0.128 |
| rel_only | 0.963 ± 0.061 |
| mask | 0.923 ± 0.122 |
| scratch | 0.853 ± 0.153 |
| dependence_zero_shot | 0.938 ± 0.078 |

## Boundary AUROC

| method | value |
|---|---:|
| local_head_dependence | 0.839 ± 0.063 |
| local_head | 0.521 ± 0.042 |
| source_rule | 0.853 ± 0.066 |
| oracle_full_label_head | 0.902 ± 0.051 |
| dependence | 0.829 ± 0.144 |
| rel_only | 0.894 ± 0.078 |
| mask | 0.774 ± 0.126 |
| scratch | 0.739 ± 0.178 |
| dependence_zero_shot | 0.628 ± 0.061 |

## Test MSE

| method | value |
|---|---:|
| local_head_dependence | 0.354 ± 0.042 |
| local_head | 0.449 ± 0.073 |
| source_rule | 0.878 ± 0.141 |
| oracle_full_label_head | 0.352 ± 0.058 |
| dependence | 0.478 ± 0.248 |
| rel_only | 0.405 ± 0.136 |
| mask | 0.442 ± 0.255 |
| scratch | 0.508 ± 0.292 |
| dependence_zero_shot | 0.386 ± 0.071 |

## Paired differences on slope_rmse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.187 | -3.91 |
| dependence - mask | -0.099 | -1.00 |
| dependence - rel_only | 0.017 | 0.17 |
| dependence - local_head | -0.441 | -5.85 |
| dependence - local_head_dependence | -0.181 | -2.08 |
| dependence - source_rule | 0.194 | 2.47 |
| mask - scratch | -0.088 | -1.25 |
| local_head - scratch | 0.255 | 3.72 |
| local_head_dependence - local_head | -0.260 | -17.02 |
| source_rule - dependence | -0.194 | -2.47 |
| source_rule - dependence_zero_shot | -0.119 | -2.13 |
| local_head - dependence | 0.441 | 5.85 |
| oracle_full_label_head - local_head | -0.494 | -23.47 |

## Paired differences on mse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.029 | -0.50 |
| dependence - mask | 0.036 | 0.29 |
| dependence - rel_only | 0.073 | 0.72 |
| dependence - local_head | 0.030 | 0.31 |
| dependence - local_head_dependence | 0.125 | 1.30 |
| dependence - source_rule | -0.400 | -5.76 |
| mask - scratch | -0.065 | -0.67 |
| local_head - scratch | -0.059 | -0.59 |
| local_head_dependence - local_head | -0.095 | -4.62 |
| source_rule - dependence | 0.400 | 5.76 |
| source_rule - dependence_zero_shot | 0.493 | 7.77 |
| local_head - dependence | -0.030 | -0.31 |
| oracle_full_label_head - local_head | -0.097 | -2.47 |

## Paired differences on sign_acc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.063 | 1.30 |
| dependence - mask | -0.006 | -0.09 |
| dependence - rel_only | -0.047 | -0.83 |
| dependence - local_head | 0.299 | 5.64 |
| dependence - local_head_dependence | -0.046 | -0.96 |
| dependence - source_rule | -0.045 | -1.02 |
| mask - scratch | 0.070 | 1.47 |
| local_head - scratch | -0.236 | -4.01 |
| local_head_dependence - local_head | 0.346 | 17.56 |
| source_rule - dependence | 0.045 | 1.02 |
| source_rule - dependence_zero_shot | 0.024 | 1.12 |
| local_head - dependence | -0.299 | -5.64 |
| oracle_full_label_head - local_head | 0.372 | 16.22 |

## Paired differences on boundary_auroc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.089 | 1.45 |
| dependence - mask | 0.055 | 0.69 |
| dependence - rel_only | -0.065 | -0.95 |
| dependence - local_head | 0.307 | 5.81 |
| dependence - local_head_dependence | -0.011 | -0.18 |
| dependence - source_rule | -0.025 | -0.44 |
| mask - scratch | 0.035 | 0.55 |
| local_head - scratch | -0.218 | -3.63 |
| local_head_dependence - local_head | 0.318 | 12.25 |
| source_rule - dependence | 0.025 | 0.44 |
| source_rule - dependence_zero_shot | 0.225 | 7.72 |
| local_head - dependence | -0.307 | -5.81 |
| oracle_full_label_head - local_head | 0.381 | 13.94 |

## Diagnostics

- mean 1-hop size: 15.426 ± 0.283
- boundary rate: 0.230 ± 0.050
- mean train labels inside 1-hop: 0.961 ± 0.035
- corr(local feature dependence, true slope): 0.933 ± 0.017
- held-out relationship recovery MSE: 0.070 ± 0.013
- source-mean relationship MSE: 0.205 ± 0.021

