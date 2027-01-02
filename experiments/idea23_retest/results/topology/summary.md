# Idea 23 transfer: sparser held-out topology

seeds: 8
source graphs per seed: 4
pretrain epochs: 80
elapsed_sec: 28.0
held: {'n_comm': 8, 'p_in': 0.22, 'noise': 0.35, 'form': 'linear'}

## Slope RMSE

| method | value |
|---|---:|
| local_head_dependence | 0.737 ± 0.086 |
| local_head | 0.956 ± 0.066 |
| source_rule | 0.704 ± 0.282 |
| oracle_full_label_head | 0.482 ± 0.044 |
| dependence | 0.522 ± 0.156 |
| rel_only | 0.686 ± 0.211 |
| mask | 0.733 ± 0.120 |
| scratch | 0.770 ± 0.167 |
| dependence_zero_shot | 0.593 ± 0.099 |

## Sign accuracy

| method | value |
|---|---:|
| local_head_dependence | 0.821 ± 0.095 |
| local_head | 0.582 ± 0.082 |
| source_rule | 0.856 ± 0.038 |
| oracle_full_label_head | 0.913 ± 0.020 |
| dependence | 0.881 ± 0.113 |
| rel_only | 0.837 ± 0.105 |
| mask | 0.757 ± 0.136 |
| scratch | 0.741 ± 0.148 |
| dependence_zero_shot | 0.903 ± 0.049 |

## Boundary AUROC

| method | value |
|---|---:|
| local_head_dependence | 0.717 ± 0.117 |
| local_head | 0.514 ± 0.058 |
| source_rule | 0.785 ± 0.035 |
| oracle_full_label_head | 0.858 ± 0.029 |
| dependence | 0.828 ± 0.135 |
| rel_only | 0.752 ± 0.124 |
| mask | 0.642 ± 0.142 |
| scratch | 0.664 ± 0.160 |
| dependence_zero_shot | 0.742 ± 0.079 |

## Test MSE

| method | value |
|---|---:|
| local_head_dependence | 0.747 ± 0.148 |
| local_head | 0.896 ± 0.087 |
| source_rule | 0.720 ± 0.232 |
| oracle_full_label_head | 0.614 ± 0.129 |
| dependence | 0.614 ± 0.359 |
| rel_only | 0.830 ± 0.521 |
| mask | 0.865 ± 0.277 |
| scratch | 1.030 ± 0.500 |
| dependence_zero_shot | 0.639 ± 0.080 |

## Paired differences on slope_rmse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.248 | -4.82 |
| dependence - mask | -0.211 | -2.73 |
| dependence - rel_only | -0.164 | -3.55 |
| dependence - local_head | -0.434 | -7.09 |
| dependence - local_head_dependence | -0.215 | -2.96 |
| dependence - source_rule | -0.182 | -1.54 |
| mask - scratch | -0.037 | -0.71 |
| local_head - scratch | 0.186 | 2.86 |
| local_head_dependence - local_head | -0.219 | -5.95 |
| source_rule - dependence | 0.182 | 1.54 |
| source_rule - dependence_zero_shot | 0.111 | 1.01 |
| local_head - dependence | 0.434 | 7.09 |
| oracle_full_label_head - local_head | -0.474 | -20.78 |

## Paired differences on mse (negative means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.415 | -3.05 |
| dependence - mask | -0.250 | -1.47 |
| dependence - rel_only | -0.215 | -2.26 |
| dependence - local_head | -0.281 | -2.11 |
| dependence - local_head_dependence | -0.133 | -0.91 |
| dependence - source_rule | -0.105 | -0.70 |
| mask - scratch | -0.165 | -1.02 |
| local_head - scratch | -0.134 | -0.79 |
| local_head_dependence - local_head | -0.149 | -2.74 |
| source_rule - dependence | 0.105 | 0.70 |
| source_rule - dependence_zero_shot | 0.081 | 0.94 |
| local_head - dependence | 0.281 | 2.11 |
| oracle_full_label_head - local_head | -0.282 | -5.95 |

## Paired differences on sign_acc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.140 | 3.10 |
| dependence - mask | 0.125 | 1.80 |
| dependence - rel_only | 0.044 | 3.59 |
| dependence - local_head | 0.300 | 5.90 |
| dependence - local_head_dependence | 0.060 | 1.09 |
| dependence - source_rule | 0.025 | 0.58 |
| mask - scratch | 0.015 | 0.32 |
| local_head - scratch | -0.160 | -3.20 |
| local_head_dependence - local_head | 0.239 | 7.27 |
| source_rule - dependence | -0.025 | -0.58 |
| source_rule - dependence_zero_shot | -0.046 | -3.20 |
| local_head - dependence | -0.300 | -5.90 |
| oracle_full_label_head - local_head | 0.331 | 12.65 |

## Paired differences on boundary_auroc (positive means first is better)

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.164 | 3.11 |
| dependence - mask | 0.186 | 2.37 |
| dependence - rel_only | 0.076 | 3.06 |
| dependence - local_head | 0.313 | 6.37 |
| dependence - local_head_dependence | 0.110 | 1.69 |
| dependence - source_rule | 0.043 | 0.85 |
| mask - scratch | -0.022 | -0.42 |
| local_head - scratch | -0.149 | -2.81 |
| local_head_dependence - local_head | 0.203 | 5.19 |
| source_rule - dependence | -0.043 | -0.85 |
| source_rule - dependence_zero_shot | 0.043 | 1.37 |
| local_head - dependence | -0.313 | -6.37 |
| oracle_full_label_head - local_head | 0.344 | 13.54 |

## Diagnostics

- mean 1-hop size: 9.905 ± 0.289
- boundary rate: 0.736 ± 0.039
- mean train labels inside 1-hop: 0.611 ± 0.039
- corr(local feature dependence, true slope): 0.745 ± 0.055
- held-out relationship recovery MSE: 0.128 ± 0.014
- source-mean relationship MSE: 0.233 ± 0.012

