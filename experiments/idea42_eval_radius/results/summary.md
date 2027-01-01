# Idea 42 evaluation-radius summary

CPU seconds: 344.1

R* is the oracle-radius held-out MSE of the same fixed local linear head on independent graphs.
Optimism = R* − held-out MSE. Positive means the held-out score is too optimistic.

## regime `hetero` (8 seeds)

mean degree 3.55, hop-2 window purity 0.907, adaptive radius mean 1.00, global radius mean 2.00, R* oracle 2.759, R*_random 1.851, R*_block 2.926

| method | held-out MSE | coverage | n | optimism vs R* | abs calib |
|---|---:|---:|---:|---:|---:|
| random | 1.897 ± 0.450 | 1.000 | 500.6 | +0.861 | 0.885 |
| neighbor_excl | 2.502 ± 0.498 | 0.469 | 234.6 | +0.256 | 0.447 |
| hblock1 | 2.502 ± 0.498 | 0.469 | 234.6 | +0.256 | 0.447 |
| hblock2 | 3.930 ± 1.686 | 0.101 | 50.6 | -1.172 | 1.430 |
| fixed1 | 2.502 ± 0.498 | 0.469 | 234.6 | +0.256 | 0.447 |
| fixed2 | 3.930 ± 1.686 | 0.101 | 50.6 | -1.172 | 1.430 |
| fixed3 | 4.321 ± 2.546 | 0.016 | 8.0 | -1.563 | 2.154 |
| global_range | 3.943 ± 1.811 | 0.137 | 67.8 | -1.184 | 1.599 |
| adaptive | 2.029 ± 0.508 | 0.503 | 251.5 | +0.729 | 0.775 |
| oracle | 2.955 ± 0.770 | 0.282 | 141.1 | -0.197 | 0.633 |
| community_block | 2.638 ± 0.559 | 1.000 | 320.0 | +0.121 | 0.435 |

- adaptive_minus_random_mse: delta +0.132, t 1.12
- adaptive_minus_fixed1_mse: delta -0.473, t -3.04
- adaptive_minus_fixed2_mse: delta -1.901, t -4.13
- adaptive_minus_global_range_mse: delta -1.913, t -3.60
- adaptive_minus_random_calib: delta -0.110, t -0.91
- adaptive_minus_fixed1_calib: delta +0.328, t 2.73
- adaptive_minus_fixed2_calib: delta -0.655, t -1.03
- adaptive_minus_global_range_calib: delta -0.824, t -1.37

## regime `homo_short` (8 seeds)

mean degree 3.55, hop-2 window purity 0.907, adaptive radius mean 0.70, global radius mean 1.00, R* oracle 2.667, R*_random 1.958, R*_block 2.327

| method | held-out MSE | coverage | n | optimism vs R* | abs calib |
|---|---:|---:|---:|---:|---:|
| random | 1.809 ± 0.315 | 1.000 | 500.6 | +0.858 | 0.858 |
| neighbor_excl | 2.420 ± 0.257 | 0.469 | 234.6 | +0.247 | 0.319 |
| hblock1 | 2.420 ± 0.257 | 0.469 | 234.6 | +0.247 | 0.319 |
| hblock2 | 3.477 ± 1.299 | 0.101 | 50.6 | -0.811 | 1.138 |
| fixed1 | 2.420 ± 0.257 | 0.469 | 234.6 | +0.247 | 0.319 |
| fixed2 | 3.477 ± 1.299 | 0.101 | 50.6 | -0.811 | 1.138 |
| fixed3 | 2.914 ± 1.942 | 0.016 | 8.0 | -0.247 | 1.437 |
| global_range | 2.420 ± 0.257 | 0.469 | 234.6 | +0.247 | 0.319 |
| adaptive | 1.778 ± 0.315 | 0.650 | 325.1 | +0.889 | 0.889 |
| oracle | 2.420 ± 0.257 | 0.469 | 234.6 | +0.247 | 0.319 |
| community_block | 2.138 ± 0.492 | 1.000 | 320.0 | +0.529 | 0.619 |

- adaptive_minus_random_mse: delta -0.031, t -0.33
- adaptive_minus_fixed1_mse: delta -0.642, t -5.73
- adaptive_minus_fixed2_mse: delta -1.700, t -4.16
- adaptive_minus_global_range_mse: delta -0.642, t -5.73
- adaptive_minus_random_calib: delta +0.031, t 0.33
- adaptive_minus_fixed1_calib: delta +0.570, t 4.31
- adaptive_minus_fixed2_calib: delta -0.249, t -0.65
- adaptive_minus_global_range_calib: delta +0.570, t 4.31

## regime `homo_long` (8 seeds)

mean degree 3.55, hop-2 window purity 0.907, adaptive radius mean 1.31, global radius mean 2.12, R* oracle 5.416, R*_random 2.028, R*_block 3.529

| method | held-out MSE | coverage | n | optimism vs R* | abs calib |
|---|---:|---:|---:|---:|---:|
| random | 2.123 ± 0.299 | 1.000 | 500.6 | +3.294 | 3.294 |
| neighbor_excl | 3.023 ± 0.589 | 0.469 | 234.6 | +2.393 | 2.393 |
| hblock1 | 3.023 ± 0.589 | 0.469 | 234.6 | +2.393 | 2.393 |
| hblock2 | 5.655 ± 2.434 | 0.101 | 50.6 | -0.239 | 1.398 |
| fixed1 | 3.023 ± 0.589 | 0.469 | 234.6 | +2.393 | 2.393 |
| fixed2 | 5.655 ± 2.434 | 0.101 | 50.6 | -0.239 | 1.398 |
| fixed3 | 10.830 ± 16.817 | 0.016 | 8.0 | -5.414 | 7.940 |
| global_range | 5.792 ± 2.420 | 0.092 | 46.2 | -0.376 | 1.422 |
| adaptive | 3.000 ± 0.602 | 0.366 | 183.1 | +2.416 | 2.416 |
| oracle | 5.655 ± 2.434 | 0.101 | 50.6 | -0.239 | 1.398 |
| community_block | 3.347 ± 0.823 | 1.000 | 320.0 | +2.069 | 2.069 |

- adaptive_minus_random_mse: delta +0.878, t 6.36
- adaptive_minus_fixed1_mse: delta -0.023, t -0.21
- adaptive_minus_fixed2_mse: delta -2.655, t -3.75
- adaptive_minus_global_range_mse: delta -2.792, t -3.92
- adaptive_minus_random_calib: delta -0.878, t -6.36
- adaptive_minus_fixed1_calib: delta +0.023, t 0.21
- adaptive_minus_fixed2_calib: delta +1.018, t 1.27
- adaptive_minus_global_range_calib: delta +0.995, t 1.25

## regime `iid` (8 seeds)

mean degree 3.55, hop-2 window purity 0.907, adaptive radius mean 0.19, global radius mean 0.00, R* oracle 1.138, R*_random 1.138, R*_block 1.185

| method | held-out MSE | coverage | n | optimism vs R* | abs calib |
|---|---:|---:|---:|---:|---:|
| random | 1.202 ± 0.101 | 1.000 | 500.6 | -0.064 | 0.092 |
| neighbor_excl | 1.159 ± 0.189 | 0.469 | 234.6 | -0.021 | 0.159 |
| hblock1 | 1.159 ± 0.189 | 0.469 | 234.6 | -0.021 | 0.159 |
| hblock2 | 1.231 ± 0.373 | 0.101 | 50.6 | -0.093 | 0.261 |
| fixed1 | 1.159 ± 0.189 | 0.469 | 234.6 | -0.021 | 0.159 |
| fixed2 | 1.231 ± 0.373 | 0.101 | 50.6 | -0.093 | 0.261 |
| fixed3 | 1.311 ± 1.349 | 0.016 | 8.0 | -0.174 | 0.988 |
| global_range | 1.202 ± 0.101 | 1.000 | 500.6 | -0.064 | 0.092 |
| adaptive | 1.176 ± 0.123 | 0.932 | 466.6 | -0.038 | 0.100 |
| oracle | 1.202 ± 0.101 | 1.000 | 500.6 | -0.064 | 0.092 |
| community_block | 1.196 ± 0.259 | 1.000 | 320.0 | -0.058 | 0.133 |

- adaptive_minus_random_mse: delta -0.025, t -1.61
- adaptive_minus_fixed1_mse: delta +0.018, t 0.37
- adaptive_minus_fixed2_mse: delta -0.054, t -0.43
- adaptive_minus_global_range_mse: delta -0.025, t -1.61
- adaptive_minus_random_calib: delta +0.008, t 0.55
- adaptive_minus_fixed1_calib: delta -0.058, t -1.77
- adaptive_minus_fixed2_calib: delta -0.161, t -1.63
- adaptive_minus_global_range_calib: delta +0.008, t 0.55

