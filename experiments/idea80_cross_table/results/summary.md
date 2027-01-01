# Idea 80 cross-table transfer

seeds: 8
sources per seed: 8
epochs: 48
seconds: 83.9
tabpfn: ran on CPU
tabicl: ran on CPU

## linear

| method | test MSE |
|---|---:|
| mean | 2.671 ± 0.254 |
| raw_transfer | 2.539 ± 0.642 |
| target_ridge | 0.216 ± 0.019 |
| target_corr_screen | 0.203 ± 0.012 |
| neural_zeroshot | 0.375 ± 0.110 |
| neural_calibrated | 0.220 ± 0.020 |
| neural_target_only | 1.769 ± 0.224 |
| embed_screen | 1.201 ± 1.393 |
| embed_gated_head | 0.217 ± 0.019 |
| tabpfn | 0.208 ± 0.010 |
| tabicl | 0.226 ± 0.022 |
| oracle_observed | 0.203 ± 0.012 |
| oracle_latent | 0.203 ± 0.012 |
| shuffled_neural | 2.647 ± 0.325 |
| shuffled_ridge | 2.754 ± 0.557 |
| screen_hit | 1.000 ± 0.000 |
| embed_hit | 0.625 ± 0.518 |
| shuffled_hit | 0.375 ± 0.518 |
| probe_x | 0.049 ± 0.026 |
| probe_embed | 0.057 ± 0.040 |
| probe_resid | 0.047 ± 0.033 |
| neural_minus_ridge | 0.004 (t = 0.58) |
| gated_minus_ridge | 0.000 (t = 0.51) |
| embed_minus_screen | 0.997 (t = 2.03) |
| tabpfn_minus_ridge | -0.009 (t = -2.03) |
| tabicl_minus_ridge | 0.009 (t = 1.26) |
| neural_minus_tabpfn | 0.012 (t = 2.25) |

## linear_scarce

| method | test MSE |
|---|---:|
| mean | 2.505 ± 0.254 |
| raw_transfer | 2.425 ± 0.688 |
| target_ridge | 0.375 ± 0.137 |
| target_corr_screen | 0.234 ± 0.037 |
| neural_zeroshot | 0.911 ± 0.276 |
| neural_calibrated | 0.593 ± 0.313 |
| neural_target_only | 2.301 ± 0.362 |
| embed_screen | 1.557 ± 1.508 |
| embed_gated_head | 0.373 ± 0.142 |
| tabpfn | 0.312 ± 0.081 |
| tabicl | 0.656 ± 0.256 |
| oracle_observed | 0.234 ± 0.037 |
| oracle_latent | 0.234 ± 0.037 |
| shuffled_neural | 3.381 ± 1.609 |
| shuffled_ridge | 3.256 ± 1.170 |
| screen_hit | 1.000 ± 0.000 |
| embed_hit | 0.500 ± 0.535 |
| shuffled_hit | 0.375 ± 0.518 |
| probe_x | 0.058 ± 0.030 |
| probe_embed | 0.040 ± 0.017 |
| probe_resid | 0.104 ± 0.074 |
| neural_minus_ridge | 0.219 (t = 2.22) |
| gated_minus_ridge | -0.002 (t = -0.48) |
| embed_minus_screen | 1.323 (t = 2.50) |
| tabpfn_minus_ridge | -0.063 (t = -1.43) |
| tabicl_minus_ridge | 0.281 (t = 2.88) |
| neural_minus_tabpfn | 0.281 (t = 2.66) |

## latent_missing

| method | test MSE |
|---|---:|
| mean | 4.057 ± 0.372 |
| raw_transfer | 4.100 ± 0.514 |
| target_ridge | 2.727 ± 0.323 |
| target_corr_screen | 2.649 ± 0.166 |
| neural_zeroshot | 2.961 ± 0.276 |
| neural_calibrated | 2.799 ± 0.230 |
| neural_target_only | 3.771 ± 0.511 |
| embed_screen | 3.504 ± 0.757 |
| embed_gated_head | 2.731 ± 0.318 |
| tabpfn | 2.700 ± 0.194 |
| tabicl | 2.807 ± 0.276 |
| oracle_observed | 2.649 ± 0.166 |
| oracle_latent | 0.195 ± 0.019 |
| shuffled_neural | 4.156 ± 0.451 |
| shuffled_ridge | 4.472 ± 0.744 |
| screen_hit | 1.000 ± 0.000 |
| embed_hit | 0.375 ± 0.518 |
| shuffled_hit | 0.000 ± 0.000 |
| probe_x | 0.064 ± 0.045 |
| probe_embed | 0.048 ± 0.051 |
| probe_resid | 0.947 ± 0.011 |
| neural_minus_ridge | 0.072 (t = 1.38) |
| gated_minus_ridge | 0.005 (t = 0.93) |
| embed_minus_screen | 0.854 (t = 3.38) |
| tabpfn_minus_ridge | -0.027 (t = -0.58) |
| tabicl_minus_ridge | 0.081 (t = 2.04) |
| neural_minus_tabpfn | 0.099 (t = 2.58) |

## latent_proxy

| method | test MSE |
|---|---:|
| mean | 4.368 ± 0.403 |
| raw_transfer | 4.811 ± 1.166 |
| target_ridge | 0.548 ± 0.101 |
| target_corr_screen | 2.196 ± 0.619 |
| neural_zeroshot | 1.154 ± 0.830 |
| neural_calibrated | 0.696 ± 0.181 |
| neural_target_only | 2.415 ± 0.562 |
| embed_screen | 2.572 ± 0.967 |
| embed_gated_head | 0.549 ± 0.101 |
| tabpfn | 0.559 ± 0.101 |
| tabicl | 0.581 ± 0.108 |
| oracle_observed | 0.529 ± 0.094 |
| oracle_latent | 0.217 ± 0.034 |
| shuffled_neural | 4.310 ± 0.388 |
| shuffled_ridge | 4.300 ± 0.645 |
| screen_hit | 0.125 ± 0.354 |
| embed_hit | 0.250 ± 0.463 |
| shuffled_hit | 0.250 ± 0.463 |
| probe_x | 0.941 ± 0.012 |
| probe_embed | 0.852 ± 0.110 |
| probe_resid | 0.334 ± 0.139 |
| neural_minus_ridge | 0.148 (t = 2.49) |
| gated_minus_ridge | 0.000 (t = 0.88) |
| embed_minus_screen | 0.377 (t = 0.83) |
| tabpfn_minus_ridge | 0.011 (t = 1.02) |
| tabicl_minus_ridge | 0.032 (t = 2.06) |
| neural_minus_tabpfn | 0.136 (t = 2.18) |

