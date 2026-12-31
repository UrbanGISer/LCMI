# Idea 64 mechanism-aware graph pretraining

Seeds: 8. Source graphs per seed: 6. CPU seconds: 62.4.

Held-out test MSE, mean ± sd. Lower is better.

## aligned_decoupled

Neighbor mechanism purity: 0.802 ± 0.007

| method | test MSE |
|---|---:|
| mse_oracle_pool | 0.306 ± 0.035 |
| mse_mechanism_pool | 0.306 ± 0.035 |
| mse_community_ridge | 0.791 ± 0.204 |
| mse_graph_smooth | 1.960 ± 0.220 |
| mse_global_ridge | 4.454 ± 0.858 |
| mse_mlp | 3.119 ± 0.844 |
| mse_scratch | 1.925 ± 0.710 |
| mse_mask | 2.069 ± 1.833 |
| mse_link | 1.990 ± 0.897 |
| mse_mechanism_head | 2.201 ± 0.898 |
| mse_mechanism_oracle | 2.550 ± 1.477 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| mse_mechanism_oracle_minus_mse_scratch | 0.626 | 1.21 |
| mse_mechanism_oracle_minus_mse_mask | 0.481 | 0.88 |
| mse_mechanism_oracle_minus_mse_link | 0.560 | 1.11 |
| mse_mechanism_head_minus_mse_scratch | 0.277 | 0.57 |
| mse_mechanism_head_minus_mse_mask | 0.132 | 0.19 |
| mse_mask_minus_mse_scratch | 0.145 | 0.22 |
| mse_link_minus_mse_scratch | 0.066 | 0.18 |
| mse_mechanism_pool_minus_mse_community_ridge | -0.485 | -7.07 |
| mse_mechanism_pool_minus_mse_graph_smooth | -1.654 | -22.80 |
| mse_mechanism_pool_minus_mse_mechanism_oracle | -2.245 | -4.25 |
| mse_community_ridge_minus_mse_scratch | -1.133 | -4.20 |
| mse_oracle_pool_minus_mse_mechanism_pool | 0.000 | 0.39 |

Same-mechanism pair AUROC on the held-out graph.

| score | all pairs | far pairs |
|---|---:|---:|
| local linear head | 0.945 ± 0.016 | 0.944 ± 0.018 |
| adjacency | 0.565 ± 0.004 | 0.502 ± 0.004 |
| context similarity | 0.712 ± 0.044 | 0.465 ± 0.068 |
| mask embedding | 0.711 ± 0.048 | 0.450 ± 0.071 |
| link embedding | 0.724 ± 0.067 | 0.479 ± 0.112 |
| mechanism_head embedding | 0.675 ± 0.070 | 0.437 ± 0.118 |
| mechanism_oracle embedding | 0.706 ± 0.061 | 0.490 ± 0.121 |

## unaligned

Neighbor mechanism purity: 0.253 ± 0.008

| method | test MSE |
|---|---:|
| mse_oracle_pool | 0.424 ± 0.173 |
| mse_mechanism_pool | 9.901 ± 6.517 |
| mse_community_ridge | 6.185 ± 0.538 |
| mse_graph_smooth | 4.559 ± 0.341 |
| mse_global_ridge | 4.235 ± 0.329 |
| mse_mlp | 3.974 ± 0.285 |
| mse_scratch | 4.890 ± 0.944 |
| mse_mask | 5.096 ± 0.780 |
| mse_link | 4.869 ± 0.880 |
| mse_mechanism_head | 4.902 ± 1.024 |
| mse_mechanism_oracle | 4.791 ± 0.723 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| mse_mechanism_oracle_minus_mse_scratch | -0.099 | -0.40 |
| mse_mechanism_oracle_minus_mse_mask | -0.305 | -1.09 |
| mse_mechanism_oracle_minus_mse_link | -0.078 | -0.51 |
| mse_mechanism_head_minus_mse_scratch | 0.012 | 0.03 |
| mse_mechanism_head_minus_mse_mask | -0.194 | -0.59 |
| mse_mask_minus_mse_scratch | 0.206 | 0.74 |
| mse_link_minus_mse_scratch | -0.021 | -0.13 |
| mse_mechanism_pool_minus_mse_community_ridge | 3.715 | 1.58 |
| mse_mechanism_pool_minus_mse_graph_smooth | 5.342 | 2.30 |
| mse_mechanism_pool_minus_mse_mechanism_oracle | 5.110 | 2.18 |
| mse_community_ridge_minus_mse_scratch | 1.295 | 3.27 |
| mse_oracle_pool_minus_mse_mechanism_pool | -9.477 | -4.09 |

Same-mechanism pair AUROC on the held-out graph.

| score | all pairs | far pairs |
|---|---:|---:|
| local linear head | 0.511 ± 0.014 | 0.512 ± 0.015 |
| adjacency | 0.502 ± 0.003 | 0.501 ± 0.003 |
| context similarity | 0.495 ± 0.010 | 0.495 ± 0.009 |
| mask embedding | 0.498 ± 0.012 | 0.499 ± 0.011 |
| link embedding | 0.497 ± 0.017 | 0.498 ± 0.019 |
| mechanism_head embedding | 0.490 ± 0.014 | 0.488 ± 0.016 |
| mechanism_oracle embedding | 0.492 ± 0.013 | 0.491 ± 0.015 |

## aligned_covariate_leak

Neighbor mechanism purity: 0.799 ± 0.007

| method | test MSE |
|---|---:|
| mse_oracle_pool | 0.304 ± 0.047 |
| mse_mechanism_pool | 0.304 ± 0.047 |
| mse_community_ridge | 0.616 ± 0.131 |
| mse_graph_smooth | 1.729 ± 0.220 |
| mse_global_ridge | 3.851 ± 0.478 |
| mse_mlp | 1.781 ± 0.747 |
| mse_scratch | 0.989 ± 0.344 |
| mse_mask | 0.952 ± 0.354 |
| mse_link | 0.943 ± 0.388 |
| mse_mechanism_head | 0.721 ± 0.133 |
| mse_mechanism_oracle | 0.717 ± 0.166 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| mse_mechanism_oracle_minus_mse_scratch | -0.272 | -2.87 |
| mse_mechanism_oracle_minus_mse_mask | -0.235 | -2.52 |
| mse_mechanism_oracle_minus_mse_link | -0.226 | -1.70 |
| mse_mechanism_head_minus_mse_scratch | -0.268 | -2.63 |
| mse_mechanism_head_minus_mse_mask | -0.231 | -1.97 |
| mse_mask_minus_mse_scratch | -0.037 | -0.71 |
| mse_link_minus_mse_scratch | -0.045 | -0.34 |
| mse_mechanism_pool_minus_mse_community_ridge | -0.313 | -8.97 |
| mse_mechanism_pool_minus_mse_graph_smooth | -1.425 | -20.19 |
| mse_mechanism_pool_minus_mse_mechanism_oracle | -0.414 | -7.19 |
| mse_community_ridge_minus_mse_scratch | -0.372 | -3.06 |
| mse_oracle_pool_minus_mse_mechanism_pool | 0.000 | 1.04 |

Same-mechanism pair AUROC on the held-out graph.

| score | all pairs | far pairs |
|---|---:|---:|
| local linear head | 0.947 ± 0.017 | 0.943 ± 0.020 |
| adjacency | 0.571 ± 0.008 | 0.499 ± 0.004 |
| context similarity | 0.996 ± 0.001 | 0.995 ± 0.002 |
| mask embedding | 0.974 ± 0.022 | 0.947 ± 0.047 |
| link embedding | 0.894 ± 0.072 | 0.790 ± 0.145 |
| mechanism_head embedding | 0.992 ± 0.005 | 0.989 ± 0.010 |
| mechanism_oracle embedding | 0.999 ± 0.001 | 0.999 ± 0.001 |

