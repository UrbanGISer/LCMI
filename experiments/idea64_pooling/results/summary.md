# Idea 64 local-head pooling versus clustered regression

Seeds: 8. CPU seconds: 32.2.

Held-out test MSE, mean ± sd. Lower is better.

## aligned, 6 labels/community

Train labels: 48. Neighbor mechanism purity: 0.801 ± 0.008.

| method | test MSE |
|---|---:|
| oracle_pool | 0.324 ± 0.055 |
| local_head_pool | 0.324 ± 0.055 |
| grouped_clusterwise | 0.324 ± 0.055 |
| mixture_comm_refit | 1.051 ± 0.982 |
| clusterwise_comm_refit | 1.190 ± 0.992 |
| mixture_comm | 2.286 ± 1.432 |
| clusterwise_comm | 2.083 ± 0.964 |
| node_head_pool | 3.522 ± 0.871 |
| mixture_node | 4.909 ± 1.790 |
| clusterwise_node | 4.287 ± 1.040 |
| community_ridge | 0.694 ± 0.165 |
| direct_local_head | 2.701 ± 0.358 |
| unsigned_head_pool | 3.674 ± 0.688 |
| mixture_mean | 3.759 ± 0.496 |
| global_ridge | 3.955 ± 0.331 |

| community assignment accuracy | mean ± sd |
|---|---:|
| head_pool | 1.000 ± 0.000 |
| grouped | 1.000 ± 0.000 |
| clusterwise | 0.859 ± 0.170 |
| mixture | 0.875 ± 0.149 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| local_head_pool_minus_community_ridge | -0.369 | -7.76 |
| local_head_pool_minus_direct_local_head | -2.377 | -19.88 |
| local_head_pool_minus_grouped_clusterwise | 0.000 | nan |
| local_head_pool_minus_mixture_comm_refit | -0.727 | -2.10 |
| local_head_pool_minus_clusterwise_comm_refit | -0.866 | -2.45 |
| grouped_clusterwise_minus_community_ridge | -0.369 | -7.76 |
| grouped_clusterwise_minus_oracle_pool | 0.000 | nan |
| local_head_pool_minus_mixture_comm | -1.962 | -3.90 |
| local_head_pool_minus_clusterwise_comm | -1.758 | -5.28 |
| local_head_pool_minus_node_head_pool | -3.198 | -10.98 |
| local_head_pool_minus_oracle_pool | 0.000 | nan |
| local_head_pool_minus_global_ridge | -3.630 | -34.66 |
| mixture_comm_refit_minus_community_ridge | 0.357 | 0.99 |
| mixture_node_minus_global_ridge | 0.954 | 1.58 |
| node_head_pool_minus_direct_local_head | 0.821 | 3.62 |
| unsigned_head_pool_minus_local_head_pool | 3.349 | 13.19 |
| mixture_mean_minus_global_ridge | -0.196 | -1.40 |

## aligned, 3 labels/community

Train labels: 24. Neighbor mechanism purity: 0.804 ± 0.009.

| method | test MSE |
|---|---:|
| oracle_pool | 0.975 ± 0.988 |
| local_head_pool | 2.283 ± 1.225 |
| grouped_clusterwise | 4.618 ± 3.663 |
| mixture_comm_refit | 4.878 ± 3.627 |
| clusterwise_comm_refit | 3.170 ± 1.072 |
| mixture_comm | 5.184 ± 1.473 |
| clusterwise_comm | 4.221 ± 1.288 |
| node_head_pool | 6.342 ± 2.221 |
| mixture_node | 6.348 ± 0.987 |
| clusterwise_node | 6.494 ± 1.631 |
| community_ridge | 1.676 ± 0.622 |
| direct_local_head | 3.363 ± 0.210 |
| unsigned_head_pool | 5.671 ± 2.167 |
| mixture_mean | 4.832 ± 1.005 |
| global_ridge | 4.443 ± 0.464 |

| community assignment accuracy | mean ± sd |
|---|---:|
| head_pool | 0.781 ± 0.160 |
| grouped | 0.781 ± 0.160 |
| clusterwise | 0.609 ± 0.104 |
| mixture | 0.641 ± 0.156 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| local_head_pool_minus_community_ridge | 0.608 | 1.64 |
| local_head_pool_minus_direct_local_head | -1.080 | -2.51 |
| local_head_pool_minus_grouped_clusterwise | -2.335 | -1.91 |
| local_head_pool_minus_mixture_comm_refit | -2.595 | -2.01 |
| local_head_pool_minus_clusterwise_comm_refit | -0.887 | -3.31 |
| grouped_clusterwise_minus_community_ridge | 2.943 | 2.28 |
| grouped_clusterwise_minus_oracle_pool | 3.643 | 2.81 |
| local_head_pool_minus_mixture_comm | -2.901 | -6.63 |
| local_head_pool_minus_clusterwise_comm | -1.938 | -5.73 |
| local_head_pool_minus_node_head_pool | -4.058 | -5.99 |
| local_head_pool_minus_oracle_pool | 1.309 | 3.49 |
| local_head_pool_minus_global_ridge | -2.160 | -3.93 |
| mixture_comm_refit_minus_community_ridge | 3.203 | 2.34 |
| mixture_node_minus_global_ridge | 1.905 | 6.40 |
| node_head_pool_minus_direct_local_head | 2.978 | 3.60 |
| unsigned_head_pool_minus_local_head_pool | 3.388 | 4.79 |
| mixture_mean_minus_global_ridge | 0.388 | 1.31 |

## aligned, 2 labels/community

Train labels: 16. Neighbor mechanism purity: 0.802 ± 0.009.

| method | test MSE |
|---|---:|
| oracle_pool | 2.312 ± 1.152 |
| local_head_pool | 3.485 ± 1.209 |
| grouped_clusterwise | 6.830 ± 3.870 |
| mixture_comm_refit | 6.053 ± 2.028 |
| clusterwise_comm_refit | 5.295 ± 2.434 |
| mixture_comm | 6.651 ± 2.974 |
| clusterwise_comm | 5.043 ± 1.745 |
| node_head_pool | 5.631 ± 1.480 |
| mixture_node | 7.399 ± 2.748 |
| clusterwise_node | 6.351 ± 1.774 |
| community_ridge | 2.015 ± 0.446 |
| direct_local_head | 3.845 ± 0.434 |
| unsigned_head_pool | 27.669 ± 54.284 |
| mixture_mean | 5.074 ± 0.924 |
| global_ridge | 4.757 ± 0.634 |

| community assignment accuracy | mean ± sd |
|---|---:|
| head_pool | 0.719 ± 0.111 |
| grouped | 0.656 ± 0.174 |
| clusterwise | 0.656 ± 0.174 |
| mixture | 0.641 ± 0.104 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| local_head_pool_minus_community_ridge | 1.470 | 3.28 |
| local_head_pool_minus_direct_local_head | -0.360 | -0.85 |
| local_head_pool_minus_grouped_clusterwise | -3.345 | -2.20 |
| local_head_pool_minus_mixture_comm_refit | -2.568 | -3.00 |
| local_head_pool_minus_clusterwise_comm_refit | -1.810 | -2.10 |
| grouped_clusterwise_minus_community_ridge | 4.815 | 3.34 |
| grouped_clusterwise_minus_oracle_pool | 4.519 | 2.97 |
| local_head_pool_minus_mixture_comm | -3.166 | -3.00 |
| local_head_pool_minus_clusterwise_comm | -1.558 | -3.36 |
| local_head_pool_minus_node_head_pool | -2.145 | -3.56 |
| local_head_pool_minus_oracle_pool | 1.173 | 4.10 |
| local_head_pool_minus_global_ridge | -1.272 | -2.36 |
| mixture_comm_refit_minus_community_ridge | 4.038 | 4.89 |
| mixture_node_minus_global_ridge | 2.641 | 2.54 |
| node_head_pool_minus_direct_local_head | 1.785 | 3.36 |
| unsigned_head_pool_minus_local_head_pool | 24.184 | 1.26 |
| mixture_mean_minus_global_ridge | 0.317 | 1.05 |

## unaligned, 6 labels/community

Train labels: 48. Neighbor mechanism purity: 0.251 ± 0.012.

| method | test MSE |
|---|---:|
| oracle_pool | 0.371 ± 0.152 |
| local_head_pool | 8.766 ± 6.321 |
| grouped_clusterwise | 10.588 ± 5.938 |
| mixture_comm_refit | 6.670 ± 1.537 |
| clusterwise_comm_refit | 6.117 ± 1.238 |
| mixture_comm | 6.213 ± 0.709 |
| clusterwise_comm | 6.896 ± 0.763 |
| node_head_pool | 6.637 ± 1.758 |
| mixture_node | 6.811 ± 1.030 |
| clusterwise_node | 7.152 ± 1.136 |
| community_ridge | 5.380 ± 0.718 |
| direct_local_head | 4.456 ± 0.418 |
| unsigned_head_pool | 8.901 ± 5.822 |
| mixture_mean | 3.590 ± 0.374 |
| global_ridge | 3.990 ± 0.554 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| local_head_pool_minus_community_ridge | 3.386 | 1.62 |
| local_head_pool_minus_direct_local_head | 4.310 | 1.85 |
| local_head_pool_minus_grouped_clusterwise | -1.822 | -1.95 |
| local_head_pool_minus_mixture_comm_refit | 2.095 | 0.87 |
| local_head_pool_minus_clusterwise_comm_refit | 2.649 | 1.15 |
| grouped_clusterwise_minus_community_ridge | 5.208 | 2.64 |
| grouped_clusterwise_minus_oracle_pool | 10.216 | 4.83 |
| local_head_pool_minus_mixture_comm | 2.553 | 1.14 |
| local_head_pool_minus_clusterwise_comm | 1.870 | 0.78 |
| local_head_pool_minus_node_head_pool | 2.129 | 0.84 |
| local_head_pool_minus_oracle_pool | 8.395 | 3.72 |
| local_head_pool_minus_global_ridge | 4.776 | 2.07 |
| mixture_comm_refit_minus_community_ridge | 1.291 | 2.49 |
| mixture_node_minus_global_ridge | 2.821 | 6.76 |
| node_head_pool_minus_direct_local_head | 2.181 | 3.39 |
| unsigned_head_pool_minus_local_head_pool | 0.135 | 0.22 |
| mixture_mean_minus_global_ridge | -0.400 | -3.04 |

## unaligned, 3 labels/community

Train labels: 24. Neighbor mechanism purity: 0.247 ± 0.009.

| method | test MSE |
|---|---:|
| oracle_pool | 1.111 ± 0.754 |
| local_head_pool | 10.926 ± 6.662 |
| grouped_clusterwise | 10.533 ± 2.863 |
| mixture_comm_refit | 8.480 ± 2.016 |
| clusterwise_comm_refit | 7.761 ± 1.686 |
| mixture_comm | 8.665 ± 2.690 |
| clusterwise_comm | 8.603 ± 1.786 |
| node_head_pool | 7.074 ± 2.431 |
| mixture_node | 8.660 ± 2.158 |
| clusterwise_node | 9.012 ± 2.715 |
| community_ridge | 5.325 ± 0.932 |
| direct_local_head | 4.489 ± 0.614 |
| unsigned_head_pool | 8.809 ± 4.550 |
| mixture_mean | 4.996 ± 0.810 |
| global_ridge | 4.683 ± 0.943 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| local_head_pool_minus_community_ridge | 5.601 | 2.38 |
| local_head_pool_minus_direct_local_head | 6.437 | 2.72 |
| local_head_pool_minus_grouped_clusterwise | 0.393 | 0.16 |
| local_head_pool_minus_mixture_comm_refit | 2.446 | 1.25 |
| local_head_pool_minus_clusterwise_comm_refit | 3.165 | 1.48 |
| grouped_clusterwise_minus_community_ridge | 5.208 | 6.49 |
| grouped_clusterwise_minus_oracle_pool | 9.423 | 9.18 |
| local_head_pool_minus_mixture_comm | 2.261 | 0.94 |
| local_head_pool_minus_clusterwise_comm | 2.323 | 1.11 |
| local_head_pool_minus_node_head_pool | 3.852 | 1.50 |
| local_head_pool_minus_oracle_pool | 9.816 | 4.02 |
| local_head_pool_minus_global_ridge | 6.243 | 2.43 |
| mixture_comm_refit_minus_community_ridge | 3.155 | 5.48 |
| mixture_node_minus_global_ridge | 3.977 | 5.00 |
| node_head_pool_minus_direct_local_head | 2.585 | 3.84 |
| unsigned_head_pool_minus_local_head_pool | -2.117 | -0.92 |
| mixture_mean_minus_global_ridge | 0.313 | 0.87 |

## unaligned, 2 labels/community

Train labels: 16. Neighbor mechanism purity: 0.250 ± 0.007.

| method | test MSE |
|---|---:|
| oracle_pool | 1.411 ± 0.252 |
| local_head_pool | 12.998 ± 8.395 |
| grouped_clusterwise | 14.485 ± 6.332 |
| mixture_comm_refit | 12.132 ± 4.968 |
| clusterwise_comm_refit | 9.786 ± 3.362 |
| mixture_comm | 10.005 ± 2.502 |
| clusterwise_comm | 8.282 ± 1.155 |
| node_head_pool | 8.819 ± 4.665 |
| mixture_node | 8.102 ± 2.268 |
| clusterwise_node | 7.777 ± 1.129 |
| community_ridge | 4.930 ± 0.481 |
| direct_local_head | 4.702 ± 0.514 |
| unsigned_head_pool | 29.649 ± 47.313 |
| mixture_mean | 5.408 ± 1.570 |
| global_ridge | 4.946 ± 0.883 |

| comparison (left minus right) | mean diff | t |
|---|---:|---:|
| local_head_pool_minus_community_ridge | 8.068 | 2.76 |
| local_head_pool_minus_direct_local_head | 8.295 | 2.87 |
| local_head_pool_minus_grouped_clusterwise | -1.487 | -0.58 |
| local_head_pool_minus_mixture_comm_refit | 0.866 | 0.38 |
| local_head_pool_minus_clusterwise_comm_refit | 3.211 | 1.08 |
| grouped_clusterwise_minus_community_ridge | 9.556 | 4.43 |
| grouped_clusterwise_minus_oracle_pool | 13.074 | 5.68 |
| local_head_pool_minus_mixture_comm | 2.992 | 1.10 |
| local_head_pool_minus_clusterwise_comm | 4.715 | 1.59 |
| local_head_pool_minus_node_head_pool | 4.178 | 1.19 |
| local_head_pool_minus_oracle_pool | 11.586 | 3.85 |
| local_head_pool_minus_global_ridge | 8.051 | 2.74 |
| mixture_comm_refit_minus_community_ridge | 7.202 | 4.39 |
| mixture_node_minus_global_ridge | 3.156 | 4.84 |
| node_head_pool_minus_direct_local_head | 4.117 | 2.30 |
| unsigned_head_pool_minus_local_head_pool | 16.651 | 1.19 |
| mixture_mean_minus_global_ridge | 0.462 | 1.16 |

