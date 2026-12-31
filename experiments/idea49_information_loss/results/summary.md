# Idea 49 information-loss experiment

Seeds: 8. CPU seconds: 380.4.
Graph: stochastic block model, 512 nodes, no coordinates.

## signed_pairwise

Mean degree 20.723 ± 0.182. 1-hop purity 0.916 ± 0.003.

| method | test MSE |
|---|---:|
| mean_gnn | 2.667 ± 0.325 |
| hop2_mean | 2.666 ± 0.333 |
| pna | 2.659 ± 0.312 |
| pna_2hop | 2.667 ± 0.335 |
| nonlinear_mean_gnn | 2.681 ± 0.297 |
| global_pairwise | 2.580 ± 0.356 |
| local_std_head | 2.451 ± 0.302 |
| local_pairwise_head | 1.034 ± 0.094 |
| local_bank_head | 1.132 ± 0.163 |
| detected_repair | 1.133 ± 0.220 |

| score | mean |
|---|---:|
| local CMI std | 0.026 ± 0.009 |
| local CMI min | 0.023 ± 0.006 |
| local CMI max | 0.022 ± 0.007 |
| local CMI pairwise | 0.377 ± 0.026 |
| local CMI noise | 0.016 ± 0.007 |
| global CMI std | 0.005 ± 0.006 |
| global CMI min | 0.003 ± 0.003 |
| global CMI max | 0.003 ± 0.003 |
| global CMI pairwise | 0.010 ± 0.011 |
| selection accuracy | 0.791 ± 0.038 |
| repair rate | 0.920 ± 0.076 |
| pairwise slope sign acc | 0.927 ± 0.023 |

| contrast | mean diff | t |
|---|---:|---:|
| repair_minus_mean | -1.534 | -15.52 |
| repair_minus_pna | -1.526 | -16.58 |
| repair_minus_pna2 | -1.534 | -15.65 |
| repair_minus_nonlinear | -1.548 | -16.21 |
| repair_minus_bank | 0.000 | 0.01 |
| bank_minus_pna | -1.526 | -16.89 |
| pair_head_minus_pna | -1.625 | -17.51 |

## moment

Mean degree 20.723 ± 0.182. 1-hop purity 0.916 ± 0.003.

| method | test MSE |
|---|---:|
| mean_gnn | 2.651 ± 0.347 |
| hop2_mean | 2.602 ± 0.388 |
| pna | 0.099 ± 0.010 |
| pna_2hop | 0.100 ± 0.009 |
| nonlinear_mean_gnn | 2.497 ± 0.412 |
| global_pairwise | 2.627 ± 0.334 |
| local_std_head | 0.165 ± 0.022 |
| local_pairwise_head | 2.395 ± 0.251 |
| local_bank_head | 0.195 ± 0.032 |
| detected_repair | 0.167 ± 0.023 |

| score | mean |
|---|---:|
| local CMI std | 1.551 ± 0.072 |
| local CMI min | 0.209 ± 0.036 |
| local CMI max | 0.217 ± 0.052 |
| local CMI pairwise | 0.022 ± 0.006 |
| local CMI noise | 0.016 ± 0.004 |
| global CMI std | 1.580 ± 0.069 |
| global CMI min | 0.201 ± 0.036 |
| global CMI max | 0.199 ± 0.046 |
| global CMI pairwise | 0.003 ± 0.005 |
| selection accuracy | 0.999 ± 0.003 |
| repair rate | 0.999 ± 0.003 |

| contrast | mean diff | t |
|---|---:|---:|
| repair_minus_mean | -2.485 | -19.47 |
| repair_minus_pna | 0.067 | 7.27 |
| repair_minus_pna2 | 0.067 | 7.14 |
| repair_minus_nonlinear | -2.331 | -15.55 |
| repair_minus_bank | -0.028 | -2.87 |
| bank_minus_pna | 0.095 | 7.14 |
| pair_head_minus_pna | 2.296 | 25.33 |

## mean

Mean degree 20.723 ± 0.182. 1-hop purity 0.916 ± 0.003.

| method | test MSE |
|---|---:|
| mean_gnn | 0.098 ± 0.008 |
| hop2_mean | 0.098 ± 0.008 |
| pna | 0.098 ± 0.008 |
| pna_2hop | 0.099 ± 0.008 |
| nonlinear_mean_gnn | 0.111 ± 0.010 |
| global_pairwise | 0.099 ± 0.008 |
| local_std_head | 0.113 ± 0.010 |
| local_pairwise_head | 0.113 ± 0.010 |
| local_bank_head | 0.133 ± 0.017 |
| detected_repair | 0.101 ± 0.006 |

| score | mean |
|---|---:|
| local CMI std | 0.015 ± 0.005 |
| local CMI min | 0.018 ± 0.006 |
| local CMI max | 0.016 ± 0.006 |
| local CMI pairwise | 0.017 ± 0.006 |
| local CMI noise | 0.017 ± 0.005 |
| global CMI std | 0.003 ± 0.002 |
| global CMI min | 0.004 ± 0.005 |
| global CMI max | 0.003 ± 0.004 |
| global CMI pairwise | 0.003 ± 0.003 |
| selection accuracy | 0.990 ± 0.017 |
| repair rate | 0.010 ± 0.017 |

| contrast | mean diff | t |
|---|---:|---:|
| repair_minus_mean | 0.003 | 0.90 |
| repair_minus_pna | 0.003 | 0.91 |
| repair_minus_pna2 | 0.002 | 0.79 |
| repair_minus_nonlinear | -0.010 | -2.54 |
| repair_minus_bank | -0.032 | -5.33 |
| bank_minus_pna | 0.035 | 5.29 |
| pair_head_minus_pna | 0.015 | 3.76 |

## mixed

Mean degree 20.723 ± 0.182. 1-hop purity 0.916 ± 0.003.

| method | test MSE |
|---|---:|
| mean_gnn | 2.138 ± 0.443 |
| hop2_mean | 2.110 ± 0.405 |
| pna | 2.097 ± 0.399 |
| pna_2hop | 2.081 ± 0.335 |
| nonlinear_mean_gnn | 2.098 ± 0.409 |
| global_pairwise | 2.026 ± 0.323 |
| local_std_head | 1.630 ± 0.181 |
| local_pairwise_head | 0.805 ± 0.116 |
| local_bank_head | 0.890 ± 0.111 |
| detected_repair | 0.930 ± 0.171 |

| score | mean |
|---|---:|
| local CMI std | 0.021 ± 0.007 |
| local CMI min | 0.022 ± 0.005 |
| local CMI max | 0.023 ± 0.007 |
| local CMI pairwise | 0.187 ± 0.041 |
| local CMI noise | 0.019 ± 0.006 |
| global CMI std | 0.004 ± 0.005 |
| global CMI min | 0.003 ± 0.003 |
| global CMI max | 0.004 ± 0.004 |
| global CMI pairwise | 0.014 ± 0.016 |
| selection accuracy | 0.701 ± 0.059 |
| repair rate | 0.928 ± 0.135 |
| pairwise slope sign acc | 0.943 ± 0.061 |
| AUROC pairwise CMI | 0.822 ± 0.065 |
| AUROC noise CMI | 0.543 ± 0.125 |

| contrast | mean diff | t |
|---|---:|---:|
| repair_minus_mean | -1.207 | -10.54 |
| repair_minus_pna | -1.167 | -12.10 |
| repair_minus_pna2 | -1.150 | -14.97 |
| repair_minus_nonlinear | -1.168 | -11.42 |
| repair_minus_bank | 0.041 | 0.78 |
| bank_minus_pna | -1.208 | -8.59 |
| pair_head_minus_pna | -1.293 | -9.25 |

