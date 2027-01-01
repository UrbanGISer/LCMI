# Idea 46 identifiability constructions

Seeds: 8. Non-spatial graph windows. No coordinates.
These numbers check rank, overlap, purity, and observational equivalence.
They are not a Laplacian slope-RMSE comparison.

## shared_linear

| quantity | mean | sd | min | max |
|---|---:|---:|---:|---:|
| rank_left | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| rank_right | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| rank_overlap | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| slope_left | 1.2817 | 0.0586 | 1.2019 | 1.3577 |
| slope_right | 1.2754 | 0.1031 | 1.1494 | 1.4183 |
| coef_gap | 0.1515 | 0.0716 | 0.0668 | 0.2776 |
| overlap_pred_rmse | 0.1207 | 0.0710 | 0.0561 | 0.2759 |
| cmi_left | 1.3299 | 0.2619 | 1.0443 | 1.7195 |
| cmi_right | 1.2587 | 0.1935 | 1.0353 | 1.5508 |

## disjoint_support

| quantity | mean | sd | min | max |
|---|---:|---:|---:|---:|
| rank_left | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| rank_right | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| slope_left | -0.6269 | 0.1173 | -0.8126 | -0.5079 |
| slope_right | 2.6315 | 0.2095 | 2.3068 | 2.9105 |
| slope_gap | 3.2584 | 0.1740 | 2.9847 | 3.5066 |
| proj_slope_left | -0.5900 | 0.1768 | -0.8373 | -0.3461 |
| proj_slope_right | 2.5467 | 0.1920 | 2.1786 | 2.8198 |
| support_overlap_frac | 0.0125 | 0.0134 | 0.0000 | 0.0250 |
| cmi_left | 0.2027 | 0.0851 | 0.1315 | 0.4039 |
| cmi_right | 1.1159 | 0.1768 | 0.8806 | 1.3728 |
| gap_nodes | 3.0000 | 1.3093 | 1.0000 | 5.0000 |
| obs_match_outside_gap | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## rank_deficient_overlap

| quantity | mean | sd | min | max |
|---|---:|---:|---:|---:|
| rank_left | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| rank_right | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| rank_overlap | 2.0000 | 0.0000 | 2.0000 | 2.0000 |
| x2_left | -0.8517 | 0.1652 | -1.1808 | -0.6632 |
| x2_right | -0.7956 | 0.0935 | -0.9704 | -0.6981 |
| x2_gap | 0.1226 | 0.1490 | 0.0069 | 0.4827 |
| overlap_pred_gap_max | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| overlap_constraint_rank | 2.0000 | 0.0000 | 2.0000 | 2.0000 |

## rank_deficient_window

| quantity | mean | sd | min | max |
|---|---:|---:|---:|---:|
| rank_left | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| rank_right | 2.0000 | 0.0000 | 2.0000 | 2.0000 |
| rank_overlap | 2.0000 | 0.0000 | 2.0000 | 2.0000 |
| x2_left | -0.7913 | 0.1448 | -0.9333 | -0.4903 |
| x2_right_min_norm | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| right_pred_gap_max | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| overlap_pred_gap_max | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| obs_rank | 5.0000 | 0.0000 | 5.0000 | 5.0000 |
| obs_nullity | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| assumed_equality_rank | 6.0000 | 0.0000 | 6.0000 | 6.0000 |
| assumed_equality_nullity | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## mixed_window

| quantity | mean | sd | min | max |
|---|---:|---:|---:|---:|
| rank_mixed | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| mixed_slope | -0.0332 | 0.2556 | -0.3265 | 0.4077 |
| pure_pos_slope | 1.2798 | 0.1188 | 1.1601 | 1.4581 |
| pure_neg_slope | -0.7972 | 0.0898 | -0.8843 | -0.6198 |
| mixed_cmi | 0.0237 | 0.0220 | 0.0010 | 0.0576 |
| purity | 0.5000 | 0.0000 | 0.5000 | 0.5000 |

## unsigned_cmi

| quantity | mean | sd | min | max |
|---|---:|---:|---:|---:|
| slope_pos | 1.2552 | 0.0833 | 1.0883 | 1.3631 |
| slope_neg | -1.2339 | 0.0810 | -1.3789 | -1.1483 |
| cmi_pos | 1.3432 | 0.1034 | 1.1591 | 1.4766 |
| cmi_neg | 1.2389 | 0.1289 | 1.0530 | 1.4232 |
| cmi_gap | 0.1043 | 0.0966 | 0.0262 | 0.2558 |
| sign_from_cmi | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## propagation

| quantity | mean | sd | min | max |
|---|---:|---:|---:|---:|
| rank_w1 | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| rank_w2 | 2.0000 | 0.0000 | 2.0000 | 2.0000 |
| rank_w3 | 3.0000 | 0.0000 | 3.0000 | 3.0000 |
| rank_ov12 | 2.0000 | 0.0000 | 2.0000 | 2.0000 |
| rank_ov23 | 2.0000 | 0.0000 | 2.0000 | 2.0000 |
| obs_rank | 8.0000 | 0.0000 | 8.0000 | 8.0000 |
| obs_nullity | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| overlap_constraint_rank | 4.0000 | 0.0000 | 4.0000 | 4.0000 |
| w2_x2_slope | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| w2_free_pred_rmse | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| x2_sd_w2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

