# Idea 83 experiment summary

seeds: 8
elapsed_sec: 34.0

## attribute_knn/agree

| method | test MSE |
|---|---:|
| global_ridge | 2.7750 ± 0.1494 |
| given_graph_linear_head | 0.2545 ± 0.0227 |
| attribute_knn_linear_head | 0.2252 ± 0.0176 |
| relationship_link_linear_head | 0.2683 ± 0.0470 |
| relationship_group_linear_head | 0.2854 ± 0.1177 |
| attribute_group_linear_head | 0.2126 ± 0.0210 |
| unsigned_dependence_link | 3.0896 ± 0.1409 |
| shuffled_relationship_link | 3.0869 ± 0.2907 |
| oracle_mechanism_group | 0.2088 ± 0.0177 |
| given_graph_label_mean | 0.3678 ± 0.0279 |
| attribute_label_mean | 0.4971 ± 0.0254 |
| relationship_label_mean | 2.9136 ± 0.1566 |

| neighborhood | mechanism purity |
|---|---:|
| given_graph | 1.000 ± 0.001 |
| attribute | 0.999 ± 0.001 |
| relationship | 0.990 ± 0.005 |
| unsigned_dependence | 0.514 ± 0.016 |
| shuffled_relationship | 0.517 ± 0.015 |

fingerprint sign accuracy: 0.979 ± 0.008

- attribute_minus_relationship_link: delta -0.0431 ± 0.0382, t = -3.19
- given_graph_minus_relationship_link: delta -0.0138 ± 0.0339, t = -1.15
- attribute_minus_relationship_group: delta -0.0602 ± 0.1079, t = -1.58
- given_graph_minus_relationship_group: delta -0.0309 ± 0.1051, t = -0.83
- shuffled_minus_relationship_link: delta 2.8186 ± 0.3118, t = 25.57

## attribute_knn/disagree

| method | test MSE |
|---|---:|
| global_ridge | 2.8135 ± 0.2957 |
| given_graph_linear_head | 3.8428 ± 0.4663 |
| attribute_knn_linear_head | 3.0353 ± 0.3925 |
| relationship_link_linear_head | 3.0687 ± 0.2889 |
| relationship_group_linear_head | 2.8213 ± 0.3054 |
| attribute_group_linear_head | 2.8050 ± 0.3273 |
| unsigned_dependence_link | 3.1737 ± 0.4583 |
| shuffled_relationship_link | 3.1706 ± 0.3239 |
| oracle_mechanism_group | 0.2044 ± 0.0113 |
| given_graph_label_mean | 3.0659 ± 0.3373 |
| attribute_label_mean | 2.8342 ± 0.3149 |
| relationship_label_mean | 2.9481 ± 0.2183 |

| neighborhood | mechanism purity |
|---|---:|
| given_graph | 0.516 ± 0.015 |
| attribute | 0.515 ± 0.011 |
| relationship | 0.515 ± 0.010 |
| unsigned_dependence | 0.514 ± 0.010 |
| shuffled_relationship | 0.512 ± 0.010 |

fingerprint sign accuracy: 0.512 ± 0.021

- attribute_minus_relationship_link: delta -0.0334 ± 0.2570, t = -0.37
- given_graph_minus_relationship_link: delta 0.7741 ± 0.2740, t = 7.99
- attribute_minus_relationship_group: delta 0.2140 ± 0.1818, t = 3.33
- given_graph_minus_relationship_group: delta 1.0215 ± 0.2104, t = 13.73
- shuffled_minus_relationship_link: delta 0.1019 ± 0.2104, t = 1.37

## latent_knn/agree

| method | test MSE |
|---|---:|
| global_ridge | 2.8022 ± 0.2087 |
| given_graph_linear_head | 0.3320 ± 0.0448 |
| attribute_knn_linear_head | 0.2112 ± 0.0106 |
| relationship_link_linear_head | 0.2199 ± 0.0093 |
| relationship_group_linear_head | 0.1998 ± 0.0101 |
| attribute_group_linear_head | 0.1982 ± 0.0110 |
| unsigned_dependence_link | 3.0363 ± 0.2648 |
| shuffled_relationship_link | 3.0433 ± 0.3017 |
| oracle_mechanism_group | 0.1982 ± 0.0110 |
| given_graph_label_mean | 3.1199 ± 0.1527 |
| attribute_label_mean | 0.4758 ± 0.0461 |
| relationship_label_mean | 2.8770 ± 0.1968 |

| neighborhood | mechanism purity |
|---|---:|
| given_graph | 1.000 ± 0.000 |
| attribute | 1.000 ± 0.000 |
| relationship | 0.999 ± 0.002 |
| unsigned_dependence | 0.532 ± 0.007 |
| shuffled_relationship | 0.543 ± 0.014 |

fingerprint sign accuracy: 0.998 ± 0.004

- attribute_minus_relationship_link: delta -0.0087 ± 0.0093, t = -2.66
- given_graph_minus_relationship_link: delta 0.1121 ± 0.0496, t = 6.39
- attribute_minus_relationship_group: delta 0.0114 ± 0.0093, t = 3.46
- given_graph_minus_relationship_group: delta 0.1322 ± 0.0510, t = 7.33
- shuffled_minus_relationship_link: delta 2.8234 ± 0.3008, t = 26.55

## latent_knn/disagree

| method | test MSE |
|---|---:|
| global_ridge | 2.9390 ± 0.1370 |
| given_graph_linear_head | 0.3237 ± 0.0214 |
| attribute_knn_linear_head | 3.0854 ± 0.2241 |
| relationship_link_linear_head | 0.2342 ± 0.0208 |
| relationship_group_linear_head | 0.2257 ± 0.0482 |
| attribute_group_linear_head | 2.8884 ± 0.1582 |
| unsigned_dependence_link | 3.0480 ± 0.2647 |
| shuffled_relationship_link | 2.9337 ± 0.2080 |
| oracle_mechanism_group | 0.2143 ± 0.0189 |
| given_graph_label_mean | 3.2877 ± 0.1488 |
| attribute_label_mean | 2.9173 ± 0.1832 |
| relationship_label_mean | 3.0318 ± 0.1585 |

| neighborhood | mechanism purity |
|---|---:|
| given_graph | 1.000 ± 0.000 |
| attribute | 0.522 ± 0.024 |
| relationship | 1.000 ± 0.000 |
| unsigned_dependence | 0.546 ± 0.016 |
| shuffled_relationship | 0.551 ± 0.012 |

fingerprint sign accuracy: 1.000 ± 0.001

- attribute_minus_relationship_link: delta 2.8512 ± 0.2134, t = 37.78
- given_graph_minus_relationship_link: delta 0.0895 ± 0.0211, t = 12.01
- attribute_minus_relationship_group: delta 2.8597 ± 0.2015, t = 40.15
- given_graph_minus_relationship_group: delta 0.0980 ± 0.0410, t = 6.76
- shuffled_minus_relationship_link: delta 2.6994 ± 0.2019, t = 37.81

## latent_knn/scale_confound

| method | test MSE |
|---|---:|
| global_ridge | 0.2118 ± 0.0135 |
| given_graph_linear_head | 0.3207 ± 0.0290 |
| attribute_knn_linear_head | 0.2212 ± 0.0137 |
| relationship_link_linear_head | 0.2257 ± 0.0141 |
| relationship_group_linear_head | 0.2129 ± 0.0133 |
| attribute_group_linear_head | 0.2126 ± 0.0139 |
| unsigned_dependence_link | 0.2313 ± 0.0122 |
| shuffled_relationship_link | 0.2289 ± 0.0121 |
| oracle_mechanism_group | 0.2118 ± 0.0135 |
| given_graph_label_mean | 5.7314 ± 0.8698 |
| attribute_label_mean | 1.1235 ± 0.1453 |
| relationship_label_mean | 5.3068 ± 0.8119 |

| neighborhood | mechanism purity |
|---|---:|
| given_graph | 1.000 ± 0.000 |
| attribute | 1.000 ± 0.000 |
| relationship | 1.000 ± 0.000 |
| unsigned_dependence | 1.000 ± 0.000 |
| shuffled_relationship | 1.000 ± 0.000 |

fingerprint sign accuracy: 0.996 ± 0.008

- attribute_minus_relationship_link: delta -0.0045 ± 0.0042, t = -3.05
- given_graph_minus_relationship_link: delta 0.0950 ± 0.0236, t = 11.37
- attribute_minus_relationship_group: delta 0.0083 ± 0.0024, t = 9.80
- given_graph_minus_relationship_group: delta 0.1078 ± 0.0246, t = 12.38
- shuffled_minus_relationship_link: delta 0.0032 ± 0.0048, t = 1.89

- scale alignment unsigned_dependence: 0.209 ± 0.117
- scale alignment signed_slope_magnitude: 0.082 ± 0.056

## sbm/agree

| method | test MSE |
|---|---:|
| global_ridge | 2.8951 ± 0.1786 |
| given_graph_linear_head | 0.3153 ± 0.0197 |
| attribute_knn_linear_head | 0.2125 ± 0.0168 |
| relationship_link_linear_head | 0.2201 ± 0.0085 |
| relationship_group_linear_head | 0.2029 ± 0.0115 |
| attribute_group_linear_head | 0.2016 ± 0.0123 |
| unsigned_dependence_link | 2.9102 ± 0.2285 |
| shuffled_relationship_link | 2.9022 ± 0.3431 |
| oracle_mechanism_group | 0.2015 ± 0.0123 |
| given_graph_label_mean | 3.2976 ± 0.2018 |
| attribute_label_mean | 0.5190 ± 0.0589 |
| relationship_label_mean | 2.9974 ± 0.2056 |

| neighborhood | mechanism purity |
|---|---:|
| given_graph | 1.000 ± 0.000 |
| attribute | 1.000 ± 0.000 |
| relationship | 1.000 ± 0.000 |
| unsigned_dependence | 0.567 ± 0.025 |
| shuffled_relationship | 0.565 ± 0.022 |

fingerprint sign accuracy: 1.000 ± 0.001

- attribute_minus_relationship_link: delta -0.0076 ± 0.0109, t = -1.97
- given_graph_minus_relationship_link: delta 0.0951 ± 0.0128, t = 21.02
- attribute_minus_relationship_group: delta 0.0096 ± 0.0112, t = 2.44
- given_graph_minus_relationship_group: delta 0.1124 ± 0.0136, t = 23.39
- shuffled_minus_relationship_link: delta 2.6821 ± 0.3409, t = 22.25

## sbm/disagree

| method | test MSE |
|---|---:|
| global_ridge | 2.8002 ± 0.1387 |
| given_graph_linear_head | 0.3327 ± 0.0666 |
| attribute_knn_linear_head | 2.9773 ± 0.2235 |
| relationship_link_linear_head | 0.2393 ± 0.0365 |
| relationship_group_linear_head | 0.2110 ± 0.0184 |
| attribute_group_linear_head | 2.7789 ± 0.1057 |
| unsigned_dependence_link | 2.7110 ± 0.1239 |
| shuffled_relationship_link | 2.7403 ± 0.2328 |
| oracle_mechanism_group | 0.2110 ± 0.0185 |
| given_graph_label_mean | 3.1304 ± 0.1343 |
| attribute_label_mean | 2.7952 ± 0.1157 |
| relationship_label_mean | 2.8909 ± 0.1504 |

| neighborhood | mechanism purity |
|---|---:|
| given_graph | 1.000 ± 0.000 |
| attribute | 0.508 ± 0.010 |
| relationship | 1.000 ± 0.001 |
| unsigned_dependence | 0.556 ± 0.014 |
| shuffled_relationship | 0.560 ± 0.010 |

fingerprint sign accuracy: 0.998 ± 0.004

- attribute_minus_relationship_link: delta 2.7380 ± 0.2153, t = 35.96
- given_graph_minus_relationship_link: delta 0.0934 ± 0.0525, t = 5.04
- attribute_minus_relationship_group: delta 2.7663 ± 0.2215, t = 35.32
- given_graph_minus_relationship_group: delta 0.1217 ± 0.0551, t = 6.25
- shuffled_minus_relationship_link: delta 2.5010 ± 0.2122, t = 33.34

## sbm_leaky/disagree

| method | test MSE |
|---|---:|
| global_ridge | 2.7937 ± 0.2078 |
| given_graph_linear_head | 1.0363 ± 0.0992 |
| attribute_knn_linear_head | 3.0505 ± 0.3001 |
| relationship_link_linear_head | 0.6095 ± 0.1262 |
| relationship_group_linear_head | 0.6467 ± 0.1649 |
| attribute_group_linear_head | 2.7632 ± 0.2354 |
| unsigned_dependence_link | 3.1356 ± 0.2474 |
| shuffled_relationship_link | 3.2030 ± 0.3005 |
| oracle_mechanism_group | 0.2001 ± 0.0186 |
| given_graph_label_mean | 3.1706 ± 0.1995 |
| attribute_label_mean | 2.8425 ± 0.2257 |
| relationship_label_mean | 2.9213 ± 0.1717 |

| neighborhood | mechanism purity |
|---|---:|
| given_graph | 0.841 ± 0.007 |
| attribute | 0.514 ± 0.016 |
| relationship | 0.934 ± 0.008 |
| unsigned_dependence | 0.515 ± 0.014 |
| shuffled_relationship | 0.516 ± 0.013 |

fingerprint sign accuracy: 0.942 ± 0.011

- attribute_minus_relationship_link: delta 2.4410 ± 0.2792, t = 24.72
- given_graph_minus_relationship_link: delta 0.4268 ± 0.0982, t = 12.29
- attribute_minus_relationship_group: delta 2.4038 ± 0.3037, t = 22.39
- given_graph_minus_relationship_group: delta 0.3896 ± 0.1275, t = 8.65
- shuffled_minus_relationship_link: delta 2.5934 ± 0.3013, t = 24.35
