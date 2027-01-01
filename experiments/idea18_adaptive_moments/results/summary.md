# Idea 18 adaptive moment order

Seeds: 8. CPU seconds: 63.4.

## mixed

mean degree 22.014, order purity 0.939, adaptive order accuracy 0.726 ± 0.123, AUROC std/order2 0.944, AUROC skew/order3 0.960

| method | test MSE | mean nodes | variance nodes | skew nodes |
|---|---:|---:|---:|---:|
| fixed_mean | 2.155 ± 0.350 | 0.994 | 2.789 | 2.930 |
| fixed_pna | 1.735 ± 0.422 | 1.360 | 1.449 | 2.646 |
| fixed_full | 1.691 ± 0.368 | 1.461 | 1.511 | 2.193 |
| local_mean | 1.634 ± 0.314 | 0.577 | 2.171 | 2.429 |
| local_pna | 0.908 ± 0.241 | 0.658 | 0.717 | 1.558 |
| local_full | 0.810 ± 0.161 | 0.722 | 0.738 | 1.013 |
| adaptive | 0.796 ± 0.167 | 0.601 | 0.796 | 1.066 |
| oracle | 0.715 ± 0.184 | 0.500 | 0.720 | 1.013 |

- adaptive_minus_fixed_mean: -1.358, t = -13.41, adaptive wins 8/8
- adaptive_minus_fixed_pna: -0.938, t = -8.51, adaptive wins 8/8
- adaptive_minus_fixed_full: -0.895, t = -9.75, adaptive wins 8/8
- adaptive_minus_local_pna: -0.112, t = -2.64, adaptive wins 7/8
- adaptive_minus_local_full: -0.014, t = -1.13, adaptive wins 5/8
- adaptive_minus_oracle: +0.082, t = 4.22, adaptive wins 1/8

local CMI:
- std_order1: 0.076 ± 0.036
- std_order2: 0.524 ± 0.195
- std_order3: 0.073 ± 0.037
- skew_order1: 0.041 ± 0.009
- skew_order2: 0.043 ± 0.015
- skew_order3: 0.583 ± 0.105

## mean

mean degree 22.014, order purity 1.000, adaptive order accuracy 0.842 ± 0.153, AUROC std/order2 nan, AUROC skew/order3 nan

| method | test MSE | mean nodes | variance nodes | skew nodes |
|---|---:|---:|---:|---:|
| fixed_mean | 0.090 ± 0.012 | 0.090 | nan | nan |
| fixed_pna | 0.091 ± 0.012 | 0.091 | nan | nan |
| fixed_full | 0.091 ± 0.013 | 0.091 | nan | nan |
| local_mean | 0.161 ± 0.067 | 0.161 | nan | nan |
| local_pna | 0.191 ± 0.068 | 0.191 | nan | nan |
| local_full | 0.199 ± 0.097 | 0.199 | nan | nan |
| adaptive | 0.181 ± 0.077 | 0.181 | nan | nan |
| oracle | 0.161 ± 0.067 | 0.161 | nan | nan |

- adaptive_minus_fixed_mean: +0.091, t = 3.82, adaptive wins 0/8
- adaptive_minus_fixed_pna: +0.090, t = 3.80, adaptive wins 0/8
- adaptive_minus_fixed_full: +0.090, t = 3.81, adaptive wins 0/8
- adaptive_minus_local_pna: -0.010, t = -0.66, adaptive wins 7/8
- adaptive_minus_local_full: -0.018, t = -1.97, adaptive wins 8/8
- adaptive_minus_oracle: +0.020, t = 1.30, adaptive wins 2/8

local CMI:
- std_order1: 0.019 ± 0.004
- std_order2: nan ± nan
- std_order3: nan ± nan
- skew_order1: 0.019 ± 0.004
- skew_order2: nan ± nan
- skew_order3: nan ± nan

## variance

mean degree 22.014, order purity 1.000, adaptive order accuracy 0.879 ± 0.092, AUROC std/order2 nan, AUROC skew/order3 nan

| method | test MSE | mean nodes | variance nodes | skew nodes |
|---|---:|---:|---:|---:|
| fixed_mean | 2.451 ± 0.559 | nan | 2.451 | nan |
| fixed_pna | 0.091 ± 0.012 | nan | 0.091 | nan |
| fixed_full | 0.091 ± 0.012 | nan | 0.091 | nan |
| local_mean | 2.111 ± 0.395 | nan | 2.111 | nan |
| local_pna | 0.295 ± 0.060 | nan | 0.295 | nan |
| local_full | 0.300 ± 0.036 | nan | 0.300 | nan |
| adaptive | 0.284 ± 0.055 | nan | 0.284 | nan |
| oracle | 0.280 ± 0.054 | nan | 0.280 | nan |

- adaptive_minus_fixed_mean: -2.167, t = -10.99, adaptive wins 8/8
- adaptive_minus_fixed_pna: +0.193, t = 10.72, adaptive wins 0/8
- adaptive_minus_fixed_full: +0.193, t = 10.62, adaptive wins 0/8
- adaptive_minus_local_pna: -0.011, t = -0.61, adaptive wins 6/8
- adaptive_minus_local_full: -0.016, t = -1.48, adaptive wins 4/8
- adaptive_minus_oracle: +0.003, t = 0.42, adaptive wins 2/8

local CMI:
- std_order1: nan ± nan
- std_order2: 1.609 ± 0.091
- std_order3: nan ± nan
- skew_order1: nan ± nan
- skew_order2: 0.019 ± 0.004
- skew_order3: nan ± nan

## skew

mean degree 22.014, order purity 1.000, adaptive order accuracy 1.000 ± 0.000, AUROC std/order2 nan, AUROC skew/order3 nan

| method | test MSE | mean nodes | variance nodes | skew nodes |
|---|---:|---:|---:|---:|
| fixed_mean | 2.613 ± 0.533 | nan | nan | 2.613 |
| fixed_pna | 0.747 ± 0.101 | nan | nan | 0.747 |
| fixed_full | 0.091 ± 0.013 | nan | nan | 0.091 |
| local_mean | 2.367 ± 0.514 | nan | nan | 2.367 |
| local_pna | 0.996 ± 0.202 | nan | nan | 0.996 |
| local_full | 0.323 ± 0.079 | nan | nan | 0.323 |
| adaptive | 0.323 ± 0.079 | nan | nan | 0.323 |
| oracle | 0.323 ± 0.079 | nan | nan | 0.323 |

- adaptive_minus_fixed_mean: -2.291, t = -13.02, adaptive wins 8/8
- adaptive_minus_fixed_pna: -0.424, t = -9.39, adaptive wins 8/8
- adaptive_minus_fixed_full: +0.232, t = 8.83, adaptive wins 0/8
- adaptive_minus_local_pna: -0.673, t = -12.03, adaptive wins 8/8
- adaptive_minus_local_full: +0.000, t = 0.00, adaptive wins 0/8
- adaptive_minus_oracle: +0.000, t = 0.00, adaptive wins 0/8

local CMI:
- std_order1: nan ± nan
- std_order2: nan ± nan
- std_order3: 0.034 ± 0.008
- skew_order1: nan ± nan
- skew_order2: nan ± nan
- skew_order3: 1.675 ± 0.074

## random

mean degree 22.014, order purity 0.332, adaptive order accuracy 0.330 ± 0.023, AUROC std/order2 0.500, AUROC skew/order3 0.475

| method | test MSE | mean nodes | variance nodes | skew nodes |
|---|---:|---:|---:|---:|
| fixed_mean | 2.257 ± 0.356 | 1.403 | 2.726 | 2.655 |
| fixed_pna | 1.809 ± 0.114 | 1.780 | 1.790 | 1.931 |
| fixed_full | 1.741 ± 0.120 | 1.945 | 1.751 | 1.606 |
| local_mean | 2.217 ± 0.284 | 1.884 | 2.375 | 2.430 |
| local_pna | 1.898 ± 0.199 | 2.082 | 1.621 | 2.044 |
| local_full | 1.925 ± 0.177 | 2.455 | 1.722 | 1.669 |
| adaptive | 2.018 ± 0.216 | 2.442 | 1.909 | 1.784 |
| oracle | 1.639 ± 0.114 | 1.691 | 1.591 | 1.655 |

- adaptive_minus_fixed_mean: -0.239, t = -1.97, adaptive wins 6/8
- adaptive_minus_fixed_pna: +0.209, t = 3.80, adaptive wins 1/8
- adaptive_minus_fixed_full: +0.278, t = 5.04, adaptive wins 0/8
- adaptive_minus_local_pna: +0.120, t = 3.91, adaptive wins 1/8
- adaptive_minus_local_full: +0.094, t = 1.91, adaptive wins 0/8
- adaptive_minus_oracle: +0.379, t = 6.27, adaptive wins 0/8

local CMI:
- std_order1: 0.073 ± 0.028
- std_order2: 0.075 ± 0.026
- std_order3: 0.071 ± 0.029
- skew_order1: 0.120 ± 0.041
- skew_order2: 0.122 ± 0.034
- skew_order3: 0.131 ± 0.038

