# Idea 58 minimal graph repair

seeds: 8
n: 400

## Repair

| method | test MSE | slope RMSE | sign acc | edges |
|---|---:|---:|---:|---:|
| clean SBM | 0.403 ± 0.126 | 0.393 ± 0.073 | 0.975 ± 0.021 | 4448.1 ± 63.8 |
| corrupted | 1.052 ± 0.342 | 0.814 ± 0.089 | 0.835 ± 0.046 | 6075.9 ± 89.2 |
| local-head repair | 0.916 ± 0.343 | 0.796 ± 0.147 | 0.843 ± 0.050 | 2688.9 ± 1111.6 |
| residual-signature repair | 1.031 ± 0.424 | 0.834 ± 0.164 | 0.830 ± 0.054 | 2433.2 ± 647.9 |
| random deletion | 1.270 ± 0.309 | 0.937 ± 0.093 | 0.751 ± 0.096 | 2688.9 ± 1111.6 |
| resistance sparsification | 1.223 ± 0.297 | 0.954 ± 0.105 | 0.729 ± 0.078 | 2688.9 ± 1111.6 |
| feature spanning tree | 1.786 ± 0.392 | 1.684 ± 0.324 | 0.522 ± 0.053 | 399.0 ± 0.0 |
| common-neighbor repair | 0.612 ± 0.169 | 0.576 ± 0.088 | 0.936 ± 0.018 | 2659.9 ± 753.6 |
| oracle within-block | 0.204 ± 0.031 | 0.136 ± 0.015 | 1.000 ± 0.000 | 3379.5 ± 40.5 |

## Repair ranking of cross-block edges

- local-head AUROC: 0.700 ± 0.030
- local-head precision@n_cross: 0.618 ± 0.028
- residual-signature AUROC: 0.723 ± 0.024
- residual-signature precision@n_cross: 0.631 ± 0.024
- common-neighbor AUROC: 0.747 ± 0.009
- common-neighbor precision@n_cross: 0.592 ± 0.017

## Paired repair differences (local-head minus baseline; negative MSE/slope is better)

- vs random: MSE diff -0.354, t=-3.74; slope diff -0.141, t=-4.32
- vs resistance: MSE diff -0.307, t=-2.53; slope diff -0.157, t=-4.09
- vs spanning_tree: MSE diff -0.870, t=-6.26; slope diff -0.887, t=-7.38
- vs common_neighbor: MSE diff 0.304, t=2.70; slope diff 0.220, t=6.66
- vs signature: MSE diff -0.115, t=-1.71; slope diff -0.038, t=-1.76
- vs corrupt: MSE diff -0.136, t=-2.07; slope diff -0.018, t=-0.70

## Sparsify clean graph

| method | test MSE | slope RMSE | sign acc | edges |
|---|---:|---:|---:|---:|
| clean SBM | 0.403 ± 0.126 | 0.393 ± 0.073 | 0.975 ± 0.021 | 4448.1 ± 63.8 |
| local-head minimal preserve | 0.403 ± 0.126 | 0.393 ± 0.073 | 0.975 ± 0.021 | 4448.1 ± 63.8 |
| random own preserve | 0.413 ± 0.136 | 0.396 ± 0.073 | 0.975 ± 0.021 | 4365.2 ± 190.7 |
| resistance own preserve | 0.396 ± 0.129 | 0.392 ± 0.072 | 0.975 ± 0.021 | 4364.2 ± 109.0 |
| random matched | 0.403 ± 0.126 | 0.393 ± 0.073 | 0.975 ± 0.021 | 4448.1 ± 63.8 |
| resistance matched | 0.403 ± 0.126 | 0.393 ± 0.073 | 0.975 ± 0.021 | 4448.1 ± 63.8 |
| feature spanning tree | 1.262 ± 0.221 | 1.200 ± 0.148 | 0.636 ± 0.039 | 399.0 ± 0.0 |

## Fixed-budget sparsification curve

### keep fraction 0.3

- head: MSE 0.490 ± 0.131; slope 0.553 ± 0.080
- random: MSE 0.466 ± 0.113; slope 0.476 ± 0.087
- resistance: MSE 0.424 ± 0.076; slope 0.467 ± 0.061

### keep fraction 0.5

- head: MSE 0.343 ± 0.091; slope 0.435 ± 0.089
- random: MSE 0.490 ± 0.119; slope 0.464 ± 0.053
- resistance: MSE 0.453 ± 0.072; slope 0.466 ± 0.058

### keep fraction 0.7

- head: MSE 0.292 ± 0.032; slope 0.358 ± 0.075
- random: MSE 0.459 ± 0.144; slope 0.450 ± 0.063
- resistance: MSE 0.502 ± 0.178; slope 0.466 ± 0.074

local-head sparsifier failed to meet the preservation tolerance on 0/8 seeds.
local-head minimal preserving graph kept every edge on 8/8 seeds.

CPU seconds: 53.2
