# Idea 54 dependence pretraining

seeds: 8
source graphs per seed: 4
pretrain epochs: 120
task: marginal
elapsed_sec: 33.9

## Held-out test MSE

| method | test MSE |
|---|---:|
| local_conditional_head | 1.444 ± 0.368 |
| dependence_zero_shot | 1.538 ± 0.230 |
| local_marginal_corr | 1.260 ± 0.293 |
| raw_feature_ridge | 0.165 ± 0.030 |
| scratch | 0.705 ± 0.300 |
| mask | 0.770 ± 0.260 |
| dependence | 0.847 ± 0.209 |
| dependence_shuffled | 0.787 ± 0.242 |
| scratch_frozen | 0.241 ± 0.069 |
| mask_frozen | 0.291 ± 0.090 |
| dependence_frozen | 0.474 ± 0.329 |

## Paired differences

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | 0.141 | 1.44 |
| dependence - mask | 0.077 | 0.91 |
| dependence - dependence_shuffled | 0.060 | 0.84 |
| mask - scratch | 0.064 | 2.15 |
| dependence_frozen - scratch_frozen | 0.233 | 2.51 |
| dependence_frozen - mask_frozen | 0.183 | 2.01 |
| mask_frozen - scratch_frozen | 0.050 | 3.90 |
| local_conditional_head - dependence | 0.597 | 5.07 |
| local_conditional_head - mask | 0.674 | 4.43 |
| local_conditional_head - scratch | 0.739 | 4.28 |
| local_conditional_head - dependence_zero_shot | -0.094 | -1.03 |
| dependence_zero_shot - local_conditional_head | 0.094 | 1.03 |
| local_marginal_corr - local_conditional_head | -0.184 | -3.40 |

## Masked-relationship recovery on the held-out graph

- dependence: 0.123 ± 0.018
- shuffled: 0.267 ± 0.029
- source_mean: 0.216 ± 0.026

## Local head versus true conditional slope

- pos MAE: 0.116 ± 0.021
- neg MAE: 0.154 ± 0.032
- confounded MAE: 0.248 ± 0.033
- null MAE: 0.245 ± 0.047
- confounded marginal corr: 0.697 ± 0.060
- confounded conditional slope: 0.112 ± 0.124
- mean 1-hop size: 15.297 ± 0.348
- neighborhood regime purity: 0.975 ± 0.005
- decoded conditional slope vs local head, corr: 0.922 ± 0.018

