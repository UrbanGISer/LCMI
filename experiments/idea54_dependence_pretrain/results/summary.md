# Idea 54 dependence pretraining

seeds: 8
source graphs per seed: 4
pretrain epochs: 120
task: slope
elapsed_sec: 32.8

## Held-out test MSE

| method | test MSE |
|---|---:|
| local_conditional_head | 0.181 ± 0.023 |
| dependence_zero_shot | 0.183 ± 0.038 |
| local_marginal_corr | 0.275 ± 0.044 |
| raw_feature_ridge | 0.659 ± 0.125 |
| scratch | 0.385 ± 0.066 |
| mask | 0.393 ± 0.117 |
| dependence | 0.303 ± 0.079 |
| dependence_shuffled | 0.464 ± 0.146 |
| scratch_frozen | 0.510 ± 0.081 |
| mask_frozen | 0.438 ± 0.067 |
| dependence_frozen | 0.304 ± 0.083 |

## Paired differences

| comparison | mean diff | paired t |
|---|---:|---:|
| dependence - scratch | -0.082 | -2.99 |
| dependence - mask | -0.090 | -1.74 |
| dependence - dependence_shuffled | -0.161 | -2.93 |
| mask - scratch | 0.008 | 0.20 |
| dependence_frozen - scratch_frozen | -0.206 | -4.52 |
| dependence_frozen - mask_frozen | -0.135 | -3.40 |
| mask_frozen - scratch_frozen | -0.072 | -2.38 |
| local_conditional_head - dependence | -0.122 | -4.87 |
| local_conditional_head - mask | -0.212 | -4.69 |
| local_conditional_head - scratch | -0.204 | -9.28 |
| local_conditional_head - dependence_zero_shot | -0.002 | -0.14 |
| dependence_zero_shot - local_conditional_head | 0.002 | 0.14 |
| local_marginal_corr - local_conditional_head | 0.094 | 5.13 |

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

