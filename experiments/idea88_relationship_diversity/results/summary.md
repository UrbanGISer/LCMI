# Idea 88/89 relationship-diversity experiment

seeds=10  elapsed_sec=118.3

Held-out regimes: threshold and interaction. Rare regime: interaction.
MSE is computed on a fixed test set that is never labeled.
Positive paired delta means the first method has lower MSE.

## Scenario S  n=4000  budget=200  mean regime counts=[2893, 511, 311, 186, 99]

| method | held-out MSE | rare MSE | balanced MSE | test MSE | held-out labels | rare labels | regimes≥8 | D_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.873 ± 0.300 | 1.537 ± 0.725 | 0.998 ± 0.171 | 0.661 ± 0.086 | 14.5 ± 5.5 | 5.6 ± 3.5 | 3.80 ± 0.79 | 4.11 ± 0.26 |
| uncertainty | 0.996 ± 0.428 | 1.599 ± 1.029 | 0.952 ± 0.265 | 0.632 ± 0.139 | 10.1 ± 6.5 | 6.0 ± 5.2 | 3.20 ± 0.42 | 4.04 ± 0.56 |
| feat-div | 0.719 ± 0.384 | 0.974 ± 0.516 | 0.914 ± 0.349 | 0.667 ± 0.131 | 15.5 ± 2.7 | 6.3 ± 2.5 | 3.90 ± 0.57 | 4.00 ± 0.40 |
| coreset | 0.758 ± 0.318 | 1.182 ± 0.712 | 0.874 ± 0.330 | 0.644 ± 0.105 | 14.6 ± 4.9 | 5.3 ± 2.9 | 4.00 ± 0.47 | 3.53 ± 0.31 |
| rel-div | 0.942 ± 0.421 | 1.537 ± 0.912 | 0.990 ± 0.266 | 0.696 ± 0.088 | 15.2 ± 5.0 | 5.5 ± 2.9 | 3.80 ± 0.79 | 4.17 ± 0.15 |
| oracle | 0.481 ± 0.131 | 0.496 ± 0.235 | 0.736 ± 0.161 | 0.773 ± 0.085 | 39.1 ± 1.0 | 19.3 ± 0.8 | 5.00 ± 0.00 | 4.53 ± 0.26 |
| space-coreset | 1.249 ± 0.903 | 2.394 ± 2.285 | 1.237 ± 0.550 | 0.741 ± 0.141 | 12.6 ± 1.8 | 4.9 ± 1.4 | 3.80 ± 0.63 | 4.16 ± 0.52 |

Paired comparisons, rel-div versus others:

- rel-div_vs_random_mse_heldout: Δ=-0.0687 ± 0.4891  t=-0.44
- rel-div_vs_random_mse_rare: Δ=+0.0003 ± 1.1562  t=+0.00
- rel-div_vs_random_mse_balanced: Δ=+0.0080 ± 0.3716  t=+0.07
- rel-div_vs_uncertainty_mse_heldout: Δ=+0.0543 ± 0.6673  t=+0.26
- rel-div_vs_uncertainty_mse_rare: Δ=+0.0622 ± 1.5970  t=+0.12
- rel-div_vs_uncertainty_mse_balanced: Δ=-0.0380 ± 0.4315  t=-0.28
- rel-div_vs_feat-div_mse_heldout: Δ=-0.2232 ± 0.5376  t=-1.31
- rel-div_vs_feat-div_mse_rare: Δ=-0.5624 ± 1.0316  t=-1.72
- rel-div_vs_feat-div_mse_balanced: Δ=-0.0765 ± 0.4456  t=-0.54
- rel-div_vs_coreset_mse_heldout: Δ=-0.1838 ± 0.5108  t=-1.14
- rel-div_vs_coreset_mse_rare: Δ=-0.3545 ± 1.3042  t=-0.86
- rel-div_vs_coreset_mse_balanced: Δ=-0.1166 ± 0.4109  t=-0.90
- rel-div_vs_oracle_mse_heldout: Δ=-0.4608 ± 0.3784  t=-3.85
- rel-div_vs_oracle_mse_rare: Δ=-1.0409 ± 0.7594  t=-4.33
- rel-div_vs_oracle_mse_balanced: Δ=-0.2544 ± 0.2593  t=-3.10
- rel-div_vs_space-coreset_mse_heldout: Δ=+0.3067 ± 0.6213  t=+1.56
- rel-div_vs_space-coreset_mse_rare: Δ=+0.8568 ± 1.6423  t=+1.65
- rel-div_vs_space-coreset_mse_balanced: Δ=+0.2466 ± 0.4196  t=+1.86

## Scenario F  n=4000  budget=200  mean regime counts=[3365, 276, 170, 110, 79]

| method | held-out MSE | rare MSE | balanced MSE | test MSE | held-out labels | rare labels | regimes≥8 | D_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.404 ± 0.101 | 0.397 ± 0.228 | 0.581 ± 0.196 | 0.356 ± 0.046 | 9.2 ± 2.5 | 4.1 ± 1.5 | 2.90 ± 0.57 | 4.96 ± 0.34 |
| uncertainty | 0.463 ± 0.211 | 0.371 ± 0.199 | 0.532 ± 0.143 | 0.305 ± 0.032 | 5.8 ± 3.8 | 2.2 ± 1.4 | 2.40 ± 0.52 | 4.06 ± 0.34 |
| feat-div | 0.375 ± 0.122 | 0.396 ± 0.147 | 0.493 ± 0.124 | 0.327 ± 0.032 | 11.5 ± 2.5 | 4.0 ± 1.4 | 3.50 ± 0.53 | 4.81 ± 0.43 |
| coreset | 0.383 ± 0.131 | 0.325 ± 0.086 | 0.557 ± 0.078 | 0.288 ± 0.015 | 11.3 ± 3.1 | 4.9 ± 1.8 | 3.20 ± 0.79 | 4.48 ± 0.58 |
| rel-div | 0.407 ± 0.126 | 0.369 ± 0.197 | 0.573 ± 0.079 | 0.300 ± 0.024 | 10.0 ± 2.6 | 4.4 ± 1.5 | 2.70 ± 0.67 | 4.32 ± 0.25 |
| oracle | 0.246 ± 0.043 | 0.243 ± 0.080 | 0.396 ± 0.055 | 0.284 ± 0.014 | 35.4 ± 0.8 | 18.3 ± 0.8 | 5.00 ± 0.00 | 4.50 ± 0.32 |
| space-coreset | 0.396 ± 0.116 | 0.323 ± 0.084 | 0.546 ± 0.123 | 0.326 ± 0.039 | 9.8 ± 3.3 | 4.7 ± 2.5 | 3.20 ± 0.42 | 4.71 ± 0.36 |

Paired comparisons, rel-div versus others:

- rel-div_vs_random_mse_heldout: Δ=-0.0035 ± 0.1461  t=-0.08
- rel-div_vs_random_mse_rare: Δ=+0.0285 ± 0.2882  t=+0.31
- rel-div_vs_random_mse_balanced: Δ=+0.0079 ± 0.1982  t=+0.13
- rel-div_vs_uncertainty_mse_heldout: Δ=+0.0562 ± 0.1589  t=+1.12
- rel-div_vs_uncertainty_mse_rare: Δ=+0.0017 ± 0.1820  t=+0.03
- rel-div_vs_uncertainty_mse_balanced: Δ=-0.0403 ± 0.1203  t=-1.06
- rel-div_vs_feat-div_mse_heldout: Δ=-0.0325 ± 0.1464  t=-0.70
- rel-div_vs_feat-div_mse_rare: Δ=+0.0267 ± 0.2029  t=+0.42
- rel-div_vs_feat-div_mse_balanced: Δ=-0.0796 ± 0.0963  t=-2.61
- rel-div_vs_coreset_mse_heldout: Δ=-0.0240 ± 0.1190  t=-0.64
- rel-div_vs_coreset_mse_rare: Δ=-0.0440 ± 0.1660  t=-0.84
- rel-div_vs_coreset_mse_balanced: Δ=-0.0157 ± 0.0983  t=-0.51
- rel-div_vs_oracle_mse_heldout: Δ=-0.1616 ± 0.1231  t=-4.15
- rel-div_vs_oracle_mse_rare: Δ=-0.1256 ± 0.1672  t=-2.38
- rel-div_vs_oracle_mse_balanced: Δ=-0.1763 ± 0.0691  t=-8.07
- rel-div_vs_space-coreset_mse_heldout: Δ=-0.0116 ± 0.1436  t=-0.26
- rel-div_vs_space-coreset_mse_rare: Δ=-0.0465 ± 0.1996  t=-0.74
- rel-div_vs_space-coreset_mse_balanced: Δ=-0.0268 ± 0.1490  t=-0.57

## Scenario H  n=4000  budget=200  mean regime counts=[2717, 571, 398, 196, 117]

| method | held-out MSE | rare MSE | balanced MSE | test MSE | held-out labels | rare labels | regimes≥8 | D_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 1.248 ± 0.373 | 1.880 ± 1.192 | 1.553 ± 0.352 | 0.962 ± 0.102 | 16.4 ± 5.7 | 5.7 ± 2.6 | 4.20 ± 0.63 | 4.94 ± 0.50 |
| uncertainty | 1.054 ± 0.294 | 1.671 ± 0.831 | 1.382 ± 0.236 | 0.861 ± 0.079 | 17.0 ± 5.6 | 6.4 ± 2.5 | 4.00 ± 0.67 | 4.41 ± 0.49 |
| feat-div | 1.195 ± 0.318 | 1.875 ± 0.848 | 1.554 ± 0.206 | 0.961 ± 0.077 | 14.6 ± 4.2 | 6.2 ± 2.0 | 3.70 ± 0.67 | 4.95 ± 0.37 |
| coreset | 1.133 ± 0.358 | 1.738 ± 0.926 | 1.392 ± 0.271 | 0.916 ± 0.091 | 16.0 ± 6.0 | 7.0 ± 3.3 | 4.10 ± 0.88 | 4.63 ± 0.63 |
| rel-div | 1.113 ± 0.465 | 1.736 ± 1.170 | 1.439 ± 0.298 | 0.900 ± 0.076 | 14.7 ± 4.9 | 5.9 ± 2.0 | 3.80 ± 0.63 | 4.69 ± 0.41 |
| oracle | 1.243 ± 0.438 | 1.762 ± 1.182 | 1.426 ± 0.303 | 0.961 ± 0.101 | 39.7 ± 0.9 | 19.7 ± 0.9 | 5.00 ± 0.00 | 4.93 ± 0.34 |
| space-coreset | 1.221 ± 0.418 | 1.870 ± 1.137 | 1.528 ± 0.357 | 0.965 ± 0.125 | 15.0 ± 2.9 | 6.6 ± 2.2 | 3.80 ± 0.63 | 5.10 ± 0.30 |

Paired comparisons, rel-div versus others:

- rel-div_vs_random_mse_heldout: Δ=+0.1348 ± 0.3175  t=+1.34
- rel-div_vs_random_mse_rare: Δ=+0.1438 ± 0.7033  t=+0.65
- rel-div_vs_random_mse_balanced: Δ=+0.1147 ± 0.2499  t=+1.45
- rel-div_vs_uncertainty_mse_heldout: Δ=-0.0588 ± 0.2516  t=-0.74
- rel-div_vs_uncertainty_mse_rare: Δ=-0.0648 ± 0.4984  t=-0.41
- rel-div_vs_uncertainty_mse_balanced: Δ=-0.0561 ± 0.1527  t=-1.16
- rel-div_vs_feat-div_mse_heldout: Δ=+0.0822 ± 0.2317  t=+1.12
- rel-div_vs_feat-div_mse_rare: Δ=+0.1389 ± 0.6653  t=+0.66
- rel-div_vs_feat-div_mse_balanced: Δ=+0.1153 ± 0.2099  t=+1.74
- rel-div_vs_coreset_mse_heldout: Δ=+0.0198 ± 0.2711  t=+0.23
- rel-div_vs_coreset_mse_rare: Δ=+0.0018 ± 0.4452  t=+0.01
- rel-div_vs_coreset_mse_balanced: Δ=-0.0463 ± 0.1348  t=-1.09
- rel-div_vs_oracle_mse_heldout: Δ=+0.1294 ± 0.3254  t=+1.26
- rel-div_vs_oracle_mse_rare: Δ=+0.0257 ± 0.6810  t=+0.12
- rel-div_vs_oracle_mse_balanced: Δ=-0.0126 ± 0.1438  t=-0.28
- rel-div_vs_space-coreset_mse_heldout: Δ=+0.1080 ± 0.2740  t=+1.25
- rel-div_vs_space-coreset_mse_rare: Δ=+0.1340 ± 0.6305  t=+0.67
- rel-div_vs_space-coreset_mse_balanced: Δ=+0.0890 ± 0.2311  t=+1.22

## Size versus relationship diversity (Scenario S)

| set | held-out MSE | rare MSE | balanced MSE | test MSE | held-out labels | D_eff |
|---|---:|---:|---:|---:|---:|---:|
| rand-5 | 0.971 ± 0.457 | 1.647 ± 1.252 | 1.009 ± 0.291 | 0.717 ± 0.088 | 14.1 ± 5.3 | 4.04 ± 0.49 |
| rand-15 | 0.604 ± 0.256 | 0.880 ± 0.481 | 0.603 ± 0.180 | 0.405 ± 0.079 | 43.5 ± 3.0 | 3.85 ± 0.42 |
| majority-15 | 1.121 ± 0.445 | 2.160 ± 1.112 | 1.270 ± 0.310 | 0.520 ± 0.082 | 0.0 ± 0.0 | 3.93 ± 0.68 |
| oracle-5 | 0.618 ± 0.292 | 0.561 ± 0.596 | 0.886 ± 0.312 | 0.869 ± 0.108 | 39.1 ± 1.0 | 4.49 ± 0.26 |
| rel-div-5 | 0.944 ± 0.405 | 1.563 ± 1.085 | 0.963 ± 0.247 | 0.661 ± 0.111 | 12.7 ± 2.9 | 4.10 ± 0.41 |

- oracle-5_beats_rand-15_mse_heldout: Δ=-0.0142 ± 0.3497  t=-0.13
- oracle-5_beats_rand-15_mse_rare: Δ=+0.3194 ± 0.6780  t=+1.49
- oracle-5_beats_rand-15_mse_balanced: Δ=-0.2836 ± 0.3019  t=-2.97
- oracle-5_beats_majority-15_mse_heldout: Δ=+0.5026 ± 0.4881  t=+3.26
- oracle-5_beats_majority-15_mse_rare: Δ=+1.5986 ± 1.0647  t=+4.75
- oracle-5_beats_majority-15_mse_balanced: Δ=+0.3837 ± 0.3483  t=+3.48
- oracle-5_beats_rand-5_mse_heldout: Δ=+0.3525 ± 0.4634  t=+2.41
- oracle-5_beats_rand-5_mse_rare: Δ=+1.0863 ± 0.9852  t=+3.49
- oracle-5_beats_rand-5_mse_balanced: Δ=+0.1231 ± 0.2775  t=+1.40
- rel-div-5_beats_rand-15_mse_heldout: Δ=-0.3398 ± 0.4112  t=-2.61
- rel-div-5_beats_rand-15_mse_rare: Δ=-0.6823 ± 1.1416  t=-1.89
- rel-div-5_beats_rand-15_mse_balanced: Δ=-0.3605 ± 0.1774  t=-6.43
- rel-div-5_beats_rand-5_mse_heldout: Δ=+0.0268 ± 0.2230  t=+0.38
- rel-div-5_beats_rand-5_mse_rare: Δ=+0.0846 ± 0.4969  t=+0.54
- rel-div-5_beats_rand-5_mse_balanced: Δ=+0.0462 ± 0.1842  t=+0.79
- rand-15_beats_majority-15_mse_heldout: Δ=+0.5167 ± 0.3454  t=+4.73
- rand-15_beats_majority-15_mse_rare: Δ=+1.2792 ± 0.9547  t=+4.24
- rand-15_beats_majority-15_mse_balanced: Δ=+0.6673 ± 0.2081  t=+10.14
- rand-5_beats_majority-15_mse_heldout: Δ=+0.1501 ± 0.3435  t=+1.38
- rand-5_beats_majority-15_mse_rare: Δ=+0.5123 ± 0.9562  t=+1.69
- rand-5_beats_majority-15_mse_balanced: Δ=+0.2606 ± 0.1952  t=+4.22
- rand-15_beats_rand-5_mse_heldout: Δ=+0.3667 ± 0.4392  t=+2.64
- rand-15_beats_rand-5_mse_rare: Δ=+0.7669 ± 1.2297  t=+1.97
- rand-15_beats_rand-5_mse_balanced: Δ=+0.4067 ± 0.2465  t=+5.22
