# Idea 46 experiment summary

CPU seconds: 550.1

## curve_shift

seeds=8, window purity=0.985, mean degree=25.07, true contrast=3.109, overlap within=1.927, overlap cross=0.942, cross edges=87.8

| method | slope RMSE | contrast | median lambda | RMSE drop vs independent | t |
|---|---:|---:|---:|---:|---:|
| independent | 0.578 ± 0.088 | 2.823 ± 0.165 | 0 | — | — | windowRMSE=0.409
| global | 1.565 ± 0.079 | 0.000 ± 0.000 | 0 | -0.987 | -25.16 | windowRMSE=1.506
| laplacian | 0.395 ± 0.086 | 2.519 ± 0.202 | 0.3 | 0.182 | 10.76 | windowRMSE=0.394
| overlap | 0.368 ± 0.095 | 2.628 ± 0.190 | 3 | 0.210 | 11.59 | windowRMSE=0.377
| adaptive | 0.354 ± 0.098 | 2.663 ± 0.178 | 10 | 0.223 | 11.98 | windowRMSE=0.383
| fused | 0.371 ± 0.077 | 2.615 ± 0.151 | 0.15 | 0.206 | 12.06 | windowRMSE=0.376

overlap vs laplacian RMSE drop: 0.028, t=7.50

## linear_hetero

seeds=8, window purity=0.985, mean degree=25.07, true contrast=2.000, overlap within=1.694, overlap cross=1.558, cross edges=87.8

| method | slope RMSE | contrast | median lambda | RMSE drop vs independent | t |
|---|---:|---:|---:|---:|---:|
| independent | 0.216 ± 0.030 | 1.995 ± 0.081 | 0 | — | — |
| global | 1.002 ± 0.002 | 0.000 ± 0.000 | 0 | -0.786 | -73.81 |
| laplacian | 0.129 ± 0.041 | 1.909 ± 0.086 | 1 | 0.087 | 8.57 |
| overlap | 0.130 ± 0.046 | 1.862 ± 0.087 | 3 | 0.086 | 6.82 |
| adaptive | 0.098 ± 0.040 | 1.984 ± 0.084 | 100 | 0.119 | 13.58 |
| fused | 0.171 ± 0.063 | 1.743 ± 0.137 | 0.275 | 0.045 | 2.36 |

overlap vs laplacian RMSE drop: -0.001, t=-0.23

## linear_homo

seeds=8, window purity=0.985, mean degree=25.07, true contrast=0.000, overlap within=1.694, overlap cross=1.558, cross edges=87.8

| method | slope RMSE | contrast | median lambda | RMSE drop vs independent | t |
|---|---:|---:|---:|---:|---:|
| independent | 0.204 ± 0.030 | 0.031 ± 0.081 | 0 | — | — |
| global | 0.034 ± 0.020 | 0.000 ± 0.000 | 0 | 0.170 | 21.57 |
| laplacian | 0.060 ± 0.035 | 0.004 ± 0.023 | 100 | 0.144 | 11.89 |
| overlap | 0.062 ± 0.034 | 0.011 ± 0.028 | 100 | 0.142 | 12.13 |
| adaptive | 0.072 ± 0.036 | 0.011 ± 0.035 | 100 | 0.132 | 11.41 |
| fused | 0.064 ± 0.032 | 0.010 ± 0.019 | 6 | 0.140 | 15.20 |

overlap vs laplacian RMSE drop: -0.002, t=-0.98

