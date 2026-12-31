# Idea 70 mechanism separation

seeds: 8
elapsed_sec: 21.91
corr(x, m): 0.829 ± 0.046
mean degree: 22.06 ± 0.15
mean local size: 23.06 ± 0.15
match noise sigma_x: 0.131 ± 0.198
match noise sigma_m: 0.050 ± 0.060

## masked channels

train MSE self: 0.2515 ± 0.0538
train MSE neighbor: 0.2511 ± 0.0503
train MSE gap: 0.0004 ± 0.0058, t = 0.20
test MSE self: 0.2496 ± 0.0591
test MSE neighbor: 0.2798 ± 0.0511
test MSE gap: -0.0302 ± 0.0414, t = -2.07
test prediction correlation: 0.840 ± 0.043
shift MSE self: 0.2496 ± 0.0591
shift MSE neighbor: 2.0477 ± 0.7177

| method | self | neighbor | separation | t | sign-correct | rank-correct | control gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| head | 0.766 ± 0.068 | -1.341 ± 0.085 | 2.107 ± 0.092 | 64.84 | 1.00 | 1.00 | 0.005 ± 0.010 |
| cmi | 2.652 ± 0.669 | -2.748 ± 0.588 | 5.401 ± 0.800 | 19.10 | 1.00 | 1.00 | 0.025 ± 0.242 |
| marginal_head | 0.065 ± 0.058 | -0.449 ± 0.043 | 0.515 ± 0.066 | 21.90 | 0.88 | 1.00 | 0.001 ± 0.001 |
| marginal_corr | 0.165 ± 0.046 | -0.169 ± 0.046 | 0.334 ± 0.092 | 10.28 | 1.00 | 1.00 | 0.000 ± 0.001 |
| naive_ablation | 1.708 ± 0.164 | 1.657 ± 0.135 | 0.106 ± 0.094 | 3.17 | 0.00 | 0.00 | 0.082 ± 0.050 |
| channel_ablation | 1.708 ± 0.164 | -1.657 ± 0.135 | 3.365 ± 0.268 | 35.57 | 1.00 | 1.00 | -0.008 ± 0.100 |
| attribution | 0.813 ± 0.063 | -1.360 ± 0.112 | 2.174 ± 0.121 | 50.88 | 1.00 | 1.00 | 0.001 ± 0.007 |

## both channels visible at test

train MSE self: 0.2605 ± 0.0466
train MSE neighbor: 0.2594 ± 0.0550
train MSE gap: 0.0011 ± 0.0197, t = 0.16
test MSE self: 0.2562 ± 0.0550
test MSE neighbor: 0.2876 ± 0.0497
test MSE gap: -0.0313 ± 0.0394, t = -2.25
test prediction correlation: 0.824 ± 0.045
shift MSE self: 0.2530 ± 0.0593
shift MSE neighbor: 2.0560 ± 0.7670

| method | self | neighbor | separation | t | sign-correct | rank-correct | control gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| head | 0.750 ± 0.075 | -1.330 ± 0.078 | 2.080 ± 0.112 | 52.57 | 1.00 | 1.00 | -0.003 ± 0.014 |
| cmi | 2.410 ± 0.441 | -1.969 ± 0.241 | 4.379 ± 0.462 | 26.80 | 1.00 | 1.00 | -0.024 ± 0.174 |
| marginal_head | 0.076 ± 0.060 | -0.459 ± 0.047 | 0.535 ± 0.066 | 22.99 | 0.88 | 1.00 | 0.002 ± 0.012 |
| marginal_corr | 0.171 ± 0.040 | -0.175 ± 0.050 | 0.346 ± 0.088 | 11.07 | 1.00 | 1.00 | 0.001 ± 0.008 |
| naive_ablation | 1.705 ± 0.164 | 1.647 ± 0.146 | 0.107 ± 0.094 | 3.21 | 0.00 | 0.00 | 0.081 ± 0.054 |
| channel_ablation | 1.730 ± 0.204 | -1.650 ± 0.148 | 3.379 ± 0.309 | 30.93 | 1.00 | 1.00 | -0.006 ± 0.099 |
| attribution | 0.724 ± 0.080 | -1.279 ± 0.127 | 2.002 ± 0.155 | 36.48 | 1.00 | 1.00 | 0.000 ± 0.062 |

