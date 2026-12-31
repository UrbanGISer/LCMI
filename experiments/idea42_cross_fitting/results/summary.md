# Idea 42 experiment summary

CPU seconds: 63.5

## regime `hetero` (8 seeds)

mean degree 6.77, hop-2 window purity 0.851, adaptive radius mean 0.81, global radius mean 1.00

| method | slope RMSE | residual rho hop1 | residual rho hop2 | held-out local MSE | coverage |
|---|---:|---:|---:|---:|---:|
| insample | 0.339 ± 0.056 | 0.302 | 0.045 | 0.734 | 1.000 |
| random | 0.339 ± 0.052 | 0.296 | 0.044 | 0.770 | 1.000 |
| fixed1 | 0.350 ± 0.059 | 0.325 | 0.050 | 0.912 | 1.000 |
| fixed2 | 0.373 ± 0.070 | 0.362 | 0.093 | 2.010 | 1.000 |
| fixed3 | 0.402 ± 0.044 | 0.472 | 0.201 | 3.009 | 1.000 |
| global_range | 0.350 ± 0.059 | 0.325 | 0.050 | 0.912 | 1.000 |
| adaptive | 0.353 ± 0.053 | 0.334 | 0.072 | 1.081 | 1.000 |
| oracle | 0.362 ± 0.066 | 0.367 | 0.092 | 1.680 | 1.000 |

- adaptive_minus_random: delta +0.014, t 5.96
- adaptive_minus_global_range: delta +0.004, t 1.20
- adaptive_minus_best_buffer: delta +0.004, t 1.41
- best_buffer_minus_random: delta +0.010, t 3.35
- adaptive_minus_oracle: delta -0.008, t -1.56

## regime `homo_short` (8 seeds)

mean degree 6.77, hop-2 window purity 0.851, adaptive radius mean 0.29, global radius mean 0.00

| method | slope RMSE | residual rho hop1 | residual rho hop2 | held-out local MSE | coverage |
|---|---:|---:|---:|---:|---:|
| insample | 0.339 ± 0.060 | 0.091 | -0.015 | 0.776 | 1.000 |
| random | 0.337 ± 0.055 | 0.088 | -0.014 | 0.816 | 1.000 |
| fixed1 | 0.345 ± 0.065 | 0.126 | -0.015 | 0.921 | 1.000 |
| fixed2 | 0.376 ± 0.072 | 0.159 | 0.005 | 1.762 | 1.000 |
| fixed3 | 0.404 ± 0.045 | 0.257 | 0.035 | 2.714 | 1.000 |
| global_range | 0.339 ± 0.060 | 0.091 | -0.015 | 0.776 | 1.000 |
| adaptive | 0.345 ± 0.062 | 0.104 | -0.013 | 0.867 | 1.000 |
| oracle | 0.345 ± 0.065 | 0.126 | -0.015 | 0.921 | 1.000 |

- adaptive_minus_random: delta +0.009, t 2.31
- adaptive_minus_global_range: delta +0.007, t 2.01
- adaptive_minus_best_buffer: delta +0.007, t 2.25
- best_buffer_minus_random: delta +0.002, t 0.54
- adaptive_minus_oracle: delta +0.000, t 0.01

## regime `homo_long` (8 seeds)

mean degree 6.77, hop-2 window purity 0.851, adaptive radius mean 1.42, global radius mean 1.00

| method | slope RMSE | residual rho hop1 | residual rho hop2 | held-out local MSE | coverage |
|---|---:|---:|---:|---:|---:|
| insample | 0.341 ± 0.046 | 0.454 | 0.091 | 0.727 | 1.000 |
| random | 0.340 ± 0.043 | 0.448 | 0.089 | 0.758 | 1.000 |
| fixed1 | 0.353 ± 0.046 | 0.461 | 0.095 | 1.001 | 1.000 |
| fixed2 | 0.378 ± 0.056 | 0.484 | 0.141 | 2.265 | 1.000 |
| fixed3 | 0.409 ± 0.042 | 0.612 | 0.305 | 3.558 | 1.000 |
| global_range | 0.353 ± 0.046 | 0.461 | 0.095 | 1.001 | 1.000 |
| adaptive | 0.367 ± 0.039 | 0.467 | 0.134 | 1.541 | 1.000 |
| oracle | 0.378 ± 0.056 | 0.484 | 0.141 | 2.265 | 1.000 |

- adaptive_minus_random: delta +0.027, t 5.42
- adaptive_minus_global_range: delta +0.014, t 2.52
- adaptive_minus_best_buffer: delta +0.014, t 2.52
- best_buffer_minus_random: delta +0.013, t 8.22
- adaptive_minus_oracle: delta -0.010, t -1.26

## regime `iid` (8 seeds)

mean degree 6.77, hop-2 window purity 0.851, adaptive radius mean 0.21, global radius mean 0.00

| method | slope RMSE | residual rho hop1 | residual rho hop2 | held-out local MSE | coverage |
|---|---:|---:|---:|---:|---:|
| insample | 0.349 ± 0.049 | -0.003 | -0.008 | 1.091 | 1.000 |
| random | 0.353 ± 0.051 | -0.002 | -0.007 | 1.117 | 1.000 |
| fixed1 | 0.352 ± 0.050 | 0.012 | -0.010 | 1.143 | 1.000 |
| fixed2 | 0.379 ± 0.064 | 0.004 | 0.007 | 1.830 | 1.000 |
| fixed3 | 0.430 ± 0.037 | -0.004 | -0.003 | 2.978 | 1.000 |
| global_range | 0.349 ± 0.049 | -0.003 | -0.008 | 1.091 | 1.000 |
| adaptive | 0.352 ± 0.047 | -0.000 | -0.008 | 1.108 | 1.000 |
| oracle | 0.349 ± 0.049 | -0.003 | -0.008 | 1.091 | 1.000 |

- adaptive_minus_random: delta -0.001, t -0.25
- adaptive_minus_global_range: delta +0.003, t 1.93
- adaptive_minus_best_buffer: delta +0.003, t 1.87
- best_buffer_minus_random: delta -0.004, t -1.15
- adaptive_minus_oracle: delta +0.003, t 1.93

