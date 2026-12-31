# Idea 91 experiment summary

seeds=8  grid=32x32  alpha=0.9  K_lin=48  K_rec=16  elapsed_sec=45.9

## Linear solve: steps to relative state error 1e-3

- kappa(I - alpha P) = 19.37 ± 0.00
- power iteration: 45.1 ± 1.0
- CG: 14.0 ± 0.0
- Chebyshev: 16.0 ± 0.0
- power/Chebyshev step ratio: 2.82
- 1/sqrt(1-alpha) = 3.16; sqrt(kappa) = 4.40

## Test MSE

| method | matvecs | linear | smooth nonlinear | recurrence | info_left |
|---|---:|---:|---:|---:|---:|
| appnp-m16 | 16 | 0.0346 ± 0.0017 | 0.1171 ± 0.0145 | — | — |
| appnp-m4 | 4 | 0.0406 ± 0.0024 | 0.1360 ± 0.0141 | — | — |
| appnp-m8 | 8 | 0.0359 ± 0.0019 | 0.1216 ± 0.0146 | — | — |
| cg-mlp-m16 | 16 | 0.0355 ± 0.0014 | 0.0914 ± 0.0067 | — | — |
| cg-mlp-m4 | 4 | 0.0395 ± 0.0017 | 0.1004 ± 0.0093 | — | — |
| cg-mlp-m8 | 8 | 0.0353 ± 0.0014 | 0.0935 ± 0.0096 | — | — |
| cg-ridge-m16 | 16 | 0.0322 ± 0.0015 | 0.3515 ± 0.0230 | — | — |
| cg-ridge-m4 | 4 | 0.0380 ± 0.0024 | 0.3721 ± 0.0231 | — | — |
| cg-ridge-m8 | 8 | 0.0324 ± 0.0017 | 0.3543 ± 0.0235 | — | — |
| cheby-ridge-m16 | 16 | 0.0322 ± 0.0015 | — | — | — |
| cheby-ridge-m4 | 4 | 0.0391 ± 0.0026 | — | — | — |
| cheby-ridge-m8 | 8 | 0.0327 ± 0.0018 | — | — | — |
| distill-sign-m16 | 16 | — | — | 0.0355 ± 0.0051 | — |
| distill-sign-m4 | 4 | — | — | 0.0926 ± 0.0186 | — |
| distill-sign-m8 | 8 | — | — | 0.0487 ± 0.0133 | — |
| forecast-recur-m16 | 18 | — | — | 0.0442 ± 0.0083 | 0.6758 ± 0.0724 |
| forecast-recur-m4 | 6 | — | — | 0.1055 ± 0.0237 | 0.8603 ± 0.0422 |
| forecast-recur-m8 | 10 | — | — | 0.0713 ± 0.0167 | 0.7932 ± 0.0621 |
| forecast-smooth-m16 | 16 | 0.0427 ± 0.0028 | 0.1024 ± 0.0141 | — | — |
| forecast-smooth-m4 | 4 | 0.0473 ± 0.0025 | 0.1213 ± 0.0168 | — | — |
| forecast-smooth-m8 | 8 | 0.0459 ± 0.0048 | 0.1152 ± 0.0131 | — | — |
| gpr-m16 | 16 | 0.0536 ± 0.0050 | 0.0901 ± 0.0146 | — | — |
| gpr-m4 | 4 | 0.0478 ± 0.0068 | 0.0958 ± 0.0115 | — | — |
| gpr-m8 | 8 | 0.0509 ± 0.0051 | 0.0907 ± 0.0132 | — | — |
| krylov-residual-m16 | 16 | 0.0356 ± 0.0022 | — | — | — |
| krylov-residual-m4 | 4 | 0.0369 ± 0.0025 | — | — | — |
| krylov-residual-m8 | 8 | 0.0351 ± 0.0025 | — | — | — |
| ppr-exact-mlp | -1 | 0.0354 ± 0.0013 | 0.0913 ± 0.0113 | — | — |
| ppr-exact-ridge | -1 | 0.0322 ± 0.0015 | 0.3515 ± 0.0230 | — | — |
| recur-full | 16 | — | — | 0.0136 ± 0.0008 | — |
| recur-run-m16 | 16 | — | — | 0.0136 ± 0.0008 | — |
| recur-run-m4 | 4 | — | — | 0.0992 ± 0.0175 | — |
| recur-run-m8 | 8 | — | — | 0.0567 ± 0.0114 | — |
| ridge-X | 0 | 0.1739 ± 0.0140 | 0.4540 ± 0.0382 | 0.3896 ± 0.0179 | — |
| sgc-full | 48 | 0.1526 ± 0.0093 | — | — | — |
| sgc-m16 | 16 | 0.0513 ± 0.0028 | 0.3786 ± 0.0148 | — | — |
| sgc-m4 | 4 | 0.0435 ± 0.0022 | 0.3991 ± 0.0203 | — | — |
| sgc-m8 | 8 | 0.0406 ± 0.0017 | 0.3905 ± 0.0180 | — | — |
| sign-linear-m16 | 16 | 0.0345 ± 0.0021 | 0.2906 ± 0.0220 | 0.0836 ± 0.0076 | — |
| sign-linear-m4 | 4 | 0.0357 ± 0.0023 | 0.3279 ± 0.0212 | 0.1819 ± 0.0137 | — |
| sign-linear-m8 | 8 | 0.0342 ± 0.0021 | 0.3071 ± 0.0229 | 0.1104 ± 0.0077 | — |
| sign-mlp-full | 16 | — | 0.1190 ± 0.0164 | 0.0476 ± 0.0065 | — |
| sign-mlp-m16 | 16 | 0.0403 ± 0.0037 | 0.1178 ± 0.0127 | 0.0478 ± 0.0064 | — |
| sign-mlp-m4 | 4 | 0.0445 ± 0.0037 | 0.1323 ± 0.0104 | 0.0978 ± 0.0218 | — |
| sign-mlp-m8 | 8 | 0.0403 ± 0.0020 | 0.1234 ± 0.0161 | 0.0618 ± 0.0118 | — |

## Composition on the recurrence, gap 8

- direct_vs_teacher: 0.1866 ± 0.0197
- composed_vs_teacher: 0.1311 ± 0.0195
- composed_vs_direct: 0.0980 ± 0.0061

## Paired contrasts

Positive mean diff means the first method has higher MSE (worse).

| contrast | mean diff | t |
|---|---:|---:|
| krylov-residual-m4.mse_lin - sign-linear-m4.mse_lin | 0.0012 | 6.25 |
| sign-mlp-m4.mse_lin - sign-linear-m4.mse_lin | 0.0088 | 9.73 |
| forecast-smooth-m4.mse_smooth - sign-mlp-m4.mse_smooth | -0.0110 | -2.17 |
| forecast-smooth-m4.mse_lin - sign-linear-m4.mse_lin | 0.0115 | 11.15 |
| cg-mlp-m4.mse_smooth - sign-mlp-m4.mse_smooth | -0.0319 | -6.00 |
| gpr-m4.mse_smooth - sign-mlp-m4.mse_smooth | -0.0365 | -8.31 |
| appnp-m4.mse_lin - cg-ridge-m4.mse_lin | 0.0027 | 3.95 |
| forecast-recur-m4.mse_recur - sign-mlp-m4.mse_recur | 0.0077 | 2.15 |
| forecast-recur-m4.mse_recur - recur-run-m4.mse_recur | 0.0063 | 1.00 |
| distill-sign-m4.mse_recur - recur-full.mse_recur | 0.0790 | 11.93 |
| sign-mlp-m4.mse_recur - recur-full.mse_recur | 0.0842 | 10.68 |
| cg-ridge-m4.mse_lin - ppr-exact-ridge.mse_lin | 0.0057 | 11.14 |
| krylov-residual-m8.mse_lin - sign-linear-m8.mse_lin | 0.0009 | 2.55 |
| sign-mlp-m8.mse_lin - sign-linear-m8.mse_lin | 0.0061 | 9.59 |
| forecast-smooth-m8.mse_smooth - sign-mlp-m8.mse_smooth | -0.0083 | -2.76 |
| forecast-smooth-m8.mse_lin - sign-linear-m8.mse_lin | 0.0117 | 6.09 |
| cg-mlp-m8.mse_smooth - sign-mlp-m8.mse_smooth | -0.0299 | -4.82 |
| gpr-m8.mse_smooth - sign-mlp-m8.mse_smooth | -0.0327 | -3.85 |
| appnp-m8.mse_lin - cg-ridge-m8.mse_lin | 0.0035 | 7.99 |
| forecast-recur-m8.mse_recur - sign-mlp-m8.mse_recur | 0.0095 | 1.70 |
| forecast-recur-m8.mse_recur - recur-run-m8.mse_recur | 0.0146 | 2.59 |
| distill-sign-m8.mse_recur - recur-full.mse_recur | 0.0351 | 7.48 |
| sign-mlp-m8.mse_recur - recur-full.mse_recur | 0.0481 | 11.67 |
| cg-ridge-m8.mse_lin - ppr-exact-ridge.mse_lin | 0.0001 | 1.57 |
| krylov-residual-m16.mse_lin - sign-linear-m16.mse_lin | 0.0011 | 4.83 |
| sign-mlp-m16.mse_lin - sign-linear-m16.mse_lin | 0.0058 | 4.03 |
| forecast-smooth-m16.mse_smooth - sign-mlp-m16.mse_smooth | -0.0154 | -3.37 |
| forecast-smooth-m16.mse_lin - sign-linear-m16.mse_lin | 0.0081 | 8.46 |
| cg-mlp-m16.mse_smooth - sign-mlp-m16.mse_smooth | -0.0264 | -7.50 |
| gpr-m16.mse_smooth - sign-mlp-m16.mse_smooth | -0.0277 | -4.49 |
| appnp-m16.mse_lin - cg-ridge-m16.mse_lin | 0.0024 | 6.57 |
| forecast-recur-m16.mse_recur - sign-mlp-m16.mse_recur | -0.0036 | -1.47 |
| forecast-recur-m16.mse_recur - recur-run-m16.mse_recur | 0.0306 | 10.42 |
| distill-sign-m16.mse_recur - recur-full.mse_recur | 0.0219 | 11.91 |
| sign-mlp-m16.mse_recur - recur-full.mse_recur | 0.0342 | 14.59 |
| cg-ridge-m16.mse_lin - ppr-exact-ridge.mse_lin | 0.0000 | 2.05 |

