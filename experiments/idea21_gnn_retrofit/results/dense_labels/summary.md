# Idea 21 GNN retrofit

CPU seconds: 30.5
Seeds: 4
Nodes: 512; communities: 8; train labels: 320; val labels: 48

## linear

window purity 0.911 ± 0.004; |beta| 1.352 ± 0.006; direct labeled support 11.988 ± 0.236; surrogate window 20.156 ± 0.464; GNN val MSE 0.115 ± 0.061; epochs 182.250 ± 72.380; GNN |nb response| 0.277 ± 0.016; true |nb response| 0.000 ± 0.000

| method | test MSE | fidelity MSE | slope RMSE | sign acc | response RMSE |
|---|---:|---:|---:|---:|---:|
| gnn | 0.134 ± 0.024 | 0.000 ± 0.000 | 0.363 ± 0.049 | 0.997 ± 0.004 | 0.000 ± 0.000 |
| global_linear | 2.019 ± 0.201 | 1.869 ± 0.181 | 1.358 ± 0.022 | 0.488 ± 0.036 | 1.371 ± 0.035 |
| lime | 0.128 ± 0.018 | 0.006 ± 0.003 | 0.276 ± 0.017 | 0.998 ± 0.003 | 0.238 ± 0.048 |
| surrogate | 0.143 ± 0.024 | 0.065 ± 0.025 | 0.244 ± 0.028 | 1.000 ± 0.000 | 0.402 ± 0.063 |
| surrogate_nb | 0.144 ± 0.022 | 0.065 ± 0.026 | 0.253 ± 0.031 | 1.000 ± 0.000 | 0.406 ± 0.065 |
| direct_head | 0.203 ± 0.020 | 0.141 ± 0.026 | 0.299 ± 0.019 | 0.997 ± 0.004 | 0.449 ± 0.038 |
| direct_head_nb | 0.241 ± 0.017 | 0.179 ± 0.005 | 0.316 ± 0.020 | 0.997 ± 0.004 | 0.455 ± 0.040 |
| retrofit | 0.143 ± 0.022 | 0.067 ± 0.026 | 0.238 ± 0.030 | 1.000 ± 0.000 | 0.393 ± 0.060 |
| retrofit_nb | 0.143 ± 0.021 | 0.065 ± 0.026 | 0.238 ± 0.030 | 1.000 ± 0.000 | 0.393 ± 0.060 |

Paired differences, first method minus second (negative means first is better):

- retrofit vs lime: test_mse diff 0.016, t = 1.74; slope_rmse diff -0.037, t = -2.06; resp_rmse diff 0.155, t = 9.22; fidelity_mse diff 0.061, t = 4.99
- retrofit vs surrogate: test_mse diff -0.000, t = -0.07; slope_rmse diff -0.006, t = -1.79; resp_rmse diff -0.009, t = -4.17; fidelity_mse diff 0.001, t = 2.09
- retrofit vs direct_head: test_mse diff -0.060, t = -5.77; slope_rmse diff -0.061, t = -4.86; resp_rmse diff -0.056, t = -3.83; fidelity_mse diff -0.074, t = -9.94
- retrofit vs gnn: test_mse diff 0.010, t = 1.32; slope_rmse diff -0.125, t = -4.19; resp_rmse diff 0.393, t = 13.08; fidelity_mse diff 0.067, t = 5.18
- retrofit_nb vs direct_head: test_mse diff -0.060, t = -5.98; slope_rmse diff -0.061, t = -4.89; resp_rmse diff -0.056, t = -3.85; fidelity_mse diff -0.076, t = -9.73
- retrofit_nb vs surrogate: test_mse diff -0.001, t = -0.34; slope_rmse diff -0.006, t = -1.73; resp_rmse diff -0.009, t = -4.02; fidelity_mse diff -0.000, t = -0.19
- surrogate vs direct_head: test_mse diff -0.060, t = -5.49; slope_rmse diff -0.055, t = -4.76; resp_rmse diff -0.047, t = -2.89; fidelity_mse diff -0.076, t = -10.55
- direct_head vs gnn: test_mse diff 0.069, t = 6.16; slope_rmse diff -0.064, t = -1.96; resp_rmse diff 0.449, t = 23.47; fidelity_mse diff 0.141, t = 10.78
- lime vs gnn: test_mse diff -0.006, t = -1.39; slope_rmse diff -0.088, t = -5.37; resp_rmse diff 0.238, t = 9.85; fidelity_mse diff 0.006, t = 4.69

Neighborhood-response readout:

- gnn: nb RMSE vs truth 0.359 ± 0.044
- surrogate_nb: nb slope RMSE vs truth 0.578 ± 0.107; nb slope RMSE vs GNN 0.669 ± 0.120
- direct_head_nb: nb slope RMSE vs truth 0.886 ± 0.075
- retrofit_nb: nb slope RMSE vs truth 0.142 ± 0.040; nb slope RMSE vs GNN 0.329 ± 0.072

