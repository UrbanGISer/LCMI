# Idea 21 GNN retrofit

CPU seconds: 178.5
Seeds: 8
Nodes: 512; communities: 8; train labels: 192; val labels: 48

## linear

window purity 0.912 ± 0.004; |beta| 1.351 ± 0.005; direct labeled support 7.144 ± 0.218; surrogate window 20.099 ± 0.221; GNN val MSE 0.109 ± 0.031; epochs 85.250 ± 14.782; GNN |nb response| 0.263 ± 0.040; true |nb response| 0.000 ± 0.000

| method | test MSE | fidelity MSE | slope RMSE | sign acc | response RMSE |
|---|---:|---:|---:|---:|---:|
| gnn | 0.161 ± 0.040 | 0.000 ± 0.000 | 0.402 ± 0.074 | 0.990 ± 0.015 | 0.000 ± 0.000 |
| global_linear | 2.081 ± 0.153 | 1.811 ± 0.146 | 1.369 ± 0.016 | 0.496 ± 0.020 | 1.346 ± 0.061 |
| lime | 0.159 ± 0.040 | 0.004 ± 0.001 | 0.349 ± 0.063 | 0.993 ± 0.010 | 0.188 ± 0.033 |
| surrogate | 0.160 ± 0.039 | 0.064 ± 0.019 | 0.252 ± 0.033 | 1.000 ± 0.000 | 0.402 ± 0.067 |
| surrogate_nb | 0.167 ± 0.040 | 0.064 ± 0.018 | 0.255 ± 0.036 | 1.000 ± 0.001 | 0.402 ± 0.068 |
| direct_head | 0.497 ± 0.085 | 0.419 ± 0.075 | 0.494 ± 0.036 | 0.955 ± 0.015 | 0.588 ± 0.054 |
| direct_head_nb | 0.581 ± 0.071 | 0.502 ± 0.062 | 0.503 ± 0.031 | 0.951 ± 0.017 | 0.594 ± 0.049 |
| retrofit | 0.163 ± 0.038 | 0.065 ± 0.019 | 0.251 ± 0.035 | 1.000 ± 0.000 | 0.392 ± 0.065 |
| retrofit_nb | 0.164 ± 0.038 | 0.063 ± 0.019 | 0.251 ± 0.035 | 1.000 ± 0.000 | 0.392 ± 0.066 |

Paired differences, first method minus second (negative means first is better):

- retrofit vs lime: test_mse diff 0.004, t = 0.70; slope_rmse diff -0.099, t = -6.81; resp_rmse diff 0.204, t = 16.08; fidelity_mse diff 0.060, t = 9.36
- retrofit vs surrogate: test_mse diff 0.003, t = 2.75; slope_rmse diff -0.001, t = -0.55; resp_rmse diff -0.010, t = -6.46; fidelity_mse diff 0.001, t = 1.04
- retrofit vs direct_head: test_mse diff -0.333, t = -11.25; slope_rmse diff -0.243, t = -13.53; resp_rmse diff -0.196, t = -17.61; fidelity_mse diff -0.355, t = -13.90
- retrofit vs gnn: test_mse diff 0.002, t = 0.28; slope_rmse diff -0.151, t = -7.66; resp_rmse diff 0.392, t = 16.97; fidelity_mse diff 0.065, t = 9.55
- retrofit_nb vs direct_head: test_mse diff -0.333, t = -11.12; slope_rmse diff -0.243, t = -13.50; resp_rmse diff -0.196, t = -17.66; fidelity_mse diff -0.356, t = -13.97
- retrofit_nb vs surrogate: test_mse diff 0.003, t = 2.09; slope_rmse diff -0.001, t = -0.42; resp_rmse diff -0.010, t = -6.77; fidelity_mse diff -0.001, t = -0.83
- surrogate vs direct_head: test_mse diff -0.336, t = -11.51; slope_rmse diff -0.242, t = -14.03; resp_rmse diff -0.186, t = -16.25; fidelity_mse diff -0.356, t = -13.93
- direct_head vs gnn: test_mse diff 0.335, t = 12.08; slope_rmse diff 0.092, t = 3.08; resp_rmse diff 0.588, t = 30.87; fidelity_mse diff 0.419, t = 15.75
- lime vs gnn: test_mse diff -0.002, t = -1.49; slope_rmse diff -0.052, t = -7.49; resp_rmse diff 0.188, t = 16.22; fidelity_mse diff 0.004, t = 11.63

Neighborhood-response readout:

- gnn: nb RMSE vs truth 0.329 ± 0.054
- surrogate_nb: nb slope RMSE vs truth 0.592 ± 0.084; nb slope RMSE vs GNN 0.650 ± 0.078
- direct_head_nb: nb slope RMSE vs truth 1.233 ± 0.227
- retrofit_nb: nb slope RMSE vs truth 0.174 ± 0.033; nb slope RMSE vs GNN 0.283 ± 0.054

## interaction

window purity 0.912 ± 0.004; |beta| 0.770 ± 0.056; direct labeled support 7.144 ± 0.218; surrogate window 20.099 ± 0.221; GNN val MSE 0.159 ± 0.033; epochs 122.875 ± 50.215; GNN |nb response| 2.751 ± 0.144; true |nb response| 3.269 ± 0.140

| method | test MSE | fidelity MSE | slope RMSE | sign acc | response RMSE |
|---|---:|---:|---:|---:|---:|
| gnn | 0.221 ± 0.043 | 0.000 ± 0.000 | 0.577 ± 0.092 | 0.826 ± 0.029 | 0.000 ± 0.000 |
| global_linear | 1.089 ± 0.265 | 0.741 ± 0.139 | 0.954 ± 0.065 | 0.582 ± 0.052 | 0.930 ± 0.084 |
| lime | 0.212 ± 0.044 | 0.006 ± 0.002 | 0.452 ± 0.072 | 0.880 ± 0.039 | 0.284 ± 0.050 |
| surrogate | 0.788 ± 0.185 | 0.522 ± 0.096 | 0.894 ± 0.058 | 0.633 ± 0.078 | 0.899 ± 0.073 |
| surrogate_nb | 0.696 ± 0.168 | 0.450 ± 0.081 | 0.887 ± 0.053 | 0.644 ± 0.072 | 0.893 ± 0.072 |
| direct_head | 1.870 ± 0.479 | 1.553 ± 0.381 | 1.071 ± 0.061 | 0.572 ± 0.070 | 1.053 ± 0.071 |
| direct_head_nb | 2.039 ± 0.453 | 1.717 ± 0.324 | 1.035 ± 0.054 | 0.585 ± 0.073 | 1.017 ± 0.060 |
| retrofit | 0.803 ± 0.181 | 0.530 ± 0.094 | 0.874 ± 0.052 | 0.653 ± 0.075 | 0.874 ± 0.070 |
| retrofit_nb | 0.820 ± 0.184 | 0.543 ± 0.100 | 0.865 ± 0.047 | 0.654 ± 0.073 | 0.866 ± 0.069 |

Paired differences, first method minus second (negative means first is better):

- retrofit vs lime: test_mse diff 0.591, t = 11.00; slope_rmse diff 0.422, t = 17.31; resp_rmse diff 0.590, t = 27.51; fidelity_mse diff 0.524, t = 15.77
- retrofit vs surrogate: test_mse diff 0.015, t = 3.64; slope_rmse diff -0.020, t = -7.93; resp_rmse diff -0.026, t = -15.58; fidelity_mse diff 0.008, t = 2.59
- retrofit vs direct_head: test_mse diff -1.067, t = -9.19; slope_rmse diff -0.197, t = -13.12; resp_rmse diff -0.180, t = -12.16; fidelity_mse diff -1.023, t = -9.33
- retrofit vs gnn: test_mse diff 0.582, t = 10.94; slope_rmse diff 0.297, t = 9.39; resp_rmse diff 0.874, t = 35.07; fidelity_mse diff 0.530, t = 15.86
- retrofit_nb vs direct_head: test_mse diff -1.050, t = -9.10; slope_rmse diff -0.206, t = -13.42; resp_rmse diff -0.187, t = -12.53; fidelity_mse diff -1.010, t = -9.08
- retrofit_nb vs surrogate: test_mse diff 0.032, t = 3.54; slope_rmse diff -0.029, t = -6.29; resp_rmse diff -0.033, t = -10.54; fidelity_mse diff 0.021, t = 2.17
- surrogate vs direct_head: test_mse diff -1.082, t = -9.47; slope_rmse diff -0.177, t = -10.97; resp_rmse diff -0.154, t = -10.30; fidelity_mse diff -1.031, t = -9.49
- direct_head vs gnn: test_mse diff 1.649, t = 10.38; slope_rmse diff 0.494, t = 17.07; resp_rmse diff 1.053, t = 41.90; fidelity_mse diff 1.553, t = 11.54
- lime vs gnn: test_mse diff -0.009, t = -4.71; slope_rmse diff -0.125, t = -9.60; resp_rmse diff 0.284, t = 16.05; fidelity_mse diff 0.006, t = 9.42

Neighborhood-response readout:

- gnn: nb RMSE vs truth 1.499 ± 0.149
- surrogate_nb: nb slope RMSE vs truth 4.001 ± 0.127; nb slope RMSE vs GNN 3.235 ± 0.205
- direct_head_nb: nb slope RMSE vs truth 4.551 ± 0.139
- retrofit_nb: nb slope RMSE vs truth 3.949 ± 0.133; nb slope RMSE vs GNN 3.110 ± 0.217

