# Idea 52 resolution retrofitting

CPU seconds: 15.3
Seeds: 8
Fine nodes: 1152; coarse nodes: 36; communities: 6; train labels: 288; val labels: 64

## cancelled

coarse |slope| 0.738 ± 0.354; fine |slope| 1.600 ± 0.000; coarse GNN MSE 0.078 ± 0.009 vs coarse y var 0.090 ± 0.012; fine-head support 0.706 ± 0.033; scratch-head support 0.706 ± 0.033; gate uses fine head on 0.375 ± 0.029; oracle support 0.845 ± 0.040; oracle direct slope RMSE 0.423 ± 0.075; oracle direct sign 0.990 ± 0.005

| method | test MSE | slope RMSE | sign acc |
|---|---:|---:|---:|
| copy_down | 2.892 ± 0.156 | 1.600 ± 0.000 | 0.463 ± 0.030 |
| coef_down | 4.599 ± 1.657 | 1.899 ± 0.263 | 0.495 ± 0.008 |
| zero_shot | 2.893 ± 0.205 | 1.622 ± 0.030 | 0.498 ± 0.009 |
| scratch_gnn | 2.817 ± 0.202 | 1.607 ± 0.008 | 0.501 ± 0.017 |
| scratch_head | 1.346 ± 0.176 | 0.931 ± 0.095 | 0.838 ± 0.097 |
| blend | 2.787 ± 0.177 | 1.603 ± 0.004 | 0.502 ± 0.017 |
| ordinary_retrofit | 2.777 ± 0.174 | 1.601 ± 0.002 | 0.495 ± 0.022 |
| lcmi_retrofit | 1.549 ± 0.246 | 1.073 ± 0.112 | 0.808 ± 0.043 |
| oracle_head | 1.459 ± 0.700 | 0.761 ± 0.154 | 0.919 ± 0.064 |

lcmi_retrofit minus baseline (negative means retrofit is better):

- vs copy_down: MSE diff -1.343, t = -13.59; slope diff -0.527, t = -13.33
- vs scratch_gnn: MSE diff -1.268, t = -10.35; slope diff -0.534, t = -12.98
- vs scratch_head: MSE diff +0.203, t = 1.74; slope diff +0.142, t = 3.17
- vs ordinary_retrofit: MSE diff -1.228, t = -11.54; slope diff -0.528, t = -13.24
- vs coef_down: MSE diff -3.049, t = -5.19; slope diff -0.826, t = -8.85
- vs blend: MSE diff -1.238, t = -11.86; slope diff -0.530, t = -13.14
- vs zero_shot: MSE diff -1.343, t = -10.79; slope diff -0.549, t = -12.37

## aligned

coarse |slope| 1.292 ± 0.068; fine |slope| 1.600 ± 0.000; coarse GNN MSE 0.066 ± 0.017 vs coarse y var 0.086 ± 0.017; fine-head support 0.718 ± 0.017; scratch-head support 0.718 ± 0.017; gate uses fine head on 0.200 ± 0.044; oracle support 0.845 ± 0.029; oracle direct slope RMSE 0.407 ± 0.104; oracle direct sign 0.991 ± 0.009

| method | test MSE | slope RMSE | sign acc |
|---|---:|---:|---:|
| copy_down | 2.821 ± 0.109 | 1.600 ± 0.000 | 0.463 ± 0.022 |
| coef_down | 0.552 ± 0.194 | 0.533 ± 0.149 | 0.984 ± 0.030 |
| zero_shot | 2.934 ± 0.340 | 1.672 ± 0.067 | 0.500 ± 0.007 |
| scratch_gnn | 2.720 ± 0.143 | 1.601 ± 0.017 | 0.513 ± 0.031 |
| scratch_head | 0.856 ± 0.116 | 0.697 ± 0.081 | 0.928 ± 0.021 |
| blend | 2.720 ± 0.129 | 1.598 ± 0.008 | 0.512 ± 0.031 |
| ordinary_retrofit | 2.693 ± 0.118 | 1.598 ± 0.007 | 0.507 ± 0.028 |
| lcmi_retrofit | 1.494 ± 0.228 | 1.057 ± 0.082 | 0.805 ± 0.037 |
| oracle_head | 0.745 ± 0.201 | 0.587 ± 0.120 | 0.951 ± 0.024 |

lcmi_retrofit minus baseline (negative means retrofit is better):

- vs copy_down: MSE diff -1.327, t = -15.30; slope diff -0.543, t = -18.65
- vs scratch_gnn: MSE diff -1.226, t = -12.52; slope diff -0.544, t = -17.33
- vs scratch_head: MSE diff +0.638, t = 10.37; slope diff +0.360, t = 14.93
- vs ordinary_retrofit: MSE diff -1.200, t = -13.96; slope diff -0.541, t = -18.15
- vs coef_down: MSE diff +0.942, t = 8.68; slope diff +0.525, t = 7.61
- vs blend: MSE diff -1.227, t = -12.97; slope diff -0.540, t = -17.86
- vs zero_shot: MSE diff -1.440, t = -9.23; slope diff -0.615, t = -13.41

