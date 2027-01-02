# Idea 25 retest

seeds: [2501, 2502, 2503, 2504, 2505, 2506, 2507, 2508]
cluster accuracy: 1.000 ± 0.001
weak-graph cluster accuracy: 0.199 ± 0.013
mean graph-community window: 64.0 ± 0.0
window purity: 1.000 ± 0.001
elapsed_s: 55.60

## weak graph, piecewise fine bags
strong local-LAO RMSE: 0.381 ± 0.225
weak local-LAO RMSE: 1.455 ± 0.338
fine community-head RMSE: 0.039 ± 0.011
weak minus strong: 1.074, t=8.77

## piecewise_fine
bags 32
eco vs LAO-linear slope gap: 0.000000 ± 0.000000
local-LAO vs LAO-interactions gap: 0.000000 ± 0.000000
local-LAO vs grouped ecological gap: 0.000000 ± 0.000000
smooth lambda: 0.0010 ± 0.0000
recon mu: 8.7501 ± 3.5352
y reconstruction RMSE: 1.258 ± 0.037
roughness y 28.116 ± 1.914; roughness beta 4.939 ± 0.273
local-LAO bag R^2: 0.986 ± 0.007
CMI Spearman: fine 0.929 ± 0.040; recon 0.208 ± 0.428; broadcast 0.211 ± 0.491
eco: RMSE 1.138 ± 0.045; sign 0.500 ± 0.000; |slope| Spearman nan ± nan
lao_linear: RMSE 1.138 ± 0.045; sign 0.500 ± 0.000; |slope| Spearman nan ± nan
lao_rff: RMSE 2.065 ± 0.337; sign 0.504 ± 0.022; |slope| Spearman 0.004 ± 0.058
local_lao_graph: RMSE 0.382 ± 0.121; sign 0.953 ± 0.065; |slope| Spearman 0.755 ± 0.120
local_lao_oracle: RMSE 0.381 ± 0.121; sign 0.953 ± 0.065; |slope| Spearman 0.756 ± 0.120
smooth_heads: RMSE 0.980 ± 0.072; sign 0.664 ± 0.099; |slope| Spearman 0.225 ± 0.117
signal_then_hop: RMSE 1.094 ± 0.004; sign 0.890 ± 0.080; |slope| Spearman 0.401 ± 0.288
signal_then_comm: RMSE 1.094 ± 0.004; sign 0.891 ± 0.080; |slope| Spearman 0.402 ± 0.288
fine_community: RMSE 0.038 ± 0.010; sign 1.000 ± 0.000; |slope| Spearman 0.933 ± 0.015
fine_hop: RMSE 0.044 ± 0.016; sign 1.000 ± 0.001; |slope| Spearman 0.933 ± 0.015
local_minus_eco: -0.755, t=-17.63
local_minus_lao: -0.755, t=-17.63
local_minus_rff: -1.683, t=-11.29
local_minus_fine_hop: 0.338, t=8.07
local_minus_fine_community: 0.344, t=8.26
local_minus_smooth: -0.598, t=-15.56
smooth_minus_eco: -0.158, t=-6.65
smooth_minus_fine_community: 0.942, t=39.59
signal_minus_fine_community: 1.056, t=296.60
oracle_minus_graph: -0.001, t=-1.00

## piecewise_coarse
bags 8
eco vs LAO-linear slope gap: 0.000000 ± 0.000000
local-LAO vs LAO-interactions gap: 0.000000 ± 0.000000
local-LAO vs grouped ecological gap: 0.000000 ± 0.000000
smooth lambda: 88.7500 ± 31.8198
recon mu: 5.0005 ± 5.3447
y reconstruction RMSE: 1.262 ± 0.034
roughness y 28.205 ± 1.657; roughness beta 4.939 ± 0.273
local-LAO bag R^2: 1.000 ± 0.000
CMI Spearman: fine 0.943 ± 0.018; recon 0.051 ± 0.539; broadcast 0.190 ± 0.000
eco: RMSE 1.227 ± 0.099; sign 0.500 ± 0.000; |slope| Spearman nan ± nan
lao_linear: RMSE 1.227 ± 0.099; sign 0.500 ± 0.000; |slope| Spearman nan ± nan
lao_rff: RMSE 1.487 ± 0.136; sign 0.508 ± 0.019; |slope| Spearman -0.009 ± 0.039
local_lao_graph: RMSE 1.085 ± 0.005; sign 0.766 ± 0.170; |slope| Spearman 0.135 ± 0.537
local_lao_oracle: RMSE 1.085 ± 0.005; sign 0.766 ± 0.170; |slope| Spearman 0.135 ± 0.537
smooth_heads: RMSE 1.142 ± 0.041; sign 0.500 ± 0.000; |slope| Spearman 0.100 ± 0.127
signal_then_hop: RMSE 1.096 ± 0.000; sign 0.563 ± 0.189; |slope| Spearman -0.033 ± 0.392
signal_then_comm: RMSE 1.096 ± 0.000; sign 0.562 ± 0.189; |slope| Spearman -0.034 ± 0.393
fine_community: RMSE 0.034 ± 0.007; sign 1.000 ± 0.000; |slope| Spearman 0.942 ± 0.015
fine_hop: RMSE 0.040 ± 0.018; sign 1.000 ± 0.001; |slope| Spearman 0.942 ± 0.016
local_minus_eco: -0.142, t=-4.07
local_minus_lao: -0.142, t=-4.07
local_minus_rff: -0.402, t=-8.21
local_minus_fine_hop: 1.046, t=146.55
local_minus_fine_community: 1.051, t=301.70
local_minus_smooth: -0.057, t=-3.88
smooth_minus_eco: -0.086, t=-2.54
smooth_minus_fine_community: 1.108, t=88.63
signal_minus_fine_community: 1.061, t=437.38
oracle_minus_graph: -0.000, t=-1.00

## piecewise_mixed
bags 32
eco vs LAO-linear slope gap: 0.000000 ± 0.000000
local-LAO vs LAO-interactions gap: 0.000000 ± 0.000000
local-LAO vs grouped ecological gap: nan ± nan
smooth lambda: 0.0010 ± 0.0000
recon mu: 7.5014 ± 4.6266
y reconstruction RMSE: 1.259 ± 0.042
roughness y 28.090 ± 1.852; roughness beta 4.939 ± 0.273
local-LAO bag R^2: 0.970 ± 0.019
CMI Spearman: fine 0.938 ± 0.036; recon 0.321 ± 0.433; broadcast 0.369 ± 0.347
eco: RMSE 1.133 ± 0.051; sign 0.500 ± 0.000; |slope| Spearman nan ± nan
lao_linear: RMSE 1.133 ± 0.051; sign 0.500 ± 0.000; |slope| Spearman nan ± nan
lao_rff: RMSE 1.748 ± 0.221; sign 0.502 ± 0.015; |slope| Spearman -0.004 ± 0.043
local_lao_graph: RMSE 0.241 ± 0.061; sign 0.984 ± 0.044; |slope| Spearman 0.865 ± 0.064
local_lao_oracle: RMSE 0.238 ± 0.058; sign 1.000 ± 0.000; |slope| Spearman 0.865 ± 0.063
smooth_heads: RMSE 0.976 ± 0.057; sign 0.688 ± 0.116; |slope| Spearman 0.283 ± 0.151
signal_then_hop: RMSE 1.090 ± 0.011; sign 0.906 ± 0.088; |slope| Spearman 0.542 ± 0.226
signal_then_comm: RMSE 1.090 ± 0.011; sign 0.906 ± 0.088; |slope| Spearman 0.542 ± 0.226
fine_community: RMSE 0.037 ± 0.010; sign 1.000 ± 0.000; |slope| Spearman 0.930 ± 0.017
fine_hop: RMSE 0.042 ± 0.018; sign 1.000 ± 0.001; |slope| Spearman 0.931 ± 0.018
local_minus_eco: -0.892, t=-25.76
local_minus_lao: -0.892, t=-25.76
local_minus_rff: -1.507, t=-21.50
local_minus_fine_hop: 0.200, t=8.95
local_minus_fine_community: 0.205, t=8.59
local_minus_smooth: -0.735, t=-20.68
smooth_minus_eco: -0.157, t=-16.20
smooth_minus_fine_community: 0.939, t=53.17
signal_minus_fine_community: 1.053, t=193.63
oracle_minus_graph: -0.003, t=-1.00

## smooth_fine
bags 32
eco vs LAO-linear slope gap: 0.000000 ± 0.000000
local-LAO vs LAO-interactions gap: 0.000000 ± 0.000000
local-LAO vs grouped ecological gap: 0.000000 ± 0.000000
smooth lambda: 0.0010 ± 0.0000
recon mu: 6.2639 ± 5.1564
y reconstruction RMSE: 1.264 ± 0.057
roughness y 27.452 ± 2.679; roughness beta 4.212 ± 0.217
local-LAO bag R^2: 0.978 ± 0.009
CMI Spearman: fine 0.952 ± 0.031; recon 0.313 ± 0.297; broadcast 0.229 ± 0.324
eco: RMSE 1.205 ± 0.066; sign 0.558 ± 0.115; |slope| Spearman nan ± nan
lao_linear: RMSE 1.205 ± 0.066; sign 0.558 ± 0.115; |slope| Spearman nan ± nan
lao_rff: RMSE 1.843 ± 0.268; sign 0.500 ± 0.037; |slope| Spearman -0.009 ± 0.041
local_lao_graph: RMSE 0.744 ± 0.404; sign 0.811 ± 0.130; |slope| Spearman 0.740 ± 0.149
local_lao_oracle: RMSE 0.744 ± 0.404; sign 0.811 ± 0.131; |slope| Spearman 0.740 ± 0.149
smooth_heads: RMSE 1.041 ± 0.087; sign 0.669 ± 0.129; |slope| Spearman 0.244 ± 0.127
signal_then_hop: RMSE 1.144 ± 0.012; sign 0.815 ± 0.141; |slope| Spearman 0.493 ± 0.170
signal_then_comm: RMSE 1.144 ± 0.012; sign 0.815 ± 0.141; |slope| Spearman 0.494 ± 0.170
fine_community: RMSE 0.247 ± 0.023; sign 0.933 ± 0.040; |slope| Spearman 0.874 ± 0.041
fine_hop: RMSE 0.247 ± 0.023; sign 0.933 ± 0.039; |slope| Spearman 0.874 ± 0.041
local_minus_eco: -0.461, t=-3.01
local_minus_lao: -0.461, t=-3.01
local_minus_rff: -1.099, t=-6.73
local_minus_fine_hop: 0.497, t=3.36
local_minus_fine_community: 0.497, t=3.36
local_minus_smooth: -0.297, t=-2.10
smooth_minus_eco: -0.164, t=-8.21
smooth_minus_fine_community: 0.794, t=24.41
signal_minus_fine_community: 0.897, t=96.57
oracle_minus_graph: -0.000, t=-1.00

## smooth_coarse
bags 8
eco vs LAO-linear slope gap: 0.000000 ± 0.000000
local-LAO vs LAO-interactions gap: 0.000000 ± 0.000000
local-LAO vs grouped ecological gap: 0.000000 ± 0.000000
smooth lambda: 53.7501 ± 49.5514
recon mu: 1.3758 ± 3.5022
y reconstruction RMSE: 1.267 ± 0.049
roughness y 27.409 ± 2.373; roughness beta 4.212 ± 0.217
local-LAO bag R^2: 1.000 ± 0.000
CMI Spearman: fine 0.943 ± 0.038; recon 0.271 ± 0.248; broadcast -0.429 ± 0.000
eco: RMSE 1.372 ± 0.253; sign 0.541 ± 0.123; |slope| Spearman nan ± nan
lao_linear: RMSE 1.372 ± 0.253; sign 0.541 ± 0.123; |slope| Spearman nan ± nan
lao_rff: RMSE 1.502 ± 0.173; sign 0.495 ± 0.036; |slope| Spearman -0.038 ± 0.046
local_lao_graph: RMSE 1.137 ± 0.008; sign 0.765 ± 0.085; |slope| Spearman 0.239 ± 0.251
local_lao_oracle: RMSE 1.137 ± 0.008; sign 0.765 ± 0.085; |slope| Spearman 0.239 ± 0.251
smooth_heads: RMSE 1.314 ± 0.201; sign 0.541 ± 0.123; |slope| Spearman 0.106 ± 0.130
signal_then_hop: RMSE 1.149 ± 0.001; sign 0.507 ± 0.134; |slope| Spearman 0.379 ± 0.185
signal_then_comm: RMSE 1.149 ± 0.001; sign 0.507 ± 0.134; |slope| Spearman 0.379 ± 0.185
fine_community: RMSE 0.248 ± 0.025; sign 0.931 ± 0.042; |slope| Spearman 0.870 ± 0.046
fine_hop: RMSE 0.248 ± 0.025; sign 0.930 ± 0.042; |slope| Spearman 0.870 ± 0.046
local_minus_eco: -0.235, t=-2.59
local_minus_lao: -0.235, t=-2.59
local_minus_rff: -0.365, t=-5.73
local_minus_fine_hop: 0.889, t=98.49
local_minus_fine_community: 0.889, t=98.96
local_minus_smooth: -0.177, t=-2.44
smooth_minus_eco: -0.058, t=-2.37
smooth_minus_fine_community: 1.066, t=14.62
signal_minus_fine_community: 0.901, t=105.11
oracle_minus_graph: 0.000, t=1.00

piecewise_coarse_minus_fine_local: 0.703, t=16.27
smooth_coarse_minus_fine_smooth: 0.273, t=3.35
