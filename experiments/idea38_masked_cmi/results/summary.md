seeds=8 communities=16 local_n=80 elapsed_s=272.8
cubic oracle Spearman vs beta: 0.985

## linear
linear_ksg         0.877 ± 0.069
spline_ksg         0.893 ± 0.071  vs linear_ksg +0.016 t=1.16  vs spline_ksg +0.000 t=0.00
mlp_resid_ksg      0.880 ± 0.070  vs linear_ksg +0.003 t=0.11  vs spline_ksg -0.013 t=-0.65
linear_head        0.967 ± 0.020  vs linear_ksg +0.090 t=4.17  vs spline_ksg +0.074 t=3.39
linear_gauss_cf    0.899 ± 0.060  vs linear_ksg +0.022 t=1.59  vs spline_ksg +0.006 t=0.25
spline_gauss_cf    0.872 ± 0.065  vs linear_ksg -0.005 t=-0.51  vs spline_ksg -0.021 t=-1.32
masked_local       0.763 ± 0.126  vs linear_ksg -0.114 t=-3.24  vs spline_ksg -0.130 t=-2.87
pair_local         0.791 ± 0.117  vs linear_ksg -0.086 t=-2.31  vs spline_ksg -0.102 t=-2.34
masked_shared      0.480 ± 0.285  vs linear_ksg -0.397 t=-4.38  vs spline_ksg -0.413 t=-4.34
shared_ridge       0.855 ± 0.133  vs linear_ksg -0.022 t=-0.54  vs spline_ksg -0.038 t=-0.73
masked_local - pair_local: -0.028 t=-0.77
masked_shared - masked_local: -0.283 t=-3.88
neg_frac: {"masked_local": 0.359375, "pair_local": 0.28125, "masked_shared": 0.90625, "shared_ridge": 0.0546875, "linear_gauss_cf": 0.0390625, "spline_gauss_cf": 0.1796875}

## confound
linear_ksg         0.693 ± 0.140
spline_ksg         0.887 ± 0.066  vs linear_ksg +0.194 t=5.61  vs spline_ksg +0.000 t=0.00
mlp_resid_ksg      0.890 ± 0.054  vs linear_ksg +0.197 t=4.44  vs spline_ksg +0.003 t=0.13
linear_head        0.628 ± 0.157  vs linear_ksg -0.066 t=-0.75  vs spline_ksg -0.259 t=-4.11
linear_gauss_cf    0.547 ± 0.108  vs linear_ksg -0.146 t=-3.32  vs spline_ksg -0.340 t=-8.03
spline_gauss_cf    0.743 ± 0.168  vs linear_ksg +0.050 t=0.71  vs spline_ksg -0.144 t=-2.25
masked_local       0.282 ± 0.212  vs linear_ksg -0.411 t=-5.65  vs spline_ksg -0.605 t=-7.39
pair_local         0.224 ± 0.290  vs linear_ksg -0.469 t=-4.71  vs spline_ksg -0.663 t=-6.10
masked_shared      0.264 ± 0.171  vs linear_ksg -0.429 t=-6.76  vs spline_ksg -0.623 t=-9.04
shared_ridge       0.353 ± 0.210  vs linear_ksg -0.341 t=-5.42  vs spline_ksg -0.534 t=-6.91
masked_local - pair_local: +0.057 t=0.81
masked_shared - masked_local: -0.018 t=-0.29
neg_frac: {"masked_local": 0.671875, "pair_local": 0.6875, "masked_shared": 0.703125, "shared_ridge": 0.4453125, "linear_gauss_cf": 0.3828125, "spline_gauss_cf": 0.1953125}

## cubic
linear_ksg         0.612 ± 0.208
spline_ksg         0.612 ± 0.198  vs linear_ksg -0.001 t=-0.03  vs spline_ksg +0.000 t=0.00
mlp_resid_ksg      0.584 ± 0.123  vs linear_ksg -0.029 t=-0.43  vs spline_ksg -0.028 t=-0.51
linear_head        0.899 ± 0.022  vs linear_ksg +0.286 t=3.92  vs spline_ksg +0.287 t=4.16
linear_gauss_cf    0.163 ± 0.182  vs linear_ksg -0.450 t=-4.90  vs spline_ksg -0.449 t=-5.18
spline_gauss_cf    0.469 ± 0.228  vs linear_ksg -0.143 t=-1.25  vs spline_ksg -0.143 t=-1.20
masked_local       -0.158 ± 0.254  vs linear_ksg -0.771 t=-5.86  vs spline_ksg -0.770 t=-5.77
pair_local         -0.034 ± 0.236  vs linear_ksg -0.647 t=-4.87  vs spline_ksg -0.646 t=-4.88
masked_shared      0.112 ± 0.340  vs linear_ksg -0.500 t=-3.08  vs spline_ksg -0.500 t=-2.98
shared_ridge       -0.096 ± 0.266  vs linear_ksg -0.708 t=-5.41  vs spline_ksg -0.707 t=-5.23
masked_local - pair_local: -0.124 t=-2.86
masked_shared - masked_local: +0.271 t=4.20
neg_frac: {"masked_local": 0.421875, "pair_local": 0.328125, "masked_shared": 0.6640625, "shared_ridge": 0.2109375, "linear_gauss_cf": 0.0234375, "spline_gauss_cf": 0.0}
