seeds=8 tasks/seed=100 noise=0.35 elapsed=84.4s
dictionary atoms: mean k=4.00 (min 4, max 4)
wide dictionary atoms: mean k=9.00 (min 9, max 9)

## n_context=8 regime=in_family
span recovery MSE 0.0041 ± 0.0014; gated law rate 0.977 ± 0.020
method                 recovery            query    pred_sd
mean           1.0993 ± 0.0136  1.2195 ± 0.0151  0.000
poly           0.2623 ± 0.0820  0.3850 ± 0.0825  0.925
rbf            0.2668 ± 0.0489  0.3897 ± 0.0470  0.929
law_dict       0.3816 ± 0.0319  0.5051 ± 0.0370  0.817
law_wide       0.6992 ± 0.0537  0.8195 ± 0.0581  0.633
law_proto      0.1821 ± 0.0452  0.3050 ± 0.0464  0.953
law_gated      0.3838 ± 0.0319  0.5073 ± 0.0370  0.816
law_permuted   1.4263 ± 0.0897  1.5449 ± 0.0910  0.290
  law_dict_minus_rbf: diff=+0.1148  t=+6.27
  law_wide_minus_rbf: diff=+0.4324  t=+28.54
  law_proto_minus_rbf: diff=-0.0847  t=-4.52
  law_proto_minus_law_dict: diff=-0.1995  t=-9.77
  law_gated_minus_rbf: diff=+0.1170  t=+6.36
  law_dict_minus_poly: diff=+0.1193  t=+3.49
  law_permuted_minus_law_dict: diff=+1.0447  t=+29.50
  law_gated_minus_mean_query: diff=-0.7123  t=-68.11
  law_dict_minus_mean_recovery: diff=-0.7177  t=-77.09

## n_context=8 regime=heldout_shape
span recovery MSE 0.0056 ± 0.0005; gated law rate 0.958 ± 0.015
method                 recovery            query    pred_sd
mean           1.1056 ± 0.0206  1.2332 ± 0.0237  0.000
poly           0.2886 ± 0.0585  0.4105 ± 0.0616  0.918
rbf            0.3215 ± 0.0472  0.4453 ± 0.0493  0.887
law_dict       0.4162 ± 0.0388  0.5370 ± 0.0391  0.785
law_wide       0.7256 ± 0.0495  0.8498 ± 0.0498  0.615
law_proto      0.3224 ± 0.0496  0.4456 ± 0.0481  0.865
law_gated      0.4192 ± 0.0395  0.5399 ± 0.0398  0.783
law_permuted   1.3943 ± 0.1416  1.5248 ± 0.1447  0.282
  law_dict_minus_rbf: diff=+0.0948  t=+5.47
  law_wide_minus_rbf: diff=+0.4041  t=+19.95
  law_proto_minus_rbf: diff=+0.0009  t=+0.05
  law_proto_minus_law_dict: diff=-0.0938  t=-5.52
  law_gated_minus_rbf: diff=+0.0977  t=+5.70
  law_dict_minus_poly: diff=+0.1276  t=+7.13
  law_permuted_minus_law_dict: diff=+0.9781  t=+19.61
  law_gated_minus_mean_query: diff=-0.6933  t=-41.92
  law_dict_minus_mean_recovery: diff=-0.6894  t=-44.69

## n_context=8 regime=ood
span recovery MSE 0.4826 ± 0.0391; gated law rate 0.749 ± 0.042
method                 recovery            query    pred_sd
mean           1.1464 ± 0.0313  1.2686 ± 0.0364  0.000
poly           1.1531 ± 0.0778  1.2755 ± 0.0723  0.509
rbf            0.9649 ± 0.1292  1.0900 ± 0.1264  0.841
law_dict       1.1798 ± 0.1407  1.3067 ± 0.1389  0.575
law_wide       0.7951 ± 0.0458  0.9184 ± 0.0417  0.605
law_proto      1.1685 ± 0.1247  1.2927 ± 0.1232  0.654
law_gated      1.1817 ± 0.1359  1.3088 ± 0.1347  0.558
law_permuted   1.4086 ± 0.1159  1.5310 ± 0.1139  0.259
  law_dict_minus_rbf: diff=+0.2148  t=+5.06
  law_wide_minus_rbf: diff=-0.1699  t=-3.90
  law_proto_minus_rbf: diff=+0.2035  t=+4.28
  law_proto_minus_law_dict: diff=-0.0113  t=-0.20
  law_gated_minus_rbf: diff=+0.2168  t=+5.10
  law_dict_minus_poly: diff=+0.0267  t=+0.95
  law_permuted_minus_law_dict: diff=+0.2288  t=+4.63
  law_gated_minus_mean_query: diff=+0.0402  t=+0.84
  law_dict_minus_mean_recovery: diff=+0.0333  t=+0.71

## n_context=8 regime=null
span recovery MSE 0.0000 ± 0.0000; gated law rate 0.444 ± 0.047
method                 recovery            query    pred_sd
mean           0.0145 ± 0.0022  0.1370 ± 0.0020  0.000
poly           0.0575 ± 0.0120  0.1797 ± 0.0126  0.106
rbf            0.1101 ± 0.0219  0.2325 ± 0.0224  0.213
law_dict       0.0613 ± 0.0159  0.1844 ± 0.0175  0.106
law_wide       0.0477 ± 0.0076  0.1698 ± 0.0094  0.104
law_proto      0.0684 ± 0.0102  0.1910 ± 0.0112  0.165
law_gated      0.0603 ± 0.0151  0.1833 ± 0.0164  0.095
law_permuted   0.0673 ± 0.0183  0.1891 ± 0.0188  0.121
  law_dict_minus_rbf: diff=-0.0488  t=-8.91
  law_wide_minus_rbf: diff=-0.0624  t=-6.58
  law_proto_minus_rbf: diff=-0.0417  t=-5.99
  law_proto_minus_law_dict: diff=+0.0071  t=+1.25
  law_gated_minus_rbf: diff=-0.0498  t=-9.07
  law_dict_minus_poly: diff=+0.0038  t=+0.45
  law_permuted_minus_law_dict: diff=+0.0060  t=+0.66
  law_gated_minus_mean_query: diff=+0.0463  t=+7.87
  law_dict_minus_mean_recovery: diff=+0.0468  t=+8.11

## n_context=24 regime=in_family
span recovery MSE 0.0040 ± 0.0009; gated law rate 1.000 ± 0.000
method                 recovery            query    pred_sd
mean           1.0281 ± 0.0103  1.1531 ± 0.0220  0.000
poly           0.0549 ± 0.0053  0.1769 ± 0.0074  0.952
rbf            0.0648 ± 0.0072  0.1871 ± 0.0085  0.965
law_dict       0.0443 ± 0.0089  0.1663 ± 0.0109  0.950
law_wide       0.1433 ± 0.0246  0.2651 ± 0.0275  0.929
law_proto      0.0525 ± 0.0086  0.1748 ± 0.0098  0.954
law_gated      0.0443 ± 0.0089  0.1663 ± 0.0109  0.950
law_permuted   1.0840 ± 0.0324  1.2090 ± 0.0418  0.163
  law_dict_minus_rbf: diff=-0.0205  t=-9.06
  law_wide_minus_rbf: diff=+0.0785  t=+12.13
  law_proto_minus_rbf: diff=-0.0123  t=-2.78
  law_proto_minus_law_dict: diff=+0.0082  t=+1.54
  law_gated_minus_rbf: diff=-0.0205  t=-9.06
  law_dict_minus_poly: diff=-0.0106  t=-3.87
  law_permuted_minus_law_dict: diff=+1.0397  t=+91.88
  law_gated_minus_mean_query: diff=-0.9868  t=-116.06
  law_dict_minus_mean_recovery: diff=-0.9838  t=-239.03

## n_context=24 regime=heldout_shape
span recovery MSE 0.0060 ± 0.0007; gated law rate 1.000 ± 0.000
method                 recovery            query    pred_sd
mean           1.0019 ± 0.0148  1.1237 ± 0.0212  0.000
poly           0.0284 ± 0.0053  0.1522 ± 0.0063  0.956
rbf            0.0625 ± 0.0159  0.1857 ± 0.0174  0.942
law_dict       0.0502 ± 0.0072  0.1728 ± 0.0064  0.935
law_wide       0.1603 ± 0.0328  0.2829 ± 0.0309  0.906
law_proto      0.1576 ± 0.0229  0.2808 ± 0.0226  0.886
law_gated      0.0502 ± 0.0072  0.1728 ± 0.0064  0.935
law_permuted   1.0453 ± 0.0203  1.1672 ± 0.0263  0.155
  law_dict_minus_rbf: diff=-0.0123  t=-2.21
  law_wide_minus_rbf: diff=+0.0978  t=+8.98
  law_proto_minus_rbf: diff=+0.0951  t=+8.32
  law_proto_minus_law_dict: diff=+0.1074  t=+14.11
  law_gated_minus_rbf: diff=-0.0123  t=-2.21
  law_dict_minus_poly: diff=+0.0218  t=+9.11
  law_permuted_minus_law_dict: diff=+0.9952  t=+105.73
  law_gated_minus_mean_query: diff=-0.9509  t=-113.98
  law_dict_minus_mean_recovery: diff=-0.9518  t=-143.79

## n_context=24 regime=ood
span recovery MSE 0.5088 ± 0.0359; gated law rate 0.824 ± 0.047
method                 recovery            query    pred_sd
mean           1.0387 ± 0.0194  1.1614 ± 0.0165  0.000
poly           0.7640 ± 0.0343  0.8875 ± 0.0344  0.543
rbf            0.2141 ± 0.0157  0.3377 ± 0.0129  0.948
law_dict       0.6385 ± 0.0268  0.7642 ± 0.0273  0.577
law_wide       0.3208 ± 0.0313  0.4432 ± 0.0300  0.869
law_proto      0.7788 ± 0.0314  0.9013 ± 0.0288  0.547
law_gated      0.6408 ± 0.0272  0.7663 ± 0.0275  0.561
law_permuted   1.0828 ± 0.0314  1.2076 ± 0.0259  0.155
  law_dict_minus_rbf: diff=+0.4244  t=+93.12
  law_wide_minus_rbf: diff=+0.1066  t=+8.79
  law_proto_minus_rbf: diff=+0.5647  t=+76.16
  law_proto_minus_law_dict: diff=+0.1403  t=+20.81
  law_gated_minus_rbf: diff=+0.4267  t=+90.72
  law_dict_minus_poly: diff=-0.1255  t=-21.61
  law_permuted_minus_law_dict: diff=+0.4443  t=+41.92
  law_gated_minus_mean_query: diff=-0.3951  t=-43.38
  law_dict_minus_mean_recovery: diff=-0.4002  t=-46.46

## n_context=24 regime=null
span recovery MSE 0.0000 ± 0.0000; gated law rate 0.369 ± 0.039
method                 recovery            query    pred_sd
mean           0.0050 ± 0.0006  0.1265 ± 0.0034  0.000
poly           0.0130 ± 0.0018  0.1351 ± 0.0044  0.057
rbf            0.0346 ± 0.0051  0.1570 ± 0.0076  0.125
law_dict       0.0126 ± 0.0030  0.1345 ± 0.0049  0.054
law_wide       0.0193 ± 0.0106  0.1410 ± 0.0093  0.074
law_proto      0.0161 ± 0.0011  0.1381 ± 0.0041  0.087
law_gated      0.0120 ± 0.0031  0.1337 ± 0.0049  0.037
law_permuted   0.0120 ± 0.0031  0.1331 ± 0.0047  0.053
  law_dict_minus_rbf: diff=-0.0219  t=-15.76
  law_wide_minus_rbf: diff=-0.0153  t=-3.96
  law_proto_minus_rbf: diff=-0.0185  t=-8.88
  law_proto_minus_law_dict: diff=+0.0034  t=+2.94
  law_gated_minus_rbf: diff=-0.0226  t=-16.22
  law_dict_minus_poly: diff=-0.0003  t=-0.27
  law_permuted_minus_law_dict: diff=-0.0006  t=-0.61
  law_gated_minus_mean_query: diff=+0.0072  t=+6.05
  law_dict_minus_mean_recovery: diff=+0.0076  t=+6.91

