# Idea 63 sample-size experiment

elapsed_sec: 136.5
true CMI: {"strong": 0.34657359027997253, "weak": 0.030312310908217528, "weak_signal": 0.057779170317136176, "collinear_strong": 0.2060548254134165, "dz6_strong": 0.34657359027997253}

## homogeneous
predeclared fixed window: 64
mean degree: 24.57

| method | KSG RMSE | Gaussian RMSE | mean window |
|---|---:|---:|---:|
| fixed | 0.1046 ± 0.0112 | 0.0786 ± 0.0085 | 64.0000 ± 0.0000 |
| cv_global | 0.0584 ± 0.0083 | 0.0418 ± 0.0081 | 184.0000 ± 22.6274 |
| cv_node | 0.1068 ± 0.0133 | 0.1089 ± 0.0170 | 95.5039 ± 8.3105 |
| lcmi_score | 0.0686 ± 0.0220 | 0.0496 ± 0.0152 | 152.0000 ± 56.0816 |
| lepski | 0.0579 ± 0.0088 | 0.0411 ± 0.0085 | 191.0312 ± 0.4757 |
| bias_variance | 0.0585 ± 0.0089 | 0.0422 ± 0.0080 | 190.8984 ± 0.4676 |
| oracle | 0.0258 ± 0.0037 | 0.0603 ± 0.0053 | 110.6094 ± 5.7412 |

KSG RMSE by window:
- m=24: 0.1657 ± 0.0073
- m=32: 0.1400 ± 0.0099
- m=48: 0.1187 ± 0.0089
- m=64: 0.1046 ± 0.0112
- m=96: 0.0816 ± 0.0077
- m=128: 0.0690 ± 0.0102
- m=192: 0.0569 ± 0.0090
Gaussian RMSE by window:
- m=24: 0.1524 ± 0.0131
- m=32: 0.1243 ± 0.0119
- m=48: 0.0957 ± 0.0108
- m=64: 0.0786 ± 0.0085
- m=96: 0.0601 ± 0.0068
- m=128: 0.0506 ± 0.0064
- m=192: 0.0405 ± 0.0086
mean window purity:
- m=24: 1.000
- m=32: 1.000
- m=48: 1.000
- m=64: 1.000
- m=96: 1.000
- m=128: 1.000
- m=192: 1.000

- bias_variance_minus_fixed: mean -0.0461, t -10.60, n 8
- bias_variance_minus_cv_global: mean 0.0001, t 0.09, n 8
- bias_variance_minus_cv_node: mean -0.0483, t -10.50, n 8
- bias_variance_minus_lcmi_score: mean -0.0101, t -1.46, n 8
- bias_variance_minus_lepski: mean 0.0006, t 2.22, n 8
- lepski_minus_fixed: mean -0.0468, t -10.52, n 8
- lepski_gauss_minus_fixed: mean -0.0375, t -13.00, n 8
- bias_variance_gauss_minus_fixed: mean -0.0364, t -14.48, n 8
- lepski_minus_cv_node: mean -0.0489, t -10.39, n 8
- lepski_gauss_minus_cv_node: mean -0.0678, t -14.87, n 8
- bias_variance_gauss_minus_cv_node: mean -0.0667, t -14.88, n 8

- bound gauss: coverage nan ± nan, declared 0.0000 ± 0.0000, false reliable 0.0000 ± 0.0000, smallest windows [192, 128, 128, 128, 128, 128, None, 192], predicted [None, None, None, None, None, None, None, None], interval coverage [0.947265625, 0.96240234375, 0.96337890625, 0.96240234375, 0.97705078125, 0.980224609375, 0.97900390625], halfwidth [0.32043647502683315, 0.26920549431930635, 0.21231593125190187, 0.1792154296314593, 0.14364815489474625, 0.12325517469153263, 0.10052889991175605], frac within tol [0.248291015625, 0.323974609375, 0.4033203125, 0.472412109375, 0.575927734375, 0.670166015625, 0.7880859375], extrapolated m 131.2132 ± 59.8350
- bound ksg: coverage nan ± nan, declared 0.0000 ± 0.0000, false reliable 0.0000 ± 0.0000, smallest windows [192, 192, 192, None, None, None, None, None], predicted [None, None, None, None, None, None, None, None], interval coverage [0.89501953125, 0.915771484375, 0.912353515625, 0.900390625, 0.916259765625, 0.915771484375, 0.9189453125], halfwidth [0.32043647502683315, 0.26920549431930635, 0.21231593125190187, 0.1792154296314593, 0.14364815489474625, 0.12325517469153263, 0.10052889991175605], frac within tol [0.220458984375, 0.272705078125, 0.311279296875, 0.341796875, 0.432373046875, 0.526611328125, 0.62548828125], extrapolated m 254.0600 ± 83.2358

## signs
predeclared fixed window: 64
mean degree: 24.57

| method | KSG RMSE | Gaussian RMSE | mean window |
|---|---:|---:|---:|
| fixed | 0.2150 ± 0.0188 | 0.2411 ± 0.0075 | 64.0000 ± 0.0000 |
| cv_global | 0.1823 ± 0.0150 | 0.2212 ± 0.0043 | 128.0000 ± 0.0000 |
| cv_node | 0.1701 ± 0.0152 | 0.1854 ± 0.0075 | 85.9219 ± 8.0603 |
| lcmi_score | 0.1833 ± 0.0133 | 0.2124 ± 0.0154 | 90.0000 ± 43.3458 |
| lepski | 0.1811 ± 0.0169 | 0.2261 ± 0.0063 | 160.8984 ± 4.3795 |
| bias_variance | 0.1911 ± 0.0135 | 0.2180 ± 0.0061 | 118.4766 ± 2.9718 |
| oracle | 0.1073 ± 0.0115 | 0.1698 ± 0.0061 | 84.5762 ± 6.4006 |

KSG RMSE by window:
- m=24: 0.2047 ± 0.0090
- m=32: 0.2217 ± 0.0087
- m=48: 0.2289 ± 0.0152
- m=64: 0.2150 ± 0.0188
- m=96: 0.1881 ± 0.0163
- m=128: 0.1823 ± 0.0150
- m=192: 0.2045 ± 0.0185
Gaussian RMSE by window:
- m=24: 0.1941 ± 0.0066
- m=32: 0.2253 ± 0.0072
- m=48: 0.2485 ± 0.0049
- m=64: 0.2411 ± 0.0075
- m=96: 0.2221 ± 0.0059
- m=128: 0.2212 ± 0.0043
- m=192: 0.2637 ± 0.0071
mean window purity:
- m=24: 0.907
- m=32: 0.824
- m=48: 0.721
- m=64: 0.680
- m=96: 0.677
- m=128: 0.719
- m=192: 0.740

- bias_variance_minus_fixed: mean -0.0239, t -5.74, n 8
- bias_variance_minus_cv_global: mean 0.0088, t 6.40, n 8
- bias_variance_minus_cv_node: mean 0.0210, t 7.05, n 8
- bias_variance_minus_lcmi_score: mean 0.0079, t 3.98, n 8
- bias_variance_minus_lepski: mean 0.0101, t 4.66, n 8
- lepski_minus_fixed: mean -0.0339, t -5.98, n 8
- lepski_gauss_minus_fixed: mean -0.0149, t -4.65, n 8
- bias_variance_gauss_minus_fixed: mean -0.0230, t -8.51, n 8
- lepski_minus_cv_node: mean 0.0109, t 2.32, n 8
- lepski_gauss_minus_cv_node: mean 0.0408, t 14.52, n 8
- bias_variance_gauss_minus_cv_node: mean 0.0326, t 13.67, n 8

- bound gauss: coverage 0.0000 ± 0.0000, declared 0.0408 ± 0.0041, false reliable 1.0000 ± 0.0000, smallest windows [None, None, None, None, None, None, None, None], predicted [192, 192, 192, None, None, None, None, None], interval coverage [0.709716796875, 0.481689453125, 0.388916015625, 0.393310546875, 0.410400390625, 0.400634765625, 0.13525390625], halfwidth [0.27449618454505376, 0.1891931976584047, 0.12250604927220551, 0.11629023588111735, 0.10743618084803205, 0.09525016419857232, 0.051076418776908245], frac within tol [0.16357421875, 0.120361328125, 0.138427734375, 0.16552734375, 0.18994140625, 0.2021484375, 0.080078125], extrapolated m 5342.7099 ± 290.3324
- bound ksg: coverage 0.0000 ± 0.0000, declared 0.0408 ± 0.0041, false reliable 1.0000 ± 0.0000, smallest windows [None, None, None, None, None, None, None, None], predicted [192, 192, 192, None, None, None, None, None], interval coverage [0.677734375, 0.48388671875, 0.390869140625, 0.395751953125, 0.422119140625, 0.41162109375, 0.164794921875], halfwidth [0.27449618454505376, 0.1891931976584047, 0.12250604927220551, 0.11629023588111735, 0.10743618084803205, 0.09525016419857232, 0.051076418776908245], frac within tol [0.142333984375, 0.11865234375, 0.11767578125, 0.146240234375, 0.183837890625, 0.216796875, 0.0908203125], extrapolated m 3235.5777 ± 594.3428

## blocks
predeclared fixed window: 64
mean degree: 24.57

| method | KSG RMSE | Gaussian RMSE | mean window |
|---|---:|---:|---:|
| fixed | 0.1418 ± 0.0154 | 0.1291 ± 0.0145 | 64.0000 ± 0.0000 |
| cv_global | 0.1099 ± 0.0125 | 0.1036 ± 0.0100 | 168.0000 ± 33.1231 |
| cv_node | 0.1304 ± 0.0113 | 0.1245 ± 0.0134 | 92.0371 ± 8.6866 |
| lcmi_score | 0.1370 ± 0.0167 | 0.1251 ± 0.0144 | 92.0000 ± 20.5078 |
| lepski | 0.1055 ± 0.0090 | 0.0984 ± 0.0059 | 188.7812 ± 1.6194 |
| bias_variance | 0.1149 ± 0.0108 | 0.1100 ± 0.0080 | 169.9805 ± 3.9304 |
| oracle | 0.0391 ± 0.0062 | 0.0728 ± 0.0058 | 82.8613 ± 5.9069 |

KSG RMSE by window:
- m=24: 0.1398 ± 0.0106
- m=32: 0.1308 ± 0.0125
- m=48: 0.1360 ± 0.0138
- m=64: 0.1418 ± 0.0154
- m=96: 0.1388 ± 0.0151
- m=128: 0.1222 ± 0.0125
- m=192: 0.1056 ± 0.0092
Gaussian RMSE by window:
- m=24: 0.1234 ± 0.0088
- m=32: 0.1174 ± 0.0104
- m=48: 0.1246 ± 0.0146
- m=64: 0.1291 ± 0.0145
- m=96: 0.1280 ± 0.0127
- m=128: 0.1122 ± 0.0101
- m=192: 0.0988 ± 0.0061
mean window purity:
- m=24: 0.907
- m=32: 0.824
- m=48: 0.721
- m=64: 0.680
- m=96: 0.677
- m=128: 0.719
- m=192: 0.740

- bias_variance_minus_fixed: mean -0.0269, t -7.47, n 8
- bias_variance_minus_cv_global: mean 0.0050, t 1.07, n 8
- bias_variance_minus_cv_node: mean -0.0155, t -8.11, n 8
- bias_variance_minus_lcmi_score: mean -0.0221, t -4.33, n 8
- bias_variance_minus_lepski: mean 0.0093, t 3.34, n 8
- lepski_minus_fixed: mean -0.0362, t -6.35, n 8
- lepski_gauss_minus_fixed: mean -0.0307, t -5.88, n 8
- bias_variance_gauss_minus_fixed: mean -0.0191, t -6.28, n 8
- lepski_minus_cv_node: mean -0.0248, t -6.41, n 8
- lepski_gauss_minus_cv_node: mean -0.0262, t -5.72, n 8
- bias_variance_gauss_minus_cv_node: mean -0.0145, t -3.86, n 8

- bound gauss: coverage 1.0000 ± 0.0000, declared 0.0094 ± 0.0043, false reliable 0.0000 ± 0.0000, smallest windows [None, None, None, None, None, None, None, None], predicted [None, None, None, None, None, None, None, None], interval coverage [0.955810546875, 0.94091796875, 0.8369140625, 0.703369140625, 0.591064453125, 0.614990234375, 0.4296875], halfwidth [0.2399810808105306, 0.212101096293511, 0.18291083603489888, 0.15961017298825347, 0.13132236424727226, 0.11241444130208463, 0.07773846175715923], frac within tol [0.41064453125, 0.35888671875, 0.272705078125, 0.266357421875, 0.299560546875, 0.3583984375, 0.2841796875], extrapolated m 751.8056 ± 94.7830
- bound ksg: coverage 0.7721 ± 0.1914, declared 0.0094 ± 0.0043, false reliable 0.2279 ± 0.1914, smallest windows [None, None, None, None, None, None, None, None], predicted [None, None, None, None, None, None, None, None], interval coverage [0.89404296875, 0.873046875, 0.79052734375, 0.674072265625, 0.58203125, 0.586669921875, 0.46044921875], halfwidth [0.2399810808105306, 0.212101096293511, 0.18291083603489888, 0.15961017298825347, 0.13132236424727226, 0.11241444130208463, 0.07773846175715923], frac within tol [0.434326171875, 0.396484375, 0.2841796875, 0.251220703125, 0.26513671875, 0.324951171875, 0.3173828125], extrapolated m 861.7687 ± 153.6655

## shuffled
predeclared fixed window: 64
mean degree: 24.57

| method | KSG RMSE | Gaussian RMSE | mean window |
|---|---:|---:|---:|
| fixed | 0.1823 ± 0.0076 | 0.1715 ± 0.0064 | 64.0000 ± 0.0000 |
| cv_global | 0.1698 ± 0.0055 | 0.1654 ± 0.0066 | 176.0000 ± 29.6262 |
| cv_node | 0.1855 ± 0.0051 | 0.1803 ± 0.0064 | 100.7539 ± 8.5868 |
| lcmi_score | 0.1766 ± 0.0061 | 0.1693 ± 0.0075 | 110.0000 ± 56.3661 |
| lepski | 0.1696 ± 0.0063 | 0.1652 ± 0.0068 | 190.3477 ± 0.8384 |
| bias_variance | 0.1698 ± 0.0065 | 0.1655 ± 0.0070 | 188.2051 ± 1.6307 |
| oracle | 0.0994 ± 0.0136 | 0.1454 ± 0.0106 | 76.2832 ± 5.8297 |

KSG RMSE by window:
- m=24: 0.2030 ± 0.0043
- m=32: 0.1974 ± 0.0070
- m=48: 0.1879 ± 0.0067
- m=64: 0.1823 ± 0.0076
- m=96: 0.1765 ± 0.0087
- m=128: 0.1734 ± 0.0068
- m=192: 0.1695 ± 0.0063
Gaussian RMSE by window:
- m=24: 0.1957 ± 0.0066
- m=32: 0.1880 ± 0.0082
- m=48: 0.1778 ± 0.0073
- m=64: 0.1715 ± 0.0064
- m=96: 0.1677 ± 0.0075
- m=128: 0.1667 ± 0.0074
- m=192: 0.1650 ± 0.0067
mean window purity:
- m=24: 0.522
- m=32: 0.515
- m=48: 0.511
- m=64: 0.508
- m=96: 0.505
- m=128: 0.504
- m=192: 0.502

- bias_variance_minus_fixed: mean -0.0125, t -6.19, n 8
- bias_variance_minus_cv_global: mean 0.0000, t 0.05, n 8
- bias_variance_minus_cv_node: mean -0.0157, t -7.08, n 8
- bias_variance_minus_lcmi_score: mean -0.0068, t -2.02, n 8
- bias_variance_minus_lepski: mean 0.0002, t 0.60, n 8
- lepski_minus_fixed: mean -0.0127, t -5.77, n 8
- lepski_gauss_minus_fixed: mean -0.0063, t -5.45, n 8
- bias_variance_gauss_minus_fixed: mean -0.0060, t -5.32, n 8
- lepski_minus_cv_node: mean -0.0159, t -6.76, n 8
- lepski_gauss_minus_cv_node: mean -0.0151, t -6.22, n 8
- bias_variance_gauss_minus_cv_node: mean -0.0148, t -6.08, n 8

- bound gauss: coverage nan ± nan, declared 0.0035 ± 0.0083, false reliable 0.2583 ± 0.3884, smallest windows [None, None, None, None, None, None, None, None], predicted [None, None, None, None, None, None, None, None], interval coverage [0.75244140625, 0.692626953125, 0.56201171875, 0.431884765625, 0.2412109375, 0.115966796875, 0.02490234375], halfwidth [0.23330952547100753, 0.19550914294653962, 0.1613257873281316, 0.1370236674203362, 0.10932641044964547, 0.09345108824277014, 0.0744521366209552], frac within tol [0.189453125, 0.160400390625, 0.115234375, 0.08056640625, 0.047607421875, 0.02685546875, 0.01123046875], extrapolated m 2093.3090 ± 174.2911
- bound ksg: coverage nan ± nan, declared 0.0035 ± 0.0083, false reliable 0.2755 ± 0.4051, smallest windows [None, None, None, None, None, None, None, None], predicted [None, None, None, None, None, None, None, None], interval coverage [0.705810546875, 0.655517578125, 0.54150390625, 0.4404296875, 0.30126953125, 0.208251953125, 0.09228515625], halfwidth [0.23330952547100753, 0.19550914294653962, 0.1613257873281316, 0.1370236674203362, 0.10932641044964547, 0.09345108824277014, 0.0744521366209552], frac within tol [0.240478515625, 0.2216796875, 0.1689453125, 0.142578125, 0.10302734375, 0.08349609375, 0.048583984375], extrapolated m 2207.8124 ± 164.4178

## homogeneous_dz6
predeclared fixed window: 64
mean degree: 24.57

| method | KSG RMSE | Gaussian RMSE | mean window |
|---|---:|---:|---:|
| fixed | 0.1135 ± 0.0189 | 0.0976 ± 0.0207 | 64.0000 ± 0.0000 |
| cv_global | 0.0607 ± 0.0081 | 0.0488 ± 0.0116 | 192.0000 ± 0.0000 |
| cv_node | 0.0976 ± 0.0116 | 0.0975 ± 0.0149 | 128.6836 ± 8.0877 |
| lcmi_score | 0.0675 ± 0.0175 | 0.0540 ± 0.0170 | 176.0000 ± 29.6262 |
| lepski | 0.0624 ± 0.0087 | 0.0510 ± 0.0121 | 189.5312 ± 1.1514 |
| bias_variance | 0.0633 ± 0.0095 | 0.0520 ± 0.0121 | 189.1895 ± 1.5768 |
| oracle | 0.0283 ± 0.0070 | 0.0697 ± 0.0100 | 110.6895 ± 6.3152 |

KSG RMSE by window:
- m=24: 0.1780 ± 0.0097
- m=32: 0.1567 ± 0.0106
- m=48: 0.1286 ± 0.0149
- m=64: 0.1135 ± 0.0189
- m=96: 0.0913 ± 0.0143
- m=128: 0.0788 ± 0.0135
- m=192: 0.0607 ± 0.0081
Gaussian RMSE by window:
- m=24: 0.1788 ± 0.0175
- m=32: 0.1459 ± 0.0157
- m=48: 0.1122 ± 0.0169
- m=64: 0.0976 ± 0.0207
- m=96: 0.0773 ± 0.0153
- m=128: 0.0663 ± 0.0146
- m=192: 0.0488 ± 0.0116
mean window purity:
- m=24: 1.000
- m=32: 1.000
- m=48: 1.000
- m=64: 1.000
- m=96: 1.000
- m=128: 1.000
- m=192: 1.000

- bias_variance_minus_fixed: mean -0.0502, t -11.03, n 8
- bias_variance_minus_cv_global: mean 0.0026, t 3.42, n 8
- bias_variance_minus_cv_node: mean -0.0343, t -10.90, n 8
- bias_variance_minus_lcmi_score: mean -0.0042, t -0.86, n 8
- bias_variance_minus_lepski: mean 0.0009, t 1.92, n 8
- lepski_minus_fixed: mean -0.0511, t -11.04, n 8
- lepski_gauss_minus_fixed: mean -0.0466, t -9.36, n 8
- bias_variance_gauss_minus_fixed: mean -0.0457, t -9.05, n 8
- lepski_minus_cv_node: mean -0.0352, t -11.83, n 8
- lepski_gauss_minus_cv_node: mean -0.0464, t -11.13, n 8
- bias_variance_gauss_minus_cv_node: mean -0.0455, t -10.68, n 8

- bound gauss: coverage nan ± nan, declared 0.0000 ± 0.0000, false reliable 0.0000 ± 0.0000, smallest windows [192, 192, 192, 192, 192, 128, None, None], predicted [None, None, None, None, None, None, None, None], interval coverage [0.92041015625, 0.92578125, 0.929931640625, 0.914306640625, 0.932861328125, 0.935791015625, 0.961181640625], halfwidth [0.35922089367550764, 0.2869632033663446, 0.21960019901070438, 0.18309118986961756, 0.1474124045626684, 0.12622897152472864, 0.10244477161774991], frac within tol [0.218505859375, 0.25537109375, 0.33154296875, 0.366943359375, 0.44970703125, 0.513916015625, 0.66845703125], extrapolated m 191.6282 ± 93.1308
- bound ksg: coverage nan ± nan, declared 0.0000 ± 0.0000, false reliable 0.0000 ± 0.0000, smallest windows [None, None, None, None, 192, None, None, None], predicted [None, None, None, None, None, None, None, None], interval coverage [0.886962890625, 0.8837890625, 0.878662109375, 0.87060546875, 0.879638671875, 0.88818359375, 0.90283203125], halfwidth [0.35922089367550764, 0.2869632033663446, 0.21960019901070438, 0.18309118986961756, 0.1474124045626684, 0.12622897152472864, 0.10244477161774991], frac within tol [0.195068359375, 0.220947265625, 0.291015625, 0.321044921875, 0.3994140625, 0.461669921875, 0.587890625], extrapolated m 287.0997 ± 78.5497

## homogeneous_weak
predeclared fixed window: 64
mean degree: 24.57

| method | KSG RMSE | Gaussian RMSE | mean window |
|---|---:|---:|---:|
| fixed | 0.0616 ± 0.0102 | 0.0374 ± 0.0056 | 64.0000 ± 0.0000 |
| cv_global | 0.0413 ± 0.0031 | 0.0181 ± 0.0025 | 184.0000 ± 22.6274 |
| cv_node | 0.0670 ± 0.0075 | 0.0553 ± 0.0071 | 95.5039 ± 8.3105 |
| lcmi_score | 0.0648 ± 0.0201 | 0.0424 ± 0.0232 | 92.0000 ± 69.7424 |
| lepski | 0.0404 ± 0.0026 | 0.0176 ± 0.0023 | 191.9062 ± 0.1456 |
| bias_variance | 0.0409 ± 0.0027 | 0.0185 ± 0.0020 | 190.3516 ± 1.2518 |
| oracle | 0.0161 ± 0.0009 | 0.0342 ± 0.0037 | 101.9883 ± 6.1162 |

KSG RMSE by window:
- m=24: 0.0841 ± 0.0072
- m=32: 0.0763 ± 0.0089
- m=48: 0.0673 ± 0.0100
- m=64: 0.0616 ± 0.0102
- m=96: 0.0525 ± 0.0062
- m=128: 0.0459 ± 0.0043
- m=192: 0.0403 ± 0.0026
Gaussian RMSE by window:
- m=24: 0.0779 ± 0.0077
- m=32: 0.0616 ± 0.0071
- m=48: 0.0463 ± 0.0062
- m=64: 0.0374 ± 0.0056
- m=96: 0.0281 ± 0.0041
- m=128: 0.0228 ± 0.0033
- m=192: 0.0176 ± 0.0023
mean window purity:
- m=24: 1.000
- m=32: 1.000
- m=48: 1.000
- m=64: 1.000
- m=96: 1.000
- m=128: 1.000
- m=192: 1.000

- bias_variance_minus_fixed: mean -0.0207, t -6.53, n 8
- bias_variance_minus_cv_global: mean -0.0004, t -0.43, n 8
- bias_variance_minus_cv_node: mean -0.0261, t -9.53, n 8
- bias_variance_minus_lcmi_score: mean -0.0238, t -3.51, n 8
- bias_variance_minus_lepski: mean 0.0005, t 3.49, n 8
- lepski_minus_fixed: mean -0.0212, t -6.50, n 8
- lepski_gauss_minus_fixed: mean -0.0198, t -9.55, n 8
- bias_variance_gauss_minus_fixed: mean -0.0190, t -9.82, n 8
- lepski_minus_cv_node: mean -0.0267, t -9.57, n 8
- lepski_gauss_minus_cv_node: mean -0.0377, t -16.16, n 8
- bias_variance_gauss_minus_cv_node: mean -0.0368, t -16.61, n 8

- bound gauss: coverage 0.9364 ± 0.0313, declared 0.1973 ± 0.0804, false reliable 0.0636 ± 0.0313, smallest windows [48, 48, 48, 48, 48, 64, 64, 48], predicted [192, 192, 192, 192, 192, 192, None, 192], interval coverage [0.99658203125, 0.96923828125, 0.916748046875, 0.917724609375, 0.94775390625, 0.96044921875, 0.969482421875], halfwidth [0.14879361780849312, 0.1276948659504365, 0.10009815267050642, 0.08308893009011395, 0.06612231575981463, 0.05612554810885098, 0.04529487080221595], frac within tol [0.5927734375, 0.665283203125, 0.765380859375, 0.84326171875, 0.937255859375, 0.970703125, 0.99560546875], extrapolated m 24.2038 ± 6.4519
- bound ksg: coverage 0.6358 ± 0.0826, declared 0.1973 ± 0.0804, false reliable 0.3642 ± 0.0826, smallest windows [96, 128, 96, 96, 192, 192, 128, 96], predicted [192, 192, 192, 192, 192, 192, None, 192], interval coverage [0.963623046875, 0.86865234375, 0.841552734375, 0.79638671875, 0.773681640625, 0.7236328125, 0.6865234375], halfwidth [0.14879361780849312, 0.1276948659504365, 0.10009815267050642, 0.08308893009011395, 0.06612231575981463, 0.05612554810885098, 0.04529487080221595], frac within tol [0.358154296875, 0.402587890625, 0.47119140625, 0.501708984375, 0.60791015625, 0.66748046875, 0.737548828125], extrapolated m 125.2783 ± 16.5334

## homogeneous_collinear
predeclared fixed window: 64
mean degree: 24.57

| method | KSG RMSE | Gaussian RMSE | mean window |
|---|---:|---:|---:|
| fixed | 0.0925 ± 0.0094 | 0.0708 ± 0.0144 | 64.0000 ± 0.0000 |
| cv_global | 0.0572 ± 0.0126 | 0.0361 ± 0.0071 | 184.0000 ± 22.6274 |
| cv_node | 0.0991 ± 0.0150 | 0.1012 ± 0.0178 | 95.5039 ± 8.3105 |
| lcmi_score | 0.0790 ± 0.0343 | 0.0586 ± 0.0316 | 134.0000 ± 68.3855 |
| lepski | 0.0562 ± 0.0114 | 0.0355 ± 0.0078 | 190.4570 ± 0.9102 |
| bias_variance | 0.0577 ± 0.0121 | 0.0374 ± 0.0087 | 189.4336 ± 1.5390 |
| oracle | 0.0238 ± 0.0052 | 0.0563 ± 0.0073 | 104.5996 ± 9.0437 |

KSG RMSE by window:
- m=24: 0.1317 ± 0.0051
- m=32: 0.1220 ± 0.0102
- m=48: 0.1052 ± 0.0119
- m=64: 0.0925 ± 0.0094
- m=96: 0.0791 ± 0.0204
- m=128: 0.0695 ± 0.0191
- m=192: 0.0558 ± 0.0120
Gaussian RMSE by window:
- m=24: 0.1347 ± 0.0116
- m=32: 0.1134 ± 0.0164
- m=48: 0.0882 ± 0.0185
- m=64: 0.0708 ± 0.0144
- m=96: 0.0570 ± 0.0162
- m=128: 0.0462 ± 0.0146
- m=192: 0.0351 ± 0.0081
mean window purity:
- m=24: 1.000
- m=32: 1.000
- m=48: 1.000
- m=64: 1.000
- m=96: 1.000
- m=128: 1.000
- m=192: 1.000

- bias_variance_minus_fixed: mean -0.0348, t -9.30, n 8
- bias_variance_minus_cv_global: mean 0.0005, t 0.22, n 8
- bias_variance_minus_cv_node: mean -0.0415, t -7.48, n 8
- bias_variance_minus_lcmi_score: mean -0.0213, t -2.11, n 8
- bias_variance_minus_lepski: mean 0.0015, t 1.34, n 8
- lepski_minus_fixed: mean -0.0363, t -8.73, n 8
- lepski_gauss_minus_fixed: mean -0.0353, t -7.05, n 8
- bias_variance_gauss_minus_fixed: mean -0.0333, t -8.94, n 8
- lepski_minus_cv_node: mean -0.0430, t -6.93, n 8
- lepski_gauss_minus_cv_node: mean -0.0658, t -10.53, n 8
- bias_variance_gauss_minus_cv_node: mean -0.0638, t -11.71, n 8

- bound gauss: coverage nan ± nan, declared 0.0000 ± 0.0001, false reliable 0.1250 ± 0.3536, smallest windows [96, 96, 192, 96, 128, 192, 96, 192], predicted [None, None, None, None, None, None, None, None], interval coverage [0.928955078125, 0.942138671875, 0.94580078125, 0.95849609375, 0.963623046875, 0.9609375, 0.980224609375], halfwidth [0.266830054243573, 0.22495489991388198, 0.1772654475538702, 0.14868000618540517, 0.11982823603314394, 0.1022091944865459, 0.08304391586589781], frac within tol [0.299560546875, 0.357177734375, 0.445556640625, 0.51904296875, 0.618408203125, 0.722412109375, 0.83837890625], extrapolated m 98.7568 ± 45.1487
- bound ksg: coverage nan ± nan, declared 0.0000 ± 0.0001, false reliable 0.1250 ± 0.3536, smallest windows [192, None, None, 192, 192, None, 192, None], predicted [None, None, None, None, None, None, None, None], interval coverage [0.89453125, 0.89599609375, 0.887939453125, 0.87353515625, 0.854248046875, 0.844970703125, 0.852294921875], halfwidth [0.266830054243573, 0.22495489991388198, 0.1772654475538702, 0.14868000618540517, 0.11982823603314394, 0.1022091944865459, 0.08304391586589781], frac within tol [0.2587890625, 0.296142578125, 0.343994140625, 0.385498046875, 0.473876953125, 0.525390625, 0.6123046875], extrapolated m 248.5957 ± 110.9921

## blocks_nonlinear
{"note": "nonlinear confounding; population CMI is not the linear formula", "mean_degree": 24.568359375, "ksg_mean_by_window": [0.10413246529505701, 0.11454553567207004, 0.14075964196150573, 0.1470957679667876, 0.1560775936761518, 0.15142603513348774, 0.121715624620686], "gauss_mean_by_window": [0.12435991746664346, 0.12130654754223483, 0.13518071106865734, 0.13679498732527684, 0.1323763186685019, 0.12138056155328093, 0.09245743664951395]}
