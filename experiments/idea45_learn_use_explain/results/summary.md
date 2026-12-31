# Idea 45 experiment summary

seeds: 8
seconds: 191.9

## aligned

- train MSE: 0.0676 ± 0.0136
- eval MSE: 0.1695 ± 0.0267
- eval corr(pred, signal): 0.9412 ± 0.0129
- mean degree: 22.9766 ± 0.2828
- eval corr(proxy, signal): 0.7620 ± 0.0149
- residual-intervention use:
  - sig: 0.2775 ± 0.0691
  - proxy: 0.0470 ± 0.0277
  - noise: 0.0588 ± 0.0399

| method | rank corr vs ablation | top match ablation | top match residual |
|---|---:|---:|---:|
| local_cmi | 1.000 ± 0.000 | 8/8 | 8/8 |
| local_head | 1.000 ± 0.000 | 8/8 | 8/8 |
| marginal_cmi | 1.000 ± 0.000 | 8/8 | 8/8 |
| attribution | 0.562 ± 0.496 | 7/8 | 7/8 |
| own_attribution | 0.750 ± 0.267 | 8/8 | 8/8 |
| mean_ablation | 1.000 ± 0.000 | 8/8 | 8/8 |
| shuffle_ablation | 1.000 ± 0.000 | 8/8 | 8/8 |
| data_cmi | 1.000 ± 0.000 | 8/8 | 8/8 |
| data_marginal | 1.000 ± 0.000 | 8/8 | 8/8 |

- local_cmi: sig 0.8875 ± 0.1509, proxy 0.1275 ± 0.0542, noise 0.0411 ± 0.0104
- local_head: sig 0.6485 ± 0.0491, proxy 0.1402 ± 0.0408, noise 0.0533 ± 0.0123
- marginal_cmi: sig 1.1258 ± 0.1459, proxy 0.3689 ± 0.0560, noise 0.0260 ± 0.0020
- attribution: sig 0.8580 ± 0.2305, proxy 0.5689 ± 0.1851, noise 0.5439 ± 0.2049
- own_attribution: sig 0.5665 ± 0.0359, proxy 0.2476 ± 0.0695, noise 0.2332 ± 0.1001
- mean_ablation: sig 0.7260 ± 0.1783, proxy 0.1426 ± 0.0859, noise 0.0582 ± 0.0394
- shuffle_ablation: sig 1.1969 ± 0.2783, proxy 0.1664 ± 0.1005, noise 0.0649 ± 0.0437
- data_cmi: sig 0.5250 ± 0.0373, proxy 0.0667 ± 0.0157, noise 0.0257 ± 0.0029
- data_marginal: sig 0.7841 ± 0.0676, proxy 0.3247 ± 0.0425, noise 0.0259 ± 0.0022

- local_cmi_minus_attribution: 0.438 ± 0.496, t = 2.50
- local_cmi_minus_own_attribution: 0.250 ± 0.267, t = 2.65
- local_cmi_minus_mean_ablation: 0.000 ± 0.000, t = 0.00
- local_cmi_minus_shuffle_ablation: 0.000 ± 0.000, t = 0.00
- local_head_minus_attribution: 0.438 ± 0.496, t = 2.50
- local_head_minus_own_attribution: 0.250 ± 0.267, t = 2.65
- local_head_minus_mean_ablation: 0.000 ± 0.000, t = 0.00
- local_head_minus_shuffle_ablation: 0.000 ± 0.000, t = 0.00

## withheld

- train MSE: 0.0598 ± 0.0172
- eval MSE: 0.2942 ± 0.0949
- eval corr(pred, signal): 0.9124 ± 0.0180
- mean degree: 22.9053 ± 0.2365
- eval corr(proxy, signal): 0.7564 ± 0.0123
- residual-intervention use:
  - sig: 0.3663 ± 0.1384
  - proxy: 0.0716 ± 0.0293
  - noise: 0.0830 ± 0.0394

| method | rank corr vs ablation | top match ablation | top match residual |
|---|---:|---:|---:|
| local_cmi | 0.625 ± 0.231 | 8/8 | 8/8 |
| local_head | 0.750 ± 0.267 | 8/8 | 8/8 |
| marginal_cmi | 1.000 ± 0.000 | 8/8 | 8/8 |
| attribution | 0.188 ± 0.753 | 5/8 | 5/8 |
| own_attribution | 0.750 ± 0.267 | 8/8 | 8/8 |
| mean_ablation | 1.000 ± 0.000 | 8/8 | 8/8 |
| shuffle_ablation | 1.000 ± 0.000 | 8/8 | 8/8 |
| data_cmi | 1.000 ± 0.000 | 8/8 | 8/8 |
| data_marginal | 1.000 ± 0.000 | 8/8 | 8/8 |

- local_cmi: sig 0.7185 ± 0.1837, proxy 0.0570 ± 0.0275, noise 0.0729 ± 0.0273
- local_head: sig 0.6631 ± 0.1211, proxy 0.1080 ± 0.0421, noise 0.0974 ± 0.0317
- marginal_cmi: sig 0.8859 ± 0.1995, proxy 0.2525 ± 0.0387, noise 0.0322 ± 0.0075
- attribution: sig 0.8789 ± 0.2214, proxy 0.6708 ± 0.2278, noise 0.7631 ± 0.3097
- own_attribution: sig 0.5696 ± 0.0976, proxy 0.2543 ± 0.0719, noise 0.2596 ± 0.0778
- mean_ablation: sig 0.9828 ± 0.4405, proxy 0.1760 ± 0.0843, noise 0.0827 ± 0.0386
- shuffle_ablation: sig 1.3882 ± 0.3977, proxy 0.2156 ± 0.0957, noise 0.1196 ± 0.0635
- data_cmi: sig 0.5236 ± 0.0513, proxy 0.0757 ± 0.0075, noise 0.0271 ± 0.0024
- data_marginal: sig 0.7600 ± 0.0745, proxy 0.3103 ± 0.0350, noise 0.0260 ± 0.0029

- local_cmi_minus_attribution: 0.438 ± 0.943, t = 1.31
- local_cmi_minus_own_attribution: -0.125 ± 0.231, t = -1.53
- local_cmi_minus_mean_ablation: -0.375 ± 0.231, t = -4.58
- local_cmi_minus_shuffle_ablation: -0.375 ± 0.231, t = -4.58
- local_head_minus_attribution: 0.562 ± 0.863, t = 1.84
- local_head_minus_own_attribution: 0.000 ± 0.267, t = 0.00
- local_head_minus_mean_ablation: -0.250 ± 0.267, t = -2.65
- local_head_minus_shuffle_ablation: -0.250 ± 0.267, t = -2.65

## disagree

- train MSE: 0.0895 ± 0.0331
- eval MSE: 0.3028 ± 0.0737
- eval corr(pred, signal): 0.8664 ± 0.0389
- mean degree: 22.8115 ± 0.3561
- eval corr(proxy, signal): 0.7509 ± 0.0108
- tie-break prediction MSE: 3.9112 ± 3.3432
- residual-intervention use:
  - sig: 0.0044 ± 0.0028
  - proxy: 0.0957 ± 0.0373
  - noise: 0.1242 ± 0.0519
  - tie: 0.0054 ± 0.0035

| method | rank corr vs ablation | top match ablation | top match residual |
|---|---:|---:|---:|
| local_cmi | -0.500 ± 0.623 | 1/8 | 2/8 |
| local_head | 0.950 ± 0.093 | 6/8 | 0/8 |
| marginal_cmi | 0.975 ± 0.071 | 7/8 | 0/8 |
| attribution | 0.650 ± 0.278 | 4/8 | 0/8 |
| own_attribution | 0.900 ± 0.151 | 6/8 | 0/8 |
| mean_ablation | 1.000 ± 0.000 | 8/8 | 0/8 |
| shuffle_ablation | 1.000 ± 0.000 | 8/8 | 0/8 |
| data_cmi | -0.200 ± 0.454 | 0/8 | 1/8 |
| data_marginal | 0.800 ± 0.000 | 0/8 | 0/8 |

- local_cmi: sig 0.0314 ± 0.0087, proxy 0.0789 ± 0.0333, noise 0.0420 ± 0.0092, tie 0.0345 ± 0.0105
- local_head: sig 0.3281 ± 0.0420, proxy 0.1478 ± 0.0351, noise 0.0767 ± 0.0152, tie 0.3973 ± 0.1105
- marginal_cmi: sig 0.6881 ± 0.1487, proxy 0.3039 ± 0.0481, noise 0.0273 ± 0.0049, tie 0.6912 ± 0.1481
- attribution: sig 1.5214 ± 0.2804, proxy 0.7001 ± 0.1521, noise 1.0566 ± 0.2134, tie 1.4688 ± 0.4650
- own_attribution: sig 1.2716 ± 0.4175, proxy 0.3880 ± 0.0798, noise 0.3042 ± 0.0791, tie 1.3721 ± 0.5151
- mean_ablation: sig 1.1658 ± 0.3112, proxy 0.2801 ± 0.2266, noise 0.1209 ± 0.0502, tie 2.9787 ± 0.9270
- shuffle_ablation: sig 1.3491 ± 0.3841, proxy 0.3049 ± 0.1562, noise 0.1613 ± 0.0608, tie 2.6620 ± 0.9168
- data_cmi: sig 0.0318 ± 0.0039, proxy 0.0656 ± 0.0094, noise 0.0276 ± 0.0022, tie 0.0281 ± 0.0027
- data_marginal: sig 0.7938 ± 0.0513, proxy 0.3147 ± 0.0235, noise 0.0237 ± 0.0024, tie 0.7901 ± 0.0493

- local_cmi_minus_attribution: -1.150 ± 0.602, t = -5.40
- local_cmi_minus_own_attribution: -1.400 ± 0.586, t = -6.76
- local_cmi_minus_mean_ablation: -1.500 ± 0.623, t = -6.81
- local_cmi_minus_shuffle_ablation: -1.500 ± 0.623, t = -6.81
- local_head_minus_attribution: 0.300 ± 0.239, t = 3.55
- local_head_minus_own_attribution: 0.050 ± 0.141, t = 1.00
- local_head_minus_mean_ablation: -0.050 ± 0.093, t = -1.53
- local_head_minus_shuffle_ablation: -0.050 ± 0.093, t = -1.53

