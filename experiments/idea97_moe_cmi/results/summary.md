### Scenario A -- no coordinates  (n_seeds=10)

| method | test MSE (mean +/- sd) | test R2 | paired d vs best single |
|---|---|---|---|
| mlp | 0.7581 +/- 0.0270 | 0.2455 | -0.1494 +/- 0.0155 |
| gnn | 0.6088 +/- 0.0258 | 0.3942 | +0.0000 +/- 0.0000 |
| ens-0.5 | 0.6202 +/- 0.0249 | 0.3828 | -0.0114 +/- 0.0092 |
| ens-alpha | 0.6012 +/- 0.0260 | 0.4017 | +0.0076 +/- 0.0043 |
| gate-cmi | 0.5150 +/- 0.0365 | 0.4876 | +0.0937 +/- 0.0175 |
| gate-cmi-true | 0.5265 +/- 0.0302 | 0.4760 | +0.0822 +/- 0.0129 |
| gate-conf | 0.6083 +/- 0.0239 | 0.3946 | +0.0005 +/- 0.0078 |
| gate-mlpres | 0.5293 +/- 0.0382 | 0.4733 | +0.0795 +/- 0.0199 |
| gate-risk | 0.5211 +/- 0.0367 | 0.4814 | +0.0876 +/- 0.0192 |
| gate-router | 0.5959 +/- 0.0328 | 0.4070 | +0.0128 +/- 0.0107 |
| oracle-block | 0.5110 +/- 0.0433 | 0.4914 | +0.0977 +/- 0.0255 |
| oracle-node | 0.4063 +/- 0.0273 | 0.5957 | +0.2024 +/- 0.0177 |

best single expert = `gnn`; alpha* (global blend) = 0.83

Paired comparisons (positive = first method better), mean diff +/- sd, paired t:
- gate-cmi vs gnn: +0.0937 +/- 0.0175  (t=+16.96)
- gate-cmi vs ens-alpha: +0.0862 +/- 0.0149  (t=+18.30)
- gate-cmi vs gate-risk: +0.0061 +/- 0.0116  (t=+1.66)
- gate-cmi vs gate-conf: +0.0933 +/- 0.0162  (t=+18.20)
- gate-cmi vs gate-router: +0.0809 +/- 0.0191  (t=+13.36)
- gate-cmi vs oracle-block: -0.0040 +/- 0.0212  (t=-0.59)
- gate-risk vs ens-alpha: +0.0800 +/- 0.0174  (t=+14.56)
- gate-cmi-true vs gate-cmi: -0.0115 +/- 0.0098  (t=-3.74)
- oracle-node vs gnn: +0.2024 +/- 0.0177  (t=+36.11)

- Spearman(CMI_hat, err_mlp-err_gnn): +0.354 +/- 0.039
- Spearman(CMI_true, gap): +0.403 +/- 0.039
- Spearman(CMI_hat, CMI_true): +0.886 +/- 0.008
- Spearman(local risk gate, gap): +0.342 +/- 0.040
- fraction of test nodes GNN better: +0.560 +/- 0.010

| block | mean err_mlp-err_gnn | mean CMI_hat | CMI_true |
|---|---|---|---|
| 0 | -0.2074 | 0.0139 | 0.0000 |
| 1 | +0.5029 | 0.4397 | 0.6646 |
| 2 | -0.2080 | 0.0122 | 0.0000 |
| 3 | +0.5166 | 0.4271 | 0.6646 |

### Scenario A -- coords given to experts  (n_seeds=10)

| method | test MSE (mean +/- sd) | test R2 | paired d vs best single |
|---|---|---|---|
| mlp | 0.7324 +/- 0.0281 | 0.2711 | -0.2759 +/- 0.0290 |
| gnn | 0.4565 +/- 0.0227 | 0.5458 | +0.0000 +/- 0.0000 |
| ens-0.5 | 0.4991 +/- 0.0168 | 0.5033 | -0.0426 +/- 0.0132 |
| ens-alpha | 0.4507 +/- 0.0205 | 0.5515 | +0.0058 +/- 0.0041 |
| gate-cmi | 0.4176 +/- 0.0201 | 0.5844 | +0.0388 +/- 0.0102 |
| gate-cmi-true | 0.4117 +/- 0.0183 | 0.5902 | +0.0447 +/- 0.0098 |
| gate-conf | 0.4646 +/- 0.0234 | 0.5376 | -0.0082 +/- 0.0042 |
| gate-mlpres | 0.4290 +/- 0.0228 | 0.5731 | +0.0275 +/- 0.0133 |
| gate-risk | 0.4269 +/- 0.0198 | 0.5752 | +0.0296 +/- 0.0099 |
| gate-router | 0.4665 +/- 0.0243 | 0.5358 | -0.0100 +/- 0.0157 |
| oracle-block | 0.4179 +/- 0.0216 | 0.5841 | +0.0385 +/- 0.0184 |
| oracle-node | 0.2985 +/- 0.0122 | 0.7029 | +0.1580 +/- 0.0172 |

best single expert = `gnn`; alpha* (global blend) = 0.89

Paired comparisons (positive = first method better), mean diff +/- sd, paired t:
- gate-cmi vs gnn: +0.0388 +/- 0.0102  (t=+12.00)
- gate-cmi vs ens-alpha: +0.0331 +/- 0.0099  (t=+10.61)
- gate-cmi vs gate-risk: +0.0093 +/- 0.0034  (t=+8.52)
- gate-cmi vs gate-conf: +0.0470 +/- 0.0100  (t=+14.82)
- gate-cmi vs gate-router: +0.0488 +/- 0.0123  (t=+12.60)
- gate-cmi vs oracle-block: +0.0003 +/- 0.0110  (t=+0.09)
- gate-risk vs ens-alpha: +0.0238 +/- 0.0096  (t=+7.85)
- gate-cmi-true vs gate-cmi: +0.0059 +/- 0.0063  (t=+2.95)
- oracle-node vs gnn: +0.1580 +/- 0.0172  (t=+29.02)

- Spearman(CMI_hat, err_mlp-err_gnn): +0.305 +/- 0.020
- Spearman(CMI_true, gap): +0.358 +/- 0.029
- Spearman(CMI_hat, CMI_true): +0.886 +/- 0.008
- Spearman(local risk gate, gap): +0.296 +/- 0.019
- fraction of test nodes GNN better: +0.578 +/- 0.019

| block | mean err_mlp-err_gnn | mean CMI_hat | CMI_true |
|---|---|---|---|
| 0 | -0.0929 | 0.0139 | 0.0000 |
| 1 | +0.6365 | 0.4397 | 0.6646 |
| 2 | -0.0856 | 0.0122 | 0.0000 |
| 3 | +0.6531 | 0.4271 | 0.6646 |

### Scenario B -- no coordinates  (n_seeds=10)

| method | test MSE (mean +/- sd) | test R2 | paired d vs best single |
|---|---|---|---|
| mlp | 0.9781 +/- 0.0255 | 0.0198 | -0.0057 +/- 0.0288 |
| gnn | 0.9724 +/- 0.0244 | 0.0252 | +0.0000 +/- 0.0000 |
| ens-0.5 | 0.9608 +/- 0.0220 | 0.0370 | +0.0116 +/- 0.0198 |
| ens-alpha | 0.9598 +/- 0.0235 | 0.0381 | +0.0127 +/- 0.0178 |
| gate-cmi | 0.9486 +/- 0.0218 | 0.0492 | +0.0238 +/- 0.0190 |
| gate-cmi-true | 0.9563 +/- 0.0210 | 0.0415 | +0.0162 +/- 0.0172 |
| gate-conf | 0.9681 +/- 0.0187 | 0.0296 | +0.0043 +/- 0.0155 |
| gate-mlpres | 0.9714 +/- 0.0236 | 0.0264 | +0.0011 +/- 0.0180 |
| gate-risk | 0.9591 +/- 0.0215 | 0.0387 | +0.0134 +/- 0.0132 |
| gate-router | 0.9616 +/- 0.0200 | 0.0361 | +0.0108 +/- 0.0113 |
| oracle-block | 0.9510 +/- 0.0189 | 0.0468 | +0.0214 +/- 0.0201 |
| oracle-node | 0.8353 +/- 0.0392 | 0.1630 | +0.1371 +/- 0.0429 |

best single expert = `gnn`; alpha* (global blend) = 0.72

Paired comparisons (positive = first method better), mean diff +/- sd, paired t:
- gate-cmi vs gnn: +0.0238 +/- 0.0190  (t=+3.96)
- gate-cmi vs ens-alpha: +0.0111 +/- 0.0104  (t=+3.39)
- gate-cmi vs gate-risk: +0.0104 +/- 0.0125  (t=+2.65)
- gate-cmi vs gate-conf: +0.0195 +/- 0.0088  (t=+7.02)
- gate-cmi vs gate-router: +0.0130 +/- 0.0098  (t=+4.20)
- gate-cmi vs oracle-block: +0.0024 +/- 0.0083  (t=+0.92)
- gate-risk vs ens-alpha: +0.0007 +/- 0.0168  (t=+0.13)
- gate-cmi-true vs gate-cmi: -0.0076 +/- 0.0088  (t=-2.76)
- oracle-node vs gnn: +0.1371 +/- 0.0429  (t=+10.12)

- Spearman(CMI_hat, err_mlp-err_gnn): +0.153 +/- 0.057
- Spearman(CMI_true, gap): +0.063 +/- 0.027
- Spearman(CMI_hat, CMI_true): +0.177 +/- 0.112
- Spearman(local risk gate, gap): +0.087 +/- 0.084
- fraction of test nodes GNN better: +0.516 +/- 0.024

| block | mean err_mlp-err_gnn | mean CMI_hat | CMI_true |
|---|---|---|---|
| 0 | -0.0619 | 0.0078 | 0.0000 |
| 1 | +0.1316 | 0.2826 | 0.5893 |
| 2 | -0.0403 | 0.0020 | 1.1513 |
| 3 | -0.0083 | 0.0034 | 0.0000 |

### Scenario B -- coords given to experts  (n_seeds=10)

| method | test MSE (mean +/- sd) | test R2 | paired d vs best single |
|---|---|---|---|
| mlp | 0.9802 +/- 0.0196 | 0.0176 | -0.0263 +/- 0.0113 |
| gnn | 0.9539 +/- 0.0198 | 0.0439 | +0.0000 +/- 0.0000 |
| ens-0.5 | 0.9396 +/- 0.0235 | 0.0583 | +0.0142 +/- 0.0150 |
| ens-alpha | 0.9395 +/- 0.0232 | 0.0584 | +0.0144 +/- 0.0131 |
| gate-cmi | 0.9239 +/- 0.0254 | 0.0740 | +0.0300 +/- 0.0144 |
| gate-cmi-true | 0.9311 +/- 0.0242 | 0.0668 | +0.0228 +/- 0.0112 |
| gate-conf | 0.9468 +/- 0.0253 | 0.0510 | +0.0070 +/- 0.0132 |
| gate-mlpres | 0.9534 +/- 0.0212 | 0.0444 | +0.0004 +/- 0.0089 |
| gate-risk | 0.9367 +/- 0.0273 | 0.0612 | +0.0172 +/- 0.0178 |
| gate-router | 0.9517 +/- 0.0239 | 0.0461 | +0.0022 +/- 0.0100 |
| oracle-block | 0.9309 +/- 0.0307 | 0.0670 | +0.0230 +/- 0.0209 |
| oracle-node | 0.7798 +/- 0.0517 | 0.2186 | +0.1741 +/- 0.0469 |

best single expert = `gnn`; alpha* (global blend) = 0.75

Paired comparisons (positive = first method better), mean diff +/- sd, paired t:
- gate-cmi vs gnn: +0.0300 +/- 0.0144  (t=+6.59)
- gate-cmi vs ens-alpha: +0.0156 +/- 0.0052  (t=+9.55)
- gate-cmi vs gate-risk: +0.0128 +/- 0.0116  (t=+3.49)
- gate-cmi vs gate-conf: +0.0230 +/- 0.0090  (t=+8.10)
- gate-cmi vs gate-router: +0.0278 +/- 0.0160  (t=+5.48)
- gate-cmi vs oracle-block: +0.0070 +/- 0.0174  (t=+1.27)
- gate-risk vs ens-alpha: +0.0028 +/- 0.0096  (t=+0.93)
- gate-cmi-true vs gate-cmi: -0.0072 +/- 0.0074  (t=-3.08)
- oracle-node vs gnn: +0.1741 +/- 0.0469  (t=+11.74)

- Spearman(CMI_hat, err_mlp-err_gnn): +0.167 +/- 0.031
- Spearman(CMI_true, gap): +0.059 +/- 0.043
- Spearman(CMI_hat, CMI_true): +0.177 +/- 0.112
- Spearman(local risk gate, gap): +0.105 +/- 0.040
- fraction of test nodes GNN better: +0.522 +/- 0.010

| block | mean err_mlp-err_gnn | mean CMI_hat | CMI_true |
|---|---|---|---|
| 0 | -0.0517 | 0.0078 | 0.0000 |
| 1 | +0.2160 | 0.2826 | 0.5893 |
| 2 | -0.0369 | 0.0020 | 1.1513 |
| 3 | -0.0256 | 0.0034 | 0.0000 |

### Scenario C -- no coordinates  (n_seeds=10)

| method | test MSE (mean +/- sd) | test R2 | paired d vs best single |
|---|---|---|---|
| mlp | 1.0146 +/- 0.0291 | -0.0131 | -0.0575 +/- 0.0625 |
| gnn | 0.9571 +/- 0.0547 | 0.0451 | +0.0000 +/- 0.0000 |
| ens-0.5 | 0.9347 +/- 0.0688 | 0.0676 | +0.0224 +/- 0.0387 |
| ens-alpha | 0.9301 +/- 0.0684 | 0.0722 | +0.0270 +/- 0.0297 |
| gate-cmi | 0.9346 +/- 0.0643 | 0.0677 | +0.0225 +/- 0.0321 |
| gate-cmi-true | 0.9054 +/- 0.0892 | 0.0974 | +0.0518 +/- 0.0476 |
| gate-conf | 0.9418 +/- 0.0691 | 0.0606 | +0.0154 +/- 0.0273 |
| gate-mlpres | 0.9333 +/- 0.0673 | 0.0691 | +0.0238 +/- 0.0274 |
| gate-risk | 0.9327 +/- 0.0712 | 0.0697 | +0.0244 +/- 0.0344 |
| gate-router | 0.9488 +/- 0.0516 | 0.0533 | +0.0083 +/- 0.0299 |
| oracle-block | 0.9159 +/- 0.0956 | 0.0871 | +0.0412 +/- 0.0534 |
| oracle-node | 0.7412 +/- 0.1631 | 0.2620 | +0.2159 +/- 0.1306 |

best single expert = `gnn`; alpha* (global blend) = 0.81

Paired comparisons (positive = first method better), mean diff +/- sd, paired t:
- gate-cmi vs gnn: +0.0225 +/- 0.0321  (t=+2.22)
- gate-cmi vs ens-alpha: -0.0045 +/- 0.0095  (t=-1.49)
- gate-cmi vs gate-risk: -0.0019 +/- 0.0213  (t=-0.29)
- gate-cmi vs gate-conf: +0.0071 +/- 0.0127  (t=+1.77)
- gate-cmi vs gate-router: +0.0142 +/- 0.0164  (t=+2.74)
- gate-cmi vs oracle-block: -0.0187 +/- 0.0374  (t=-1.58)
- gate-risk vs ens-alpha: -0.0026 +/- 0.0144  (t=-0.56)
- gate-cmi-true vs gate-cmi: +0.0293 +/- 0.0268  (t=+3.45)
- oracle-node vs gnn: +0.2159 +/- 0.1306  (t=+5.23)

- Spearman(CMI_hat, err_mlp-err_gnn): +0.024 +/- 0.028
- Spearman(CMI_true, gap): +0.179 +/- 0.068
- Spearman(CMI_hat, CMI_true): +0.157 +/- 0.120
- Spearman(local risk gate, gap): +0.057 +/- 0.054
- fraction of test nodes GNN better: +0.534 +/- 0.023

| block | mean err_mlp-err_gnn | mean CMI_hat | CMI_true |
|---|---|---|---|
| 0 | -0.1068 | 0.0036 | 0.0000 |
| 1 | +0.2213 | 0.0081 | 0.6646 |
| 2 | -0.1092 | 0.0035 | 0.0000 |
| 3 | +0.2246 | 0.0073 | 0.6646 |

KSG cross-check: {'spearman_copula_vs_ksg': 0.9456170331265812, 'n_anchor': 60, 'window': 160}
