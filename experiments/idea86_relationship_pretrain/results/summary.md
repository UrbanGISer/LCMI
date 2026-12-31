# Idea 86 results

setting: non-spatial stochastic block graph, local linear head on 2-hop neighborhoods
seeds: 8
elapsed_s: 31.3
config: {"n_pretrain": 21, "pre_epochs": 36, "ft_epochs": 100, "ft_lr": 0.005, "lr": 0.01, "n_labels": 48, "n_change_labels": 24, "n": 240}

## Downstream regression MSE

- scratch: 0.9343 ± 0.1638
- mae: 0.9657 ± 0.1276
- rel_x: 1.0553 ± 0.1301
- ridge: 1.0054 ± 0.1531
- mlp: 0.5284 ± 0.2328

## Change localization AUROC

- scratch_xy: 0.9956 ± 0.0043
- mae_xy: 0.9942 ± 0.0044
- rel_xy: 0.9960 ± 0.0035
- rel_xy_zeroshot: 0.4520 ± 0.2729
- scratch_x: 0.8002 ± 0.0807
- rel_x: 0.7899 ± 0.0622
- rel_x_zeroshot: 0.4908 ± 0.1084
- linear_head: 0.9066 ± 0.0493

## Pretext

- pretext_type_x: 0.3125 ± 0.1263
- pretext_type_xy: 0.3571 ± 0.1145
- pretext_shift_x: 0.7054 ± 0.1346
- pretext_shift_xy: 0.7768 ± 0.0890
- pretext_loc_x: 0.5126 ± 0.0579
- pretext_loc_xy: 0.6029 ± 0.0974
- pretext_loc_head: 0.7873 ± 0.0201

## Per-type localization AUROC

- none: x nan ± nan; xy nan ± nan; head nan ± nan
- covariate: x nan ± nan; xy nan ± nan; head nan ± nan
- sign: x 0.5179 ± 0.0729; xy 0.5586 ± 0.1306; head 0.8677 ± 0.0315
- shape: x 0.5022 ± 0.0539; xy 0.7780 ± 0.1790; head 0.8663 ± 0.0367
- noise: x 0.5183 ± 0.0847; xy 0.6420 ± 0.1355; head 0.8184 ± 0.0255
- range: x 0.5100 ± 0.0555; xy 0.5341 ± 0.1201; head 0.7042 ± 0.0943
- correlation: x 0.5146 ± 0.2656; xy 0.5019 ± 0.1875; head 0.6800 ± 0.0329

## Representation distance

- mean 2-hop neighborhood: 38.9750 ± 2.6078
- mae: covariate 0.2563 ± 0.1135; sign 0.0024 ± 0.0054; gap -0.2539 ± 0.1136
- rel_x: covariate 0.5793 ± 0.2258; sign 0.0000 ± 0.0000; gap -0.5793 ± 0.2258
- rel_xy: covariate 0.1638 ± 0.2233; sign 0.1253 ± 0.0541; gap -0.0385 ± 0.2271

## Paired differences

- mse_rel_x_minus_scratch: +0.1210 (sd 0.1171, t 2.92)
- mse_rel_x_minus_mae: +0.0896 (sd 0.0456, t 5.56)
- mse_mae_minus_scratch: +0.0314 (sd 0.1026, t 0.87)
- mse_scratch_minus_ridge: -0.0710 (sd 0.0849, t -2.37)
- mse_rel_x_minus_mlp: +0.5269 (sd 0.2056, t 7.25)
- mse_scratch_minus_mlp: +0.4059 (sd 0.2103, t 5.46)
- auc_rel_xy_minus_scratch_xy: +0.0005 (sd 0.0023, t 0.57)
- auc_head_minus_rel_xy_zeroshot: +0.4546 (sd 0.2494, t 5.15)
- auc_scratch_xy_minus_scratch_x: +0.1953 (sd 0.0793, t 6.97)
- pretext_loc_xy_minus_head: -0.1844 (sd 0.0872, t -5.98)
- pretext_shift_xy_minus_shift_x: +0.0714 (sd 0.1323, t 1.53)
- sign_auc_head_minus_xy: +0.3091 (sd 0.1174, t 7.45)
