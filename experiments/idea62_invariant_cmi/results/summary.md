seeds=8 communities=24 local_n=80 elapsed_sec=184.7

## linear
estimator                       rho_raw       rho_mono      stability
linear_ksg                  0.920±0.015    0.845±0.099    0.863±0.061
rank_linear_ksg             0.919±0.022    0.919±0.022    1.000±0.000
spline_ksg                  0.924±0.027    0.856±0.045    0.889±0.044
rank_spline_ksg             0.904±0.034    0.904±0.034    1.000±0.000
partial_copula_ksg          0.861±0.033    0.861±0.033    1.000±0.000
linear_head                 0.916±0.029    0.610±0.161    0.662±0.138
rank_head                   0.890±0.036    0.890±0.036    1.000±0.000
neural_resid_ksg            0.875±0.037    0.794±0.047    0.807±0.033
rank_neural_resid_ksg       0.869±0.031    0.869±0.031    1.000±0.000
linear_head_signed          0.916±0.029    0.610±0.161    0.662±0.138

## misspec
estimator                       rho_raw       rho_mono      stability
linear_ksg                  0.655±0.091    0.118±0.321    0.187±0.250
rank_linear_ksg             0.712±0.100    0.712±0.100    1.000±0.000
spline_ksg                  0.929±0.019    0.553±0.128    0.577±0.146
rank_spline_ksg             0.887±0.040    0.887±0.040    1.000±0.000
partial_copula_ksg          0.784±0.074    0.784±0.074    1.000±0.000
linear_head                 0.534±0.099   -0.089±0.239    0.139±0.194
rank_head                   0.678±0.064    0.678±0.064    1.000±0.000
neural_resid_ksg            0.869±0.039    0.391±0.100    0.442±0.124
rank_neural_resid_ksg       0.818±0.068    0.818±0.068    1.000±0.000
linear_head_signed          0.534±0.099   -0.089±0.239    0.139±0.194

## contrasts
linear   rank_linear_ksg - linear_ksg [spearman_transformed]: +0.074  t=1.95  p=0.0919
linear   partial_copula_ksg - linear_ksg [spearman_transformed]: +0.016  t=0.40  p=0.6986
linear   rank_neural_resid_ksg - linear_ksg [spearman_transformed]: +0.024  t=0.63  p=0.5471
linear   neural_resid_ksg - linear_ksg [spearman_transformed]: -0.052  t=-1.64  p=0.1458
linear   rank_linear_ksg - linear_ksg [rank_stability]: +0.137  t=6.36  p=0.0004
linear   partial_copula_ksg - rank_neural_resid_ksg [spearman_transformed]: -0.008  t=-0.71  p=0.5033
misspec  spline_ksg - linear_ksg [spearman_raw]: +0.274  t=8.52  p=0.0001
misspec  partial_copula_ksg - linear_ksg [spearman_raw]: +0.129  t=2.59  p=0.0358
misspec  neural_resid_ksg - linear_ksg [spearman_raw]: +0.214  t=7.39  p=0.0002
misspec  rank_spline_ksg - linear_ksg [spearman_transformed]: +0.769  t=6.47  p=0.0003
misspec  partial_copula_ksg - linear_ksg [spearman_transformed]: +0.666  t=6.22  p=0.0004
misspec  rank_neural_resid_ksg - linear_ksg [spearman_transformed]: +0.700  t=5.51  p=0.0009
misspec  partial_copula_ksg - spline_ksg [spearman_raw]: -0.146  t=-6.37  p=0.0004
misspec  rank_neural_resid_ksg - partial_copula_ksg [spearman_transformed]: +0.034  t=1.16  p=0.2825
misspec  linear_ksg - linear_head [spearman_raw]: +0.122  t=3.17  p=0.0157
