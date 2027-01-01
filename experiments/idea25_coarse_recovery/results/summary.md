# Idea 25 coarse recovery

seeds: 8
cluster accuracy: 1.000 ± 0.000
fine-label slope RMSE: 0.041 ± 0.013
fine-label sign: 1.000 ± 0.000
fine-label local CMI Spearman: 0.938 ± 0.031
elapsed_s: 1.53

## fine_aligned
bags 32; bags/community 4.0; true rank 24.00 ± 0.00; sigma_min 0.0788 ± 0.0461; full-rank rate 1.00 ± 0.00
coarse: slope RMSE 1.122 ± 0.022; sign 0.500 ± 0.000
graph_local: slope RMSE 0.278 ± 0.077; sign 0.969 ± 0.058
oracle_group: slope RMSE 0.278 ± 0.077; sign 0.969 ± 0.058
fine_label: slope RMSE 0.041 ± 0.013; sign 1.000 ± 0.000
graph-local minus coarse RMSE: -0.845, t=-34.03
graph-local minus fine-label RMSE: 0.236, t=9.81
abs-slope Spearman: fine_label 0.949 ± 0.030, graph_local 0.872 ± 0.123, oracle_group 0.872 ± 0.123, coarse nan ± nan
coarse slope -0.152 ± 0.205; bag fit R^2 0.985 ± 0.003

## two_bags
bags 16; bags/community 2.0; true rank 16.00 ± 0.00; sigma_min 0.0000 ± 0.0000; full-rank rate 0.00 ± 0.00
coarse: slope RMSE 1.114 ± 0.028; sign 0.500 ± 0.000
graph_local: slope RMSE 0.627 ± 0.218; sign 0.906 ± 0.088
oracle_group: slope RMSE 0.627 ± 0.218; sign 0.906 ± 0.088
fine_label: slope RMSE 0.041 ± 0.013; sign 1.000 ± 0.000
graph-local minus coarse RMSE: -0.486, t=-6.52
graph-local minus fine-label RMSE: 0.586, t=7.47
abs-slope Spearman: fine_label 0.949 ± 0.030, graph_local 0.348 ± 0.371, oracle_group 0.348 ± 0.371, coarse nan ± nan
coarse slope -0.072 ± 0.201; bag fit R^2 1.000 ± 0.000

## one_bag
bags 8; bags/community 1.0; true rank 8.00 ± 0.00; sigma_min 0.0000 ± 0.0000; full-rank rate 0.00 ± 0.00
coarse: slope RMSE 1.179 ± 0.120; sign 0.500 ± 0.000
graph_local: slope RMSE 1.083 ± 0.006; sign 0.750 ± 0.134
oracle_group: slope RMSE 1.083 ± 0.006; sign 0.750 ± 0.134
fine_label: slope RMSE 0.041 ± 0.013; sign 1.000 ± 0.000
graph-local minus coarse RMSE: -0.095, t=-2.19
graph-local minus fine-label RMSE: 1.042, t=228.33
abs-slope Spearman: fine_label 0.949 ± 0.030, graph_local -0.074 ± 0.456, oracle_group -0.074 ± 0.456, coarse nan ± nan
coarse slope 0.020 ± 0.479; bag fit R^2 1.000 ± 0.000

## fine_mixed
bags 32; bags/community None; true rank 20.00 ± 0.00; sigma_min 0.0000 ± 0.0000; full-rank rate 0.00 ± 0.00
coarse: slope RMSE 1.127 ± 0.043; sign 0.500 ± 0.000
graph_local: slope RMSE 0.228 ± 0.076; sign 1.000 ± 0.000
oracle_group: slope RMSE 0.228 ± 0.076; sign 1.000 ± 0.000
fine_label: slope RMSE 0.041 ± 0.013; sign 1.000 ± 0.000
graph-local minus coarse RMSE: -0.900, t=-48.73
graph-local minus fine-label RMSE: 0.187, t=7.61
abs-slope Spearman: fine_label 0.949 ± 0.030, graph_local 0.884 ± 0.097, oracle_group 0.884 ± 0.097, coarse nan ± nan
coarse slope 0.083 ± 0.275; bag fit R^2 0.975 ± 0.014

one_bag_minus_fine_aligned: 0.806, t=29.60
two_bags_minus_fine_aligned: 0.350, t=4.02
mixed_minus_fine_aligned: -0.050, t=-1.94
