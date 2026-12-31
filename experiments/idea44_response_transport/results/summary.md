seeds=8 n=256 T=14 seconds=103.6
degree=12.25 jaccard=0.632 purity=0.894 local_cmi=0.562 global_cmi=0.004 source_mass=1.000 self_mass=0.000 label_frac=0.351
FORECAST MSE
  persist: 1.2899 ± 0.0721
  diffusion: 1.1298 ± 0.0617
  transport: 0.2480 ± 0.0123
  transport_reaction: 0.2480 ± 0.0123
  oracle_shift: 0.2398 ± 0.0105
  history_ridge: 1.0897 ± 0.0466
  head_diffusion: 0.7134 ± 0.0607
  dynamic_gnn: 1.9037 ± 0.0760
  true_beta: 0.1592 ± 0.0069
FORECAST SLOPE RMSE
  persist: 0.7435 ± 0.0124
  diffusion: 0.6944 ± 0.0126
  transport: 0.1864 ± 0.0071
  transport_reaction: 0.1864 ± 0.0071
  oracle_shift: 0.1783 ± 0.0094
SPARSE MSE
  refit: 0.5102 ± 0.0259
  transport_update: 0.4356 ± 0.0256
  diffusion_update: 0.5086 ± 0.0265
  transport_only: 0.4586 ± 0.0381
STATIONARY FORECAST
  persist: 0.3470 ± 0.0111
  diffusion: 0.2884 ± 0.0056
  transport: 0.4274 ± 0.0222
  oracle_shift: 1.1786 ± 0.0744
  history_ridge: 0.5122 ± 0.0346
  head_diffusion: 0.2770 ± 0.0044
STATIONARY SPARSE MSE
  refit: 0.5198 ± 0.0341
  transport_update: 0.4486 ± 0.0287
  diffusion_update: 0.4533 ± 0.0316
  transport_only: 0.5380 ± 0.0155
PAIRED
  forecast_transport_minus_persist: diff=-1.0420 t=-42.92
  forecast_transport_minus_diffusion: diff=-0.8818 t=-43.91
  forecast_transport_minus_history: diff=-0.8418 t=-51.56
  forecast_transport_minus_head_diffusion: diff=-0.4654 t=-22.71
  forecast_transport_minus_gnn: diff=-1.6558 t=-64.06
  forecast_reaction_minus_transport: diff=0.0000 t=0.00
  sparse_update_minus_refit: diff=-0.0746 t=-20.81
  sparse_diffusion_update_minus_refit: diff=-0.0016 t=-0.53
  stationary_transport_minus_persist: diff=0.0804 t=8.48
  stationary_sparse_update_minus_refit: diff=-0.0712 t=-13.44
