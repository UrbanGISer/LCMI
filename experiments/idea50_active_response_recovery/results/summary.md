## scenario hetero
n=1800, budget=90, mean degree=17.70, mean 2-hop window=211.9, mean window purity=0.987
method | slope RMSE | pred MSE | sign acc | mean |x1| | mean sigma
random | 0.423 ± 0.284 | 3.871 ± 1.168 | 0.925 | 0.799 | 1.148
uncertainty | 0.248 ± 0.042 | 2.209 ± 0.212 | 0.948 | 1.073 | 0.953
feat-div | 0.220 ± 0.040 | 2.285 ± 0.204 | 0.972 | 1.347 | 0.825
slope-aopt | 0.131 ± 0.012 | 2.426 ± 0.458 | 0.993 | 1.567 | 0.707
oracle | 0.120 ± 0.018 | 2.151 ± 0.278 | 0.994 | 1.966 | 0.553
slope-aopt vs others on slope RMSE (delta>0 means slope-aopt better)
  vs uncertainty: delta=0.118, t=7.22, p=0.000
  vs feat-div: delta=0.090, t=6.24, p=0.000
  vs oracle: delta=-0.011, t=-1.83, p=0.100
  vs random: delta=0.293, t=3.20, p=0.011

## scenario homo
n=1800, budget=90, mean degree=17.74, mean 2-hop window=212.9, mean window purity=0.986
method | slope RMSE | pred MSE | sign acc | mean |x1| | mean sigma
random | 0.362 ± 0.073 | 1.568 ± 0.302 | 0.935 | 0.802 | 0.850
uncertainty | 0.298 ± 0.047 | 1.119 ± 0.081 | 0.947 | 0.971 | 0.850
feat-div | 0.245 ± 0.050 | 1.067 ± 0.124 | 0.960 | 1.329 | 0.850
slope-aopt | 0.176 ± 0.031 | 1.490 ± 0.249 | 0.964 | 1.591 | 0.850
oracle | 0.158 ± 0.016 | 1.358 ± 0.213 | 0.981 | 2.004 | 0.850
slope-aopt vs others on slope RMSE (delta>0 means slope-aopt better)
  vs uncertainty: delta=0.122, t=7.46, p=0.000
  vs feat-div: delta=0.069, t=3.91, p=0.004
  vs oracle: delta=-0.018, t=-2.20, p=0.055
  vs random: delta=0.186, t=7.99, p=0.000

elapsed_sec=140.7
