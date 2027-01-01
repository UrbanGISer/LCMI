# Idea 60 self-monitoring controller

seeds: 8
elapsed_s: 67.0

## patch mechanisms

- fixed_depth: 0.8704 ± 0.0956
- node_stopping: 0.9211 ± 0.1031
- ordinary_routing: 0.8946 ± 0.0853
- internal_controller: 0.8666 ± 0.1521
- same_budget_static: 0.8263 ± 0.0857
- mechanism_oracle: 0.6463 ± 0.1081
- budget_internal: 2.6784 ± 0.3991
- budget_stopping: 0.5215 ± 0.8554
- budget_ordinary: 2.8340 ± 0.2017
- budget_static: 2.3750 ± 1.0607
- train_action_hit: 0.3833 ± 0.0556
- purity: 0.8107 ± 0.0173
- mean_degree: 6.0267 ± 0.1868

- internal_minus_fixed: -0.0037, t=-0.11, p=0.9166
- internal_minus_stopping: -0.0545, t=-1.46, p=0.1880
- internal_minus_ordinary: -0.0280, t=-0.68, p=0.5199
- internal_minus_static: 0.0403, t=1.09, p=0.3118
- internal_minus_oracle: 0.2204, t=6.62, p=0.0003

## random mechanisms

- fixed_depth: 0.8058 ± 0.1474
- node_stopping: 0.8452 ± 0.1568
- ordinary_routing: 0.8370 ± 0.1380
- internal_controller: 0.8339 ± 0.1381
- same_budget_static: 0.8171 ± 0.1443
- mechanism_oracle: 0.6387 ± 0.1077
- train_action_hit: 0.3189 ± 0.0837

- internal_minus_fixed: 0.0281, t=0.98, p=0.3616
- internal_minus_stopping: -0.0112, t=-0.43, p=0.6819
- internal_minus_ordinary: -0.0031, t=-0.24, p=0.8137
- internal_minus_static: 0.0169, t=0.64, p=0.5396
