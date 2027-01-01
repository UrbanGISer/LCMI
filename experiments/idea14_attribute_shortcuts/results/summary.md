seeds: 8

## shortcut shifts, frozen models, test MSE
env                    attr           linGNN           mlpGNN           struct     struct-first
id              0.180±0.026      0.154±0.024      0.159±0.023      0.138±0.019      0.138±0.019
weak            0.673±0.300      0.509±0.325      0.433±0.228      0.133±0.018      0.132±0.018
none            1.160±0.676      0.881±0.740      0.776±0.554      0.130±0.013      0.130±0.013
reverse         4.268±2.740      3.319±2.905      2.530±1.657      0.114±0.012      0.113±0.012

## test D, structure changes, attributes stay predictive
attribute_only 0.169±0.023 linear_gnn 0.712±0.288 mlp_gnn 0.696±0.332 structure_only 1.230±0.437 structure_first 1.217±0.418

## cases, in-distribution test MSE
shortcut
  attribute_only: 0.176 ± 0.024
  linear_gnn: 0.145 ± 0.016
  mlp_gnn: 0.156 ± 0.017
  structure_only: 0.134 ± 0.017
  structure_first: 0.135 ± 0.016
  local_structure_first: 0.136 ± 0.015
  cmi_attr: 0.876 ± 0.337
  cmi_struct: 1.040 ± 0.334
  cmi_attr_given_struct: 0.009 ± 0.007
  cmi_struct_given_attr: 0.172 ± 0.048
  local_cmi_attr_given_struct: 0.055 ± 0.013
  local_cmi_struct_given_attr: 0.175 ± 0.041
  local_head_attr_share: 0.120 ± 0.036
  gnn_raw_mass: 0.350 ± 0.156
  gnn_hop_mass: 1.273 ± 0.297
  use_attr_rate: 0.250
  purity: 0.984 ± 0.044
graph_signal
  attribute_only: 0.627 ± 0.258
  linear_gnn: 0.164 ± 0.026
  mlp_gnn: 0.173 ± 0.028
  structure_only: 0.130 ± 0.008
  structure_first: 0.129 ± 0.008
  local_structure_first: 0.131 ± 0.009
  cmi_attr: 0.239 ± 0.134
  cmi_struct: 1.021 ± 0.293
  cmi_attr_given_struct: 0.011 ± 0.007
  cmi_struct_given_attr: 0.793 ± 0.164
  local_cmi_attr_given_struct: 0.057 ± 0.020
  local_cmi_struct_given_attr: 0.731 ± 0.140
  local_head_attr_share: 0.046 ± 0.008
  gnn_raw_mass: 0.122 ± 0.050
  gnn_hop_mass: 2.054 ± 0.826
  use_attr_rate: 0.500
  purity: 1.000 ± 0.000
attribute_signal
  attribute_only: 0.169 ± 0.022
  linear_gnn: 0.169 ± 0.022
  mlp_gnn: 0.171 ± 0.022
  structure_only: 1.088 ± 0.089
  structure_first: 0.183 ± 0.022
  local_structure_first: 0.193 ± 0.028
  cmi_attr: 0.991 ± 0.057
  cmi_struct: 0.035 ± 0.007
  cmi_attr_given_struct: 0.999 ± 0.056
  cmi_struct_given_attr: 0.043 ± 0.015
  local_cmi_attr_given_struct: 1.044 ± 0.068
  local_cmi_struct_given_attr: 0.057 ± 0.013
  local_head_attr_share: 0.493 ± 0.052
  gnn_raw_mass: 0.978 ± 0.043
  gnn_hop_mass: 0.571 ± 0.281
  use_attr_rate: 1.000
  purity: 1.000 ± 0.000
complementary
  attribute_only: 0.686 ± 0.122
  linear_gnn: 0.210 ± 0.019
  mlp_gnn: 0.230 ± 0.035
  structure_only: 1.091 ± 0.123
  structure_first: 0.220 ± 0.033
  local_structure_first: 0.224 ± 0.033
  cmi_attr: 0.531 ± 0.068
  cmi_struct: 0.305 ± 0.092
  cmi_attr_given_struct: 0.972 ± 0.058
  cmi_struct_given_attr: 0.746 ± 0.059
  local_cmi_attr_given_struct: 1.016 ± 0.058
  local_cmi_struct_given_attr: 0.680 ± 0.056
  local_head_attr_share: 0.218 ± 0.026
  gnn_raw_mass: 0.998 ± 0.044
  gnn_hop_mass: 2.065 ± 0.678
  use_attr_rate: 1.000
  purity: 1.000 ± 0.000

## diagnostic AUROC, positive class is the first case
shortcut_vs_graph_signal
  cmi_attr_given_struct: best AUROC 0.641 (low)
  cmi_struct_given_attr: best AUROC 1.000 (low)
  local_cmi_attr_given_struct: best AUROC 0.547 (high)
  local_cmi_struct_given_attr: best AUROC 1.000 (low)
  local_head_attr_share: best AUROC 1.000 (high)
  cmi_attr: best AUROC 1.000 (high)
  cmi_struct: best AUROC 0.547 (low)
shortcut_vs_attribute_signal
  cmi_attr_given_struct: best AUROC 1.000 (low)
  cmi_struct_given_attr: best AUROC 1.000 (high)
  local_cmi_attr_given_struct: best AUROC 1.000 (low)
  local_cmi_struct_given_attr: best AUROC 1.000 (high)
  local_head_attr_share: best AUROC 1.000 (low)
  cmi_attr: best AUROC 0.734 (low)
  cmi_struct: best AUROC 1.000 (high)
graph_signal_vs_attribute_signal
  cmi_attr_given_struct: best AUROC 1.000 (low)
  cmi_struct_given_attr: best AUROC 1.000 (high)
  local_cmi_attr_given_struct: best AUROC 1.000 (low)
  local_cmi_struct_given_attr: best AUROC 1.000 (high)
  local_head_attr_share: best AUROC 1.000 (low)
  cmi_attr: best AUROC 1.000 (low)
  cmi_struct: best AUROC 1.000 (high)
shortcut_vs_complementary
  cmi_attr_given_struct: best AUROC 1.000 (low)
  cmi_struct_given_attr: best AUROC 1.000 (low)
  local_cmi_attr_given_struct: best AUROC 1.000 (low)
  local_cmi_struct_given_attr: best AUROC 1.000 (low)
  local_head_attr_share: best AUROC 1.000 (low)
  cmi_attr: best AUROC 0.859 (high)
  cmi_struct: best AUROC 1.000 (high)

## paired tests
reverse_sf_minus_gnn: diff -3.2056, t -3.12
reverse_sf_minus_attr: diff -4.1545, t -4.29
reverse_sf_minus_mlp: diff -2.4162, t -4.13
reverse_sf_minus_structure: diff -0.0001, t -1.27
reverse_gnn_minus_attr: diff -0.9489, t -2.17
shortcut_sf_minus_gnn: diff -0.0100, t -4.00
shortcut_sf_minus_attr: diff -0.0416, t -10.01
shortcut_local_minus_sf: diff +0.0012, t 1.55
graph_signal_sf_minus_gnn: diff -0.0343, t -4.39
graph_signal_sf_minus_attr: diff -0.4981, t -5.45
graph_signal_local_minus_sf: diff +0.0016, t 2.08
attribute_signal_sf_minus_gnn: diff +0.0139, t 5.78
attribute_signal_sf_minus_attr: diff +0.0139, t 6.13
attribute_signal_local_minus_sf: diff +0.0107, t 2.16
complementary_sf_minus_gnn: diff +0.0099, t 1.01
complementary_sf_minus_attr: diff -0.4666, t -9.77
complementary_local_minus_sf: diff +0.0046, t 2.66
testd_sf_minus_attr: diff +1.0486, t 6.90
testd_sf_minus_gnn: diff +0.5052, t 8.56

mean degree: 16.48 ± 0.32
elapsed_sec: 34.6
