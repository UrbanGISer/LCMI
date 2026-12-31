# Idea 84 relationship-token results

seeds=8, n=150, codebook=8, noise=0.7, hops=2, cap=24, elapsed_s=122.3

## sbm_heldout

### eval

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.204 ± 0.077 | 0.179 ± 0.050 |
| continuous_linear_head | 0.988 ± 0.017 | 0.996 ± 0.012 |
| tokens | 0.979 ± 0.025 | 0.988 ± 0.017 |
| graph_embedding | 0.183 ± 0.047 | 0.163 ± 0.049 |
| graph_embedding_xy | 0.938 ± 0.042 | 0.883 ± 0.040 |
| graph_embedding_head | 0.996 ± 0.012 | 1.000 ± 0.000 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.775 | 25.79 |
| tokens_minus_graph_embedding | 0.796 | 35.82 |
| tokens_minus_graph_embedding_xy | 0.042 | 2.38 |
| tokens_minus_continuous_linear_head | -0.008 | -0.68 |
| tokens_minus_graph_embedding_head | -0.017 | -2.65 |
| continuous_linear_head_minus_continuous_features | 0.783 | 34.49 |
| continuous_linear_head_minus_graph_embedding | 0.804 | 46.81 |
| continuous_linear_head_minus_graph_embedding_xy | 0.050 | 3.24 |
| graph_embedding_head_minus_tokens | 0.017 | 2.65 |

### null

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.150 ± 0.076 | 0.158 ± 0.061 |
| continuous_linear_head | 0.162 ± 0.068 | 0.175 ± 0.066 |
| tokens | 0.171 ± 0.042 | 0.188 ± 0.043 |
| graph_embedding | 0.171 ± 0.090 | 0.175 ± 0.083 |
| graph_embedding_xy | 0.183 ± 0.073 | 0.183 ± 0.050 |
| graph_embedding_head | 0.175 ± 0.035 | 0.175 ± 0.061 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.021 | 0.68 |
| tokens_minus_graph_embedding | 0.000 | 0.00 |
| tokens_minus_graph_embedding_xy | -0.012 | -0.34 |
| tokens_minus_continuous_linear_head | 0.008 | 0.33 |
| tokens_minus_graph_embedding_head | -0.004 | -0.23 |
| continuous_linear_head_minus_continuous_features | 0.013 | 0.48 |
| continuous_linear_head_minus_graph_embedding | -0.008 | -0.30 |
| continuous_linear_head_minus_graph_embedding_xy | -0.021 | -0.71 |
| graph_embedding_head_minus_tokens | 0.004 | 0.23 |

- node_token_acc: 0.7176 ± 0.0290
- tokens_used: 8.0000 ± 0.0000
- quant_mse: 0.0826 ± 0.0025
- pca_mse_3: 0.0035 ± 0.0002
- pca_mse_5: 0.0000 ± 0.0000

## sbm_mixed

### eval

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.146 ± 0.089 | 0.163 ± 0.072 |
| continuous_linear_head | 0.667 ± 0.089 | 0.633 ± 0.104 |
| tokens | 0.675 ± 0.071 | 0.608 ± 0.132 |
| graph_embedding | 0.183 ± 0.108 | 0.196 ± 0.074 |
| graph_embedding_xy | 0.587 ± 0.064 | 0.454 ± 0.099 |
| graph_embedding_head | 0.613 ± 0.089 | 0.608 ± 0.160 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.529 | 12.60 |
| tokens_minus_graph_embedding | 0.492 | 9.48 |
| tokens_minus_graph_embedding_xy | 0.088 | 2.07 |
| tokens_minus_continuous_linear_head | 0.008 | 0.28 |
| tokens_minus_graph_embedding_head | 0.063 | 2.81 |
| continuous_linear_head_minus_continuous_features | 0.521 | 11.47 |
| continuous_linear_head_minus_graph_embedding | 0.483 | 8.27 |
| continuous_linear_head_minus_graph_embedding_xy | 0.079 | 1.71 |
| graph_embedding_head_minus_tokens | -0.063 | -2.81 |

### null

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.133 ± 0.056 | 0.146 ± 0.067 |
| continuous_linear_head | 0.192 ± 0.083 | 0.163 ± 0.090 |
| tokens | 0.188 ± 0.082 | 0.192 ± 0.066 |
| graph_embedding | 0.183 ± 0.082 | 0.163 ± 0.070 |
| graph_embedding_xy | 0.154 ± 0.073 | 0.171 ± 0.086 |
| graph_embedding_head | 0.171 ± 0.052 | 0.208 ± 0.081 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.054 | 1.76 |
| tokens_minus_graph_embedding | 0.004 | 0.10 |
| tokens_minus_graph_embedding_xy | 0.033 | 0.71 |
| tokens_minus_continuous_linear_head | -0.004 | -0.20 |
| tokens_minus_graph_embedding_head | 0.017 | 0.62 |
| continuous_linear_head_minus_continuous_features | 0.058 | 1.94 |
| continuous_linear_head_minus_graph_embedding | 0.008 | 0.21 |
| continuous_linear_head_minus_graph_embedding_xy | 0.037 | 0.86 |
| graph_embedding_head_minus_tokens | -0.017 | -0.62 |

- node_token_acc: 0.4019 ± 0.0283
- tokens_used: 8.0000 ± 0.0000
- quant_mse: 0.0800 ± 0.0045
- pca_mse_3: 0.0034 ± 0.0003
- pca_mse_5: 0.0000 ± 0.0000

## sbm_transfer_shift

### eval

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.162 ± 0.012 | 0.171 ± 0.021 |
| continuous_linear_head | 0.983 ± 0.018 | 0.983 ± 0.018 |
| tokens | 0.983 ± 0.025 | 0.988 ± 0.017 |
| graph_embedding | 0.171 ± 0.012 | 0.162 ± 0.028 |
| graph_embedding_xy | 0.438 ± 0.079 | 0.412 ± 0.082 |
| graph_embedding_head | 0.988 ± 0.017 | 0.992 ± 0.015 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.821 | 93.61 |
| tokens_minus_graph_embedding | 0.812 | 92.66 |
| tokens_minus_graph_embedding_xy | 0.546 | 17.01 |
| tokens_minus_continuous_linear_head | 0.000 | 0.00 |
| tokens_minus_graph_embedding_head | -0.004 | -1.00 |
| continuous_linear_head_minus_continuous_features | 0.821 | 134.58 |
| continuous_linear_head_minus_graph_embedding | 0.812 | 133.21 |
| continuous_linear_head_minus_graph_embedding_xy | 0.546 | 17.01 |
| graph_embedding_head_minus_tokens | 0.004 | 1.00 |

### null

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.162 ± 0.012 | 0.162 ± 0.012 |
| continuous_linear_head | 0.163 ± 0.077 | 0.192 ± 0.077 |
| tokens | 0.188 ± 0.043 | 0.183 ± 0.089 |
| graph_embedding | 0.167 ± 0.000 | 0.150 ± 0.025 |
| graph_embedding_xy | 0.158 ± 0.053 | 0.179 ± 0.025 |
| graph_embedding_head | 0.221 ± 0.071 | 0.146 ± 0.080 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.025 | 1.82 |
| tokens_minus_graph_embedding | 0.021 | 1.36 |
| tokens_minus_graph_embedding_xy | 0.029 | 1.11 |
| tokens_minus_continuous_linear_head | 0.025 | 1.03 |
| tokens_minus_graph_embedding_head | -0.033 | -1.28 |
| continuous_linear_head_minus_continuous_features | 0.000 | 0.00 |
| continuous_linear_head_minus_graph_embedding | -0.004 | -0.15 |
| continuous_linear_head_minus_graph_embedding_xy | 0.004 | 0.12 |
| graph_embedding_head_minus_tokens | 0.033 | 1.28 |

- node_token_acc: 0.7250 ± 0.0431
- tokens_used: 8.0000 ± 0.0000
- quant_mse: 0.0819 ± 0.0026
- pca_mse_3: 0.0035 ± 0.0001
- pca_mse_5: 0.0000 ± 0.0000

## sbm_transfer_sparse

### eval

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.104 ± 0.045 | 0.225 ± 0.081 |
| continuous_linear_head | 0.996 ± 0.012 | 1.000 ± 0.000 |
| tokens | 0.988 ± 0.025 | 0.983 ± 0.025 |
| graph_embedding | 0.163 ± 0.042 | 0.167 ± 0.071 |
| graph_embedding_xy | 0.812 ± 0.078 | 0.833 ± 0.084 |
| graph_embedding_head | 0.996 ± 0.012 | 0.996 ± 0.012 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.883 | 49.58 |
| tokens_minus_graph_embedding | 0.825 | 38.21 |
| tokens_minus_graph_embedding_xy | 0.175 | 6.25 |
| tokens_minus_continuous_linear_head | -0.008 | -0.80 |
| tokens_minus_graph_embedding_head | -0.008 | -0.80 |
| continuous_linear_head_minus_continuous_features | 0.892 | 50.85 |
| continuous_linear_head_minus_graph_embedding | 0.833 | 54.01 |
| continuous_linear_head_minus_graph_embedding_xy | 0.183 | 6.07 |
| graph_embedding_head_minus_tokens | 0.008 | 0.80 |

### null

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.146 ± 0.071 | 0.183 ± 0.031 |
| continuous_linear_head | 0.150 ± 0.053 | 0.150 ± 0.082 |
| tokens | 0.171 ± 0.088 | 0.167 ± 0.089 |
| graph_embedding | 0.196 ± 0.049 | 0.217 ± 0.076 |
| graph_embedding_xy | 0.142 ± 0.056 | 0.158 ± 0.056 |
| graph_embedding_head | 0.150 ± 0.069 | 0.142 ± 0.087 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.025 | 0.51 |
| tokens_minus_graph_embedding | -0.025 | -0.74 |
| tokens_minus_graph_embedding_xy | 0.029 | 0.76 |
| tokens_minus_continuous_linear_head | 0.021 | 1.00 |
| tokens_minus_graph_embedding_head | 0.021 | 0.64 |
| continuous_linear_head_minus_continuous_features | 0.004 | 0.12 |
| continuous_linear_head_minus_graph_embedding | -0.046 | -1.77 |
| continuous_linear_head_minus_graph_embedding_xy | 0.008 | 0.42 |
| graph_embedding_head_minus_tokens | -0.021 | -0.64 |

- node_token_acc: 0.7267 ± 0.0316
- tokens_used: 8.0000 ± 0.0000
- quant_mse: 0.0834 ± 0.0032
- pca_mse_3: 0.0035 ± 0.0001
- pca_mse_5: 0.0000 ± 0.0000

## er_heldout

### eval

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.167 ± 0.076 | 0.154 ± 0.050 |
| continuous_linear_head | 0.983 ± 0.018 | 0.988 ± 0.017 |
| tokens | 0.996 ± 0.012 | 0.996 ± 0.012 |
| graph_embedding | 0.175 ± 0.071 | 0.171 ± 0.077 |
| graph_embedding_xy | 0.908 ± 0.056 | 0.863 ± 0.065 |
| graph_embedding_head | 0.996 ± 0.012 | 0.996 ± 0.012 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.829 | 29.12 |
| tokens_minus_graph_embedding | 0.821 | 29.94 |
| tokens_minus_graph_embedding_xy | 0.087 | 4.41 |
| tokens_minus_continuous_linear_head | 0.012 | 2.05 |
| tokens_minus_graph_embedding_head | 0.000 | 0.00 |
| continuous_linear_head_minus_continuous_features | 0.817 | 25.93 |
| continuous_linear_head_minus_graph_embedding | 0.808 | 27.51 |
| continuous_linear_head_minus_graph_embedding_xy | 0.075 | 3.21 |
| graph_embedding_head_minus_tokens | 0.000 | 0.00 |

### null

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.171 ± 0.038 | 0.200 ± 0.050 |
| continuous_linear_head | 0.171 ± 0.045 | 0.175 ± 0.075 |
| tokens | 0.154 ± 0.035 | 0.183 ± 0.076 |
| graph_embedding | 0.188 ± 0.056 | 0.204 ± 0.105 |
| graph_embedding_xy | 0.221 ± 0.067 | 0.204 ± 0.081 |
| graph_embedding_head | 0.171 ± 0.049 | 0.167 ± 0.067 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | -0.017 | -1.18 |
| tokens_minus_graph_embedding | -0.033 | -1.25 |
| tokens_minus_graph_embedding_xy | -0.067 | -2.57 |
| tokens_minus_continuous_linear_head | -0.017 | -0.71 |
| tokens_minus_graph_embedding_head | -0.017 | -0.64 |
| continuous_linear_head_minus_continuous_features | -0.000 | -0.00 |
| continuous_linear_head_minus_graph_embedding | -0.017 | -1.32 |
| continuous_linear_head_minus_graph_embedding_xy | -0.050 | -1.93 |
| graph_embedding_head_minus_tokens | 0.017 | 0.64 |

- node_token_acc: 0.7198 ± 0.0446
- tokens_used: 8.0000 ± 0.0000
- quant_mse: 0.0822 ± 0.0031
- pca_mse_3: 0.0035 ± 0.0002
- pca_mse_5: 0.0000 ± 0.0000

## sbm_to_er

### eval

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.175 ± 0.102 | 0.175 ± 0.046 |
| continuous_linear_head | 0.992 ± 0.015 | 0.988 ± 0.017 |
| tokens | 1.000 ± 0.000 | 1.000 ± 0.000 |
| graph_embedding | 0.192 ± 0.079 | 0.175 ± 0.089 |
| graph_embedding_xy | 0.863 ± 0.063 | 0.858 ± 0.056 |
| graph_embedding_head | 0.996 ± 0.012 | 1.000 ± 0.000 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.825 | 22.88 |
| tokens_minus_graph_embedding | 0.808 | 28.87 |
| tokens_minus_graph_embedding_xy | 0.137 | 6.19 |
| tokens_minus_continuous_linear_head | 0.008 | 1.53 |
| tokens_minus_graph_embedding_head | 0.004 | 1.00 |
| continuous_linear_head_minus_continuous_features | 0.817 | 23.28 |
| continuous_linear_head_minus_graph_embedding | 0.800 | 27.71 |
| continuous_linear_head_minus_graph_embedding_xy | 0.129 | 5.81 |
| graph_embedding_head_minus_tokens | -0.004 | -1.00 |

### null

| method | accuracy | retrieval |
|---|---:|---:|
| continuous_features | 0.150 ± 0.053 | 0.150 ± 0.080 |
| continuous_linear_head | 0.163 ± 0.045 | 0.154 ± 0.043 |
| tokens | 0.163 ± 0.049 | 0.158 ± 0.058 |
| graph_embedding | 0.138 ± 0.058 | 0.196 ± 0.065 |
| graph_embedding_xy | 0.154 ± 0.092 | 0.158 ± 0.024 |
| graph_embedding_head | 0.183 ± 0.050 | 0.200 ± 0.067 |

| contrast | delta acc | t |
|---|---:|---:|
| tokens_minus_continuous_features | 0.012 | 0.41 |
| tokens_minus_graph_embedding | 0.025 | 0.68 |
| tokens_minus_graph_embedding_xy | 0.008 | 0.22 |
| tokens_minus_continuous_linear_head | -0.000 | -0.00 |
| tokens_minus_graph_embedding_head | -0.021 | -0.92 |
| continuous_linear_head_minus_continuous_features | 0.013 | 0.43 |
| continuous_linear_head_minus_graph_embedding | 0.025 | 0.92 |
| continuous_linear_head_minus_graph_embedding_xy | 0.008 | 0.28 |
| graph_embedding_head_minus_tokens | 0.021 | 0.92 |

- node_token_acc: 0.7085 ± 0.0349
- tokens_used: 8.0000 ± 0.0000
- quant_mse: 0.0826 ± 0.0036
- pca_mse_3: 0.0035 ± 0.0001
- pca_mse_5: 0.0000 ± 0.0000

