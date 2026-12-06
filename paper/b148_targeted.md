# B148 zero-CES targeted corrections

Exploratory zero-current-discharge-CES Ti; original continuous segments; conditional frozen-backbone corrections

All four designs, fixed supports. Negative MSE change means smaller candidate MSE. Conditional paired cluster intervals; reused internal VAL.

| Design | Candidate / reference | MSE change % | 95% interval | Excludes zero |
|---|---|---:|---|---|
| V1_r2_k0 | TCN_offset_vs_TCN_current | -0.066 | [-0.274, +0.193] | False |
| V1_r2_k0 | TCN_offset_vs_LSTM_B134 | -34.308 | [-46.017, -17.403] | True |
| V1_r2_k0 | TCN_head_vs_TCN_current | -0.238 | [-1.259, +0.586] | False |
| V1_r2_k0 | TCN_head_vs_LSTM_B134 | -34.422 | [-45.879, -17.937] | True |
| V1_r2_k0 | TCN_slow_vs_TCN_current | -0.560 | [-1.598, +0.381] | False |
| V1_r2_k0 | TCN_slow_vs_LSTM_B134 | -34.633 | [-46.192, -18.063] | True |
| V1_r2_k0 | TCN_balanced_vs_TCN_current | -0.698 | [-3.421, +1.593] | False |
| V1_r2_k0 | TCN_balanced_vs_LSTM_B134 | -34.724 | [-45.990, -18.538] | True |
| V1_r2_k0 | snapshot_vs_TCN_current | +76.330 | [+42.811, +116.475] | True |
| V1_r2_k0 | snapshot_vs_LSTM_B134 | +15.910 | [+3.345, +37.370] | True |
| V1_r2_k0 | snapshot_slow_vs_TCN_current | +44.859 | [+13.519, +90.191] | True |
| V1_r2_k0 | snapshot_slow_vs_LSTM_B134 | -4.777 | [-23.479, +24.928] | False |
| V1_r2_k0 | BES_slow_vs_TCN_current | +72.274 | [+34.866, +120.830] | True |
| V1_r2_k0 | BES_slow_vs_LSTM_B134 | +13.244 | [-0.955, +34.630] | False |
| V1_r2_k0 | ECEI_slow_vs_TCN_current | +71.089 | [+39.511, +110.822] | True |
| V1_r2_k0 | ECEI_slow_vs_LSTM_B134 | +12.465 | [-3.542, +40.707] | False |
| V1_r2_k0 | TRAIN_selected_vs_TCN_current | -0.066 | [-0.274, +0.193] | False |
| V1_r2_k0 | TRAIN_selected_vs_LSTM_B134 | -34.308 | [-46.017, -17.403] | True |
| V1_r2_k0 | TCN_slow_vs_TCN_head | -0.323 | [-0.807, +0.213] | False |
| V1_r2_k0 | TCN_balanced_vs_TCN_head | -0.461 | [-2.552, +1.372] | False |
| V1_r2_k0 | snapshot_slow_vs_snapshot | -17.847 | [-29.106, -2.934] | True |
| V1_r2_k0 | snapshot_slow_vs_BES_slow | -15.913 | [-26.666, -2.049] | True |
| V1_r2_k0 | snapshot_slow_vs_ECEI_slow | -15.331 | [-25.032, -3.036] | True |
| V2_s1_k0 | TCN_offset_vs_TCN_current | -0.126 | [-0.852, +0.996] | False |
| V2_s1_k0 | TCN_offset_vs_LSTM_B134 | -36.072 | [-46.216, -20.818] | True |
| V2_s1_k0 | TCN_head_vs_TCN_current | -1.620 | [-2.714, +0.044] | False |
| V2_s1_k0 | TCN_head_vs_LSTM_B134 | -37.028 | [-46.959, -22.265] | True |
| V2_s1_k0 | TCN_slow_vs_TCN_current | -1.677 | [-2.974, +0.198] | False |
| V2_s1_k0 | TCN_slow_vs_LSTM_B134 | -37.065 | [-47.014, -22.189] | True |
| V2_s1_k0 | TCN_balanced_vs_TCN_current | +0.233 | [-1.431, +2.728] | False |
| V2_s1_k0 | TCN_balanced_vs_LSTM_B134 | -35.842 | [-46.273, -20.070] | True |
| V2_s1_k0 | snapshot_vs_TCN_current | +63.200 | [+33.943, +102.725] | True |
| V2_s1_k0 | snapshot_vs_LSTM_B134 | +4.463 | [-5.821, +20.897] | False |
| V2_s1_k0 | snapshot_slow_vs_TCN_current | +29.369 | [+7.270, +62.199] | True |
| V2_s1_k0 | snapshot_slow_vs_LSTM_B134 | -17.192 | [-32.183, +4.093] | False |
| V2_s1_k0 | BES_slow_vs_TCN_current | +48.126 | [+21.310, +91.062] | True |
| V2_s1_k0 | BES_slow_vs_LSTM_B134 | -5.186 | [-19.752, +20.074] | False |
| V2_s1_k0 | ECEI_slow_vs_TCN_current | +91.897 | [+50.114, +149.163] | True |
| V2_s1_k0 | ECEI_slow_vs_LSTM_B134 | +22.831 | [+6.714, +49.753] | True |
| V2_s1_k0 | TRAIN_selected_vs_TCN_current | -0.126 | [-0.852, +0.996] | False |
| V2_s1_k0 | TRAIN_selected_vs_LSTM_B134 | -36.072 | [-46.216, -20.818] | True |
| V2_s1_k0 | TCN_slow_vs_TCN_head | -0.059 | [-0.353, +0.287] | False |
| V2_s1_k0 | TCN_balanced_vs_TCN_head | +1.883 | [+0.055, +4.167] | True |
| V2_s1_k0 | snapshot_slow_vs_snapshot | -20.730 | [-30.703, -8.711] | True |
| V2_s1_k0 | snapshot_slow_vs_BES_slow | -12.663 | [-22.562, -0.743] | True |
| V2_s1_k0 | snapshot_slow_vs_ECEI_slow | -32.584 | [-43.510, -17.234] | True |
| V3_q3 | TCN_offset_vs_TCN_current | +0.077 | [-0.059, +0.152] | False |
| V3_q3 | TCN_offset_vs_LSTM_B134 | +61.021 | [-31.559, +90.180] | False |
| V3_q3 | TCN_head_vs_TCN_current | +3.781 | [+1.413, +7.455] | True |
| V3_q3 | TCN_head_vs_LSTM_B134 | +66.980 | [-28.953, +97.968] | False |
| V3_q3 | TCN_slow_vs_TCN_current | -3.267 | [-5.554, +1.040] | False |
| V3_q3 | TCN_slow_vs_LSTM_B134 | +55.641 | [-31.237, +82.501] | False |
| V3_q3 | TCN_balanced_vs_TCN_current | -1.291 | [-2.380, +8.540] | False |
| V3_q3 | TCN_balanced_vs_LSTM_B134 | +58.820 | [-27.919, +86.705] | False |
| V3_q3 | snapshot_vs_TCN_current | +10.894 | [-18.061, +98.066] | False |
| V3_q3 | snapshot_vs_LSTM_B134 | +78.424 | [+23.094, +196.455] | True |
| V3_q3 | snapshot_slow_vs_TCN_current | -2.608 | [-25.485, +95.528] | False |
| V3_q3 | snapshot_slow_vs_LSTM_B134 | +56.701 | [+19.695, +142.180] | True |
| V3_q3 | BES_slow_vs_TCN_current | -45.956 | [-66.684, +99.968] | False |
| V3_q3 | BES_slow_vs_LSTM_B134 | -13.044 | [-41.292, +48.258] | False |
| V3_q3 | ECEI_slow_vs_TCN_current | -7.714 | [-26.248, +124.551] | False |
| V3_q3 | ECEI_slow_vs_LSTM_B134 | +48.486 | [+28.898, +104.813] | True |
| V3_q3 | TRAIN_selected_vs_TCN_current | -3.267 | [-5.554, +1.040] | False |
| V3_q3 | TRAIN_selected_vs_LSTM_B134 | +55.641 | [-31.237, +82.501] | False |
| V3_q3 | TCN_slow_vs_TCN_head | -6.791 | [-11.198, -1.186] | True |
| V3_q3 | TCN_balanced_vs_TCN_head | -4.887 | [-7.107, +3.644] | False |
| V3_q3 | snapshot_slow_vs_snapshot | -12.175 | [-18.956, +2.708] | False |
| V3_q3 | snapshot_slow_vs_BES_slow | +80.208 | [-5.565, +295.130] | False |
| V3_q3 | snapshot_slow_vs_ECEI_slow | +5.533 | [-16.244, +23.396] | False |
| V4a | TCN_offset_vs_TCN_current | +0.253 | [-0.761, +0.872] | False |
| V4a | TCN_offset_vs_LSTM_B134 | -8.732 | [-18.040, +0.009] | False |
| V4a | TCN_head_vs_TCN_current | +2.015 | [-1.334, +5.983] | False |
| V4a | TCN_head_vs_LSTM_B134 | -7.128 | [-13.483, -1.093] | True |
| V4a | TCN_slow_vs_TCN_current | +1.091 | [-2.556, +5.843] | False |
| V4a | TCN_slow_vs_LSTM_B134 | -7.969 | [-13.363, -2.281] | True |
| V4a | TCN_balanced_vs_TCN_current | +1.147 | [-0.867, +3.223] | False |
| V4a | TCN_balanced_vs_LSTM_B134 | -7.918 | [-15.497, -1.029] | True |
| V4a | snapshot_vs_TCN_current | +42.726 | [+24.359, +55.338] | True |
| V4a | snapshot_vs_LSTM_B134 | +29.934 | [+13.911, +34.478] | True |
| V4a | snapshot_slow_vs_TCN_current | +31.607 | [+19.859, +38.303] | True |
| V4a | snapshot_slow_vs_LSTM_B134 | +19.812 | [+7.309, +25.585] | True |
| V4a | BES_slow_vs_TCN_current | +46.965 | [+24.485, +85.725] | True |
| V4a | BES_slow_vs_LSTM_B134 | +33.794 | [+15.363, +58.558] | True |
| V4a | ECEI_slow_vs_TCN_current | +43.711 | [+30.446, +64.246] | True |
| V4a | ECEI_slow_vs_LSTM_B134 | +30.831 | [+25.729, +37.440] | True |
| V4a | TRAIN_selected_vs_TCN_current | +0.000 | [+0.000, +0.000] | False |
| V4a | TRAIN_selected_vs_LSTM_B134 | -8.962 | [-17.411, -0.344] | True |
| V4a | TCN_slow_vs_TCN_head | -0.906 | [-1.410, +0.337] | False |
| V4a | TCN_balanced_vs_TCN_head | -0.850 | [-2.607, +0.624] | False |
| V4a | snapshot_slow_vs_snapshot | -7.790 | [-10.945, -3.615] | True |
| V4a | snapshot_slow_vs_BES_slow | -10.451 | [-25.535, +3.366] | False |
| V4a | snapshot_slow_vs_ECEI_slow | -8.423 | [-17.485, -1.491] | True |

TRAIN-selected choices, horizon-specific results and CPU latency are retained in JSON. No automatic adoption or new backbone training.
