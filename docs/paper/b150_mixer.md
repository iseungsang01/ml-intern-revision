# B150 TSMixer-style zero-CES results

Exploratory zero-CES TSMixer-style adaptation, scratch training128epochs, fixed checkpoints; same original segments

All fixed checkpoints are retained in JSON; final128 shown. No VAL-selected checkpoint.

| Design | Contrast | MSE change % | 95% interval | Excludes zero |
|---|---|---:|---|---|
| V1_r2_k0 | Mixer_e128_vs_LSTM_extended | -22.014 | [-31.249, -8.660] | True |
| V1_r2_k0 | Mixer_e128_vs_TCN_extended | -6.079 | [-20.809, +10.877] | False |
| V1_r2_k0 | Mixer_e128_vs_fast_HGB | -32.210 | [-43.437, -16.403] | True |
| V1_r2_k0 | Mixer_e128_vs_TRAIN_mean | -50.273 | [-59.096, -36.703] | True |
| V1_r2_k0 | Mixer_e128_vs_LSTM_B134 | -38.261 | [-49.805, -18.522] | True |
| V1_r2_k0 | Mixer_e128_vs_B149_neural_continue | -6.872 | [-21.008, +9.278] | False |
| V1_r2_k0 | Mixer_e128_vs_B149_neural_balanced | -7.867 | [-22.043, +8.237] | False |
| V1_r2_k0 | Mixer_e128_vs_B149_neural_current_branch | -6.856 | [-20.996, +9.297] | False |
| V1_r2_k0 | Mixer_e128_vs_B149_neural_slow_branch | -6.460 | [-20.788, +9.761] | False |
| V1_r2_k0 | Mixer_e128_vs_B149_lstm_continue | -19.475 | [-30.593, -5.341] | True |
| V1_r2_k0 | Mixer_e128_vs_B149_lstm_balanced | -19.579 | [-30.777, -5.347] | True |
| V1_r2_k0 | Mixer_e128_vs_Mixer_e16 | -6.059 | [-15.660, +8.233] | False |
| V1_r2_k0 | Mixer_e128_vs_Mixer_e64 | -0.667 | [-8.186, +8.540] | False |
| V2_s1_k0 | Mixer_e128_vs_LSTM_extended | -14.951 | [-25.481, +0.171] | False |
| V2_s1_k0 | Mixer_e128_vs_TCN_extended | -5.896 | [-10.763, -0.059] | True |
| V2_s1_k0 | Mixer_e128_vs_fast_HGB | -36.048 | [-47.613, -22.692] | True |
| V2_s1_k0 | Mixer_e128_vs_TRAIN_mean | -52.428 | [-62.922, -38.648] | True |
| V2_s1_k0 | Mixer_e128_vs_LSTM_B134 | -39.765 | [-48.970, -25.848] | True |
| V2_s1_k0 | Mixer_e128_vs_B149_neural_continue | +1.145 | [-7.110, +8.869] | False |
| V2_s1_k0 | Mixer_e128_vs_B149_neural_balanced | -0.182 | [-8.368, +7.346] | False |
| V2_s1_k0 | Mixer_e128_vs_B149_neural_current_branch | +1.105 | [-7.141, +8.834] | False |
| V2_s1_k0 | Mixer_e128_vs_B149_neural_slow_branch | +1.350 | [-6.979, +9.215] | False |
| V2_s1_k0 | Mixer_e128_vs_B149_lstm_continue | -12.255 | [-21.952, +1.283] | False |
| V2_s1_k0 | Mixer_e128_vs_B149_lstm_balanced | -12.255 | [-21.344, +0.807] | False |
| V2_s1_k0 | Mixer_e128_vs_Mixer_e16 | -4.363 | [-11.807, +2.410] | False |
| V2_s1_k0 | Mixer_e128_vs_Mixer_e64 | +1.254 | [-3.042, +5.352] | False |
| V3_q3 | Mixer_e128_vs_LSTM_extended | +24.060 | [+11.145, +68.195] | True |
| V3_q3 | Mixer_e128_vs_TCN_extended | +3.228 | [-16.923, +99.058] | False |
| V3_q3 | Mixer_e128_vs_fast_HGB | -20.128 | [-41.262, +91.968] | False |
| V3_q3 | Mixer_e128_vs_TRAIN_mean | +46.718 | [-27.580, +164.968] | False |
| V3_q3 | Mixer_e128_vs_LSTM_B134 | +66.091 | [+12.019, +154.638] | True |
| V3_q3 | Mixer_e128_vs_B149_neural_continue | +2.909 | [-13.164, +91.241] | False |
| V3_q3 | Mixer_e128_vs_B149_neural_balanced | +4.260 | [-14.193, +65.108] | False |
| V3_q3 | Mixer_e128_vs_B149_neural_current_branch | +2.905 | [-13.158, +91.371] | False |
| V3_q3 | Mixer_e128_vs_B149_neural_slow_branch | +4.759 | [-12.436, +93.051] | False |
| V3_q3 | Mixer_e128_vs_B149_lstm_continue | +32.356 | [+10.152, +74.069] | True |
| V3_q3 | Mixer_e128_vs_B149_lstm_balanced | +30.210 | [+6.778, +70.751] | True |
| V3_q3 | Mixer_e128_vs_Mixer_e16 | -24.740 | [-40.504, +42.895] | False |
| V3_q3 | Mixer_e128_vs_Mixer_e64 | +2.248 | [-10.388, +7.594] | False |
| V4a | Mixer_e128_vs_LSTM_extended | -14.201 | [-35.980, +1.040] | False |
| V4a | Mixer_e128_vs_TCN_extended | +20.201 | [-7.982, +42.421] | False |
| V4a | Mixer_e128_vs_fast_HGB | -16.080 | [-19.563, -8.899] | True |
| V4a | Mixer_e128_vs_TRAIN_mean | -23.756 | [-52.748, +8.769] | False |
| V4a | Mixer_e128_vs_LSTM_B134 | +9.428 | [-19.994, +34.303] | False |
| V4a | Mixer_e128_vs_B149_neural_continue | +11.242 | [-10.229, +26.858] | False |
| V4a | Mixer_e128_vs_B149_neural_balanced | +12.907 | [-9.891, +30.004] | False |
| V4a | Mixer_e128_vs_B149_neural_current_branch | +11.262 | [-10.210, +26.877] | False |
| V4a | Mixer_e128_vs_B149_neural_slow_branch | +11.886 | [-10.116, +28.187] | False |
| V4a | Mixer_e128_vs_B149_lstm_continue | +2.539 | [-36.266, +33.637] | False |
| V4a | Mixer_e128_vs_B149_lstm_balanced | +2.806 | [-35.710, +33.095] | False |
| V4a | Mixer_e128_vs_Mixer_e16 | +5.799 | [-13.384, +11.727] | False |
| V4a | Mixer_e128_vs_Mixer_e64 | -0.913 | [-8.383, +3.787] | False |
