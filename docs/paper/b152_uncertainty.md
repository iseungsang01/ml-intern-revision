# B152 conditional uncertainty

Exploratory reused VAL; no untouched TEST.
Calibration is conditional: backbone and original sensor normalization used outer TRAIN, including calibration groups. No finite-sample coverage guarantee.
Five independent readout initializations share one fixed TCN; not five independently trained backbones or a physical uncertainty decomposition.
Gaussian moment approximation for ensemble; not exact mixture likelihood.
CES reported-F predictive error, not independently measured true-temperature uncertainty.
Mirnov absence or constancy yields NOT RUN; causal association is not proof of a physical cause.

| Design | Model | NLL | 95% coverage | Mean 95% width (eV) |
|---|---|---:|---:|---:|
| V1_r2_k0 | TCN_homoscedastic | 7.2940 [6.8583, 7.9508] | 0.8605 [0.7839, 0.9215] | 675.6017 [675.6017, 675.6017] |
| V1_r2_k0 | variance_BE_calibrated | 7.3456 [6.7836, 8.0981] | 0.8682 [0.7976, 0.9244] | 730.1970 [638.2570, 881.8310] |
| V1_r2_k0 | variance_BEMC_calibrated | 7.3637 [6.7966, 8.1249] | 0.8678 [0.7971, 0.9239] | 728.9029 [637.2388, 880.0598] |
| V1_r2_k0 | ensemble_calibrated | 7.1433 [6.7477, 7.6850] | 0.9011 [0.8488, 0.9425] | 839.4161 [711.0580, 1041.1835] |
| V2_s1_k0 | TCN_homoscedastic | 7.2651 [6.8847, 7.8190] | 0.8854 [0.8268, 0.9272] | 699.6900 [699.6900, 699.6900] |
| V2_s1_k0 | variance_BE_calibrated | 7.2585 [6.8131, 7.9248] | 0.8782 [0.8284, 0.9164] | 719.2770 [630.8246, 835.7057] |
| V2_s1_k0 | variance_BEMC_calibrated | 7.3049 [6.8523, 7.9702] | 0.8779 [0.8283, 0.9163] | 719.6442 [630.9956, 836.1985] |
| V2_s1_k0 | ensemble_calibrated | 7.1842 [6.7607, 7.8302] | 0.8854 [0.8369, 0.9231] | 759.9182 [663.0279, 887.0693] |
| V3_q3 | TCN_homoscedastic | 7.7652 [7.1292, 7.9163] | 0.7872 [0.7437, 0.9397] | 990.4513 [990.4513, 990.4513] |
| V3_q3 | variance_BE_calibrated | 8.1523 [7.2378, 8.3929] | 0.7251 [0.6307, 0.9077] | 917.1235 [844.8792, 1167.1468] |
| V3_q3 | variance_BEMC_calibrated | 9.4260 [7.5682, 12.5460] | 0.7194 [0.6112, 0.9093] | 914.0890 [840.0610, 1190.1143] |
| V3_q3 | ensemble_calibrated | 8.0283 [7.2197, 8.2036] | 0.7679 [0.7028, 0.9072] | 947.1805 [874.4638, 1146.0640] |
| V4a | TCN_homoscedastic | 8.1496 [7.9184, 8.5685] | 0.7505 [0.6881, 0.8038] | 618.5079 [618.5079, 618.5079] |
| V4a | variance_BE_calibrated | 8.0431 [7.6265, 8.2937] | 0.7779 [0.7122, 0.8396] | 672.0481 [649.2193, 699.0301] |
| V4a | variance_BEMC_calibrated | 7.8511 [7.4973, 8.0658] | 0.8005 [0.7393, 0.8551] | 721.2015 [696.1721, 749.0464] |
| V4a | ensemble_calibrated | 7.5693 [7.3667, 7.7345] | 0.8546 [0.7868, 0.8905] | 861.8954 [812.3567, 883.9112] |
