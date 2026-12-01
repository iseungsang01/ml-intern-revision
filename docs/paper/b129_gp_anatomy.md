# B129 GP-mean anatomy and kernel-by-dt readout

Registration: ces_prediction/experiments/PREREGISTRATION_B129.md. Exploratory: every row read here was read before (B126 selection-VAL, B105 VAL); no TEST constructed or scored. Results are a point estimate, a 95% interval and whether it excludes zero.

Validation designs: Part K V1-V4 NOT RUN (single W2 selection-VAL population); Part A V1_r2_k0, V2_s1_k0, V3_q3, V4a all reported, none primary; the descriptive LSTM table V1_r2_k0 only, V2_s1_k0, V3_q3, V4a NOT RUN (no stored LSTM VAL predictions).

The hindsight grid oracle uses the truth and is a descriptive bound, not an estimator. The mean variants (prior mean = last value, ordinary kriging, each fixed grid point) are deterministic causal descriptive arms on rows already read; none is selected and none is an estimator of record.

## Statements

| statement | design | quantity | point | 95% interval | excludes 0 | status |
|---|---|---|---|---|---|---|
| K1 | W2 selection-VAL (V1-V4 NOT RUN) | CES_TI matern52_vs_matern32, skill((15,25]) - skill((0,15]) | +0.0109 | [+0.0017, +0.0223] | yes | DOES NOT HOLD |
| K2 | W2 selection-VAL (V1-V4 NOT RUN) | CES_VT matern52_vs_matern32, skill(-) - skill((0,15]) | - | - | - | NOT READ |
| K3 | W2 selection-VAL (V1-V4 NOT RUN) | CES_TI matern32_plus_matern52_vs_matern32, skill((15,25]) - skill((0,15]) | -0.0206 | [-0.1151, +0.0576] | no | NULL |
| K4 | W2 selection-VAL (V1-V4 NOT RUN) | CES_VT matern32_plus_matern52_vs_matern32, skill(-) - skill((0,15]) | - | - | - | NOT READ |
| C1 | V1_r2_k0 | rows with \|R_c\| > 30 eV and a < 1 (pull towards the neighbour mean): clustered mean of e_GP * sign(R_c) | +16.9793 | [+6.0597, +26.5729] | yes | HOLDS |
| C1 | V2_s1_k0 | rows with \|R_c\| > 30 eV and a < 1 (pull towards the neighbour mean): clustered mean of e_GP * sign(R_c) | +5.4627 | [-6.6223, +15.6070] | no | NULL |
| C1 | V3_q3 | rows with \|R_c\| > 30 eV and a < 1 (pull towards the neighbour mean): clustered mean of e_GP * sign(R_c) | - | - | - | NOT READ |
| C1 | V4a | rows with \|R_c\| > 30 eV and a < 1 (pull towards the neighbour mean): clustered mean of e_GP * sign(R_c) | - | - | - | NOT READ |
| C1 | count | holds in k of 4 designs | 1 | | | |
| C2 | V1_r2_k0 | rows of C1: clustered mean of (e_TX - e_GP) * sign(R_c) | -6.1179 | [-13.5137, +3.5464] | no | NULL |
| C2 | V2_s1_k0 | rows of C1: clustered mean of (e_TX - e_GP) * sign(R_c) | -4.3350 | [-9.5531, +1.1845] | no | NULL |
| C2 | V3_q3 | rows of C1: clustered mean of (e_TX - e_GP) * sign(R_c) | - | - | - | NOT READ |
| C2 | V4a | rows of C1: clustered mean of (e_TX - e_GP) * sign(R_c) | - | - | - | NOT READ |
| C2 | count | holds in k of the 1 designs where C1 holds (read only where C1 holds) | 0 | | | |
| C3 | V1_r2_k0 | rows with \|S_c\| > 30 eV and b > 0 (slope carried forward): clustered mean of e_GP * sign(S_c) | +62.8712 | [+38.5202, +96.7843] | yes | HOLDS |
| C3 | V2_s1_k0 | rows with \|S_c\| > 30 eV and b > 0 (slope carried forward): clustered mean of e_GP * sign(S_c) | +74.3737 | [+42.0151, +119.4205] | yes | HOLDS |
| C3 | V3_q3 | rows with \|S_c\| > 30 eV and b > 0 (slope carried forward): clustered mean of e_GP * sign(S_c) | - | - | - | NOT READ |
| C3 | V4a | rows with \|S_c\| > 30 eV and b > 0 (slope carried forward): clustered mean of e_GP * sign(S_c) | - | - | - | NOT READ |
| C3 | count | holds in k of 4 designs | 2 | | | |
| C4 | V1_r2_k0 | all D10 rows: (sum SE_oracle - sum SE_TX) / sum SE_GP (= skill TX over GP minus skill oracle over GP) | -0.2592 | [-0.3099, -0.2132] | yes | GRID_BEYOND_TX |
| C4 | V2_s1_k0 | all D10 rows: (sum SE_oracle - sum SE_TX) / sum SE_GP (= skill TX over GP minus skill oracle over GP) | -0.2752 | [-0.3329, -0.2155] | yes | GRID_BEYOND_TX |
| C4 | V3_q3 | all D10 rows: (sum SE_oracle - sum SE_TX) / sum SE_GP (= skill TX over GP minus skill oracle over GP) | -0.3418 | [-0.4016, -0.2187] | yes | GRID_BEYOND_TX |
| C4 | V4a | all D10 rows: (sum SE_oracle - sum SE_TX) / sum SE_GP (= skill TX over GP minus skill oracle over GP) | -0.2789 | [-0.3435, -0.2030] | yes | GRID_BEYOND_TX |
| C4 | count | readings in k of 4 designs | TX_BEYOND_GRID 0, GRID_BEYOND_TX 4, NULL 0 | | | |
| C5 | V1_r2_k0 | all D10 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX | -0.4761 | [-0.6129, -0.3199] | yes | DOES NOT HOLD |
| C5 | V1_r2_k0 | skill of the same variant over TX | -0.8365 | [-0.9641, -0.6925] | yes | HIGHER_MSE_THAN_TX |
| C5 | V2_s1_k0 | all D10 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX | -0.5685 | [-0.7398, -0.3965] | yes | DOES NOT HOLD |
| C5 | V2_s1_k0 | skill of the same variant over TX | -0.8793 | [-1.0409, -0.7323] | yes | HIGHER_MSE_THAN_TX |
| C5 | V3_q3 | all D10 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX | -0.4864 | [-0.5680, -0.2656] | yes | DOES NOT HOLD |
| C5 | V3_q3 | skill of the same variant over TX | -0.7244 | [-0.8166, -0.6243] | yes | HIGHER_MSE_THAN_TX |
| C5 | V4a | all D10 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX | -0.5813 | [-0.6534, -0.4846] | yes | DOES NOT HOLD |
| C5 | V4a | skill of the same variant over TX | -0.9549 | [-1.1977, -0.7813] | yes | HIGHER_MSE_THAN_TX |
| C5 | count | holds in k of 4 designs | 0 | | | |
| C5 | count | over TX, readings in k of 4 designs | LOWER_MSE_THAN_TX 0, HIGHER_MSE_THAN_TX 4, NULL 0 | | | |
| C6 | V1_r2_k0 | all D10 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX | -0.0030 | [-0.0073, +0.0018] | no | NULL |
| C6 | V1_r2_k0 | skill of the same variant over TX | -0.2480 | [-0.3757, -0.1531] | yes | HIGHER_MSE_THAN_TX |
| C6 | V2_s1_k0 | all D10 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX | -0.0026 | [-0.0055, +0.0017] | no | NULL |
| C6 | V2_s1_k0 | skill of the same variant over TX | -0.2013 | [-0.2919, -0.1418] | yes | HIGHER_MSE_THAN_TX |
| C6 | V3_q3 | all D10 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX | -0.0041 | [-0.0094, +0.0090] | no | NULL |
| C6 | V3_q3 | skill of the same variant over TX | -0.1648 | [-0.3555, -0.1346] | yes | HIGHER_MSE_THAN_TX |
| C6 | V4a | all D10 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX | -0.0049 | [-0.0083, +0.0029] | no | NULL |
| C6 | V4a | skill of the same variant over TX | -0.2423 | [-0.3345, -0.1718] | yes | HIGHER_MSE_THAN_TX |
| C6 | count | holds in k of 4 designs | 0 | | | |
| C6 | count | over TX, readings in k of 4 designs | LOWER_MSE_THAN_TX 0, HIGHER_MSE_THAN_TX 4, NULL 0 | | | |
| C5_D300 | V1_r2_k0 | all D300 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX (registered second judged rule, a stale availability rule) | -0.4442 | [-0.6836, -0.2479] | yes | DOES NOT HOLD |
| C5_D300 | V1_r2_k0 | skill of the same variant over TX | -1.5270 | [-1.7899, -1.2259] | yes | HIGHER_MSE_THAN_TX |
| C5_D300 | V2_s1_k0 | all D300 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX (registered second judged rule, a stale availability rule) | -0.2767 | [-0.5089, -0.1404] | yes | DOES NOT HOLD |
| C5_D300 | V2_s1_k0 | skill of the same variant over TX | -1.5510 | [-2.1316, -1.0562] | yes | HIGHER_MSE_THAN_TX |
| C5_D300 | V3_q3 | all D300 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX (registered second judged rule, a stale availability rule) | -0.3793 | [-0.6356, -0.0827] | yes | DOES NOT HOLD |
| C5_D300 | V3_q3 | skill of the same variant over TX | -0.8541 | [-2.3407, -0.4754] | yes | HIGHER_MSE_THAN_TX |
| C5_D300 | V4a | all D300 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX (registered second judged rule, a stale availability rule) | -0.6018 | [-0.6804, -0.5419] | yes | DOES NOT HOLD |
| C5_D300 | V4a | skill of the same variant over TX | -0.7195 | [-1.0356, -0.5163] | yes | HIGHER_MSE_THAN_TX |
| C5_D300 | count | holds in k of 4 designs | 0 | | | |
| C5_D300 | count | over TX, readings in k of 4 designs | LOWER_MSE_THAN_TX 0, HIGHER_MSE_THAN_TX 4, NULL 0 | | | |
| C6_D300 | V1_r2_k0 | all D300 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX (registered second judged rule, a stale availability rule) | -0.0021 | [-0.0264, +0.0169] | no | NULL |
| C6_D300 | V1_r2_k0 | skill of the same variant over TX | -0.7534 | [-1.0873, -0.4566] | yes | HIGHER_MSE_THAN_TX |
| C6_D300 | V2_s1_k0 | all D300 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX (registered second judged rule, a stale availability rule) | +0.0184 | [+0.0028, +0.0378] | yes | HOLDS |
| C6_D300 | V2_s1_k0 | skill of the same variant over TX | -0.9612 | [-1.6594, -0.3686] | yes | HIGHER_MSE_THAN_TX |
| C6_D300 | V3_q3 | all D300 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX (registered second judged rule, a stale availability rule) | +0.0192 | [+0.0020, +0.0457] | yes | HOLDS |
| C6_D300 | V3_q3 | skill of the same variant over TX | -0.3184 | [-1.9055, +0.0432] | no | NULL |
| C6_D300 | V4a | all D300 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX (registered second judged rule, a stale availability rule) | +0.0040 | [-0.0035, +0.0212] | no | NULL |
| C6_D300 | V4a | skill of the same variant over TX | -0.0692 | [-0.2383, +0.0280] | no | NULL |
| C6_D300 | count | holds in k of 4 designs | 2 | | | |
| C6_D300 | count | over TX, readings in k of 4 designs | LOWER_MSE_THAN_TX 0, HIGHER_MSE_THAN_TX 2, NULL 2 | | | |

## Part K: kernel contrasts by dt bin (B126 rows)

Label: exploratory: B126 selection-VAL rows already read

validation designs V1-V4: NOT RUN (single W2 selection-VAL population)

### CES_TI matern52_vs_matern32

| dt bin (ms) | rows | discharges | skill | 95% interval | excludes 0 |
|---|---|---|---|---|---|
| (0,15] | 37680 | 127 | -0.0115 | [-0.0171, -0.0064] | yes |
| (15,25] | 475 | 97 | -0.0006 | [-0.0110, +0.0111] | no |
| (25,35] | 106 | 34 | NOT READ | - | - |
| (35,55] | 101 | 34 | NOT READ | - | - |
| (55,105] | 44 | 26 | NOT READ | - | - |
| (105,inf) | 60 | 29 | NOT READ | - | - |

### CES_TI matern32_plus_matern52_vs_matern32

| dt bin (ms) | rows | discharges | skill | 95% interval | excludes 0 |
|---|---|---|---|---|---|
| (0,15] | 37680 | 127 | -0.0304 | [-0.0452, -0.0151] | yes |
| (15,25] | 475 | 97 | -0.0510 | [-0.1431, +0.0258] | no |
| (25,35] | 106 | 34 | NOT READ | - | - |
| (35,55] | 101 | 34 | NOT READ | - | - |
| (55,105] | 44 | 26 | NOT READ | - | - |
| (105,inf) | 60 | 29 | NOT READ | - | - |

### CES_VT matern52_vs_matern32

| dt bin (ms) | rows | discharges | skill | 95% interval | excludes 0 |
|---|---|---|---|---|---|
| (0,15] | 12115 | 79 | -0.0542 | [-0.1002, -0.0049] | yes |
| (15,25] | 100 | 40 | NOT READ | - | - |
| (25,35] | 4 | 3 | NOT READ | - | - |
| (35,55] | 10 | 6 | NOT READ | - | - |
| (55,105] | 1 | 1 | NOT READ | - | - |
| (105,inf) | 2 | 2 | NOT READ | - | - |

### CES_VT matern32_plus_matern52_vs_matern32

| dt bin (ms) | rows | discharges | skill | 95% interval | excludes 0 |
|---|---|---|---|---|---|
| (0,15] | 12115 | 79 | -0.0930 | [-0.1467, -0.0476] | yes |
| (15,25] | 100 | 40 | NOT READ | - | - |
| (25,35] | 4 | 3 | NOT READ | - | - |
| (35,55] | 10 | 6 | NOT READ | - | - |
| (55,105] | 1 | 1 | NOT READ | - | - |
| (105,inf) | 2 | 2 | NOT READ | - | - |

## Part A: anatomy of the causal-GP mean (stored B105 VAL rows)

Label: exploratory: VAL rows already used for selection; no TEST constructed or scored; oracle uses the truth and is a descriptive bound, not an estimator; the mean variants (prior mean = last value, ordinary kriging, each fixed grid point) are deterministic descriptive arms with the frozen length scale, noise and weights, not selected and not estimators of record

validation designs V1_r2_k0, V2_s1_k0, V3_q3, V4a: all reported, none primary

Cluster unit: interval of record resamples shot clusters (rows.npz clus: consecutive shot numbers differing by at most 3); a discharge (fidx) interval is reported beside it

| design | rule | rows | clusters | MSE H | MSE GP | MSE TX | MSE oracle | skill TX/GP | skill oracle/GP | skill GP/H |
|---|---|---|---|---|---|---|---|---|---|---|
| V1_r2_k0 | D10 | 23214 | 33 | 44408.6 | 30926.3 | 24856.5 | 16839.2 | +0.1963 [+0.1281, +0.2710] | +0.4555 [+0.3879, +0.5317] | +0.3036 [+0.2172, +0.3668] |
| V1_r2_k0 | D50 | 23214 | 33 | 62447.2 | 43540.0 | 30982.3 | 23479.2 | +0.2884 [+0.1845, +0.3854] | +0.4607 [+0.4209, +0.4951] | +0.3028 [+0.2412, +0.3563] |
| V1_r2_k0 | D100 | 23214 | 33 | 77290.5 | 51635.1 | 34537.3 | 36708.9 | +0.3311 [+0.2223, +0.4313] | +0.2891 [+0.2532, +0.3283] | +0.3319 [+0.2291, +0.4158] |
| V1_r2_k0 | D300 | 23214 | 33 | 103986.3 | 72006.6 | 41151.6 | 70793.8 | +0.4285 [+0.3010, +0.5239] | +0.0168 [+0.0131, +0.0217] | +0.3075 [+0.1981, +0.4047] |
| V1_r2_k0 | D650 | 23214 | 33 | 129312.7 | 94358.7 | 49605.9 | 94357.1 | +0.4743 [+0.3308, +0.5669] | +0.0000 [+0.0000, +0.0000] | +0.2703 [+0.1583, +0.3835] |
| V1_r2_k0 | D1000 | 23214 | 33 | 139201.5 | 107905.9 | 51116.7 | 107905.9 | +0.5263 [+0.3490, +0.6369] | +0.0000 [+0.0000, +0.0000] | +0.2248 [+0.1170, +0.3379] |
| V1_r2_k0 | S | 21378 | 27 | 112337.1 | 63200.7 | 41704.7 | 59246.2 | +0.3401 [+0.2195, +0.4485] | +0.0626 [+0.0420, +0.0902] | +0.4374 [+0.0171, +0.6934] |
| V2_s1_k0 | D10 | 19880 | 32 | 51060.8 | 33247.4 | 27749.5 | 18600.6 | +0.1654 [+0.1210, +0.2267] | +0.4405 [+0.3742, +0.5067] | +0.3489 [+0.2663, +0.4152] |
| V2_s1_k0 | D50 | 19880 | 32 | 64902.9 | 45751.3 | 34099.3 | 25457.2 | +0.2547 [+0.1617, +0.3484] | +0.4436 [+0.4180, +0.4746] | +0.2951 [+0.2089, +0.3624] |
| V2_s1_k0 | D100 | 19880 | 32 | 76734.1 | 57581.7 | 37729.0 | 39857.4 | +0.3448 [+0.1978, +0.4673] | +0.3078 [+0.2711, +0.3585] | +0.2496 [+0.1219, +0.3543] |
| V2_s1_k0 | D300 | 19880 | 32 | 109809.4 | 86009.9 | 43047.6 | 84603.7 | +0.4995 [+0.2754, +0.6333] | +0.0163 [+0.0114, +0.0247] | +0.2167 [+0.1219, +0.3386] |
| V2_s1_k0 | D650 | 19880 | 32 | 131403.0 | 107892.2 | 54204.7 | 107890.5 | +0.4976 [+0.2982, +0.6193] | +0.0000 [+0.0000, +0.0000] | +0.1789 [+0.0923, +0.2784] |
| V2_s1_k0 | D1000 | 19880 | 32 | 162872.0 | 138331.5 | 58776.4 | 138331.5 | +0.5751 [+0.3823, +0.6689] | +0.0000 [+0.0000, +0.0000] | +0.1507 [+0.0809, +0.2399] |
| V2_s1_k0 | S | 18270 | 25 | 87214.7 | 76725.8 | 45550.5 | 70966.7 | +0.4063 [+0.2702, +0.5013] | +0.0751 [+0.0476, +0.1127] | +0.1203 [-0.1163, +0.3500] |
| V3_q3 | D10 | 23366 | 7 | 52085.2 | 36072.5 | 31095.2 | 18767.2 | +0.1380 [+0.1112, +0.2672] | +0.4797 [+0.4312, +0.5561] | +0.3074 [+0.1879, +0.3421] |
| V3_q3 | D50 | 23366 | 7 | 70065.8 | 44875.1 | 38336.2 | 24023.4 | +0.1457 [+0.0475, +0.3801] | +0.4647 [+0.4175, +0.5048] | +0.3595 [+0.1124, +0.4100] |
| V3_q3 | D100 | 23366 | 7 | 75049.8 | 52379.7 | 41306.8 | 35025.4 | +0.2114 [+0.0570, +0.5197] | +0.3313 [+0.2892, +0.3477] | +0.3021 [+0.0509, +0.3914] |
| V3_q3 | D300 | 23366 | 7 | 101734.5 | 73768.9 | 54876.5 | 72262.2 | +0.2561 [-0.0423, +0.6792] | +0.0204 [+0.0121, +0.0273] | +0.2749 [+0.0726, +0.3889] |
| V3_q3 | D650 | 23366 | 7 | 110464.2 | 82469.1 | 67261.5 | 82467.3 | +0.1844 [-0.1195, +0.6493] | +0.0000 [+0.0000, +0.0000] | +0.2534 [+0.1418, +0.3663] |
| V3_q3 | D1000 | 23366 | 7 | 124658.3 | 98458.5 | 63473.7 | 98458.5 | +0.3553 [-0.0418, +0.6989] | +0.0000 [+0.0000, +0.0000] | +0.2102 [+0.1031, +0.3775] |
| V3_q3 | S | 22333 | 7 | 93875.6 | 82118.1 | 58478.4 | 77486.4 | +0.2879 [+0.0622, +0.5111] | +0.0564 [+0.0272, +0.0882] | +0.1252 [+0.0218, +0.3547] |
| V4a | D10 | 22645 | 5 | 87127.1 | 56466.5 | 45674.9 | 29928.0 | +0.1911 [+0.1424, +0.2476] | +0.4700 [+0.4357, +0.5229] | +0.3519 [+0.3096, +0.3813] |
| V4a | D50 | 22645 | 5 | 107089.5 | 65894.1 | 54716.9 | 33048.5 | +0.1696 [+0.0889, +0.2333] | +0.4985 [+0.4671, +0.5326] | +0.3847 [+0.3415, +0.4069] |
| V4a | D100 | 22645 | 5 | 115471.5 | 70944.1 | 60029.1 | 44089.3 | +0.1539 [+0.0913, +0.2296] | +0.3785 [+0.3490, +0.4122] | +0.3856 [+0.3477, +0.4076] |
| V4a | D300 | 22645 | 5 | 130361.7 | 81389.6 | 75817.4 | 78855.4 | +0.0685 [-0.0210, +0.2178] | +0.0311 [+0.0243, +0.0393] | +0.3757 [+0.3514, +0.4049] |
| V4a | D650 | 22645 | 5 | 139784.0 | 96267.7 | 82389.6 | 96264.6 | +0.1442 [+0.0158, +0.2840] | +0.0000 [+0.0000, +0.0000] | +0.3113 [+0.2805, +0.3481] |
| V4a | D1000 | 22645 | 5 | 154221.0 | 116895.4 | 79905.2 | 116895.4 | +0.3164 [+0.2616, +0.3777] | +0.0000 [+0.0000, +0.0000] | +0.2420 [+0.2326, +0.2652] |
| V4a | S | 21290 | 5 | 123678.5 | 99073.3 | 78336.6 | 94182.9 | +0.2093 [+0.1543, +0.2499] | +0.0494 [+0.0359, +0.0538] | +0.1989 [+0.0547, +0.3293] |

### Deterministic causal variants of the GP mean (same selected ls, noise and weights; no fit, none selected)

C5/C6 are judged on D10, D300 only; the other rules are listed here without a judgement and a reading on one rule is not carried to another. On D10 and D300 the interval of record is that of C5/C6 in the statements table (rng names {design}|{rule}|C5 and so on); this table shows only the point there, which equals the statement point, and no second interval. The variants keep the frozen ls, noise and weights; a GP whose (ls, noise) is reselected under its own prior mean is not measured.

| design | rule | MSE prior=last value | MSE ordinary kriging | skill prior=last over GP | skill kriging over GP | skill prior=last over TX | skill kriging over TX |
|---|---|---|---|---|---|---|---|
| V1_r2_k0 | D10 | 45650.0 | 31020.5 | -0.4761 (interval of record: C5) | -0.0030 (interval of record: C6) | -0.8365 (interval of record: C5 over TX) | -0.2480 (interval of record: C6 over TX) |
| V1_r2_k0 | D50 | 62484.2 | 43361.8 | -0.4351 [-0.5578, -0.3145] | +0.0041 [-0.0084, +0.0162] | -1.0168 [-1.2857, -0.7995] | -0.3996 [-0.6039, -0.2304] |
| V1_r2_k0 | D100 | 77196.5 | 51780.7 | -0.4950 [-0.7128, -0.2956] | -0.0028 [-0.0195, +0.0131] | -1.2352 [-1.5102, -0.9982] | -0.4993 [-0.7486, -0.2992] |
| V1_r2_k0 | D300 | 103991.5 | 72157.1 | -0.4442 (interval of record: C5_D300) | -0.0021 (interval of record: C6_D300) | -1.5270 (interval of record: C5_D300 over TX) | -0.7534 (interval of record: C6_D300 over TX) |
| V1_r2_k0 | D650 | 129312.7 | 93625.5 | -0.3704 [-0.6142, -0.1877] | +0.0078 [-0.0120, +0.0218] | -1.6068 [-1.9972, -1.1939] | -0.8874 [-1.2727, -0.5064] |
| V1_r2_k0 | D1000 | 139201.5 | 107007.8 | -0.2900 [-0.5115, -0.1341] | +0.0083 [-0.0027, +0.0225] | -1.7232 [-2.2907, -1.1005] | -1.0934 [-1.7289, -0.5382] |
| V1_r2_k0 | S | 112277.2 | 62149.7 | -0.7765 [-2.3067, -0.0170] | +0.0166 [-0.0136, +0.0642] | -1.6922 [-3.8420, -0.4102] | -0.4902 [-0.7948, -0.2289] |
| V2_s1_k0 | D10 | 52150.1 | 33334.1 | -0.5685 (interval of record: C5) | -0.0026 (interval of record: C6) | -0.8793 (interval of record: C5 over TX) | -0.2013 (interval of record: C6 over TX) |
| V2_s1_k0 | D50 | 64978.5 | 45471.8 | -0.4203 [-0.5732, -0.2640] | +0.0061 [-0.0047, +0.0237] | -0.9056 [-1.0432, -0.7603] | -0.3335 [-0.5154, -0.1941] |
| V2_s1_k0 | D100 | 76550.6 | 56708.3 | -0.3294 [-0.5492, -0.1355] | +0.0152 [-0.0016, +0.0345] | -1.0290 [-1.2469, -0.8112] | -0.5030 [-0.8383, -0.2367] |
| V2_s1_k0 | D300 | 109812.4 | 84425.9 | -0.2767 (interval of record: C5_D300) | +0.0184 (interval of record: C6_D300) | -1.5510 (interval of record: C5_D300 over TX) | -0.9612 (interval of record: C6_D300 over TX) |
| V2_s1_k0 | D650 | 131403.0 | 107261.9 | -0.2179 [-0.3829, -0.1016] | +0.0058 [+0.0001, +0.0142] | -1.4242 [-1.9279, -0.9232] | -0.9788 [-1.6098, -0.4136] |
| V2_s1_k0 | D1000 | 162872.0 | 138209.3 | -0.1774 [-0.3173, -0.0867] | +0.0009 [-0.0119, +0.0138] | -1.7710 [-2.3803, -1.0523] | -1.3514 [-2.0177, -0.6081] |
| V2_s1_k0 | S | 87089.4 | 76061.1 | -0.1351 [-0.5476, +0.1049] | +0.0087 [-0.0061, +0.0210] | -0.9119 [-1.3766, -0.5375] | -0.6698 [-0.9872, -0.3671] |
| V3_q3 | D10 | 53619.4 | 36219.4 | -0.4864 (interval of record: C5) | -0.0041 (interval of record: C6) | -0.7244 (interval of record: C5 over TX) | -0.1648 (interval of record: C6 over TX) |
| V3_q3 | D50 | 70629.5 | 44874.3 | -0.5739 [-0.7092, -0.1390] | +0.0000 [-0.0133, +0.0270] | -0.8424 [-0.9938, -0.7854] | -0.1705 [-0.5688, -0.0639] |
| V3_q3 | D100 | 75142.2 | 51559.9 | -0.4346 [-0.6454, -0.0521] | +0.0156 [-0.0019, +0.0408] | -0.8191 [-1.1825, -0.7127] | -0.2482 [-1.0086, -0.0621] |
| V3_q3 | D300 | 101747.1 | 72351.2 | -0.3793 (interval of record: C5_D300) | +0.0192 (interval of record: C6_D300) | -0.8541 (interval of record: C5_D300 over TX) | -0.3184 (interval of record: C6_D300 over TX) |
| V3_q3 | D650 | 110464.2 | 81899.0 | -0.3395 [-0.5812, -0.1647] | +0.0069 [-0.0373, +0.0202] | -0.6423 [-2.3507, -0.2763] | -0.2176 [-1.8734, +0.1013] |
| V3_q3 | D1000 | 124658.3 | 97562.4 | -0.2661 [-0.5972, -0.1150] | +0.0091 [-0.0078, +0.0248] | -0.9639 [-2.8888, -0.4731] | -0.5371 [-2.3000, +0.0321] |
| V3_q3 | S | 93929.3 | 80183.1 | -0.1438 [-0.5526, -0.0232] | +0.0236 [+0.0117, +0.0567] | -0.6062 [-1.2370, -0.3389] | -0.3712 [-1.0017, -0.0310] |
| V4a | D10 | 89289.5 | 56743.7 | -0.5813 (interval of record: C5) | -0.0049 (interval of record: C6) | -0.9549 (interval of record: C5 over TX) | -0.2423 (interval of record: C6 over TX) |
| V4a | D50 | 107629.6 | 66152.0 | -0.6334 [-0.7019, -0.5258] | -0.0039 [-0.0123, +0.0076] | -0.9670 [-1.0823, -0.8508] | -0.2090 [-0.3048, -0.1121] |
| V4a | D100 | 115631.6 | 70905.9 | -0.6299 [-0.6902, -0.5351] | +0.0005 [-0.0086, +0.0243] | -0.9263 [-1.0941, -0.7637] | -0.1812 [-0.2667, -0.1011] |
| V4a | D300 | 130369.1 | 81066.3 | -0.6018 (interval of record: C5_D300) | +0.0040 (interval of record: C6_D300) | -0.7195 (interval of record: C5_D300 over TX) | -0.0692 (interval of record: C6_D300 over TX) |
| V4a | D650 | 139784.0 | 95046.9 | -0.4520 [-0.5340, -0.3899] | +0.0127 [+0.0001, +0.0504] | -0.6966 [-1.1128, -0.4326] | -0.1536 [-0.3925, -0.0036] |
| V4a | D1000 | 154221.0 | 115461.7 | -0.3193 [-0.3616, -0.3047] | +0.0123 [-0.0003, +0.0520] | -0.9300 [-1.1088, -0.8051] | -0.4450 [-0.5691, -0.3351] |
| V4a | S | 123695.5 | 98882.7 | -0.2485 [-0.4916, -0.0579] | +0.0019 [-0.0341, +0.0469] | -0.5790 [-0.8707, -0.4092] | -0.2623 [-0.3128, -0.2115] |

### V1_r2_k0 D10 every fixed grid point (all 20 reported; no point is selected)

The lowest of the 20 MSE values is a pick after the fact; with 20 intervals one may exclude zero by chance.

| ls (s) | noise | MSE | skill over GP | skill over TX |
|---|---|---|---|---|
| 0.005 | 0.0001 | 36963.6 | -0.1952 [-0.3189, -0.0945] | -0.4871 [-0.7662, -0.2785] |
| 0.005 | 0.001 | 36965.8 | -0.1953 [-0.3165, -0.0947] | -0.4872 [-0.7673, -0.2780] |
| 0.005 | 0.01 | 36987.3 | -0.1960 [-0.3162, -0.0966] | -0.4880 [-0.7652, -0.2798] |
| 0.005 | 0.1 | 37189.5 | -0.2025 [-0.3269, -0.0988] | -0.4962 [-0.7847, -0.2795] |
| 0.01 | 0.0001 | 35010.3 | -0.1321 [-0.1814, -0.0845] | -0.4085 [-0.5640, -0.2919] |
| 0.01 | 0.001 | 35001.2 | -0.1318 [-0.1827, -0.0833] | -0.4081 [-0.5633, -0.2920] |
| 0.01 | 0.01 | 34914.5 | -0.1290 [-0.1777, -0.0812] | -0.4046 [-0.5612, -0.2869] |
| 0.01 | 0.1 | 34347.0 | -0.1106 [-0.1586, -0.0657] | -0.3818 [-0.5404, -0.2608] |
| 0.02 | 0.0001 | 48196.3 | -0.5584 [-0.7068, -0.4104] | -0.9390 [-1.1600, -0.7474] |
| 0.02 | 0.001 | 47964.0 | -0.5509 [-0.7015, -0.4080] | -0.9296 [-1.1469, -0.7394] |
| 0.02 | 0.01 | 45948.6 | -0.4857 [-0.6246, -0.3516] | -0.8486 [-1.0491, -0.6732] |
| 0.02 | 0.1 | 37595.1 | -0.2156 [-0.3031, -0.1295] | -0.5125 [-0.6475, -0.3967] |
| 0.04 | 0.0001 | 78108.7 | -1.5256 [-1.8343, -1.1987] | -2.1424 [-2.5277, -1.7573] |
| 0.04 | 0.001 | 75004.4 | -1.4253 [-1.7221, -1.1167] | -2.0175 [-2.3765, -1.6514] |
| 0.04 | 0.01 | 59120.4 | -0.9117 [-1.1264, -0.6862] | -1.3785 [-1.6288, -1.1152] |
| 0.04 | 0.1 | 38044.2 | -0.2302 [-0.3262, -0.1259] | -0.5306 [-0.6449, -0.4224] |
| 0.08 | 0.0001 | 113431.6 | -2.6678 [-3.2090, -2.0918] | -3.5635 [-4.0659, -2.9457] |
| 0.08 | 0.001 | 91092.8 | -1.9455 [-2.3700, -1.4929] | -2.6648 [-3.0421, -2.2227] |
| 0.08 | 0.01 | 54871.1 | -0.7743 [-0.9921, -0.5468] | -1.2075 [-1.3719, -0.9988] |
| 0.08 | 0.1 | 36017.4 | -0.1646 [-0.2501, -0.0704] | -0.4490 [-0.5281, -0.3648] |

### V2_s1_k0 D10 every fixed grid point (all 20 reported; no point is selected)

The lowest of the 20 MSE values is a pick after the fact; with 20 intervals one may exclude zero by chance.

| ls (s) | noise | MSE | skill over GP | skill over TX |
|---|---|---|---|---|
| 0.005 | 0.0001 | 39703.4 | -0.1942 [-0.3796, -0.0543] | -0.4308 [-0.7379, -0.2202] |
| 0.005 | 0.001 | 39705.3 | -0.1942 [-0.3801, -0.0533] | -0.4308 [-0.7478, -0.2245] |
| 0.005 | 0.01 | 39724.5 | -0.1948 [-0.3836, -0.0535] | -0.4315 [-0.7439, -0.2239] |
| 0.005 | 0.1 | 39905.5 | -0.2003 [-0.3908, -0.0554] | -0.4381 [-0.7582, -0.2286] |
| 0.01 | 0.0001 | 38878.4 | -0.1694 [-0.2463, -0.0937] | -0.4010 [-0.5532, -0.2866] |
| 0.01 | 0.001 | 38867.1 | -0.1690 [-0.2450, -0.0938] | -0.4006 [-0.5523, -0.2877] |
| 0.01 | 0.01 | 38758.7 | -0.1658 [-0.2432, -0.0892] | -0.3967 [-0.5512, -0.2837] |
| 0.01 | 0.1 | 38007.7 | -0.1432 [-0.2243, -0.0679] | -0.3697 [-0.5352, -0.2528] |
| 0.02 | 0.0001 | 54732.2 | -0.6462 [-0.8358, -0.4707] | -0.9724 [-1.1928, -0.7837] |
| 0.02 | 0.001 | 54484.2 | -0.6387 [-0.8232, -0.4642] | -0.9634 [-1.1823, -0.7746] |
| 0.02 | 0.01 | 52318.2 | -0.5736 [-0.7495, -0.4070] | -0.8854 [-1.0893, -0.7098] |
| 0.02 | 0.1 | 42964.8 | -0.2923 [-0.4119, -0.1802] | -0.5483 [-0.6877, -0.4269] |
| 0.04 | 0.0001 | 89969.6 | -1.7061 [-2.1011, -1.3156] | -2.2422 [-2.6933, -1.8441] |
| 0.04 | 0.001 | 86668.6 | -1.6068 [-1.9862, -1.2267] | -2.1232 [-2.5447, -1.7423] |
| 0.04 | 0.01 | 69271.6 | -1.0835 [-1.3743, -0.7965] | -1.4963 [-1.8003, -1.2160] |
| 0.04 | 0.1 | 44331.3 | -0.3334 [-0.4735, -0.2015] | -0.5976 [-0.7359, -0.4740] |
| 0.08 | 0.0001 | 131756.8 | -2.9629 [-3.6170, -2.3144] | -3.7481 [-4.4582, -3.1088] |
| 0.08 | 0.001 | 107546.6 | -2.2347 [-2.7505, -1.7113] | -2.8756 [-3.4028, -2.3770] |
| 0.08 | 0.01 | 65115.1 | -0.9585 [-1.2162, -0.6748] | -1.3465 [-1.5896, -1.1027] |
| 0.08 | 0.1 | 41395.7 | -0.2451 [-0.3510, -0.1366] | -0.4918 [-0.5904, -0.3973] |

### V3_q3 D10 every fixed grid point (all 20 reported; no point is selected)

The lowest of the 20 MSE values is a pick after the fact; with 20 intervals one may exclude zero by chance.

| ls (s) | noise | MSE | skill over GP | skill over TX |
|---|---|---|---|---|
| 0.005 | 0.0001 | 38645.9 | -0.0713 [-0.4618, +0.0202] | -0.2428 [-1.0087, -0.1031] |
| 0.005 | 0.001 | 38647.2 | -0.0714 [-0.4701, +0.0198] | -0.2429 [-0.9927, -0.1034] |
| 0.005 | 0.01 | 38660.5 | -0.0717 [-0.4633, +0.0200] | -0.2433 [-0.9945, -0.1035] |
| 0.005 | 0.1 | 38787.5 | -0.0753 [-0.4849, +0.0190] | -0.2474 [-1.0286, -0.1046] |
| 0.01 | 0.0001 | 39338.7 | -0.0905 [-0.2326, -0.0523] | -0.2651 [-0.6698, -0.2003] |
| 0.01 | 0.001 | 39325.0 | -0.0902 [-0.2271, -0.0516] | -0.2647 [-0.6814, -0.1997] |
| 0.01 | 0.01 | 39192.8 | -0.0865 [-0.2305, -0.0486] | -0.2604 [-0.6691, -0.1957] |
| 0.01 | 0.1 | 38247.9 | -0.0603 [-0.2292, -0.0281] | -0.2300 [-0.6746, -0.1607] |
| 0.02 | 0.0001 | 56690.1 | -0.5716 [-0.6965, -0.3380] | -0.8231 [-1.0720, -0.6158] |
| 0.02 | 0.001 | 56415.2 | -0.5639 [-0.6851, -0.3341] | -0.8143 [-1.0571, -0.6093] |
| 0.02 | 0.01 | 54025.0 | -0.4977 [-0.6089, -0.2972] | -0.7374 [-0.9723, -0.5635] |
| 0.02 | 0.1 | 43923.1 | -0.2176 [-0.2735, -0.1323] | -0.4125 [-0.6684, -0.3322] |
| 0.04 | 0.0001 | 92967.4 | -1.5772 [-1.8467, -1.0173] | -1.9898 [-2.2972, -1.5856] |
| 0.04 | 0.001 | 89328.9 | -1.4764 [-1.7229, -0.9527] | -1.8728 [-2.1621, -1.5005] |
| 0.04 | 0.01 | 70575.2 | -0.9565 [-1.1132, -0.6099] | -1.2697 [-1.4779, -1.0520] |
| 0.04 | 0.1 | 44941.7 | -0.2459 [-0.2934, -0.1374] | -0.4453 [-0.6110, -0.3966] |
| 0.08 | 0.0001 | 136470.6 | -2.7832 [-3.0582, -2.0215] | -3.3888 [-3.7188, -3.0221] |
| 0.08 | 0.001 | 109972.0 | -2.0486 [-2.2583, -1.4864] | -2.5366 [-2.7801, -2.3121] |
| 0.08 | 0.01 | 65495.1 | -0.8156 [-0.9045, -0.5268] | -1.1063 [-1.2133, -1.0370] |
| 0.08 | 0.1 | 41831.3 | -0.1596 [-0.1883, -0.0540] | -0.3453 [-0.4480, -0.3273] |

### V4a D10 every fixed grid point (all 20 reported; no point is selected)

The lowest of the 20 MSE values is a pick after the fact; with 20 intervals one may exclude zero by chance.

| ls (s) | noise | MSE | skill over GP | skill over TX |
|---|---|---|---|---|
| 0.005 | 0.0001 | 58083.6 | -0.0286 [-0.0767, +0.0209] | -0.2717 [-0.4111, -0.1464] |
| 0.005 | 0.001 | 58084.3 | -0.0287 [-0.0767, +0.0209] | -0.2717 [-0.4111, -0.1443] |
| 0.005 | 0.01 | 58091.8 | -0.0288 [-0.0770, +0.0208] | -0.2719 [-0.4114, -0.1466] |
| 0.005 | 0.1 | 58169.4 | -0.0302 [-0.0793, +0.0203] | -0.2736 [-0.4139, -0.1478] |
| 0.01 | 0.0001 | 63949.8 | -0.1325 [-0.2033, -0.0718] | -0.4001 [-0.5960, -0.2521] |
| 0.01 | 0.001 | 63916.4 | -0.1319 [-0.2026, -0.0713] | -0.3994 [-0.5950, -0.2516] |
| 0.01 | 0.01 | 63594.1 | -0.1262 [-0.1953, -0.0670] | -0.3923 [-0.5853, -0.2465] |
| 0.01 | 0.1 | 61216.5 | -0.0841 [-0.1417, -0.0347] | -0.3403 [-0.5143, -0.2088] |
| 0.02 | 0.0001 | 101206.8 | -0.7923 [-1.0160, -0.5585] | -1.2158 [-1.6795, -0.8635] |
| 0.02 | 0.001 | 100614.0 | -0.7818 [-1.0026, -0.5510] | -1.2028 [-1.6618, -0.8541] |
| 0.02 | 0.01 | 95473.6 | -0.6908 [-0.8869, -0.4893] | -1.0903 [-1.5080, -0.7606] |
| 0.02 | 0.1 | 73998.9 | -0.3105 [-0.4107, -0.2070] | -0.6201 [-0.8750, -0.4328] |
| 0.04 | 0.0001 | 170760.4 | -2.0241 [-2.4499, -1.5879] | -2.7386 [-3.5854, -2.0998] |
| 0.04 | 0.001 | 163141.1 | -1.8892 [-2.2802, -1.4997] | -2.5718 [-3.3599, -1.9551] |
| 0.04 | 0.01 | 124580.0 | -1.2063 [-1.4352, -0.9715] | -1.7275 [-2.2368, -1.3415] |
| 0.04 | 0.1 | 74437.5 | -0.3183 [-0.3900, -0.2481] | -0.6297 [-0.8437, -0.4781] |
| 0.08 | 0.0001 | 243062.0 | -3.3045 [-3.7619, -2.9232] | -4.3216 [-5.3293, -3.6115] |
| 0.08 | 0.001 | 190800.0 | -2.3790 [-2.6460, -2.1648] | -3.1774 [-3.8461, -2.7041] |
| 0.08 | 0.01 | 108660.5 | -0.9243 [-1.0074, -0.8587] | -1.3790 [-1.6550, -1.1873] |
| 0.08 | 0.1 | 67493.9 | -0.1953 [-0.2402, -0.1711] | -0.4777 [-0.6275, -0.3785] |

### V1_r2_k0 D10 strata by age_ms

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (0,15] | 22791 | 33 | 0.982 | 0.876 | 0.930 | 27598.1 | 21846.1 | 15034.1 | +0.4 | -0.1 | +0.2084 [+0.1375, +0.2804] |
| (15,25] | 266 | 25 | 0.011 | 0.064 | 0.057 | 173743.0 | 143724.5 | 92818.3 | +111.5 | -1.1 | +0.1728 [+0.0130, +0.4118] |
| (25,35] | 57 | 9 | 0.002 | 0.023 | -0.001 | 284207.1 | 285913.6 | 164450.8 | +8.6 | -52.6 | NOT READ |
| (35,55] | 55 | 12 | 0.002 | 0.009 | 0.005 | 114636.2 | 101933.4 | 59388.9 | +39.4 | -32.0 | NOT READ |
| (55,105] | 15 | 6 | 0.001 | 0.012 | 0.007 | 593409.8 | 525908.8 | 102822.3 | -34.5 | -85.9 | NOT READ |
| (105,305] | 30 | 8 | 0.001 | 0.016 | 0.002 | 377135.0 | 370061.1 | 313090.1 | -39.2 | -15.2 | NOT READ |
| (305,655] | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| (655,1005] | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| (1005,inf) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V1_r2_k0 D10 strata by sumw

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (-inf,0.25] | 13237 | 31 | 0.570 | 0.582 | 0.424 | 31539.6 | 27031.5 | 19777.9 | +4.6 | -0.1 | +0.1429 [+0.0899, +0.2177] |
| (0.25,0.5] | 5175 | 30 | 0.223 | 0.202 | 0.245 | 27968.6 | 21292.1 | 12024.9 | +2.6 | +3.7 | +0.2387 [+0.1310, +0.3407] |
| (0.5,0.75] | 2935 | 30 | 0.126 | 0.131 | 0.208 | 31962.0 | 21968.9 | 13057.2 | -3.9 | -2.9 | +0.3127 [+0.1856, +0.4275] |
| (0.75,0.9] | 1576 | 29 | 0.068 | 0.068 | 0.065 | 30971.1 | 25165.0 | 14267.7 | -11.3 | -9.3 | +0.1875 [-0.0195, +0.3248] |
| (0.9,1] | 291 | 13 | 0.013 | 0.018 | 0.058 | 44937.8 | 16760.5 | 20856.8 | -18.8 | -15.2 | NOT READ |
| (1,inf) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| undefined (constant) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V1_r2_k0 D10 strata by abs_R_c

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 4959 | 31 | 0.214 | 0.052 | 0.046 | 7523.5 | 6227.0 | 4852.8 | -5.5 | +0.3 | +0.1723 [+0.0915, +0.2586] |
| (10,30] | 6683 | 32 | 0.288 | 0.151 | 0.085 | 16212.7 | 14411.0 | 11918.9 | -10.8 | -3.8 | +0.1111 [+0.0484, +0.2047] |
| (30,100] | 8053 | 31 | 0.347 | 0.256 | 0.270 | 22781.8 | 18054.2 | 13220.7 | -4.8 | +3.0 | +0.2075 [+0.0999, +0.2995] |
| (100,inf) | 3519 | 31 | 0.152 | 0.542 | 0.599 | 110486.8 | 86512.8 | 51355.9 | +50.2 | -2.9 | +0.2170 [+0.1443, +0.3087] |

### V1_r2_k0 D10 strata by abs_S_c

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 20130 | 32 | 0.867 | 0.673 | 0.519 | 24010.3 | 20379.2 | 15000.2 | -0.2 | +0.7 | +0.1512 [+0.0909, +0.2262] |
| (10,30] | 2187 | 31 | 0.094 | 0.134 | 0.197 | 44081.6 | 31406.5 | 18290.3 | +6.8 | +0.5 | +0.2875 [+0.1817, +0.3795] |
| (30,100] | 758 | 26 | 0.033 | 0.103 | 0.182 | 97972.4 | 64176.3 | 41649.3 | +17.4 | -14.6 | +0.3450 [+0.1633, +0.5182] |
| (100,inf) | 139 | 21 | 0.006 | 0.089 | 0.103 | 459897.3 | 355784.3 | 125047.8 | +103.7 | -92.4 | NOT READ |

### V1_r2_k0 D10 strata by ls

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ls=0.005 s | 13132 | 31 | 0.566 | 0.538 | 0.404 | 29421.6 | 25090.0 | 18299.0 | +4.2 | +0.5 | +0.1472 [+0.1007, +0.2132] |
| ls=0.01 s | 5222 | 30 | 0.225 | 0.211 | 0.264 | 29013.9 | 21899.0 | 13766.8 | +3.1 | +2.8 | +0.2452 [+0.1199, +0.3623] |
| ls=0.02 s | 2977 | 30 | 0.128 | 0.177 | 0.235 | 42667.7 | 31544.5 | 19005.4 | -3.5 | -4.0 | +0.2607 [+0.1486, +0.3785] |
| ls=0.04 s | 1297 | 28 | 0.056 | 0.042 | 0.032 | 23500.9 | 19988.2 | 7781.5 | -10.2 | -8.5 | +0.1495 [-0.0377, +0.3283] |
| ls=0.08 s | 586 | 20 | 0.025 | 0.031 | 0.065 | 38473.1 | 22777.9 | 20549.9 | -14.4 | -13.9 | +0.4080 [+0.0317, +0.6764] |
| not gp | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V1_r2_k0 D10 strata by noise

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| noise=0.0001 | 5112 | 30 | 0.220 | 0.255 | 0.282 | 35804.8 | 28027.1 | 18124.6 | -0.9 | -0.5 | +0.2172 [+0.1390, +0.3050] |
| noise=0.001 | 406 | 25 | 0.017 | 0.018 | 0.007 | 31518.8 | 28960.4 | 16666.9 | -3.6 | -12.1 | +0.0812 [-0.0678, +0.3712] |
| noise=0.01 | 3719 | 30 | 0.160 | 0.196 | 0.180 | 37932.5 | 31118.6 | 19050.1 | +2.2 | -3.4 | +0.1796 [+0.0368, +0.3199] |
| noise=0.1 | 13977 | 33 | 0.602 | 0.531 | 0.531 | 27260.6 | 21911.4 | 15785.9 | +2.7 | +0.8 | +0.1962 [+0.1339, +0.2692] |
| not gp | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V2_s1_k0 D10 strata by age_ms

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (0,15] | 19324 | 32 | 0.972 | 0.833 | 0.875 | 28489.7 | 23538.8 | 15818.4 | +0.2 | -0.9 | +0.1738 [+0.1329, +0.2274] |
| (15,25] | 383 | 25 | 0.019 | 0.068 | 0.074 | 116663.2 | 95444.5 | 63843.6 | +91.9 | +25.4 | +0.1819 [+0.1060, +0.3164] |
| (25,35] | 79 | 15 | 0.004 | 0.022 | -0.006 | 186089.9 | 193744.9 | 87786.2 | +117.8 | +26.7 | NOT READ |
| (35,55] | 54 | 15 | 0.003 | 0.045 | 0.035 | 550436.0 | 480493.9 | 329974.2 | +37.4 | -27.8 | NOT READ |
| (55,105] | 24 | 11 | 0.001 | 0.020 | 0.023 | 541003.9 | 436272.8 | 360700.3 | +82.5 | +25.9 | NOT READ |
| (105,305] | 14 | 7 | 0.001 | 0.012 | 0.002 | 581959.2 | 570006.7 | 432749.9 | -70.2 | -6.7 | NOT READ |
| (305,655] | 2 | 2 | 0.000 | 0.000 | -0.003 | 93226.6 | 269022.1 | 92073.5 | +302.2 | +503.8 | NOT READ |
| (655,1005] | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| (1005,inf) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V2_s1_k0 D10 strata by sumw

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (-inf,0.25] | 13262 | 31 | 0.667 | 0.705 | 0.569 | 35156.7 | 30466.9 | 21332.9 | +3.6 | -1.5 | +0.1334 [+0.0900, +0.1972] |
| (0.25,0.5] | 3685 | 30 | 0.185 | 0.129 | 0.176 | 23201.3 | 17979.7 | 10703.8 | +1.7 | +3.5 | +0.2251 [+0.1613, +0.2949] |
| (0.5,0.75] | 1657 | 30 | 0.083 | 0.101 | 0.116 | 40441.4 | 32808.5 | 18465.3 | +1.9 | +1.3 | +0.1887 [+0.0630, +0.3975] |
| (0.75,0.9] | 1029 | 25 | 0.052 | 0.052 | 0.110 | 33507.9 | 21807.8 | 11752.9 | +1.4 | -0.7 | +0.3492 [+0.0726, +0.5255] |
| (0.9,1] | 247 | 11 | 0.012 | 0.012 | 0.029 | 31267.0 | 18419.7 | 19146.0 | -25.4 | -1.4 | NOT READ |
| (1,inf) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| undefined (constant) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V2_s1_k0 D10 strata by abs_R_c

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 4324 | 32 | 0.218 | 0.048 | 0.038 | 7362.9 | 6396.7 | 4910.5 | -5.7 | +0.2 | +0.1312 [+0.0881, +0.1756] |
| (10,30] | 5662 | 31 | 0.285 | 0.108 | 0.069 | 12599.5 | 11272.9 | 8658.4 | -9.5 | -2.6 | +0.1053 [+0.0639, +0.1486] |
| (30,100] | 6294 | 31 | 0.317 | 0.242 | 0.177 | 25387.2 | 22315.7 | 15681.1 | -8.1 | -1.9 | +0.1210 [+0.0890, +0.1630] |
| (100,inf) | 3600 | 30 | 0.181 | 0.602 | 0.716 | 110554.5 | 88810.7 | 55785.0 | +50.5 | +5.4 | +0.1967 [+0.1257, +0.3024] |

### V2_s1_k0 D10 strata by abs_S_c

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 17784 | 32 | 0.895 | 0.747 | 0.556 | 27755.5 | 24338.2 | 17352.7 | -1.4 | -2.0 | +0.1231 [+0.0823, +0.1809] |
| (10,30] | 1414 | 30 | 0.071 | 0.130 | 0.177 | 60992.3 | 47306.1 | 25724.5 | +25.2 | +14.0 | +0.2244 [+0.1465, +0.3452] |
| (30,100] | 584 | 28 | 0.029 | 0.076 | 0.116 | 85637.1 | 64014.0 | 28326.2 | +41.3 | +4.3 | +0.2525 [+0.0796, +0.3881] |
| (100,inf) | 98 | 15 | 0.005 | 0.047 | 0.151 | 317351.8 | 148509.9 | 84306.7 | +179.0 | +68.9 | NOT READ |

### V2_s1_k0 D10 strata by ls

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ls=0.005 s | 13138 | 31 | 0.661 | 0.650 | 0.533 | 32713.7 | 28278.8 | 20201.2 | +2.4 | -2.2 | +0.1356 [+0.0927, +0.2009] |
| ls=0.01 s | 3741 | 31 | 0.188 | 0.150 | 0.177 | 26436.8 | 21263.0 | 11464.5 | +4.0 | +4.1 | +0.1957 [+0.1319, +0.2702] |
| ls=0.02 s | 1696 | 30 | 0.085 | 0.118 | 0.150 | 45800.0 | 36164.7 | 21590.3 | +5.3 | +5.1 | +0.2104 [+0.1156, +0.3419] |
| ls=0.04 s | 846 | 24 | 0.043 | 0.062 | 0.097 | 48433.0 | 35942.9 | 22837.7 | +4.7 | +7.1 | +0.2579 [-0.0725, +0.5144] |
| ls=0.08 s | 459 | 18 | 0.023 | 0.021 | 0.044 | 29662.0 | 19271.5 | 12091.4 | -15.0 | -16.1 | NOT READ |
| not gp | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V2_s1_k0 D10 strata by noise

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| noise=0.0001 | 4180 | 30 | 0.210 | 0.190 | 0.181 | 30085.9 | 25356.7 | 14961.8 | +2.2 | +3.7 | +0.1572 [+0.0533, +0.2567] |
| noise=0.001 | 349 | 28 | 0.018 | 0.035 | 0.054 | 66747.5 | 49914.6 | 35731.3 | -3.0 | -3.3 | +0.2522 [-0.0289, +0.5472] |
| noise=0.01 | 3090 | 31 | 0.155 | 0.139 | 0.144 | 29837.2 | 24747.6 | 13688.5 | +1.7 | -1.1 | +0.1706 [+0.1025, +0.2534] |
| noise=0.1 | 12261 | 32 | 0.617 | 0.635 | 0.621 | 34231.1 | 28690.9 | 20591.5 | +3.2 | -1.4 | +0.1618 [+0.1128, +0.2336] |
| not gp | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V3_q3 D10 strata by age_ms

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (0,15] | 22625 | 7 | 0.968 | 0.792 | 0.911 | 29499.5 | 24819.0 | 14943.1 | -0.6 | +5.8 | NOT READ |
| (15,25] | 452 | 7 | 0.019 | 0.084 | 0.050 | 156031.4 | 143143.5 | 79632.6 | +97.4 | +35.7 | NOT READ |
| (25,35] | 118 | 6 | 0.005 | 0.045 | -0.004 | 320930.4 | 325266.3 | 222167.7 | +29.1 | -40.6 | NOT READ |
| (35,55] | 117 | 4 | 0.005 | 0.039 | -0.013 | 281574.4 | 294324.4 | 142771.1 | +71.3 | -84.8 | NOT READ |
| (55,105] | 34 | 4 | 0.001 | 0.023 | 0.040 | 563363.6 | 427797.0 | 254624.0 | +313.7 | +93.9 | NOT READ |
| (105,305] | 18 | 3 | 0.001 | 0.017 | 0.016 | 819136.7 | 718136.9 | 702685.5 | -25.7 | -234.2 | NOT READ |
| (305,655] | 2 | 1 | 0.000 | 0.000 | 0.001 | 103015.2 | 24296.9 | 102567.6 | +320.9 | +90.7 | NOT READ |
| (655,1005] | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| (1005,inf) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V3_q3 D10 strata by sumw

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (-inf,0.25] | 16109 | 7 | 0.689 | 0.668 | 0.388 | 34966.9 | 32163.0 | 20283.8 | +2.1 | +2.9 | NOT READ |
| (0.25,0.5] | 4216 | 7 | 0.180 | 0.172 | 0.265 | 34380.6 | 27081.1 | 15488.0 | +3.4 | +13.0 | NOT READ |
| (0.5,0.75] | 1674 | 6 | 0.072 | 0.083 | 0.182 | 42042.2 | 29403.2 | 15036.0 | +7.2 | +17.6 | NOT READ |
| (0.75,0.9] | 1115 | 7 | 0.048 | 0.067 | 0.132 | 50645.0 | 36891.9 | 17761.2 | -1.3 | -0.6 | NOT READ |
| (0.9,1] | 252 | 6 | 0.011 | 0.009 | 0.033 | 30924.4 | 15579.7 | 5909.9 | -20.3 | +3.1 | NOT READ |
| (1,inf) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| undefined (constant) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V3_q3 D10 strata by abs_R_c

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 3928 | 7 | 0.168 | 0.069 | 0.050 | 14723.3 | 13238.4 | 10465.5 | -5.9 | +2.9 | NOT READ |
| (10,30] | 5691 | 7 | 0.244 | 0.097 | 0.065 | 14415.7 | 13081.4 | 9094.2 | -5.9 | +4.2 | NOT READ |
| (30,100] | 8421 | 7 | 0.360 | 0.254 | 0.203 | 25401.2 | 22596.1 | 15066.6 | -8.1 | +3.3 | NOT READ |
| (100,inf) | 5326 | 7 | 0.228 | 0.580 | 0.681 | 91831.5 | 76950.9 | 41076.7 | +33.6 | +13.0 | NOT READ |

### V3_q3 D10 strata by abs_S_c

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 20749 | 7 | 0.888 | 0.728 | 0.433 | 29554.1 | 27129.0 | 17401.9 | -0.7 | +3.8 | NOT READ |
| (10,30] | 1847 | 7 | 0.079 | 0.114 | 0.175 | 52190.8 | 41143.9 | 22628.3 | +1.0 | +3.5 | NOT READ |
| (30,100] | 659 | 7 | 0.028 | 0.089 | 0.200 | 114302.7 | 78980.7 | 38106.3 | +50.5 | +33.1 | NOT READ |
| (100,inf) | 111 | 5 | 0.005 | 0.069 | 0.192 | 521894.1 | 320980.6 | 94908.7 | +304.9 | +219.5 | NOT READ |

### V3_q3 D10 strata by ls

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ls=0.005 s | 15905 | 7 | 0.681 | 0.581 | 0.330 | 30801.3 | 28390.6 | 17632.2 | +1.2 | +3.8 | NOT READ |
| ls=0.01 s | 4339 | 7 | 0.186 | 0.222 | 0.254 | 43122.0 | 36327.1 | 21720.1 | +3.8 | +9.2 | NOT READ |
| ls=0.02 s | 1733 | 6 | 0.074 | 0.106 | 0.218 | 51506.5 | 36897.4 | 23427.6 | +8.8 | +15.5 | NOT READ |
| ls=0.04 s | 857 | 7 | 0.037 | 0.053 | 0.105 | 52459.6 | 38227.9 | 18090.1 | +4.4 | +7.9 | NOT READ |
| ls=0.08 s | 532 | 6 | 0.023 | 0.038 | 0.094 | 59496.3 | 38889.3 | 14524.1 | -2.2 | -4.8 | NOT READ |
| not gp | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V3_q3 D10 strata by noise

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| noise=0.0001 | 4567 | 7 | 0.195 | 0.209 | 0.193 | 38523.0 | 33617.9 | 18584.5 | +3.7 | +11.2 | NOT READ |
| noise=0.001 | 392 | 7 | 0.017 | 0.025 | 0.046 | 54475.9 | 40689.5 | 26575.2 | -5.1 | +2.7 | NOT READ |
| noise=0.01 | 3605 | 7 | 0.154 | 0.184 | 0.156 | 43083.5 | 38066.9 | 22382.9 | +0.2 | +5.8 | NOT READ |
| noise=0.1 | 14802 | 7 | 0.633 | 0.582 | 0.605 | 33121.6 | 28364.7 | 17736.1 | +2.6 | +4.0 | NOT READ |
| not gp | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V4a D10 strata by age_ms

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (0,15] | 21973 | 5 | 0.970 | 0.862 | 0.959 | 50134.8 | 39473.7 | 26150.3 | -3.8 | -9.7 | NOT READ |
| (15,25] | 414 | 5 | 0.018 | 0.066 | 0.051 | 204459.5 | 174492.3 | 104307.4 | +111.0 | +45.3 | NOT READ |
| (25,35] | 108 | 5 | 0.005 | 0.027 | -0.010 | 318313.7 | 340129.4 | 219537.2 | +40.8 | -47.5 | NOT READ |
| (35,55] | 113 | 5 | 0.005 | 0.026 | -0.023 | 292977.0 | 342569.7 | 186812.7 | +59.4 | -76.6 | NOT READ |
| (55,105] | 22 | 4 | 0.001 | 0.011 | 0.019 | 668288.6 | 454551.8 | 296125.8 | +250.5 | +15.9 | NOT READ |
| (105,305] | 13 | 2 | 0.001 | 0.008 | 0.003 | 771733.4 | 711984.0 | 645739.0 | +49.7 | -200.3 | NOT READ |
| (305,655] | 2 | 1 | 0.000 | 0.000 | 0.001 | 103015.2 | 5938.9 | 102567.6 | +320.9 | +61.3 | NOT READ |
| (655,1005] | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| (1005,inf) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V4a D10 strata by sumw

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (-inf,0.25] | 17420 | 5 | 0.769 | 0.739 | 0.590 | 54225.8 | 45942.9 | 31747.5 | -0.6 | -11.7 | NOT READ |
| (0.25,0.5] | 3503 | 5 | 0.155 | 0.161 | 0.225 | 58890.1 | 43211.2 | 24397.5 | -0.9 | -0.2 | NOT READ |
| (0.5,0.75] | 925 | 5 | 0.041 | 0.052 | 0.089 | 71458.3 | 47906.3 | 22489.5 | +0.5 | +5.3 | NOT READ |
| (0.75,0.9] | 629 | 5 | 0.028 | 0.043 | 0.086 | 86913.9 | 53413.4 | 27811.6 | -8.0 | -13.5 | NOT READ |
| (0.9,1] | 168 | 4 | 0.007 | 0.005 | 0.009 | 41719.2 | 28001.4 | 5459.3 | -10.7 | -13.7 | NOT READ |
| (1,inf) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |
| undefined (constant) | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V4a D10 strata by abs_R_c

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 2982 | 5 | 0.132 | 0.057 | 0.050 | 24600.4 | 20513.5 | 16441.3 | -13.8 | -7.3 | NOT READ |
| (10,30] | 4761 | 5 | 0.210 | 0.092 | 0.078 | 24596.2 | 20612.6 | 15794.9 | -15.9 | -7.7 | NOT READ |
| (30,100] | 7522 | 5 | 0.332 | 0.222 | 0.190 | 37676.9 | 31507.6 | 20869.3 | -18.2 | -9.1 | NOT READ |
| (100,inf) | 7380 | 5 | 0.326 | 0.629 | 0.683 | 109053.7 | 86449.8 | 53727.9 | +31.5 | -11.3 | NOT READ |

### V4a D10 strata by abs_S_c

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 20105 | 5 | 0.888 | 0.759 | 0.598 | 48247.8 | 40982.2 | 28276.7 | -4.4 | -10.2 | NOT READ |
| (10,30] | 1671 | 5 | 0.074 | 0.107 | 0.130 | 81646.3 | 62697.6 | 34554.7 | -2.1 | -13.0 | NOT READ |
| (30,100] | 776 | 5 | 0.034 | 0.088 | 0.181 | 145316.8 | 88390.8 | 49685.8 | +59.1 | +5.3 | NOT READ |
| (100,inf) | 93 | 5 | 0.004 | 0.047 | 0.092 | 639398.1 | 397865.3 | 138917.1 | +272.5 | +129.4 | NOT READ |

### V4a D10 strata by ls

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ls=0.005 s | 17264 | 5 | 0.762 | 0.688 | 0.573 | 50978.1 | 42871.3 | 29631.0 | -1.2 | -11.0 | NOT READ |
| ls=0.01 s | 3611 | 5 | 0.159 | 0.194 | 0.226 | 68612.7 | 53298.1 | 31646.7 | +0.0 | -4.1 | NOT READ |
| ls=0.02 s | 967 | 5 | 0.043 | 0.064 | 0.097 | 84167.7 | 59747.5 | 33302.9 | +1.3 | +3.0 | NOT READ |
| ls=0.04 s | 463 | 5 | 0.020 | 0.035 | 0.063 | 96803.4 | 63337.7 | 30976.6 | -5.8 | -14.0 | NOT READ |
| ls=0.08 s | 340 | 5 | 0.015 | 0.019 | 0.041 | 72428.6 | 42991.6 | 15724.6 | +1.9 | -4.4 | NOT READ |
| not gp | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

### V4a D10 strata by noise

| stratum | rows | clusters | share rows | share GP SE | share (GP SE - TX SE) | MSE GP | MSE TX | MSE oracle | mean e_GP | mean e_TX | skill TX/GP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| noise=0.0001 | 3882 | 5 | 0.171 | 0.178 | 0.189 | 58555.3 | 46638.4 | 27432.1 | -0.6 | -2.2 | NOT READ |
| noise=0.001 | 312 | 5 | 0.014 | 0.022 | 0.031 | 89599.8 | 65015.2 | 44132.9 | +5.8 | -5.7 | NOT READ |
| noise=0.01 | 3331 | 5 | 0.147 | 0.166 | 0.157 | 63620.1 | 52068.7 | 31254.4 | -4.9 | -11.7 | NOT READ |
| noise=0.1 | 15120 | 5 | 0.668 | 0.635 | 0.622 | 53670.5 | 43619.8 | 29983.4 | -0.2 | -10.6 | NOT READ |
| not gp | 0 | 0 | 0.000 | 0.000 | 0.000 | - | - | - | - | - | NOT READ |

## LSTM beside GP+fast (TX) and the causal GP on the same rows (descriptive, no judgement)

Label: exploratory and descriptive, no judgement: stored VAL predictions of the B119 anchor LSTM and the B117 direct LSTM (one fit each, seed 1701), whose checkpoints were selected on these VAL rows; same rows as the stored GP+fast (TX) and causal GP; no new fit, no TEST constructed or scored

LSTM readout: V1_r2_k0 only; V2_s1_k0, V3_q3, V4a: NOT RUN (no stored LSTM VAL predictions for those designs)

Row alignment: R row = row_inverse[idx] of data/colab_b111/private_map.json (bound to data/colab_b112/private_map.json); same row set as the stored TX file, truth equal to rows.npz tg_F, same cluster and discharge grouping

| rule | rows | clusters | MSE GP | MSE TX | MSE B119_anchor_lstm | MSE B117_direct_lstm | skill B119_anchor_lstm over TX | skill B119_anchor_lstm over GP | skill B117_direct_lstm over TX | skill B117_direct_lstm over GP |
|---|---|---|---|---|---|---|---|---|---|---|
| D10 | 23214 | 33 | 30926.3 | 24856.5 | 28190.8 | 28285.5 | -0.1341 [-0.2042, -0.0704] | +0.0885 [+0.0169, +0.1766] | -0.1380 [-0.2197, -0.0772] | +0.0854 [+0.0233, +0.1611] |
| D50 | 23214 | 33 | 43540.0 | 30982.3 | 33331.1 | 32614.7 | -0.0758 [-0.1495, -0.0061] | +0.2345 [+0.1119, +0.3441] | -0.0527 [-0.1291, +0.0055] | +0.2509 [+0.1471, +0.3445] |
| D100 | 23214 | 33 | 51635.1 | 34537.3 | 37135.1 | 36319.6 | -0.0752 [-0.1658, +0.0162] | +0.2808 [+0.1503, +0.3900] | -0.0516 [-0.1212, +0.0154] | +0.2966 [+0.1769, +0.3944] |
| D300 | 23214 | 33 | 72006.6 | 41151.6 | 44076.0 | 43858.6 | -0.0711 [-0.1429, +0.0089] | +0.3879 [+0.2462, +0.4895] | -0.0658 [-0.1168, -0.0102] | +0.3909 [+0.2604, +0.4890] |
| D650 | 23214 | 33 | 94358.7 | 49605.9 | 49964.0 | 48890.8 | -0.0072 [-0.0852, +0.0945] | +0.4705 [+0.3156, +0.5716] | +0.0144 [-0.0301, +0.0665] | +0.4819 [+0.3273, +0.5806] |
| D1000 | 23214 | 33 | 107905.9 | 51116.7 | 54267.7 | 54315.8 | -0.0616 [-0.1515, +0.0431] | +0.4971 [+0.3150, +0.6171] | -0.0626 [-0.1934, +0.0342] | +0.4966 [+0.2837, +0.6251] |
| S | 21378 | 27 | 63200.7 | 41704.7 | 46053.1 | 43100.0 | -0.1043 [-0.3310, +0.1198] | +0.2713 [+0.1070, +0.4144] | -0.0335 [-0.2016, +0.1484] | +0.3180 [+0.1811, +0.4324] |

Alignment cross-checks (reported, not gated): the causal GP stored in the LSTM files against the data/.b75 inputs G; GP_fast_boost against the stored B105 TX where the file has it.

| rule | model | rows sha256 (first 12) | max abs gp diff (eV) | rows above 1e-9 eV | GP_fast_boost |
|---|---|---|---|---|---|
| D10 | B119_anchor_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D10 | B117_direct_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D50 | B119_anchor_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D50 | B117_direct_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D100 | B119_anchor_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D100 | B117_direct_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D300 | B119_anchor_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D300 | B117_direct_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D650 | B119_anchor_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D650 | B117_direct_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D1000 | B119_anchor_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| D1000 | B117_direct_lstm | dda3cc186ca1 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| S | B119_anchor_lstm | 27ccc6c645d5 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |
| S | B117_direct_lstm | 27ccc6c645d5 | 0 | 0 | not possible: the VAL file has no GP_fast_boost (keys cluster,discharge,gp,idx,prediction,truth); TX is the stored B105 VAL estimate |

### V1_r2_k0 D10: signed errors on the rows of C1 and C3 (clustered means, eV)

e * sign(R_c) on the C1 rows and e * sign(S_c) on the C3 rows; "minus GP" is (e - e_GP) times the same sign. The causal-GP values are the C1 and C3 statements, and TX minus GP on the C1 rows is C2; they are not repeated here.

| rows | arm | mean e * sign | 95% interval | mean (e - e_GP) * sign | 95% interval |
|---|---|---|---|---|---|
| C1_rows (11499 rows, 32 clusters) | TX | +10.9 | [+5.7, +16.2] | see C2 | - |
| C1_rows (11499 rows, 32 clusters) | B119_anchor_lstm | +4.8 | [-3.6, +12.8] | -12.2 | [-20.1, -1.4] |
| C1_rows (11499 rows, 32 clusters) | B117_direct_lstm | +15.9 | [+8.4, +23.2] | -1.1 | [-7.2, +7.6] |
| C3_rows (805 rows, 27 clusters) | TX | -3.6 | [-33.2, +18.2] | -66.4 | [-101.7, -45.2] |
| C3_rows (805 rows, 27 clusters) | B119_anchor_lstm | -70.9 | [-96.2, -50.1] | -133.7 | [-176.4, -106.9] |
| C3_rows (805 rows, 27 clusters) | B117_direct_lstm | -80.5 | [-113.2, -57.6] | -143.3 | [-186.8, -116.2] |

### V1_r2_k0 D10 LSTM strata by age_ms

| stratum | rows | clusters | MSE GP | MSE TX | MSE B119_anchor_lstm | share of its (SE - TX SE) | skill B119_anchor_lstm over TX | MSE B117_direct_lstm | share of its (SE - TX SE) | skill B117_direct_lstm over TX |
|---|---|---|---|---|---|---|---|---|---|---|
| (0,15] | 22791 | 33 | 27598.1 | 21846.1 | 24661.7 | 0.829 | -0.1289 [-0.2127, -0.0663] | 25242.1 | 0.972 | -0.1555 [-0.2454, -0.0947] |
| (15,25] | 266 | 25 | 173743.0 | 143724.5 | 161760.6 | 0.062 | -0.1255 [-0.3211, +0.0787] | 152735.5 | 0.030 | -0.0627 [-0.2756, +0.1253] |
| (25,35] | 57 | 9 | 284207.1 | 285913.6 | 291246.9 | 0.004 | NOT READ | 260562.9 | -0.018 | NOT READ |
| (35,55] | 55 | 12 | 114636.2 | 101933.4 | 235120.0 | 0.095 | NOT READ | 181209.9 | 0.055 | NOT READ |
| (55,105] | 15 | 6 | 593409.8 | 525908.8 | 562290.9 | 0.007 | NOT READ | 433729.7 | -0.017 | NOT READ |
| (105,305] | 30 | 8 | 377135.0 | 370061.1 | 378674.3 | 0.003 | NOT READ | 312521.6 | -0.022 | NOT READ |
| (305,655] | 0 | 0 | - | - | - | 0.000 | NOT READ | - | 0.000 | NOT READ |
| (655,1005] | 0 | 0 | - | - | - | 0.000 | NOT READ | - | 0.000 | NOT READ |
| (1005,inf) | 0 | 0 | - | - | - | 0.000 | NOT READ | - | 0.000 | NOT READ |

### V1_r2_k0 D10 LSTM strata by sumw

| stratum | rows | clusters | MSE GP | MSE TX | MSE B119_anchor_lstm | share of its (SE - TX SE) | skill B119_anchor_lstm over TX | MSE B117_direct_lstm | share of its (SE - TX SE) | skill B117_direct_lstm over TX |
|---|---|---|---|---|---|---|---|---|---|---|
| (-inf,0.25] | 13237 | 31 | 31539.6 | 27031.5 | 29379.7 | 0.402 | -0.0869 [-0.1420, -0.0219] | 29072.3 | 0.339 | -0.0755 [-0.1396, -0.0118] |
| (0.25,0.5] | 5175 | 30 | 27968.6 | 21292.1 | 25239.8 | 0.264 | -0.1854 [-0.2981, -0.0751] | 25523.9 | 0.275 | -0.1987 [-0.2987, -0.0987] |
| (0.5,0.75] | 2935 | 30 | 31962.0 | 21968.9 | 24957.2 | 0.113 | -0.1360 [-0.3382, +0.0107] | 26742.1 | 0.176 | -0.2173 [-0.4004, -0.0716] |
| (0.75,0.9] | 1576 | 29 | 30971.1 | 25165.0 | 30322.9 | 0.105 | -0.2050 [-0.5425, +0.0202] | 29634.0 | 0.088 | -0.1776 [-0.3597, -0.0313] |
| (0.9,1] | 291 | 13 | 44937.8 | 16760.5 | 47652.2 | 0.116 | NOT READ | 49871.6 | 0.121 | NOT READ |
| (1,inf) | 0 | 0 | - | - | - | 0.000 | NOT READ | - | 0.000 | NOT READ |
| undefined (constant) | 0 | 0 | - | - | - | 0.000 | NOT READ | - | 0.000 | NOT READ |

### V1_r2_k0 D10 LSTM strata by abs_R_c

| stratum | rows | clusters | MSE GP | MSE TX | MSE B119_anchor_lstm | share of its (SE - TX SE) | skill B119_anchor_lstm over TX | MSE B117_direct_lstm | share of its (SE - TX SE) | skill B117_direct_lstm over TX |
|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 4959 | 31 | 7523.5 | 6227.0 | 7663.9 | 0.092 | -0.2307 [-0.4480, -0.1069] | 7964.8 | 0.108 | -0.2791 [-0.5303, -0.1289] |
| (10,30] | 6683 | 32 | 16212.7 | 14411.0 | 16340.7 | 0.167 | -0.1339 [-0.3736, -0.0170] | 16643.5 | 0.187 | -0.1549 [-0.3905, -0.0457] |
| (30,100] | 8053 | 31 | 22781.8 | 18054.2 | 19835.1 | 0.185 | -0.0986 [-0.1666, -0.0364] | 20500.1 | 0.247 | -0.1355 [-0.2250, -0.0594] |
| (100,inf) | 3519 | 31 | 110486.8 | 86512.8 | 98743.5 | 0.556 | -0.1414 [-0.2159, -0.0486] | 96847.8 | 0.457 | -0.1195 [-0.1850, -0.0396] |

### V1_r2_k0 D10 LSTM strata by abs_S_c

| stratum | rows | clusters | MSE GP | MSE TX | MSE B119_anchor_lstm | share of its (SE - TX SE) | skill B119_anchor_lstm over TX | MSE B117_direct_lstm | share of its (SE - TX SE) | skill B117_direct_lstm over TX |
|---|---|---|---|---|---|---|---|---|---|---|
| [0,10] | 20130 | 32 | 24010.3 | 20379.2 | 22915.5 | 0.660 | -0.1245 [-0.1795, -0.0683] | 22756.6 | 0.601 | -0.1167 [-0.1978, -0.0610] |
| (10,30] | 2187 | 31 | 44081.6 | 31406.5 | 36117.1 | 0.133 | -0.1500 [-0.3836, +0.0022] | 36527.7 | 0.141 | -0.1631 [-0.3242, -0.0401] |
| (30,100] | 758 | 26 | 97972.4 | 64176.3 | 78597.5 | 0.141 | -0.2247 [-0.5240, -0.0275] | 80194.9 | 0.153 | -0.2496 [-0.5185, -0.0706] |
| (100,inf) | 139 | 21 | 459897.3 | 355784.3 | 392563.4 | 0.066 | NOT READ | 416228.1 | 0.106 | NOT READ |

### V1_r2_k0 D10 LSTM strata by ls

| stratum | rows | clusters | MSE GP | MSE TX | MSE B119_anchor_lstm | share of its (SE - TX SE) | skill B119_anchor_lstm over TX | MSE B117_direct_lstm | share of its (SE - TX SE) | skill B117_direct_lstm over TX |
|---|---|---|---|---|---|---|---|---|---|---|
| ls=0.005 s | 13132 | 31 | 29421.6 | 25090.0 | 27139.6 | 0.348 | -0.0817 [-0.1235, -0.0325] | 27211.3 | 0.350 | -0.0846 [-0.1505, -0.0338] |
| ls=0.01 s | 5222 | 30 | 29013.9 | 21899.0 | 25350.7 | 0.233 | -0.1576 [-0.2624, -0.0266] | 25250.9 | 0.220 | -0.1531 [-0.2561, -0.0459] |
| ls=0.02 s | 2977 | 30 | 42667.7 | 31544.5 | 36570.3 | 0.193 | -0.1593 [-0.2998, -0.0452] | 36836.7 | 0.198 | -0.1678 [-0.3041, -0.0450] |
| ls=0.04 s | 1297 | 28 | 23500.9 | 19988.2 | 25325.6 | 0.089 | -0.2670 [-0.5781, +0.0242] | 25649.9 | 0.092 | -0.2833 [-0.4654, -0.0566] |
| ls=0.08 s | 586 | 20 | 38473.1 | 22777.9 | 40827.3 | 0.137 | -0.7924 [-2.1155, -0.1407] | 41793.3 | 0.140 | -0.8348 [-1.8986, -0.2801] |
| not gp | 0 | 0 | - | - | - | 0.000 | NOT READ | - | 0.000 | NOT READ |

### V1_r2_k0 D10 LSTM strata by noise

| stratum | rows | clusters | MSE GP | MSE TX | MSE B119_anchor_lstm | share of its (SE - TX SE) | skill B119_anchor_lstm over TX | MSE B117_direct_lstm | share of its (SE - TX SE) | skill B117_direct_lstm over TX |
|---|---|---|---|---|---|---|---|---|---|---|
| noise=0.0001 | 5112 | 30 | 35804.8 | 28027.1 | 29727.3 | 0.112 | -0.0607 [-0.1362, +0.0119] | 30392.7 | 0.152 | -0.0844 [-0.1904, +0.0056] |
| noise=0.001 | 406 | 25 | 31518.8 | 28960.4 | 44272.5 | 0.080 | -0.5287 [-1.4878, -0.2157] | 44654.0 | 0.080 | -0.5419 [-1.5818, -0.2462] |
| noise=0.01 | 3719 | 30 | 37932.5 | 31118.6 | 33826.7 | 0.130 | -0.0870 [-0.2674, +0.0550] | 34695.1 | 0.167 | -0.1149 [-0.2851, +0.0089] |
| noise=0.1 | 13977 | 33 | 27260.6 | 21911.4 | 25662.0 | 0.677 | -0.1712 [-0.2209, -0.1179] | 25334.0 | 0.601 | -0.1562 [-0.2133, -0.1144] |
| not gp | 0 | 0 | - | - | - | 0.000 | NOT READ | - | 0.000 | NOT READ |

Numbers are generated by report129.py from the json; do not hand-edit.
