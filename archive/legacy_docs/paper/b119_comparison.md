# B119: visible-CES anchor-output LSTM

One registered fresh anchor-output LSTM fit, evaluated after its independent VAL gate; exploratory reused TEST.
The direct-output comparator is the fully trained single B117 LSTM, evaluated and audited in B118.
Both use the same recurrent width and input channels. This tests the registered output/initialization package, not an isolated causal mechanism.
Frozen best epochs: anchor 80, direct 59.
All four original validation designs are listed; none is primary. Only the fixed first design was evaluated.

V1_r2_k0: EVALUATED: one fixed single fit.
V2_s1_k0: NOT RUN.
V3_q3: NOT RUN.
V4a: NOT RUN.

Macro MSE equally weights all eight scenario MSEs before computing skill = 1 - candidate/comparator.
Macro draws use the same global group multiplicities across overlapping scenario supports.
Pointwise 95% intervals condition on the fixed fits and selected checkpoints; no refitting, selection or repeated-exploration uncertainty is included.
No requirement that all individual scenarios or strata have positive skill. No latency, physical-truth or causal failure-condition claim.

| Scope | Model | MSE [95% cluster] | RMSE [95% cluster] | Bias |
|---|---|---|---|---:|
| overall_8rules | Anchor_LSTM | 49615.308 [35920.422, 66872.003] | 222.74494 [189.52684, 258.59622] | +7.6820012 |
| overall_8rules | Direct_LSTM | 50666.545 [36563.547, 68855.287] | 225.0923 [191.21597, 262.40291] | +8.287382 |
| overall_8rules | GP_fast_boost | 45313.666 [33260.849, 59949.206] | 212.87007 [182.37557, 244.84527] | +0.58454422 |
| overall_D10 | Anchor_LSTM | 35390.47 [25173.495, 47916.627] | 188.12355 [158.66157, 218.89867] | +5.4016883 |
| overall_D10 | Direct_LSTM | 36798.651 [26106.56, 50104.115] | 191.82974 [161.57524, 223.83948] | +4.1211517 |
| overall_D10 | GP_fast_boost | 31256.152 [22162.395, 42353.063] | 176.79409 [148.8704, 205.7986] | +1.3424822 |
| V1_r2_k0/D10 | Anchor_LSTM | 35390.47 [25054.149, 48037.75] | 188.12355 [158.28502, 219.17516] | +5.4016883 |
| V1_r2_k0/D10 | Direct_LSTM | 36798.651 [26007.064, 50242.779] | 191.82974 [161.26706, 224.14901] | +4.1211517 |
| V1_r2_k0/D10 | GP_fast_boost | 31256.152 [21968.97, 42516.314] | 176.79409 [148.21933, 206.19484] | +1.3424822 |
| V1_r2_k0/D50 | Anchor_LSTM | 40854.232 [29551.2, 54922.489] | 202.1243 [171.90463, 234.35548] | +2.9962762 |
| V1_r2_k0/D50 | Direct_LSTM | 41643.624 [29871.103, 56377.997] | 204.06769 [172.83259, 237.44051] | +3.3552365 |
| V1_r2_k0/D50 | GP_fast_boost | 38824.468 [27939.932, 52167.631] | 197.03925 [167.15242, 228.40234] | +1.0221426 |
| V1_r2_k0/D100 | Anchor_LSTM | 45115.251 [32295.318, 61227.417] | 212.40351 [179.70898, 247.44174] | +1.9025761 |
| V1_r2_k0/D100 | Direct_LSTM | 45790.677 [32594.727, 62435.392] | 213.98756 [180.5401, 249.87075] | +2.3063988 |
| V1_r2_k0/D100 | GP_fast_boost | 42264.672 [30436.872, 56739.603] | 205.58373 [174.46166, 238.20076] | +0.021991364 |
| V1_r2_k0/D300 | Anchor_LSTM | 53306.22 [38527.247, 71950.079] | 230.8814 [196.28359, 268.23512] | +2.3778554 |
| V1_r2_k0/D300 | Direct_LSTM | 53712.359 [38634.379, 73178.347] | 231.75927 [196.5563, 270.51497] | +2.2932064 |
| V1_r2_k0/D300 | GP_fast_boost | 48495.019 [35893.264, 63565.299] | 220.21585 [189.45518, 252.1216] | +2.2385361 |
| V1_r2_k0/D650 | Anchor_LSTM | 59212.53 [42573.929, 80188.437] | 243.33625 [206.33451, 283.17563] | +3.1102969 |
| V1_r2_k0/D650 | Direct_LSTM | 59911.81 [43114.048, 81396.388] | 244.76889 [207.63923, 285.30052] | +6.1828426 |
| V1_r2_k0/D650 | GP_fast_boost | 55809.391 [41318.752, 73361.152] | 236.24011 [203.27015, 270.85264] | -1.1431928 |
| V1_r2_k0/D1000 | Anchor_LSTM | 67339.872 [48248.123, 92464.781] | 259.49927 [219.65455, 304.08022] | +12.349153 |
| V1_r2_k0/D1000 | Direct_LSTM | 68852.067 [48816.025, 96201.601] | 262.39677 [220.94349, 310.16383] | +13.10201 |
| V1_r2_k0/D1000 | GP_fast_boost | 57293.341 [42991.792, 74771.079] | 239.36027 [207.34462, 273.44301] | +0.11410299 |
| V1_r2_k0/S | Anchor_LSTM | 55970.544 [38905.907, 77887.872] | 236.58095 [197.2458, 279.08399] | +24.533641 |
| V1_r2_k0/S | Direct_LSTM | 57827.343 [40838.438, 79059.502] | 240.47316 [202.08523, 281.17522] | +23.385579 |
| V1_r2_k0/S | GP_fast_boost | 51604.82 [36934.475, 69467.12] | 227.16694 [192.18344, 263.56616] | -1.5704624 |
| V1_r2_k0/K10 | Anchor_LSTM | 39733.348 [27822.374, 54700.385] | 199.33225 [166.8004, 233.88113] | +8.7845222 |
| V1_r2_k0/K10 | Direct_LSTM | 40795.831 [28607.952, 56322.83] | 201.97978 [169.13885, 237.32431] | +11.552631 |
| V1_r2_k0/K10 | GP_fast_boost | 36961.469 [25955.741, 50448.243] | 192.25366 [161.10786, 224.60686] | +2.6507536 |

| Scope | Paired MSE skill | Point [95% cluster] | Excludes zero |
|---|---|---|---|
| overall_8rules | Anchor_LSTM_over_GP_fast_boost | -0.094930 [-0.160287, -0.040055] | True |
| overall_8rules | Anchor_LSTM_over_Direct_LSTM | +0.020748 [-0.006692, +0.050953] | False |
| overall_D10 | Anchor_LSTM_over_GP_fast_boost | -0.132272 [-0.184592, -0.089272] | True |
| overall_D10 | Anchor_LSTM_over_Direct_LSTM | +0.038267 [+0.011303, +0.064985] | True |
| V1_r2_k0/D10 | Anchor_LSTM_over_GP_fast_boost | -0.132272 [-0.185978, -0.089097] | True |
| V1_r2_k0/D10 | Anchor_LSTM_over_Direct_LSTM | +0.038267 [+0.011559, +0.064609] | True |
| V1_r2_k0/D50 | Anchor_LSTM_over_GP_fast_boost | -0.052281 [-0.091204, -0.021699] | True |
| V1_r2_k0/D50 | Anchor_LSTM_over_Direct_LSTM | +0.018956 [-0.013048, +0.051730] | False |
| V1_r2_k0/D100 | Anchor_LSTM_over_GP_fast_boost | -0.067446 [-0.119261, -0.029335] | True |
| V1_r2_k0/D100 | Anchor_LSTM_over_Direct_LSTM | +0.014750 [-0.018851, +0.044485] | False |
| V1_r2_k0/D300 | Anchor_LSTM_over_GP_fast_boost | -0.099210 [-0.188502, -0.027866] | True |
| V1_r2_k0/D300 | Anchor_LSTM_over_Direct_LSTM | +0.007561 [-0.040953, +0.052567] | False |
| V1_r2_k0/D650 | Anchor_LSTM_over_GP_fast_boost | -0.060978 [-0.175424, +0.034486] | False |
| V1_r2_k0/D650 | Anchor_LSTM_over_Direct_LSTM | +0.011672 [-0.032460, +0.057300] | False |
| V1_r2_k0/D1000 | Anchor_LSTM_over_GP_fast_boost | -0.175353 [-0.350201, -0.035121] | True |
| V1_r2_k0/D1000 | Anchor_LSTM_over_Direct_LSTM | +0.021963 [-0.015482, +0.061114] | False |
| V1_r2_k0/S | Anchor_LSTM_over_GP_fast_boost | -0.084599 [-0.175668, +0.016274] | False |
| V1_r2_k0/S | Anchor_LSTM_over_Direct_LSTM | +0.032109 [-0.026102, +0.102578] | False |
| V1_r2_k0/K10 | Anchor_LSTM_over_GP_fast_boost | -0.074994 [-0.186899, +0.014454] | False |
| V1_r2_k0/K10 | Anchor_LSTM_over_Direct_LSTM | +0.026044 [-0.016429, +0.063852] | False |

Separate registered statements: {'R1': False, 'R2': False, 'R3': True}.

R1: V1_r2_k0, overall_8rules, anchor versus GP_fast_boost: skill -0.094930 [-0.160287, -0.040055] (95% cluster); specified increment not established.
R2: V1_r2_k0, overall_8rules, anchor versus Direct_LSTM: skill +0.020748 [-0.006692, +0.050953] (95% cluster); specified increment not established.
R3: V1_r2_k0, D10 fastchange/low, anchor versus Direct_LSTM: skill +0.082975 [+0.038056, +0.127838] (95% cluster); increment established conditional on these fixed fits.

Input-conditional strata retain frozen B116 TRAIN cuts, including available-CES-only age bins, history presence and elapsed-step bins.
These are descriptive associations with observed inputs. No residual-based bins or shot selection were made.

| Scenario | Stratum | Rows | Clusters | Anchor MSE | Direct MSE | GP+fast MSE | Anchor/GP skill [95% cluster] |
|---|---|---:|---:|---:|---:|---:|---|
| V1_r2_k0/D10 | age/low | 27558 | 43 | 35346.359 | 36746.427 | 31248.176 | -0.13115 [-0.18172, -0.08917] |
| V1_r2_k0/D10 | age/middle | 8 | 7 | 187340.52 | 216694.68 | 58730.84 | -2.18982 descriptive only |
| V1_r2_k0/D10 | age/high | 0 | 0 | | | | unavailable |
| V1_r2_k0/D10 | fastchange/low | 12983 | 43 | 20830.354 | 22715.15 | 16523.335 | -0.26066 [-0.41680, -0.13851] |
| V1_r2_k0/D10 | fastchange/middle | 9758 | 41 | 33285.952 | 34654.282 | 29964.847 | -0.11083 [-0.18444, -0.05473] |
| V1_r2_k0/D10 | fastchange/high | 4825 | 40 | 78824.639 | 79030.948 | 73510.393 | -0.07229 [-0.14070, -0.01550] |
| V1_r2_k0/D10 | fastlevel/low | 8176 | 30 | 16074.861 | 16819.124 | 13264.771 | -0.21185 [-0.35362, -0.12107] |
| V1_r2_k0/D10 | fastlevel/middle | 9640 | 37 | 37140.223 | 38724.436 | 31764.429 | -0.16924 [-0.32154, -0.07585] |
| V1_r2_k0/D10 | fastlevel/high | 9750 | 40 | 49857.834 | 51648.705 | 45840.535 | -0.08764 [-0.13843, -0.04027] |
| V1_r2_k0/D10 | history/absent | 0 | 0 | | | | unavailable |
| V1_r2_k0/D10 | history/present | 27566 | 43 | 35390.47 | 36798.651 | 31256.152 | -0.13227 [-0.18430, -0.08962] |
| V1_r2_k0/D10 | dt/normal | 27396 | 43 | 34906.567 | 36273.136 | 30732.464 | -0.13582 [-0.18905, -0.09303] |
| V1_r2_k0/D10 | dt/large | 170 | 33 | 113372.89 | 121486.9 | 115650 | +0.01969 [-0.06767, +0.11729] |
| V1_r2_k0/D50 | age/low | 27461 | 43 | 40183.119 | 40920.356 | 38417.089 | -0.04597 [-0.08118, -0.01741] |
| V1_r2_k0/D50 | age/middle | 101 | 22 | 222531.22 | 238272.17 | 149319.01 | -0.49031 [-2.89894, +0.10473] |
| V1_r2_k0/D50 | age/high | 4 | 1 | 60870.141 | 42190.382 | 45595.271 | -0.33501 descriptive only |
| V1_r2_k0/D50 | fastchange/low | 11227 | 43 | 19470.957 | 20677.652 | 18245.604 | -0.06716 [-0.12402, -0.01473] |
| V1_r2_k0/D50 | fastchange/middle | 9152 | 42 | 38364.971 | 38623.224 | 37156.181 | -0.03253 [-0.08335, +0.00768] |
| V1_r2_k0/D50 | fastchange/high | 7187 | 42 | 77427.454 | 78241.324 | 73095.661 | -0.05926 [-0.12807, -0.01322] |
| V1_r2_k0/D50 | fastlevel/low | 8176 | 30 | 21605.588 | 21170.795 | 20165.607 | -0.07141 [-0.19096, +0.00388] |
| V1_r2_k0/D50 | fastlevel/middle | 9640 | 37 | 43611.96 | 43374.016 | 40268.95 | -0.08302 [-0.15373, -0.03259] |
| V1_r2_k0/D50 | fastlevel/high | 9750 | 40 | 54268.839 | 57100.534 | 53042.933 | -0.02311 [-0.06728, +0.00997] |
| V1_r2_k0/D50 | history/absent | 0 | 0 | | | | unavailable |
| V1_r2_k0/D50 | history/present | 27566 | 43 | 40854.232 | 41643.624 | 38824.468 | -0.05228 [-0.09105, -0.02159] |
| V1_r2_k0/D50 | dt/normal | 27396 | 43 | 40310.633 | 41107.94 | 38296.251 | -0.05260 [-0.09147, -0.02148] |
| V1_r2_k0/D50 | dt/large | 170 | 33 | 128456.76 | 127970.73 | 123948.23 | -0.03637 [-0.16521, +0.16743] |
| V1_r2_k0/D100 | age/low | 17295 | 43 | 37618.405 | 38479.355 | 36020.473 | -0.04436 [-0.12193, +0.00590] |
| V1_r2_k0/D100 | age/middle | 10263 | 43 | 57745.914 | 58109.357 | 52769.242 | -0.09431 [-0.15457, -0.04944] |
| V1_r2_k0/D100 | age/high | 8 | 2 | 48798.267 | 48627.538 | 65390.202 | +0.25374 descriptive only |
| V1_r2_k0/D100 | fastchange/low | 10031 | 43 | 18269.447 | 19476.845 | 17088.728 | -0.06909 [-0.11428, -0.02882] |
| V1_r2_k0/D100 | fastchange/middle | 9149 | 42 | 37795.585 | 38161.661 | 37094.018 | -0.01891 [-0.09185, +0.03928] |
| V1_r2_k0/D100 | fastchange/high | 8386 | 42 | 85212.781 | 85589.38 | 78020.24 | -0.09219 [-0.15643, -0.04225] |
| V1_r2_k0/D100 | fastlevel/low | 8176 | 30 | 24710.781 | 24536.336 | 24266.362 | -0.01831 [-0.14836, +0.06597] |
| V1_r2_k0/D100 | fastlevel/middle | 9640 | 37 | 48702.401 | 48437.491 | 43468.874 | -0.12040 [-0.20973, -0.04428] |
| V1_r2_k0/D100 | fastlevel/high | 9750 | 40 | 58679.026 | 60996.852 | 56166.792 | -0.04473 [-0.09154, -0.01615] |
| V1_r2_k0/D100 | history/absent | 0 | 0 | | | | unavailable |
| V1_r2_k0/D100 | history/present | 27566 | 43 | 45115.251 | 45790.677 | 42264.672 | -0.06745 [-0.11955, -0.02948] |
| V1_r2_k0/D100 | dt/normal | 27396 | 43 | 44554.486 | 45281.85 | 41783.453 | -0.06632 [-0.11561, -0.02872] |
| V1_r2_k0/D100 | dt/large | 170 | 33 | 135484.1 | 127789.64 | 119814.49 | -0.13078 [-0.42768, +0.03326] |
| V1_r2_k0/D300 | age/low | 0 | 0 | | | | unavailable |
| V1_r2_k0/D300 | age/middle | 27520 | 43 | 53300.334 | 53721.444 | 48438.463 | -0.10037 [-0.19020, -0.02920] |
| V1_r2_k0/D300 | age/high | 46 | 5 | 56827.261 | 48277.684 | 82330.544 | +0.30977 descriptive only |
| V1_r2_k0/D300 | fastchange/low | 8366 | 43 | 22488.536 | 23237.54 | 22177.136 | -0.01404 [-0.05491, +0.02866] |
| V1_r2_k0/D300 | fastchange/middle | 9174 | 43 | 38724.658 | 38170.988 | 37802.064 | -0.02441 [-0.06257, +0.01186] |
| V1_r2_k0/D300 | fastchange/high | 10026 | 42 | 92363.869 | 93362.158 | 80239.741 | -0.15110 [-0.29293, -0.04320] |
| V1_r2_k0/D300 | fastlevel/low | 8176 | 30 | 31018.638 | 29901.632 | 31829.318 | +0.02547 [-0.16936, +0.16567] |
| V1_r2_k0/D300 | fastlevel/middle | 9640 | 37 | 58667.055 | 57060.545 | 50709.494 | -0.15692 [-0.27447, -0.05158] |
| V1_r2_k0/D300 | fastlevel/high | 9750 | 40 | 66695.432 | 70368.769 | 60280.786 | -0.10641 [-0.23454, -0.02155] |
| V1_r2_k0/D300 | history/absent | 0 | 0 | | | | unavailable |
| V1_r2_k0/D300 | history/present | 27566 | 43 | 53306.22 | 53712.359 | 48495.019 | -0.09921 [-0.18638, -0.02814] |
| V1_r2_k0/D300 | dt/normal | 27396 | 43 | 52865.033 | 53254.364 | 48085.674 | -0.09939 [-0.18900, -0.02766] |
| V1_r2_k0/D300 | dt/large | 170 | 33 | 124404.71 | 127519.63 | 114462.12 | -0.08686 [-0.52468, +0.11718] |
| V1_r2_k0/D650 | age/low | 0 | 0 | | | | unavailable |
| V1_r2_k0/D650 | age/middle | 6402 | 36 | 49516.512 | 52051.489 | 41138.009 | -0.20367 [-0.55029, +0.06000] |
| V1_r2_k0/D650 | age/high | 21164 | 43 | 62145.526 | 62289.517 | 60247.407 | -0.03151 [-0.12497, +0.05180] |
| V1_r2_k0/D650 | fastchange/low | 7224 | 40 | 24108.893 | 24847.679 | 24019.095 | -0.00374 [-0.08635, +0.07568] |
| V1_r2_k0/D650 | fastchange/middle | 8539 | 43 | 39640.467 | 39686.804 | 40403.557 | +0.01889 [-0.03156, +0.06491] |
| V1_r2_k0/D650 | fastchange/high | 11803 | 42 | 94857.242 | 96004.72 | 86412.078 | -0.09773 [-0.25857, +0.04056] |
| V1_r2_k0/D650 | fastlevel/low | 8176 | 30 | 39269.112 | 36296.585 | 41673.534 | +0.05770 [-0.11916, +0.19256] |
| V1_r2_k0/D650 | fastlevel/middle | 9640 | 37 | 62281.805 | 59802.961 | 57542.275 | -0.08237 [-0.21836, +0.02294] |
| V1_r2_k0/D650 | fastlevel/high | 9750 | 40 | 72901.719 | 79822.312 | 65949.88 | -0.10541 [-0.32651, +0.05598] |
| V1_r2_k0/D650 | history/absent | 0 | 0 | | | | unavailable |
| V1_r2_k0/D650 | history/present | 27566 | 43 | 59212.53 | 59911.81 | 55809.391 | -0.06098 [-0.17789, +0.03535] |
| V1_r2_k0/D650 | dt/normal | 27396 | 43 | 58675.669 | 59405.769 | 55364.921 | -0.05980 [-0.17361, +0.03480] |
| V1_r2_k0/D650 | dt/large | 170 | 33 | 145729.37 | 141461.86 | 127436.96 | -0.14354 [-0.56611, +0.03287] |
| V1_r2_k0/D1000 | age/low | 0 | 0 | | | | unavailable |
| V1_r2_k0/D1000 | age/middle | 0 | 0 | | | | unavailable |
| V1_r2_k0/D1000 | age/high | 27566 | 43 | 67339.872 | 68852.067 | 57293.341 | -0.17535 [-0.34805, -0.03196] |
| V1_r2_k0/D1000 | fastchange/low | 6477 | 37 | 27450.006 | 27757.353 | 27379.112 | -0.00259 [-0.07196, +0.05447] |
| V1_r2_k0/D1000 | fastchange/middle | 8446 | 40 | 41414.879 | 41702.874 | 39667.209 | -0.04406 [-0.15247, +0.04355] |
| V1_r2_k0/D1000 | fastchange/high | 12643 | 43 | 105094.29 | 108041.54 | 84393.299 | -0.24529 [-0.49879, -0.04506] |
| V1_r2_k0/D1000 | fastlevel/low | 8176 | 30 | 45189.001 | 43159.844 | 43093.607 | -0.04862 [-0.32869, +0.10113] |
| V1_r2_k0/D1000 | fastlevel/middle | 9640 | 37 | 65843.735 | 65163.485 | 60131.838 | -0.09499 [-0.21417, -0.00494] |
| V1_r2_k0/D1000 | fastlevel/high | 9750 | 40 | 87394.055 | 94043.61 | 66394.255 | -0.31629 [-0.67915, +0.01757] |
| V1_r2_k0/D1000 | history/absent | 0 | 0 | | | | unavailable |
| V1_r2_k0/D1000 | history/present | 27566 | 43 | 67339.872 | 68852.067 | 57293.341 | -0.17535 [-0.35007, -0.03372] |
| V1_r2_k0/D1000 | dt/normal | 27396 | 43 | 66851.109 | 68399.529 | 56859.455 | -0.17573 [-0.34772, -0.03369] |
| V1_r2_k0/D1000 | dt/large | 170 | 33 | 146105.47 | 141779.97 | 127215.4 | -0.14849 [-0.60598, +0.04733] |
| V1_r2_k0/S | age/low | 1878 | 41 | 66640.734 | 71151.774 | 55399.189 | -0.20292 [-0.30336, -0.11659] |
| V1_r2_k0/S | age/middle | 11035 | 41 | 51778.547 | 54365.533 | 49636.674 | -0.04315 [-0.12556, +0.03414] |
| V1_r2_k0/S | age/high | 12318 | 38 | 58099.141 | 58897.142 | 52789.481 | -0.10058 [-0.26984, +0.09966] |
| V1_r2_k0/S | fastchange/low | 6430 | 39 | 18195.954 | 19721.151 | 20113.146 | +0.09532 [-0.03953, +0.21545] |
| V1_r2_k0/S | fastchange/middle | 8191 | 39 | 39570.97 | 41784.908 | 39830.213 | +0.00651 [-0.07306, +0.06978] |
| V1_r2_k0/S | fastchange/high | 10610 | 40 | 91523.749 | 93305.797 | 79779.868 | -0.14720 [-0.27668, +0.00664] |
| V1_r2_k0/S | fastlevel/low | 7765 | 29 | 35801.756 | 36051.242 | 34951.857 | -0.02432 [-0.17739, +0.10892] |
| V1_r2_k0/S | fastlevel/middle | 9007 | 36 | 53826.449 | 57580.215 | 52491.705 | -0.02543 [-0.14737, +0.07403] |
| V1_r2_k0/S | fastlevel/high | 8459 | 40 | 76767.623 | 78080.009 | 65947.186 | -0.16408 [-0.34851, +0.05046] |
| V1_r2_k0/S | history/absent | 0 | 0 | | | | unavailable |
| V1_r2_k0/S | history/present | 25231 | 41 | 55970.544 | 57827.343 | 51604.82 | -0.08460 [-0.17877, +0.01629] |
| V1_r2_k0/S | dt/normal | 25020 | 41 | 55313.527 | 57335.579 | 51270.12 | -0.07886 [-0.17230, +0.02493] |
| V1_r2_k0/S | dt/large | 211 | 37 | 133878.34 | 116139.75 | 91292.853 | -0.46647 [-1.12827, -0.22545] |
| V1_r2_k0/K10 | age/low | 9960 | 41 | 35878.076 | 37196.243 | 33479.735 | -0.07164 [-0.18028, +0.01547] |
| V1_r2_k0/K10 | age/middle | 455 | 33 | 124093.66 | 119731.58 | 112312.06 | -0.10490 [-0.33961, +0.12445] |
| V1_r2_k0/K10 | age/high | 12 | 4 | 40947.452 | 35472.905 | 69757.272 | +0.41300 descriptive only |
| V1_r2_k0/K10 | fastchange/low | 4047 | 41 | 22793.059 | 24190.635 | 19602.116 | -0.16279 [-0.41495, +0.09145] |
| V1_r2_k0/K10 | fastchange/middle | 3590 | 39 | 30462.861 | 31741.041 | 30020.089 | -0.01475 [-0.12077, +0.05091] |
| V1_r2_k0/K10 | fastchange/high | 2790 | 38 | 76234.564 | 76533.437 | 71073.602 | -0.07261 [-0.20155, +0.01798] |
| V1_r2_k0/K10 | fastlevel/low | 3156 | 28 | 26712.069 | 26879.072 | 22608.43 | -0.18151 [-0.45996, -0.00862] |
| V1_r2_k0/K10 | fastlevel/middle | 3609 | 32 | 43098.113 | 43535.388 | 38972.837 | -0.10585 [-0.28580, +0.01512] |
| V1_r2_k0/K10 | fastlevel/high | 3662 | 35 | 47639.333 | 50089.721 | 47349.006 | -0.00613 [-0.12162, +0.12139] |
| V1_r2_k0/K10 | history/absent | 0 | 0 | | | | unavailable |
| V1_r2_k0/K10 | history/present | 10427 | 41 | 39733.348 | 40795.831 | 36961.469 | -0.07499 [-0.18558, +0.01235] |
| V1_r2_k0/K10 | dt/normal | 10375 | 41 | 39395.026 | 40457.351 | 36645.635 | -0.07503 [-0.17887, +0.01014] |
| V1_r2_k0/K10 | dt/large | 52 | 14 | 107235.11 | 108328.92 | 99976.374 | -0.07260 [-1.39280, +0.29958] |

Trace: D10 anonymous discharge 335, all 147 supported observations.
Reuse the exact frozen B118 D10 discharge and all ordered rows; no new example choice. segments ordered by their earliest physical time, then increasing actual time within segment; lines never connect segments.
The figure reuses the exact B118 example with measured CES observations and all three predictions on exactly these rows.
JSON retains discharge intervals, stratum RMSE/bias/counts and all accepted/rejected bootstrap counts.
An adequately optimized matched evaluation on unused shots could overturn an unfavorable result.

## Learning curves

All complete TRAIN/VAL epochs are shown for direct and anchor output, with learning rates and seven-rule errors at their own selected checkpoints.
TRAIN physical MSE is normalized SSE/count times frozen TRAIN standard deviation squared. Online TRAIN uses changing rule supports and weights, so the TRAIN/VAL gap is descriptive.
Operational VAL plateau criteria are not mathematical convergence or guaranteed optimality. The anchor-output hypothesis does not establish a causal explanation of failures.

| Fit | Complete epochs | Best epoch | Best equal-rule VAL MSE | Best-epoch online TRAIN MSE | Completed updates |
|---|---:|---:|---:|---:|---:|
| direct_B117 | 60 | 59 | 41055 | 47326.726 | 4975 |
| anchor_B119 | 120 | 80 | 41859.665 | 46841.551 | 9947 |
