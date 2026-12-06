# B124 stable state and exposure observation ablation

Positive contractive scalar-state neural observer and forward 10ms exposure hypothesis; not calibrated thermal PDE coefficients.

Exploratory reused TRAIN/VAL; one seed; conditional fixed-fit intervals omit selection/refit uncertainty.

Negative relative MSE change means lower error. No TEST evaluation.

| Model | Equal unit rule VAL MSE | Change vs direct % | Change vs fair GP fast % | All fits converged |
|---|---:|---:|---:|---|
| direct | 52961 | +0.000 | +8.318 | True |
| stable_instant | 54200.2 | +2.340 | +10.852 | True |
| stable_exposure | 52256.7 | -1.330 | +6.877 | True |

## Within design paired contrasts

| Design | Contrast | MSE change % | Conditional 95% interval | Excludes zero |
|---|---|---:|---|---|
| V1_r2_k0 | stable_instant_vs_direct | +6.537 | [+0.310, +13.392] | True |
| V1_r2_k0 | stable_exposure_vs_stable_instant | -7.428 | [-12.736, -3.011] | True |
| V1_r2_k0 | stable_exposure_vs_direct | -1.376 | [-4.749, +1.823] | False |
| V1_r2_k0 | GP_mixture_vs_GP_fair | +0.909 | [-1.561, +3.795] | False |
| V1_r2_k0 | direct vs fair GP fast | +7.669 | [-0.892, +16.343] | False |
| V1_r2_k0 | direct vs shared GP fast | +6.699 | [-0.285, +12.721] | False |
| V1_r2_k0 | stable_instant vs fair GP fast | +14.707 | [+4.399, +24.728] | True |
| V1_r2_k0 | stable_instant vs shared GP fast | +13.674 | [+4.628, +21.585] | True |
| V1_r2_k0 | stable_exposure vs fair GP fast | +6.187 | [-2.730, +14.373] | False |
| V1_r2_k0 | stable_exposure vs shared GP fast | +5.231 | [-1.974, +10.833] | False |
| V2_s1_k0 | stable_instant_vs_direct | -1.914 | [-8.581, +6.151] | False |
| V2_s1_k0 | stable_exposure_vs_stable_instant | -2.016 | [-6.252, +1.640] | False |
| V2_s1_k0 | stable_exposure_vs_direct | -3.892 | [-8.634, -0.031] | True |
| V2_s1_k0 | GP_mixture_vs_GP_fair | +2.816 | [-0.360, +5.761] | False |
| V2_s1_k0 | direct vs fair GP fast | +6.372 | [-1.695, +16.079] | False |
| V2_s1_k0 | direct vs shared GP fast | +3.459 | [-2.887, +10.847] | False |
| V2_s1_k0 | stable_instant vs fair GP fast | +4.336 | [-3.730, +11.378] | False |
| V2_s1_k0 | stable_instant vs shared GP fast | +1.479 | [-7.425, +7.821] | False |
| V2_s1_k0 | stable_exposure vs fair GP fast | +2.233 | [-6.394, +11.893] | False |
| V2_s1_k0 | stable_exposure vs shared GP fast | -0.567 | [-9.469, +7.298] | False |
| V3_q3 | stable_instant_vs_direct | +0.541 | [-2.654, +9.072] | False |
| V3_q3 | stable_exposure_vs_stable_instant | -3.159 | [-5.361, +1.243] | False |
| V3_q3 | stable_exposure_vs_direct | -2.635 | [-7.832, +10.144] | False |
| V3_q3 | GP_mixture_vs_GP_fair | +0.733 | [-5.249, +2.159] | False |
| V3_q3 | direct vs fair GP fast | +10.919 | [+4.116, +36.075] | True |
| V3_q3 | direct vs shared GP fast | +10.112 | [+2.146, +43.204] | True |
| V3_q3 | stable_instant vs fair GP fast | +11.519 | [+1.962, +47.895] | True |
| V3_q3 | stable_instant vs shared GP fast | +10.707 | [-0.146, +55.909] | False |
| V3_q3 | stable_exposure vs fair GP fast | +7.996 | [-3.344, +48.771] | False |
| V3_q3 | stable_exposure vs shared GP fast | +7.210 | [-5.356, +56.787] | False |
| V4a | stable_instant_vs_direct | +3.965 | [-1.455, +10.772] | False |
| V4a | stable_exposure_vs_stable_instant | -2.702 | [-4.882, -0.582] | True |
| V4a | stable_exposure_vs_direct | +1.156 | [-2.033, +5.576] | False |
| V4a | GP_mixture_vs_GP_fair | +0.294 | [-2.257, +2.165] | False |
| V4a | direct vs fair GP fast | +7.904 | [+4.205, +12.020] | True |
| V4a | direct vs shared GP fast | +7.588 | [+2.222, +14.150] | True |
| V4a | stable_instant vs fair GP fast | +12.182 | [+3.177, +22.872] | True |
| V4a | stable_instant vs shared GP fast | +11.853 | [+1.023, +25.709] | True |
| V4a | stable_exposure vs fair GP fast | +9.151 | [+2.569, +17.063] | True |
| V4a | stable_exposure vs shared GP fast | +8.831 | [+0.429, +19.571] | True |

Four validation designs equally reported; no cross-design aggregate confidence interval.
M and tau are learned from observed prefixes without predicted-U feedback; conditional scalar-state flow is contractive, not the whole input-to-output map.
Uniform 10ms temperature averaging with future forcing held at the present value is a declared CES-report approximation, not verified spectral physics.
The exposure readout uses current M/tau while instantaneous U uses previous-interval forcing; their contrast also includes current-input feedthrough.
Learned positive response times are effective model parameters, not measured collisional or transport times.
Inputs are real voltages and injected power; no calibrated Te/ne/local ion-heating fields.
Support restricted to frozen B122 VAL and retrospectively complete eligible NBI segments; comparator uses internal TRAIN-only GP+fast.
