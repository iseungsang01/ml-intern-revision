# B123 causal physics informed neural nowcasting

Causal neural sequence model with exact slowing-down ODE input; not a thermal-field PDE PINN or identified physical coefficients.

Exploratory reused TRAIN/VAL; one seed; conditional fixed-fit intervals omit selection/refit uncertainty.

Negative relative MSE change means lower error. No TEST evaluation.

| Model | Equal unit rule VAL MSE | Change vs raw soft % | Change vs fair GP fast % | All fits converged |
|---|---:|---:|---:|---|
| raw_soft | 53058.4 | +0.000 | +8.517 | True |
| filtered_soft | 52961 | -0.184 | +8.318 | True |
| raw_hard | 58875.3 | +10.963 | +20.414 | True |
| filtered_hard | 60772.4 | +14.539 | +24.294 | True |

## Within design paired contrasts

| Design | Contrast | MSE change % | Conditional 95% interval | Excludes zero |
|---|---|---:|---|---|
| V1_r2_k0 | filtered_soft_vs_raw_soft | +2.268 | [-0.279, +4.349] | False |
| V1_r2_k0 | filtered_hard_vs_raw_hard | -2.157 | [-3.863, -0.144] | True |
| V1_r2_k0 | raw_soft_vs_raw_hard | -9.746 | [-14.108, -4.155] | True |
| V1_r2_k0 | filtered_soft_vs_filtered_hard | -5.663 | [-8.424, -2.558] | True |
| V1_r2_k0 | raw_soft vs fair GP fast | +5.281 | [-1.855, +12.340] | False |
| V1_r2_k0 | filtered_soft vs fair GP fast | +7.669 | [-0.948, +16.356] | False |
| V1_r2_k0 | raw_hard vs fair GP fast | +16.649 | [+5.414, +28.281] | True |
| V1_r2_k0 | filtered_hard vs fair GP fast | +14.133 | [+4.489, +23.749] | True |
| V2_s1_k0 | filtered_soft_vs_raw_soft | -2.173 | [-3.824, -0.148] | True |
| V2_s1_k0 | filtered_hard_vs_raw_hard | +0.493 | [-0.733, +1.878] | False |
| V2_s1_k0 | raw_soft_vs_raw_hard | -8.225 | [-10.470, -6.609] | True |
| V2_s1_k0 | filtered_soft_vs_filtered_hard | -10.660 | [-13.540, -8.465] | True |
| V2_s1_k0 | raw_soft vs fair GP fast | +8.735 | [-0.051, +19.723] | False |
| V2_s1_k0 | filtered_soft vs fair GP fast | +6.372 | [-1.688, +15.923] | False |
| V2_s1_k0 | raw_hard vs fair GP fast | +18.480 | [+9.151, +29.706] | True |
| V2_s1_k0 | filtered_hard vs fair GP fast | +19.064 | [+9.695, +29.579] | True |
| V3_q3 | filtered_soft_vs_raw_soft | -1.177 | [-16.269, +4.765] | False |
| V3_q3 | filtered_hard_vs_raw_hard | +0.847 | [-2.109, +7.167] | False |
| V3_q3 | raw_soft_vs_raw_hard | -9.011 | [-17.117, +4.140] | False |
| V3_q3 | filtered_soft_vs_filtered_hard | -10.837 | [-19.504, -6.194] | True |
| V3_q3 | raw_soft vs fair GP fast | +12.240 | [+4.945, +37.166] | True |
| V3_q3 | filtered_soft vs fair GP fast | +10.919 | [+4.087, +37.401] | True |
| V3_q3 | raw_hard vs fair GP fast | +23.355 | [+14.223, +56.755] | True |
| V3_q3 | filtered_hard vs fair GP fast | +24.400 | [+12.437, +66.970] | True |
| V4a | filtered_soft_vs_raw_soft | +0.502 | [-1.548, +3.127] | False |
| V4a | filtered_hard_vs_raw_hard | +9.246 | [+3.601, +14.398] | True |
| V4a | raw_soft_vs_raw_hard | -11.540 | [-19.524, -3.204] | True |
| V4a | filtered_soft_vs_filtered_hard | -18.620 | [-24.451, -13.257] | True |
| V4a | raw_soft vs fair GP fast | +7.365 | [+5.729, +9.574] | True |
| V4a | filtered_soft vs fair GP fast | +7.904 | [+4.205, +12.020] | True |
| V4a | raw_hard vs fair GP fast | +21.372 | [+9.251, +36.402] | True |
| V4a | filtered_hard vs fair GP fast | +32.594 | [+20.395, +47.684] | True |

Four validation designs equally reported; no cross-design aggregate confidence interval.
Age-gated anchor and soft correction also differ in gradient scale; not a pure noise ablation.
Filtered bank timescales are literature-informed fixed approximations, not measured local slowing-down times.
Inputs are real voltages and injected power; no calibrated Te/ne/local ion-heating fields.
Support restricted to frozen B122 VAL and retrospectively complete eligible NBI segments; comparator uses internal TRAIN-only GP+fast.
