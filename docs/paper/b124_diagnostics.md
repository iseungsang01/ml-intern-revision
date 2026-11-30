# Stored neural training and GP comparison diagnosis

Post-B123 exploratory diagnosis; hypotheses informed by already inspected stored histories, shared-GP readout preregistered before calculation.

| Design | Model | Best / stop epoch | Final LR | VAL final vs selected best % |
|---|---|---:|---:|---:|
| V1_r2_k0 | filtered_hard | 107 / 135 | 1e-05 | +0.500 |
| V1_r2_k0 | filtered_soft | 59 / 100 | 1e-05 | +0.682 |
| V1_r2_k0 | raw_hard | 81 / 115 | 1e-05 | +0.233 |
| V1_r2_k0 | raw_soft | 102 / 124 | 1e-05 | +0.594 |
| V2_s1_k0 | filtered_hard | 84 / 118 | 1e-05 | +0.537 |
| V2_s1_k0 | filtered_soft | 113 / 129 | 1e-05 | +0.152 |
| V2_s1_k0 | raw_hard | 83 / 111 | 1e-05 | +0.184 |
| V2_s1_k0 | raw_soft | 85 / 107 | 1e-05 | +0.395 |
| V3_q3 | filtered_hard | 20 / 100 | 1e-05 | +33.571 |
| V3_q3 | filtered_soft | 14 / 100 | 1e-05 | +14.805 |
| V3_q3 | raw_hard | 26 / 100 | 1e-05 | +26.671 |
| V3_q3 | raw_soft | 7 / 100 | 1e-05 | +13.602 |
| V4a | filtered_hard | 10 / 100 | 1e-05 | +1.770 |
| V4a | filtered_soft | 8 / 100 | 1e-05 | +5.688 |
| V4a | raw_hard | 87 / 121 | 1e-05 | +0.587 |
| V4a | raw_soft | 7 / 100 | 1e-05 | +6.222 |

## Shared and specialized GP on identical rows

| Design | Comparison | MSE change % | Conditional 95% interval | Excludes zero |
|---|---|---:|---|---|
| V1_r2_k0 | raw_soft_vs_GP_shared | +4.332 | [-0.951, +8.955] | False |
| V1_r2_k0 | filtered_soft_vs_GP_shared | +6.699 | [-0.285, +12.721] | False |
| V1_r2_k0 | GP_shared_vs_GP_specialized | +0.909 | [-1.561, +3.795] | False |
| V2_s1_k0 | raw_soft_vs_GP_shared | +5.758 | [-1.110, +14.395] | False |
| V2_s1_k0 | filtered_soft_vs_GP_shared | +3.459 | [-2.887, +10.847] | False |
| V2_s1_k0 | GP_shared_vs_GP_specialized | +2.816 | [-0.360, +5.761] | False |
| V3_q3 | raw_soft_vs_GP_shared | +11.423 | [+2.942, +43.176] | True |
| V3_q3 | filtered_soft_vs_GP_shared | +10.112 | [+2.146, +43.204] | True |
| V3_q3 | GP_shared_vs_GP_specialized | +0.733 | [-5.249, +2.159] | False |
| V4a | raw_soft_vs_GP_shared | +7.050 | [+3.457, +12.258] | True |
| V4a | filtered_soft_vs_GP_shared | +7.588 | [+2.222, +14.150] | True |
| V4a | GP_shared_vs_GP_specialized | +0.294 | [-2.257, +2.165] | False |

Online TRAIN losses change rule assignments and weights during the epoch; they are not fixed-TRAIN reevaluations.
Late VAL deterioration is consistent with generalization failure, not proof of a unique cause or a globally optimal optimizer.
Shared vs specialized GP are both reported; neither replaces the paper reference after seeing results.
