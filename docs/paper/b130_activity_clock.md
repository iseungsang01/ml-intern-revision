# B130 activity-clock GP readout

Exploratory reused VAL; reported F; four designs equally weighted; seven rules equally weighted. No TEST. Fixed original per-query GP parameters; not a refitted warped GP or identified transport law.

Joint shot-cluster resampling across all cells retains shared cluster weights across designs; equal-cell MSE recomputed in each draw. Conditional fixed-fit intervals omit selection/refit uncertainty; no multiplicity adjustment.

Independent dense replay: PASS. Bootstrap intervals and neighbour/parameter selection are outside independent replay scope.

| Scope | Contrast | MSE change % | 95% interval | Excludes zero |
|---|---|---:|---|---|
| all | Ga_vs_G0 | +1.0996 | [+0.4729, +1.7935] | True |
| all | Ga_vs_Gc | -0.1192 | [-0.2611, -0.0224] | True |
| all | Ha_vs_H0 | -0.2340 | [-0.2974, -0.1521] | True |
| all | Ha_vs_Hc | -0.0113 | [-0.0176, -0.0027] | True |
| all | Ga_vs_TX | +48.4853 | [+29.4060, +90.1763] | True |
| all | Ha_vs_TX | +101.8126 | [+83.4465, +138.7171] | True |
| V1_r2_k0 | Ga_vs_G0 | +1.7182 | [+0.9689, +2.4095] | True |
| V1_r2_k0 | Ga_vs_Gc | -0.0663 | [-0.2758, +0.2246] | False |
| V1_r2_k0 | Ha_vs_H0 | -0.1604 | [-0.2508, -0.0907] | True |
| V1_r2_k0 | Ha_vs_Hc | -0.0094 | [-0.0297, +0.0158] | False |
| V1_r2_k0 | Ga_vs_TX | +72.1227 | [+41.6144, +107.1635] | True |
| V1_r2_k0 | Ha_vs_TX | +144.2150 | [+106.6894, +182.6655] | True |
| V2_s1_k0 | Ga_vs_G0 | +1.7544 | [+0.4108, +2.7617] | True |
| V2_s1_k0 | Ga_vs_Gc | -0.1549 | [-0.3064, -0.0025] | True |
| V2_s1_k0 | Ha_vs_H0 | -0.1212 | [-0.2581, -0.0073] | True |
| V2_s1_k0 | Ha_vs_Hc | -0.0117 | [-0.0211, +0.0004] | False |
| V2_s1_k0 | Ga_vs_TX | +84.3261 | [+40.1979, +135.7523] | True |
| V2_s1_k0 | Ha_vs_TX | +127.1327 | [+91.6493, +163.7247] | True |
| V3_q3 | Ga_vs_G0 | +0.8052 | [+0.1092, +2.3563] | True |
| V3_q3 | Ga_vs_Gc | -0.1258 | [-0.3631, -0.0340] | True |
| V3_q3 | Ha_vs_H0 | -0.3421 | [-0.4459, -0.1695] | True |
| V3_q3 | Ha_vs_Hc | -0.0172 | [-0.0205, -0.0132] | True |
| V3_q3 | Ga_vs_TX | +33.5653 | [+4.0416, +147.8057] | True |
| V3_q3 | Ha_vs_TX | +76.9966 | [+51.2878, +176.7063] | True |
| V4a | Ga_vs_G0 | +0.2382 | [+0.0051, +0.4332] | True |
| V4a | Ga_vs_Gc | -0.1224 | [-0.3164, -0.0633] | True |
| V4a | Ha_vs_H0 | -0.3021 | [-0.3836, -0.2114] | True |
| V4a | Ha_vs_Hc | -0.0081 | [-0.0148, +0.0003] | False |
| V4a | Ga_vs_TX | +23.3730 | [+15.8672, +31.2348] | True |
| V4a | Ha_vs_TX | +79.9277 | [+63.6536, +97.8631] | True |
| all_D10 | Ga_vs_G0 | +2.2668 | [+0.0680, +5.9415] | True |
| all_D10 | Ga_vs_Gc | -0.2139 | [-1.4684, +0.5293] | False |
| all_D10 | Ha_vs_H0 | -2.2252 | [-2.5064, -1.8329] | True |
| all_D10 | Ha_vs_Hc | -0.0597 | [-0.1101, +0.0229] | False |
| all_D10 | Ga_vs_TX | +23.8755 | [+16.6194, +38.3727] | True |
| all_D10 | Ha_vs_TX | +81.9138 | [+71.5333, +99.3671] | True |

## Fixed exploratory continuation gates

{
  "Ga": {
    "activity_specific": true,
    "vs_TX": false,
    "D10_one_percent_noninferiority": false,
    "continue_candidate": false
  },
  "Ha": {
    "activity_specific": true,
    "vs_TX": false,
    "D10_one_percent_noninferiority": true,
    "continue_candidate": false
  }
}

Negative MSE change denotes lower MSE. No algorithm novelty, transport identification, calibrated uncertainty or latency claim. Failure applies to this fixed activity/strength/frozen-parameter experiment only.
