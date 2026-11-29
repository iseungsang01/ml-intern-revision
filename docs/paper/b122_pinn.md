# B122 neural PINN TRAIN/VAL pilot

Exploratory reused TRAIN/VAL, one seed per unit, fixed-fit pointwise conditional intervals; no TEST or physics identification.

Negative percentage means lower MSE. R1/R2 are predeclared descriptive gates, not independent TEST findings.

| Model | Equal-unit/rule VAL MSE | Change vs no-physics NN (%) | Change vs TRAIN-only GP+fast (%) | All fits converged |
|---|---:|---:|---:|---|
| control | 66585.4 | +0.000 | +36.183 | True |
| positive | 65158.3 | -2.143 | +33.264 | True |
| relaxation | 68999.1 | +3.625 | +41.119 | True |
| rate | 66585.4 | +0.000 | +36.183 | True |
| heating | 69116.1 | +3.801 | +41.359 | True |
| combined | 68853.6 | +3.406 | +40.822 | True |

## Per-unit conditional intervals

| Unit | Kind | MSE change vs NN [95% cluster] (%) | MSE change vs TRAIN-only GP+fast [95% cluster] (%) |
|---|---|---|---|
| V1_r2_k0 | control | +0.000 [+0.000, +0.000] | +39.268 [+24.274, +54.551] |
| V1_r2_k0 | positive | +2.171 [-1.760, +6.704] | +42.291 [+27.491, +59.093] |
| V1_r2_k0 | relaxation | +9.850 [+2.240, +18.685] | +52.986 [+39.297, +66.873] |
| V1_r2_k0 | rate | +0.000 [+0.000, +0.000] | +39.268 [+24.274, +54.551] |
| V1_r2_k0 | heating | +12.561 [+3.995, +22.214] | +56.761 [+41.095, +73.278] |
| V1_r2_k0 | combined | +10.015 [+1.840, +18.865] | +53.216 [+39.747, +66.569] |
| V2_s1_k0 | control | +0.000 [+0.000, +0.000] | +30.263 [+16.587, +48.248] |
| V2_s1_k0 | positive | +0.038 [-3.467, +3.541] | +30.313 [+13.952, +52.836] |
| V2_s1_k0 | relaxation | +14.024 [+9.365, +18.996] | +48.532 [+32.650, +67.476] |
| V2_s1_k0 | rate | +0.000 [+0.000, +0.000] | +30.263 [+16.587, +48.248] |
| V2_s1_k0 | heating | +13.455 [+8.594, +18.830] | +47.790 [+32.294, +65.733] |
| V2_s1_k0 | combined | +14.787 [+9.735, +19.968] | +49.526 [+34.255, +67.982] |
| V3_q3 | control | +0.000 [+0.000, +0.000] | +43.061 [+33.590, +78.743] |
| V3_q3 | positive | -6.187 [-10.154, +3.552] | +34.209 [+21.650, +81.368] |
| V3_q3 | relaxation | -5.727 [-11.411, +6.521] | +34.868 [+24.901, +70.945] |
| V3_q3 | rate | +0.000 [+0.000, +0.000] | +43.061 [+33.590, +78.743] |
| V3_q3 | heating | -5.384 [-10.217, +4.777] | +35.358 [+26.141, +67.632] |
| V3_q3 | combined | -5.867 [-17.269, +13.901] | +34.667 [+23.017, +81.977] |
| V4a | control | +0.000 [+0.000, +0.000] | +33.039 [+28.769, +38.804] |
| V4a | positive | -2.587 [-5.231, +3.463] | +29.597 [+27.126, +35.629] |
| V4a | relaxation | +1.567 [-2.747, +6.404] | +35.124 [+25.569, +47.601] |
| V4a | rate | +0.000 [+0.000, +0.000] | +33.039 [+28.769, +38.804] |
| V4a | heating | +0.656 [-5.758, +7.768] | +33.911 [+21.710, +49.494] |
| V4a | combined | +0.513 [-3.538, +6.013] | +33.722 [+24.695, +45.038] |

VAL reused for checkpoint selection; intervals omit selection/refit uncertainty.
GP reference is B105 internal-TRAIN specialized GP+fast on identical VAL rows, not incumbent outer-fit or TEST.
Invalid NBI files excluded; common anchored support differs from full campaign.
Conditional trajectory derivative holds the observed decision-prefix context fixed; reduced energy hypothesis, not a full transport PDE.

No physical geometry, transport coefficient, calibrated electron temperature or causal NBI heating identification is established.
