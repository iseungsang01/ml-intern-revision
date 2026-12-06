# B121: TRAIN data and geometry audit for neural PINNs

Registered TRAIN-only diagnostics; no predictive fit, VAL selection or TEST readout. All four units listed; none primary.

| Unit | TRAIN context rows | Observed F | Nonpositive F | Normal-step absolute dF/dt median / q99 (eV/s) | NBI normal pairs | Small-dP fraction |
|---|---:|---:|---:|---|---:|---:|
| V1_r2_k0 | 170239 | 156007 | 0 | 4411.82 / 88136.2 | 66683 | 0.740294 |
| V2_s1_k0 | 160719 | 146168 | 0 | 4544.78 / 81502.5 | 59319 | 0.735700 |
| V3_q3 | 137876 | 129422 | 0 | 3779.42 / 54371.2 | 54224 | 0.755865 |
| V4a | 149899 | 140764 | 0 | 3801.91 / 54761.1 | 55583 | 0.757066 |

Relative channel topology: {"BES_0105": [1, 5], "BES_0106": [1, 6], "BES_0107": [1, 7], "BES_0205": [2, 5], "BES_0206": [2, 6], "BES_0207": [2, 7], "BES_0305": [3, 5], "BES_0306": [3, 6], "BES_0307": [3, 7], "ECEI_GT1103": [11, 3], "ECEI_GT1203": [12, 3], "ECEI_GT1303": [13, 3], "ECEI_GT1403": [14, 3]}.
Channel indices supply a neighborhood prior. They do not identify physical coordinates, calibrated Te/ne, radial transport or heat-exchange coefficients.
Unknown metric scale admits r -> a*r+b, chi -> a^2*chi; covariance/PCA does not remove this ambiguity. Per-shot TF/LO/optics/BES coordinates/equilibrium/calibration would change this assessment.

Derivative statistics mix real change and CES report noise. A slope penalty is a tested regularizer, not an established physical bound. Injected NBI power is not local ion heating; simultaneous correlations are descriptive.

Next neural pilot must directly train a neural trajectory predictor with autodifferentiated equation residuals, a matched no-physics network, individual constraints and a fixed combination. A low-order fitted ODE alone is not that test.

Sources: https://arxiv.org/abs/2009.05005 ; https://doi.org/10.1016/j.jcp.2018.10.045 ; local geometry index and source excerpts. Full generated values/source hashes are in b121_feasibility.json.
