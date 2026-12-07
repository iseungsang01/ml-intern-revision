# Supplementary material: temporal information for CES-free Ti estimation

## S1. Scope and reproducibility

**Interval colours:** negative throughout; positive throughout; includes zero.

This supplement accompanies the main article's zero-current-discharge-CES task. All tables are generated from audited aggregate reports. No model is fitted, prediction generated, observation rescored or bootstrap repeated by the manuscript build. Four stored validation units are reported equally. The broader design labels do not imply that every fold or rolling origin was rerun. Training, normalization, score eligibility and segment boundaries follow the frozen implementation. CES reports are supervision and scoring references, never inputs in the ZERO regime.

For exact code reproduction, the shared input interface has 35 slots. Only normalized BES/ECEI and the intersample clock are active; reserved CES, Mirnov and anchor positions are fixed to zero. The main architecture diagram shows the mathematically equivalent active-feature subspace. A separate inherited output head is unused. Neither interface artifact changes the stated input information or the reported temperature readout.

Scientific batches B148 through B152 were preregistered before their own execution, after earlier internal-validation findings were available. Their reports preserve source hashes and independent recomputation checks. This procedural registration does not make reused validation data an untouched confirmatory sample. All intervals are conditional on fitted models and observed validation groups; model-selection, refitting and multiplicity uncertainty are not included.

## S2. Frozen-backbone correction controls

The stored TCN is held fixed. A constant offset, a ridge residual readout, the readout augmented with causal exponential sensor states, and a discharge-balanced readout are fitted on TRAIN. The exponential states use time constants 0.1, 1, 5 s and initialize from the initial sensor value at each original segment boundary. A cluster-based internal calibration subset selects ridge regularization and the prespecified correction rule; the final correction is refitted on TRAIN. The backbone has already seen the entire outer TRAIN set, including calibration groups. These are conditional adaptations, not whole-pipeline out-of-fold fits.

**Table S1.** MSE changes (%) relative to the unchanged stored TCN, with paired 95% intervals and explicit zero status. Correction choice is not made separately after inspecting each evaluation design.

| Design | Offset | Residual readout | Readout + slow state | Balanced readout | TRAIN-selected |
|---|---|---|---|---|---|
| V1 | -0.07% [-0.27, +0.19]; includes zero | -0.24% [-1.26, +0.59]; includes zero | -0.56% [-1.60, +0.38]; includes zero | -0.70% [-3.42, +1.59]; includes zero | -0.07% [-0.27, +0.19]; includes zero |
| V2 | -0.13% [-0.85, +1.00]; includes zero | -1.62% [-2.71, +0.04]; includes zero | -1.68% [-2.97, +0.20]; includes zero | +0.23% [-1.43, +2.73]; includes zero | -0.13% [-0.85, +1.00]; includes zero |
| V3 | +0.08% [-0.06, +0.15]; includes zero | +3.78% [+1.41, +7.46]; excludes zero | -3.27% [-5.55, +1.04]; includes zero | -1.29% [-2.38, +8.54]; includes zero | -3.27% [-5.55, +1.04]; includes zero |
| V4 | +0.25% [-0.76, +0.87]; includes zero | +2.01% [-1.33, +5.98]; includes zero | +1.09% [-2.56, +5.84]; includes zero | +1.15% [-0.87, +3.22]; includes zero | +0.00% [+0.00, +0.00]; includes zero |

The slow-state residual correction has a zero-containing interval in every design. The TRAIN-selected rule also has a zero-containing interval in every design. The residual readout in the rolling-origin unit changes MSE by +3.78% [+1.41, +7.46], excluding zero toward larger error. This finding applies to frozen-backbone residual adaptation. It does not contradict a sensor-history contribution in a separately trained absolute-temperature model.

## S3. Continuation routes and endpoints

**Training routes.** Epochs below describe temperature adaptation or additional optimization, not the total lifetime of a pretrained model. The reported endpoint set is fixed across designs. The comparison is not an equal-compute architecture benchmark.

| Estimator | Initialization | Temperature-training epochs |
|---|---|---|
| TCN | TRAIN-fitted temporal model | 24 adaptation |
| LSTM-short | TRAIN-fitted temporal model | 8 adaptation |
| LSTM-adapted | TRAIN-fitted temporal model | 24 adaptation |
| TCN-long | Representative TCN | 8, 16, 32, 64 additional |
| LSTM-long | Adapted LSTM | 8, 16, 32, 64 additional |
| Mixer | Random initialization | 16, 32, 64, 128 |

TCN and LSTM continuation routes include ordinary and discharge-balanced losses. TCN controls also include a sensor-summary branch and a capacity-matched branch receiving zeros. The existing normalization, targets, scoring rows and initialization boundaries are retained. Endpoint columns are in their registered increasing order; they are not selected from evaluation error.

**Table S2.** RMSE (eV), point [95% interval], for every registered continuation endpoint. Route names identify the frozen source configurations. Endpoint values and full configuration hashes are retained in the B149 report and registration.

| Design | Route | Epoch 8 | Epoch 16 | Epoch 32 | Epoch 64 |
|---|---|---|---|---|---|
| V1 | TCN continue | 269.9 [216.3, 334.4] | 270.9 [216.6, 336.2] | 270.6 [216.8, 335.6] | 269.8 [216.5, 334.5] |
| V1 | TCN balanced | 267.6 [214.9, 331.5] | 270.0 [216.9, 335.2] | 270.8 [218.2, 335.7] | 271.3 [219.2, 336.1] |
| V1 | TCN current branch | 269.9 [216.3, 334.3] | 270.9 [216.6, 336.2] | 270.6 [216.8, 335.6] | 269.8 [216.4, 334.5] |
| V1 | TCN slow branch | 269.7 [216.2, 334.0] | 270.5 [216.4, 335.6] | 270.1 [216.6, 334.7] | 269.2 [216.1, 333.5] |
| V1 | lstm continue | 295.5 [237.0, 373.5] | 293.5 [234.9, 371.2] | 291.6 [233.1, 369.4] | 290.2 [232.3, 366.8] |
| V1 | lstm balanced | 295.0 [236.8, 372.2] | 294.3 [235.7, 371.8] | 291.9 [233.8, 369.2] | 290.4 [233.0, 366.7] |
| V2 | TCN continue | 277.2 [226.8, 337.1] | 275.0 [224.6, 334.8] | 273.2 [224.1, 331.6] | 272.1 [223.0, 330.1] |
| V2 | TCN balanced | 277.3 [227.0, 337.6] | 276.1 [225.4, 336.7] | 274.3 [224.4, 333.9] | 273.9 [223.8, 333.2] |
| V2 | TCN current branch | 277.2 [226.8, 337.2] | 275.0 [224.6, 334.9] | 273.2 [224.1, 331.7] | 272.1 [223.0, 330.2] |
| V2 | TCN slow branch | 277.1 [226.7, 337.1] | 274.8 [224.5, 334.7] | 273.0 [223.8, 331.3] | 271.8 [222.8, 329.8] |
| V2 | lstm continue | 293.9 [224.9, 376.7] | 293.1 [224.0, 376.0] | 292.5 [224.7, 374.3] | 292.1 [224.8, 373.2] |
| V2 | lstm balanced | 293.2 [225.6, 374.4] | 292.7 [225.4, 373.7] | 292.3 [226.0, 372.0] | 292.1 [226.2, 371.1] |
| V3 | TCN continue | 428.0 [300.7, 450.7] | 424.6 [301.8, 447.1] | 415.0 [299.1, 436.7] | 409.6 [294.8, 432.5] |
| V3 | TCN balanced | 423.5 [307.6, 444.6] | 422.5 [311.2, 443.2] | 412.9 [313.9, 431.4] | 407.0 [312.6, 424.4] |
| V3 | TCN current branch | 428.0 [300.8, 450.8] | 424.6 [301.7, 447.1] | 415.0 [299.0, 436.8] | 409.6 [294.7, 432.6] |
| V3 | TCN slow branch | 426.9 [300.3, 449.4] | 422.3 [301.0, 443.9] | 411.7 [297.4, 431.9] | 406.0 [293.3, 425.9] |
| V3 | lstm continue | 380.0 [309.7, 459.4] | 372.7 [314.4, 453.3] | 363.4 [313.0, 444.1] | 361.2 [311.0, 447.2] |
| V3 | lstm balanced | 376.7 [314.9, 453.9] | 374.7 [316.0, 457.1] | 365.3 [316.3, 451.8] | 364.2 [315.4, 454.2] |
| V4 | TCN continue | 325.9 [308.6, 355.9] | 324.3 [303.8, 359.8] | 330.8 [314.5, 357.5] | 328.7 [310.7, 359.1] |
| V4 | TCN balanced | 321.7 [302.8, 353.2] | 321.0 [300.9, 354.4] | 326.8 [309.5, 356.0] | 326.2 [306.6, 359.3] |
| V4 | TCN current branch | 325.9 [308.7, 355.9] | 324.4 [303.9, 359.8] | 330.8 [314.5, 357.5] | 328.6 [310.6, 359.0] |
| V4 | TCN slow branch | 325.8 [308.4, 355.9] | 323.9 [303.1, 359.8] | 330.0 [313.8, 357.6] | 327.7 [309.2, 358.8] |
| V4 | lstm continue | 360.5 [324.5, 420.9] | 356.9 [316.4, 423.0] | 350.3 [304.9, 423.0] | 342.3 [302.4, 417.1] |
| V4 | lstm balanced | 357.3 [328.4, 415.2] | 352.0 [318.4, 416.7] | 343.5 [305.2, 415.3] | 341.9 [303.0, 414.5] |

The main article's LSTM-short uses 8 adaptation epochs. The representative TCN and adapted LSTM use 24 and 24 epochs, respectively, from TRAIN-fitted temporal initializations. The long routes below extend the corresponding fitted temporal models. Their fixed endpoints are reported together; differences do not identify training duration alone because initialization and schedules also differ.

**Table S3.** TSMixer-style model RMSE (eV), point [95% interval], at every registered endpoint in increasing training order. It is a time/channel MLP adaptation for the present scalar task, not a reproduction of a published forecasting benchmark.

| Design | Epoch 16 | Epoch 32 | Epoch 64 | Epoch 128 |
|---|---|---|---|---|
| V1 | 268.7 [213.2, 340.3] | 256.8 [205.6, 324.9] | 261.3 [207.4, 333.2] | 260.4 [209.1, 328.6] |
| V2 | 279.8 [227.3, 342.1] | 281.4 [228.4, 341.7] | 271.9 [218.2, 335.0] | 273.6 [220.1, 336.6] |
| V3 | 479.0 [334.4, 620.4] | 424.3 [324.2, 559.3] | 411.0 [361.8, 500.0] | 415.6 [371.4, 489.2] |
| V4 | 337.0 [321.3, 354.2] | 336.1 [320.5, 347.7] | 348.2 [322.4, 356.0] | 346.6 [319.1, 353.7] |

## S4. Fixed and learned mixtures

The mixture experts are the ordinary continued TCN and LSTM from B149 and the terminal Mixer from B150. The half mixture averages TCN and Mixer. The uniform mixture uses equal weights across available experts. A constant simplex rule and a neural softmax gate are fitted on TRAIN with internal calibration and refit. Their fitting does not include evaluation-discharge CES. Experts were fitted on all outer TRAIN, including the gate-calibration groups, so the internal calibration is conditional stacking, not whole-pipeline cross fitting.

**Table S4.** Zero-CES RMSE (eV), point [95% interval]. All models are paired within a design. These TCN and LSTM experts are the B149 checkpoints, not the earlier models in main table 2.

| Design | TCN | LSTM | Mixer | Half | Uniform | Gate |
|---|---|---|---|---|---|---|
| V1 | 269.8 [216.6, 335.5] | 290.2 [232.5, 368.2] | 260.4 [209.3, 329.0] | 252.5 [201.7, 319.1] | 254.3 [202.3, 324.0] | 257.9 [206.9, 326.9] |
| V2 | 272.1 [222.1, 330.5] | 292.1 [224.1, 372.7] | 273.6 [219.5, 337.7] | 263.1 [210.9, 323.8] | 265.7 [208.7, 332.4] | 271.8 [217.2, 336.1] |
| V3 | 409.6 [294.4, 432.5] | 361.2 [310.7, 446.9] | 415.6 [371.7, 489.4] | 395.9 [325.5, 448.7] | 373.7 [307.1, 437.8] | 410.2 [367.8, 482.2] |
| V4 | 328.7 [310.7, 359.0] | 342.3 [302.4, 417.1] | 346.6 [319.1, 353.7] | 322.2 [309.1, 344.4] | 318.2 [294.3, 357.5] | 340.7 [318.4, 346.1] |

The ZERO paired tests compare mixtures with the concurrent experts. They do not establish superiority to every previously evaluated checkpoint. In particular, the older rolling-origin LSTM and the earlier later-block TCN remain relevant. A comparison to those versions requires a separately fixed common-support analysis rather than borrowing intervals from another contrast.

### S4.1. Separate CES-history-available regime

ALL_CES adds a shared GP plus gradient-boosting estimator conditioned only on strictly past allowed actual CES. That estimator predicts an absolute level with the GP and corrects its residual using causal fast features. This is an additional information regime. Its error must not be used as a same-input comparator for a CES-free virtual diagnostic.

**Table S5.** ALL_CES RMSE (eV), point [95% interval]. These results assess a separate history-available operating condition. They are not evidence that corrected CES is available in a live KSTAR discharge.

| Design | GP+fast | Half TCN-Mixer | Uniform | Neural gate |
|---|---|---|---|---|
| V1 | 166.9 [130.9, 219.2] | 252.5 [201.9, 319.0] | 218.6 [174.3, 278.7] | 221.2 [175.6, 283.2] |
| V2 | 172.5 [141.1, 205.0] | 263.1 [211.6, 324.6] | 229.0 [184.2, 280.7] | 229.1 [185.5, 279.5] |
| V3 | 178.0 [126.6, 222.3] | 395.9 [326.4, 448.0] | 304.6 [260.6, 343.3] | 376.3 [342.9, 434.6] |
| V4 | 215.7 [191.4, 258.2] | 322.2 [309.5, 344.4] | 276.0 [254.7, 311.5] | 320.1 [306.8, 328.2] |

The ALL_CES mixtures do not establish an improvement over the GP+fast expert. This result neither invalidates the zero-CES mixtures nor authorizes transferring performance claims between the two operating conditions.

## S5. Predictive distributions and Mirnov controls

Variance-only models share an identical fixed B149 TCN mean. BE uses BES and ECEI; BEMC adds Mirnov. Positive variance heads are fitted by Gaussian negative log likelihood, then separately scaled on the registered TRAIN calibration subset. Reported coverage uses the CES report as the reference. It is not coverage of an independently known thermodynamic temperature.

**Table S6.** Nominal 95% interval width, its Mirnov-minus-BE difference with zero status, and calibrated joint-ensemble coverage. Each entry gives point [95% cluster interval]. The ensemble consists of independently trained readout heads sharing one frozen TCN, not independent full-backbone fits.

| Design | BE width (eV) | BE+Mirnov width (eV) | Width difference (eV) | Ensemble coverage (%) |
|---|---|---|---|---|
| V1 | 730.20 [638.26, 881.83] | 728.90 [637.24, 880.06] | -1.29 [-2.35, -0.51]; yes | 90.11 [84.88, 94.25] |
| V2 | 719.28 [630.82, 835.71] | 719.64 [631.00, 836.20] | 0.37 [-0.40, 1.14]; no | 88.54 [83.69, 92.31] |
| V3 | 917.12 [844.88, 1167.15] | 914.09 [840.06, 1190.11] | -3.03 [-10.88, 28.00]; no | 76.79 [70.28, 90.72] |
| V4 | 672.05 [649.22, 699.03] | 721.20 [696.17, 749.05] | 49.15 [46.95, 50.22]; yes | 85.46 [78.68, 89.05] |

Coverage is below nominal in every evaluated design for the variance-only heads and the readout ensemble. A favourable NLL change in one design therefore cannot establish reliable nominal coverage. Wider distributions can improve likelihood or coverage without adding temperature-mean information. Fixed-mean Mirnov tests do not determine whether Mirnov would improve the point predictor when allowed to change its mean.

The initial ensemble variance computation was rejected by the original independent audit because float32 cancellation exceeded the registered tolerance in a small subset. A prospectively registered centered float64 readout recomputed the same algebraic mixture variance, preserving individual fitted means and variances. The unchanged audit tolerance then passed. No model refit was used to repair the numerical readout; the rejected output and source provenance remain retained.

## S6. Evidence scope

| Scientific question | Existing evidence | Remaining boundary |
|---|---|---|
| No current-shot CES, including initialization | Completed baseline and neural replay | Retained segments, not certified whole-shot continuity |
| Temporal summaries beyond snapshots | Completed same-family ridge and matched TCN branch controls | Not a unique physical relaxation time |
| BES/ECEI predictive complementarity | Same-family ridge sensor removals | A matched neural modality comparison is a separate question |
| Continued optimization and alternate temporal structure | Completed TCN/LSTM continuation and Mixer | No globally optimal architecture claim |
| Fixed fusion versus learned gating | Completed ZERO and separate ALL_CES tests | Cross-version paired comparison to all older best checkpoints not yet established |
| Mirnov for conditional error variance | Completed fixed-mean NLL, width and coverage | Does not isolate a causal magnetic mechanism or mean contribution |
| Predicted-temperature feedback versus sensor memory | Not evaluated in the results reported here | Requires a matched sequential comparison |
| Snapshot, modality and sensor-latency controls | Ridge snapshot/modality controls only | Neural architecture and sensor delay require separate controls |
| Untouched campaign and complete live system | NOT RUN | New independent evaluation and acquisition-to-output validation |
| Rotation under identical zero-CES conditions | NOT RUN | Future work |

Independent campaign generalization and complete live deployment remain distinct from the retrospective information and model comparisons reported here.

## S7. Cross-design aggregation

A cross-design ensemble combines the fixed TCNs from V1, V2, V3 and V4, rather than independently initialized models of one split. Each member uses its own TRAIN statistics and sensor state. The aggregation rule converts normalized outputs to eV before averaging:

\[
\widehat T_{i,k}^{(m)}=\mu_T^{(m)}+\sigma_T^{(m)}\widehat f_k^{(m)},\qquad
\widehat T_{i,k}^{\mathrm{ens}}=\frac{1}{|\mathcal M|}\sum_{m\in\mathcal M}\widehat T_{i,k}^{(m)}.
\]

![Registered V1-V4 ensemble extension](figures/cross_design_ensemble_en.pdf)

**Figure S1.** Existing cross-design models form the ensemble members. Shared causal sensor samples pass through member-specific normalization and TCNs; absolute eV outputs are averaged with fixed equal weights. This is not a same-split seed ensemble, an average of four validation scores, or an average of differently normalized outputs. The resulting bundle retains all frozen weights and transformations.

Because the experiments use different assignments, one member's held-out discharge can be in another member's TRAIN. An ensemble evaluation must therefore use a common cohort excluded from all member TRAIN sets; excluding all member VAL sets imposes a stronger development-data restriction. Membership is determined from identifiers, not errors. Such a cohort is not automatically untouched across earlier research. The main four-design tables report individual models, not this ensemble's performance.


## S8. Additional comparisons and operating-time readouts

The scalar RTCAKENN-style model uses separate BES/ECEI encoders, batch normalization and an MLP readout. Internal TRAIN-cluster calibration fixes each member's training duration before refitting on outer TRAIN. The ensemble is unselected. EpICL uses the fixed small pretrained model, TRAIN-only context and single-query inference. The temporal networks instead receive sensor histories; representations and budgets differ between these implemented systems.

**Table S7.** MSE change (%) relative to the stored TCN, point [95% interval].

| Design | RT-style ensemble / TCN | EpICL / TCN |
|---|---|---|
| V1 | +10.11% [-6.67, +25.91]; includes zero | +60.83% [+35.24, +89.55]; excludes zero |
| V2 | +11.81% [-0.43, +23.94]; includes zero | +74.21% [+34.71, +133.41]; excludes zero |
| V3 | +17.35% [-5.41, +76.28]; includes zero | +38.90% [-5.92, +161.95]; includes zero |
| V4 | +24.48% [-9.40, +48.31]; includes zero | +46.28% [-2.83, +85.57]; includes zero |

The RT-style and EpICL change point estimates are positive across designs. Alternative context construction, matched training budgets or independent campaign evaluation could revise these findings.

**Table S8.** TCN continuation relative to its initial no-CES checkpoint. MSE change (%) with 95% paired intervals. This compares the registered continuation recipe, including its learning-rate schedule.

| Design | Continued / initial no-CES TCN MSE change | Interval |
|---|---|---|
| V1 | -24.72% [-40.33, -7.20] | excludes zero |
| V2 | -20.55% [-29.16, -7.48] | excludes zero |
| V3 | -29.00% [-52.02, +2.59] | includes zero |
| V4 | -13.93% [-24.09, +9.15] | includes zero |

**Table S9.** TCN RMSE (eV), point [95% interval], by elapsed time since original segment initialization. Parentheses give scored rows. State continues between reporting bins.

| Design | 0–100 ms | 100–500 ms | 500–1000 ms | 1000–3000 ms | >= 3000 ms |
|---|---|---|---|---|---|
| V1 | 177.4 [134.8, 214.2] (39) | 204.9 [173.3, 243.0] (2,395) | 245.5 [188.5, 312.6] (3,244) | 297.2 [243.5, 358.3] (10,125) | 261.8 [187.6, 357.1] (13,984) |
| V2 | 296.1 [138.4, 489.3] (43) | 304.5 [197.8, 412.9] (2,387) | 270.8 [193.4, 365.4] (3,365) | 303.4 [237.3, 377.7] (10,276) | 257.2 [187.6, 345.4] (10,390) |
| V3 | 287.8 [226.7, 306.5] (43) | 335.5 [303.5, 379.8] (2,038) | 342.8 [230.1, 374.0] (2,774) | 392.8 [305.5, 420.5] (9,867) | 441.7 [269.7, 458.9] (13,726) |
| V4 | 298.2 [193.4, 327.5] (30) | 310.9 [282.2, 352.4] (2,286) | 316.8 [269.4, 382.6] (2,869) | 326.9 [304.2, 369.2] (9,602) | 309.1 [273.5, 369.9] (13,309) |

V1, V2 and V4 do not show a monotone increase in the binned RMSE point estimates. In V3 the late-time TCN point estimate is larger, while the earlier LSTM retains a smaller late-time point estimate (the aggregate comparison is also shown in table 2). Because supports differ between bins and their intervals overlap, these summaries do not by themselves identify accumulated drift or its cause.

![V1 full segment and startup](../../data/current/figures/manuscript/tcn_zero_detail_en.pdf)

**Figure S2.** V1 discharge 31094: retained segment above and startup enlargement below. No measured temperature initialization is provided.

**Table S10.** Sequential single-thread CPU feature/model latency. Acquisition, transport and PCS integration are outside the benchmark.

| Design | Median (ms) | p99 (ms) |
|---|---|---|
| V1 | 2.363 | 2.436 |
| V2 | 2.347 | 2.437 |
| V3 | 2.362 | 2.494 |
| V4 | 2.343 | 2.473 |

**Table S11.** Fixed-mean predictive variance: Mirnov-minus-BE NLL and nominal predictive-interval coverage (%), point [95% cluster interval].

| Design | Mirnov minus BE NLL | BE coverage (%) | BE+Mirnov coverage (%) |
|---|---|---|---|
| V1 | 0.018 [0.003, 0.046]; yes | 86.82 [79.76, 92.44] | 86.78 [79.71, 92.39] |
| V2 | 0.046 [-0.002, 0.160]; no | 87.82 [82.84, 91.64] | 87.79 [82.83, 91.63] |
| V3 | 1.274 [0.060, 4.224]; yes | 72.51 [63.07, 90.77] | 71.94 [61.12, 90.93] |
| V4 | -0.192 [-0.227, -0.126]; yes | 77.79 [71.22, 83.96] | 80.05 [73.93, 85.51] |
