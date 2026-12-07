# Supplementary material: common-cohort CES-free ion-temperature estimation

## S1. Optimization and aggregation

The primary protocol uses 6 neural arms, 3 inner group folds and 3 final seeds per arm, giving 36 neural fits. All start from random weights. Inner fits run to the maximum candidate endpoint; one common endpoint from 32, 64, 128 is selected using pooled inner error. Every final fit restarts on the full development cohort and follows the same optimizer trajectory up to that endpoint.

The loss is normalized-temperature squared error. AdamW uses initial learning rate 0.0003, cosine decay toward 1e-05, weight decay 0.0001 and gradient clipping at 1.0. The qualified common batch size is 128. Every finite TRAIN query is used once per epoch, with the same permutation for matching model/seed comparisons. Sensor and target statistics are refitted only on the applicable TRAIN cohort.

Parameter matching is label-free: recurrent/Mixer/snapshot widths are chosen by their distance from the fixed TCN parameter count. Sensor-removal TCNs preserve parameter count, random initialization and update exposure. Time and feature mixing use the query's bounded available window; no future observed signal enters a window.

The HGB controls use 700 iterations, learning rate 0.05 and at most 31 leaf nodes without early stopping. Their features and settings are fixed. Neural seed averages and the fixed TCN–Mixer combination are formed in eV.

![Same-cohort seed aggregation](figures/primary_aggregation_en.pdf)

**Figure S1.** Each temporal family contains freshly fitted seeds with the same development cohort and target statistics. Their absolute-temperature outputs are averaged. The optional fixed mixture averages the TCN-family and Mixer-family predictions. The earlier V1–V4 models are not ensemble members.

## S2. Primary robustness readouts

Primary seed-level, group-level and elapsed-time readouts are pending the same completed evaluation.

The primary paired comparisons are each implemented estimator against history-summary HGB, TCN against the snapshot and single-modality controls, TCN against the other temporal families, and the fixed mixture against its constituents. Group-equal error, leave-one-group-out ranges and elapsed-time bins accompany row-weighted error. None of those outer readouts changes the already fixed model or combination rule.

## S3. Historical development comparisons

The following evidence predates the common chronological protocol. V1 is random discharge partitioning, V2 is discharge-cluster partitioning, V3 is rolling origin and V4 is a later chronological block. Each experiment has its own TRAIN and internal VAL. Within-experiment fitting/evaluation discharges are disjoint; memberships can overlap across experiments. Their internal VAL was repeatedly inspected during development. These are exploratory records, not the new common-cohort scores.

**Interval colours:** negative throughout; positive throughout; includes zero.

**Table S1.** Historical scored support. These rows differ from the primary protocol, which admits all finite cleaned F without a CES-history requirement.

| Design | Scored rows | Discharges | Resampling clusters |
|---|---|---|---|
| V1 | 29,787 | 73 | 38 |
| V2 | 26,461 | 71 | 33 |
| V3 | 28,448 | 58 | 7 |
| V4 | 28,096 | 61 | 5 |

**Table S2.** Historical RMSE (eV), point [95% interval], and the paired TCN/boosting contrast. These models have different initialization and training histories.

| Design | TCN | LSTM-short | Fast-feature boosting | TCN / boosting MSE change |
|---|---|---|---|---|
| V1 | 268.7 [214.6, 334.2] | 331.4 [269.8, 418.7] | 316.3 [254.0, 394.1] | -27.82% [-35.57, -15.58]; excludes zero |
| V2 | 282.1 [226.1, 349.0] | 352.5 [278.6, 442.6] | 342.1 [278.4, 414.1] | -32.04% [-45.21, -17.27]; excludes zero |
| V3 | 409.0 [288.9, 430.4] | 322.4 [294.1, 378.9] | 465.0 [287.5, 624.8] | -22.63% [-59.06, +15.60]; includes zero |
| V4 | 316.2 [293.7, 353.6] | 331.4 [304.2, 383.0] | 378.4 [341.9, 390.8] | -30.18% [-42.37, -2.79]; excludes zero |

The earlier TCN has negative MSE point contrasts against fast-feature boosting across the designs. The short-adaptation LSTM has the smaller chronological V3 RMSE point estimate. These observations motivated fresh matched optimization; they do not determine the primary estimator from its later-cohort errors.

**Table S3.** Historical same-family ridge information controls: sensor history versus snapshot and combined diagnostics versus either modality. MSE change (%) with 95% paired intervals.

| Design | History / snapshot | Both / BES | Both / ECEI |
|---|---|---|---|
| V1 | -17.85% [-29.11, -2.93]; yes | -15.91% [-26.67, -2.05]; yes | -15.33% [-25.03, -3.04]; yes |
| V2 | -20.73% [-30.70, -8.71]; yes | -12.66% [-22.56, -0.74]; yes | -32.58% [-43.51, -17.23]; yes |
| V3 | -12.18% [-18.96, +2.71]; no | +80.21% [-5.56, +295.13]; no | +5.53% [-16.24, +23.40]; no |
| V4 | -7.79% [-10.94, -3.62]; yes | -10.45% [-25.54, +3.37]; no | -8.42% [-17.48, -1.49]; yes |

**Table S4.** Historical matched branch and temporal-route comparisons. MSE change (%) with 95% paired intervals. These retain their original reference checkpoints.

| Design | Slow / zero-input branch | TCN-long / TCN | Mixer / TCN |
|---|---|---|---|
| V1 | -0.42% [-0.89, +0.01]; no | +0.85% [-1.84, +5.16]; no | -6.08% [-20.81, +10.88]; no |
| V2 | -0.24% [-0.43, -0.05]; yes | -6.96% [-13.25, -0.05]; yes | -5.90% [-10.76, -0.06]; yes |
| V3 | -1.77% [-4.29, -0.28]; yes | +0.31% [-4.54, +13.17]; no | +3.23% [-16.92, +99.06]; no |
| V4 | -0.56% [-0.99, +0.47]; no | +8.05% [-0.18, +12.27]; no | +20.20% [-7.98, +42.42]; no |

**Table S5.** Historical fixed and learned combinations. MSE change (%) with 95% paired intervals. These combinations use their concurrent continued experts, rather than the checkpoints in table S2.

| Design | Half TCN-Mixer / TCN | Half / Mixer | Gate / uniform |
|---|---|---|---|
| V1 | -12.45% [-21.51, -3.85]; yes | -5.99% [-13.64, +0.97]; no | +2.88% [-5.20, +14.21]; no |
| V2 | -6.46% [-11.59, -2.08]; yes | -7.52% [-10.87, -3.93]; yes | +4.60% [+0.54, +10.88]; yes |
| V3 | -6.59% [-16.34, +27.04]; no | -9.23% [-32.17, -3.20]; yes | +20.49% [+13.07, +71.54]; yes |
| V4 | -3.88% [-9.20, -0.27]; yes | -13.60% [-21.85, +1.25]; no | +14.65% [-12.34, +33.41]; no |

**Table S6.** Historical additional estimators relative to the historical TCN. Scalar fusion is the sensor-vector adaptation inspired by RTCAKENN; EpICL uses its fixed pretrained tabular configuration [4]. These are not equal-budget primary comparisons or reproductions of the original RTCAKENN system.

| Design | Scalar fusion / TCN | EpICL / TCN | Mixer / TCN |
|---|---|---|---|
| V1 | +10.11% [-6.67, +25.91]; no | +60.83% [+35.24, +89.55]; yes | -6.08% [-20.81, +10.88]; no |
| V2 | +11.81% [-0.43, +23.94]; no | +74.21% [+34.71, +133.41]; yes | -5.90% [-10.76, -0.06]; yes |
| V3 | +17.35% [-5.41, +76.28]; no | +38.90% [-5.92, +161.95]; no | +3.23% [-16.92, +99.06]; no |
| V4 | +24.48% [-9.40, +48.31]; no | +46.28% [-2.83, +85.57]; no | +20.20% [-7.98, +42.42]; no |

## S4. Earlier predictive-variance evidence

Earlier variance controls held one temporal mean fixed and fitted Gaussian variance from BES/ECEI, with and without Mirnov. Their nominal predictive intervals undercovered, and error-variance changes depended on the partition. No primary-protocol uncertainty calibration is inferred from those fits.

**Table S7.** Historical Mirnov-minus-BES/ECEI NLL and nominal interval coverage, point [95% interval].

| Design | Mirnov minus BE NLL | BE coverage (%) | BE+Mirnov coverage (%) |
|---|---|---|---|
| V1 | 0.018 [0.003, 0.046]; yes | 86.82 [79.76, 92.44] | 86.78 [79.71, 92.39] |
| V2 | 0.046 [-0.002, 0.160]; no | 87.82 [82.84, 91.64] | 87.79 [82.83, 91.63] |
| V3 | 1.274 [0.060, 4.224]; yes | 72.51 [63.07, 90.77] | 71.94 [61.12, 90.93] |
| V4 | -0.192 [-0.227, -0.126]; yes | 77.79 [71.22, 83.96] | 80.05 [73.93, 85.51] |

**Table S8.** Historical interval widths and ensemble coverage. The ensemble here shares one frozen backbone and is distinct from the primary fresh-seed ensembles.

| Design | BE width (eV) | BE+Mirnov width (eV) | Width difference (eV) | Ensemble coverage (%) |
|---|---|---|---|---|
| V1 | 730.20 [638.26, 881.83] | 728.90 [637.24, 880.06] | -1.29 [-2.35, -0.51]; yes | 90.11 [84.88, 94.25] |
| V2 | 719.28 [630.82, 835.71] | 719.64 [631.00, 836.20] | 0.37 [-0.40, 1.14]; no | 88.54 [83.69, 92.31] |
| V3 | 917.12 [844.88, 1167.15] | 914.09 [840.06, 1190.11] | -3.03 [-10.88, 28.00]; no | 76.79 [70.28, 90.72] |
| V4 | 672.05 [649.22, 699.03] | 721.20 [696.17, 749.05] | 49.15 [46.95, 50.22]; yes | 85.46 [78.68, 89.05] |

## S5. Historical sequential illustrations

![Earlier retained-segment examples](../../data/current/figures/manuscript/tcn_zero_overview_en.pdf)

**Figure S2.** Earlier zero-CES TCN and fast-feature boosting on the originally selected retained segments. CES points are scoring references. V1: discharge 31094, retained duration 14.49 s; V2: discharge 31325, retained duration 8.49 s; V3: discharge 31907, retained duration 8.95 s; V4: discharge 31937, retained duration 15.24 s. These illustrate historical segment replay, not outputs of the new primary fits. Original segment resets are retained in these traces.

**Table S9.** Historical elapsed-time TCN RMSE (eV), point [95% interval], with scored row counts. Bins can contain different discharge supports.

| Design | 0–100 ms | 100–500 ms | 500–1000 ms | 1000–3000 ms | >= 3000 ms |
|---|---|---|---|---|---|
| V1 | 177.4 [134.8, 214.2] (39) | 204.9 [173.3, 243.0] (2,395) | 245.5 [188.5, 312.6] (3,244) | 297.2 [243.5, 358.3] (10,125) | 261.8 [187.6, 357.1] (13,984) |
| V2 | 296.1 [138.4, 489.3] (43) | 304.5 [197.8, 412.9] (2,387) | 270.8 [193.4, 365.4] (3,365) | 303.4 [237.3, 377.7] (10,276) | 257.2 [187.6, 345.4] (10,390) |
| V3 | 287.8 [226.7, 306.5] (43) | 335.5 [303.5, 379.8] (2,038) | 342.8 [230.1, 374.0] (2,774) | 392.8 [305.5, 420.5] (9,867) | 441.7 [269.7, 458.9] (13,726) |
| V4 | 298.2 [193.4, 327.5] (30) | 310.9 [282.2, 352.4] (2,286) | 316.8 [269.4, 382.6] (2,869) | 326.9 [304.2, 369.2] (9,602) | 309.1 [273.5, 369.9] (13,309) |

## S6. Reproducibility and evidence boundaries

The primary scientific registration and all executed model/data sources are committed before execution. Source hashes, normalization, fitting identities, common endpoint selection and final predictor hashes are retained. Aggregate arithmetic is separately recomputed, TRAIN/evaluation isolation and query/update counts are checked, and saved predictions are compared with CPU replay on actual inputs. A performance report is imported into the manuscript only with its passing verification receipt.

The source grid fixes held-value removal and the high-temperature cutoff. Missing labels are never synthesized. The primary run retains actual sensor rows and elapsed times through internal gaps. The earlier protocol instead replayed retained continuous segments, so their sequence scope is explicitly separated.

Full historical endpoint and uncertainty records remain in the accompanying source reports. No earlier score is relabelled as a new chronological result. Different devices, CES-input regimes and error definitions are not used as same-task rankings. The scalar RTCAKENN adaptation omits equilibrium/spatial inputs and multi-profile supervision of the published system; the primary snapshot MLP is a separate capacity control.
