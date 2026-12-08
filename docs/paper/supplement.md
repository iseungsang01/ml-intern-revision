# Appendix: common-cohort CES-free ion-temperature estimation

## S1. Optimization and aggregation

The selected common endpoint is 32 epochs.

The original protocol uses 6 neural arms, 3 inner group folds and 3 final seeds per arm, giving 36 neural fits. The additional matched current-sensor TCN adds 3 final fits, with no additional endpoint search. All start from random weights. Inner fits run to the maximum candidate endpoint; one common endpoint from 32, 64, 128 is selected using pooled inner error. Every final fit restarts on the full development cohort and follows the same optimizer trajectory up to that endpoint.

The loss is normalized-temperature squared error. Every finite TRAIN query is used once per epoch with the same permutation for matching model/seed comparisons. Sensor and target statistics are fitted only on the applicable TRAIN cohort. Table S2 collects the numerical settings.

Parameter matching is label-free: recurrent/Mixer/snapshot widths are chosen by their distance from the fixed TCN parameter count. Sensor-removal TCNs preserve parameter count, random initialization and update exposure. Time and feature mixing use the query's bounded available window; no future observed signal enters a window.

Neural seed averages and the fixed TCN–Mixer combination are formed in eV. The additional current-sensor TCN uses the same frozen optimizer settings and endpoint, with past sensor values removed and timing/availability metadata retained.

![Same-cohort seed aggregation](figures/primary_aggregation_en.pdf)

**Figure S1.** Each temporal family contains freshly fitted seeds with the same development cohort and target statistics. Their absolute-temperature outputs are averaged. The optional fixed mixture averages the TCN-family and Mixer-family predictions. The earlier V1–V4 models are not ensemble members.



**Table S1.** Model configurations and parameter counts.

| Estimator | Structure | Parameters |
|---|---|---|
| TCN | 6 residual blocks; width 128 | 307,841 |
| LSTM | Single recurrent layer; width 264 | 314,289 |
| Mixer | Time/feature MLP; width 120 | 309,517 |
| Snapshot MLP | Current-row MLP; width 384 | 302,209 |
| TCN, BES only | Same TCN; BES input | 307,841 |
| TCN, ECEI only | Same TCN; ECEI input | 307,841 |

**Table S2.** Shared fitting and architectural settings, generated from the fixed protocol.

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Cosine learning-rate floor | 1e-05 |
| Weight decay | 0.0001 |
| Gradient clipping | 1.0 |
| Batch size | 128 |
| Dropout | 0.1 |
| Candidate epochs | 32, 64, 128 |
| Random seeds | 15501, 15502, 15503 |
| Parameter-count tolerance | 10% |
| Context rows | 127 |
| TCN width | 128 |
| TCN kernel size | 3 |
| TCN dilations | 1, 2, 4, 8, 16, 32 |

### S1.1. Recurrent and mixing computations

The LSTM and Mixer apply the following computations to the same causal query window defined in the main text. Here \(u_j\) denotes a normalized input row, \(h_j,c_j\) are hidden and cell states, and \(i_j,f_j,o_j\) are gates. \(H\) is the projected input window.

\[
\begin{aligned}
i_j&=\sigma(A_i u_j+B_i h_{j-1}+b_i),&f_j&=\sigma(A_f u_j+B_f h_{j-1}+b_f),\\
o_j&=\sigma(A_o u_j+B_o h_{j-1}+b_o),&g_j&=\tanh(A_g u_j+B_g h_{j-1}+b_g),\\
c_j&=f_j\odot c_{j-1}+i_j\odot g_j,&h_j&=o_j\odot\tanh(c_j).
\end{aligned}
\]

\[
H'=H+\mathcal T\!\left(\operatorname{LN}_t(H)\right),\qquad
H''=H'+\mathcal C\!\left(\operatorname{LN}_c(H')\right).
\]

## S2. Primary robustness readouts

| Contrast | Cluster-equal change (%) | Leave-one-group-out range (%) |
|---|---|---|
| TCN / Snapshot MLP | -2.19 [-6.77, +2.98]; no | [-4.69, +1.28] |
| TCN / TCN, BES only | +3.16 [-8.57, +16.04]; no | [+6.10, +21.06] |
| TCN / TCN, ECEI only | -17.79 [-29.95, -2.92]; yes | [-23.54, -6.54] |
| TCN / LSTM | +4.93 [-1.71, +12.34]; no | [+1.56, +8.72] |
| TCN / Mixer | +0.62 [-5.19, +5.88]; no | [+0.38, +4.08] |
| TCN + Mixer / TCN | -3.70 [-6.31, -0.98]; yes | [-5.32, -3.82] |
| TCN + Mixer / Mixer | -3.10 [-6.63, -0.24]; yes | [-3.46, -1.35] |

The primary paired comparisons are history TCN against current-sensor TCN, TCN against the snapshot MLP and single-modality controls, TCN against the other temporal families, and the fixed mixture against its constituents. Group-equal error, leave-one-group-out ranges and elapsed-time bins accompany row-weighted error. None of those outer readouts changes the already fixed model or combination rule.

### S2.1. Averaging and paired group resampling

The resampling count is 20,000 draws.

For group \(g\), define its size \(n_g\) and mean squared error \(L_g(M)\). The two averaging conventions are

\[
L_{\mathrm{row}}(M)=\frac{\sum_g n_g L_g(M)}{\sum_g n_g},\qquad
L_{\mathrm{group}}(M)=\frac{1}{G}\sum_g L_g(M).
\]

The row-weighted metric describes an average scored timestamp and gives longer or more densely labelled groups greater influence. The group-equal metric instead gives each observed run group equal weight. Reporting both shows whether an apparent effect is concentrated in groups contributing many rows. Neither aggregation is silently substituted for the other after inspecting its direction.

For paired resampling, the same bootstrap group multiplicities are applied to both estimators. If group \(g\) is sampled \(b_g\) times, the row-weighted bootstrap error is

\[
L^*(M)=\frac{\sum_g b_g n_g L_g(M)}{\sum_g b_g n_g}.
\]

A contrast is recomputed as a ratio of these paired errors. Resampling individual rows would break the retained within-group dependence and suggest more independent information than the discharge archive supplies. The paired construction also keeps the comparison's support fixed, so a changed error cannot be attributed to one estimator being scored only on a more favourable subset.

The leave-one-group-out range answers a complementary sensitivity question. It removes each observed group once and recomputes the contrast. A stable sign across those removals is evidence that no single observed group alone determines the direction. It is not an additional confidence interval or a guarantee against an unobserved campaign shift. Together with group-equal error and seed-level results, it helps readers assess how representative a pooled score is of the archive being evaluated.

## S3. Historical development comparisons

The following evidence predates the common chronological protocol. V1 is random discharge partitioning, V2 is discharge-cluster partitioning, V3 is rolling origin and V4 is a later chronological block. Each experiment has its own TRAIN and internal VAL. Within-experiment fitting/evaluation discharges are disjoint; memberships can overlap across experiments. Their internal VAL was repeatedly inspected during development. These are exploratory records, not the new common-cohort scores.

**Interval colours:** negative throughout; positive throughout; includes zero.

**Table S3.** Historical scored support. These rows differ from the primary protocol, which admits all finite cleaned F without a CES-history requirement.

| Design | Scored rows | Discharges | Resampling clusters |
|---|---|---|---|
| V1 | 29,787 | 73 | 38 |
| V2 | 26,461 | 71 | 33 |
| V3 | 28,448 | 58 | 7 |
| V4 | 28,096 | 61 | 5 |

The principal historical error and ridge-information comparisons appear in Appendix S8 tables. The following tables retain the additional controls without repeating those results.

**Table S4.** Historical matched branch and temporal-route comparisons. MSE change (%) with 95% paired intervals. These retain their original reference checkpoints.

| Design | Slow / zero-input branch | TCN-long / TCN | Mixer / TCN |
|---|---|---|---|
| V1 | -0.42% [-0.89, +0.01]; no | +0.85% [-1.84, +5.16]; no | -6.08% [-20.81, +10.88]; no |
| V2 | -0.24% [-0.43, -0.05]; yes | -6.96% [-13.25, -0.05]; yes | -5.90% [-10.76, -0.06]; yes |
| V3 | -1.77% [-4.29, -0.28]; yes | +0.31% [-4.54, +13.17]; no | +3.23% [-16.92, +99.06]; no |
| V4 | -0.56% [-0.99, +0.47]; no | +8.05% [-0.18, +12.27]; no | +20.20% [-7.98, +42.42]; no |

**Table S5.** Historical fixed and learned combinations. MSE change (%) with 95% paired intervals. These combinations use their concurrent continued experts, rather than the checkpoints in Table S10.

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


## S7. Exploratory conditional information-removal analysis

All cells use the complete sensor-history TCN as the denominator. Positive change means removal increases MSE. Conditions were specified after the pooled results were read; intervals are descriptive and unadjusted for multiple comparisons. At least one hundred rows and five run groups are required for interval interpretation. Empty cells retain their counts.

**past sensors removal.**

| Condition | Rows / groups | Removal MSE change (%) |
|---|---|---|
| all | 47817 / 27 | +9.81% [-0.44, +21.14]; no |
| elapsed 0 0.1 | 1693 / 27 | +0.10% [-6.94, +11.56]; no |
| elapsed 0.1 0.5 | 5787 / 27 | +9.47% [-0.73, +20.13]; no |
| elapsed 0.5 1 | 7058 / 27 | +16.20% [+0.62, +38.46]; yes |
| elapsed 1 3 | 18332 / 26 | +28.80% [+14.05, +46.36]; yes |
| elapsed 3 inf | 14947 / 16 | -9.92% [-24.77, +17.15]; no |
| activity low | 25028 / 27 | +15.26% [-2.97, +34.20]; no |
| activity middle | 11335 / 27 | -2.32% [-11.98, +8.48]; no |
| activity high | 11206 / 27 | +15.26% [+3.27, +27.39]; yes |
| activity unavailable | 248 / 27 | +4.80% [-0.91, +13.23]; no |
| sensor in support | 41199 / 27 | +4.34% [-3.18, +15.23]; no |
| sensor outside support | 6618 / 26 | +30.71% [+1.02, +44.46]; yes |
| sensor unavailable | 0 / 0 | NO SCORED ROWS |
| chronological 1 | 27834 / 9 | +15.69% [+4.27, +27.80]; yes |
| chronological 2 | 13069 / 9 | -8.33% [-10.78, +4.08]; no |
| chronological 3 | 6914 / 9 | +17.68% [+2.99, +38.45]; yes |

**BES removal.**

| Condition | Rows / groups | Removal MSE change (%) |
|---|---|---|
| all | 47817 / 27 | +19.69% [-8.63, +58.58]; no |
| elapsed 0 0.1 | 1693 / 27 | +40.30% [+11.62, +77.24]; yes |
| elapsed 0.1 0.5 | 5787 / 27 | +53.99% [+27.32, +97.16]; yes |
| elapsed 0.5 1 | 7058 / 27 | +34.58% [+12.56, +66.20]; yes |
| elapsed 1 3 | 18332 / 26 | +48.39% [+12.06, +81.82]; yes |
| elapsed 3 inf | 14947 / 16 | -20.77% [-39.94, +19.14]; no |
| activity low | 25028 / 27 | +17.03% [-13.57, +65.31]; no |
| activity middle | 11335 / 27 | +9.43% [-20.33, +55.36]; no |
| activity high | 11206 / 27 | +31.89% [-5.57, +76.89]; no |
| activity unavailable | 248 / 27 | +14.46% [-9.70, +47.82]; no |
| sensor in support | 41199 / 27 | +9.57% [-11.90, +51.54]; no |
| sensor outside support | 6618 / 26 | +58.37% [+8.43, +89.92]; yes |
| sensor unavailable | 0 / 0 | NO SCORED ROWS |
| chronological 1 | 27834 / 9 | +25.64% [-8.50, +67.78]; no |
| chronological 2 | 13069 / 9 | +11.05% [-28.25, +130.61]; no |
| chronological 3 | 6914 / 9 | +2.35% [-6.98, +17.17]; no |

**ECEI removal.**

| Condition | Rows / groups | Removal MSE change (%) |
|---|---|---|
| all | 47817 / 27 | -14.91% [-31.24, +2.21]; no |
| elapsed 0 0.1 | 1693 / 27 | -18.05% [-38.00, +2.75]; no |
| elapsed 0.1 0.5 | 5787 / 27 | -0.97% [-22.04, +18.59]; no |
| elapsed 0.5 1 | 7058 / 27 | +1.24% [-15.84, +25.19]; no |
| elapsed 1 3 | 18332 / 26 | -7.76% [-22.11, +15.18]; no |
| elapsed 3 inf | 14947 / 16 | -29.41% [-49.30, +4.41]; no |
| activity low | 25028 / 27 | +1.19% [-15.90, +23.40]; no |
| activity middle | 11335 / 27 | -25.72% [-42.29, -6.45]; yes |
| activity high | 11206 / 27 | -22.02% [-38.53, -6.48]; yes |
| activity unavailable | 248 / 27 | -0.27% [-17.20, +23.67]; no |
| sensor in support | 41199 / 27 | -17.91% [-35.64, +1.71]; no |
| sensor outside support | 6618 / 26 | -3.47% [-19.00, +65.60]; no |
| sensor unavailable | 0 / 0 | NO SCORED ROWS |
| chronological 1 | 27834 / 9 | -9.98% [-17.88, +1.09]; no |
| chronological 2 | 13069 / 9 | -36.93% [-55.12, +19.27]; no |
| chronological 3 | 6914 / 9 | +9.41% [-4.50, +29.62]; no |

## S8. Historical development comparisons

### S8.1. What the completed development comparisons show

The completed V1–V4 experiments provide the empirical starting point for the present protocol. V1 holds out random discharges, V2 holds out run-related discharge groups, V3 evaluates a rolling chronological unit and V4 evaluates a later block. The models within one design share scored rows, but the designs have different fitting histories and supports. These results therefore describe the earlier development setting rather than the common later-cohort assessment of the fresh models.

**Table S10.** Historical zero-CES neural RMSE in eV, point [95% interval]. The LSTM column is the earlier short-adaptation comparator. All four development designs are reported together.

| Design | TCN | LSTM-short |
|---|---|---|
| V1 | 268.7 [214.6, 334.2] | 331.4 [269.8, 418.7] |
| V2 | 282.1 [226.1, 349.0] | 352.5 [278.6, 442.6] |
| V3 | 409.0 [288.9, 430.4] | 322.4 [294.1, 378.9] |
| V4 | 316.2 [293.7, 353.6] | 331.4 [304.2, 383.0] |

The relative RMSE pattern differs across designs. The smaller LSTM point estimate in the rolling-origin comparison is relevant: this record does not select temporal convolution as the lowest-error architecture in every condition.

The historical comparison contains practical evidence that fast-sensor histories can support an absolute CES-report estimate, but several factors can contribute to the model differences. The stored temporal models did not all share the same initialization, adaptation schedule or optimization exposure. This is why the new comparison restarts all neural families and matches their query/update budgets rather than treating further training of one historical checkpoint as a clean architecture test.

### S8.2. Historical information controls and their interpretation

**Table S11.** Historical same-family ridge contrasts for adding sensor history to a snapshot and combining the diagnostics relative to either modality. Entries are MSE change (%) with 95% paired intervals.

| Design | History / snapshot | Both / BES | Both / ECEI |
|---|---|---|---|
| V1 | -17.85% [-29.11, -2.93]; yes | -15.91% [-26.67, -2.05]; yes | -15.33% [-25.03, -3.04]; yes |
| V2 | -20.73% [-30.70, -8.71]; yes | -12.66% [-22.56, -0.74]; yes | -32.58% [-43.51, -17.23]; yes |
| V3 | -12.18% [-18.96, +2.71]; no | +80.21% [-5.56, +295.13]; no | +5.53% [-16.24, +23.40]; no |
| V4 | -7.79% [-10.94, -3.62]; yes | -10.45% [-25.54, +3.37]; no | -8.42% [-17.48, -1.49]; yes |

The history/snapshot point contrast is negative across the development designs. Within this ridge family, the comparison connects error reduction directly to added causal sensor summaries rather than to an increase from a linear predictor to a deep temporal model. The modality contrasts show a more conditional pattern. Combining diagnostics can reduce error, but the chronological estimates and their intervals do not support treating the same amount of complementarity as guaranteed across the campaign.

The matched slow-state TCN branch in the appendix asks a narrower question: whether extra slow summaries add information after a temporal encoder is already available. Its incremental effect is smaller than the ridge history/snapshot contrast. Those quantities answer different questions and should not be added or interpreted as estimates of a single physical memory time. They motivate separating temporal availability, representation and modality in the fresh comparison.

Historical fixed and learned mixtures and variance controls are also preserved in the appendix. They show why a fixed combination remains a candidate and why nominal predictive coverage cannot simply be assumed from a probabilistic output head. They do not determine the fresh protocol's final model by later-cohort error, and their uncertainty readouts are not transferred to its newly trained predictors.
