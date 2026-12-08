# Appendix: common-cohort CES-free ion-temperature estimation

## S1. Optimization and aggregation

The selected common endpoint is 32 epochs.

The original protocol uses 6 neural arms, 3 inner group folds and 3 final seeds per arm, giving 36 neural fits. The additional matched current-sensor TCN adds 3 final fits, with no additional endpoint search. All start from random weights. Inner fits run to the maximum candidate endpoint; one common endpoint from 32, 64, 128 is selected using pooled inner error. Every final fit restarts on the full development cohort and follows the same optimizer trajectory up to that endpoint.

The loss is normalized-temperature squared error. Every finite TRAIN query is used once per epoch with the same permutation for matching model/seed comparisons. Sensor and target statistics are fitted only on the applicable TRAIN cohort. Table S2 collects the numerical settings.

Parameter matching is label-free: recurrent/Mixer/snapshot widths are chosen by their distance from the fixed TCN parameter count. Sensor-removal TCNs preserve parameter count, random initialization and update exposure. Time and feature mixing use the query's bounded available window; no future observed signal enters a window.

Neural seed averages and the prespecified TCN–Mixer combination are formed in eV. The separate exploratory TCN–LSTM half-mean uses the frozen family predictions according to section 5.9. The additional current-sensor TCN uses the same frozen optimizer settings and endpoint, with past sensor values removed and timing/availability metadata retained.

![Same-cohort seed aggregation](figures/primary_aggregation_en.pdf)

**Figure S1.** Each temporal family contains freshly fitted seeds with the same development cohort and target statistics. Their absolute-temperature outputs are averaged. The prespecified fixed mixture averages the TCN-family and Mixer-family predictions.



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


**Table S3.** Paired differences in removal penalties with a common full-model denominator. Positive values mean the left removal is more costly.

| Paired removal contrast | Penalty difference (percentage points) |
|---|---|
| History removal - BES removal | -9.88 [-43.32, +12.30]; no |
| History removal - ECEI removal | +24.72 [+9.65, +36.71]; yes |
| BES removal - ECEI removal | +34.60 [+10.00, +64.59]; yes |

![Chronological group-level contrast against persistence](../../data/current/figures/paper_baselines/baseline_groups_en.pdf)

**Figure S2.** BES-only TCN relative to TRAIN-mean persistence for every evaluation run group. Values below zero indicate lower MSE. Group-level values are descriptive.

## S3. Reproducibility

Data, split, fitting and weight hashes are retained. Checks establish TRAIN/evaluation isolation, fitting query/update counts and paired scoring support. Actual-input CPU replay verifies saved predictions. Manuscript values are generated from passing result reports.

## S4. Direction and magnitude of temperature changes

**Table S4.** Paired direction hit rates and change MAE for the history TCN versus the matched model using the current sensor sample. Directional scoring uses reported changes of at least 100 eV in the corresponding direction.

| Lag and metric | Pairs | History / current | Difference [95% interval] |
|---|---|---|---|
| 20 ms, Up | 7,946 | 62.70% / 56.53% | +6.17 pp [+4.41, +8.39]; yes |
| 20 ms, Down | 7,205 | 58.74% / 54.64% | +4.09 pp [+1.36, +6.21]; yes |
| 20 ms, Change MAE | 43,932 | 152.53 eV / 183.60 eV | -31.07 eV [-42.87, -17.57]; yes |
| 100 ms, Up | 9,176 | 65.30% / 58.57% | +6.73 pp [+5.03, +9.15]; yes |
| 100 ms, Down | 8,497 | 60.26% / 54.63% | +5.63 pp [+2.83, +8.38]; yes |
| 100 ms, Change MAE | 42,029 | 183.50 eV / 213.61 eV | -30.11 eV [-42.54, -16.78]; yes |
| 300 ms, Up | 9,193 | 65.92% / 58.38% | +7.54 pp [+3.90, +11.47]; yes |
| 300 ms, Down | 9,067 | 58.44% / 51.38% | +7.06 pp [+1.84, +11.91]; yes |
| 300 ms, Change MAE | 38,368 | 211.05 eV / 246.63 eV | -35.58 eV [-48.63, -20.26]; yes |

**Table S5.** Change MAE for BES-only TCN versus the training-mean persistence reference. A constant reference predicts zero change at every lag. The positive differences at the two shorter lags indicate that the BES-only estimates introduce more change-magnitude error than that reference.

| Lag | Change MAE (eV) | Difference (eV) [95% interval] |
|---|---|---|
| 20 ms | 156.55 / 147.26 | +9.29 [+5.12, +12.66]; yes |
| 100 ms | 190.51 / 177.68 | +12.83 [+4.06, +19.75]; yes |
| 300 ms | 218.96 / 204.48 | +14.48 [-0.20, +26.03]; no |

## S5. Prediction intervals and inference latency

Interval fitting, calibration and subsequent evaluation used chronologically separated groups. The interval variants used elapsed time and TRAIN distance, a scale estimated from TRAIN neighbours, or conformalized quantile regression (CQR) with optical inputs and optional Mirnov signals. Interval score combines width with a penalty for missed observations. Lower is better.

**Table S6.** Observed coverage, mean width and mean interval score on the common evaluation rows at nominal 95% coverage.

| Interval | Coverage | Mean width (eV) | Interval score (eV) |
|---|---|---|---|
| Persistence fixed width | 98.12% | 1,591 | 2,003 |
| TCN fixed width | 96.72% | 1,634 | 2,283 |
| Elapsed time and TRAIN distance | 95.95% | 1,527 | 2,269 |
| TRAIN neighbours | 95.37% | 1,436 | 2,276 |
| Optical CQR | 94.79% | 1,675 | 2,448 |
| CQR with Mirnov | 95.08% | 1,827 | 2,472 |

![Observed prediction-interval coverage versus width](../../data/current/figures/paper_baselines/baseline_intervals_en.pdf)

**Figure S3.** Coverage–width trade-off on the common later evaluation subset. The dashed line marks nominal coverage. All blue points use the same frozen BES-only TCN point estimate.

The TRAIN-neighbour intervals were narrower than the fixed-width TCN intervals and their observed coverage was lower. The persistence interval had the lowest interval score in this evaluation. A width advantage at matched coverage remains to be established.

On a local RTX 5060, replay of 128 frames yielded a median of 5.86 ms, a p99 of 9.01 ms and an observed maximum of 10.50 ms for the three TCN members and exact TRAIN-neighbour search. Sensor acquisition and transfer to the control system were outside the measured scope.
