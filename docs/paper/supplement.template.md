# Appendix: common-cohort CES-free ion-temperature estimation

## S1. Optimization and aggregation

The selected common endpoint is {{PRIMARY_SELECTED_EPOCH}} epochs.

The original protocol uses {{PRIMARY_ARMS}} neural arms, {{PRIMARY_INNER_FOLDS}} inner group folds and {{PRIMARY_SEEDS}} final seeds per arm, giving {{PRIMARY_FITS}} neural fits. The additional matched current-sensor TCN adds {{PRIMARY_SEEDS}} final fits, with no additional endpoint search. All start from random weights. Inner fits run to the maximum candidate endpoint; one common endpoint from {{PRIMARY_EPOCHS}} is selected using pooled inner error. Every final fit restarts on the full development cohort and follows the same optimizer trajectory up to that endpoint.

The loss is normalized-temperature squared error. Every finite TRAIN query is used once per epoch with the same permutation for matching model/seed comparisons. Sensor and target statistics are fitted only on the applicable TRAIN cohort. Table S2 collects the numerical settings.

Parameter matching is label-free: recurrent/Mixer/snapshot widths are chosen by their distance from the fixed TCN parameter count. Sensor-removal TCNs preserve parameter count, random initialization and update exposure. Time and feature mixing use the query's bounded available window; no future observed signal enters a window.

Neural seed averages and the prespecified TCN–Mixer combination are formed in eV. The separate exploratory TCN–LSTM half-mean uses the frozen family predictions according to section 5.9. The additional current-sensor TCN uses the same frozen optimizer settings and endpoint, with past sensor values removed and timing/availability metadata retained.

![Same-cohort seed aggregation](figures/primary_aggregation_en.pdf)

**Figure S1.** Each temporal family contains freshly fitted seeds with the same development cohort and target statistics. Their absolute-temperature outputs are averaged. The prespecified fixed mixture averages the TCN-family and Mixer-family predictions.



**Table S1.** Model configurations and parameter counts.

{{PRIMARY_MODEL_TABLE}}

**Table S2.** Shared fitting and architectural settings, generated from the fixed protocol.

{{PRIMARY_OPTIMIZATION_TABLE}}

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

{{PRIMARY_DETAILS}}

The primary paired comparisons are history TCN against current-sensor TCN, TCN against the snapshot MLP and single-modality controls, TCN against the other temporal families, and the fixed mixture against its constituents. Group-equal error, leave-one-group-out ranges and elapsed-time bins accompany row-weighted error. None of those outer readouts changes the already fixed model or combination rule.

### S2.1. Averaging and paired group resampling

The resampling count is {{PRIMARY_BOOTSTRAPS}} draws.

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

{{COMPONENT_ORDER_TABLE}}

![Chronological group-level contrast against persistence](../../data/current/figures/paper_baselines/baseline_groups_en.pdf)

**Figure S2.** BES-only TCN relative to TRAIN-mean persistence for every evaluation run group. Values below zero indicate lower MSE. Group-level values are descriptive.

## S3. Reproducibility

Data, split, fitting and weight hashes are retained. Checks establish TRAIN/evaluation isolation, fitting query/update counts and paired scoring support. Actual-input CPU replay verifies saved predictions. Manuscript values are generated from passing result reports.

## S4. Direction and magnitude of temperature changes

**Table S4.** Paired direction hit rates and change MAE for the history TCN versus the matched model using the current sensor sample. Directional scoring uses reported changes of at least 100 eV in the corresponding direction.

{{CHANGE_ROBUST_TABLE}}

**Table S5.** Change MAE for BES-only TCN versus the training-mean persistence reference. A constant reference predicts zero change at every lag. The positive differences at the two shorter lags indicate that the BES-only estimates introduce more change-magnitude error than that reference.

{{CHANGE_PERSISTENCE_TABLE}}

## S5. Prediction intervals and inference latency

Interval fitting, calibration and subsequent evaluation used chronologically separated groups. The interval variants used elapsed time and TRAIN distance, a scale estimated from TRAIN neighbours, or conformalized quantile regression (CQR) with optical inputs and optional Mirnov signals. Interval score combines width with a penalty for missed observations. Lower is better.

**Table S6.** Observed coverage, mean width and mean interval score on the common evaluation rows at nominal 95% coverage.

{{PREDICTION_INTERVAL_TABLE}}

![Observed prediction-interval coverage versus width](../../data/current/figures/paper_baselines/baseline_intervals_en.pdf)

**Figure S3.** Coverage–width trade-off on the common later evaluation subset. The dashed line marks nominal coverage. All blue points use the same frozen BES-only TCN point estimate.

The TRAIN-neighbour intervals were narrower than the fixed-width TCN intervals and their observed coverage was lower. The persistence interval had the lowest interval score in this evaluation. A width advantage at matched coverage remains to be established.

{{GPU_LATENCY_SUMMARY}}
