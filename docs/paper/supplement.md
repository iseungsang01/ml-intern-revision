# Appendix: common-cohort CES-free ion-temperature estimation

## S1. Optimization and aggregation

The selected common endpoint is 32 epochs.

Grouped validation selected the shared endpoint. Final fits used all development data up to that endpoint.

The loss is normalized-temperature squared error. Every finite TRAIN query is used once per epoch with the same permutation for matching model/seed comparisons. Sensor and target statistics are fitted only on the applicable TRAIN cohort. Table S2 collects the numerical settings.

Final predictions average seed estimates in eV.



**Table S1.** Model configurations and parameter counts.

| Estimator | Structure | Parameters |
|---|---|---|
| TCN | 6 residual blocks; width 128 | 307,841 |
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

## S2. Primary robustness readouts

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

**Figure S1.** BES-only TCN relative to TRAIN-mean persistence for every evaluation run group. Values below zero indicate lower MSE. Group-level values are descriptive.

## S3. Inference timing

We replayed recorded BES waveforms one frame at a time for 3 passes of 1,517 scored frames. Timing started with the waveform and snapshot in host memory. Sensor acquisition and control-system transfer were outside the measured scope.

| Model | Stage | Median / p95 / p99 (ms) | Max (ms) | Above 10 ms |
|---|---|---|---|---|
| Snapshot TCN | Host features and history | 0.05 / 0.07 / 0.08 | 18.43 | 1 |
| Snapshot TCN | GPU inference and return | 2.35 / 2.64 / 3.06 | 7.93 | 0 |
| Snapshot TCN | Combined | 2.41 / 2.71 / 3.13 | 20.99 | 1 |
| 1 ms BES TCN | Host features and history | 0.34 / 0.38 / 0.41 | 60.91 | 1 |
| 1 ms BES TCN | GPU inference and return | 2.39 / 2.64 / 2.81 | 5.40 | 0 |
| 1 ms BES TCN | Combined | 2.73 / 3.01 / 3.20 | 63.81 | 1 |

On a local RTX 5060, replay of 128 frames yielded a median of 5.86 ms, a p99 of 9.01 ms and an observed maximum of 10.50 ms for the three TCN members and exact TRAIN-neighbour search. Sensor acquisition and transfer to the control system were outside the measured scope.
