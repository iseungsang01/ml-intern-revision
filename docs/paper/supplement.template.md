# Appendix: common-cohort CES-free ion-temperature estimation

## S1. Optimization and aggregation

The selected common endpoint is {{PRIMARY_SELECTED_EPOCH}} epochs.

Grouped validation selected the shared endpoint. Final fits used all development data up to that endpoint.

The loss is normalized-temperature squared error. Every finite TRAIN query is used once per epoch with the same permutation for matching model/seed comparisons. Sensor and target statistics are fitted only on the applicable TRAIN cohort. Table S2 collects the numerical settings.

Final predictions average seed estimates in eV.



**Table S1.** Model configurations and parameter counts.

{{PRIMARY_MODEL_TABLE}}

**Table S2.** Shared fitting and architectural settings, generated from the fixed protocol.

{{PRIMARY_OPTIMIZATION_TABLE}}

## S2. Primary robustness readouts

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

**Figure S1.** BES-only TCN relative to TRAIN-mean persistence for every evaluation run group. Values below zero indicate lower MSE. Group-level values are descriptive.

## S3. Inference timing

{{NATIVE_LATENCY_PROTOCOL}}

{{NATIVE_LATENCY_TABLE}}

{{GPU_LATENCY_SUMMARY}}
