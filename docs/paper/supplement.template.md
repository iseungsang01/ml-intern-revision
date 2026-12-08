# Appendix: common-cohort CES-free ion-temperature estimation

## S1. Optimization and aggregation

The selected common endpoint is {{PRIMARY_SELECTED_EPOCH}} epochs.

The original protocol uses {{PRIMARY_ARMS}} neural arms, {{PRIMARY_INNER_FOLDS}} inner group folds and {{PRIMARY_SEEDS}} final seeds per arm, giving {{PRIMARY_FITS}} neural fits. The additional matched current-sensor TCN adds {{PRIMARY_SEEDS}} final fits, with no additional endpoint search. All start from random weights. Inner fits run to the maximum candidate endpoint; one common endpoint from {{PRIMARY_EPOCHS}} is selected using pooled inner error. Every final fit restarts on the full development cohort and follows the same optimizer trajectory up to that endpoint.

The loss is normalized-temperature squared error. Every finite TRAIN query is used once per epoch with the same permutation for matching model/seed comparisons. Sensor and target statistics are fitted only on the applicable TRAIN cohort. Table S2 collects the numerical settings.

Parameter matching is label-free: recurrent/Mixer/snapshot widths are chosen by their distance from the fixed TCN parameter count. Sensor-removal TCNs preserve parameter count, random initialization and update exposure. Time and feature mixing use the query's bounded available window; no future observed signal enters a window.

Neural seed averages and the fixed TCN–Mixer combination are formed in eV. The additional current-sensor TCN uses the same frozen optimizer settings and endpoint, with past sensor values removed and timing/availability metadata retained.

![Same-cohort seed aggregation](figures/primary_aggregation_en.pdf)

**Figure S1.** Each temporal family contains freshly fitted seeds with the same development cohort and target statistics. Their absolute-temperature outputs are averaged. The optional fixed mixture averages the TCN-family and Mixer-family predictions. The earlier V1–V4 models are not ensemble members.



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

## S3. Historical development comparisons

The following evidence predates the common chronological protocol. V1 is random discharge partitioning, V2 is discharge-cluster partitioning, V3 is rolling origin and V4 is a later chronological block. Each experiment has its own TRAIN and internal VAL. Within-experiment fitting/evaluation discharges are disjoint; memberships can overlap across experiments. Their internal VAL was repeatedly inspected during development. These are exploratory records, not the new common-cohort scores.

**Interval colours:** negative throughout; positive throughout; includes zero.

**Table S3.** Historical scored support. These rows differ from the primary protocol, which admits all finite cleaned F without a CES-history requirement.

{{SUPPORT_TABLE}}

The principal historical error and ridge-information comparisons appear in Appendix S8 tables. The following tables retain the additional controls without repeating those results.

**Table S4.** Historical matched branch and temporal-route comparisons. MSE change (%) with {{CI_LEVEL}}% paired intervals. These retain their original reference checkpoints.

{{MATCHED_MEMORY_TABLE}}

**Table S5.** Historical fixed and learned combinations. MSE change (%) with {{CI_LEVEL}}% paired intervals. These combinations use their concurrent continued experts, rather than the checkpoints in Table S10.

{{FUSION_CHANGE_TABLE}}

**Table S6.** Historical additional estimators relative to the historical TCN. Scalar fusion is the sensor-vector adaptation inspired by RTCAKENN; EpICL uses its fixed pretrained tabular configuration [4]. These are not equal-budget primary comparisons or reproductions of the original RTCAKENN system.

{{ADDITIONAL_MODELS_TABLE}}

## S4. Earlier predictive-variance evidence

Earlier variance controls held one temporal mean fixed and fitted Gaussian variance from BES/ECEI, with and without Mirnov. Their nominal predictive intervals undercovered, and error-variance changes depended on the partition. No primary-protocol uncertainty calibration is inferred from those fits.

**Table S7.** Historical Mirnov-minus-BES/ECEI NLL and nominal interval coverage, point [{{CI_LEVEL}}% interval].

{{UNCERTAINTY_TABLE}}

**Table S8.** Historical interval widths and ensemble coverage. The ensemble here shares one frozen backbone and is distinct from the primary fresh-seed ensembles.

{{UQ_WIDTH_TABLE}}

## S5. Historical sequential illustrations

**Table S9.** Historical elapsed-time TCN RMSE (eV), point [{{CI_LEVEL}}% interval], with scored row counts. Bins can contain different discharge supports.

{{HORIZON_TABLE}}

## S6. Reproducibility and evidence boundaries

The primary scientific registration and all executed model/data sources are committed before execution. Source hashes, normalization, fitting identities, common endpoint selection and final predictor hashes are retained. Aggregate arithmetic is separately recomputed, TRAIN/evaluation isolation and query/update counts are checked, and saved predictions are compared with CPU replay on actual inputs. A performance report is imported into the manuscript only with its passing verification receipt.

The source grid fixes held-value removal and the high-temperature cutoff. Missing labels are never synthesized. The primary run retains actual sensor rows and elapsed times through internal gaps. The earlier protocol instead replayed retained continuous segments, so their sequence scope is explicitly separated.

Full historical endpoint and uncertainty records remain in the accompanying source reports. No earlier score is relabelled as a new chronological result. Different devices, CES-input regimes and error definitions are not used as same-task rankings. The scalar RTCAKENN adaptation omits equilibrium/spatial inputs and multi-profile supervision of the published system; the primary snapshot MLP is a separate capacity control.


## S7. Exploratory conditional information-removal analysis

All cells use the complete sensor-history TCN as the denominator. Positive change means removal increases MSE. Conditions were specified after the pooled results were read; intervals are descriptive and unadjusted for multiple comparisons. At least one hundred rows and five run groups are required for interval interpretation. Empty cells retain their counts.

{{CONDITIONAL_RESULTS_TABLE}}

## S8. Historical development comparisons

### S8.1. What the completed development comparisons show

The completed V1–V4 experiments provide the empirical starting point for the present protocol. V1 holds out random discharges, V2 holds out run-related discharge groups, V3 evaluates a rolling chronological unit and V4 evaluates a later block. The models within one design share scored rows, but the designs have different fitting histories and supports. These results therefore describe the earlier development setting rather than the common later-cohort assessment of the fresh models.

**Table S10.** Historical zero-CES neural RMSE in eV, point [{{CI_LEVEL}}% interval]. The LSTM column is the earlier short-adaptation comparator. All four development designs are reported together.

{{NEURAL_RMSE_TABLE}}

The relative RMSE pattern differs across designs. The smaller LSTM point estimate in the rolling-origin comparison is relevant: this record does not select temporal convolution as the lowest-error architecture in every condition.

The historical comparison contains practical evidence that fast-sensor histories can support an absolute CES-report estimate, but several factors can contribute to the model differences. The stored temporal models did not all share the same initialization, adaptation schedule or optimization exposure. This is why the new comparison restarts all neural families and matches their query/update budgets rather than treating further training of one historical checkpoint as a clean architecture test.

### S8.2. Historical information controls and their interpretation

**Table S11.** Historical same-family ridge contrasts for adding sensor history to a snapshot and combining the diagnostics relative to either modality. Entries are MSE change (%) with {{CI_LEVEL}}% paired intervals.

{{INFORMATION_TABLE}}

The history/snapshot point contrast is negative across the development designs. Within this ridge family, the comparison connects error reduction directly to added causal sensor summaries rather than to an increase from a linear predictor to a deep temporal model. The modality contrasts show a more conditional pattern. Combining diagnostics can reduce error, but the chronological estimates and their intervals do not support treating the same amount of complementarity as guaranteed across the campaign.

The matched slow-state TCN branch in the appendix asks a narrower question: whether extra slow summaries add information after a temporal encoder is already available. Its incremental effect is smaller than the ridge history/snapshot contrast. Those quantities answer different questions and should not be added or interpreted as estimates of a single physical memory time. They motivate separating temporal availability, representation and modality in the fresh comparison.

Historical fixed and learned mixtures and variance controls are also preserved in the appendix. They show why a fixed combination remains a candidate and why nominal predictive coverage cannot simply be assumed from a probabilistic output head. They do not determine the fresh protocol's final model by later-cohort error, and their uncertainty readouts are not transferred to its newly trained predictors.
