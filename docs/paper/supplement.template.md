# Supplementary material: common-cohort CES-free ion-temperature estimation

## S1. Optimization and aggregation

The primary protocol uses {{PRIMARY_ARMS}} neural arms, {{PRIMARY_INNER_FOLDS}} inner group folds and {{PRIMARY_SEEDS}} final seeds per arm, giving {{PRIMARY_FITS}} neural fits. All start from random weights. Inner fits run to the maximum candidate endpoint; one common endpoint from {{PRIMARY_EPOCHS}} is selected using pooled inner error. Every final fit restarts on the full development cohort and follows the same optimizer trajectory up to that endpoint.

The loss is normalized-temperature squared error. AdamW uses initial learning rate {{PRIMARY_LR}}, cosine decay toward {{PRIMARY_LR_FLOOR}}, weight decay {{PRIMARY_WEIGHT_DECAY}} and gradient clipping at {{PRIMARY_CLIP}}. The qualified common batch size is {{PRIMARY_BATCH}}. Every finite TRAIN query is used once per epoch, with the same permutation for matching model/seed comparisons. Sensor and target statistics are refitted only on the applicable TRAIN cohort.

Parameter matching is label-free: recurrent/Mixer/snapshot widths are chosen by their distance from the fixed TCN parameter count. Sensor-removal TCNs preserve parameter count, random initialization and update exposure. Time and feature mixing use the query's bounded available window; no future observed signal enters a window.

The HGB controls use {{PRIMARY_HGB_ITERATIONS}} iterations, learning rate {{PRIMARY_HGB_RATE}} and at most {{PRIMARY_HGB_LEAVES}} leaf nodes without early stopping. Their features and settings are fixed. Neural seed averages and the fixed TCN–Mixer combination are formed in eV.

![Same-cohort seed aggregation](figures/primary_aggregation_en.pdf)

**Figure S1.** Each temporal family contains freshly fitted seeds with the same development cohort and target statistics. Their absolute-temperature outputs are averaged. The optional fixed mixture averages the TCN-family and Mixer-family predictions. The earlier V1–V4 models are not ensemble members.

## S2. Primary robustness readouts

{{PRIMARY_DETAILS}}

The primary paired comparisons are each implemented estimator against history-summary HGB, TCN against the snapshot and single-modality controls, TCN against the other temporal families, and the fixed mixture against its constituents. Group-equal error, leave-one-group-out ranges and elapsed-time bins accompany row-weighted error. None of those outer readouts changes the already fixed model or combination rule.

## S3. Historical development comparisons

The following evidence predates the common chronological protocol. V1 is random discharge partitioning, V2 is discharge-cluster partitioning, V3 is rolling origin and V4 is a later chronological block. Each experiment has its own TRAIN and internal VAL. Within-experiment fitting/evaluation discharges are disjoint; memberships can overlap across experiments. Their internal VAL was repeatedly inspected during development. These are exploratory records, not the new common-cohort scores.

**Interval colours:** negative throughout; positive throughout; includes zero.

**Table S1.** Historical scored support. These rows differ from the primary protocol, which admits all finite cleaned F without a CES-history requirement.

{{SUPPORT_TABLE}}

**Table S2.** Historical RMSE (eV), point [{{CI_LEVEL}}% interval], and the paired TCN/boosting contrast. These models have different initialization and training histories.

{{RMSE_TABLE}}

The earlier TCN has negative MSE point contrasts against fast-feature boosting across the designs. The short-adaptation LSTM has the smaller chronological V3 RMSE point estimate. These observations motivated fresh matched optimization; they do not determine the primary estimator from its later-cohort errors.

**Table S3.** Historical same-family ridge information controls: sensor history versus snapshot and combined diagnostics versus either modality. MSE change (%) with {{CI_LEVEL}}% paired intervals.

{{INFORMATION_TABLE}}

**Table S4.** Historical matched branch and temporal-route comparisons. MSE change (%) with {{CI_LEVEL}}% paired intervals. These retain their original reference checkpoints.

{{MATCHED_MEMORY_TABLE}}

**Table S5.** Historical fixed and learned combinations. MSE change (%) with {{CI_LEVEL}}% paired intervals. These combinations use their concurrent continued experts, rather than the checkpoints in table S2.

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

![Earlier retained-segment examples](../../data/current/figures/manuscript/tcn_zero_overview_en.pdf)

**Figure S2.** Earlier zero-CES TCN and fast-feature boosting on the originally selected retained segments. CES points are scoring references. {{CASE_DESCRIPTION}} These illustrate historical segment replay, not outputs of the new primary fits. Original segment resets are retained in these traces.

**Table S9.** Historical elapsed-time TCN RMSE (eV), point [{{CI_LEVEL}}% interval], with scored row counts. Bins can contain different discharge supports.

{{HORIZON_TABLE}}

## S6. Reproducibility and evidence boundaries

The primary scientific registration and all executed model/data sources are committed before execution. Source hashes, normalization, fitting identities, common endpoint selection and final predictor hashes are retained. Aggregate arithmetic is separately recomputed, TRAIN/evaluation isolation and query/update counts are checked, and saved predictions are compared with CPU replay on actual inputs. A performance report is imported into the manuscript only with its passing verification receipt.

The source grid fixes held-value removal and the high-temperature cutoff. Missing labels are never synthesized. The primary run retains actual sensor rows and elapsed times through internal gaps. The earlier protocol instead replayed retained continuous segments, so their sequence scope is explicitly separated.

Full historical endpoint and uncertainty records remain in the accompanying source reports. No earlier score is relabelled as a new chronological result. Different devices, CES-input regimes and error definitions are not used as same-task rankings. The scalar RTCAKENN adaptation omits equilibrium/spatial inputs and multi-profile supervision of the published system; the primary snapshot MLP is a separate capacity control.
