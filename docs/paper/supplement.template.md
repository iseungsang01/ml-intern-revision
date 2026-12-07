# Supplementary material: temporal information for CES-free Ti estimation

## S1. Scope and reproducibility

**Interval colours:** negative throughout; positive throughout; includes zero.

This supplement accompanies the main article's zero-current-discharge-CES task. All tables are generated from audited aggregate reports. No model is fitted, prediction generated, observation rescored or bootstrap repeated by the manuscript build. Four stored validation units are reported equally. The broader design labels do not imply that every fold or rolling origin was rerun. Training, normalization, score eligibility and segment boundaries follow the frozen implementation. CES reports are supervision and scoring references, never inputs in the ZERO regime.

Scientific batches B148 through B152 were preregistered before their own execution, after earlier internal-validation findings were available. Their reports preserve source hashes and independent recomputation checks. This procedural registration does not make reused validation data an untouched confirmatory sample. All intervals are conditional on fitted models and observed validation groups; model-selection, refitting and multiplicity uncertainty are not included.

## S2. Frozen-backbone correction controls

The stored TCN is held fixed. A constant offset, a ridge residual readout, the readout augmented with causal exponential sensor states, and a discharge-balanced readout are fitted on TRAIN. The exponential states use time constants {{SLOW_TIME_CONSTANTS}} s and initialize from the initial sensor value at each original segment boundary. A cluster-based internal calibration subset selects ridge regularization and the prespecified correction rule; the final correction is refitted on TRAIN. The backbone has already seen the entire outer TRAIN set, including calibration groups. These are conditional adaptations, not whole-pipeline out-of-fold fits.

**Table S1.** MSE changes (%) relative to the unchanged stored TCN, with paired 95% intervals and explicit zero status. Correction choice is not made separately after inspecting each evaluation design.

{{CORRECTION_TABLE}}

The slow-state residual correction has a zero-containing interval in every design. The TRAIN-selected rule also has a zero-containing interval in every design. The residual readout in the rolling-origin unit changes MSE by {{CORRECTION_V3_HEAD}}, excluding zero toward larger error. This finding applies to frozen-backbone residual adaptation. It does not contradict a sensor-history contribution in a separately trained absolute-temperature model.

## S3. Continuation routes and endpoints

TCN and LSTM continuation routes include ordinary and discharge-balanced losses. TCN controls also include a sensor-summary branch and a capacity-matched branch receiving zeros. The existing normalization, targets, scoring rows and initialization boundaries are retained. Endpoint columns are in their registered increasing order; they are not selected from evaluation error.

**Table S2.** RMSE (eV), point [95% interval], for every registered continuation endpoint. Route names identify the frozen source configurations. Endpoint values and full configuration hashes are retained in the B149 report and registration.

{{ALL_CONTINUATION_TABLE}}

The earlier LSTM in the main article predates these continuation fits. No evaluation-specific choice among its checkpoint and the continuation checkpoints defines a deployable model. Differences between their errors cannot identify training duration alone because training recipes and checkpoint ancestry differ.

**Table S3.** TSMixer-style model RMSE (eV), point [95% interval], at every registered endpoint in increasing training order. It is a time/channel MLP adaptation for the present scalar task, not a reproduction of a published forecasting benchmark.

{{MIXER_ENDPOINT_TABLE}}

## S4. Fixed and learned mixtures

The mixture experts are the ordinary continued TCN and LSTM from B149 and the terminal Mixer from B150. The half mixture averages TCN and Mixer. The uniform mixture uses equal weights across available experts. A constant simplex rule and a neural softmax gate are fitted on TRAIN with internal calibration and refit. Their fitting does not include evaluation-discharge CES. Experts were fitted on all outer TRAIN, including the gate-calibration groups, so the internal calibration is conditional stacking, not whole-pipeline cross fitting.

**Table S4.** Zero-CES RMSE (eV), point [95% interval]. All models are paired within a design. These TCN and LSTM experts are the B149 checkpoints, not the earlier models in main table 2.

{{FUSION_ERROR_TABLE}}

The ZERO paired tests compare mixtures with the concurrent experts. They do not establish superiority to every previously evaluated checkpoint. In particular, the older rolling-origin LSTM and the earlier later-block TCN remain relevant. A comparison to those versions requires a separately fixed common-support analysis rather than borrowing intervals from another contrast.

### S4.1. Separate CES-history-available regime

ALL_CES adds a shared GP plus gradient-boosting estimator conditioned only on strictly past allowed actual CES. That estimator predicts an absolute level with the GP and corrects its residual using causal fast features. This is an additional information regime. Its error must not be used as a same-input comparator for a CES-free virtual diagnostic.

**Table S5.** ALL_CES RMSE (eV), point [95% interval]. These results assess a separate history-available operating condition. They are not evidence that corrected CES is available in a live KSTAR discharge.

{{ALL_FUSION_TABLE}}

The ALL_CES mixtures do not establish an improvement over the GP+fast expert. This result neither invalidates the zero-CES mixtures nor authorizes transferring performance claims between the two operating conditions.

## S5. Predictive distributions and Mirnov controls

Variance-only models share an identical fixed B149 TCN mean. BE uses BES and ECEI; BEMC adds Mirnov. Positive variance heads are fitted by Gaussian negative log likelihood, then separately scaled on the registered TRAIN calibration subset. Reported coverage uses the CES report as the reference. It is not coverage of an independently known thermodynamic temperature.

**Table S6.** Nominal 95% interval width, its Mirnov-minus-BE difference with zero status, and calibrated joint-ensemble coverage. Each entry gives point [95% cluster interval]. The ensemble consists of independently trained readout heads sharing one frozen TCN, not independent full-backbone fits.

{{UQ_WIDTH_TABLE}}

Coverage is below nominal in every evaluated design for the variance-only heads and the readout ensemble. A favourable NLL change in one design therefore cannot establish reliable nominal coverage. Wider distributions can improve likelihood or coverage without adding temperature-mean information. Fixed-mean Mirnov tests do not determine whether Mirnov would improve the point predictor when allowed to change its mean.

The initial ensemble variance computation was rejected by the original independent audit because float32 cancellation exceeded the registered tolerance in a small subset. A prospectively registered centered float64 readout recomputed the same algebraic mixture variance, preserving individual fitted means and variances. The unchanged audit tolerance then passed. No model refit was used to repair the numerical readout; the rejected output and source provenance remain retained.

## S6. What the existing experiment programme can answer

| Scientific question | Existing evidence | Remaining boundary |
|---|---|---|
| No current-shot CES, including initialization | Completed baseline and neural replay | Retained segments, not certified whole-shot continuity |
| Temporal summaries beyond snapshots | Completed same-family ridge and matched TCN branch controls | Not a unique physical relaxation time |
| BES/ECEI predictive complementarity | Completed same-family ridge sensor removals | Matched TCN sensor removals belong to B153 |
| Continued optimization and alternate temporal structure | Completed TCN/LSTM continuation and Mixer | No globally optimal architecture claim |
| Fixed fusion versus learned gating | Completed ZERO and separate ALL_CES tests | Cross-version paired comparison to all older best checkpoints not yet established |
| Mirnov for conditional error variance | Completed fixed-mean NLL, width and coverage | Does not isolate a causal magnetic mechanism or mean contribution |
| Predicted-temperature feedback versus sensor memory | Registered B153; NOT REPORTED here | Must use audited completed output before drawing a conclusion |
| Snapshot, modality and sensor-latency controls | Registered B153; NOT REPORTED here | No result inferred from running or queued state |
| Untouched campaign and complete live system | NOT RUN | New independent evaluation and acquisition-to-output validation |
| Rotation under identical zero-CES conditions | NOT RUN | Future work |

Thus the majority of the proposed model and diagnostic-information controls are completed or already registered. The current paper does not require initiating a duplicate training matrix. Independent campaign generalization and complete live deployment are different evidentiary steps and are not silently supplied by the existing queues.

## S7. Registered cross-design ensemble extension

This extension is registered as B154 and is not a completed result in the present draft. It combines the existing B136 ZERO TCN checkpoints from V1, V2, V3 and V4, without retraining or learning mixture weights. Each member uses its own frozen TRAIN statistics and sensor state. If member m produces a normalized output, it is converted to eV before combination:

\[
\widehat T_{i,k}^{(m)}=\mu_T^{(m)}+\sigma_T^{(m)}\widehat f_k^{(m)},\qquad
\widehat T_{i,k}^{\mathrm{ens}}=\frac{1}{|\mathcal M|}\sum_{m\in\mathcal M}\widehat T_{i,k}^{(m)}.
\]

![Registered V1-V4 ensemble extension](figures/cross_design_ensemble_en.pdf)

**Figure S1.** Existing cross-design models form the ensemble members. Shared causal sensor samples pass through member-specific normalization and TCNs; absolute eV outputs are averaged with fixed equal weights. This is not a same-split seed ensemble, an average of four validation scores, or an average of differently normalized outputs. The resulting bundle retains all frozen weights and transformations.

Because the original experiments use different split manifests, an original TEST discharge can be in another member's TRAIN. Evaluation therefore uses the identifier-defined common cohort excluded from the union of all TRAIN sets. The primary cohort also excludes every member's VAL; a larger secondary cohort excludes TRAIN only. Neither cohort is certified untouched across all earlier research. No target or error is used to select cohort membership. The ensemble and every member are scored on identical rows with paired cluster intervals. These new common-cohort results cannot be relabelled as the original four validation designs, and no improvement is asserted until independent verification passes.


## S8. Additional comparisons and operating-time readouts

The scalar RTCAKENN-style model uses separate BES/ECEI encoders, batch normalization and an MLP readout. Internal TRAIN-cluster calibration fixes each member's training duration before refitting on outer TRAIN. The ensemble is unselected. EpICL uses the fixed small pretrained model, TRAIN-only context and single-query inference. The temporal networks instead receive sensor histories; representations and budgets differ between these implemented systems.

**Table S7.** MSE change (%) relative to the stored TCN, point [{{CI_LEVEL}}% interval].

{{ALTERNATIVE_TABLE}}

The RT-style and EpICL change point estimates are positive across designs. Alternative context construction, matched training budgets or independent campaign evaluation could revise these findings.

**Table S8.** TCN continuation relative to its initial no-CES checkpoint. MSE change (%) with {{CI_LEVEL}}% paired intervals. This compares the registered continuation recipe, including its learning-rate schedule.

{{CONTINUATION_TABLE}}

**Table S9.** TCN RMSE (eV), point [{{CI_LEVEL}}% interval], by elapsed time since original segment initialization. Parentheses give scored rows. State continues between reporting bins.

{{HORIZON_TABLE}}

{{HORIZON_READING}}

![V1 full segment and startup](../../data/current/figures/tcn_zero_detail.png)

**Figure S2.** V1 discharge {{DETAIL_SHOT}}: retained segment above and startup enlargement below. No measured temperature initialization is provided.

**Table S10.** Sequential single-thread CPU feature/model latency. Acquisition, transport and PCS integration are outside the benchmark.

{{LATENCY_TABLE}}

**Table S11.** Fixed-mean predictive variance: Mirnov-minus-BE NLL and nominal predictive-interval coverage (%), point [{{CI_LEVEL}}% cluster interval].

{{UNCERTAINTY_TABLE}}
