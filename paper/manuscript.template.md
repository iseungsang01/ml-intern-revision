# Causal estimation of pedestal-top ion temperature from fast diagnostics without charge-exchange inputs in KSTAR

## Abstract

We develop a virtual diagnostic for causal ion-temperature estimation at a KSTAR pedestal-top measurement location using beam-emission spectroscopy and electron-cyclotron-emission imaging without current-discharge charge-exchange spectroscopy (CES) input. Processed CES supplies training and evaluation targets, while initialization and subsequent inference use fast sensors alone. A temporal convolutional network (TCN) generates continuous estimates and is compared with fast-feature gradient boosting, long short-term memory networks, a memoryless sensor-fusion adaptation motivated by RTCAKENN, and an EpICL tabular foundation model. Across four stored validation designs, the TCN changes mean squared error relative to fast-feature boosting by {{ABSTRACT_CONTRASTS}}, with {{CI_LEVEL}}% paired cluster intervals. Corresponding root mean squared errors are {{ABSTRACT_RMSE}}. The rolling-origin comparison identifies a remaining gap relative to an earlier LSTM checkpoint. Targeted frozen-backbone corrections test whether offsets, residual readouts or slow sensor summaries reduce that gap; their prespecified TRAIN-selected estimates retain intervals containing zero relative to the original TCN. Sequential server-CPU feature processing and TCN inference require median times of {{LATENCY_MEDIAN_RANGE}} ms. The results quantify a no-CES estimation scenario and connect predictive accuracy to elapsed-time behaviour and computational feasibility. Evaluation covers retained continuous segments on reused internal validation data; independent full-discharge and live-system validation remain subsequent steps.

**Keywords:** KSTAR; ion temperature; charge-exchange spectroscopy; beam-emission spectroscopy; electron-cyclotron-emission imaging; causal estimation.

## 1. Introduction

Ion-temperature evolution at the pedestal top is an important quantity for interpreting edge plasma behaviour and confinement. Its measurement complements the density, electron-temperature and magnetic-fluctuation information provided by other diagnostics. These signals observe different aspects of the plasma and have different acquisition and processing requirements. Combining them offers a route to a virtual temperature diagnostic, provided that its inputs are available when the estimate is requested.

Charge-exchange spectroscopy infers impurity ion temperature and toroidal rotation from the Doppler broadening and shift of an emission line. Recovering these quantities requires spectral analysis, sufficient photon signal and appropriate calibration [5]. Beam interruptions and unsuccessful spectral fits can leave gaps in processed temperature records. A fitted and calibrated temperature is therefore distinct from an optical signal acquired during a discharge. A reconstruction method that requires previously processed CES temperatures addresses a different operating condition from an estimator that receives none of those temperatures during the evaluation discharge. This distinction determines the permitted initialization, comparison methods and interpretation of a continuous prediction trace.

The operating condition considered here excludes current-discharge CES throughout inference. Current and past BES/ECEI samples and causal timing information drive the estimator from initialization onward. Previously acquired discharges supply supervised training targets. During evaluation, CES is retained only as a scoring reference. The model must therefore infer the absolute reported-temperature level and its evolution from other sensors, rather than begin from a measured temperature anchor in the same discharge. This formulation directly tests the scenario in which processed CES is unavailable to the estimator while the discharge is evolving.

Real-time kinetic reconstruction without a complete diagnostic set has important precedents. Shousha et al. developed RTCAKENN for kinetic-profile reconstruction in DIII-D using modality-specific encoders and real-time available diagnostic inputs, with operation demonstrated when charge-exchange or Thomson-scattering inputs are removed [1]. Thus, operating without charge-exchange input alone is not a sufficient distinguishing claim. The present study asks a narrower question: how accurately can the available BES/ECEI measurements estimate the CES-reported temperature at a KSTAR pedestal-top location, and how does that result depend on temporal modelling and validation design? The different devices, inputs, targets and error definitions preclude a direct numerical ranking against the published RTCAKENN accuracy.

Neural analysis of available charge-exchange spectra addresses the spectral-processing stage directly [5]. Here the explanatory inputs instead come from BES and ECEI, so an available current CES spectrum is not required by the estimator. Temporal convolutions and recurrent networks offer different ways to use the sensor histories [2,3]. We evaluate both alongside a boosted-tree reference, a literature-motivated memoryless sensor-fusion model, and an additional pretrained tabular estimator [4]. The comparisons concern the implemented estimators under their recorded training histories; matched controls are needed to separate temporal memory from differences in capacity, representation and optimization.

We address three connected questions: how accurately can the available fast sensors estimate the reported pedestal-top temperature without a CES initialization; how does accuracy vary across discharge partitions and elapsed operation time; and can restricted, TRAIN-selected corrections address an observed level or tracking mismatch? Common-support comparisons, continuous segment traces, targeted correction controls and sequential execution measurements link the estimation scenario to an experimentally assessable model-development problem.

## 2. Measurements and estimation task

### 2.1. Diagnostic target and available inputs

The target, denoted \(F_k\), is the processed C VI CES temperature report at the selected pedestal-top measurement location. CES observes charge-exchange emission associated with the neutral heating beam; the spectral linewidth and line displacement constrain temperature and rotation, respectively [5]. We use \(T_i\) as shorthand for the reported ion-temperature quantity. This convention does not equate the impurity spectroscopic report with an independently measured main-ion temperature.

A BES subarray and selected ECEI channels provide the explanatory sensor measurements. BES responds to beam-emission variations, while ECEI supplies passive electron-cyclotron-emission information. In this archive they are detector signals, not calibrated ion-temperature measurements or prescribed heating terms. Their joint temporal evolution is used to learn a statistical mapping to the reported temperature. No fixed monotonic relation between an individual sensor and \(T_i\) is imposed.

The multi-discharge modelling data contain snapshots aligned to the nominal {{CADENCE_MS}} ms grid. The temporal networks use the history of these archived snapshots. Their use of fast-diagnostic signals does not imply that the full native diagnostic sampling rate enters the present model, or that temperature fluctuations faster than the target sampling interval have been validated. Mirnov signals are outside the representative estimator and enter only separately registered follow-up controls.

The original archive contains {{SOURCE_FILES}} discharge files and {{SOURCE_ROWS}} rows. Removing the designated leading and trailing bookkeeping rows leaves {{GRID_ROWS}} grid rows in the descriptive source audit. Those archive counts are not the number of supervised training examples or the number of scored rows in each validation unit. Existing missing-value, held-value and high-temperature screening rules are retained consistently through the frozen processing pipeline. Missing physical labels remain missing: they are neither interpolated into supervision nor replaced with a model prediction for scoring. No claim about the error at a genuinely unlabelled CES frame follows from the labelled-frame results.

The principal target is the individual reported frame \(F\). No smoothed temperature-level target is substituted. The current comparison concerns ion temperature; rotation under the same no-CES operating condition has not been evaluated and is reserved for future work.

### 2.2. Information available at inference

Let \(x_k\) contain the fast-diagnostic features available at time \(t_k\), and let \(\delta t_k=t_k-t_{k-1}\) denote the causal inter-sample interval within a retained segment. The no-CES temporal estimator has the form

\[
s_k=\mathcal{U}_{\theta}(s_{k-1},x_k,\delta t_k),
\qquad
\widehat T_{i,k}=\mathcal{R}_{\theta}(s_k),
\]

where \(s_k\) denotes a recurrent state or a causal convolution cache. Initialization uses fixed model conventions and TRAIN-derived normalization, with no measured temperature from the current discharge. Every CES-history, CES-anchor and actual-measurement indicator input is fixed to its prescribed absent-information value. Neither future fast samples nor current/future CES reports are permitted in the input construction.

The representative TCN does not feed its temperature output back into a CES buffer. A temporal state built from sensor observations is different from a sequence of predictions treated as new measurements. Maintaining a continuous output therefore does not require recursive temperature feedback. This distinction is important when interpreting apparently stable operation: stability of an output trace cannot be attributed to a feedback mechanism that the estimator does not use.

A GP conditioned on recent actual CES observations does not have the same information budget. With no such observations, the existing history-conditioned GP+fast estimator is not an applicable main comparator. Replacing its missing anchors with the TRAIN mean would define a different estimator. We instead retain an explicitly named TRAIN-mean reference and an absolute-temperature fast-feature boosting model. Earlier results with available CES history remain relevant to history-conditioned reconstruction, but are not evidence for the operating condition evaluated here.

### 2.3. Continuous segments and score eligibility

Evaluation replays every original retained continuous segment from its recorded beginning. Sensor state advances through the segment, including rows that lack a scorable CES target. State is reset at the original segment boundaries, not at the boundaries of reporting-time bins. Scored rows require the recorded eligibility conditions and a finite cleaned report \(F_k\); every paired model comparison uses identical rows.

This procedure demonstrates no-CES operation over the available continuous segments. It does not demonstrate that all gaps in an original discharge can be traversed without resetting state. Likewise, a long retained segment does not establish an error bound for a new operating regime or for an interval where reference labels are absent.

## 3. Estimators and validation

### 3.1. Temporal and statistical models

The TCN uses a feature projection, {{TCN_BLOCKS}} causal residual convolution blocks, and a temperature readout. The convolution width is {{TCN_WIDTH}}, kernel size {{TCN_KERNEL}}, and dilation sequence {{TCN_DILATIONS}}. Its receptive field spans {{TCN_FIELD}} input rows. At inference, each block retains only the past activations required for the next causal update. The network interface is inherited from the earlier history-aware model, but the no-CES adapter fixes all unavailable history/anchor inputs rather than filling them from evaluation targets. Only the frame-temperature output is supervised and reported in the present task.

The LSTM comparator uses a single recurrent layer with {{LSTM_HIDDEN}} hidden units and a nonlinear readout. It is a neural temperature estimator, not an LSTM followed by gradient boosting. The additional-training TCN and LSTM checkpoints continue an existing checkpoint lineage under the prospectively fixed no-CES optimization recipe. The final continuation checkpoint is retained rather than selecting a favourable epoch from the current evaluation results. However, the inherited models and the research-development process have previously used internal validation data; fixing the continuation endpoint does not make those data untouched.

The fast-only reference is a histogram-based gradient-boosted tree estimator trained to predict absolute \(F\) from the registered causal fast-feature representation. It contains no GP residual stage and no current-discharge CES input. The temporal networks receive sensor-level time histories, whereas the boosting and EpICL comparisons use fixed causal scalar features. These representation differences are part of the evaluated systems and prevent attribution of their entire error difference to one architectural mechanism.

We also retain an earlier LSTM checkpoint as an explicit sensitivity comparison. Its point estimates are reported across all designs, rather than being selected independently within each design as a new deployed model. The complete checkpoint ancestry, normalization identities, fixed continuation schedule and optimizer settings are available in the versioned implementation and preregistrations.

### 3.2. Memoryless sensor fusion and EpICL

The RTCAKENN-style scalar adaptation applies separate modality encoders to BES and ECEI vectors, concatenates their outputs with causal timing information, and predicts temperature using a multilayer perceptron. It uses batch normalization and nonlinear hidden layers and is evaluated both as a prespecified single member and as an unselected ensemble. Internal TRAIN-cluster calibration selects each member's training duration; a fresh fit then uses the full outer TRAIN set for that duration. Normalization is fitted on outer TRAIN, including the internal calibration subset. The internal split therefore controls training duration but is not an independent holdout for the entire preprocessing pipeline.

This adaptation is motivated by modality-specific fusion in [1]. It is not the original RTCAKENN implementation: equilibrium inputs, spatial profile inputs, multi-profile supervision and a radial decoder are absent. The scalar encoders and single-location output are specific to the available KSTAR data. Its comparison with the TCN is therefore a same-task comparison of implemented systems, not a replication or refutation of published DIII-D results. The ensemble and the single TCN also have different training budgets and model counts.

EpICL [4] supplies an additional pretrained tabular-regression comparison. The evaluated small-model configuration uses a fixed TRAIN-only context, single-query inference and no current-discharge CES. Its context and pretrained weights are frozen before readout. Its results characterize that configuration, rather than a ceiling on tabular foundation models. External pretraining is not controlled by the KSTAR training experiment.

### 3.3. Validation designs and error definitions

We report the stored internal validation units for four designs: V1, random discharge partitioning; V2, discharge-cluster partitioning; V3, rolling-origin evaluation; and V4, a later chronological block. All designs are reported equally. A stored unit is not a complete rerun of every fold or origin of its broader design. Discharge identities are disjoint between the outer training and evaluation sets, and the recorded cluster constraints are checked according to each manifest. The scored support is shown in table 1. Clusters are the fixed resampling groups and can contain multiple discharges; their counts must not be replaced with row counts when interpreting uncertainty.

**Table 1.** Paired scored support in the no-current-discharge-CES comparison. Row counts are not independent sample sizes.

{{SUPPORT_TABLE}}

For an evaluated support \(\mathcal Q\), the row-weighted error is

\[
\operatorname{MSE}(M;\mathcal Q)
=\frac{\sum_{k\in\mathcal Q}(\widehat T^{M}_{i,k}-F_k)^2}{|\mathcal Q|},
\qquad
\operatorname{RMSE}(M;\mathcal Q)=\sqrt{\operatorname{MSE}(M;\mathcal Q)}.
\]

For candidate \(A\) and reference \(B\), we report

\[
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A;\mathcal Q)}{\operatorname{MSE}(B;\mathcal Q)}-1\right]\%.
\]

A negative value indicates a smaller candidate MSE. This is a ratio of paired row-mean MSEs, not an unweighted average of discharge-level percentage changes. We do not average percentage changes across validation designs to select a favourable overall result.

Paired cluster bootstrap percentile intervals retain the original grouping and common rows. Each result is described by its point estimate, {{CI_LEVEL}}% interval and whether the interval excludes zero. Intervals for a model's RMSE are the square roots of the stored MSE interval endpoints. They are conditional on the fitted checkpoints and observed support; they do not incorporate refitting, checkpoint selection or the multiplicity of model/time-bin comparisons. An interval containing zero is not evidence of equivalence. All results are exploratory because the internal validation data have been reused. No untouched TEST result is presented.

### 3.4. Targeted corrections with a frozen temporal backbone

To test restricted responses to the observed mismatch, we retain the evaluated TCN backbone and fit residual corrections using outer TRAIN data. The controls are a constant residual offset, a ridge readout using the frozen hidden representation and current sensor features, the same readout with slow sensor summaries, and a discharge-group-balanced ridge readout. Their common target is \(F_k-\widehat T^{\mathrm{TCN}}_{i,k}\). They do not receive measured evaluation-discharge temperatures.

The slow summaries are causal exponential sensor states,

\[
z^{(\tau)}_k=e^{-\delta t_k/\tau}z^{(\tau)}_{k-1}
+\bigl(1-e^{-\delta t_k/\tau}\bigr)x^{\mathrm{sensor}}_k,
\]

with prespecified time constants {{SLOW_TIME_CONSTANTS}} s and initialization from the initial sensor sample of each original segment. They introduce a longer sensor timescale without a temperature anchor. Ridge penalties are chosen on a discharge-cluster subset within TRAIN and then the correction is refitted on all TRAIN rows. A separate TRAIN-selected rule chooses among the unchanged TCN and these fixed correction types. The backbone and original preprocessing have already used all outer TRAIN data, including the correction-calibration groups, so this is conditional residual adaptation rather than whole-pipeline out-of-fold estimation. Every fixed correction is reported alongside the TRAIN-selected rule.

## 4. Results

### 4.1. Accuracy without current-discharge CES

Table 2 reports RMSE for the temporal estimators and the simple references. The TCN is retained as the representative temporal candidate, while the earlier LSTM checkpoint remains visible to characterize sensitivity to model and training history.

**Table 2.** RMSE in eV, reported as point estimate [{{CI_LEVEL}}% interval]. Every entry uses the same labelled rows within its design. Earlier LSTM denotes the stored pre-continuation checkpoint; it is not a model selected separately for each design.

{{RMSE_TABLE}}

The paired changes relative to fast-feature boosting are {{TCN_RESULT_SENTENCE}}. The intervals exclude zero in {{TCN_EXCLUDING_DESIGNS}} and include zero in {{TCN_INCLUDING_DESIGNS}}. The latter result remains unresolved under the current uncertainty calculation; it should not be called a demonstrated gain or equivalence.

The rolling-origin unit also shows why a single model ranking is insufficient. Its earlier LSTM checkpoint has a smaller RMSE point estimate than the continued TCN and continued LSTM. Further training therefore does not establish uniformly smaller evaluation error. This finding could change under a prospectively fixed training procedure evaluated on independent data; choosing the lowest checkpoint after inspecting each validation unit would not supply that evidence.

The comparison within the TCN lineage is different: continuation reduces its MSE point estimate relative to the initial no-CES checkpoint in every design. The paired intervals are reported below. Thus, the remaining TCN-versus-LSTM gap in V3 should not be described as evidence that continued TCN training increased its error. Training response and the gap between model families are separate observations.

**TCN continuation check.** MSE change relative to the initial no-CES TCN checkpoint, point estimate [{{CI_LEVEL}}% interval]. These stored paired contrasts isolate the evaluated extension recipe within its checkpoint lineage, not training duration independently of learning-rate changes.

{{CONTINUATION_TABLE}}

### 4.2. Same-task sensor-fusion and pretrained-model comparisons

**Table 3.** MSE change relative to the TCN, point estimate [{{CI_LEVEL}}% interval] and zero-exclusion status. Positive values indicate a larger candidate MSE. The RT-style estimator is the scalar adaptation described above, not the published RTCAKENN system.

{{ALTERNATIVE_TABLE}}

The RT-style ensemble has positive change point estimates in every design, with all intervals including zero. The comparison does not establish an MSE reduction from replacing the TCN with this memoryless adaptation. It also does not establish equivalence or exclude a reduction under a different architecture, matched optimization budget, richer inputs or independent campaign data. These are concrete measurements that could revise the present reading.

The evaluated EpICL configuration also has positive change point estimates in every design. Its intervals exclude zero in {{EPICL_EXCLUDING_DESIGNS}} and include zero in {{EPICL_INCLUDING_DESIGNS}}. Accordingly, this fixed context/weight configuration does not provide evidence for replacement of the TCN in the present comparison. A prospectively evaluated change to context construction or pretrained configuration could revise that result. No ranking of the underlying method families beyond the tested configurations is inferred.

### 4.3. Continuous output and elapsed-time dependence

Table 4 resolves TCN accuracy by elapsed time since the original segment boundary. Model state is not reset between these reporting bins. The support changes with elapsed time because not every segment lasts equally long or contains the same labelled rows. These values describe the available cohorts, not a controlled experiment in which only the duration of missing CES is varied.

**Table 4.** TCN RMSE in eV, point estimate [{{CI_LEVEL}}% interval], by elapsed time since segment initialization. Parentheses give the number of scored rows. Supports below the registered readout requirements would be labelled NOT READ.

{{HORIZON_TABLE}}

{{HORIZON_READING}}

An exact safe operating duration cannot be inferred from these bins. Such a claim would require a prospectively specified error tolerance, sufficient support at each horizon and evaluation independent of threshold selection. Importantly, the model receives no CES at any of these horizons: a late-time error is not the result of a progressively longer gap following a measured initialization.

![Examples of no-CES temporal estimation](../data/current/figures/tcn_zero_overview.png)

**Figure 1.** Reported CES temperature, TCN estimate and fast-feature boosting reference for one retained continuous segment per design. Examples are selected as the longest original eligible segment in each unit, with ties resolved by stored row order, without selecting on prediction error. {{CASE_DESCRIPTION}} CES appears only as the scoring reference and is never a model input. Examples illustrate within-segment behaviour; they do not characterize every discharge in a design.

![Initial portions of the same no-CES examples](../data/current/figures/tcn_zero_detail.png)

**Figure 2.** Initial portions of the examples in figure 1. The temporal model starts without a current-discharge temperature anchor. The panels expose initial offsets and subsequent mismatch as well as tracking, without introducing an oracle initialization. A discrepancy between prediction and the reported reference cannot alone distinguish model bias from diagnostic-report variability.

### 4.4. Sequential feature/model execution time

**Table 5.** Sequential TCN execution on the server CPU using one thread. Timing includes current-feature normalization/packing and model execution, but excludes diagnostic acquisition, transport and plasma-control-system integration. Each unit uses the recorded real sequential query benchmark. Median and upper-percentile latency are empirical distribution summaries, not worst-case guarantees.

{{LATENCY_TABLE}}

The measured median range is {{LATENCY_MEDIAN_RANGE}} ms, with p99 values of {{LATENCY_P99_RANGE}} ms. These measurements address computation within the nominal {{CADENCE_MS}} ms query budget on the tested system. They do not establish that BES/ECEI acquisition and feature delivery meet that budget during live KSTAR operation, or that this implementation has been deployed in a control system.

### 4.5. Targeted correction results

**Table 6.** MSE changes relative to the unchanged TCN for fixed frozen-backbone corrections. Each cell gives the point estimate [{{CI_LEVEL}}% paired cluster interval] and zero-exclusion status. The TRAIN-selected column follows the prespecified internal selection rule; it is not selected from these evaluation results.

{{CORRECTION_TABLE}}

For the slow-state correction, the changes are {{CORRECTION_RESULT_SENTENCE}}. Its intervals include zero in every design, as do those of the TRAIN-selected correction rule. The residual-readout correction in V3 has a change of {{CORRECTION_V3_HEAD}}, excluding zero in the direction of larger error. Restricted correction therefore has different effects across the evaluated supports; it cannot be assumed to repair the rolling-origin gap merely because it adds flexibility. These results do not settle whether end-to-end retraining or a different prospectively fixed sensor-state representation can reduce that gap.

## 5. Discussion

### 5.1. Diagnostic interpretation and scope of the contribution

The central result is that local fast-sensor information supports temperature estimation without a current-discharge CES anchor over the evaluated segments. The TCN-versus-boosting comparison provides paired quantitative evidence within that information constraint, with uncertainty reported separately in each validation design. This supports a diagnostic-estimation use case and a concrete evaluation of its limitations. It does not establish a new transport law or a new general sequence-learning algorithm.

The physical motivation for combining diagnostics is that their signals respond to plasma conditions at different sensitivities and temporal scales. Nevertheless, predictive association does not identify which physical mechanism supplies the temperature information. In particular, these model comparisons do not separate BES and ECEI contributions, distinguish all correlated operating-condition proxies, or establish a unique coupling between a fluctuation and ion thermal energy. A same-task sensor-removal comparison using identical training and scoring support is needed before making a modality-specific information claim. Results from a different CES-history condition cannot substitute for that control.

RTCAKENN establishes relevant precedent for diagnostic-tolerant kinetic reconstruction [1]. Our scalar adaptation makes a comparison possible with the available KSTAR inputs, but omits much of that system's input structure and spatial supervision. Neither its current error intervals nor a qualitative trace invalidates the published method. The present evidence concerns a single-location task with explicit initialization and support constraints. Its significance rests on the measured performance and failure behaviour in that task.

### 5.2. Interpreting failures and model choice

Some segments exhibit persistent level mismatch or fail to follow the reported target's variation. The rolling-origin time-bin comparison makes this a tractable development problem: assess the temperature-level component, the sensitivity to continued optimization, and the role of finite sensor memory separately. Table 7 exposes the stored TCN and LSTM results on identical elapsed-time supports. A training-related explanation motivates a restricted or regularized update; an insufficient-memory explanation motivates an additional slow sensor state. The correction controls in table 6 test limited versions of these responses while holding the backbone fixed.

**Table 7.** Rolling-origin error diagnosis from existing evaluated outputs. RMSE in eV, point estimate [{{CI_LEVEL}}% interval], with no new scoring. These fixed-checkpoint comparisons complement the correction experiment in table 6.

{{V3_DIAGNOSTIC_TABLE}}

The frozen-backbone results narrow the next development question. A residual offset has little effect on the aggregate error, and the slow-state correction has negative change point estimates in some designs without excluding zero. A flexible readout can also increase error, as in V3. Thus, a persistent level mismatch in an example trace is not sufficient evidence that a TRAIN-fitted offset or residual readout will correct it on new discharges. End-to-end continuation, modality removal and explicit temperature-feedback controls are registered follow-up experiments; their queued execution is not reported here as an observed improvement. An independent campaign or a prospectively specified correction with a negative paired interval could revise the current correction result.

### 5.3. From segment replay to a live diagnostic

Three requirements remain distinct: causal input construction, computation within a query budget, and a complete acquisition-to-output system. The study checks the former and measures part of the latter computation, but does not establish the complete live system. A deployment assessment must also check fast-diagnostic availability, clock alignment, data gaps, causal feature delivery and behaviour across an entire discharge without unreported resets.

Likewise, elapsed-time accuracy is not a control-stability guarantee. A TCN with finite sensor history may avoid explicit temperature-feedback accumulation, while still making a sustained biased prediction. The current segment replay should therefore be interpreted as a scenario evaluation of estimation accuracy, not evidence that an autonomous controller can safely use the output for an arbitrarily long interval.

### 5.4. Statistical and target limitations

The validation groups are finite, and the chronological units contain relatively few resampling clusters. Their intervals must be interpreted with that support in view. Repeated internal-validation use, inherited checkpoint selection and the absence of refitting uncertainty limit confirmatory interpretation even where a paired interval excludes zero. Independent campaign evaluation with a locked estimator would materially strengthen the evidence.

All accuracy statements are conditional on observable, cleaned CES reports. Genuinely missing frames may arise under different signal conditions, so labelled-frame accuracy does not identify the error distribution in those frames. The reported-temperature target also contains measurement and fitting variability. Without an independent temperature reference or a justified diagnostic error model, predictive error cannot be uniquely decomposed into physical-state error and measurement error.

### 5.5. Predictive uncertainty and feedback as diagnostic extensions

The cluster intervals reported above quantify uncertainty in aggregate error comparisons. They are not per-frame temperature prediction intervals. A diagnostic output could additionally report a conditional predictive variance and indicate when its expected error is large. A registered extension keeps the TCN mean fixed while learning variance from the sensor state, with and without Mirnov information. This separates information about error magnitude from information that changes the mean temperature estimate.

For a Gaussian predictive model with mean \(\mu_k\) and variance \(v_k>0\), the proposed objective is

\[
\mathcal L_{\mathrm{NLL}}
=\frac{1}{|\mathcal Q_{\mathrm{fit}}|}
\sum_{k\in\mathcal Q_{\mathrm{fit}}}
\frac12\left[\frac{(F_k-\mu_k)^2}{v_k}+\log v_k\right],
\]

up to a constant. The normalized residual term penalizes overly narrow distributions where errors are large, while the logarithmic term penalizes indiscriminate widening. Calibration, interval width and retained-sample error must then be assessed together on data not used for variance-head fitting. Conditional calibration within the original TRAIN set does not remove the effects of inherited backbone fitting or establish distribution-free coverage. The objective concerns prediction of the CES report, not an independently identified diagnostic measurement variance.

A separate registered control compares sensor-history estimation with autonomous feedback of the preceding predicted temperature, initialized without a measured CES value. It also tests snapshot inputs, sensor combinations and fixed input delays. These controls will determine whether temperature feedback contributes beyond sensor memory and whether the mean and uncertainty use different sensor information. Their outcomes are pending and are not part of the accuracy claims in this draft.

## 6. Conclusions

We evaluated causal estimation of the CES-reported pedestal-top ion temperature in KSTAR using fast diagnostics without any current-discharge CES input, including at initialization. A TCN, recurrent alternatives, fast-feature gradient boosting, a memoryless literature-motivated fusion adaptation and an EpICL configuration were compared on common stored validation support. The paired TCN-versus-boosting change estimates are negative in all designs, with zero excluded in {{TCN_EXCLUDING_DESIGNS}} and included in {{TCN_INCLUDING_DESIGNS}}. An earlier LSTM checkpoint remains relevant in the rolling-origin unit; no uniformly lowest-error model is asserted.

The scenario results establish continuous no-CES estimation over the retained segments, with time-resolved accuracy and sequential CPU computation quantified. The completed frozen-backbone controls test concrete responses to the rolling-origin discrepancy, while their TRAIN-selected corrections retain intervals containing zero relative to the original TCN. These findings motivate separately registered end-to-end, sensor and feedback controls. Independent locked evaluation and acquisition-to-output continuity remain the subsequent diagnostic validation. Rotation estimation under the same operating condition remains future work.

## Data availability

The underlying KSTAR measurements and prediction traces are not redistributed in the versioned manuscript source. Their availability is subject to the applicable data-access permissions. Aggregate evaluated reports, independent audit records, source hashes and implementation references are retained with the research code. The manuscript's tables and numerical statements are generated from those reports; rebuilding them does not train models or rescore observations. This statement does not assert an unrestricted public release of the underlying measurements.

## References

[1] Shousha R, Seo J, Erickson K, Xing Z, Kim S K, Abbate J and Kolemen E 2024 Machine learning-based real-time kinetic profile reconstruction in DIII-D *Nuclear Fusion* **64** 026006. [doi:10.1088/1741-4326/ad142f](https://doi.org/10.1088/1741-4326/ad142f).

[2] Bai S, Kolter J Z and Koltun V 2018 An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

[3] Hochreiter S and Schmidhuber J 1997 Long short-term memory *Neural Computation* **9** 1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).

[4] Braun S, Jordan M I, Bach F and Holzmüller D 2026 EpICL: Epistemic tabular foundation models for full Bayesian inference. [arXiv:2612.04473](https://arxiv.org/abs/2612.04473). Preprint; the evaluated implementation and pretrained configuration are pinned in the accompanying provenance.

[5] Lee et al. 2026 Neural network-based analysis of charge exchange spectra in KSTAR *Fusion Engineering and Design* **222** 115518. [doi:10.1016/j.fusengdes.2025.115518](https://doi.org/10.1016/j.fusengdes.2025.115518).
