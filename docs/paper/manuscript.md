# Temporal information in fast diagnostics for causal virtual sensing of pedestal-top ion temperature in KSTAR

## Abstract

A virtual diagnostic must estimate temperature without relying on a diagnostic that is itself unavailable during operation. We evaluate causal estimation of the CES-reported pedestal-top ion temperature in KSTAR using BES and ECEI signals, with no current-discharge CES input even at initialization. Across four internal validation designs, a temporal convolutional network (TCN) changes mean squared error relative to fast-feature boosting by -27.82% [-35.57, -15.58], -32.04% [-45.21, -17.27], -22.63% [-59.06, +15.60], -30.18% [-42.37, -2.79] (respectively), with paired 95% cluster intervals; its RMSE values are 268.7, 282.1, 409.0, 316.2 eV. Controlled absolute-temperature ridge models identify an incremental contribution from causal sensor summaries beyond snapshots, with zero excluded in the random, clustered and later-block units. The added contribution of combining BES and ECEI varies across designs. Capacity-matched TCN branches show smaller, condition-dependent temporal-summary effects. A fixed equal-weight TCN-Mixer combination reduces MSE relative to its concurrent TCN expert with zero excluded in three designs; learned gating does not consistently retain that gain. Fixed-mean predictive-variance experiments show regime-dependent Mirnov effects but undercoverage of nominal temperature intervals. The study quantifies the temporal and multi-diagnostic information available for a CES-free virtual diagnostic, rather than claiming a new sequence-learning algorithm. Evidence is conditional on fitted models and retained continuous segments from reused internal validation data; full-discharge continuity and independent campaign validation remain unestablished.

**Keywords:** KSTAR; ion temperature; charge-exchange spectroscopy; beam-emission spectroscopy; electron-cyclotron-emission imaging; causal estimation.

## 1. Introduction

Ion-temperature evolution at the pedestal top is an important quantity for interpreting edge plasma behaviour and confinement. Its measurement complements the density, electron-temperature and magnetic-fluctuation information provided by other diagnostics. These signals observe different aspects of the plasma and have different acquisition and processing requirements. Combining them offers a route to a virtual temperature diagnostic, provided that its inputs are available when the estimate is requested.

Charge-exchange spectroscopy infers impurity ion temperature and toroidal rotation from the Doppler broadening and shift of an emission line. Recovering these quantities requires spectral analysis, sufficient photon signal and appropriate calibration [5]. Beam interruptions and unsuccessful spectral fits can leave gaps in processed temperature records. A fitted and calibrated temperature is therefore distinct from an optical signal acquired during a discharge. A reconstruction method that requires previously processed CES temperatures addresses a different operating condition from an estimator that receives none of those temperatures during the evaluation discharge. This distinction determines the permitted initialization, comparison methods and interpretation of a continuous prediction trace.

The operating condition considered here excludes current-discharge CES throughout inference. Current and past BES/ECEI samples and causal timing information drive the estimator from initialization onward. Previously acquired discharges supply supervised training targets. During evaluation, CES is retained only as a scoring reference. The model must therefore infer the absolute reported-temperature level and its evolution from other sensors, rather than begin from a measured temperature anchor in the same discharge. This formulation directly tests the scenario in which processed CES is unavailable to the estimator while the discharge is evolving.

Real-time kinetic reconstruction without a complete diagnostic set has important precedents. Shousha et al. developed RTCAKENN for kinetic-profile reconstruction in DIII-D using modality-specific encoders and real-time available diagnostic inputs, with operation demonstrated when charge-exchange or Thomson-scattering inputs are removed [1]. Thus, operating without charge-exchange input alone is not a sufficient distinguishing claim. The present study asks a narrower question: how accurately can the available BES/ECEI measurements estimate the CES-reported temperature at a KSTAR pedestal-top location, and how does that result depend on temporal modelling and validation design? The different devices, inputs, targets and error definitions preclude a direct numerical ranking against the published RTCAKENN accuracy.

Neural analysis of available charge-exchange spectra addresses the spectral-processing stage directly [5]. Here the explanatory inputs instead come from BES and ECEI, so an available current CES spectrum is not required by the estimator. Temporal convolutions and recurrent networks offer different ways to use the sensor histories [2,3]. We evaluate both alongside a boosted-tree reference, a literature-motivated memoryless sensor-fusion model, and an additional pretrained tabular estimator [4]. The comparisons concern the implemented estimators under their recorded training histories; matched controls are needed to separate temporal memory from differences in capacity, representation and optimization.

We address connected diagnostic-information questions: how accurately can fast sensors estimate reported temperature without a CES initialization; what incremental predictive information comes from sensor time histories and from combining BES and ECEI; and how do these contributions change across discharge partitions? Controlled sensor-summary and modality-removal models, capacity-matched temporal branches, fixed and learned estimator combinations, and conditional predictive-variance controls connect an operational input constraint to quantitative diagnostic evidence. The contribution is the measured information content and validity range at this measurement location, alongside an implementable causal estimator.

## 2. Measurements and estimation task

### 2.1. Diagnostic target and available inputs

The target, denoted \(F_k\), is the processed C VI CES temperature report at channel 18, major radius 2.198 m at the midplane, described as the pedestal-top measurement location in the acquisition record. The database is drawn from the 2022 campaign, discharges 30801--32751. These fixed channel coordinates do not establish that its normalized flux location or distance from the moving pedestal is constant throughout every discharge. CES observes charge-exchange emission associated with the neutral heating beam; the spectral linewidth and line displacement constrain temperature and rotation, respectively [5]. We use \(T_i\) as shorthand for the reported ion-temperature quantity. This convention does not equate the impurity spectroscopic report with an independently measured main-ion temperature.

A BES subarray and selected ECEI channels provide the explanatory sensor measurements. BES responds to beam-emission variations, while ECEI supplies passive electron-cyclotron-emission information. In this archive they are detector signals, not calibrated ion-temperature measurements or prescribed heating terms. Their joint temporal evolution is used to learn a statistical mapping to the reported temperature. No fixed monotonic relation between an individual sensor and \(T_i\) is imposed.

The multi-discharge modelling data contain snapshots aligned to the nominal 10 ms grid. The temporal networks use the history of these archived snapshots. Their use of fast-diagnostic signals does not imply that the full native diagnostic sampling rate enters the present model, or that temperature fluctuations faster than the target sampling interval have been validated. Mirnov signals are outside the representative temperature mean estimator and enter the completed fixed-mean predictive-variance controls described below.

The original archive contains 641 discharge files and 247,207 rows. Removing the designated leading and trailing bookkeeping rows leaves 245,925 grid rows in the descriptive source audit. Those archive counts are not the number of supervised training examples or the number of scored rows in each validation unit. Existing missing-value, held-value and high-temperature screening rules are retained consistently through the frozen processing pipeline. Missing physical labels remain missing: they are neither interpolated into supervision nor replaced with a model prediction for scoring. No claim about the error at a genuinely unlabelled CES frame follows from the labelled-frame results.

The registered treatment removes instrument-held target repeats and excludes temperatures above 3000 eV from supervision and scoring. Per-discharge normalization is disabled; normalization is fitted on TRAIN and frozen. Consequently, no whole-evaluation-shot mean or variance is available as an implicit absolute-level input. The principal target is the individual reported frame \(F\). No smoothed temperature-level target is substituted. The current comparison concerns ion temperature; rotation under the same no-CES operating condition has not been evaluated and is reserved for future work.

### 2.2. Information available at inference

![Training and causal inference boundary](figures/method_overview_en.pdf)

**Figure 1.** Separation of offline supervised fitting and causal replay. TRAIN discharges supply both sensor normalization and CES supervision. During evaluation, frozen TRAIN statistics and sensor samples drive the model; the evaluation-discharge CES report is reserved for scoring. No measured temperature is supplied at initialization. Segment resets and acquisition-to-output limitations remain as specified in the text.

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

The TCN uses a feature projection, 6 causal residual convolution blocks, and a temperature readout. The convolution width is 128, kernel size 3, and dilation sequence 1, 2, 4, 8, 16, 32. Its receptive field spans 127 input rows. At inference, each block retains only the past activations required for the next causal update. The network interface is inherited from the earlier history-aware model, but the no-CES adapter fixes all unavailable history/anchor inputs rather than filling them from evaluation targets. Only the frame-temperature output is supervised and reported in the present task.

![Causal TCN architecture and temperature scale](figures/tcn_architecture_en.pdf)

**Figure 2.** Implemented representative TCN. Sensor normalization precedes the feature projection. Left-padded dilated convolutions use cached past activations; LayerNorm acts over features at each time. The F readout supplies the normalized reported-temperature estimate, which is converted to eV using TRAIN target statistics. The inherited additional output head is unused in the present F-only experiment. Dropout is disabled at inference.

The compatibility input has 35 slots, but the ZERO adapter activates only normalized BES/ECEI and the causal intersample clock. Mirnov, observed-temperature, observation-age/mask and anchor-feature slots are zero. Missing sensor entries use the frozen TRAIN mean before normalization, giving zero in normalized coordinates. Thus a reserved history slot does not supply a hidden CES observation. Let the normalized sensor vector be \(\widetilde x_k=(x_k-\mu_x)/\sigma_x\). A residual block can be written using lag-indexed convolution weights as

\[
z_{\ell,k}=\operatorname{GELU}(\operatorname{LN}_{\ell}(h_{\ell-1,k})),\qquad
h_{\ell,k}=h_{\ell-1,k}+\operatorname{Dropout}\!\left[\operatorname{GELU}\!\left(b_\ell+\sum_{q=0}^{K-1}W_{\ell,q}z_{\ell,k-qd_\ell}\right)\right].
\]

Here \(d_\ell\) is dilation and \(K\) the kernel size; unavailable pre-segment activations are zero padded. No future activation is included. The F head produces a normalized estimate \(\widehat f_k\), and the physical-unit report estimate is \(\widehat T_{i,k}=\mu_T+\sigma_T\widehat f_k\). These target statistics are fitted on TRAIN and remain fixed throughout evaluation. Sensor memory is the cached convolutional state; the predicted temperature is not inserted into that state as a new observation.

The LSTM comparator uses a single recurrent layer with 64 hidden units and a nonlinear readout. It is a neural temperature estimator, not an LSTM followed by gradient boosting. The additional-training TCN and LSTM checkpoints continue an existing checkpoint lineage under the prospectively fixed no-CES optimization recipe. The final continuation checkpoint is retained rather than selecting a favourable epoch from the current evaluation results. However, the inherited models and the research-development process have previously used internal validation data; fixing the continuation endpoint does not make those data untouched.

The fast-only reference is a histogram-based gradient-boosted tree estimator trained to predict absolute \(F\) from the registered causal fast-feature representation. It contains no GP residual stage and no current-discharge CES input. The temporal networks receive sensor-level time histories, whereas the boosting and EpICL comparisons use fixed causal scalar features. These representation differences are part of the evaluated systems and prevent attribution of their entire error difference to one architectural mechanism.

We also retain an earlier LSTM checkpoint as an explicit sensitivity comparison. Its point estimates are reported across all designs, rather than being selected independently within each design as a new deployed model. The complete checkpoint ancestry, normalization identities, fixed continuation schedule and optimizer settings are available in the versioned implementation and preregistrations.

### 3.2. Memoryless sensor fusion and EpICL

The RTCAKENN-style scalar adaptation applies separate modality encoders to BES and ECEI vectors, concatenates their outputs with causal timing information, and predicts temperature using a multilayer perceptron. It uses batch normalization and nonlinear hidden layers and is evaluated both as a prespecified single member and as an unselected ensemble. Internal TRAIN-cluster calibration selects each member's training duration; a fresh fit then uses the full outer TRAIN set for that duration. Normalization is fitted on outer TRAIN, including the internal calibration subset. The internal split therefore controls training duration but is not an independent holdout for the entire preprocessing pipeline.

This adaptation is motivated by modality-specific fusion in [1]. It is not the original RTCAKENN implementation: equilibrium inputs, spatial profile inputs, multi-profile supervision and a radial decoder are absent. The scalar encoders and single-location output are specific to the available KSTAR data. Its comparison with the TCN is therefore a same-task comparison of implemented systems, not a replication or refutation of published DIII-D results. The ensemble and the single TCN also have different training budgets and model counts.

EpICL [4] supplies an additional pretrained tabular-regression comparison. The evaluated small-model configuration uses a fixed TRAIN-only context, single-query inference and no current-discharge CES. Its context and pretrained weights are frozen before readout. Its results characterize that configuration, rather than a ceiling on tabular foundation models. External pretraining is not controlled by the KSTAR training experiment.

### 3.3. Validation designs and error definitions

We report the stored internal validation units for four designs: V1, random discharge partitioning; V2, discharge-cluster partitioning; V3, rolling-origin evaluation; and V4, a later chronological block. All designs are reported equally. A stored unit is not a complete rerun of every fold or origin of its broader design. Discharge identities are disjoint between the outer training and evaluation sets, and the recorded cluster constraints are checked according to each manifest. The scored support is shown in table 1. Clusters are the fixed resampling groups and can contain multiple discharges; their counts must not be replaced with row counts when interpreting uncertainty.

![Independent validation experiments and ensemble holdout](figures/validation_protocol_en.pdf)

**Figure 3.** The four validation units are separate train/validation/test experiments, not four mutually exclusive pieces of one archive or four interchangeable folds of a common outer test. A discharge excluded from one model can occur in another model's TRAIN set. The individual-design scores use their corresponding fitted models. An ensemble of these models requires a new common cohort excluded from every member's TRAIN, as specified for the registered extension in supplement S7. The schematic does not represent actual discharge ordering or split proportions.

**Table 1.** Paired scored support in the no-current-discharge-CES comparison. Row counts are not independent sample sizes.

| Design | Scored rows | Discharges | Resampling clusters |
|---|---|---|---|
| V1 | 29,787 | 73 | 38 |
| V2 | 26,461 | 71 | 33 |
| V3 | 28,448 | 58 | 7 |
| V4 | 28,096 | 61 | 5 |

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

Paired cluster bootstrap percentile intervals retain the original grouping and common rows. Each result is described by its point estimate, 95% interval and whether the interval excludes zero. Intervals for a model's RMSE are the square roots of the stored MSE interval endpoints. They are conditional on the fitted checkpoints and observed support; they do not incorporate refitting, checkpoint selection or the multiplicity of model/time-bin comparisons. An interval containing zero is not evidence of equivalence. All results are exploratory because the internal validation data have been reused. No untouched TEST result is presented.

### 3.4. Controlled temporal information and sensor removal

An absolute-temperature ridge model is fitted to the current normalized BES/ECEI snapshot and causal timing feature. A second model augments that same representation with causal exponential sensor states,

\[
z^{(\tau)}_k=e^{-\delta t_k/\tau}z^{(\tau)}_{k-1}
+\bigl(1-e^{-\delta t_k/\tau}\bigr)x^{\mathrm{sensor}}_k.
\]

The time constants are 0.1, 1, 5 s, initialized from the initial sensor sample of each original segment. BES-only and ECEI-only variants retain their corresponding snapshot and state features. These models predict absolute reported temperature, not a GP or TCN residual. Ridge penalties are selected on a discharge-cluster subset within TRAIN and then refitted on all TRAIN. All comparisons use paired scoring rows and identical outer data treatment. They isolate added predictive information within this estimator family; they do not identify a unique physical relaxation time or a causal heating mechanism.

A separate continuation experiment adds a small sensor-summary branch to the TCN and compares it with an identical branch receiving zero summary inputs. This capacity-matched control is more specific than comparing a large temporal network with an unrelated snapshot estimator. Ordinary and discharge-balanced TCN/LSTM continuation routes and a TSMixer-style time/channel MLP [6] provide sensitivity checks. Registered endpoints are retained rather than choosing a different checkpoint per evaluation design. Optimization budgets and checkpoint ancestry differ between model families, so their entire error difference cannot be attributed to architecture alone.

### 3.5. Fixed fusion, learned gating and predictive uncertainty

The fusion experiment freezes the ordinary continued TCN and LSTM and the terminal Mixer. A prespecified half TCN-Mixer mean requires no mixture fitting. A uniform rule averages the available experts. TRAIN-fitted constant simplex weights and a neural softmax gate test whether adaptive combination adds value. The expert versions in this experiment differ from the older stored TCN and LSTM in table 2. Mixture contrasts are interpreted against their concurrent experts. All ZERO experts remain independent of current-shot CES; the separate CES-history-available experiment is reported only in supplement S4.

For uncertainty, the continued TCN mean is fixed while a positive variance head uses BES/ECEI, with or without Mirnov. Gaussian negative log likelihood is minimized on TRAIN,

\[
\mathcal L=\frac{1}{|\mathcal Q_{\mathrm{fit}}|}\sum_{k\in\mathcal Q_{\mathrm{fit}}}
\frac12\left[\frac{(F_k-\mu_k)^2}{v_k}+\log v_k\right],\qquad v_k>0.
\]

Residual mismatch penalizes intervals that are too narrow and the logarithmic term penalizes indiscriminate widening. A prespecified internal TRAIN calibration subset supplies variance scaling. Coverage and width are evaluated against the CES report on the common evaluation rows. The backbone and preprocessing have already used the full outer TRAIN set, so this is conditional calibration rather than an independent calibration set for the entire pipeline. The fixed-mean design separates variance information from any change to the mean estimate. Additional readout-head ensembles and frozen-backbone correction controls are reported in the supplement.

## 4. Results

### 4.1. Accuracy without current-discharge CES

Table 2 reports RMSE for the temporal estimators and the simple references. The TCN is retained as the representative temporal candidate, while the earlier LSTM checkpoint remains visible to characterize sensitivity to model and training history.

**Table 2.** RMSE in eV, reported as point estimate [95% interval]. Every entry uses the same labelled rows within its design. Earlier LSTM denotes the stored pre-continuation checkpoint; it is not a model selected separately for each design.

| Design | TCN | Earlier LSTM | Fast-feature boosting |
|---|---|---|---|
| V1 | 268.7 [214.6, 334.2] | 331.4 [269.8, 418.7] | 316.3 [254.0, 394.1] |
| V2 | 282.1 [226.1, 349.0] | 352.5 [278.6, 442.6] | 342.1 [278.4, 414.1] |
| V3 | 409.0 [288.9, 430.4] | 322.4 [294.1, 378.9] | 465.0 [287.5, 624.8] |
| V4 | 316.2 [293.7, 353.6] | 331.4 [304.2, 383.0] | 378.4 [341.9, 390.8] |

The paired changes relative to fast-feature boosting are V1: -27.82% [-35.57, -15.58]; V2: -32.04% [-45.21, -17.27]; V3: -22.63% [-59.06, +15.60]; V4: -30.18% [-42.37, -2.79]. The intervals exclude zero in V1, V2, V4 and include zero in V3. The latter result remains unresolved under the current uncertainty calculation; it should not be called a demonstrated gain or equivalence.

The rolling-origin unit also shows why a single model ranking is insufficient. Its earlier LSTM checkpoint has a smaller RMSE point estimate than the continued TCN and continued LSTM. Further training therefore does not establish uniformly smaller evaluation error. This finding could change under a prospectively fixed training procedure evaluated on independent data; choosing the lowest checkpoint after inspecting each validation unit would not supply that evidence.

The comparison within the TCN lineage is different: continuation reduces its MSE point estimate relative to the initial no-CES checkpoint in every design. The paired intervals are reported below. Thus, the remaining TCN-versus-LSTM gap in V3 should not be described as evidence that continued TCN training increased its error. Training response and the gap between model families are separate observations.

**TCN continuation check.** MSE change relative to the initial no-CES TCN checkpoint, point estimate [95% interval]. These stored paired contrasts isolate the evaluated extension recipe within its checkpoint lineage, not training duration independently of learning-rate changes.

| Design | Continued / initial no-CES TCN MSE change | Interval |
|---|---|---|
| V1 | -24.72% [-40.33, -7.20] | excludes zero |
| V2 | -20.55% [-29.16, -7.48] | excludes zero |
| V3 | -29.00% [-52.02, +2.59] | includes zero |
| V4 | -13.93% [-24.09, +9.15] | includes zero |

### 4.2. Same-task sensor-fusion and pretrained-model comparisons

**Table 3.** MSE change relative to the TCN, point estimate [95% interval] and zero-exclusion status. Positive values indicate a larger candidate MSE. The RT-style estimator is the scalar adaptation described above, not the published RTCAKENN system.

| Design | RT-style ensemble / TCN | EpICL / TCN |
|---|---|---|
| V1 | +10.11% [-6.67, +25.91]; includes zero | +60.83% [+35.24, +89.55]; excludes zero |
| V2 | +11.81% [-0.43, +23.94]; includes zero | +74.21% [+34.71, +133.41]; excludes zero |
| V3 | +17.35% [-5.41, +76.28]; includes zero | +38.90% [-5.92, +161.95]; includes zero |
| V4 | +24.48% [-9.40, +48.31]; includes zero | +46.28% [-2.83, +85.57]; includes zero |

The RT-style ensemble has positive change point estimates in every design, with all intervals including zero. The comparison does not establish an MSE reduction from replacing the TCN with this memoryless adaptation. It also does not establish equivalence or exclude a reduction under a different architecture, matched optimization budget, richer inputs or independent campaign data. These are concrete measurements that could revise the present reading.

The evaluated EpICL configuration also has positive change point estimates in every design. Its intervals exclude zero in V1, V2 and include zero in V3, V4. Accordingly, this fixed context/weight configuration does not provide evidence for replacement of the TCN in the present comparison. A prospectively evaluated change to context construction or pretrained configuration could revise that result. No ranking of the underlying method families beyond the tested configurations is inferred.

### 4.3. Continuous output and elapsed-time dependence

Table 4 resolves TCN accuracy by elapsed time since the original segment boundary. Model state is not reset between these reporting bins. The support changes with elapsed time because not every segment lasts equally long or contains the same labelled rows. These values describe the available cohorts, not a controlled experiment in which only the duration of missing CES is varied.

**Table 4.** TCN RMSE in eV, point estimate [95% interval], by elapsed time since segment initialization. Parentheses give the number of scored rows. Supports below the registered readout requirements would be labelled NOT READ.

| Design | 0–100 ms | 100–500 ms | 500–1000 ms | 1000–3000 ms | >= 3000 ms |
|---|---|---|---|---|---|
| V1 | 177.4 [134.8, 214.2] (39) | 204.9 [173.3, 243.0] (2,395) | 245.5 [188.5, 312.6] (3,244) | 297.2 [243.5, 358.3] (10,125) | 261.8 [187.6, 357.1] (13,984) |
| V2 | 296.1 [138.4, 489.3] (43) | 304.5 [197.8, 412.9] (2,387) | 270.8 [193.4, 365.4] (3,365) | 303.4 [237.3, 377.7] (10,276) | 257.2 [187.6, 345.4] (10,390) |
| V3 | 287.8 [226.7, 306.5] (43) | 335.5 [303.5, 379.8] (2,038) | 342.8 [230.1, 374.0] (2,774) | 392.8 [305.5, 420.5] (9,867) | 441.7 [269.7, 458.9] (13,726) |
| V4 | 298.2 [193.4, 327.5] (30) | 310.9 [282.2, 352.4] (2,286) | 316.8 [269.4, 382.6] (2,869) | 326.9 [304.2, 369.2] (9,602) | 309.1 [273.5, 369.9] (13,309) |

V1, V2 and V4 do not show a monotone increase in the binned RMSE point estimates. In V3 the late-time TCN point estimate is larger, while the earlier LSTM retains a smaller late-time point estimate (the aggregate comparison is also shown in table 2). Because supports differ between bins and their intervals overlap, these summaries do not by themselves identify accumulated drift or its cause.

An exact safe operating duration cannot be inferred from these bins. Such a claim would require a prospectively specified error tolerance, sufficient support at each horizon and evaluation independent of threshold selection. Importantly, the model receives no CES at any of these horizons: a late-time error is not the result of a progressively longer gap following a measured initialization.

![Examples of no-CES temporal estimation](../../data/current/figures/tcn_zero_overview.png)

**Figure 4.** Reported CES temperature, TCN estimate and fast-feature boosting reference for one retained continuous segment per design. Examples are selected as the longest original eligible segment in each unit, with ties resolved by stored row order, without selecting on prediction error. V1: discharge 31094, retained duration 14.49 s; V2: discharge 31325, retained duration 8.49 s; V3: discharge 31907, retained duration 8.95 s; V4: discharge 31937, retained duration 15.24 s. CES appears only as the scoring reference and is never a model input. Examples illustrate within-segment behaviour; they do not characterize every discharge in a design.

![Full segment and startup enlargement of the V1 example](../../data/current/figures/tcn_zero_detail.png)

**Figure 5.** V1 discharge 31094, the same selected case as in figure 4: the upper panel shows the retained segment and the lower panel enlarges its startup. The temporal model starts without a current-discharge temperature anchor. The panels expose initial offsets and subsequent mismatch as well as tracking, without introducing an oracle initialization. A discrepancy between prediction and the reported reference cannot alone distinguish model bias from diagnostic-report variability.

### 4.4. Sequential feature/model execution time

**Table 5.** Sequential TCN execution on the server CPU using one thread. Timing includes current-feature normalization/packing and model execution, but excludes diagnostic acquisition, transport and plasma-control-system integration. Each unit uses the recorded real sequential query benchmark. Median and upper-percentile latency are empirical distribution summaries, not worst-case guarantees.

| Design | Median (ms) | p99 (ms) |
|---|---|---|
| V1 | 2.363 | 2.436 |
| V2 | 2.347 | 2.437 |
| V3 | 2.362 | 2.494 |
| V4 | 2.343 | 2.473 |

The measured median range is 2.343–2.363 ms, with p99 values of 2.436–2.494 ms. These measurements address computation within the nominal 10 ms query budget on the tested system. They do not establish that BES/ECEI acquisition and feature delivery meet that budget during live KSTAR operation, or that this implementation has been deployed in a control system.

### 4.5. Temporal information and diagnostic complementarity

**Table 6.** Same-family ridge controls. MSE change (%), point [95% paired cluster interval]; the final yes/no indicates exclusion of zero. History/snapshot adds slow sensor states. Both/BES and Both/ECEI compare the combined-history model with the corresponding single-diagnostic history model.

| Design | History / snapshot | Both / BES | Both / ECEI |
|---|---|---|---|
| V1 | -17.85% [-29.11, -2.93]; yes | -15.91% [-26.67, -2.05]; yes | -15.33% [-25.03, -3.04]; yes |
| V2 | -20.73% [-30.70, -8.71]; yes | -12.66% [-22.56, -0.74]; yes | -32.58% [-43.51, -17.23]; yes |
| V3 | -12.18% [-18.96, +2.71]; no | +80.21% [-5.56, +295.13]; no | +5.53% [-16.24, +23.40]; no |
| V4 | -7.79% [-10.94, -3.62]; yes | -10.45% [-25.54, +3.37]; no | -8.42% [-17.48, -1.49]; yes |

Adding sensor history lowers the ridge MSE point estimate in every design. The intervals exclude zero in V1, V2 and V4 and include zero in V3. This is evidence that the available temporal summaries contain useful predictive information beyond the snapshot within the tested model class. It is distinct from inferring memory value by comparing different model families.

Combining BES and ECEI gives negative changes against each modality in V1 and V2, with zero excluded. In V4 the comparison with ECEI excludes zero, whereas the comparison with BES includes zero. V3 has positive combined-versus-single-modality point estimates and intervals containing zero. Thus complementarity is supported under some partitions and does not establish a universal advantage from adding every diagnostic. The corresponding matched TCN sensor-removal experiment is not yet part of this report.

**Table 7.** Temporal-network controls. MSE change (%), point [95% interval]; yes/no denotes exclusion of zero. The slow-versus-zero branch comparison holds the branch architecture fixed. Continued TCN and Mixer are compared with the earlier stored TCN, not with a separately selected model in each design.

| Design | Slow / zero-input branch | Continued / stored TCN | Mixer / stored TCN |
|---|---|---|---|
| V1 | -0.42% [-0.89, +0.01]; no | +0.85% [-1.84, +5.16]; no | -6.08% [-20.81, +10.88]; no |
| V2 | -0.24% [-0.43, -0.05]; yes | -6.96% [-13.25, -0.05]; yes | -5.90% [-10.76, -0.06]; yes |
| V3 | -1.77% [-4.29, -0.28]; yes | +0.31% [-4.54, +13.17]; no | +3.23% [-16.92, +99.06]; no |
| V4 | -0.56% [-0.99, +0.47]; no | +8.05% [-0.18, +12.27]; no | +20.20% [-7.98, +42.42]; no |

The matched slow branch has negative point estimates in every design, with zero excluded in V2 and V3. Their scale is smaller than the ridge history-versus-snapshot changes. Those results answer different questions: histories can supply information to an absolute-temperature estimator while adding slow summaries to an already temporal model provides only an incremental correction. Continued optimization and changing to a Mixer do not give a uniform gain across partitions. These controls narrow the mechanism of a model improvement without asserting that a particular sensor time constant is the plasma confinement time.

### 4.6. Fixed combination and adaptive gating

**Table 8.** ZERO fusion contrasts. MSE change (%), point [95% interval]; yes/no denotes exclusion of zero. Half denotes the fixed equal-weight TCN-Mixer mean. Gate/uniform tests the learned gate against an unselected equal-weight ensemble of the concurrent TCN, LSTM and Mixer. Full absolute errors are in supplement S4.

| Design | Half TCN-Mixer / TCN | Half / Mixer | Gate / uniform |
|---|---|---|---|
| V1 | -12.45% [-21.51, -3.85]; yes | -5.99% [-13.64, +0.97]; no | +2.88% [-5.20, +14.21]; no |
| V2 | -6.46% [-11.59, -2.08]; yes | -7.52% [-10.87, -3.93]; yes | +4.60% [+0.54, +10.88]; yes |
| V3 | -6.59% [-16.34, +27.04]; no | -9.23% [-32.17, -3.20]; yes | +20.49% [+13.07, +71.54]; yes |
| V4 | -3.88% [-9.20, -0.27]; yes | -13.60% [-21.85, +1.25]; no | +14.65% [-12.34, +33.41]; no |

The fixed half combination has smaller MSE point estimates than its concurrent TCN in every design; zero is excluded in V1, V2 and V4. Its comparison with the Mixer excludes zero in V2 and V3. The learned gate has larger MSE point estimates than uniform averaging in every design, with zero excluded in V2 and V3. Adaptive weighting is therefore not a sufficient reason to prefer a more flexible estimator. This fixed combination is a candidate diagnostic estimator, not evidence for a new fusion theory or a universal replacement of all older checkpoints. In particular, the earlier rolling-origin LSTM remains an important reference.

### 4.7. Conditional uncertainty and Mirnov information

**Table 9.** Fixed-mean predictive-variance controls. NLL difference is Mirnov-minus-BES/ECEI, with point [95% interval] and zero status; negative indicates smaller NLL. Coverage columns are percentages for nominal 95% intervals, point [95% cluster interval]. The compared heads use exactly the same temperature mean.

| Design | Mirnov minus BE NLL | BE coverage (%) | BE+Mirnov coverage (%) |
|---|---|---|---|
| V1 | 0.018 [0.003, 0.046]; yes | 86.82 [79.76, 92.44] | 86.78 [79.71, 92.39] |
| V2 | 0.046 [-0.002, 0.160]; no | 87.82 [82.84, 91.64] | 87.79 [82.83, 91.63] |
| V3 | 1.274 [0.060, 4.224]; yes | 72.51 [63.07, 90.77] | 71.94 [61.12, 90.93] |
| V4 | -0.192 [-0.227, -0.126]; yes | 77.79 [71.22, 83.96] | 80.05 [73.93, 85.51] |

The Mirnov contribution changes sign across designs. The NLL difference excludes zero toward larger values in V1 and V3 and toward smaller values in V4; V2 includes zero. The V4 effect accompanies wider intervals (supplement S5). Neither variance-only configuration attains nominal coverage across the designs. A conditional variance head can therefore provide a testable error model without yet supplying a calibrated uncertainty statement for live use. No conclusion about Mirnov's potential contribution to the temperature mean follows from this fixed-mean experiment.

## 5. Discussion

### 5.1. What the fast diagnostics contribute

The central result is a quantitative virtual-diagnostic study of the CES-free input regime at a KSTAR pedestal-top location. The same-family snapshot/history and modality-removal controls go beyond a model ranking: they identify where causal sensor summaries and joint BES/ECEI inputs contribute to prediction of a direct spectroscopic report. The matched neural branch comparison tests an incremental temporal component while controlling added branch capacity. This is the experimentally grounded contribution of the work, alongside the accuracy and execution measurements of an implementable estimator.

Sensor history is not an additional measurement of temperature. It is a representation of prior sensor observations, and predicted-temperature feedback would also be a deterministic representation of available information. Such feedback can change inductive bias, optimization or finite-memory retention without creating a new observed signal. Completed sensor-history effects therefore do not prove that feeding the predicted temperature back will improve estimation. The separately registered feedback control addresses that representation question without introducing a measured CES initialization.

Physical interpretation remains constrained by what the diagnostics measure. BES and ECEI have different responses and share operating-condition influences. A negative predictive contrast does not identify a microscopic energy-transfer mechanism, an independent temperature calibration or the cause of an outlying trace. Conversely, the absence of a zero-excluding benefit in a chronological unit does not establish absence of physical coupling. Better independent calibration, matched operating-condition measurements or a new campaign could overturn that reading.

### 5.2. Relationship to prior virtual diagnostics

RTCAKENN establishes relevant precedent for diagnostic-tolerant kinetic reconstruction [1]. The present scalar adaptation enables a same-task comparison using available inputs but omits its equilibrium inputs, radial profile structure and multiple-profile supervision. It is not a reproduction or refutation of the published system. Likewise, spectral NN-CES inference [5] estimates parameters from an existing measured spectrum; it addresses a different observation boundary from estimating temperature using BES/ECEI with no spectrum or CES input. Cross-device errors with different targets, units and allowed diagnostics cannot establish same-task superiority.

The scientific question here is therefore how much temporal and multi-diagnostic information is usable at this measurement line under an explicit no-CES boundary, and how robust that information is to discharge partitioning. It does not require claiming that a generic TCN, Gaussian variance head or fixed ensemble is a new general learning algorithm. New matched information controls and their condition-dependent results carry the diagnostic interpretation.

### 5.3. Operating scope and deployment

The traces establish continuous inference within retained segments. Large input gaps retain the original reset rules; uninterrupted whole-discharge operation has not been established. Elapsed-time cohorts have changing support, so the binned errors cannot identify a universal time limit or accumulated drift in isolation. A live acceptance threshold would need to be fixed before a sufficiently powered independent evaluation.

Causal inputs, a computational budget and a functioning live diagnostic are distinct requirements. The measured single-thread TCN latency includes feature normalization/packing and model execution, but excludes acquisition, clock synchronization, transport and PCS integration. Fusion invokes multiple experts; the TCN's latency cannot be transferred to that combination. A prospective deployment must benchmark the complete selected estimator and its inputs. No claim of live KSTAR PCS deployment or closed-loop control stability is made.

### 5.4. Statistical scope and next evidence

Four validation designs expose different sensitivities, but only their recorded units are evaluated. Relatively few chronological resampling groups limit inference, and repeated internal-validation use, checkpoint ancestry and conditional fitting limit confirmatory interpretation. Every comparison is row-paired within its design; error intervals do not include full refitting or model-selection uncertainty. A locked model evaluated on an untouched campaign is a distinct missing test, not an outcome that can be supplied by finishing the present training queue.

Accuracy is measured where cleaned CES reports exist. Real missing frames may occur under different signal conditions, and their unknown temperatures are not revealed by pseudo-missing labelled-frame tests. The CES target includes fitting and measurement variability, so physical-state error and report noise cannot be uniquely separated here. Predictive-interval undercoverage reinforces the need to test uncertainty calibration across regimes before treating a nominal interval as a reliable diagnostic assurance.

Most proposed controls are already completed: sensor-summary and ridge modality removal, matched temporal branches, continuation routes, alternative temporal mixing, fixed/learned fusion and conditional variance. Registered snapshot, matched TCN modality, delay and autonomous-feedback controls remain to be integrated only after their independent audits. Supplement S6 maps these questions to evidence, avoiding duplicate model searches. Independent whole-shot evaluation, a new campaign, same-condition rotation results and acquisition-to-output validation remain separate subsequent evidence.

## 6. Conclusions

Fast BES/ECEI signals support causal estimation of the CES-reported pedestal-top ion temperature over the evaluated KSTAR segments without current-discharge CES initialization or updates. The stored TCN comparison with fast-feature boosting has negative MSE changes in every validation design, with zero excluded in V1, V2, V4 and included in V3.

Controlled estimators identify useful temporal-summary information and condition-dependent BES/ECEI complementarity. Capacity-matched neural branches show that this incremental temporal effect differs from the full gap between model families. A prespecified fixed TCN-Mixer combination has negative contrasts against its concurrent TCN, whereas learned gating does not consistently improve on equal averaging. Mirnov-conditioned variance changes are regime dependent, and nominal predictive intervals remain undercovered. Together these results characterize what the available fast diagnostic information supports, how estimator design can use it, and which generalization and calibration claims remain unestablished. Rotation is reserved for future work under the same no-CES condition.

## Data availability

The underlying KSTAR measurements and prediction traces are not redistributed in the versioned manuscript source. Their availability is subject to the applicable data-access permissions. Aggregate evaluated reports, independent audit records, source hashes and implementation references are retained with the research code. The manuscript's tables and numerical statements are generated from those reports; rebuilding them does not train models or rescore observations. This statement does not assert an unrestricted public release of the underlying measurements.

## References

[1] Shousha R, Seo J, Erickson K, Xing Z, Kim S K, Abbate J and Kolemen E 2024 Machine learning-based real-time kinetic profile reconstruction in DIII-D *Nuclear Fusion* **64** 026006. [doi:10.1088/1741-4326/ad142f](https://doi.org/10.1088/1741-4326/ad142f).

[2] Bai S, Kolter J Z and Koltun V 2018 An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

[3] Hochreiter S and Schmidhuber J 1997 Long short-term memory *Neural Computation* **9** 1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).

[4] Braun S, Jordan M I, Bach F and Holzmüller D 2026 EpICL: Epistemic tabular foundation models for full Bayesian inference. [arXiv:2612.04473](https://arxiv.org/abs/2612.04473). Preprint; the evaluated implementation and pretrained configuration are pinned in the accompanying provenance.

[5] Lee J K, Ko W H, Lee H H, Kim B, Lee Y H, Shin G W, Kim J and Lee J M 2026 Neural network-based analysis of charge exchange spectra in KSTAR *Fusion Engineering and Design* **222** 115518. [doi:10.1016/j.fusengdes.2025.115518](https://doi.org/10.1016/j.fusengdes.2025.115518).

[6] Chen S-A, Li C-L, Yoder N, Arik S O and Pfister T 2023 TSMixer: An all-MLP architecture for time series forecasting. [arXiv:2303.06053](https://arxiv.org/abs/2303.06053).
