# Temporal information in fast diagnostics for causal virtual sensing of pedestal-top ion temperature in KSTAR

## Abstract

We estimate the CES-reported ion temperature at a KSTAR pedestal-top measurement channel using BES and ECEI, without current-discharge CES input at initialization or during inference. A temporal convolutional network (TCN) has RMSE values of {{ABSTRACT_RMSE}} across random-discharge, clustered-discharge and chronological validation settings. Its MSE contrasts against fast-feature boosting are negative in all designs, with intervals excluding zero in {{TCN_EXCLUDING_DESIGNS}}. Same-family ridge controls identify information supplied by causal sensor histories and condition-dependent benefits from combining BES and ECEI. Capacity-matched TCN branches isolate the smaller contribution of an additional slow sensor state. A fixed TCN–Mixer combination has negative error contrasts against its concurrent TCN, whereas learned gating is less consistent. The study quantifies temporal and multimodal information for a CES-free virtual diagnostic through retrospective, segment-based internal validation.

**Keywords:** KSTAR; ion temperature; virtual diagnostic; BES; ECEI; causal estimation.

## 1. Introduction

Ion-temperature evolution helps characterize edge plasma behaviour and confinement in KSTAR, a superconducting tokamak [7,8]. Charge-exchange spectroscopy (CES) infers temperature and rotation from spectral linewidth and displacement, using sufficient photon signal, spectral fitting and calibration [5,9]. These processing requirements distinguish an acquired optical signal from an available calibrated temperature. Beam interruptions and unsuccessful fits can also leave gaps in the processed record.

We consider the operating condition in which no processed CES temperature from the current discharge is supplied to the estimator. Previous discharges provide supervision; current and past BES/ECEI measurements provide the inference input. The task is to estimate both the absolute reported-temperature level and its evolution from those sensors, without a measured temperature anchor.

RTCAKENN provides a precedent for kinetic-profile reconstruction with incomplete diagnostic inputs [1], while KSTAR NN-CES addresses neural parameter inference from measured spectra [5]. Our focus is the temporal and multimodal information available from BES/ECEI at one KSTAR measurement line. We compare temporal convolutions [2], recurrent networks [3], fast-feature boosting, a scalar modality-fusion adaptation and EpICL [4], then use matched controls to identify which input information contributes.

BES detects beam-emission responses to density and density fluctuations [10], while ECEI probes electron-temperature-related emission and its spatial fluctuations [11]. Their temporal patterns can encode shared plasma states associated with an ion-temperature report. This motivates a supervised virtual sensor rather than a direct conversion of either signal into ion temperature.

The study asks how accurately this CES-free estimator operates, what sensor histories add beyond snapshots, and how BES/ECEI complementarity changes from within-campaign interpolation to chronological transfer. Fixed and learned model combinations test how that information can be used; predictive-variance controls are reported in the supplement.

## 2. Measurements and estimation task

### 2.1. Target and sensor archive

The target \(F_k\) is the processed C VI CES temperature report at channel {{CES_CHANNEL}}, major radius {{RADIUS_M}} m and midplane \(Z={{TARGET_Z_M}}\) m, described in the acquisition record as the pedestal-top location. The archive covers the {{CAMPAIGN_YEAR}} campaign, discharges {{SHOT_RANGE}}. Throughout this paper, \(T_i\) denotes this spectroscopic report. The input comprises {{BES_CHANNELS}} BES channels ({{BES_CHANNEL_GROUPS}}), forming a local subarray, and {{ECEI_CHANNELS}} ECEI channels ({{ECEI_CHANNEL_GROUP}}). The acquisition description places the selected optical channels within {{ALIGNMENT_CM}} cm radially of the CES target. These are detector signals, not independently calibrated ion-temperature measurements.

The archive contains single sensor snapshots aligned to the nominal {{CADENCE_MS}} ms grid, rather than exposure-window averages or native-bandwidth waveforms. The source contains {{SOURCE_FILES}} discharge files and {{SOURCE_ROWS}} rows; removing designated boundary bookkeeping rows leaves {{GRID_ROWS}} grid rows. Instrument-held target repeats and temperatures above {{TARGET_CUT_EV}} eV are excluded from supervision and scoring. Missing labels remain unlabelled. Sensor and target normalization use TRAIN statistics without per-discharge rescaling. Mirnov signals enter only the supplementary variance controls.

### 2.2. Causal input and state

![Training and causal inference](figures/method_overview_en.pdf)

**Figure 1.** (a) Sensor tensors pass through frozen TRAIN normalization, the zero-CES input adapter and the temperature encoder. Tensor cells indicate axes, not signal amplitudes. (b) Cleaned TRAIN CES reports supervise the normalized F output; this target branch is absent at inference.

Let \(x_k\) be the sensor vector available at \(t_k\), and \(\delta t_k\) the intersample interval. A sensor-state estimator has the form

\[
h_k=f_\theta(x_k,\delta t_k,h_{k-1}),\qquad \widehat T_{i,k}=g_\theta(h_k).
\]

The zero-CES adapter initializes without a measured temperature and supplies no CES history or temperature-output feedback. Sensor state advances through every retained row, including rows without a scorable target. State resets follow the original continuous-segment boundaries. All model comparisons within a design use identical eligible rows with finite cleaned \(F_k\).

## 3. Estimators and evaluation

### 3.1. Temporal temperature estimators

The TCN consumes normalized BES/ECEI and the intersample clock, a total of {{ACTIVE_INPUT_WIDTH}} active features. Missing sensor entries use the frozen TRAIN-mean fill. A linear projection to width {{TCN_WIDTH}} is followed by {{TCN_BLOCKS}} causal residual blocks with kernel size {{TCN_KERNEL}} and dilation sequence {{TCN_DILATIONS}}. The receptive field spans {{TCN_FIELD}} input rows.

![Representative causal TCN](figures/tcn_architecture_en.pdf)

**Figure 2.** (a) Causal connections in the initial three dilated blocks; blue paths form the current output's receptive field. The full encoder uses the dilation sequence specified above. (b) The implemented one-convolution residual block. LayerNorm acts over features at each time; cached pre-convolution activations provide past context. Dropout is disabled at inference.

Writing lag-indexed convolution weights as \(W_{\ell,q}\), a block is

\[
\begin{aligned}
z_{\ell,k}&=\operatorname{GELU}(\operatorname{LN}_{\ell}(h_{\ell-1,k})),\\
h_{\ell,k}&=h_{\ell-1,k}+\operatorname{Dropout}\!\left[\operatorname{GELU}\!\left(b_\ell+\sum_{q=0}^{K-1}W_{\ell,q}z_{\ell,k-qd_\ell}\right)\right].
\end{aligned}
\]

Here \(d_\ell\) is dilation and \(K\) the kernel size. Unavailable pre-segment activations are zero padded. The normalized output is restored as \(\widehat T_{i,k}=\mu_T+\sigma_T\widehat f_k\), using frozen TRAIN statistics.

The LSTM has one recurrent layer with {{LSTM_HIDDEN}} hidden units and a nonlinear temperature readout. Additional candidates comprise a TSMixer-style time/channel MLP [6], histogram gradient boosting on causal scalar features, modality-wise encoders with an MLP fusion head inspired by RTCAKENN, and the pretrained tabular model EpICL [4]. All estimate the same target without current-discharge CES. The modality-fusion comparator adapts the architectural idea to these sensor vectors.

The representative TCN and adapted LSTM receive {{TCN_EPOCHS}} and {{LSTM_EPOCHS}} adaptation epochs, respectively, from earlier TRAIN-fitted temporal models. A short-adaptation LSTM uses {{LSTM_SHORT_EPOCHS}} epochs. Longer temporal routes are separately identified as TCN-long and LSTM-long. This system comparison retains fixed training endpoints rather than choosing a different checkpoint for each evaluation design. Training schedules and initialization are tabulated in supplement S3; the capacity-matched information controls below provide the controlled tests of input contributions.

### 3.2. Information controls

An absolute-temperature ridge model uses the current normalized BES/ECEI snapshot and timing feature. A second model adds causal sensor states

\[
z^{(\tau)}_k=e^{-\delta t_k/\tau}z^{(\tau)}_{k-1}+\bigl(1-e^{-\delta t_k/\tau}\bigr)x_k^{\mathrm{sensor}}.
\]

The fixed time constants are {{SLOW_TIME_CONSTANTS}} s, initialized from the segment's initial sensor sample. BES-only and ECEI-only variants retain the corresponding channels. Ridge regularization is selected on internal TRAIN clusters and refitted on all TRAIN.

A matched neural control compares a TCN sensor-summary branch with an identical branch receiving zeros. This holds added branch capacity fixed while testing the slow-state input. Ordinary and discharge-balanced continuation routes provide optimization sensitivity controls.

### 3.3. Validation and metrics

The four designs probe different forms of generalization [12]. V1 holds out randomly assigned discharges and measures within-campaign interpolation. V2 holds out discharge clusters, testing transfer beyond related discharge groups. V3 uses an earlier-to-later rolling-origin partition, while V4 reserves a late chronological block to probe campaign-time transfer. Training sets are smaller in the chronological designs because later records are unavailable to earlier-time fitting.

Each design fits a separate model to its own TRAIN set and evaluates its internal VAL set. The results below are retrospective development estimates, rather than final held-out TEST scores. Within a design, TRAIN and VAL discharges are disjoint. Cross-design overlap is expected for these different generalization questions: the designs are not independent replications and their models cannot be averaged on an arbitrary member's VAL set.

![Separate validation experiments](figures/validation_protocol_en.pdf)

**Figure 3.** (a) Actual frozen assignments in anonymized archive-file order, one column per discharge file. The TEST assignments are shown for transparency but are not used for the reported performance. (b) Each design fits its own estimator and reports internal-VAL performance. Cross-design aggregation requires a common cohort, as defined in supplement S7.

**Table 1.** Assigned TRAIN/VAL files, supervised TRAIN rows per epoch, and common scored VAL support. Assigned files can contribute no scored rows. Resampling clusters can contain multiple discharges.

{{TRAIN_SUPPORT_TABLE}}

On eligible rows \(\mathcal Q\),

\[
\operatorname{MSE}(M)=\frac{\sum_{k\in\mathcal Q}(\widehat T^M_{i,k}-F_k)^2}{|\mathcal Q|},\quad
\operatorname{RMSE}(M)=\sqrt{\operatorname{MSE}(M)},\quad
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A)}{\operatorname{MSE}(B)}-1\right]\%.
\]

Negative change indicates smaller candidate MSE. This is a ratio of row-mean MSEs on paired rows. We report {{CI_LEVEL}}% paired cluster-bootstrap percentile intervals; RMSE interval endpoints are square roots of the stored MSE endpoints.

**Interval colours:** negative throughout; positive throughout; includes zero.

### 3.4. Combination and predictive variance

Fusion freezes TCN-long, LSTM-long and the terminal Mixer. The half rule averages TCN-long and Mixer; the uniform rule averages available experts. TRAIN-fitted simplex weights and a softmax gate test adaptive combination. Mixtures are compared with these concurrent experts. Supplement S4 supplies absolute errors and the separate CES-history-available regime.

Variance controls fix the TCN-long mean and predict positive variance from BES/ECEI, with or without Mirnov. The Gaussian negative log likelihood, up to its constant, is

\[
\mathcal L=\frac{1}{|\mathcal Q_{\mathrm{fit}}|}\sum_{k\in\mathcal Q_{\mathrm{fit}}}\frac12\left[\frac{(F_k-\mu_k)^2}{v_k}+\log v_k\right],\qquad v_k>0.
\]

An internal TRAIN subset supplies variance scaling. Evaluation reports NLL, interval width and coverage against F. Supplement S5 and S8 contain the full uncertainty readouts.

## 4. Results

### 4.1. Absolute temperature estimation

**Table 2.** RMSE in eV, point [{{CI_LEVEL}}% interval], and paired TCN/boosting MSE change. The LSTM column is the short-adaptation model. Every model is scored on the same rows within its design.

{{RMSE_TABLE}}

The TCN has smaller MSE point estimates than fast-feature boosting in all designs. The rolling-origin comparison has wider uncertainty, and the short-adaptation LSTM has the smaller RMSE point estimate there. Thus the chronological result depends on the fitted estimator and its training route.

**Table 3.** Additional sensor-only estimators relative to the representative TCN: MSE change (%) with {{CI_LEVEL}}% paired intervals. Scalar fusion is the modality-encoder adaptation, EpICL uses pretrained tabular inference, and Mixer is the temporal MLP.

{{ADDITIONAL_MODELS_TABLE}}

These comparisons expose the behaviour of the evaluated configurations on common rows. They do not isolate architecture from differences in training budget. The next comparisons instead hold the estimator family or branch capacity fixed.

### 4.2. Temporal and multimodal information

**Table 4.** Same-family ridge contrasts: adding sensor history to a snapshot, and combining diagnostics relative to BES-only or ECEI-only history models. Entries are MSE change (%) with {{CI_LEVEL}}% paired intervals.

{{INFORMATION_TABLE}}

Sensor history lowers the ridge MSE point estimate in every design. Combining BES/ECEI adds predictive value in the random and clustered partitions, while the chronological effects depend on the comparison. This identifies an input-information contribution within one estimator family.

**Table 5.** Matched slow-state branch and alternative temporal routes. MSE change (%) with {{CI_LEVEL}}% intervals. The slow/zero-input branches have the same architecture; the other references are the representative TCN.

{{MATCHED_MEMORY_TABLE}}

The slow branch has negative point estimates across designs, with a smaller incremental effect than the ridge history/snapshot contrast. These controls measure adding history to a snapshot estimator and adding slower summaries to an existing temporal estimator. Continued optimization and changing temporal architecture give partition-dependent responses.

### 4.3. Fixed versus learned combination

**Table 6.** Sensor-only fusion contrasts, MSE change (%) with {{CI_LEVEL}}% intervals. Half is the fixed TCN-long–Mixer mean; Gate/Uniform compares the learned gate with equal averaging of the concurrent experts.

{{FUSION_CHANGE_TABLE}}

The half combination has negative contrasts against its concurrent TCN across designs. Learned gating has positive contrasts against uniform averaging. Fixed combinations can therefore be useful without fitting an additional adaptive weighting function. Full member and mixture errors remain in supplement S4.

### 4.4. Continuous output and computation

![Continuous zero-CES examples](../../data/current/figures/manuscript/tcn_zero_overview_en.pdf)

**Figure 4.** CES report, TCN output and fast-feature boosting for one retained segment per design. Examples are the longest eligible original segment, with ties resolved by stored row order. {{CASE_DESCRIPTION}} CES is the scoring reference. Supplement figure S2 enlarges the V1 startup.

The model produces an output throughout each retained segment without temperature initialization. Elapsed-time cohorts and startup detail are reported in supplement S8. On the tested single-thread server CPU, feature normalization/packing plus TCN execution has median latency {{LATENCY_MEDIAN_RANGE}} ms and p99 {{LATENCY_P99_RANGE}} ms, against a nominal {{CADENCE_MS}} ms query budget.

## 5. Discussion

### 5.1. Information supplied by sensor history

The matched controls connect the estimator to a diagnostic question: what information is available beyond the instantaneous detector state? Ridge history effects establish usable temporal information, while the capacity-matched TCN branch measures its remaining incremental contribution after temporal processing. BES/ECEI complementarity varies with partition, identifying conditions in which combining the diagnostics is useful.

The physical interpretation is statistical observability of shared plasma evolution. Density-sensitive beam emission and electron emission can carry information about confinement, heating response and edge transitions that co-vary with the CES temperature report [8,10,11]. Preserving cross-discharge signal levels through TRAIN-wide normalization lets the model learn absolute-level associations as well as temporal changes. The matched controls test that predictive information; they do not measure an ion–electron energy-transfer coefficient or make detector voltage a unique thermometer.

### 5.2. Estimator choice

The TCN provides an implementable causal estimator, and the short-adaptation LSTM remains relevant to chronological transfer. Fixed mixtures offer another route to using complementary predictors. Their performance relative to learned gating favours retaining simple rules in the candidate set. A model for deployment must be selected using a fixed development rule; choosing a different minimum-error model after observing each partition is not such a rule.

### 5.3. Relation to virtual diagnostics

RTCAKENN addresses diagnostic-tolerant kinetic-profile reconstruction [1], and NN-CES addresses inference from spectra [5]. This study measures temporal and multimodal predictive information for a single KSTAR CES report using BES/ECEI. The same-family information controls, sequential examples and computational measurements jointly describe the feasibility of that input regime.

### 5.4. Limitations and validation scope

Repeated development on internal VAL can induce model-selection optimism even when no VAL label enters gradient fitting [13]. The current results therefore establish retrospective information contrasts and error estimates, not an unbiased final generalization score. A separate campaign held out from architecture, preprocessing and checkpoint decisions is needed for that claim. The chronological designs also contain few resampling clusters: increasing bootstrap draws cannot create more independent groups. Their percentile intervals are sensitivity descriptions conditional on these groups, without a calibrated finite-cluster coverage guarantee [14]. Intervals omit refitting, selection and multiplicity uncertainty; a zero-containing interval is not equivalence. Internal variance calibration is conditional because backbone/preprocessing fitting used the full outer TRAIN.

The target is a C VI report containing diagnostic and fitting variability, not an independent main-ion temperature reference. The supplied sensor geometry describes channel identifiers and relative radial alignment; individual sensor \((R,Z)\) calibration maps are not available in the current source record. Fixed channel coordinates do not establish a constant flux location relative to a moving pedestal. Accuracy where cleaned reports exist does not determine error at genuinely unlabelled frames or identify a microscopic sensor-to-temperature mechanism.

Replay retains original segment resets and archived snapshot timing. It establishes neither uninterrupted whole-shot operation nor validated temperature fluctuations at native diagnostic bandwidth. The computational benchmark excludes acquisition, synchronization, transport and PCS integration; combinations need their own complete latency assessment. Predictive-interval undercoverage also remains an obstacle to treating nominal intervals as diagnostic guarantees.

System comparisons include differences in representation, training budget and initialization; they are not equal-budget architecture rankings. The RTCAKENN-style scalar adaptation omits the published system's equilibrium inputs, spatial structure and multi-profile supervision; cross-device errors are not same-task rankings. Independent campaign evaluation, qualified signal timing/availability and an independent temperature-error reference could revise the current model, modality and uncertainty findings. Temperature feedback and rotation under the same no-CES condition remain further questions.

## 6. Conclusions

BES/ECEI histories support causal estimation of the CES-reported temperature without current-discharge CES initialization or updates. Controlled comparisons identify temporal-summary information and partition-dependent diagnostic complementarity. Fixed combinations provide a practical additional candidate, while adaptive gating and Mirnov-conditioned variance show condition-dependent behaviour. The results establish a quantitative basis for selecting and validating a CES-free virtual diagnostic.

## Data availability

Underlying KSTAR measurements and prediction traces are subject to data-access permissions and are not redistributed with the manuscript. Aggregate reports, independent audits, implementation references and source hashes accompany the research code. Numerical tables are regenerated from those reports without fitting or rescoring.

## References

[1] Shousha R, Seo J, Erickson K, Xing Z, Kim S K, Abbate J and Kolemen E 2024 Machine learning-based real-time kinetic profile reconstruction in DIII-D *Nuclear Fusion* **64** 026006. [doi:10.1088/1741-4326/ad142f](https://doi.org/10.1088/1741-4326/ad142f).

[2] Bai S, Kolter J Z and Koltun V 2018 An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

[3] Hochreiter S and Schmidhuber J 1997 Long short-term memory *Neural Computation* **9** 1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).

[4] Braun S, Jordan M I, Bach F and Holzmüller D 2026 EpICL: Epistemic tabular foundation models for full Bayesian inference. [arXiv:2612.04473](https://arxiv.org/abs/2612.04473). Preprint; the evaluated implementation and pretrained configuration are pinned in the accompanying provenance.

[5] Lee J K, Ko W H, Lee H H, Kim B, Lee Y H, Shin G W, Kim J and Lee J M 2026 Neural network-based analysis of charge exchange spectra in KSTAR *Fusion Engineering and Design* **222** 115518. [doi:10.1016/j.fusengdes.2025.115518](https://doi.org/10.1016/j.fusengdes.2025.115518).

[6] Chen S-A, Li C-L, Yoder N, Arik S O and Pfister T 2023 TSMixer: An all-MLP architecture for time series forecasting. [arXiv:2303.06053](https://arxiv.org/abs/2303.06053).

[7] Lee G S et al 2001 Design and construction of the KSTAR tokamak *Nuclear Fusion* **41** 1515–1523. [doi:10.1088/0029-5515/41/10/318](https://doi.org/10.1088/0029-5515/41/10/318).

[8] Lee S G et al 2022 Overview and recent progress of KSTAR diagnostics *Journal of Instrumentation* **17** C01065. [doi:10.1088/1748-0221/17/01/C01065](https://doi.org/10.1088/1748-0221/17/01/C01065).

[9] Ko W-H, Lee H, Seo D and Kwon M 2010 Charge exchange spectroscopy system calibration for ion temperature measurement in KSTAR *Review of Scientific Instruments* **81** 10D740. [doi:10.1063/1.3496991](https://doi.org/10.1063/1.3496991).

[10] Nam Y U, Zoletnik S, Lampert M, Kovácsik Á and Wi H M 2014 Edge electron density profiles and fluctuations measured by two-dimensional beam emission spectroscopy in the KSTAR *Review of Scientific Instruments* **85** 11E434. [doi:10.1063/1.4894839](https://doi.org/10.1063/1.4894839).

[11] Yun G S et al 2014 Quasi 3D ECE imaging system for study of MHD instabilities in KSTAR *Review of Scientific Instruments* **85** 11D820. [doi:10.1063/1.4890401](https://doi.org/10.1063/1.4890401).

[12] Roberts D R et al 2017 Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure *Ecography* **40** 913–929. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).

[13] Varma S and Simon R 2006 Bias in error estimation when using cross-validation for model selection *BMC Bioinformatics* **7** 91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).

[14] Cameron A C and Miller D L 2015 A practitioner's guide to cluster-robust inference *Journal of Human Resources* **50** 317–372. [doi:10.3368/jhr.50.2.317](https://doi.org/10.3368/jhr.50.2.317).
