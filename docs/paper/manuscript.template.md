# Temporal information in fast diagnostics for causal virtual sensing of pedestal-top ion temperature in KSTAR

## Abstract

We estimate the CES-reported ion temperature at a KSTAR pedestal-top measurement channel using BES and ECEI, without current-discharge CES input at initialization or during inference. A temporal convolutional network (TCN) has RMSE values of {{ABSTRACT_RMSE}} across four internal validation designs. Its MSE contrasts against fast-feature boosting are negative in all designs, with intervals excluding zero in {{TCN_EXCLUDING_DESIGNS}}. Same-family ridge controls show an incremental contribution from causal sensor histories and condition-dependent benefits from combining BES and ECEI. Capacity-matched TCN branches isolate the smaller contribution of an additional slow sensor state. A fixed TCN–Mixer combination reduces error relative to its concurrent TCN in several designs, whereas learned gating is less consistent. Mirnov-conditioned variance changes depend on the partition, and nominal predictive intervals undercover. These results quantify usable temporal and multimodal information for a CES-free virtual diagnostic. Evaluation uses retained continuous segments from reused internal validation data.

**Keywords:** KSTAR; ion temperature; virtual diagnostic; BES; ECEI; causal estimation.

## 1. Introduction

Ion-temperature evolution helps characterize edge plasma behaviour and confinement. Charge-exchange spectroscopy (CES) infers temperature and rotation from spectral linewidth and displacement, using sufficient photon signal, spectral fitting and calibration [5]. These processing requirements distinguish an acquired optical signal from an available calibrated temperature. Beam interruptions and unsuccessful fits can also leave gaps in the processed record.

We consider the operating condition in which no processed CES temperature from the current discharge is supplied to the estimator. Previous discharges provide supervision; current and past BES/ECEI measurements provide the inference input. The task is to estimate both the absolute reported-temperature level and its evolution from those sensors, without a measured temperature anchor.

RTCAKENN provides a precedent for kinetic-profile reconstruction with incomplete diagnostic inputs [1], while KSTAR NN-CES addresses neural parameter inference from measured spectra [5]. Our focus is the temporal and multimodal information available from BES/ECEI at one KSTAR measurement line. We compare temporal convolutions [2], recurrent networks [3], fast-feature boosting, a scalar modality-fusion adaptation and EpICL [4], then use matched controls to identify which input information contributes.

The study asks how accurately this CES-free estimator operates, what sensor histories add beyond snapshots, and how BES/ECEI complementarity varies with discharge partitioning. Fixed and learned model combinations and conditional variance heads provide additional tests of how that information can be used.

## 2. Measurements and estimation task

### 2.1. Target and sensor archive

The target \(F_k\) is the processed C VI CES temperature report at channel {{CES_CHANNEL}}, major radius {{RADIUS_M}} m at the midplane, described in the acquisition record as the pedestal-top location. The archive covers the {{CAMPAIGN_YEAR}} campaign, discharges {{SHOT_RANGE}}. Throughout this paper, \(T_i\) denotes this spectroscopic report. A BES subarray and selected ECEI channels supply detector signals whose joint evolution is mapped to that target.

Snapshots are aligned to the nominal {{CADENCE_MS}} ms grid. The source contains {{SOURCE_FILES}} discharge files and {{SOURCE_ROWS}} rows; removing designated boundary bookkeeping rows leaves {{GRID_ROWS}} grid rows. These descriptive totals differ from supervised and scored support. The inherited treatment removes instrument-held target repeats and temperatures above {{TARGET_CUT_EV}} eV. Missing labels remain unlabelled. Sensor and target normalization use TRAIN statistics; per-discharge normalization is disabled. The main point estimator uses BES/ECEI; Mirnov enters the separate variance control.

### 2.2. Causal input and state

![Training and causal inference](figures/method_overview_en.pdf)

**Figure 1.** TRAIN discharges supply normalization and CES supervision. During replay, frozen TRAIN statistics and current/past sensors drive the model; the evaluation-discharge CES report is used for scoring only.

Let \(x_k\) be the sensor vector available at \(t_k\), and \(\delta t_k\) the intersample interval. A sensor-state estimator has the form

\[
h_k=f_\theta(x_k,\delta t_k,h_{k-1}),\qquad \widehat T_{i,k}=g_\theta(h_k).
\]

The zero-CES adapter initializes without a measured temperature and supplies no CES history or temperature-output feedback. Sensor state advances through every retained row, including rows without a scorable target. State resets follow the original continuous-segment boundaries. All model comparisons within a design use identical eligible rows with finite cleaned \(F_k\).

## 3. Estimators and evaluation

### 3.1. Temporal temperature estimators

The representative TCN projects its input to width {{TCN_WIDTH}}, then applies {{TCN_BLOCKS}} causal residual blocks with kernel size {{TCN_KERNEL}} and dilation sequence {{TCN_DILATIONS}}. Its receptive field spans {{TCN_FIELD}} input rows. The compatibility interface has {{INPUT_WIDTH}} slots; the ZERO adapter activates normalized BES/ECEI and the intersample clock, with reserved CES, Mirnov and anchor slots fixed to zero. Missing sensor entries use the frozen TRAIN-mean fill.

![Representative causal TCN](figures/tcn_architecture_en.pdf)

**Figure 2.** Normalized sensors pass through feature projection and causal residual convolutions. LayerNorm acts over features at each time. The F readout is converted to eV with TRAIN target statistics. Past activations are cached for sequential inference; dropout is disabled at inference.

Writing lag-indexed convolution weights as \(W_{\ell,q}\), a block is

\[
\begin{aligned}
z_{\ell,k}&=\operatorname{GELU}(\operatorname{LN}_{\ell}(h_{\ell-1,k})),\\
h_{\ell,k}&=h_{\ell-1,k}+\operatorname{Dropout}\!\left[\operatorname{GELU}\!\left(b_\ell+\sum_{q=0}^{K-1}W_{\ell,q}z_{\ell,k-qd_\ell}\right)\right].
\end{aligned}
\]

Here \(d_\ell\) is dilation and \(K\) the kernel size. Unavailable pre-segment activations are zero padded. The normalized F output is restored as \(\widehat T_{i,k}=\mu_T+\sigma_T\widehat f_k\), using frozen TRAIN statistics. The inherited additional output head is unused in this F-only experiment.

The LSTM comparator has one recurrent layer with {{LSTM_HIDDEN}} hidden units and a nonlinear temperature readout. Existing checkpoints, continued TCN/LSTM routes and a TSMixer-style time/channel MLP [6] provide the temporal candidates. Their registered endpoints and checkpoint identities are retained in supplement S3. A histogram-based gradient-boosting reference predicts absolute F from causal scalar features. The scalar RTCAKENN-style and EpICL configurations are detailed with their results in supplement S8.

### 3.2. Information controls

An absolute-temperature ridge model uses the current normalized BES/ECEI snapshot and timing feature. A second model adds causal sensor states

\[
z^{(\tau)}_k=e^{-\delta t_k/\tau}z^{(\tau)}_{k-1}+\bigl(1-e^{-\delta t_k/\tau}\bigr)x_k^{\mathrm{sensor}}.
\]

The fixed time constants are {{SLOW_TIME_CONSTANTS}} s, initialized from the segment's initial sensor sample. BES-only and ECEI-only variants retain the corresponding channels. Ridge regularization is selected on internal TRAIN clusters and refitted on all TRAIN.

A matched neural control compares a TCN sensor-summary branch with an identical branch receiving zeros. This holds added branch capacity fixed while testing the slow-state input. Ordinary and discharge-balanced continuation routes provide optimization sensitivity controls.

### 3.3. Validation and metrics

V1 uses random discharge partitioning, V2 discharge-cluster partitioning, V3 rolling-origin evaluation and V4 a later chronological block. We evaluate the stored unit of each design, fitting a separate model to its corresponding TRAIN set. TRAIN and evaluation discharges are disjoint within each experiment.

![Separate validation experiments](figures/validation_protocol_en.pdf)

**Figure 3.** Each row is a separate split experiment. Membership may overlap between rows. Combining their fitted models requires a common evaluation cohort excluded from all member TRAIN sets; the registered ensemble extension is specified in supplement S7.

**Table 1.** Common scored support within each design. Resampling clusters can contain multiple discharges.

{{SUPPORT_TABLE}}

On eligible rows \(\mathcal Q\),

\[
\operatorname{MSE}(M)=\frac{\sum_{k\in\mathcal Q}(\widehat T^M_{i,k}-F_k)^2}{|\mathcal Q|},\quad
\operatorname{RMSE}(M)=\sqrt{\operatorname{MSE}(M)},\quad
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A)}{\operatorname{MSE}(B)}-1\right]\%.
\]

Negative change indicates smaller candidate MSE. This is a ratio of row-mean MSEs on paired rows. We report {{CI_LEVEL}}% paired cluster-bootstrap percentile intervals; RMSE interval endpoints are square roots of the stored MSE endpoints.

**Interval colours:** negative throughout; positive throughout; includes zero.

### 3.4. Combination and predictive variance

Fusion freezes the ordinary continued TCN/LSTM and terminal Mixer. The half rule averages TCN and Mixer; the uniform rule averages available experts. TRAIN-fitted simplex weights and a softmax gate test adaptive combination. These experts are the B149/B150 versions, whereas table 2 retains the earlier representative checkpoints. Supplement S4 supplies absolute errors and the separate CES-history-available regime.

Variance controls fix the continued TCN mean and predict positive variance from BES/ECEI, with or without Mirnov. The Gaussian negative log likelihood, up to its constant, is

\[
\mathcal L=\frac{1}{|\mathcal Q_{\mathrm{fit}}|}\sum_{k\in\mathcal Q_{\mathrm{fit}}}\frac12\left[\frac{(F_k-\mu_k)^2}{v_k}+\log v_k\right],\qquad v_k>0.
\]

An internal TRAIN subset supplies variance scaling. Evaluation reports NLL, interval width and coverage against F. Supplement S5 and S8 contain the full uncertainty readouts.

## 4. Results

### 4.1. Absolute temperature estimation

**Table 2.** RMSE in eV, point [{{CI_LEVEL}}% interval], and the paired TCN/boosting MSE change. Every model is scored on the same rows within its design.

{{RMSE_TABLE}}

The TCN has smaller MSE point estimates than fast-feature boosting in all designs. The rolling-origin comparison has wider uncertainty, and the earlier LSTM has the smaller RMSE point estimate there. Thus model and training history affect the chronological result. Supplement S8 preserves the initial-to-continued TCN contrasts and the additional method comparisons.

### 4.2. Temporal and multimodal information

**Table 3.** Same-family ridge contrasts: adding sensor history to a snapshot, and combining diagnostics relative to BES-only or ECEI-only history models. Entries are MSE change (%) with {{CI_LEVEL}}% paired intervals.

{{INFORMATION_TABLE}}

Sensor history lowers the ridge MSE point estimate in every design. Combining BES/ECEI adds predictive value in the random and clustered partitions, while the chronological effects depend on the comparison. This identifies an input-information contribution within one estimator family.

**Table 4.** Matched slow-state branch and alternative temporal routes. MSE change (%) with {{CI_LEVEL}}% intervals. The slow/zero-input branches have the same architecture; the other references are the stored TCN.

{{MATCHED_MEMORY_TABLE}}

The slow branch has negative point estimates across designs, with a smaller incremental effect than the ridge history/snapshot contrast. These controls measure adding history to a snapshot estimator and adding slower summaries to an existing temporal estimator. Continued optimization and changing temporal architecture give partition-dependent responses.

### 4.3. Fixed versus learned combination

**Table 5.** ZERO fusion contrasts, MSE change (%) with {{CI_LEVEL}}% intervals. Half is the fixed TCN–Mixer mean; Gate/Uniform compares the learned gate with equal averaging of the concurrent experts.

{{FUSION_CHANGE_TABLE}}

The half combination has negative contrasts against its concurrent TCN across designs. Learned gating has positive contrasts against uniform averaging. Fixed combinations can therefore be useful without fitting an additional adaptive weighting function. Full member and mixture errors remain in supplement S4.

### 4.4. Continuous output and computation

![Continuous zero-CES examples](../../data/current/figures/tcn_zero_overview.png)

**Figure 4.** CES report, TCN output and fast-feature boosting for one retained segment per design. Examples are the longest eligible original segment, with ties resolved by stored row order. {{CASE_DESCRIPTION}} CES is the scoring reference. Supplement figure S2 enlarges the V1 startup.

The model produces an output throughout each retained segment without temperature initialization. Elapsed-time cohorts and startup detail are reported in supplement S8. On the tested single-thread server CPU, feature normalization/packing plus TCN execution has median latency {{LATENCY_MEDIAN_RANGE}} ms and p99 {{LATENCY_P99_RANGE}} ms, against a nominal {{CADENCE_MS}} ms query budget.

### 4.5. Predictive variance

Mirnov changes fixed-mean NLL in different directions across designs; the V4 reduction accompanies wider intervals. Nominal prediction intervals undercover in all designs. Supplement S5 and S8 show the corresponding NLL, width and coverage together, making the accuracy–uncertainty trade-off explicit.

## 5. Discussion

### 5.1. Information supplied by sensor history

The matched controls connect the estimator to a diagnostic question: what information is available beyond the instantaneous detector state? Ridge history effects establish usable temporal information, while the capacity-matched TCN branch measures its remaining incremental contribution after temporal processing. BES/ECEI complementarity varies with partition, identifying conditions in which combining the diagnostics is useful.

Sensor state and predicted-temperature feedback are two representations of available past information. Feedback can change finite-memory retention and optimization without adding a new measurement. The registered sensor/feedback controls will test whether that representation improves on sensor memory alone.

### 5.2. Estimator choice

The stored TCN provides an implementable causal estimator, and the earlier LSTM remains relevant to the chronological case. Fixed mixtures offer another route to using complementary predictors. Their performance relative to learned gating favours retaining simple rules in the candidate set. The cross-design ensemble in supplement S7 directly tests combining the existing V1–V4 TCN models.

### 5.3. Relation to virtual diagnostics

RTCAKENN addresses diagnostic-tolerant kinetic-profile reconstruction [1], and NN-CES addresses inference from spectra [5]. This study measures temporal and multimodal predictive information for a single KSTAR CES report using BES/ECEI. The same-family information controls, sequential examples and computational measurements jointly describe the feasibility of that input regime.

### 5.4. Limitations and validation scope

The evidence is retrospective: internal VAL has been reused, only stored units of the four designs are evaluated, and the chronological units have relatively few resampling clusters. Intervals condition on fitted checkpoints and observed groups; they omit refitting, selection and multiplicity uncertainty. A zero-containing interval is not equivalence. Internal calibration is conditional because backbone/preprocessing fitting used the full outer TRAIN. Cross-design ensembles must exclude every member's TRAIN, and their common-cohort scores are distinct from the original validation scores.

The target is a C VI report containing diagnostic and fitting variability, not an independent main-ion temperature reference. Fixed channel coordinates do not establish a constant flux location relative to a moving pedestal. Accuracy where cleaned reports exist does not determine error at genuinely unlabelled frames or identify a microscopic sensor-to-temperature mechanism.

Replay retains original segment resets and archived snapshot timing. It establishes neither uninterrupted whole-shot operation nor validated temperature fluctuations at native diagnostic bandwidth. The computational benchmark excludes acquisition, synchronization, transport and PCS integration; combinations need their own complete latency assessment. Predictive-interval undercoverage also remains an obstacle to treating nominal intervals as diagnostic guarantees.

System comparisons include differences in representation, training budget and checkpoint ancestry. The RTCAKENN-style scalar adaptation omits the published system's equilibrium inputs, spatial structure and multi-profile supervision; cross-device errors are not same-task rankings. Independent campaign evaluation, qualified signal timing/availability and an independent temperature-error reference could revise the current model, modality and uncertainty findings. Matched TCN modality/feedback/delay results are integrated only after audit; rotation under the same no-CES condition remains future work.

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
