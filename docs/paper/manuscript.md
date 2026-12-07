# Temporal information in fast diagnostics for causal virtual sensing of pedestal-top ion temperature in KSTAR

## Abstract

We estimate the CES-reported ion temperature at a KSTAR pedestal-top measurement channel using BES and ECEI, without current-discharge CES input at initialization or during inference. A temporal convolutional network (TCN) has RMSE values of 268.7, 282.1, 409.0, 316.2 eV across four internal validation designs. Its MSE contrasts against fast-feature boosting are negative in all designs, with intervals excluding zero in V1, V2, V4. Same-family ridge controls show an incremental contribution from causal sensor histories and condition-dependent benefits from combining BES and ECEI. Capacity-matched TCN branches isolate the smaller contribution of an additional slow sensor state. A fixed TCN–Mixer combination reduces error relative to its concurrent TCN in several designs, whereas learned gating is less consistent. Mirnov-conditioned variance changes depend on the partition, and nominal predictive intervals undercover. These results quantify usable temporal and multimodal information for a CES-free virtual diagnostic. Evaluation uses retained continuous segments from reused internal validation data.

**Keywords:** KSTAR; ion temperature; virtual diagnostic; BES; ECEI; causal estimation.

## 1. Introduction

Ion-temperature evolution helps characterize edge plasma behaviour and confinement. Charge-exchange spectroscopy (CES) infers temperature and rotation from spectral linewidth and displacement, using sufficient photon signal, spectral fitting and calibration [5]. These processing requirements distinguish an acquired optical signal from an available calibrated temperature. Beam interruptions and unsuccessful fits can also leave gaps in the processed record.

We consider the operating condition in which no processed CES temperature from the current discharge is supplied to the estimator. Previous discharges provide supervision; current and past BES/ECEI measurements provide the inference input. The task is to estimate both the absolute reported-temperature level and its evolution from those sensors, without a measured temperature anchor.

RTCAKENN provides a precedent for kinetic-profile reconstruction with incomplete diagnostic inputs [1], while KSTAR NN-CES addresses neural parameter inference from measured spectra [5]. Our focus is the temporal and multimodal information available from BES/ECEI at one KSTAR measurement line. We compare temporal convolutions [2], recurrent networks [3], fast-feature boosting, a scalar modality-fusion adaptation and EpICL [4], then use matched controls to identify which input information contributes.

The study asks how accurately this CES-free estimator operates, what sensor histories add beyond snapshots, and how BES/ECEI complementarity varies with discharge partitioning. Fixed and learned model combinations and conditional variance heads provide additional tests of how that information can be used.

## 2. Measurements and estimation task

### 2.1. Target and sensor archive

The target \(F_k\) is the processed C VI CES temperature report at channel 18, major radius 2.198 m at the midplane, described in the acquisition record as the pedestal-top location. The archive covers the 2022 campaign, discharges 30801--32751. Throughout this paper, \(T_i\) denotes this spectroscopic report. A BES subarray and selected ECEI channels supply detector signals whose joint evolution is mapped to that target.

Snapshots are aligned to the nominal 10 ms grid. The source contains 641 discharge files and 247,207 rows; removing designated boundary bookkeeping rows leaves 245,925 grid rows. These descriptive totals differ from supervised and scored support. The inherited treatment removes instrument-held target repeats and temperatures above 3000 eV. Missing labels remain unlabelled. Sensor and target normalization use TRAIN statistics; per-discharge normalization is disabled. The main point estimator uses BES/ECEI; Mirnov enters the separate variance control.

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

The representative TCN projects its input to width 128, then applies 6 causal residual blocks with kernel size 3 and dilation sequence 1, 2, 4, 8, 16, 32. Its receptive field spans 127 input rows. The compatibility interface has 35 slots; the ZERO adapter activates normalized BES/ECEI and the intersample clock, with reserved CES, Mirnov and anchor slots fixed to zero. Missing sensor entries use the frozen TRAIN-mean fill.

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

The LSTM comparator has one recurrent layer with 64 hidden units and a nonlinear temperature readout. Existing checkpoints, continued TCN/LSTM routes and a TSMixer-style time/channel MLP [6] provide the temporal candidates. Their registered endpoints and checkpoint identities are retained in supplement S3. A histogram-based gradient-boosting reference predicts absolute F from causal scalar features. The scalar RTCAKENN-style and EpICL configurations are detailed with their results in supplement S8.

### 3.2. Information controls

An absolute-temperature ridge model uses the current normalized BES/ECEI snapshot and timing feature. A second model adds causal sensor states

\[
z^{(\tau)}_k=e^{-\delta t_k/\tau}z^{(\tau)}_{k-1}+\bigl(1-e^{-\delta t_k/\tau}\bigr)x_k^{\mathrm{sensor}}.
\]

The fixed time constants are 0.1, 1, 5 s, initialized from the segment's initial sensor sample. BES-only and ECEI-only variants retain the corresponding channels. Ridge regularization is selected on internal TRAIN clusters and refitted on all TRAIN.

A matched neural control compares a TCN sensor-summary branch with an identical branch receiving zeros. This holds added branch capacity fixed while testing the slow-state input. Ordinary and discharge-balanced continuation routes provide optimization sensitivity controls.

### 3.3. Validation and metrics

V1 uses random discharge partitioning, V2 discharge-cluster partitioning, V3 rolling-origin evaluation and V4 a later chronological block. We evaluate the stored unit of each design, fitting a separate model to its corresponding TRAIN set. TRAIN and evaluation discharges are disjoint within each experiment.

![Separate validation experiments](figures/validation_protocol_en.pdf)

**Figure 3.** Each row is a separate split experiment. Membership may overlap between rows. Combining their fitted models requires a common evaluation cohort excluded from all member TRAIN sets; the registered ensemble extension is specified in supplement S7.

**Table 1.** Common scored support within each design. Resampling clusters can contain multiple discharges.

| Design | Scored rows | Discharges | Resampling clusters |
|---|---|---|---|
| V1 | 29,787 | 73 | 38 |
| V2 | 26,461 | 71 | 33 |
| V3 | 28,448 | 58 | 7 |
| V4 | 28,096 | 61 | 5 |

On eligible rows \(\mathcal Q\),

\[
\operatorname{MSE}(M)=\frac{\sum_{k\in\mathcal Q}(\widehat T^M_{i,k}-F_k)^2}{|\mathcal Q|},\quad
\operatorname{RMSE}(M)=\sqrt{\operatorname{MSE}(M)},\quad
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A)}{\operatorname{MSE}(B)}-1\right]\%.
\]

Negative change indicates smaller candidate MSE. This is a ratio of row-mean MSEs on paired rows. We report 95% paired cluster-bootstrap percentile intervals; RMSE interval endpoints are square roots of the stored MSE endpoints.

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

**Table 2.** RMSE in eV, point [95% interval], and the paired TCN/boosting MSE change. Every model is scored on the same rows within its design.

| Design | TCN | Earlier LSTM | Fast-feature boosting | TCN / boosting MSE change |
|---|---|---|---|---|
| V1 | 268.7 [214.6, 334.2] | 331.4 [269.8, 418.7] | 316.3 [254.0, 394.1] | -27.82% [-35.57, -15.58]; excludes zero |
| V2 | 282.1 [226.1, 349.0] | 352.5 [278.6, 442.6] | 342.1 [278.4, 414.1] | -32.04% [-45.21, -17.27]; excludes zero |
| V3 | 409.0 [288.9, 430.4] | 322.4 [294.1, 378.9] | 465.0 [287.5, 624.8] | -22.63% [-59.06, +15.60]; includes zero |
| V4 | 316.2 [293.7, 353.6] | 331.4 [304.2, 383.0] | 378.4 [341.9, 390.8] | -30.18% [-42.37, -2.79]; excludes zero |

The TCN has smaller MSE point estimates than fast-feature boosting in all designs. The rolling-origin comparison has wider uncertainty, and the earlier LSTM has the smaller RMSE point estimate there. Thus model and training history affect the chronological result. Supplement S8 preserves the initial-to-continued TCN contrasts and the additional method comparisons.

### 4.2. Temporal and multimodal information

**Table 3.** Same-family ridge contrasts: adding sensor history to a snapshot, and combining diagnostics relative to BES-only or ECEI-only history models. Entries are MSE change (%) with 95% paired intervals.

| Design | History / snapshot | Both / BES | Both / ECEI |
|---|---|---|---|
| V1 | -17.85% [-29.11, -2.93]; yes | -15.91% [-26.67, -2.05]; yes | -15.33% [-25.03, -3.04]; yes |
| V2 | -20.73% [-30.70, -8.71]; yes | -12.66% [-22.56, -0.74]; yes | -32.58% [-43.51, -17.23]; yes |
| V3 | -12.18% [-18.96, +2.71]; no | +80.21% [-5.56, +295.13]; no | +5.53% [-16.24, +23.40]; no |
| V4 | -7.79% [-10.94, -3.62]; yes | -10.45% [-25.54, +3.37]; no | -8.42% [-17.48, -1.49]; yes |

Sensor history lowers the ridge MSE point estimate in every design. Combining BES/ECEI adds predictive value in the random and clustered partitions, while the chronological effects depend on the comparison. This identifies an input-information contribution within one estimator family.

**Table 4.** Matched slow-state branch and alternative temporal routes. MSE change (%) with 95% intervals. The slow/zero-input branches have the same architecture; the other references are the stored TCN.

| Design | Slow / zero-input branch | Continued / stored TCN | Mixer / stored TCN |
|---|---|---|---|
| V1 | -0.42% [-0.89, +0.01]; no | +0.85% [-1.84, +5.16]; no | -6.08% [-20.81, +10.88]; no |
| V2 | -0.24% [-0.43, -0.05]; yes | -6.96% [-13.25, -0.05]; yes | -5.90% [-10.76, -0.06]; yes |
| V3 | -1.77% [-4.29, -0.28]; yes | +0.31% [-4.54, +13.17]; no | +3.23% [-16.92, +99.06]; no |
| V4 | -0.56% [-0.99, +0.47]; no | +8.05% [-0.18, +12.27]; no | +20.20% [-7.98, +42.42]; no |

The slow branch has negative point estimates across designs, with a smaller incremental effect than the ridge history/snapshot contrast. These controls measure adding history to a snapshot estimator and adding slower summaries to an existing temporal estimator. Continued optimization and changing temporal architecture give partition-dependent responses.

### 4.3. Fixed versus learned combination

**Table 5.** ZERO fusion contrasts, MSE change (%) with 95% intervals. Half is the fixed TCN–Mixer mean; Gate/Uniform compares the learned gate with equal averaging of the concurrent experts.

| Design | Half TCN-Mixer / TCN | Half / Mixer | Gate / uniform |
|---|---|---|---|
| V1 | -12.45% [-21.51, -3.85]; yes | -5.99% [-13.64, +0.97]; no | +2.88% [-5.20, +14.21]; no |
| V2 | -6.46% [-11.59, -2.08]; yes | -7.52% [-10.87, -3.93]; yes | +4.60% [+0.54, +10.88]; yes |
| V3 | -6.59% [-16.34, +27.04]; no | -9.23% [-32.17, -3.20]; yes | +20.49% [+13.07, +71.54]; yes |
| V4 | -3.88% [-9.20, -0.27]; yes | -13.60% [-21.85, +1.25]; no | +14.65% [-12.34, +33.41]; no |

The half combination has negative contrasts against its concurrent TCN across designs. Learned gating has positive contrasts against uniform averaging. Fixed combinations can therefore be useful without fitting an additional adaptive weighting function. Full member and mixture errors remain in supplement S4.

### 4.4. Continuous output and computation

![Continuous zero-CES examples](../../data/current/figures/tcn_zero_overview.png)

**Figure 4.** CES report, TCN output and fast-feature boosting for one retained segment per design. Examples are the longest eligible original segment, with ties resolved by stored row order. V1: discharge 31094, retained duration 14.49 s; V2: discharge 31325, retained duration 8.49 s; V3: discharge 31907, retained duration 8.95 s; V4: discharge 31937, retained duration 15.24 s. CES is the scoring reference. Supplement figure S2 enlarges the V1 startup.

The model produces an output throughout each retained segment without temperature initialization. Elapsed-time cohorts and startup detail are reported in supplement S8. On the tested single-thread server CPU, feature normalization/packing plus TCN execution has median latency 2.343–2.363 ms and p99 2.436–2.494 ms, against a nominal 10 ms query budget.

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
