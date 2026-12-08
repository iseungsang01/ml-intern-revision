# CES-free ion-temperature estimation at the KSTAR pedestal top with temporal convolution and beam emission

## Abstract

We estimate local CES-reported ion temperature in KSTAR from fast diagnostic histories, with no CES measurement from the current discharge available to the estimator. We distinguish temperature-level accuracy from rapid-change tracking on the CES reporting grid.

{{ROLL_ABS_EN}}

A larger chronological evaluation of detector snapshots tests the BES-only TCN against the training-mean reference. Adding BES also reduced pooled error in matched models already receiving measured beam inputs.

**Keywords:** KSTAR; ion temperature; BES; Mirnov; virtual diagnostic; chronological evaluation.

## 1. Introduction

Ion-temperature evolution characterizes edge transport in KSTAR [6,7,14]. Charge-exchange spectroscopy (CES) provides this measurement from calibrated spectra [4,8]. We ask whether fast diagnostics can estimate temperature at one pedestal-top channel without current-discharge CES input. This is relevant when usable CES fits are sparse or delayed and auxiliary signals remain available.

The pedestal ion-temperature trajectory can help compare changes in edge confinement, including H-mode evolution and conditions with or without edge-localized modes [14]. BES is itself beam dependent [9]. When its illuminating beam is interrupted, the causal window may retain earlier measurements. The retained CES reports do not establish accuracy during sustained beam-off periods.

BES responds to density-related beam emission [9], and ECEI observes electron-temperature-related emission [10]. Their histories may carry information about plasma evolution shared with the ion temperature. Related work reconstructs kinetic profiles from multiple diagnostics [1] or infers parameters from measured CES spectra [4]. We train on earlier CES reports and infer temperature from local optical signals alone, without temperature feedback.

We use constant TRAIN-mean persistence as the sensor-free reference. Temporal convolution [2], recurrent processing [3] and time/channel mixing [5] test how neural estimators use the available window. Within the TCN, matched history and channel removals isolate the information supplied by past samples and by each diagnostic.

We evaluate two data regimes within the campaign. The native-rate subset compares the information supplied by BES window summaries and by additional diagnostics within one TCN architecture. The larger snapshot cohort evaluates how broadly optical information supports temperature estimation and how it adds to recorded beam variables. Both regimes compare temperatures on the CES reporting grid.

## 2. Experimental setup and evaluation cohort

The target is the reported C VI temperature from CES channel {{CES_CHANNEL}} at \(R={{RADIUS_M}}\) m and \(Z={{TARGET_Z_M}}\) m. The acquisition record identifies it as a pedestal-top channel. The inputs are {{BES_CHANNELS}} BES channels ({{BES_CHANNEL_GROUPS}}) and {{ECEI_CHANNELS}} ECEI channels ({{ECEI_CHANNEL_GROUP}}), described as radially close to this channel (figure 1).

![Nominal KSTAR diagnostic channel map in the R–Z plane](../../data/current/figures/paper_baselines/baseline_geometry_en.pdf)

**Figure 1. Nominal KSTAR diagnostic layout.** The nine BES channels (a) and four ECEI channels (b) use common \(R,Z\) axes. The diamond marks the CES channel. The labelled positions were digitized from the supplied diagnostic drawing. Discharge-specific calibration and flux-surface alignment remain unverified.

The archive covers the {{CAMPAIGN_YEAR}} campaign, discharges {{SHOT_RANGE}}. Optical inputs are detector snapshots on the nominal {{CADENCE_MS}} ms grid. Only valid CES reports contribute a target for training or evaluation. Sensor frames with missing CES can still enter later causal input windows.

Run groups join successive delivered shot numbers separated by at most {{PRIMARY_CLUSTER_GAP}}. Entire groups are assigned chronologically to development or evaluation. Development contains {{PRIMARY_DEV_ROWS}} labelled frames in {{PRIMARY_DEV_GROUPS}} groups and supplies normalization and training-endpoint selection. All primary contrasts use the same {{PRIMARY_TEST_ROWS}} scored frames from {{PRIMARY_TEST_GROUPS}} later groups. The snapshot MLP reads one current sensor row. The matched current-sensor TCN retains the time window and its timing and validity information while masking earlier sensor values. Section 5 gives the detailed protocol.

{{NATIVE_SETUP_EN}}

At each query the estimator uses a causal sensor window and frozen TRAIN statistics. The high-rate snapshot TCN uses one instantaneous BES sample per grid step in a history of up to 31 rows. Its comparisons add waveform summaries at each step. The wider-cohort TCN receives at most {{PRIMARY_CONTEXT}} rows. Its current-sensor control masks earlier values while retaining timing and validity indicators. Additional-diagnostic contrasts share signal-availability flags. Row-weighted error gives equal weight to frames. Group-equal error and paired intervals use run groups.

## 3. Results
### 3.1. High-rate BES inputs to the TCN

**Within-window BES peak timing reduced the TCN's temperature estimation error.**

{{ROLL_RESULTS_EN}}

### 3.2. Optical snapshot accuracy in the larger cohort

**{{PERSISTENCE_SUMMARY}}**

Figure 4 shows CES-reported temperatures and BES estimates for two discharges with near-continuous scoring. In (a), the estimate follows the elevated temperature and its late decline. The separation from the constant reference is most apparent during the sustained high-temperature phase. Panel (b) shows how the same estimator tracks a shorter discharge interval.

![CES and model traces on held-out discharges](../../data/current/figures/paper_baselines/baseline_traces_en.pdf)

**Figure 4. Temperature evolution and absolute error in two KSTAR discharges.** For each discharge the upper panel shows CES reports (points), BES-only TCN (blue) and TRAIN-mean persistence (dashed). The lower panel shows absolute errors on the same time axis. For (a) and (b), we chose the run groups nearest the 15th and 50th percentile ranks of the group MSE contrast with an eligible discharge. Eligibility required at least 100 scored frames and no gap longer than 50 ms. The plotted discharge has the most eligible scored frames in its group. These are illustrative traces.

{{PRIMARY_RESULTS}}

{{PERSISTENCE_RESULTS}}

Appendix S2 gives the paired comparisons among alternative snapshot-cohort models.

The primary model comparisons use the same scored frames and neural training budget. Figure 5 shows that at the high end of the CES temperature range, predictions tend to fall below the equality line.

![Prediction versus reported temperature on all scored frames](../../data/current/figures/paper_baselines/baseline_parity_en.pdf)

**Figure 5.** Joint density of prediction and CES-reported temperature across the full evaluation cohort. The axes, binning and logarithmic colour scale are common. The dashed line marks equal values.

### 3.3. Tracking changes within a discharge

**Sensor history improved 100 ms temperature-change tracking in the matched TCN comparison.**

{{CURRENT_TCN_RESULTS}}

To test within-discharge tracking, we paired two available CES reports within each discharge at fixed lags of 20, 100 and 300 ms, allowing a 5 ms tolerance. We evaluated absolute change error on all pairs and directional hit rates for measured changes of at least 100 eV in either direction.

{{CHANGE_SUMMARY}}

{{CHANGE_BASELINE_SUMMARY}}

Figure 6 compares direction and change error across the evaluated lags.

![Temperature-change tracking with matched TCNs](../../data/current/figures/paper_baselines/baseline_change_en.pdf)

**Figure 6.** Direction hit rates and change MAE versus lag for matched TCNs. Appendix S4 gives paired intervals and the zero-change persistence comparison.

### 3.4. Contributions of optical history and diagnostic channels

**The effects of removing sensor inputs varied with elapsed discharge time and sensor activity.**

{{INTERPRETATION_RESULTS}}

**Table 5.** Whole-cohort MSE change after removing sensor information and refitting. The reference is the full BES/ECEI TCN. Positive values mean that removing the information increases error.

{{FULL_ABLATION_TABLE}}

{{CONDITIONAL_SUMMARY}}

Appendix S2 directly compares these removal penalties using their common denominator.

### 3.5. Information beyond measured beam inputs

**Adding BES to the measured beam inputs reduced pooled temperature error.**

This comparison retains the same {{PRIMARY_TEST_ROWS}} rows and {{PRIMARY_TEST_GROUPS}} run groups as Section 3.2. Each TCN is refitted with a wider input stem. All arms receive the clock, padding indicator and shared auxiliary validity flags. Signal values and beam-on indicators vary with the arm. The BES and BES/ECEI controls in Table 6 condition on these additional availability flags.

**Table 6.** Paired signal contrasts. Every model in this table includes the shared auxiliary validity flags. NBI denotes neutral beam injection inputs.

{{AUXILIARY_TABLE}}

The interval for the BES addition in the 100 ms immediately after an observed beam-state change included zero. The Mirnov contrast showed a pooled reduction with BES alone, with a smaller group-equal point estimate, and remained unresolved when both optical inputs were supplied.

## 4. Discussion

### 4.1. Temperature level and rapid changes

The peak-time comparison indicates that the location of a transient within the BES window can inform temperature-level estimation. Mirnov slightly reduced the 10 ms change error in the matched high-rate TCN while increasing its pooled level RMSE. A larger set of unseen discharges with synchronized diagnostics would test whether this dependence on the endpoint persists.

Beam emission responds to local electron density and to the neutral beam population, including attenuation along the beam path [9]. Changes in edge confinement can alter the density structure and fluctuations sampled by BES while also changing ion heat transport and the pedestal temperature [14]. BES timing and waveform shape may help distinguish states with different temperature levels. In #32027, the follow-up fit recovered much of the sustained level underestimated by the snapshot TCN. The measured NBI control constrains a simple beam-power explanation, while the particular waveform property responsible for the difference in this discharge remains open.

ECEI has resolved the growth and crash of edge-localized filaments in KSTAR [15]. Figure 3(c) shows a BES excursion that largely decayed before the final causal sample. The CES target is fitted to a spectrum accumulated during an exposure. The beam-dropout audit is consistent with an exposure of about 10 ms and timestamps near its start. Exact trigger timing is unavailable for the illustrated frame, so the BES lead is relative to the nominal timestamp. The coincident rise in the CES report does not identify a common event.

### 4.2. Diagnostic information in the larger cohort

The recorded beam-input control shows that BES contributes information after conditioning on those recorded variables. ECEI samples electron cyclotron emission from a frequency-dependent region [10]. Changes in toroidal field can move that region across a steep pedestal gradient. Where optical depth is low, a channel may sample emission over a broader region and its radiation temperature may differ from the local electron temperature. Pedestal measurements on DIII-D illustrate this effect [16].

Either mechanism could make a fixed ECEI channel less comparable across discharges. The high-rate comparison establishes the observed increase in error on these frames. Its physical cause requires per-discharge resonance mapping, optical-depth estimates and checks for density cutoff. These quantities were unavailable in the aligned archive.

Plasma current, toroidal field and confinement-mode labels were outside the supplied synchronized data, so the fitted models could not condition on them. Time-aligned field and equilibrium inputs could locate an ECEI channel with respect to the pedestal and test whether the channel becomes more informative after alignment.

Two explanations for the high-temperature underestimation in figure 5 are consistent with these results. Squared-error fitting can pull predictions toward more common temperatures when similar inputs have different targets. The optical signals can also be insufficient to distinguish different absolute ion temperatures at similar electron-diagnostic states. The present comparisons do not separate these explanations. A high-temperature holdout and a matched model with synchronized equilibrium inputs would test them.

### 4.3. Scope and conclusions

The high-rate analysis uses a fixed chronological split within a small subset of one campaign. The wider snapshot result evaluates BES in a separate input setting. CES is the reference for the reported C VI temperature at one sampled channel, and validity filtering determines which frames contribute to the error estimate.

The TCN estimates local temperature without current-discharge CES. High-rate BES peak timing reduced level error in the controlled input comparison. Independent campaign data are needed to test how widely the observed improvement applies.

## 5. Methods

### 5.1. Sensor archive and label processing

We denote the CES report at query \(k\) by \(F_k\), the observed value used to assess the estimate of \(T_i\). Optical channels enter as recorded detector signals.

The source contains {{SOURCE_FILES}} discharge files and {{SOURCE_ROWS}} rows. Removing the designated boundary bookkeeping rows leaves {{GRID_ROWS}} sensor-grid rows. The wider cohort records auxiliary sensor snapshots on the nominal {{CADENCE_MS}} ms grid. The high-rate subset additionally provides waveforms before each grid time. Instrument-held target repeats and reports above {{TARGET_CUT_EV}} eV are excluded from supervision and scoring. Missing targets remain unlabelled. The primary cohort contains {{PRIMARY_ALL_ROWS}} valid CES reports, including early reports that require no preceding CES history.

CES estimates linewidth from the line shape after treating instrumental broadening and background emission [4,8]. Under a simplified thermal Doppler interpretation, the temperature contribution scales with squared relative linewidth. The learning target is the archived CES temperature report produced by this processing.

### 5.2. Causal windows without temperature feedback

Let \(x_k\) contain the sensor channels and \(\log(1+\delta t_k)\), where \(\delta t_k\) is the elapsed time since the preceding retained sample. Sensor NaNs are filled with means fitted on the relevant TRAIN cohort; fixed TRAIN means and standard deviations normalize the channels. Target normalization also uses TRAIN only. Per-discharge rescaling is not used.

At query \(k\), the shared temporal input is a window of at most {{PRIMARY_CONTEXT}} retained sensor rows from the same discharge. Each position has {{BES_CHANNELS}} BES values, {{ECEI_CHANNELS}} ECEI values, one elapsed-time value and one padding indicator, for {{PRIMARY_INPUT}} features. Single-modality controls mask the other diagnostic channels and retain this width. Available rows form a prefix followed by zero padding. No nonpadding entry is later than the query. The predictor is

\[
\hat{T}_{i,k}=\mu_T+\sigma_T f_\theta(W_k,\ell_k),
\]

where \(\ell_k\) is the number of available rows and \(\mu_T,\sigma_T\) are frozen TRAIN target statistics. The snapshot MLP reads only the current row. The other estimators receive the same bounded past window. No measured or predicted temperature is an input.

Figure {{METHOD_FIGURE_OVERVIEW}} shows the input and supervision paths.

![Causal sensor-to-temperature model](figures/method_overview_primary_en.pdf)

**Figure {{METHOD_FIGURE_OVERVIEW}}.** Representative TCN path: sensor normalization, window construction and temperature prediction. The clock and padding indicator complete the model input. The CES branch supplies TRAIN supervision only. Tensor grids indicate axes rather than fabricated signal amplitudes.

Histories begin at the initial retained snapshot of each discharge. Label-missing rows remain available as sensor context. Internal time gaps do not trigger a new initialization; actual time differences enter the clock and no missing sensor samples are invented. The window is bounded in retained rows, rather than physical duration.

### 5.3. Eligible labels and the population being evaluated

Target missingness and input missingness are treated separately. A row without a cleaned CES report cannot supply a supervised temperature loss, but its sensors can still contribute to a later causal window. A missing auxiliary entry is instead replaced with a fixed TRAIN mean before normalization. The replacement does not assert that the underlying plasma signal was physically equal to that mean; it defines a reproducible input convention shared by the estimators.

The high-temperature exclusion and held-value treatment define the observable reference population. A missing report, an instrument-retained repeated report and a valid low-variation measurement are not interchangeable objects. The present analysis uses the already fixed cleaning rather than tuning these decisions against neural errors. Consequently, accuracy is evaluated where that same cleaned reference exists. The number of source rows, the number of supervised rows and the number of discharges contributing a score describe different stages of this population.

This distinction also explains why assigned and scored discharge counts can differ without a change in the split. A discharge can belong to a run group and provide sensor rows while having no valid CES reports \(F_k\) for the metric. Table 7 counts discharges that contribute finite labels. TRAIN sensor statistics nevertheless use the retained sensor rows of the assigned TRAIN groups. The grouping rule is applied to the delivered discharge sequence, not rebuilt after selecting an easy subset of labelled observations.

### 5.4. Absolute level, normalization and available information

For a channel \(r\), the normalized input is

\[
z_{k,r}=\frac{x_{k,r}-\mu^{\mathrm{train}}_r}{\sigma^{\mathrm{train}}_r}.
\]

TRAIN-wide normalization preserves whether a discharge's detector level is high or low relative to the development distribution. Per-discharge centring would remove part of that association and, if calculated from a completed evaluation discharge, would also use samples unavailable at an early query. Fixed statistics permit a causal deployment interface with no need to estimate a whole-shot offset before inference begins.

Absolute-level prediction remains a learned property of the development distribution. The same local detector pattern can occur under different combinations of heating, density, geometry and transport. A temporal window may disambiguate some of those combinations by describing the path into the current state. The architecture does not guarantee that all such ambiguity is resolved. This motivates evaluating both current-input and history-based models on the same later discharges, rather than interpreting either a visual trace or a low training error as evidence of identifiability.

### 5.5. Chronological evaluation and development-only selection

Run groups are defined from sorted delivered shot numbers: consecutive differences no greater than {{PRIMARY_CLUSTER_GAP}} join the same group. Complete groups remain on one side of every fitting/evaluation boundary. The final {{PRIMARY_TEST_FRACTION}}% of chronological groups form a single outer evaluation cohort; all development discharges precede all outer evaluation discharges. Structured partitions answer a different generalization question from random row splitting [11].

Development covers discharges {{PRIMARY_DEV_RANGE}}, with {{PRIMARY_DEV_GROUPS}} run groups, {{PRIMARY_DEV_SHOTS}} discharges contributing valid CES reports \(F_k\) and {{PRIMARY_DEV_ROWS}} supervised rows. The common later cohort covers {{PRIMARY_TEST_RANGE}}, with {{PRIMARY_TEST_GROUPS}} groups, {{PRIMARY_TEST_SHOTS}} contributing discharges and {{PRIMARY_TEST_ROWS}} scored rows. Sensor-statistics fitting also retains unlabelled rows in assigned TRAIN groups.

Within development, {{PRIMARY_INNER_FOLDS}} group folds provide internal validation. Whole-group assignment balances label counts without using their values or any model errors. Each inner fit estimates its normalization from that inner TRAIN alone. Candidate durations are specified in Appendix S1. One shared endpoint is selected from pooled inner-validation squared error across all neural arms and folds:

\[
E^*=\arg\min_{E\in\mathcal E}\sum_{j\in\mathcal J}\sum_{m\in\mathcal M}\sum_{k\in\mathcal V_j}(\hat{T}^{(j,m,E)}_{i,k}-F_k)^2.
\]

Ties use the earlier endpoint. Every final neural model is then initialized afresh and fitted on the full development cohort for the same \(E^*\), using the same learning-rate trajectory through that endpoint. Within the primary protocol, outer errors do not determine endpoints, seeds, mixture weights or input settings.

Figure {{METHOD_FIGURE_SPLIT}} shows the separation between endpoint selection and final scoring [12].

![Common chronological validation](figures/primary_validation_en.pdf)

**Figure {{METHOD_FIGURE_SPLIT}}.** One chronological boundary surrounds the complete development procedure. Inner group validation selects a common endpoint. Final refits use all development groups; frozen predictors then share the same later evaluation rows. The outer cohort does not feed normalization or endpoint selection.

**Table 7.** Inner fitting/validation support and final common evaluation. Shot counts refer to discharges contributing valid CES reports \(F_k\).

{{PRIMARY_SPLIT_TABLE}}

### 5.6. Neural estimators and information controls

All neural estimators use random initialization and the same supervised queries, order and update budget. Parameter counts are matched to compare input information and temporal representation under similar capacity. Numerical settings and model configurations are collected in Appendix S1.

The TCN combines current and past sensor samples through dilated causal convolutions. Its residual block is

\[
\begin{aligned}
z_{\ell,k}&=\operatorname{GELU}(\operatorname{LN}_\ell(h_{\ell-1,k})),\\
h_{\ell,k}&=h_{\ell-1,k}+\operatorname{Dropout}\!\left[\operatorname{GELU}\!\left(b_\ell+\sum_{q=0}^{K-1}W_{\ell,q}z_{\ell,k-qd_\ell}\right)\right].
\end{aligned}
\]

The readout applies feature LayerNorm and a nonlinear scalar head. LayerNorm acts within each time position. The LSTM has one recurrent layer and a nonlinear head, evaluated at the current position. The Mixer alternates temporal and feature MLPs inside the query's available window; its temporal mixing never receives an observed future sample. The snapshot MLP supplies a capacity-matched current-input comparison.

Figure {{METHOD_FIGURE_BLOCK}} shows the receptive field and residual block.

![Implemented TCN block and context](figures/tcn_architecture_primary_en.pdf)

**Figure {{METHOD_FIGURE_BLOCK}}.** Dilated causal context and the implemented pre-normalized, single-convolution residual block. Detailed configurations are provided in Appendix S1. All temporal families share the same available input-window length.

### 5.7. Alternative temporal and snapshot representations

The single-layer LSTM compresses the same sensor window into a recurrent hidden state [3]. The Mixer alternates temporal and feature MLPs within that window [5]. Both receive only inputs available by the current query. The snapshot MLP receives the current sensor row alone. Appendix S1 gives the recurrent and mixing equations.

### 5.8. Shared optimization and refitting

The fitting objective for an inner TRAIN cohort \(\mathcal T_j\) is

\[
\mathcal L_{j,m}(\theta)=\frac{1}{|\mathcal T_j|}\sum_{k\in\mathcal T_j}
\left[f_{\theta,m}(W_k,\ell_k)-\frac{F_k-\mu_{T,j}}{\sigma_{T,j}}\right]^2.
\]

Normalization keeps the optimization scale consistent across estimators within a fold. All eligible TRAIN queries appear once per epoch, including queries near the beginning of a discharge. Their windows use the available prefix rather than requiring a complete preceding history. Matching the query permutation and batch size makes an epoch represent the same supervised exposure for every neural arm in that stage.

Appendix S1 gives the complete optimization and aggregation settings. The endpoint criterion is evaluated in restored temperature units, so fold-specific target normalization does not silently redefine which physical prediction error is being selected. Pooled squared error gives a common training-duration decision; the selected endpoint is not chosen separately for a preferred family or a favourable outer partition.

Refitting on all development groups serves a different purpose from reporting an inner validation score. The inner folds estimate the effect of the candidate duration on unseen development groups. Once that duration is fixed, withholding those inner validation groups from the final fit would unnecessarily reduce its available development data. The final refits therefore relearn normalization and weights from the full development cohort. The later chronological cohort remains outside both operations.

### 5.9. Matched sensor controls

The direct temporal-information control uses the same TCN architecture with past BES/ECEI values removed before its input stem. Current sensor values, the complete elapsed-time clock, validity indicators, input-window length, parameter count and initialization are preserved. Its final seeds use the same development cohort, query order, optimizer and common endpoint as the sensor-history TCN. This additional control was fitted after the primary protocol and did not participate in endpoint selection.

This contrast asks whether past sensor values contribute information conditional on the same timing and availability metadata. The snapshot MLP provides a separate current-input neural reference; its comparison changes architecture as well as temporal availability. Persistence is initialized at the supervised TRAIN target mean and holds that temperature at every query, equivalent to holding zero in standardized target units. LSTM and Mixer retain the shared sensor history and test alternative temporal representations.

Each final neural family averages the absolute-temperature predictions from the same prespecified set of random seeds:

\[
\hat{T}^{(m)}_{i,k}=\frac{1}{S}\sum_{s=1}^{S}\hat{T}^{(m,s)}_{i,k}.
\]

This set of controls uses frozen predictions with identical scored rows. Additional snapshot-cohort model configurations are documented in Appendix S1.

### 5.10. Metrics, pairing and group sensitivity

On common eligible rows \(\mathcal Q\),

\[
\operatorname{MSE}(M)=\frac{1}{|\mathcal Q|}\sum_{k\in\mathcal Q}(\hat{T}^M_{i,k}-F_k)^2,\quad
\operatorname{RMSE}(M)=\sqrt{\operatorname{MSE}(M)},\quad
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A)}{\operatorname{MSE}(B)}-1\right]\%.
\]

Negative contrast indicates lower candidate MSE. The primary row-weighted metric is accompanied by group-equal MSE, MAE and bias. Paired resampling retains complete run groups to obtain nominal {{CI_LEVEL}}% percentile intervals. Leave-one-group-out contrast ranges show whether one group changes the effect direction. Seed-level and elapsed-time readouts accompany the pooled comparison; elapsed-time bins do not select a switching rule.

Row-weighted error represents an average scored timestamp; group-equal error represents an average run group. Both predictions in each pair use the same resampled groups to retain within-group dependence [13]. Leave-one-group-out contrasts check sensitivity to individual groups. Appendix S2 provides the calculations and resampling settings.

## Data availability

Underlying KSTAR measurements and prediction traces are subject to data-access permissions. Aggregate protocol information, model specifications, source hashes and verified reports accompany the research code. Manuscript tables are generated from those records without fitting or rescoring.

## Appendices

Supplementary material S1–S5 accompanies this article. It documents optimization, grouped inference, reproducibility, within-discharge changes and snapshot inference timing.

## References


[1] Shousha R, Seo J, Erickson K, Xing Z, Kim S K, Abbate J and Kolemen E 2024 Machine learning-based real-time kinetic profile reconstruction in DIII-D *Nuclear Fusion* **64** 026006. [doi:10.1088/1741-4326/ad142f](https://doi.org/10.1088/1741-4326/ad142f).

[2] Bai S, Kolter J Z and Koltun V 2018 An empirical evaluation of generic convolutional and recurrent networks for sequence modeling [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

[3] Hochreiter S and Schmidhuber J 1997 Long short-term memory *Neural Computation* **9** 1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).


[4] Lee J K, Ko W H, Lee H H, Kim B, Lee Y H, Shin G W, Kim J and Lee J M 2026 Neural network-based analysis of charge exchange spectra in KSTAR *Fusion Engineering and Design* **222** 115518. [doi:10.1016/j.fusengdes.2025.115518](https://doi.org/10.1016/j.fusengdes.2025.115518).

[5] Chen S-A, Li C-L, Yoder N C, Arik S O and Pfister T 2023 TSMixer: An all-MLP architecture for time series forecasting *Transactions on Machine Learning Research* (September) [published version](https://openreview.net/pdf?id=wbpxTuXgm0).

[6] Lee G S et al 2001 Design and construction of the KSTAR tokamak *Nuclear Fusion* **41** 1515–1523. [doi:10.1088/0029-5515/41/10/318](https://doi.org/10.1088/0029-5515/41/10/318).

[7] Lee S G et al 2022 Overview and recent progress of KSTAR diagnostics *Journal of Instrumentation* **17** C01065. [doi:10.1088/1748-0221/17/01/C01065](https://doi.org/10.1088/1748-0221/17/01/C01065).

[8] Ko W-H, Lee H, Seo D and Kwon M 2010 Charge exchange spectroscopy system calibration for ion temperature measurement in KSTAR *Review of Scientific Instruments* **81** 10D740. [doi:10.1063/1.3496991](https://doi.org/10.1063/1.3496991).

[9] Nam Y U, Zoletnik S, Lampert M, Kovácsik Á and Wi H M 2014 Edge electron density profiles and fluctuations measured by two-dimensional beam emission spectroscopy in the KSTAR *Review of Scientific Instruments* **85** 11E434. [doi:10.1063/1.4894839](https://doi.org/10.1063/1.4894839).

[10] Yun G S et al 2014 Quasi 3D ECE imaging system for study of MHD instabilities in KSTAR *Review of Scientific Instruments* **85** 11D820. [doi:10.1063/1.4890401](https://doi.org/10.1063/1.4890401).

[11] Roberts D R et al 2017 Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure *Ecography* **40** 913–929. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).

[12] Varma S and Simon R 2006 Bias in error estimation when using cross-validation for model selection *BMC Bioinformatics* **7** 91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).

[13] Cameron A C and Miller D L 2015 A practitioner's guide to cluster-robust inference *Journal of Human Resources* **50** 317–372. [doi:10.3368/jhr.50.2.317](https://doi.org/10.3368/jhr.50.2.317).

[14] Ko W-H et al 2015 Ion temperature and toroidal velocity edge transport barriers in KSTAR *Nuclear Fusion* **55** 083013. [doi:10.1088/0029-5515/55/8/083013](https://doi.org/10.1088/0029-5515/55/8/083013).

[15] Yun G S et al 2011 Two-dimensional visualization of growth and burst of the edge-localized filaments in KSTAR H-mode plasmas *Physical Review Letters* **107** 045004. [doi:10.1103/PhysRevLett.107.045004](https://doi.org/10.1103/PhysRevLett.107.045004).

[16] Yu G et al 2022 Diagnosing the pedestal magnetic field and magnetohydrodynamics radial structure with pedestal–scrape-off layer electron cyclotron emission radiation inversion in H-mode plasma *Review of Scientific Instruments* **93** 103528. [doi:10.1063/5.0099348](https://doi.org/10.1063/5.0099348).
