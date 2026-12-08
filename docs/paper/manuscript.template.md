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

We use constant TRAIN-mean persistence as the sensor-free reference. The TCN [2] reads a bounded causal window. Matched history and channel removals test the information supplied by past samples and by each diagnostic.

We evaluate two data regimes within the campaign. The native-rate subset compares the information supplied by BES window summaries and by additional diagnostics within one TCN architecture. The larger snapshot cohort evaluates how broadly optical information supports temperature estimation and how it adds to recorded beam variables. Both regimes compare temperatures on the CES reporting grid.

## 2. Datasets and diagnostic setup

The target is the reported C VI temperature from CES channel {{CES_CHANNEL}} at \(R={{RADIUS_M}}\) m and \(Z={{TARGET_Z_M}}\) m. The acquisition record identifies it as a pedestal-top channel. The inputs are {{BES_CHANNELS}} BES channels ({{BES_CHANNEL_GROUPS}}) and {{ECEI_CHANNELS}} ECEI channels ({{ECEI_CHANNEL_GROUP}}), described as radially close to this channel (figure 1).

![Nominal KSTAR diagnostic channel map in the R–Z plane](../../data/current/figures/paper_baselines/baseline_geometry_en.pdf)

**Figure 1. Nominal KSTAR diagnostic layout.** The nine BES channels (a) and four ECEI channels (b) use common \(R,Z\) axes. The diamond marks the CES channel. The labelled positions were digitized from the supplied diagnostic drawing. Discharge-specific calibration and flux-surface alignment remain unverified.



**Table 1.** Summary of the KSTAR snapshot cohort and high-rate waveform subset.

{{DATASET_TABLE_EN}}

### 2.1. Sensor archive and label processing

We denote the CES report at query \(k\) by \(F_k\), the observed value used to assess the estimate of \(T_i\). Optical channels enter as recorded detector signals.

The source contains {{SOURCE_FILES}} discharge files and {{SOURCE_ROWS}} rows. Removing the designated boundary bookkeeping rows leaves {{GRID_ROWS}} sensor-grid rows. The wider cohort records auxiliary sensor snapshots on the nominal {{CADENCE_MS}} ms grid. The high-rate subset additionally provides waveforms before each grid time. Instrument-held target repeats and reports above {{TARGET_CUT_EV}} eV are excluded from supervision and scoring. Missing targets remain unlabelled. The primary cohort contains {{PRIMARY_ALL_ROWS}} valid CES reports, including early reports that require no preceding CES history.

CES estimates linewidth from the line shape after treating instrumental broadening and background emission [4,8]. Under a simplified thermal Doppler interpretation, the temperature contribution scales with squared relative linewidth. The learning target is the archived CES temperature report produced by this processing.

The beam-dropout audit is consistent with an exposure of about 10 ms and timestamps near the start of exposure. Exact frame triggers are unavailable, so the BES windows are anchored to the nominal CES-grid timestamps.

Sensor readings from frames without a CES report can still enter later input windows. Scored discharge counts include discharges with valid CES reports.

## 3. Estimation and evaluation methods

### 3.1. Sensor inputs and TCN

The TCN estimates ion temperature at each frame from sensor values available by that time. Current-discharge CES reports provide training and evaluation targets. Predicted temperatures are excluded from the input history. The snapshot TCN reads up to {{PRIMARY_CONTEXT}} frames with sensor values, elapsed time and a padding indicator. Missing sensor values are filled with TRAIN means. Inputs and targets are normalized using TRAIN statistics.

Figure {{METHOD_FIGURE_OVERVIEW}} shows the path from the sensors to the temperature estimate.

![Causal sensor-to-temperature model](figures/method_overview_primary_en.pdf)

**Figure {{METHOD_FIGURE_OVERVIEW}}.** Representative TCN path: sensor normalization, window construction and temperature prediction. The clock and padding indicator complete the model input. The CES branch supplies TRAIN supervision only. Tensor grids indicate axes rather than fabricated signal amplitudes.

Dilated causal convolutions combine sensor values at several time offsets (figure {{METHOD_FIGURE_BLOCK}}). The waveform comparisons add BES peak timing or short-window waveform summaries computed before each query.

![Implemented TCN block and context](figures/tcn_architecture_primary_en.pdf)

**Figure {{METHOD_FIGURE_BLOCK}}.** Dilated causal context and the implemented pre-normalized, single-convolution residual block. Detailed configurations are provided in Appendix S1. All temporal families share the same available input-window length.

### 3.2. Data splitting and training

We grouped nearby discharges and assigned complete groups chronologically to development and evaluation [11]. Internal grouped validation within development selected a common stopping point by temperature squared error. Models were then refitted on the full development set. Training minimizes mean squared error in normalized temperature. Appendix S1 gives the optimization settings. The final evaluation uses later discharges (figure {{METHOD_FIGURE_SPLIT}}) [12].

![Common chronological validation](figures/primary_validation_en.pdf)

**Figure {{METHOD_FIGURE_SPLIT}}.** One chronological boundary surrounds the complete development procedure. Inner group validation selects a common endpoint. Final refits use all development groups; frozen predictors then share the same later evaluation rows. The outer cohort does not feed normalization or endpoint selection.

**Table 2.** Development and evaluation splits for the snapshot cohort. Shot counts include discharges with valid CES reports.

{{PRIMARY_SPLIT_TABLE}}

{{NATIVE_SETUP_EN}}

{{NATIVE_METHOD_EN}}

### 3.3. Controls and scoring

The sensor-free baseline predicts the TRAIN mean CES temperature at every frame. Sensor-removal controls refit the same TCN after masking selected inputs. Both models in the beam comparison receive the same timing, padding and signal-availability indicators, with BES added to one model.

We compute temperature RMSE against CES reports on common evaluation frames. The percent change in MSE is 100 times the candidate-to-reference MSE ratio minus 100. Snapshot MSE contrasts use paired 95% intervals obtained by resampling complete run groups [13]. In the high-rate comparison, change MAE averages the absolute error between predicted and reported temperature differences on adjacent scoring times.

## 4. Results
### 4.1. High-rate BES inputs to the TCN

**Within-window BES peak timing reduced the TCN's temperature estimation error.**

{{ROLL_RESULTS_EN}}

### 4.2. Optical snapshot accuracy in the larger cohort

**{{PERSISTENCE_SUMMARY}}**

Figure 6 shows how the BES-only TCN follows the temperature level and its late decline in one held-out discharge.

![CES and model traces on a held-out discharge](../../data/current/figures/paper_baselines/baseline_traces_en.pdf)

**Figure 6.** CES reports and temperature estimates (top), and absolute errors (bottom) in an illustrative held-out discharge.

{{PRIMARY_RESULTS}}

{{PERSISTENCE_RESULTS}}

The primary model comparisons use the same scored frames and neural training budget. Figure 7 shows that at the high end of the CES temperature range, predictions tend to fall below the equality line.

![Prediction versus reported temperature on all scored frames](../../data/current/figures/paper_baselines/baseline_parity_en.pdf)

**Figure 7.** Joint density of prediction and CES-reported temperature across the full evaluation cohort. The axes, binning and logarithmic colour scale are common. The dashed line marks equal values.

### 4.3. Contributions of optical history and diagnostic channels

**The effects of removing sensor inputs varied with elapsed discharge time and sensor activity.**

**Table 6.** Whole-cohort MSE change after removing sensor information and refitting. The reference is the full BES/ECEI TCN. Positive values mean that removing the information increases error.

{{FULL_ABLATION_TABLE}}

Appendix S2 directly compares these removal penalties using their common denominator.

### 4.4. Information beyond measured beam inputs

**Adding BES to the NBI inputs reduced temperature error in the snapshot cohort.**

**Table 7.** TCN with neutral beam injection (NBI) inputs, with and without BES.

{{NBI_MAIN_TABLE}}

{{NBI_START}}

## 5. Discussion

### 5.1. Temperature level and rapid changes

The peak-time comparison indicates that the location of a transient within the BES window can inform temperature-level estimation. Mirnov slightly reduced the 10 ms change error in the matched high-rate TCN while increasing its pooled level RMSE. A larger set of unseen discharges with synchronized diagnostics would test whether this dependence on the endpoint persists.

Beam emission responds to local electron density and to the neutral beam population, including attenuation along the beam path [9]. Changes in edge confinement can alter the density structure and fluctuations sampled by BES while also changing ion heat transport and the pedestal temperature [14]. BES timing and waveform shape may help distinguish states with different temperature levels. In #32027, the follow-up fit recovered much of the sustained level underestimated by the snapshot TCN. The measured NBI control constrains a simple beam-power explanation, while the particular waveform property responsible for the difference in this discharge remains open.

ECEI observations show that edge-localized filaments can grow and crash in KSTAR [15]. A single sensor snapshot can miss a short excursion. Window summaries preserve its timing, while the CES label represents a fit to an accumulated spectrum. Section 2.1 describes the exposure and timestamp convention.

### 5.2. Diagnostic information in the larger cohort

The recorded beam-input control shows that BES contributes information after conditioning on those recorded variables. ECEI samples electron cyclotron emission from a frequency-dependent region [10]. Changes in toroidal field can move that region across a steep pedestal gradient. Where optical depth is low, a channel may sample emission over a broader region and its radiation temperature may differ from the local electron temperature. Pedestal measurements on DIII-D illustrate this effect [16].

Either mechanism could make a fixed ECEI channel less comparable across discharges. The high-rate comparison establishes the observed increase in error on these frames. Its physical cause requires per-discharge resonance mapping, optical-depth estimates and checks for density cutoff. These quantities were unavailable in the aligned archive.

Plasma current, toroidal field and confinement-mode labels were outside the supplied synchronized data, so the fitted models could not condition on them. Time-aligned field and equilibrium inputs could locate an ECEI channel with respect to the pedestal and test whether the channel becomes more informative after alignment.

Two explanations for the high-temperature underestimation in figure 7 are consistent with these results. Squared-error fitting can pull predictions toward more common temperatures when similar inputs have different targets. The optical signals can also be insufficient to distinguish different absolute ion temperatures at similar electron-diagnostic states. The present comparisons do not separate these explanations. A high-temperature holdout and a matched model with synchronized equilibrium inputs would test them.

### 5.3. Scope and conclusions

The high-rate analysis uses a fixed chronological split within a small subset of one campaign. The wider snapshot result evaluates BES in a separate input setting. CES is the reference for the reported C VI temperature at one sampled channel, and validity filtering determines which frames contribute to the error estimate.

The TCN estimates local temperature without current-discharge CES. High-rate BES peak timing reduced level error in the controlled input comparison. Independent campaign data are needed to test how widely the observed improvement applies.

## References


[1] Shousha R, Seo J, Erickson K, Xing Z, Kim S K, Abbate J and Kolemen E 2024 Machine learning-based real-time kinetic profile reconstruction in DIII-D *Nuclear Fusion* **64** 026006. [doi:10.1088/1741-4326/ad142f](https://doi.org/10.1088/1741-4326/ad142f).

[2] Bai S, Kolter J Z and Koltun V 2018 An empirical evaluation of generic convolutional and recurrent networks for sequence modeling [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).


[4] Lee J K, Ko W H, Lee H H, Kim B, Lee Y H, Shin G W, Kim J and Lee J M 2026 Neural network-based analysis of charge exchange spectra in KSTAR *Fusion Engineering and Design* **222** 115518. [doi:10.1016/j.fusengdes.2025.115518](https://doi.org/10.1016/j.fusengdes.2025.115518).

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
