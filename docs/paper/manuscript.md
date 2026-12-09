# CES-free ion-temperature estimation at the KSTAR pedestal top with temporal convolution and beam emission

## Abstract

When charge-exchange spectroscopy (CES) does not provide a usable report, other diagnostics may still record how the plasma evolved. We use a temporal convolutional network (TCN) to estimate local ion temperature at the KSTAR pedestal top from the sensor history available at each frame, without CES inputs from the current discharge.

On the larger chronological snapshot cohort, the BES-only TCN reduced temperature MSE by 21.68% relative to predicting the mean training temperature at every frame. Adding BES to the same TCN supplied with recorded neutral beam injection (NBI) inputs reduced MSE by 39.25% relative to NBI alone. Both paired 95% run-group intervals excluded zero.

In a smaller waveform subset, BES peak timing added to the same TCN reduced temperature RMSE from 415.6 to 379.4 eV, while peak amplitude alone gave 414.9 eV. A follow-up TCN using peak timing and 1 ms BES waveform summaries reached 325.9 eV on the same evaluation frames.

Adding Mirnov to that model reduced the 10 ms change MAE from 114.4 to 109.4 eV while raising temperature RMSE to 331.1 eV.

In the snapshot sensor-removal tests, withholding earlier sensor values or BES increased the pooled MSE point estimate. Removing ECEI lowered it by 14.91%. The paired intervals for these three removals included zero. These results identify diagnostic inputs that improve estimates of CES-reported ion temperature and show that temperature-level accuracy and short-term change tracking can respond differently to the same input.

**Keywords:** KSTAR; ion temperature; BES; Mirnov; virtual diagnostic; chronological evaluation.

## 1. Introduction

Ion-temperature evolution characterizes edge transport in KSTAR [1,2,3]. Charge-exchange spectroscopy (CES) provides this measurement from calibrated spectra [4,5]. We ask whether fast diagnostics can estimate temperature at one pedestal-top channel without current-discharge CES input. This is relevant when usable CES fits are sparse or delayed and auxiliary signals remain available.

The pedestal ion-temperature trajectory can help compare changes in edge confinement, including H-mode evolution and conditions with or without edge-localized modes [3]. BES is itself beam dependent [6]. When its illuminating beam is interrupted, the causal window may retain earlier measurements. The retained CES reports do not establish accuracy during sustained beam-off periods.

BES responds to density-related beam emission [6], and ECEI observes electron-temperature-related emission [7]. Their histories may carry information about plasma evolution shared with the ion temperature. Related work reconstructs kinetic profiles from multiple diagnostics [8] or infers parameters from measured CES spectra [4]. We train on earlier CES reports and infer temperature from local optical signals alone, without temperature feedback.

We use constant TRAIN-mean persistence as the sensor-free reference. The TCN [9] reads a bounded causal window. Matched history and channel removals test the information supplied by past samples and by each diagnostic.

We evaluate two data regimes within the campaign. The native-rate subset compares the information supplied by BES window summaries and by additional diagnostics within one TCN architecture. The larger snapshot cohort evaluates how broadly optical information supports temperature estimation and how it adds to recorded beam variables. Both regimes compare temperatures on the CES reporting grid.

## 2. Datasets and diagnostic setup

The target is the reported C VI temperature from CES channel 18 at \(R=2.198\) m and \(Z=0.0\) m. The acquisition record identifies it as a pedestal-top channel. The inputs are 9 BES channels (105–107, 205–207, 305–307) and 4 ECEI channels (GT1103–GT1403), described as radially close to this channel (figure 1).

![Nominal KSTAR diagnostic channel map in the R–Z plane](../../data/current/figures/paper_baselines/baseline_geometry_en.pdf)

**Figure 1. Nominal KSTAR diagnostic layout.** The nine BES channels (a) and four ECEI channels (b) use common \(R,Z\) axes. The diamond marks the CES channel. The labelled positions were digitized from the supplied diagnostic drawing. Discharge-specific calibration and flux-surface alignment remain unverified.



**Table 1.** Summary of the KSTAR snapshot cohort and high-rate waveform subset.

| Item | KSTAR snapshot cohort | KSTAR native-rate subset |
|---|---|---|
| Discharges and size | 2022 campaign; 637 labelled discharges, 225,793 labelled frames | 12 discharges from the same archive; 6,075 labelled frames |
| Target | CES ion temperature (keV), channel 18 at R = 2.198 m | Same CES target |
| Primary inputs | 9 BES and 4 ECEI channels; 10 ms snapshots | Native BES at 500 kHz or 1 MHz, summarized before each CES-grid time |
| Auxiliary controls | Mirnov and recorded NBI waveforms | ECEI and Mirnov window summaries |
| Exclusions | Unlabelled, instrument-held or above 3.0 keV CES reports | Same CES criteria; complete causal windows for scored comparisons |

### 2.1. Sensor archive and label processing

We used the same CES label criteria for both datasets. Missing reports, instrument-held repeats and reports above 3.0 keV were excluded from training and scoring. Models within each comparison were scored on the same frames.

CES estimates linewidth from the line shape after treating instrumental broadening and background emission [4,5]. Under a simplified thermal Doppler interpretation, the temperature contribution scales with squared relative linewidth. The learning target is the archived CES temperature report produced by this processing.

The beam-dropout audit is consistent with an exposure of about 10 ms and timestamps near the start of exposure. Exact frame triggers are unavailable, so the BES windows are anchored to the nominal CES-grid timestamps.

Sensor readings from frames without a valid CES report can still enter later input windows.

## 3. Estimation and evaluation methods

### 3.1. Sensor inputs and TCN

The TCN estimates ion temperature at each frame from sensor values available by that time. Current-discharge CES reports provide training and evaluation targets. Predicted temperatures are excluded from the input history. The snapshot TCN reads up to 127 frames with sensor values, elapsed time and a padding indicator. Missing sensor values are filled with TRAIN means. Inputs and targets are normalized using TRAIN statistics.

Figure 2 shows the path from the sensors to the temperature estimate.

![Causal sensor-to-temperature model](figures/method_overview_primary_en.pdf)

**Figure 2.** Representative TCN path: sensor normalization, window construction and temperature prediction. The clock and padding indicator complete the model input. The CES branch supplies TRAIN supervision only. Tensor grids indicate axes rather than fabricated signal amplitudes.

The TCN combines recent and more distant sensor readings using convolutions with different time spacings. The waveform comparisons add BES peak timing or short-window waveform summaries computed before each query.

### 3.2. Data splitting and training

We grouped nearby discharges and assigned complete groups chronologically to development and evaluation [10]. Internal grouped validation within development selected a common stopping point by temperature squared error. Models were then refitted on the full development set. Training minimizes mean squared error in normalized temperature. Appendix S1 gives the optimization settings. The final evaluation uses later discharges (figure 3) [11].

![Common chronological validation](figures/primary_validation_en.pdf)

**Figure 3.** One chronological boundary surrounds the complete development procedure. Inner group validation selects a common endpoint. Final refits use all development groups; frozen predictors then share the same later evaluation rows. The outer cohort does not feed normalization or endpoint selection.

**Table 2.** Development and evaluation splits for the snapshot cohort. Shot counts include discharges with valid CES reports.

| Stage | Cohort | Run groups | Labelled shots | Labelled rows |
|---|---|---|---|---|
| Inner 1 | TRAIN | 40 | 298 | 118,648 |
| Inner 1 | VAL | 20 | 145 | 59,328 |
| Inner 2 | TRAIN | 40 | 287 | 118,653 |
| Inner 2 | VAL | 20 | 156 | 59,323 |
| Inner 3 | TRAIN | 40 | 301 | 118,651 |
| Inner 3 | VAL | 20 | 142 | 59,325 |
| Final refit | Development | 60 | 443 | 177,976 |
| Locked evaluation | Chronological TEST | 27 | 194 | 47,817 |

The high-rate evaluation included discharges with delivered native BES waveforms. Recorded NBI injection power at labelled times ranged from 1.53–5.20 MW in TRAIN, 3.18–3.95 MW in VAL and 1.79–4.88 MW in TEST. The aligned archive has no verified per-frame plasma current, toroidal field or confinement-mode labels.

The native-rate comparison used a fixed chronological split of 7 TRAIN, 2 VAL and 3 TEST discharges. Follow-up comparisons kept the validation-selected training endpoint and reused those TEST discharges. The snapshot predictions were carried forward as a reference. These comparisons are descriptive.

The follow-up fit required complete preceding windows for the additional diagnostics. Its training-frame mean CES temperature was 719.1 eV versus 690.1 eV for the snapshot fit. The BES summaries use the preceding 10 ms of native samples, ending at the grid time.

### 3.3. Controls and scoring

The sensor-free baseline predicts the TRAIN mean CES temperature at every frame. Sensor-removal controls refit the same TCN after masking selected inputs. Both models in the beam comparison receive the same timing, padding and signal-availability indicators, with BES added to one model.

We compute temperature RMSE against CES reports on common evaluation frames. The percent change in MSE is 100 times the candidate-to-reference MSE ratio minus 100. Snapshot MSE contrasts use paired 95% intervals obtained by resampling complete run groups [12]. In the high-rate comparison, change MAE averages the absolute error between predicted and reported temperature differences on adjacent scoring times.

## 4. Results
### 4.1. High-rate BES inputs to the TCN

**Within-window BES peak timing reduced the TCN's temperature estimation error.**

Figure 4 illustrates the largest snapshot-to-envelope RMSE decrease. The follow-up fit reduced the underestimation of the mean CES temperature on this discharge.

![Persistence and BES TCN estimates on discharge 32027](../../data/current/figures/b185_rolling/shot_32027_tcn_progression_en.pdf)

**Figure 4.** CES reports and four temperature estimates on the same 393 frames of discharge #32027. The panels share their scales. The titles give discharge-level RMSE.

Table 3 summarizes the native-rate test comparisons. Adding peak timing gave the largest RMSE decrease among the matched single-feature additions. The follow-up BES model had lower RMSE on 2 of the 3 held-out discharges. Adding Mirnov to this model reduced change MAE and increased level RMSE.

**Table 3.** Input comparisons on the native-rate TEST cohort. The top five rows vary the BES summary in the matched TCN. The remaining rows compare diagnostic inputs in the follow-up model.

| TCN input | RMSE (eV) | 10 ms change MAE (eV) |
|---|---|---|
| Snapshot TCN | 415.6 | 100.4 |
| + window mean | 415.6 | 98.0 |
| + peak amplitude | 414.9 | 106.5 |
| + peak timing | 379.4 | 120.1 |
| + peak amplitude and timing | 387.4 | 111.5 |
| 1 ms BES envelope and peak timing | 325.9 | 114.4 |
| + ECEI | 391.2 | 105.1 |
| + Mirnov | 331.1 | 109.4 |
| + ECEI and Mirnov | 418.2 | 104.3 |

On an Elice A100 80GB PCIe MIG 1g.10gb, the 1 ms BES TCN had a median per-frame latency of 2.73 ms and a p99 of 3.20 ms from waveform summarization to the returned mean of the checkpoint predictions (appendix S3).

### 4.2. Optical snapshot accuracy in the larger cohort

**The BES-only TCN estimates temperature more accurately than TRAIN-mean persistence.**

Figure 5 shows how the BES-only TCN follows the temperature level and its late decline in one held-out discharge.

![CES and model traces on a held-out discharge](../../data/current/figures/paper_baselines/baseline_traces_en.pdf)

**Figure 5.** CES reports and temperature estimates (top), and absolute errors (bottom) in an illustrative held-out discharge.

**Table 4.** BES-only TCN and persistence on the common chronological TEST cohort. Mean bias is prediction minus CES report, averaged over TEST.

| Estimator | RMSE (eV) | MAE (eV) | Mean bias (eV) |
|---|---|---|---|
| TCN, BES only | 396.0 [358.8, 426.9] | 259.9 | +12.4 |
| Persistence | 447.5 [401.1, 498.8] | 374.2 | +110.8 |

**Table 5.** Paired contrast against persistence. Bold denotes a 95% interval excluding zero.

| Estimator / persistence | MSE change (%) |
|---|---|
| BES-only TCN | -21.68% [-32.68, -10.35]; yes |

The primary model comparisons use the same scored frames and neural training budget. Figure 6 shows that at the high end of the CES temperature range, predictions tend to fall below the equality line.

![Prediction versus reported temperature on all scored frames](../../data/current/figures/paper_baselines/baseline_parity_en.pdf)

**Figure 6.** Joint density of prediction and CES-reported temperature across the full evaluation cohort. The axes, binning and logarithmic colour scale are common. The dashed line marks equal values.

### 4.3. Contributions of optical history and diagnostic channels

**The effects of removing sensor inputs varied with elapsed discharge time and sensor activity.**

**Table 6.** Whole-cohort MSE change after removing sensor information and refitting. The reference is the full BES/ECEI TCN. Positive values mean that removing the information increases error.

| Removed information | Removal MSE change (%) |
|---|---|
| Past sensor samples | +9.81% [-0.44, +21.14]; no |
| BES | +19.69% [-8.63, +58.58]; no |
| ECEI | -14.91% [-31.24, +2.21]; no |

Appendix S2 directly compares these removal penalties using their common denominator.

### 4.4. Information beyond measured beam inputs

**Adding BES to the NBI inputs reduced temperature error in the snapshot cohort.**

**Table 7.** TCN with neutral beam injection (NBI) inputs, with and without BES.

| TCN input | Temperature RMSE (eV) | MSE change versus NBI alone [95% interval] |
|---|---|---|
| NBI only | 466.7 | — |
| NBI + BES | 363.8 | -39.25% [-48.56, -17.39]; yes |

NBI may supply information about heating near the start of a sensor record, when only a short history is available. The pooled comparison does not resolve the effect during that interval.

## 5. Discussion

### 5.1. Temperature level and rapid changes

The peak-time comparison indicates that the location of a transient within the BES window can inform temperature-level estimation. Mirnov slightly reduced the 10 ms change error in the matched high-rate TCN while increasing its pooled level RMSE. A larger set of unseen discharges with synchronized diagnostics would test whether this dependence on the endpoint persists.

Beam emission responds to local electron density and to the neutral beam population, including attenuation along the beam path [6]. Changes in edge confinement can alter the density structure and fluctuations sampled by BES while also changing ion heat transport and the pedestal temperature [3]. BES timing and waveform shape may help distinguish states with different temperature levels. In #32027, the follow-up fit recovered much of the sustained level underestimated by the snapshot TCN. The measured NBI control constrains a simple beam-power explanation, while the particular waveform property responsible for the difference in this discharge remains open.

ECEI observations show that edge-localized filaments can grow and crash in KSTAR [13]. A single sensor snapshot can miss a short excursion. Window summaries preserve its timing, while the CES label represents a fit to an accumulated spectrum. Section 2.1 describes the exposure and timestamp convention.

### 5.2. Diagnostic information in the larger cohort

The recorded beam-input control shows that BES contributes information after conditioning on those recorded variables. ECEI samples electron cyclotron emission from a frequency-dependent region [7]. Changes in toroidal field can move that region across a steep pedestal gradient. Where optical depth is low, a channel may sample emission over a broader region and its radiation temperature may differ from the local electron temperature. Pedestal measurements on DIII-D illustrate this effect [14].

Either mechanism could make a fixed ECEI channel less comparable across discharges. The high-rate comparison establishes the observed increase in error on these frames. Its physical cause requires per-discharge resonance mapping, optical-depth estimates and checks for density cutoff. These quantities were unavailable in the aligned archive.

Plasma current, toroidal field and confinement-mode labels were outside the supplied synchronized data, so the fitted models could not condition on them. Time-aligned field and equilibrium inputs could locate an ECEI channel with respect to the pedestal and test whether the channel becomes more informative after alignment.

Two explanations for the high-temperature underestimation in figure 6 are consistent with these results. Squared-error fitting can pull predictions toward more common temperatures when similar inputs have different targets. The optical signals can also be insufficient to distinguish different absolute ion temperatures at similar electron-diagnostic states. The present comparisons do not separate these explanations. A high-temperature holdout and a matched model with synchronized equilibrium inputs would test them.

### 5.3. Scope and conclusions

The high-rate analysis uses a fixed chronological split within a small subset of one campaign. The wider snapshot result evaluates BES in a separate input setting. CES is the reference for the reported C VI temperature at one sampled channel, and validity filtering determines which frames contribute to the error estimate.

The TCN estimates local temperature without current-discharge CES. High-rate BES peak timing reduced level error in the controlled input comparison. Independent campaign data are needed to test how widely the observed improvement applies.

## References

[1] Lee G S et al 2001 Design and construction of the KSTAR tokamak *Nuclear Fusion* **41** 1515–1523. [doi:10.1088/0029-5515/41/10/318](https://doi.org/10.1088/0029-5515/41/10/318).

[2] Lee S G et al 2022 Overview and recent progress of KSTAR diagnostics *Journal of Instrumentation* **17** C01065. [doi:10.1088/1748-0221/17/01/C01065](https://doi.org/10.1088/1748-0221/17/01/C01065).

[3] Ko W-H et al 2015 Ion temperature and toroidal velocity edge transport barriers in KSTAR *Nuclear Fusion* **55** 083013. [doi:10.1088/0029-5515/55/8/083013](https://doi.org/10.1088/0029-5515/55/8/083013).

[4] Lee J K, Ko W H, Lee H H, Kim B, Lee Y H, Shin G W, Kim J and Lee J M 2026 Neural network-based analysis of charge exchange spectra in KSTAR *Fusion Engineering and Design* **222** 115518. [doi:10.1016/j.fusengdes.2025.115518](https://doi.org/10.1016/j.fusengdes.2025.115518).

[5] Ko W-H, Lee H, Seo D and Kwon M 2010 Charge exchange spectroscopy system calibration for ion temperature measurement in KSTAR *Review of Scientific Instruments* **81** 10D740. [doi:10.1063/1.3496991](https://doi.org/10.1063/1.3496991).

[6] Nam Y U, Zoletnik S, Lampert M, Kovácsik Á and Wi H M 2014 Edge electron density profiles and fluctuations measured by two-dimensional beam emission spectroscopy in the KSTAR *Review of Scientific Instruments* **85** 11E434. [doi:10.1063/1.4894839](https://doi.org/10.1063/1.4894839).

[7] Yun G S et al 2014 Quasi 3D ECE imaging system for study of MHD instabilities in KSTAR *Review of Scientific Instruments* **85** 11D820. [doi:10.1063/1.4890401](https://doi.org/10.1063/1.4890401).

[8] Shousha R, Seo J, Erickson K, Xing Z, Kim S K, Abbate J and Kolemen E 2024 Machine learning-based real-time kinetic profile reconstruction in DIII-D *Nuclear Fusion* **64** 026006. [doi:10.1088/1741-4326/ad142f](https://doi.org/10.1088/1741-4326/ad142f).

[9] Bai S, Kolter J Z and Koltun V 2018 An empirical evaluation of generic convolutional and recurrent networks for sequence modeling [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

[10] Roberts D R et al 2017 Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure *Ecography* **40** 913–929. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).

[11] Varma S and Simon R 2006 Bias in error estimation when using cross-validation for model selection *BMC Bioinformatics* **7** 91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).

[12] Cameron A C and Miller D L 2015 A practitioner's guide to cluster-robust inference *Journal of Human Resources* **50** 317–372. [doi:10.3368/jhr.50.2.317](https://doi.org/10.3368/jhr.50.2.317).

[13] Yun G S et al 2011 Two-dimensional visualization of growth and burst of the edge-localized filaments in KSTAR H-mode plasmas *Physical Review Letters* **107** 045004. [doi:10.1103/PhysRevLett.107.045004](https://doi.org/10.1103/PhysRevLett.107.045004).

[14] Yu G et al 2022 Diagnosing the pedestal magnetic field and magnetohydrodynamics radial structure with pedestal–scrape-off layer electron cyclotron emission radiation inversion in H-mode plasma *Review of Scientific Instruments* **93** 103528. [doi:10.1063/5.0099348](https://doi.org/10.1063/5.0099348).
