# CES-free ion-temperature estimation at the KSTAR pedestal top with temporal convolution and beam emission

## Abstract

We estimate local CES-reported ion temperature in KSTAR from fast diagnostic histories, with no CES measurement from the current discharge available to the estimator. We distinguish temperature-level accuracy from rapid-change tracking on the CES reporting grid.

Adding the within-window BES peak time to the matched TCN changed the test RMSE from 415.6 to 379.4 eV. In a follow-up comparison on the same test frames, the TCN with peak times and 1 ms BES envelope summaries reached 325.9 eV. Adding Mirnov to that TCN gave 331.1 eV and reduced the 10 ms change MAE from 114.4 to 109.4 eV.

A larger chronological evaluation of detector snapshots tests the BES-only TCN against the training-mean reference. Adding BES also reduced pooled error in matched models already receiving measured beam inputs.

**Keywords:** KSTAR; ion temperature; BES; Mirnov; virtual diagnostic; chronological evaluation.

## 1. Introduction

Ion-temperature evolution characterizes edge transport in KSTAR [1,2,3]. Charge-exchange spectroscopy (CES) provides this measurement from calibrated spectra [4,5]. We ask whether fast diagnostics can estimate temperature at one pedestal-top channel without current-discharge CES input. This is relevant when usable CES fits are sparse or delayed and auxiliary signals remain available.

The pedestal ion-temperature trajectory can help compare changes in edge confinement, including H-mode evolution and conditions with or without edge-localized modes [3]. BES is itself beam dependent [6]. When its illuminating beam is interrupted, the causal window may retain earlier measurements. The retained CES reports do not establish accuracy during sustained beam-off periods.

BES responds to density-related beam emission [6], and ECEI observes electron-temperature-related emission [7]. Their histories may carry information about plasma evolution shared with the ion temperature. Related work reconstructs kinetic profiles from multiple diagnostics [8] or infers parameters from measured CES spectra [4]. We train on earlier CES reports and infer temperature from local optical signals alone, without temperature feedback.

We use constant TRAIN-mean persistence as the sensor-free reference. Temporal convolution [9], recurrent processing [10] and time/channel mixing [11] test how neural estimators use the available window. Within the TCN, matched history and channel removals isolate the information supplied by past samples and by each diagnostic.

We evaluate two data regimes within the campaign. The native-rate subset compares the information supplied by BES window summaries and by additional diagnostics within one TCN architecture. The larger snapshot cohort evaluates how broadly optical information supports temperature estimation and how it adds to recorded beam variables. Both regimes compare temperatures on the CES reporting grid.

## 2. Experimental setup and evaluation cohort

The target is the reported C VI temperature from CES channel 18 at \(R=2.198\) m and \(Z=0.0\) m. The acquisition record identifies it as a pedestal-top channel. The inputs are 9 BES channels (105–107, 205–207, 305–307) and 4 ECEI channels (GT1103–GT1403), described as radially close to this channel (figure 1).

![Nominal KSTAR diagnostic channel map in the R–Z plane](../../data/current/figures/paper_baselines/baseline_geometry_en.pdf)

**Figure 1. Nominal KSTAR diagnostic layout.** The nine BES channels (a) and four ECEI channels (b) use common \(R,Z\) axes. The diamond marks the CES channel. The labelled positions were digitized from the supplied diagnostic drawing. Discharge-specific calibration and flux-surface alignment remain unverified.

The archive covers the 2022 campaign, discharges 30801--32751. Optical inputs are detector snapshots on the nominal 10 ms grid. Only valid CES reports contribute a target for training or evaluation. Sensor frames with missing CES can still enter later causal input windows.

Run groups join successive delivered shot numbers separated by at most 3. Entire groups are assigned chronologically to development or evaluation. Development contains 177,976 labelled frames in 60 groups and supplies normalization and training-endpoint selection. All primary contrasts use the same 47,817 scored frames from 27 later groups. The snapshot MLP reads one current sensor row. The matched current-sensor TCN retains the time window and its timing and validity information while masking earlier sensor values. Section 5 gives the detailed protocol.

The native-rate subset comprises the 12 discharges delivered with complete native BES files for the registered comparison. BES was sampled at 500 kHz or 1 MHz. The chronological split reserved 7 TRAIN, 2 VAL and 3 TEST discharges (#32027, #32092, #32097). Across the retained labelled times, the recorded total injected NBI power ranged from 1.53–5.20 MW in TRAIN, 3.18–3.95 MW in VAL and 1.79–4.88 MW in TEST. These are recorded injection powers. The aligned archive has no verified per-frame plasma current, toroidal field or confinement-mode labels. Selection by waveform availability and reuse of the three TEST discharges limit the population represented by the high-rate results.

At each query the estimator uses a causal sensor window and frozen TRAIN statistics. The high-rate snapshot TCN uses one instantaneous BES sample per grid step in a history of up to 31 rows. Its comparisons add waveform summaries at each step. The wider-cohort TCN receives at most 127 rows. Its current-sensor control masks earlier values while retaining timing and validity indicators. Additional-diagnostic contrasts share signal-availability flags. Row-weighted error gives equal weight to frames. Group-equal error and paired intervals use run groups.

## 3. Results
### 3.1. High-rate BES inputs to the TCN

**Within-window BES peak timing reduced the TCN's temperature estimation error.**

The fixed chronological split used 7 training discharges, reserved 2 discharges for validation and scored 1,517 frames from 3 test discharges (#32027, #32092, #32097). The input is a 10 ms trailing window of native BES samples ending at the CES grid time. We kept the TCN structure and scored frames fixed while changing the summary supplied from that window. The validation-selected training endpoint was held fixed in the follow-up comparisons.

The snapshot TCN had an RMSE of 415.6 eV. Adding the window mean, peak amplitude, peak time, or both peak descriptors gave 415.6, 414.9, 379.4, and 387.4 eV, respectively. The single-feature comparisons show which input carried the larger point improvement.

Figure 2 shows the largest snapshot-to-envelope RMSE reduction among the three test discharges. On #32027, persistence at the training mean gave 405.0 eV. The snapshot and peak-time TCNs gave 530.6 and 433.5 eV. The TCN using 1 ms BES waveform summaries gave 224.0 eV.

![Persistence and BES TCN estimates on discharge 32027](../../data/current/figures/b185_rolling/shot_32027_tcn_progression_en.pdf)

**Figure 2.** CES reports and four temperature estimates on the same 393 frames of discharge #32027. The four panels share their time and temperature scales. The 1 ms BES TCN is a follow-up fit, and its snapshot reference reuses the predictions from the peak-time experiment. The panel titles give discharge-level RMSE.

The 1 ms sensor comparison restricted its training frames to times that had complete causal windows for the additional diagnostics. The mean CES temperature was 690.1 eV across the snapshot training frames and 719.1 eV in this restricted subset, a difference of 29.0 eV. On #32027, the mean prediction moved from 612.5 to 956.1 eV, reducing the underestimation relative to the mean CES report of 1,061.4 eV.

For the other two TEST discharges, the snapshot, peak-time and 1 ms BES models gave 323.9 / 310.6 / 287.0 eV on #32092 and 397.6 / 392.2 / 400.0 eV on #32097. The final RMSE decreased on two discharges, with the largest decrease on #32027.

Figure 3 illustrates what a single snapshot can miss. At 4.442 s in #32097, CES rose by 153 eV over 10 ms. The snapshot TCN estimated 61 eV of this rise, the peak-time input gave 106 eV, and the amplitude-and-time input gave 195 eV. At 4.522 s, the BES peak preceded the CES grid point by 1.08 ms and the last causal sample retained only 3% of the peak excursion. CES rose by 839 eV, while the snapshot, peak-time and amplitude-and-time models gave rises of 52, 207 and 105 eV. The native signal establishes that the snapshot can miss a brief excursion. Event identification as an ELM would require an independent timing reference.

![Matched TCN estimates and native BES waveforms in discharge 32097](../../data/current/figures/b185_rolling/shot_32097_native_tcn_en.pdf)

**Figure 3.** Matched TCN estimates and absolute errors on discharge #32097 (a), with two illustrative windows of the nine-channel mean BES waveform at 500 kHz (b,c). Each waveform is relative to its initial 1 ms mean. Circles mark the window maximum and final causal sample. Vertical scales differ between panels (b) and (c).

In the follow-up comparison on the same 1,517 test frames, the BES-only TCN with peak times and 1 ms envelope summaries reached 325.9 eV, a further 53.5 eV below the peak-time TCN. Adding ECEI, Mirnov, or both to the follow-up TCN yielded RMSEs of 391.2, 331.1, and 418.2 eV. The 10 ms change MAE was 114.4 eV with BES and 109.4 eV with BES+Mirnov. The three test discharges were reused across these comparisons.

### 3.2. Optical snapshot accuracy in the larger cohort

**Across the common evaluation cohort, the paired MSE change for the BES-only TCN was -21.68% [-32.68, -10.35] relative to TRAIN-mean persistence. The 95% run-group interval excluded zero.**

Figure 4 shows CES-reported temperatures and BES estimates for two discharges with near-continuous scoring. In (a), the estimate follows the elevated temperature and its late decline. The separation from the constant reference is most apparent during the sustained high-temperature phase. Panel (b) shows how the same estimator tracks a shorter discharge interval.

![CES and model traces on held-out discharges](../../data/current/figures/paper_baselines/baseline_traces_en.pdf)

**Figure 4. Temperature evolution and absolute error in two KSTAR discharges.** For each discharge the upper panel shows CES reports (points), BES-only TCN (blue) and TRAIN-mean persistence (dashed). The lower panel shows absolute errors on the same time axis. For (a) and (b), we chose the run groups nearest the 15th and 50th percentile ranks of the group MSE contrast with an eligible discharge. Eligibility required at least 100 scored frames and no gap longer than 50 ms. The plotted discharge has the most eligible scored frames in its group. These are illustrative traces.

**Table 1.** Common chronological TEST accuracy. Neural entries average all prespecified seeds.

| Estimator | RMSE (eV) | MAE (eV) | Bias (eV) |
|---|---|---|---|
| TCN | 429.3 [376.3, 464.2] | 300.5 | -18.3 |
| LSTM | 421.2 [365.5, 458.5] | 290.5 | -26.5 |
| Mixer | 424.5 [379.9, 453.6] | 295.0 | -23.4 |
| Snapshot MLP | 433.1 [379.3, 468.5] | 303.5 | -13.3 |
| TCN, BES only | 396.0 [358.8, 426.9] | 259.9 | +12.4 |
| TCN, ECEI only | 469.7 [403.4, 544.2] | 346.0 | +21.9 |
| TCN + Mixer | 419.7 [371.8, 451.0] | 292.5 | -20.9 |
| Persistence | 447.5 [401.1, 498.8] | 374.2 | +110.8 |

**Table 2.** Paired contrasts against persistence on the common cohort. Bold denotes intervals excluding zero. Green indicates a negative interval, orange a positive interval and grey an interval containing zero.

| Estimator / persistence | MSE change (%) |
|---|---|
| Snapshot MLP | -6.30% [-25.60, +14.62]; no |
| BES/ECEI TCN | -7.95% [-26.78, +14.64]; no |
| BES-only TCN | -21.68% [-32.68, -10.35]; yes |
| LSTM | -11.40% [-34.62, +15.51]; no |
| Mixer | -10.00% [-27.24, +9.12]; no |

Appendix S2 gives the paired comparisons among alternative snapshot-cohort models.

The primary model comparisons use the same scored frames and neural training budget. Figure 5 shows that at the high end of the CES temperature range, predictions tend to fall below the equality line.

![Prediction versus reported temperature on all scored frames](../../data/current/figures/paper_baselines/baseline_parity_en.pdf)

**Figure 5.** Joint density of prediction and CES-reported temperature across the full evaluation cohort. The axes, binning and logarithmic colour scale are common. The dashed line marks equal values.

### 3.3. Tracking changes within a discharge

**Sensor history improved 100 ms temperature-change tracking in the matched TCN comparison.**

**Table 3.** Matched TCN accuracy on the same chronological rows.

| Estimator | RMSE (eV) | MAE (eV) | Bias (eV) |
|---|---|---|---|
| Sensor-history TCN | 429.3 [376.3, 464.2] | 300.5 | -18.3 |
| Current-sensor TCN | 449.9 [397.7, 488.1] | 324.7 | +20.5 |

**Table 4.** Paired sensor-history and neural-control contrasts.

| Candidate / reference | MSE change (%) |
|---|---|
| Sensor-history TCN / Current-sensor TCN | -8.93% [-17.44, +0.37]; no |
| Current-sensor TCN / Snapshot MLP | +7.88% [-2.59, +18.41]; no |

To test within-discharge tracking, we paired two available CES reports within each discharge at fixed lags of 20, 100 and 300 ms, allowing a 5 ms tolerance. We evaluated absolute change error on all pairs and directional hit rates for measured changes of at least 100 eV in either direction.

At 100 ms, the history TCN had upward and downward hit rates of 65.3% and 60.3%, compared with 58.6% and 54.6% for the current-sensor TCN. Change MAE was 184 versus 214 eV. The 95% intervals for all three paired differences excluded zero. Appendix S4 reports the three lags and the persistence comparison.

At 20 and 100 ms, the BES-only TCN's directional hit rates ranged from 59.5% to 62.8%. Its change MAE exceeded that of zero-change persistence by +9.3 [+5.1, +12.7] and +12.8 [+4.1, +19.8] eV, respectively. Both 95% intervals excluded zero. The interval at 300 ms included zero.

Figure 6 compares direction and change error across the evaluated lags.

![Temperature-change tracking with matched TCNs](../../data/current/figures/paper_baselines/baseline_change_en.pdf)

**Figure 6.** Direction hit rates and change MAE versus lag for matched TCNs. Appendix S4 gives paired intervals and the zero-change persistence comparison.

### 3.4. Contributions of optical history and diagnostic channels

**The effects of removing sensor inputs varied with elapsed discharge time and sensor activity.**

The matched history/current-sensor contrast separates temporal availability from architecture. Its row-weighted MSE change is -8.93% [-17.44, +0.37], while the group-equal change is -7.70% [-14.12, -0.74]. The different interval conclusions show that the distribution of labelled rows across groups matters. The following whole-cohort removals quantify the contribution of each information source under the fixed fitting procedure.

**Table 5.** Whole-cohort MSE change after removing sensor information and refitting. The reference is the full BES/ECEI TCN. Positive values mean that removing the information increases error.

| Removed information | Removal MSE change (%) |
|---|---|
| Past sensor samples | +9.81% [-0.44, +21.14]; no |
| BES | +19.69% [-8.63, +58.58]; no |
| ECEI | -14.91% [-31.24, +2.21]; no |

In exploratory strata, removing history changed MSE by +16.20% [+0.62, +38.46] at 0.5–1 s and +28.80% [+14.05, +46.36] at 1–3 s after the retained sequence began. Removing ECEI changed MSE by -25.72% [-42.29, -6.45] at intermediate sensor activity and -22.02% [-38.53, -6.48] at high activity. All four 95% intervals excluded zero before adjustment for multiple comparisons.

Appendix S2 directly compares these removal penalties using their common denominator.

### 3.5. Information beyond measured beam inputs

**Adding BES to the measured beam inputs reduced pooled temperature error.**

This comparison retains the same 47,817 rows and 27 run groups as Section 3.2. Each TCN is refitted with a wider input stem. All arms receive the clock, padding indicator and shared auxiliary validity flags. Signal values and beam-on indicators vary with the arm. The BES and BES/ECEI controls in Table 6 condition on these additional availability flags.

**Table 6.** Paired signal contrasts. Every model in this table includes the shared auxiliary validity flags. NBI denotes neutral beam injection inputs.

| Candidate / reference | MSE change [95% interval] |
|---|---|
| NBI+BES / NBI | -39.25% [-48.56, -17.39]; yes |
| NBI+BES+ECEI / NBI+BES | +19.00% [-2.27, +42.42]; no |
| BES+ECEI / BES | +13.81% [-5.67, +43.88]; no |
| BES+Mirnov / BES | -11.05% [-24.64, -0.94]; yes |
| BES+ECEI+Mirnov / BES+ECEI | -0.41% [-6.27, +5.99]; no |
| NBI / BES | +37.08% [-4.39, +80.97]; no |

The interval for the BES addition in the 100 ms immediately after an observed beam-state change included zero. The Mirnov contrast showed a pooled reduction with BES alone, with a smaller group-equal point estimate, and remained unresolved when both optical inputs were supplied.

## 4. Discussion

### 4.1. Temperature level and rapid changes

The peak-time comparison indicates that the location of a transient within the BES window can inform temperature-level estimation. Mirnov slightly reduced the 10 ms change error in the matched high-rate TCN while increasing its pooled level RMSE. A larger set of unseen discharges with synchronized diagnostics would test whether this dependence on the endpoint persists.

Beam emission responds to local electron density and to the neutral beam population, including attenuation along the beam path [6]. Changes in edge confinement can alter the density structure and fluctuations sampled by BES while also changing ion heat transport and the pedestal temperature [3]. BES timing and waveform shape may help distinguish states with different temperature levels. In #32027, the follow-up fit recovered much of the sustained level underestimated by the snapshot TCN. The measured NBI control constrains a simple beam-power explanation, while the particular waveform property responsible for the difference in this discharge remains open.

ECEI has resolved the growth and crash of edge-localized filaments in KSTAR [12]. Figure 3(c) shows a BES excursion that largely decayed before the final causal sample. The CES target is fitted to a spectrum accumulated during an exposure. The beam-dropout audit is consistent with an exposure of about 10 ms and timestamps near its start. Exact trigger timing is unavailable for the illustrated frame, so the BES lead is relative to the nominal timestamp. The coincident rise in the CES report does not identify a common event.

### 4.2. Diagnostic information in the larger cohort

The recorded beam-input control shows that BES contributes information after conditioning on those recorded variables. ECEI samples electron cyclotron emission from a frequency-dependent region [7]. Changes in toroidal field can move that region across a steep pedestal gradient. Where optical depth is low, a channel may sample emission over a broader region and its radiation temperature may differ from the local electron temperature. Pedestal measurements on DIII-D illustrate this effect [13].

Either mechanism could make a fixed ECEI channel less comparable across discharges. The high-rate comparison establishes the observed increase in error on these frames. Its physical cause requires per-discharge resonance mapping, optical-depth estimates and checks for density cutoff. These quantities were unavailable in the aligned archive.

Plasma current, toroidal field and confinement-mode labels were outside the supplied synchronized data, so the fitted models could not condition on them. Time-aligned field and equilibrium inputs could locate an ECEI channel with respect to the pedestal and test whether the channel becomes more informative after alignment.

Two explanations for the high-temperature underestimation in figure 5 are consistent with these results. Squared-error fitting can pull predictions toward more common temperatures when similar inputs have different targets. The optical signals can also be insufficient to distinguish different absolute ion temperatures at similar electron-diagnostic states. The present comparisons do not separate these explanations. A high-temperature holdout and a matched model with synchronized equilibrium inputs would test them.

### 4.3. Scope and conclusions

The high-rate analysis uses a fixed chronological split within a small subset of one campaign. The wider snapshot result evaluates BES in a separate input setting. CES is the reference for the reported C VI temperature at one sampled channel, and validity filtering determines which frames contribute to the error estimate.

The TCN estimates local temperature without current-discharge CES. High-rate BES peak timing reduced level error in the controlled input comparison. Independent campaign data are needed to test how widely the observed improvement applies.

## 5. Methods

### 5.1. Sensor archive and label processing

We denote the CES report at query \(k\) by \(F_k\), the observed value used to assess the estimate of \(T_i\). Optical channels enter as recorded detector signals.

The source contains 641 discharge files and 247,207 rows. Removing the designated boundary bookkeeping rows leaves 245,925 sensor-grid rows. The wider cohort records auxiliary sensor snapshots on the nominal 10 ms grid. The high-rate subset additionally provides waveforms before each grid time. Instrument-held target repeats and reports above 3000 eV are excluded from supervision and scoring. Missing targets remain unlabelled. The primary cohort contains 225,793 valid CES reports, including early reports that require no preceding CES history.

CES estimates linewidth from the line shape after treating instrumental broadening and background emission [4,5]. Under a simplified thermal Doppler interpretation, the temperature contribution scales with squared relative linewidth. The learning target is the archived CES temperature report produced by this processing.

### 5.2. Causal windows without temperature feedback

Let \(x_k\) contain the sensor channels and \(\log(1+\delta t_k)\), where \(\delta t_k\) is the elapsed time since the preceding retained sample. Sensor NaNs are filled with means fitted on the relevant TRAIN cohort; fixed TRAIN means and standard deviations normalize the channels. Target normalization also uses TRAIN only. Per-discharge rescaling is not used.

At query \(k\), the shared temporal input is a window of at most 127 retained sensor rows from the same discharge. Each position has 9 BES values, 4 ECEI values, one elapsed-time value and one padding indicator, for 15 features. Single-modality controls mask the other diagnostic channels and retain this width. Available rows form a prefix followed by zero padding. No nonpadding entry is later than the query. The predictor is

\[
\hat{T}_{i,k}=\mu_T+\sigma_T f_\theta(W_k,\ell_k),
\]

where \(\ell_k\) is the number of available rows and \(\mu_T,\sigma_T\) are frozen TRAIN target statistics. The snapshot MLP reads only the current row. The other estimators receive the same bounded past window. No measured or predicted temperature is an input.

Figure 7 shows the input and supervision paths.

![Causal sensor-to-temperature model](figures/method_overview_primary_en.pdf)

**Figure 7.** Representative TCN path: sensor normalization, window construction and temperature prediction. The clock and padding indicator complete the model input. The CES branch supplies TRAIN supervision only. Tensor grids indicate axes rather than fabricated signal amplitudes.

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

Run groups are defined from sorted delivered shot numbers: consecutive differences no greater than 3 join the same group. Complete groups remain on one side of every fitting/evaluation boundary. The final 30% of chronological groups form a single outer evaluation cohort; all development discharges precede all outer evaluation discharges. Structured partitions answer a different generalization question from random row splitting [14].

Development covers discharges 30801–32076, with 60 run groups, 443 discharges contributing valid CES reports \(F_k\) and 177,976 supervised rows. The common later cohort covers 32080–32751, with 27 groups, 194 contributing discharges and 47,817 scored rows. Sensor-statistics fitting also retains unlabelled rows in assigned TRAIN groups.

Within development, 3 group folds provide internal validation. Whole-group assignment balances label counts without using their values or any model errors. Each inner fit estimates its normalization from that inner TRAIN alone. Candidate durations are specified in Appendix S1. One shared endpoint is selected from pooled inner-validation squared error across all neural arms and folds:

\[
E^*=\arg\min_{E\in\mathcal E}\sum_{j\in\mathcal J}\sum_{m\in\mathcal M}\sum_{k\in\mathcal V_j}(\hat{T}^{(j,m,E)}_{i,k}-F_k)^2.
\]

Ties use the earlier endpoint. Every final neural model is then initialized afresh and fitted on the full development cohort for the same \(E^*\), using the same learning-rate trajectory through that endpoint. Within the primary protocol, outer errors do not determine endpoints, seeds, mixture weights or input settings.

Figure 8 shows the separation between endpoint selection and final scoring [15].

![Common chronological validation](figures/primary_validation_en.pdf)

**Figure 8.** One chronological boundary surrounds the complete development procedure. Inner group validation selects a common endpoint. Final refits use all development groups; frozen predictors then share the same later evaluation rows. The outer cohort does not feed normalization or endpoint selection.

**Table 7.** Inner fitting/validation support and final common evaluation. Shot counts refer to discharges contributing valid CES reports \(F_k\).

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

Figure 9 shows the receptive field and residual block.

![Implemented TCN block and context](figures/tcn_architecture_primary_en.pdf)

**Figure 9.** Dilated causal context and the implemented pre-normalized, single-convolution residual block. Detailed configurations are provided in Appendix S1. All temporal families share the same available input-window length.

### 5.7. Alternative temporal and snapshot representations

The single-layer LSTM compresses the same sensor window into a recurrent hidden state [10]. The Mixer alternates temporal and feature MLPs within that window [11]. Both receive only inputs available by the current query. The snapshot MLP receives the current sensor row alone. Appendix S1 gives the recurrent and mixing equations.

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

Negative contrast indicates lower candidate MSE. The primary row-weighted metric is accompanied by group-equal MSE, MAE and bias. Paired resampling retains complete run groups to obtain nominal 95% percentile intervals. Leave-one-group-out contrast ranges show whether one group changes the effect direction. Seed-level and elapsed-time readouts accompany the pooled comparison; elapsed-time bins do not select a switching rule.

Row-weighted error represents an average scored timestamp; group-equal error represents an average run group. Both predictions in each pair use the same resampled groups to retain within-group dependence [16]. Leave-one-group-out contrasts check sensitivity to individual groups. Appendix S2 provides the calculations and resampling settings.

## Data availability

Underlying KSTAR measurements and prediction traces are subject to data-access permissions. Aggregate protocol information, model specifications, source hashes and verified reports accompany the research code. Manuscript tables are generated from those records without fitting or rescoring.

## Appendices

Supplementary material S1–S5 accompanies this article. It documents optimization, grouped inference, reproducibility, within-discharge changes and snapshot inference timing.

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

[10] Hochreiter S and Schmidhuber J 1997 Long short-term memory *Neural Computation* **9** 1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).

[11] Chen S-A, Li C-L, Yoder N C, Arik S O and Pfister T 2023 TSMixer: An all-MLP architecture for time series forecasting *Transactions on Machine Learning Research* (September) [published version](https://openreview.net/pdf?id=wbpxTuXgm0).

[12] Yun G S et al 2011 Two-dimensional visualization of growth and burst of the edge-localized filaments in KSTAR H-mode plasmas *Physical Review Letters* **107** 045004. [doi:10.1103/PhysRevLett.107.045004](https://doi.org/10.1103/PhysRevLett.107.045004).

[13] Yu G et al 2022 Diagnosing the pedestal magnetic field and magnetohydrodynamics radial structure with pedestal–scrape-off layer electron cyclotron emission radiation inversion in H-mode plasma *Review of Scientific Instruments* **93** 103528. [doi:10.1063/5.0099348](https://doi.org/10.1063/5.0099348).

[14] Roberts D R et al 2017 Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure *Ecography* **40** 913–929. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).

[15] Varma S and Simon R 2006 Bias in error estimation when using cross-validation for model selection *BMC Bioinformatics* **7** 91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).

[16] Cameron A C and Miller D L 2015 A practitioner's guide to cluster-robust inference *Journal of Human Resources* **50** 317–372. [doi:10.3368/jhr.50.2.317](https://doi.org/10.3368/jhr.50.2.317).
