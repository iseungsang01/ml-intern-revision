# CES-free ion-temperature estimation at the KSTAR pedestal top using fast diagnostic histories

## Abstract

We study causal estimation of the CES-reported ion temperature at a KSTAR pedestal-top measurement channel when no CES value from the current discharge is supplied, including initialization. BES and ECEI provide the sensor input. A common chronological evaluation separates earlier development discharges from later evaluation discharges while preserving adjacent-shot run groups. Development-only group cross-validation fixes a shared training endpoint before all neural estimators are refitted on the full development cohort. Temporal convolutions, a single-layer LSTM, a time/channel Mixer and a snapshot MLP are trained from random initialization with matched parameter counts and identical query/update budgets. Matched TCN sensor removals test BES/ECEI complementarity, and a fixed TCN–Mixer mean tests model combination. All final estimators are compared on identical later-discharge rows. The protocol separates temporal information, modality contributions and training-route effects in a CES-free virtual diagnostic.

Across 47,817 later-cohort rows, the BES/ECEI TCN has RMSE 429.3 eV [376.3, 464.2], compared with 396.0 eV for the BES-only TCN. Adding sensor history within the matched TCN changes row-weighted MSE by -8.93% [-17.44, +0.37]. Paired information removals distinguish usable sensor information from universal architecture or modality claims.

In matched TCNs, optical sensor history improved the direction and magnitude of within-discharge changes relative to current sensor values alone. BES also reduced pooled error when measured beam inputs were already supplied. A calibration-set input-distance rule identified a subset with fewer large errors.

**Keywords:** KSTAR; ion temperature; virtual diagnostic; causal estimation; chronological generalization.

## 1. Introduction

Ion-temperature evolution is an essential part of edge-plasma characterization in the superconducting KSTAR tokamak [6,7]. Charge-exchange spectroscopy (CES) obtains temperature and rotation through spectral analysis with sufficient photon signal and instrument calibration [4,8]. A detector signal is therefore distinct from a processed temperature available to an estimator. Beam interruptions and unsuccessful fits can leave persistent gaps in the processed record.

We consider a virtual diagnostic that receives no current-discharge CES temperature. Previous discharges provide supervision; current and past BES/ECEI samples provide the inference input. The estimator must infer an absolute reported-temperature level as well as its evolution, without a measured temperature anchor or predicted-temperature feedback.

BES is sensitive to beam emission associated with density and density fluctuations [9]. ECEI measures electron-temperature-related emission and its spatial variation [10]. These diagnostics can carry information about shared plasma evolution, but neither is a direct calibrated measurement of ion temperature. The scientific question is whether their temporal histories and combination provide usable information for that target across discharges and campaign time.

RTCAKENN demonstrates diagnostic-tolerant kinetic-profile reconstruction [1], whereas NN-CES infers plasma parameters from measured spectra [4]. Here the input is a local set of other diagnostics and the output is one CES channel. We compare temporal convolutions [2], recurrent processing [3] and a time/channel MLP [5], together with current-sensor neural controls.

The evaluation is organized around one common chronological cohort. A shared data boundary, fresh initialization and matched neural budgets make the model and input comparisons interpretable. The main results concern the common chronological cohort and its matched information controls.

### 1.1. Scope and comparison questions

This is present-time virtual sensing from other diagnostics. It differs from missing-frame reconstruction using current-discharge CES history, future-state forecasting and recursive use of predicted temperature. CES from earlier discharges supplies training supervision only.

The controls address temporal history, sensor modality, temporal representation and model combination. Removing past sensor values within the same TCN isolates history availability. BES/ECEI removals compare modalities; LSTM and Mixer encode the same available history differently. Fixed averaging tests the additional effect of combining models. All primary contrasts share one later-discharge evaluation cohort.

## 2. Measurements and estimation task

### 2.1. Target and sensor archive

The target \(F_k\) is the processed C VI CES temperature report at channel 18, major radius 2.198 m and midplane \(Z=0.0\) m. The acquisition record describes this as the pedestal-top measurement line. The archive covers the 2022 campaign, discharges 30801--32751. Throughout the paper, \(T_i\) denotes this spectroscopic report.

The input comprises 9 BES channels (105–107, 205–207, 305–307) and 4 ECEI channels (GT1103–GT1403). The acquisition description places the selected optical channels within 1–2 cm radially of the CES target. They are treated as detector signals rather than calibrated density, electron temperature or heat sources.

The source contains 641 discharge files and 247,207 rows. Removing the designated boundary bookkeeping rows leaves 245,925 sensor-grid rows. Sensor values are individual snapshots on the nominal 10 ms grid, not exposure-window averages or native-bandwidth waveforms. Instrument-held target repeats and reports above 3000 eV are excluded from supervision and scoring. Missing target values remain unlabelled. The primary cohort contains 225,793 finite cleaned reports, including early reports that require no preceding CES history.

CES estimates linewidth from the line shape after treating instrumental broadening and background emission [4,8]. Under a simplified thermal Doppler interpretation, the temperature contribution scales with squared relative linewidth. The learning target is the archived CES temperature report produced by this processing.

### 2.2. Causal windows without temperature feedback

Let \(x_k\) contain the sensor channels and \(\log(1+\delta t_k)\), where \(\delta t_k\) is the elapsed time since the preceding retained sample. Sensor NaNs are filled with means fitted on the relevant TRAIN cohort; fixed TRAIN means and standard deviations normalize the channels. Target normalization also uses TRAIN only. Per-discharge rescaling is not used.

At query \(k\), the shared temporal input is a window of at most 127 retained sensor rows from the same discharge. Each position has 9 BES values, 4 ECEI values, one elapsed-time value and one padding indicator, for 15 features. Single-modality controls mask the other diagnostic channels and retain this width. Available rows form a prefix followed by zero padding. No nonpadding entry is later than the query. The predictor is

\[
\widehat T_{i,k}=\mu_T+\sigma_T f_\theta(W_k,\ell_k),
\]

where \(\ell_k\) is the number of available rows and \(\mu_T,\sigma_T\) are frozen TRAIN target statistics. The snapshot MLP reads only the current row. The other estimators receive the same bounded past window. No measured or predicted temperature is an input.

![Causal sensor-to-temperature model](figures/method_overview_primary_en.pdf)

**Figure 1.** Representative TCN path: sensor normalization, window construction and temperature prediction. The clock and padding indicator complete the model input. The CES branch supplies TRAIN supervision only. Tensor grids indicate axes rather than fabricated signal amplitudes.

Histories begin at the initial retained snapshot of each discharge. Label-missing rows remain available as sensor context. Internal time gaps do not trigger a new initialization; actual time differences enter the clock and no missing sensor samples are invented. The window is bounded in retained rows, rather than physical duration.

### 2.3. Eligible labels and the population being evaluated

Target missingness and input missingness are treated separately. A row without a cleaned CES report cannot supply a supervised temperature loss, but its sensors can still contribute to a later causal window. A missing auxiliary entry is instead replaced with a fixed TRAIN mean before normalization. The replacement does not assert that the underlying plasma signal was physically equal to that mean; it defines a reproducible input convention shared by the estimators.

The high-temperature exclusion and held-value treatment define the observable reference population. A missing report, an instrument-retained repeated report and a valid low-variation measurement are not interchangeable objects. The present analysis uses the already fixed cleaning rather than tuning these decisions against neural errors. Consequently, accuracy is evaluated where that same cleaned reference exists. The number of source rows, the number of supervised rows and the number of discharges contributing a score describe different stages of this population.

This distinction also explains why assigned and scored discharge counts can differ without a change in the split. A discharge can belong to a run group and provide sensor rows while having no finite cleaned F for the metric. Table 1 counts discharges that contribute finite labels. TRAIN sensor statistics nevertheless use the retained sensor rows of the assigned TRAIN groups. The grouping rule is applied to the delivered discharge sequence, not rebuilt after selecting an easy subset of labelled observations.

### 2.4. Absolute level, normalization and available information

For a channel \(r\), the normalized input is

\[
z_{k,r}=\frac{x_{k,r}-\mu^{\mathrm{train}}_r}{\sigma^{\mathrm{train}}_r}.
\]

TRAIN-wide normalization preserves whether a discharge's detector level is high or low relative to the development distribution. Per-discharge centring would remove part of that association and, if calculated from a completed evaluation discharge, would also use samples unavailable at an early query. Fixed statistics permit a causal deployment interface with no need to estimate a whole-shot offset before inference begins.

Absolute-level prediction remains a learned property of the development distribution. The same local detector pattern can occur under different combinations of heating, density, geometry and transport. A temporal window may disambiguate some of those combinations by describing the path into the current state. The architecture does not guarantee that all such ambiguity is resolved. This motivates evaluating both current-input and history-based models on the same later discharges, rather than interpreting either a visual trace or a low training error as evidence of identifiability.

## 3. Common validation and matched estimators

### 3.1. Chronological evaluation and development-only selection

Run groups are defined from sorted delivered shot numbers: consecutive differences no greater than 3 join the same group. Complete groups remain on one side of every fitting/evaluation boundary. The final 30% of chronological groups form a single outer evaluation cohort; all development discharges precede all outer evaluation discharges. Structured partitions answer a different generalization question from random row splitting [11].

Development covers discharges 30801–32076, with 60 run groups, 443 discharges contributing finite F and 177,976 supervised rows. The common later cohort covers 32080–32751, with 27 groups, 194 contributing discharges and 47,817 scored rows. Sensor-statistics fitting also retains unlabelled rows in assigned TRAIN groups.

Within development, 3 group folds provide internal validation. Whole-group assignment balances label counts without using their values or any model errors. Each inner fit estimates its normalization from that inner TRAIN alone. Candidate durations are specified in Appendix S1. One shared endpoint is selected from pooled inner-validation squared error across all neural arms and folds:

\[
E^*=\arg\min_{E\in\mathcal E}\sum_{j\in\mathcal J}\sum_{m\in\mathcal M}\sum_{k\in\mathcal V_j}(\widehat T^{(j,m,E)}_{i,k}-F_k)^2.
\]

Ties use the earlier endpoint. Every final neural model is then initialized afresh and fitted on the full development cohort for the same \(E^*\), using the same learning-rate trajectory through that endpoint. Within the primary protocol, outer errors do not determine endpoints, seeds, mixture weights or input settings.

![Common chronological validation](figures/primary_validation_en.pdf)

**Figure 2.** One chronological boundary surrounds the complete development procedure. Inner group validation selects a common endpoint. Final refits use all development groups; frozen predictors then share the same later evaluation rows. The outer cohort does not feed normalization or endpoint selection.

**Table 1.** Inner fitting/validation support and final common evaluation. Shot counts refer to discharges contributing finite cleaned F.

| Stage | Cohort | Run groups | Shots with F | F rows |
|---|---|---|---|---|
| Inner 1 | TRAIN | 40 | 298 | 118,648 |
| Inner 1 | VAL | 20 | 145 | 59,328 |
| Inner 2 | TRAIN | 40 | 287 | 118,653 |
| Inner 2 | VAL | 20 | 156 | 59,323 |
| Inner 3 | TRAIN | 40 | 301 | 118,651 |
| Inner 3 | VAL | 20 | 142 | 59,325 |
| Final refit | Development | 60 | 443 | 177,976 |
| Locked evaluation | Chronological TEST | 27 | 194 | 47,817 |

### 3.2. Neural estimators and information controls

All neural estimators use random initialization and the same supervised queries, order and update budget. Parameter counts are matched to compare input information and temporal representation under similar capacity. Numerical settings and model configurations are collected in Appendix S1.

The TCN combines current and past sensor samples through dilated causal convolutions. Its residual block is

\[
\begin{aligned}
z_{\ell,k}&=\operatorname{GELU}(\operatorname{LN}_\ell(h_{\ell-1,k})),\\
h_{\ell,k}&=h_{\ell-1,k}+\operatorname{Dropout}\!\left[\operatorname{GELU}\!\left(b_\ell+\sum_{q=0}^{K-1}W_{\ell,q}z_{\ell,k-qd_\ell}\right)\right].
\end{aligned}
\]

The readout applies feature LayerNorm and a nonlinear scalar head. LayerNorm acts within each time position. The LSTM has one recurrent layer and a nonlinear head, evaluated at the current position. The Mixer alternates temporal and feature MLPs inside the query's available window; its temporal mixing never receives an observed future sample. The snapshot MLP supplies a capacity-matched current-input comparison.

![Implemented TCN block and context](figures/tcn_architecture_primary_en.pdf)

**Figure 3.** Dilated causal context and the implemented pre-normalized, single-convolution residual block. Detailed configurations are provided in Appendix S1. All temporal families share the same available input-window length.

### 3.3. Alternative temporal and snapshot representations

The single-layer LSTM compresses the same sensor window into a recurrent hidden state [3]. The Mixer alternates temporal and feature MLPs within that window [5]. Both receive only inputs available by the current query. The snapshot MLP receives the current sensor row alone. Appendix S1 gives the recurrent and mixing equations.

### 3.4. Shared optimization and refitting

The fitting objective for an inner TRAIN cohort \(\mathcal T_j\) is

\[
\mathcal L_{j,m}(\theta)=\frac{1}{|\mathcal T_j|}\sum_{k\in\mathcal T_j}
\left[f_{\theta,m}(W_k,\ell_k)-\frac{F_k-\mu_{T,j}}{\sigma_{T,j}}\right]^2.
\]

Normalization keeps the optimization scale consistent across estimators within a fold. All eligible TRAIN queries appear once per epoch, including queries near the beginning of a discharge. Their windows use the available prefix rather than requiring a complete preceding history. Matching the query permutation and batch size makes an epoch represent the same supervised exposure for every neural arm in that stage.

Appendix S1 gives the complete optimization and aggregation settings. The endpoint criterion is evaluated in restored temperature units, so fold-specific target normalization does not silently redefine which physical prediction error is being selected. Pooled squared error gives a common training-duration decision; the selected endpoint is not chosen separately for a preferred family or a favourable outer partition.

Refitting on all development groups serves a different purpose from reporting an inner validation score. The inner folds estimate the effect of the candidate duration on unseen development groups. Once that duration is fixed, withholding those inner validation groups from the final fit would unnecessarily reduce its available development data. The final refits therefore relearn normalization and weights from the full development cohort. The later chronological cohort remains outside both operations.

### 3.5. BES/ECEI control models and fixed combinations

The direct temporal-information control uses the same TCN architecture with past BES/ECEI values removed before its input stem. Current sensor values, the complete elapsed-time clock, validity indicators, input-window length, parameter count and initialization are preserved. Its final seeds use the same development cohort, query order, optimizer and common endpoint as the sensor-history TCN. This additional control was fitted after the primary protocol and did not participate in endpoint selection.

This contrast asks whether past sensor values contribute information conditional on the same timing and availability metadata. The snapshot MLP provides a separate current-input neural reference; its comparison changes architecture as well as temporal availability. Persistence is initialized at the supervised TRAIN target mean and holds that temperature at every query, equivalent to holding zero in standardized target units. LSTM and Mixer retain the shared sensor history and test alternative temporal representations.

Each final neural family uses the same prescribed random seeds. Its absolute-temperature outputs are averaged with equal weights. A separate fixed combination averages the TCN-family and Mixer-family means:

\[
\widehat T^{(m)}_{i,k}=\frac{1}{S}\sum_{s=1}^{S}\widehat T^{(m,s)}_{i,k},\qquad
\widehat T^{\mathrm{mix}}_{i,k}=\tfrac12\widehat T^{\mathrm{TCN}}_{i,k}+\tfrac12\widehat T^{\mathrm{Mixer}}_{i,k}.
\]

The ensemble members share the same development cohort. The fixed mixture and its concurrent constituent families are compared directly on paired rows. Appendix S1 specifies optimization and the complete aggregation diagram.

### 3.6. Metrics, pairing and group sensitivity

On common eligible rows \(\mathcal Q\),

\[
\operatorname{MSE}(M)=\frac{1}{|\mathcal Q|}\sum_{k\in\mathcal Q}(\widehat T^M_{i,k}-F_k)^2,\quad
\operatorname{RMSE}(M)=\sqrt{\operatorname{MSE}(M)},\quad
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A)}{\operatorname{MSE}(B)}-1\right]\%.
\]

Negative contrast indicates lower candidate MSE. The primary row-weighted metric is accompanied by group-equal MSE, MAE and bias. Paired resampling retains complete run groups to obtain nominal 95% percentile intervals. Leave-one-group-out contrast ranges show whether one group changes the effect direction. Seed-level and elapsed-time readouts accompany the pooled comparison; elapsed-time bins do not select a switching rule.

**Interval colours:** negative throughout; positive throughout; includes zero.

Row-weighted error represents an average scored timestamp; group-equal error represents an average run group. The same resampled groups are applied to every paired model. Leave-one-group-out contrasts check sensitivity to individual groups. Appendix S2 provides the calculations and resampling settings.

## 4. Common chronological assessment

### 4.1. Accuracy relative to a sensor-free reference

Figure 4 compares BES-based temperature traces with the constant TRAIN-mean estimate across three discharges. In panel (a), the BES-only TCN follows the elevated temperature and subsequent drop. Panel (b) shows an interval with unavailable CES labels. In panel (c), the estimates remain low through much of the discharge and miss several high reports.

![CES and model traces on held-out discharges](../../data/current/figures/paper_baselines/baseline_traces_en.pdf)

**Figure 4.** CES reports (points), BES-only TCN (solid) and TRAIN-mean persistence (dashed). Panels (a)–(c) show the discharge with most scored frames from the run groups nearest the 15th, 50th and 85th percentiles of the group-level MSE contrast, respectively. Solid lines break at gaps in scored frames. Time is measured from the initial scored frame of each discharge.

Across the common evaluation cohort, the paired MSE change for the BES-only TCN was -21.68% [-32.68, -10.35] relative to TRAIN-mean persistence. The 95% run-group interval excluded zero.

**Table 2.** Common chronological TEST accuracy. Neural entries average all prespecified seeds.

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

**Table 3.** Paired primary contrasts.

| Candidate / reference | MSE change (%) |
|---|---|
| TCN / Snapshot MLP | -1.76% [-7.99, +6.00]; no |
| TCN / TCN, BES only | +17.53% [-2.21, +45.59]; no |
| TCN / TCN, ECEI only | -16.45% [-36.52, +9.61]; no |
| TCN / LSTM | +3.89% [-4.48, +13.89]; no |
| TCN / Mixer | +2.28% [-4.56, +7.18]; no |
| TCN + Mixer / TCN | -4.44% [-6.19, -1.48]; yes |
| TCN + Mixer / Mixer | -2.26% [-6.15, +0.69]; no |

**Table 4.** Paired contrasts against persistence on the common cohort.

| Estimator / persistence | MSE change (%) |
|---|---|
| Snapshot MLP | -6.30% [-25.60, +14.62]; no |
| BES/ECEI TCN | -7.95% [-26.78, +14.64]; no |
| BES-only TCN | -21.68% [-32.68, -10.35]; yes |
| LSTM | -11.40% [-34.62, +15.51]; no |
| Mixer | -10.00% [-27.24, +9.12]; no |

The primary model comparisons use the same scored frames and neural training budget. Figure 5 shows where the prediction of absolute temperature remains difficult across the cohort.

![Prediction versus reported temperature on all scored frames](../../data/current/figures/paper_baselines/baseline_parity_en.pdf)

**Figure 5.** Joint density of prediction and CES-reported temperature across the full evaluation cohort. The axes, binning and logarithmic colour scale are common. The dashed line marks equal values.

### 4.2. Matched temporal-information control

**Table 5.** Matched TCN accuracy on the same chronological rows.

| Estimator | RMSE (eV) | MAE (eV) | Bias (eV) |
|---|---|---|---|
| Sensor-history TCN | 429.3 [376.3, 464.2] | 300.5 | -18.3 |
| Current-sensor TCN | 449.9 [397.7, 488.1] | 324.7 | +20.5 |

**Table 6.** Paired sensor-history and neural-control contrasts.

| Candidate / reference | MSE change (%) |
|---|---|
| Sensor-history TCN / Current-sensor TCN | -8.93% [-17.44, +0.37]; no |
| Current-sensor TCN / Snapshot MLP | +7.88% [-2.59, +18.41]; no |

To test within-discharge tracking, we paired two available CES reports within each discharge at fixed lags of 20, 100 and 300 ms, allowing a 5 ms tolerance. We evaluated absolute change error on all pairs and directional hit rates for measured changes of at least 100 eV in either direction.

At 100 ms, the history TCN had upward and downward hit rates of 65.3% and 60.3%, compared with 58.6% and 54.6% for the current-sensor TCN. Change MAE was 184 versus 214 eV. The 95% intervals for all three paired differences excluded zero. Appendix S4 reports the three lags and the persistence comparison.

![Temperature-change tracking with matched TCNs](../../data/current/figures/paper_baselines/baseline_change_en.pdf)

**Figure 6.** Direction hit rates and change MAE versus lag for matched TCNs. Appendix S4 gives paired intervals and the zero-change persistence comparison.

### 4.3. Fixed model combination

The fixed TCN/LSTM half-average combines the two family means without fitting a combination weight. This extension was specified after the pooled model results had been inspected and is exploratory.

**Table 7.** Paired contrasts for the fixed TCN/LSTM half-average.

| Reference | Mixture / reference MSE change (%) |
|---|---|
| TCN | -5.79% [-10.29, -2.06]; yes |
| LSTM | -2.12% [-6.59, +2.68]; no |
| TCN + Mixer | -1.42% [-6.38, +3.20]; no |
| BES-only TCN | +10.72% [-9.00, +38.53]; no |

### 4.4. Evidence for the observed differences

The matched history/current-sensor contrast separates temporal availability from architecture. Its row-weighted MSE change is -8.93% [-17.44, +0.37], while the group-equal change is -7.70% [-14.12, -0.74]. The different interval conclusions show that the distribution of labelled rows across groups matters. The following whole-cohort removals quantify the contribution of each information source under the fixed fitting procedure.

**Table 8.** Whole-cohort MSE change after removing sensor information and refitting. The reference is the full BES/ECEI TCN. Positive values mean that removing the information increases error.

| Removed information | Removal MSE change (%) |
|---|---|
| Past sensor samples | +9.81% [-0.44, +21.14]; no |
| BES | +19.69% [-8.63, +58.58]; no |
| ECEI | -14.91% [-31.24, +2.21]; no |

Appendix S2 directly compares these removal penalties using their common denominator.

### 4.5. TRAIN input support and large errors

![Absolute prediction residual versus TRAIN input distance](../../data/current/figures/paper_baselines/baseline_support_en.pdf)

**Figure 7.** Absolute residual of the frozen BES-only TCN versus distance to the nearest TRAIN input summary. The dashed line marks the TRAIN support boundary used in this analysis.

BES history is summarized by current values, past means, standard deviations, changes, missingness indicators and context length. Distances to different TRAIN shots are computed after TRAIN-only feature standardization. The upper tail of the TRAIN leave-one-shot-out distance distribution defines support-distant inputs. This diagnoses support in the specified summary representation.

**Table 9.** Large residuals within and outside the defined TRAIN support. A large residual exceeds the TRAIN target SD (366.6 eV). These are descriptive error counts, not invalid measurements.

| Input support | Large-error / scored rows | Large-error rate |
|---|---|---|
| TRAIN-support near | 9,369 / 41,376 | 22.6% |
| TRAIN-support distant | 1,699 / 6,441 | 26.4% |

Large residuals also occur near TRAIN support, so not every error can be labelled OOD. Neighbouring TRAIN target spread and fitted residuals are inspected together to distinguish similar-input target variation from model residuals.

### 4.6. Information beyond measured beam inputs

This comparison retains the same 47,817 rows and 27 run groups as Section 4.1. Each TCN is refitted with a wider input stem. All arms receive the clock, padding indicator and shared auxiliary validity flags. Signal values and beam-on indicators vary with the arm. The BES and BES/ECEI controls therefore condition on additional availability information, which changes the comparison reported in Table 10 relative to Table 3.

**Table 10.** Paired signal contrasts under shared availability information. NBI denotes neutral beam injection inputs.

| Candidate / reference | MSE change [95% interval] |
|---|---|
| NBI+BES / NBI | -39.25% [-48.56, -17.39]; yes |
| NBI+BES+ECEI / NBI+BES | +19.00% [-2.27, +42.42]; no |
| BES+ECEI / BES | +13.81% [-5.67, +43.88]; no |
| BES+Mirnov / BES | -11.05% [-24.64, -0.94]; yes |
| BES+ECEI+Mirnov / BES+ECEI | -0.41% [-6.27, +5.99]; no |
| NBI / BES | +37.08% [-4.39, +80.97]; no |

Adding BES to NBI reduced pooled error. The interval for this contrast in the 100 ms immediately after an observed beam-state change included zero. The Mirnov contrast showed a pooled reduction with BES alone, with a smaller group-equal point estimate, and remained unresolved when both optical inputs were supplied.

### 4.7. Identifying frames at risk of large errors

We kept the Section 4.1 BES-only TCN fixed and set its input-distance cutoff at the median over chronologically earlier calibration discharges. Table 11 compares selected and all rows within the subsequent screening subset. The full-cohort MAE in Table 2 includes the earlier groups as well. Inference uses sensor summaries and the TRAIN reference bank.

The later screening subset contained 19,983 rows in 18 run groups. The TRAIN-distance cutoff retained 45.8% of those rows. MAE was 209 eV over all rows and 167 eV over retained rows. The fraction with absolute error above 400 eV was 12.0% and 7.2%, respectively. Both paired cluster intervals excluded zero. The screening rule leaves the point estimator unchanged.

**Table 11.** Paired error differences associated with the input-distance rule.

| Metric | Selected minus all [95% interval] |
|---|---|
| MAE | -42.78 eV [-58.06, -20.33]; yes |
| Absolute error above 400 eV | -4.84 pp [-7.42, -1.03]; yes |

## 5. Discussion

### 5.1. Information supplied by the sensors

Density-sensitive beam emission and electron emission can carry information about heating response, confinement and edge transitions that co-vary with the CES report [7,9,10]. TRAIN-wide normalization retains cross-discharge signal-level differences that can contribute to absolute-temperature estimation. The common later cohort tests transfer of those associations.

For a fixed ECEI receiver band, a change in the magnetic-field profile may shift the emitting layer relative to the CES channel. Near the edge, optical depth and density-dependent access to the emitting layer can also change the relation between detected intensity and local electron temperature [10]. KSTAR measurements show that ion-temperature barriers can vary across operating conditions [14]. These mechanisms motivate checking ECEI channel alignment, field and density before assigning the error change to degraded signal transfer. The available data do not establish which mechanism operated in the later cohort.

The matched NBI comparison supports incremental BES information beyond the recorded beam variables. These variables describe the recorded beam input and availability. Local deposition and changes in plasma conditions can still contribute to the association. The dependence of the Mirnov contrast on the available optical channels motivates a repeat comparison on another campaign.

### 5.2. Temporal context and model combination

History can distinguish paths into a similar current sensor state. The same-TCN history-removal control separates that contribution from a change of architecture. Available context is short near initialization and later moves as a bounded window. Elapsed-time differences are therefore interpreted alongside context availability and operating conditions. This predictor does not feed back its temperature output.

Fixed averaging can reduce components of error that differ between estimators, which is why each mixture is compared with both constituents. The TCN/LSTM reduction relative to TCN and its unresolved contrast with LSTM define the supported scope of that combination.

### 5.3. Limitations and subsequent validation

This is an exploratory assessment within one campaign [12]; independent-campaign validation is needed. Run-group percentile intervals are conditional on the fitted predictors and available groups. They omit refitting/selection uncertainty and have no finite-group coverage guarantee [13]. Increasing resampling draws cannot supply additional independent groups.

The target contains C VI spectroscopic and fitting variability rather than an independent main-ion temperature reference. Channel identifiers and relative radial alignment do not supply individual calibrated sensor coordinates or a constant flux location relative to a moving pedestal. Accuracy where cleaned reports exist does not establish the error at genuinely unlabelled frames or a microscopic sensor-to-temperature mechanism.

The comparison matches neural capacity and update budgets. The LSTM has bounded query-window context in this experiment. The source provides retained snapshots. Appendix S5 reports predictive-interval calibration and local computation latency. Narrower intervals from the neighbour rule were accompanied by lower empirical coverage than the TCN fixed-width interval. Independent campaigns are needed to confirm the error screening and the interval trade-off.

## 6. Conclusions

The common chronological comparison separates available sensor information from the temporal representation used to estimate CES-reported ion temperature without current-discharge CES. The BES-only TCN has the smallest RMSE point estimate. History contribution remains unresolved by the pooled row-weighted interval, while group-equal and some conditional contrasts indicate error reduction. Fixed TCN/LSTM averaging reduces error relative to TCN, without establishing an improvement over LSTM or BES-only TCN.

In the same TCN, optical history improved change tracking relative to current sensor inputs. The beam-input comparison identifies incremental information from BES. TRAIN distance identifies a subset with lower observed error. These findings quantify where the estimator is more reliable and which available information contributes to accuracy within the recorded campaign.

## Data availability

Underlying KSTAR measurements and prediction traces are subject to data-access permissions. Aggregate protocol information, model specifications, source hashes and verified reports accompany the research code. Manuscript tables are generated from those records without fitting or rescoring.

## References


[1] Shousha R, Seo J, Erickson K, Xing Z, Kim S K, Abbate J and Kolemen E 2024 Machine learning-based real-time kinetic profile reconstruction in DIII-D *Nuclear Fusion* **64** 026006. [doi:10.1088/1741-4326/ad142f](https://doi.org/10.1088/1741-4326/ad142f).

[2] Bai S, Kolter J Z and Koltun V 2018 An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

[3] Hochreiter S and Schmidhuber J 1997 Long short-term memory *Neural Computation* **9** 1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).


[4] Lee J K, Ko W H, Lee H H, Kim B, Lee Y H, Shin G W, Kim J and Lee J M 2026 Neural network-based analysis of charge exchange spectra in KSTAR *Fusion Engineering and Design* **222** 115518. [doi:10.1016/j.fusengdes.2025.115518](https://doi.org/10.1016/j.fusengdes.2025.115518).

[5] Chen S-A, Li C-L, Yoder N, Arik S O and Pfister T 2023 TSMixer: An all-MLP architecture for time series forecasting. *Transactions on Machine Learning Research*. [OpenReview](https://openreview.net/forum?id=wbpxTuXgm0).

[6] Lee G S et al 2001 Design and construction of the KSTAR tokamak *Nuclear Fusion* **41** 1515–1523. [doi:10.1088/0029-5515/41/10/318](https://doi.org/10.1088/0029-5515/41/10/318).

[7] Lee S G et al 2022 Overview and recent progress of KSTAR diagnostics *Journal of Instrumentation* **17** C01065. [doi:10.1088/1748-0221/17/01/C01065](https://doi.org/10.1088/1748-0221/17/01/C01065).

[8] Ko W-H, Lee H, Seo D and Kwon M 2010 Charge exchange spectroscopy system calibration for ion temperature measurement in KSTAR *Review of Scientific Instruments* **81** 10D740. [doi:10.1063/1.3496991](https://doi.org/10.1063/1.3496991).

[9] Nam Y U, Zoletnik S, Lampert M, Kovácsik Á and Wi H M 2014 Edge electron density profiles and fluctuations measured by two-dimensional beam emission spectroscopy in the KSTAR *Review of Scientific Instruments* **85** 11E434. [doi:10.1063/1.4894839](https://doi.org/10.1063/1.4894839).

[10] Yun G S et al 2014 Quasi 3D ECE imaging system for study of MHD instabilities in KSTAR *Review of Scientific Instruments* **85** 11D820. [doi:10.1063/1.4890401](https://doi.org/10.1063/1.4890401).

[11] Roberts D R et al 2017 Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure *Ecography* **40** 913–929. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).

[12] Varma S and Simon R 2006 Bias in error estimation when using cross-validation for model selection *BMC Bioinformatics* **7** 91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).

[13] Cameron A C and Miller D L 2015 A practitioner's guide to cluster-robust inference *Journal of Human Resources* **50** 317–372. [doi:10.3368/jhr.50.2.317](https://doi.org/10.3368/jhr.50.2.317).

[14] Ko W-H et al 2015 Ion temperature and toroidal velocity edge transport barriers in KSTAR *Nuclear Fusion* **55** 083013. [doi:10.1088/0029-5515/55/8/083013](https://doi.org/10.1088/0029-5515/55/8/083013).
