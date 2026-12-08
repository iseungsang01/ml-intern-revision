# Temporal and multimodal information for CES-free ion-temperature virtual sensing in KSTAR

**Completed primary chronological evaluation; conditional intervals.**

## Abstract

We study causal estimation of the CES-reported ion temperature at a KSTAR pedestal-top measurement channel when no CES value from the current discharge is supplied, including initialization. BES and ECEI provide the sensor input. A common chronological evaluation separates earlier development discharges from later evaluation discharges while preserving adjacent-shot run groups. Development-only group cross-validation fixes a shared training endpoint before all neural estimators are refitted on the full development cohort. Temporal convolutions, a single-layer LSTM, a time/channel Mixer and a snapshot MLP are trained from random initialization with matched parameter counts and identical query/update budgets. Matched TCN sensor removals test BES/ECEI complementarity, and a fixed TCN–Mixer mean tests model combination. All final estimators are compared on identical later-discharge rows. The protocol separates temporal information, modality contributions and training-route effects in a CES-free virtual diagnostic.

Across 47,817 later-cohort rows, the BES/ECEI TCN has RMSE 429.3 eV [376.3, 464.2], compared with 396.0 eV for the BES-only TCN. Adding sensor history within the matched TCN changes row-weighted MSE by -8.93% [-17.44, +0.37]. Conditional removals and past-CES GP references distinguish usable sensor information from universal architecture or modality claims.

**Keywords:** KSTAR; ion temperature; virtual diagnostic; causal estimation; chronological generalization.

## 1. Introduction

Ion-temperature evolution is an essential part of edge-plasma characterization in the superconducting KSTAR tokamak [7,8]. Charge-exchange spectroscopy (CES) obtains temperature and rotation through spectral analysis with sufficient photon signal and instrument calibration [5,9]. A detector signal is therefore distinct from a processed temperature available to an estimator. Beam interruptions and unsuccessful fits can leave persistent gaps in the processed record.

We consider a virtual diagnostic that receives no current-discharge CES temperature. Previous discharges provide supervision; current and past BES/ECEI samples provide the inference input. The estimator must infer an absolute reported-temperature level as well as its evolution, without a measured temperature anchor or predicted-temperature feedback.

BES is sensitive to beam emission associated with density and density fluctuations [10]. ECEI measures electron-temperature-related emission and its spatial variation [11]. These diagnostics can carry information about shared plasma evolution, but neither is a direct calibrated measurement of ion temperature. The scientific question is whether their temporal histories and combination provide usable information for that target across discharges and campaign time.

RTCAKENN demonstrates diagnostic-tolerant kinetic-profile reconstruction [1], whereas NN-CES infers plasma parameters from measured spectra [5]. Here the input is a local set of other diagnostics and the output is one CES channel. We compare temporal convolutions [2], recurrent processing [3] and a time/channel MLP [6], together with current-sensor neural controls.

The evaluation is organized around one common chronological cohort. A shared data boundary, fresh initialization and matched neural budgets make the model and input comparisons interpretable. Earlier exploratory comparisons motivated this protocol and are retained in the appendix. The main results concern the common chronological cohort and its matched information controls.

### 1.1. Diagnostic reconstruction, forecasting and virtual sensing

Several estimation problems can produce a temperature trace while requiring quite different information. Spatial profile reconstruction conditions on measurements at other radii. Forecasting predicts a future plasma state from an available present state and actuator history. Missing-frame reconstruction uses a diagnostic's earlier measurements to estimate its current unavailable value. A CES-free virtual diagnostic instead estimates the present report from different diagnostics without a temperature observation from the discharge being evaluated. The distinction determines both what can initialize the model and which baselines are meaningful.

In the present setting, a highly accurate estimator that requires a processed CES anchor cannot simply be substituted for a sensor-only estimator. Its conditioning information is different. Conversely, the absence of a current-discharge CES input does not imply absence of supervised training: reports from development discharges define the temperature scale and the mapping to sensor patterns. The transferable quantity is a learned conditional relationship, not an uncalibrated voltage-to-temperature conversion established independently for every discharge.

This also separates the role of a temporal encoder from that of autonomous temperature rollout. A temporal encoder retains or reprocesses sensor history. In an output-feedback system, a previous estimated temperature becomes an input to a later estimate. Both use information available in the past, but their finite representations and error pathways differ. The current study fixes the sensor-history route so that architectural and modality comparisons are not mixed with an additional feedback choice.

### 1.2. From model comparison to information attribution

A comparison between existing temporal models can establish a practical error contrast under a specified input regime. By itself it does not identify why that contrast occurs. The temporal model can differ in parameter count, initialization, optimization exposure, input history, feature construction and aggregation. We therefore organize the study as a set of connected information questions rather than a search for a partition-specific minimum score.

The snapshot control tests the value of information preceding the current detector sample. The sensor-removal controls retain the temporal architecture while changing its measured inputs. The temporal-family controls retain the available window while changing how it is encoded. Finally, fixed averaging tests whether concurrent estimators have complementary residuals. These comparisons have distinct reference models, which remain explicit throughout the analysis.

A common chronological evaluation is important because useful interpolation within a campaign need not imply transfer to later operating conditions. Reusing several historical partitions can expose this sensitivity, but it does not create a single deployable rule. The present design uses earlier observations to define the fitting procedure and holds its application fixed across later discharges. The historical evidence is used to explain the need for that design, while the locked evaluation supplies its separate performance assessment.

## 2. Measurements and estimation task

### 2.1. Target and sensor archive

The target \(F_k\) is the processed C VI CES temperature report at channel 18, major radius 2.198 m and midplane \(Z=0.0\) m. The acquisition record describes this as the pedestal-top measurement line. The archive covers the 2022 campaign, discharges 30801--32751. Throughout the paper, \(T_i\) denotes this spectroscopic report.

The input comprises 9 BES channels (105–107, 205–207, 305–307) and 4 ECEI channels (GT1103–GT1403). The acquisition description places the selected optical channels within 1–2 cm radially of the CES target. They are treated as detector signals rather than calibrated density, electron temperature or heat sources.

The source contains 641 discharge files and 247,207 rows. Removing the designated boundary bookkeeping rows leaves 245,925 sensor-grid rows. Sensor values are individual snapshots on the nominal 10 ms grid, not exposure-window averages or native-bandwidth waveforms. Instrument-held target repeats and reports above 3000 eV are excluded from supervision and scoring. Missing target values remain unlabelled. The primary cohort contains 225,793 finite cleaned reports, including early reports that require no preceding CES history.

The distinction between an emission spectrum and its reported temperature is central to the target definition. A linewidth-based estimate depends on the line shape after instrumental and background contributions have been treated. Under a simplified thermal Doppler interpretation, the temperature contribution scales with the squared relative spectral width,

\[
T_{\mathrm{line}}\propto m_i c^2\left(\frac{\sigma_\lambda}{\lambda_0}\right)^2.
\]

This relation explains why spectral fitting and calibration affect the reported quantity. It is not used as a training equation or as an independently measured error model in this study. In particular, a single reported temperature is not assumed to be a linear temporal average of a perfectly known instantaneous thermodynamic temperature.

More generally, write the report as a diagnostic reduction operator,

\[
F_k=\mathcal R\!\left(\{S(\lambda,s):s\in\mathcal I_k\};\eta_k\right),
\]

where the spectrum \(S\) is accumulated over an exposure interval \(\mathcal I_k\), and \(\eta_k\) represents instrumental and fitting conditions. The learned model approximates the conditional behaviour of this report given the archived auxiliary signals. This observation-level formulation keeps the target aligned with the data actually available for training and evaluation.

The auxiliary snapshots and the CES exposure therefore have different temporal meanings. A sensor sample at a timestamp is not automatically a summary of all fluctuations within the corresponding exposure. Temporal windows let an estimator use neighbouring available snapshots, but do not reconstruct unrecorded high-frequency content by definition. Retaining the archive's actual sampling convention makes this distinction visible rather than assuming a bandwidth gain from the neural architecture alone.

### 2.2. Causal windows without temperature feedback

Let \(x_k\) contain the sensor channels and \(\log(1+\delta t_k)\), where \(\delta t_k\) is the elapsed time since the preceding retained sample. Sensor NaNs are filled with means fitted on the relevant TRAIN cohort; fixed TRAIN means and standard deviations normalize the channels. Target normalization also uses TRAIN only. Per-discharge rescaling is not used.

At query \(k\), the shared temporal input is a window of at most 127 retained sensor rows from the same discharge. Available rows form a prefix, followed by zero padding; a validity feature identifies that padding. Thus \(W_k\) has 15 features per position. No nonpadding entry is later than the query. The predictor is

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

Run groups are defined from sorted delivered shot numbers: consecutive differences no greater than 3 join the same group. Complete groups remain on one side of every fitting/evaluation boundary. The final 30% of chronological groups form a single outer evaluation cohort; all development discharges precede all outer evaluation discharges. Structured partitions answer a different generalization question from random row splitting [12].

Development covers discharges 30801–32076, with 60 run groups, 443 discharges contributing finite F and 177,976 supervised rows. The common later cohort covers 32080–32751, with 27 groups, 194 contributing discharges and 47,817 scored rows. Sensor-statistics fitting also retains unlabelled rows in assigned TRAIN groups.

Within development, 3 group folds provide internal validation. Whole-group assignment balances label counts without using their values or any model errors. Each inner fit estimates its normalization from that inner TRAIN alone. Candidate endpoints are 32, 64, 128 epochs. One shared endpoint is selected from pooled inner-validation squared error across all neural arms and folds:

\[
E^*=\arg\min_{E\in\mathcal E}\sum_{j\in\mathcal J}\sum_{m\in\mathcal M}\sum_{k\in\mathcal V_j}(\widehat T^{(j,m,E)}_{i,k}-F_k)^2.
\]

Ties use the earlier endpoint. Every final neural model is then initialized afresh and fitted on the full development cohort for the same \(E^*\), using the same learning-rate trajectory through that endpoint. Outer evaluation errors do not determine endpoints, seeds, mixture weights or input settings.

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

### 3.2. Fresh neural models and information controls

All neural estimators use random initialization, normalized squared-error loss, the same supervised queries in the same order, and equal update counts within each stage. Their parameter counts are matched within 10% without using temperature values to choose model widths. Table 2 reports the resulting architectures. The primary comparison concerns these fixed configurations and input representations.

**Table 2.** Neural estimators and parameter counts. TCN sensor-removal arms preserve the architecture and initialization while setting the omitted modality to zero.

| Estimator | Structure | Parameters |
|---|---|---|
| TCN | 6 residual blocks; width 128 | 307,841 |
| LSTM | Single recurrent layer; width 264 | 314,289 |
| Mixer | Time/feature MLP; width 120 | 309,517 |
| Snapshot MLP | Current-row MLP; width 384 | 302,209 |
| TCN, BES only | Same TCN; BES input | 307,841 |
| TCN, ECEI only | Same TCN; ECEI input | 307,841 |

The TCN projects inputs to width 128 and applies 6 single-convolution residual blocks with kernel size 3 and dilations 1, 2, 4, 8, 16, 32. Its bounded context spans 127 rows. A block is

\[
\begin{aligned}
z_{\ell,k}&=\operatorname{GELU}(\operatorname{LN}_\ell(h_{\ell-1,k})),\\
h_{\ell,k}&=h_{\ell-1,k}+\operatorname{Dropout}\!\left[\operatorname{GELU}\!\left(b_\ell+\sum_{q=0}^{K-1}W_{\ell,q}z_{\ell,k-qd_\ell}\right)\right].
\end{aligned}
\]

The readout applies feature LayerNorm and a nonlinear scalar head. LayerNorm acts within each time position. The LSTM has one recurrent layer and a nonlinear head, evaluated at the current position. The Mixer alternates temporal and feature MLPs inside the query's available window; its temporal mixing never receives an observed future sample. The snapshot MLP supplies a capacity-matched current-input comparison.

![Implemented TCN block and context](figures/tcn_architecture_primary_en.pdf)

**Figure 3.** Dilated causal context and the implemented pre-normalized, single-convolution residual block. The illustrated subset expands to the full dilation sequence above. All temporal families share the same available input-window length.

### 3.3. Recurrent, mixing and snapshot representations

The recurrent comparator uses a single LSTM layer [3]. At each available position it updates a cell state and a hidden state through input, forget and output gates. A compact notation for this update is

\[
\begin{aligned}
i_j&=\sigma(A_i u_j+B_i h_{j-1}+b_i),&f_j&=\sigma(A_f u_j+B_f h_{j-1}+b_f),\\
o_j&=\sigma(A_o u_j+B_o h_{j-1}+b_o),&g_j&=\tanh(A_g u_j+B_g h_{j-1}+b_g),\\
c_j&=f_j\odot c_{j-1}+i_j\odot g_j,&h_j&=o_j\odot\tanh(c_j).
\end{aligned}
\]

Here \(u_j\) is a row of the same query window supplied to the other temporal families. The scalar readout uses the hidden output at the current valid position. Positions padded after that point cannot affect the recurrent output read there. The window is reprocessed for each query in the implemented comparison; it is not an unbounded full-discharge recurrent state. This fixes available context across temporal families while allowing the recurrent gates to learn how that context should be compressed.

The Mixer processes a projected window \(H\) by alternating temporal and feature residual maps [6]. Writing the two maps as \(\mathcal T\) and \(\mathcal C\), its block has the form

\[
H'=H+\mathcal T\!\left(\operatorname{LN}_t(H)\right),\qquad
H''=H'+\mathcal C\!\left(\operatorname{LN}_c(H')\right).
\]

The temporal map operates across positions and the feature map across channels. Unlike a causal convolution, the temporal MLP need not be triangular inside the supplied tensor. Causality follows from constructing that entire tensor using only samples available at the query and marked padding. No observed sample from a later query is present. This is an important difference between a causal input construction and an operator that must remain causal at every intermediate sequence position.

The snapshot MLP is evaluated on the current row alone. Its parameter count is matched to the temporal models, so a temporal/snapshot error contrast is not explained simply by comparing a large network with a small linear readout. Equal capacity does not make their function classes identical: the snapshot model is deliberately denied the preceding detector samples. The contrast measures the usefulness of that input context within the fixed fitting procedure.

### 3.4. Shared optimization and refitting

The fitting objective for an inner TRAIN cohort \(\mathcal T_j\) is

\[
\mathcal L_{j,m}(\theta)=\frac{1}{|\mathcal T_j|}\sum_{k\in\mathcal T_j}
\left[f_{\theta,m}(W_k,\ell_k)-\frac{F_k-\mu_{T,j}}{\sigma_{T,j}}\right]^2.
\]

Normalization keeps the optimization scale consistent across estimators within a fold. All eligible TRAIN queries appear once per epoch, including queries near the beginning of a discharge. Their windows use the available prefix rather than requiring a complete preceding history. Matching the query permutation and batch size makes an epoch represent the same supervised exposure for every neural arm in that stage.

AdamW uses initial learning rate 0.0003, cosine decay toward 1e-05, weight decay 0.0001, gradient clipping at 1.0 and common batch size 128. Appendix S1 specifies the remaining optimization and aggregation details. The endpoint criterion is evaluated in restored temperature units, so fold-specific target normalization does not silently redefine which physical prediction error is being selected. Pooled squared error gives a common training-duration decision; the selected endpoint is not chosen separately for a preferred family or a favourable outer partition.

Refitting on all development groups serves a different purpose from reporting an inner validation score. The inner folds estimate the effect of the candidate duration on unseen development groups. Once that duration is fixed, withholding those inner validation groups from the final fit would unnecessarily reduce its available development data. The final refits therefore relearn normalization and weights from the full development cohort. The later chronological cohort remains outside both operations.

### 3.5. BES/ECEI control models and fixed combinations

The direct temporal-information control uses the same TCN architecture with past BES/ECEI values removed before its input stem. Current sensor values, the complete elapsed-time clock, validity indicators, input-window length, parameter count and initialization are preserved. Its three final seeds use the same development cohort, query order, optimizer and common endpoint as the sensor-history TCN. This additional control is fitted after the original protocol completes and does not participate in selecting its common endpoint. Its results remain pending until separate qualification and paired evaluation pass.

This contrast asks whether past sensor values contribute information conditional on the same timing and availability metadata. The snapshot MLP provides a separate current-input neural reference; its comparison changes architecture as well as temporal availability. A TRAIN-mean predictor supplies a constant reference. LSTM and Mixer retain the shared sensor history and test alternative temporal representations.

Each final neural family uses the same 3 seeds. Its absolute-temperature outputs are averaged with equal weights. A separate fixed combination averages the TCN-family and Mixer-family means:

\[
\widehat T^{(m)}_{i,k}=\frac{1}{S}\sum_{s=1}^{S}\widehat T^{(m,s)}_{i,k},\qquad
\widehat T^{\mathrm{mix}}_{i,k}=\tfrac12\widehat T^{\mathrm{TCN}}_{i,k}+\tfrac12\widehat T^{\mathrm{Mixer}}_{i,k}.
\]

These are same-cohort seed ensembles. Models fitted to the earlier V1–V4 splits are not members. The fixed mixture and its concurrent constituent families are compared directly on paired rows. Appendix S1 specifies optimization and the complete aggregation diagram.

### 3.6. Metrics, pairing and group sensitivity

On common eligible rows \(\mathcal Q\),

\[
\operatorname{MSE}(M)=\frac{1}{|\mathcal Q|}\sum_{k\in\mathcal Q}(\widehat T^M_{i,k}-F_k)^2,\quad
\operatorname{RMSE}(M)=\sqrt{\operatorname{MSE}(M)},\quad
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A)}{\operatorname{MSE}(B)}-1\right]\%.
\]

Negative contrast indicates lower candidate MSE. The primary row-weighted metric is accompanied by group-equal MSE, MAE and bias. Paired resampling retains complete run groups and uses 20,000 draws for nominal 95% percentile intervals. Leave-one-group-out contrast ranges show whether one group changes the effect direction. Seed-level and elapsed-time readouts accompany the pooled comparison; elapsed-time bins do not select a switching rule.

**Interval colours:** negative throughout; positive throughout; includes zero.

For group \(g\), define its size \(n_g\) and mean squared error \(L_g(M)\). The two averaging conventions are

\[
L_{\mathrm{row}}(M)=\frac{\sum_g n_g L_g(M)}{\sum_g n_g},\qquad
L_{\mathrm{group}}(M)=\frac{1}{G}\sum_g L_g(M).
\]

The row-weighted metric describes an average scored timestamp and gives longer or more densely labelled groups greater influence. The group-equal metric instead gives each observed run group equal weight. Reporting both shows whether an apparent effect is concentrated in groups contributing many rows. Neither aggregation is silently substituted for the other after inspecting its direction.

For paired resampling, the same bootstrap group multiplicities are applied to both estimators. If group \(g\) is sampled \(b_g\) times, the row-weighted bootstrap error is

\[
L^*(M)=\frac{\sum_g b_g n_g L_g(M)}{\sum_g b_g n_g}.
\]

A contrast is recomputed as a ratio of these paired errors. Resampling individual rows would break the retained within-group dependence and suggest more independent information than the discharge archive supplies. The paired construction also keeps the comparison's support fixed, so a changed error cannot be attributed to one estimator being scored only on a more favourable subset.

The leave-one-group-out range answers a complementary sensitivity question. It removes each observed group once and recomputes the contrast. A stable sign across those removals is evidence that no single observed group alone determines the direction. It is not an additional confidence interval or a guarantee against an unobserved campaign shift. Together with group-equal error and seed-level results, it helps readers assess how representative a pooled score is of the archive being evaluated.

## 4. Common chronological assessment

### 4.1. Accuracy on the common later cohort

**Table 3.** Common chronological TEST accuracy. Neural entries average all prespecified seeds.

| Estimator | RMSE (eV) | MAE (eV) | Bias (eV) |
|---|---|---|---|
| TCN | 429.3 [376.3, 464.2] | 300.5 | -18.3 |
| LSTM | 421.2 [365.5, 458.5] | 290.5 | -26.5 |
| Mixer | 424.5 [379.9, 453.6] | 295.0 | -23.4 |
| Snapshot MLP | 433.1 [379.3, 468.5] | 303.5 | -13.3 |
| TCN, BES only | 396.0 [358.8, 426.9] | 259.9 | +12.4 |
| TCN, ECEI only | 469.7 [403.4, 544.2] | 346.0 | +21.9 |
| TCN + Mixer | 419.7 [371.8, 451.0] | 292.5 | -20.9 |
| Development mean | 447.5 [401.1, 498.8] | 374.2 | +110.8 |

**Table 4.** Paired primary contrasts.

| Candidate / reference | MSE change (%) |
|---|---|
| TCN / Snapshot MLP | -1.76% [-7.99, +6.00]; no |
| TCN / TCN, BES only | +17.53% [-2.21, +45.59]; no |
| TCN / TCN, ECEI only | -16.45% [-36.52, +9.61]; no |
| TCN / LSTM | +3.89% [-4.48, +13.89]; no |
| TCN / Mixer | +2.28% [-4.56, +7.18]; no |
| TCN + Mixer / TCN | -4.44% [-6.19, -1.48]; yes |
| TCN + Mixer / Mixer | -2.26% [-6.15, +0.69]; no |

These concurrent estimators share the evaluation support and fitting protocol. Earlier V1–V4 comparisons are retained together in Appendix S8 as development evidence.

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

### 4.3. Fixed fusion and past-CES GP references

The additional fixed TCN/LSTM half-average uses the already fitted family means and learns no combination weight. The GP reference uses a local Matérn kernel conditioned on up to sixteen eligible past CES reports, with likelihood selection among a fixed length/noise grid. It receives past processed CES at the stated delay; the neural estimators receive none. This comparison asks what performance is retained without the direct temperature input, separately from the matched neural-information controls.

**Table 7.** Paired contrasts for the fixed TCN/LSTM half-average.

| Reference | Mixture / reference MSE change (%) |
|---|---|
| TCN | -5.79% [-10.29, -2.06]; yes |
| LSTM | -2.12% [-6.59, +2.68]; no |
| TCN + Mixer | -1.42% [-6.38, +3.20]; no |
| BES-only TCN | +10.72% [-9.00, +38.53]; no |

**Table 8.** Past-CES GP references. Each delay uses its identical applicable rows.

| Delay (ms) | Rows | TCN RMSE (eV) | GP RMSE (eV) | TCN / GP MSE change (%) |
|---|---|---|---|---|
| 10 | 47623 | 429.2 | 282.1 | +131.48% [+64.14, +208.88]; yes |
| 650 | 38024 | 448.2 | 391.6 | +31.01% [-1.88, +96.35]; no |

Only GP receives past processed CES. Its pooled RMSE point estimates are smaller. The following outcome-selected illustrations describe individual traces, separately from the cohort-level ranking.

![TCN and past-CES GP](../../data/current/figures/gp_reference/gp_case_1.pdf)

**Figure 4.** Complete eligible trace for discharge 32748. TCN receives no current-shot CES. Its MSE change relative to the 10 ms delayed, past-CES GP is -14.78% on 244 paired rows. The lower panel shows the trailing 100 ms squared-error difference.

![TCN and past-CES GP](../../data/current/figures/gp_reference/gp_case_2.pdf)

**Figure 5.** Complete eligible trace for discharge 32378. TCN receives no current-shot CES. Its MSE change relative to the 10 ms delayed, past-CES GP is -12.48% on 221 paired rows. The lower panel shows the trailing 100 ms squared-error difference.

### 4.4. Evidence for the observed differences

The matched history/current-sensor contrast separates temporal availability from architecture. Its row-weighted MSE change is -8.93% [-17.44, +0.37], while the group-equal change is -7.70% [-14.12, -0.74]. The different interval conclusions show that the distribution of labelled rows across groups matters. This supports examining temporal contribution by operating condition rather than assigning one universal memory benefit.

In the exploratory initial 0--0.1 s cell, removing BES changes MSE by +40.30% [+11.62, +77.24]. In the latest chronological third, removing past sensor values changes MSE by +17.68% [+2.99, +38.45]. All condition cells, including unfavourable and empty cells, are retained in Appendix S7. These post-result readouts locate candidate operating dependencies; they do not establish a plasma mechanism.

The GP illustrations expose a separate estimator difference. GP conditions directly on past CES reports, so an isolated report excursion can affect its subsequent local mean and extrapolation. The sensor-only TCN has no such direct temperature-input path. Its smoother trace can reduce a delayed response to an isolated report, but it can also miss a real excursion. The figures do not determine which excursions are physical. The pooled GP comparison and the matched sensor controls therefore accompany the examples. NBI-only versus NBI-plus-BES and the matched Mirnov additions are the next controls for distinguishing beam-state association from additional sensor information.

## 5. Discussion

### 5.1. What the controls identify

The matched TCN contrast asks whether past BES/ECEI values provide predictive information beyond the current sensors and shared timing metadata. The separate TCN/snapshot-MLP comparison also changes the architecture and is interpreted as a system comparison. The two modality removals ask whether BES and ECEI contribute complementary information within the same TCN. TCN/LSTM/Mixer comparisons examine alternative temporal representations on a shared finite input window. The fixed mixture tests whether combining concurrent estimators improves on its own constituents, without learning weights from outer errors.

### 5.2. Physical interpretation and diagnostic use

A plausible interpretation is statistical observability of shared plasma evolution. Density-sensitive beam emission and electron emission can reflect confinement, heating response and edge transitions that co-vary with the CES temperature report [8,10,11]. TRAIN-wide normalization preserves cross-discharge level associations rather than removing them through per-discharge rescaling. Such information can support absolute-level prediction without turning detector voltage into a unique ion thermometer.

The chronological boundary tests transfer to later campaign conditions. Maintaining one fitted rule across those discharges is the intended use of the virtual diagnostic. An individual time trace or a partition-specific minimum error does not define that rule; model families, seeds and combination settings are fixed before the common evaluation.

### 5.3. Residual complementarity and the cost of fusion

A simple identity clarifies what fixed averaging can exploit. If two predictors have residuals \(e_A\) and \(e_B\) on the same rows, their half-average residual obeys

\[
\mathbb E\!\left[\left(\frac{e_A+e_B}{2}\right)^2\right]
=\frac{1}{4}\left(\mathbb E[e_A^2]+\mathbb E[e_B^2]+2\mathbb E[e_Ae_B]\right).
\]

A mixture can reduce error when the cross-residual term is sufficiently small relative to the constituent squared errors. Merely using different architecture names is not enough: two estimators can have strongly aligned level errors, and averaging them can preserve that shared error. Conversely, complementary residuals do not imply that a learned gate is needed. A fixed rule can use their complementarity without fitting another function that must transfer to later discharges.

This identity also explains why mixture-to-constituent comparisons must be direct and paired. An improvement against one constituent can coexist with a larger error than the other constituent. The primary evaluation therefore compares the fixed mixture with both family means. Choosing weights after seeing the outer error curve would answer a different, selected-performance question and is not part of the implemented rule.

For a virtual diagnostic, computational feasibility belongs beside that accuracy comparison. A family ensemble and a cross-family mixture require more model evaluations than a single fitted member. Their deployment decision should use the complete predictor's measured acquisition-to-output cost, not a latency borrowed from a historical single-model benchmark. The present separation of fitting, fixed aggregation and evaluation keeps this cost visible even before a complete live implementation is qualified.

### 5.4. Interpreting level error, shape error and operating time

A temperature trace can follow local changes while remaining displaced in absolute level. It can also match a discharge's average level while missing individual excursions. Aggregate squared error combines these behaviours. MAE, signed bias, per-group errors and elapsed-time cohorts help distinguish their practical implications without redefining the training target. A trace illustration is useful for showing these mechanisms, but cannot replace the complete paired cohort when judging a model.

Time since the initial retained sample is particularly important in the no-CES setting. Near the beginning, the available context is short and padding indicates that only a prefix exists. Later, the context reaches its bounded size and slides with the incoming sensors. An elapsed-time error difference can therefore reflect context availability, different discharge populations surviving to that time, or changing operating conditions. It is not automatically evidence that recursive temperature errors have accumulated: the present predictor does not feed its previous temperature output back into its input.

The input clock and the window length also describe different aspects of temporal information. A fixed number of retained samples can span a longer physical interval when the archive contains gaps. Supplying elapsed time exposes that change to the model, but does not make the history equivalent to a uniformly sampled sequence. This is one reason to define the operating interface from the actual archived rows rather than filling gaps with unobserved temperatures or pretending that every history covers the same duration.

### 5.5. From retrospective evidence to a usable diagnostic

The intended product of the common-cohort assessment is a fixed estimator with a stated input contract, target and operating population. It is not a rule that selects a different historically favourable model for each discharge. Its transformations must be available before the query, its normalization must remain independent of the evaluation discharge's future, and its temperature output must have a defined relation to the supervised CES report.

A later validation campaign would test whether those associations transfer beyond the archive used to develop them. A live implementation would additionally test signal delivery, synchronization, unavailable-channel behaviour and the complete latency of the chosen model or mixture. These are connected steps, but they measure different properties. Keeping their boundaries explicit allows a useful retrospective diagnostic result to stand on its own while identifying the measurements required for a subsequent deployment claim.

The framework also provides a concrete interpretation of an unresolved effect. If adding sensor history has no resolved benefit under the matched fit, the relevant follow-up is a change in context representation or evidence from another campaign, rather than an assertion that temporal information is absent from plasma dynamics. If a modality contrast changes sign later in the campaign, the relevant measurements concern signal availability, geometry and operating distribution. The comparison is thus informative even when it does not select a single architecture for every condition.

### 5.6. Limitations and scope

The archive has already informed earlier model development. A new fit/evaluation boundary improves isolation within this protocol but does not make this campaign an untouched external study. Model-selection optimism from historical evaluation reuse remains relevant [13]; another campaign excluded from all method decisions is needed for that claim. Run-group percentile intervals are conditional on the fitted predictors and available groups. They omit refitting/selection uncertainty and have no finite-group coverage guarantee [14]. Increasing resampling draws cannot supply additional independent groups.

The target contains C VI spectroscopic and fitting variability rather than an independent main-ion temperature reference. Channel identifiers and relative radial alignment do not supply individual calibrated sensor coordinates or a constant flux location relative to a moving pedestal. Accuracy where cleaned reports exist does not establish the error at genuinely unlabelled frames or a microscopic sensor-to-temperature mechanism.

The comparison matches neural capacity and update budgets, not algorithmic ceilings or wall-clock compute across different model families. The LSTM has bounded query-window context in this experiment. The source provides retained snapshots rather than the entire native-bandwidth signal stream. Causal replay and bounded context do not establish live acquisition-to-output latency or PCS deployment. Mirnov-conditioned predictive uncertainty, temperature feedback and rotation belong to separate questions.

## 6. Conclusions

The common chronological comparison separates available sensor information from the temporal representation used to estimate CES-reported ion temperature without current-discharge CES. The BES-only TCN has the smallest RMSE point estimate. History contribution remains unresolved by the pooled row-weighted interval, while group-equal and some conditional contrasts indicate error reduction. Fixed TCN/LSTM averaging reduces error relative to TCN, without establishing an improvement over LSTM or BES-only TCN.

The pooled GP references have smaller errors when past CES is supplied. Two selected traces with smaller TCN error motivate examining the distinction between direct temperature conditioning and sensor-based estimation. Their isolated excursions require additional physical evidence to distinguish report variability from real plasma changes. Matched NBI and Mirnov controls address the remaining questions of information beyond beam state and incremental magnetic-diagnostic value.

## Data availability

Underlying KSTAR measurements and prediction traces are subject to data-access permissions. Aggregate protocol information, model specifications, source hashes and verified reports accompany the research code. Manuscript tables are generated from those records without fitting or rescoring.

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
