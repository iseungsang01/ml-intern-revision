# Temporal and multimodal information for CES-free ion-temperature virtual sensing in KSTAR

**Methods revision; primary chronological experiments in progress.**

## Abstract

We study causal estimation of the CES-reported ion temperature at a KSTAR pedestal-top measurement channel when no CES value from the current discharge is supplied, including initialization. BES and ECEI provide the sensor input. A common chronological evaluation separates earlier development discharges from later evaluation discharges while preserving adjacent-shot run groups. Development-only group cross-validation fixes a shared training endpoint before all neural estimators are refitted on the full development cohort. Temporal convolutions, a single-layer LSTM, a time/channel Mixer and a snapshot MLP are trained from random initialization with matched parameter counts and identical query/update budgets. Matched TCN sensor removals test BES/ECEI complementarity, and a fixed TCN–Mixer mean tests model combination. All final estimators are compared on identical later-discharge rows. The protocol separates temporal information, modality contributions and training-route effects in a CES-free virtual diagnostic.

**Keywords:** KSTAR; ion temperature; virtual diagnostic; causal estimation; chronological generalization.

## 1. Introduction

Ion-temperature evolution is an essential part of edge-plasma characterization in the superconducting KSTAR tokamak [7,8]. Charge-exchange spectroscopy (CES) obtains temperature and rotation through spectral analysis with sufficient photon signal and instrument calibration [5,9]. A detector signal is therefore distinct from a processed temperature available to an estimator. Beam interruptions and unsuccessful fits can leave persistent gaps in the processed record.

We consider a virtual diagnostic that receives no current-discharge CES temperature. Previous discharges provide supervision; current and past BES/ECEI samples provide the inference input. The estimator must infer an absolute reported-temperature level as well as its evolution, without a measured temperature anchor or predicted-temperature feedback.

BES is sensitive to beam emission associated with density and density fluctuations [10]. ECEI measures electron-temperature-related emission and its spatial variation [11]. These diagnostics can carry information about shared plasma evolution, but neither is a direct calibrated measurement of ion temperature. The scientific question is whether their temporal histories and combination provide usable information for that target across discharges and campaign time.

RTCAKENN demonstrates diagnostic-tolerant kinetic-profile reconstruction [1], whereas NN-CES infers plasma parameters from measured spectra [5]. Here the input is a local set of other diagnostics and the output is one CES channel. We compare temporal convolutions [2], recurrent processing [3] and a time/channel MLP [6], together with snapshot and feature-based controls.

The evaluation is organized around one common chronological cohort. A shared data boundary, fresh initialization and matched neural budgets make the model and input comparisons interpretable. Earlier exploratory comparisons motivated this protocol and are reported separately in the supplement.

## 2. Measurements and estimation task

### 2.1. Target and sensor archive

The target \(F_k\) is the processed C VI CES temperature report at channel 18, major radius 2.198 m and midplane \(Z=0.0\) m. The acquisition record describes this as the pedestal-top measurement line. The archive covers the 2022 campaign, discharges 30801--32751. Throughout the paper, \(T_i\) denotes this spectroscopic report.

The input comprises 9 BES channels (105–107, 205–207, 305–307) and 4 ECEI channels (GT1103–GT1403). The acquisition description places the selected optical channels within 1–2 cm radially of the CES target. They are treated as detector signals rather than calibrated density, electron temperature or heat sources.

The source contains 641 discharge files and 247,207 rows. Removing the designated boundary bookkeeping rows leaves 245,925 sensor-grid rows. Sensor values are individual snapshots on the nominal 10 ms grid, not exposure-window averages or native-bandwidth waveforms. Instrument-held target repeats and reports above 3000 eV are excluded from supervision and scoring. Missing target values remain unlabelled. The primary cohort contains 225,793 finite cleaned reports, including early reports that require no preceding CES history.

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

### 3.3. Feature baselines and fixed combinations

Non-neural references comprise a TRAIN-mean predictor, snapshot histogram gradient boosting and history-summary boosting. The history-summary features are the current values, window means, standard deviations and current-minus-initial differences, computed from the same available sensor/clock window. Tree iterations and model settings are fixed rather than selected on outer errors.

Each final neural family uses the same 3 seeds. Its absolute-temperature outputs are averaged with equal weights. A separate fixed combination averages the TCN-family and Mixer-family means:

\[
\widehat T^{(m)}_{i,k}=\frac{1}{S}\sum_{s=1}^{S}\widehat T^{(m,s)}_{i,k},\qquad
\widehat T^{\mathrm{mix}}_{i,k}=\tfrac12\widehat T^{\mathrm{TCN}}_{i,k}+\tfrac12\widehat T^{\mathrm{Mixer}}_{i,k}.
\]

These are same-cohort seed ensembles. Models fitted to the earlier V1–V4 splits are not members. The fixed mixture and its concurrent constituent families are compared directly on paired rows. Supplement S1 specifies optimization and the complete aggregation diagram.

### 3.4. Metrics, pairing and group sensitivity

On common eligible rows \(\mathcal Q\),

\[
\operatorname{MSE}(M)=\frac{1}{|\mathcal Q|}\sum_{k\in\mathcal Q}(\widehat T^M_{i,k}-F_k)^2,\quad
\operatorname{RMSE}(M)=\sqrt{\operatorname{MSE}(M)},\quad
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A)}{\operatorname{MSE}(B)}-1\right]\%.
\]

Negative contrast indicates lower candidate MSE. The primary row-weighted metric is accompanied by group-equal MSE, MAE and bias. Paired resampling retains complete run groups and uses 20,000 draws for nominal 95% percentile intervals. Leave-one-group-out contrast ranges show whether one group changes the effect direction. Seed-level and elapsed-time readouts accompany the pooled comparison; elapsed-time bins do not select a switching rule.

**Interval colours:** negative throughout; positive throughout; includes zero.

## 4. Primary chronological results

Primary chronological results are pending completion of the fixed comparison. No earlier internal-validation score is substituted for this evaluation.

Earlier V1–V4 internal-validation results are retained together in supplement S3 as development evidence. Their checkpoint histories, row supports and initialization rules differ from the present experiment. They are not inserted into the primary chronological table or used to construct a cross-version error-reduction claim.

## 5. Discussion

### 5.1. What the controls identify

The temporal/snapshot comparison asks whether past sensor samples provide predictive information beyond the current detector state under matched neural capacity and update exposure. The two modality removals ask whether BES and ECEI contribute complementary information within the same TCN. TCN/LSTM/Mixer comparisons examine alternative temporal representations on a shared finite input window. The fixed mixture tests whether combining concurrent estimators improves on its own constituents, without learning weights from outer errors.

### 5.2. Physical interpretation and diagnostic use

A plausible interpretation is statistical observability of shared plasma evolution. Density-sensitive beam emission and electron emission can reflect confinement, heating response and edge transitions that co-vary with the CES temperature report [8,10,11]. TRAIN-wide normalization preserves cross-discharge level associations rather than removing them through per-discharge rescaling. Such information can support absolute-level prediction without turning detector voltage into a unique ion thermometer.

The chronological boundary tests transfer to later campaign conditions. Maintaining one fitted rule across those discharges is the intended use of the virtual diagnostic. An individual time trace or a partition-specific minimum error does not define that rule; model families, seeds and combination settings are fixed before the common evaluation.

### 5.3. Limitations and scope

The archive has already informed earlier model development. A new fit/evaluation boundary improves isolation within this protocol but does not make this campaign an untouched external study. Model-selection optimism from historical evaluation reuse remains relevant [13]; another campaign excluded from all method decisions is needed for that claim. Run-group percentile intervals are conditional on the fitted predictors and available groups. They omit refitting/selection uncertainty and have no finite-group coverage guarantee [14]. Increasing resampling draws cannot supply additional independent groups.

The target contains C VI spectroscopic and fitting variability rather than an independent main-ion temperature reference. Channel identifiers and relative radial alignment do not supply individual calibrated sensor coordinates or a constant flux location relative to a moving pedestal. Accuracy where cleaned reports exist does not establish the error at genuinely unlabelled frames or a microscopic sensor-to-temperature mechanism.

The comparison matches neural capacity and update budgets, not algorithmic ceilings or wall-clock compute across different model families. The LSTM has bounded query-window context in this experiment. The source provides retained snapshots rather than the entire native-bandwidth signal stream. Causal replay and bounded context do not establish live acquisition-to-output latency or PCS deployment. Mirnov-conditioned predictive uncertainty, temperature feedback and rotation belong to separate questions.

## 6. Conclusions

The study defines a CES-free ion-temperature virtual diagnostic with controlled temporal and modality comparisons, development-only endpoint selection and one common chronological evaluation cohort. Matched initialization, parameter counts and update exposure address ambiguities in historical system comparisons. Empirical estimator choice and the contribution of each input representation are determined by the completed common-cohort results.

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
