# THESIS_RESULTS — experiment log (KSTAR CES nowcasting)

> **This file is the log, not the record in use.** Every analysis of the current line is recorded
> here in the order it was run, with its design, numbers and verdict. A number in this file is
> reference material until it is in `PROJECT_KNOWLEDGE.md` section 4; the paper and the next
> experiment take their numbers from there, and their definitions from `PAPER_DESIGN.md`.
>
> The log starts at B.70 (2026-11-19), the batch that fixed one data definition (D1) for every
> number. The entries before it (the windowed model, the recurrent network as the main estimator,
> the physics-filter family, the review loops of 2026-11-13 to 15, the batches B.6 to B.69) were
> removed in the cleanup of 2026-11-21 and are in the git history (last commit before the cleanup:
> `e86adaf`). They are not grounds for a next step.

## Entries

### B.70 phase 1: one data definition (D1) for every number of the paper -- every statement holds on every eligible row; the mixture rule flags 16 % of the rows, not the fit failures alone (2026-11-19)

Registration `PREREGISTRATION_B70.md` with addendum 1 (written after the timing and check runs, before any readout: re-scoring path, second-stage refit, mixture details, intervals, and a shared-reference scorer bit-identical to every arm's own script on r2 f0). CPU, nothing trained except the registered refit of the B.64 second stage; 135 stored networks of the 15 folds of r2 to r4 re-scored with `CES_MAX_VAL_SAMPLES=0`; run by an AI agent under the author's supervision. The machine slept from 19:48 to 21:47 and five unfinished folds were re-scored from the start. Output `docs/paper/b70_d1.{md,json}`; checks (a)-(d) pass (`docs/paper/b70_checks.md`): every key bit-identical except the network's error (CPU vs CUDA, at most 1.70 eV), row counts equal an independent recount, all arms of a fold on identical rows, the refitted second stage equal to the stored predictions (0.0 eV).

D1 rows: 222,672 per re-partition over 635 discharges (four never scored: s31002, s31331, s32501, s32570); largest 1,477 rows from one discharge, median 293; the old 40,000-sample subset was 0.862-0.863 of them.

| statement | value | verdict | expectation |
|---|---|---|---|
| D1-1 two-stage estimator over causal GP, MSE skill | +0.177 [+0.156, +0.196] | holds | holds, within 0.01 of B.64 (met) |
| D1-2 two-stage estimator over two-stage twin | +0.097 [+0.078, +0.116] | holds | holds (met) |
| D1-3 network over twin | +0.052 [+0.029, +0.074] | holds | holds (met) |
| D1-4 network over causal GP | +0.094 [+0.071, +0.114] | holds | holds (met) |
| D1-5 median absolute error, two-stage estimator / hold | 0.908 [0.887, 0.931] | holds | holds (met) |
| D1-6 D1-1 and D1-2 without the rows the mixture flags | +0.207 [+0.153, +0.250]; +0.065 [+0.010, +0.107] | holds | holds (met); about 1,000-2,000 flagged rows below 3 keV (not met) |

Reported: MSE (eV^2) two-stage 30,595 [27,336, 34,060], network 33,680, twin 35,543, causal GP 37,166, hold 54,120, offline GP 32,672; every main-text number moves by at most 0.008 in skill and 0.9 eV in RMSE. B.64 T1-T6 and the six B.59 statements keep their verdicts. B.68 X2 (auxiliary target over the twin) becomes +0.035 [-0.000, +0.063] (was +0.035 [+0.001, +0.062]).

Mixture (residual of ln T_i against the median of the 11 centred rows, EM on each fold's training discharges): bad fraction 0.1888-0.2086, good sd 0.0731-0.0772, bad sd 0.812-0.843; 35,340 scored rows flagged on average (0.1587), of them 11,467 single isolated frames and 4,211 below 75 eV; 1,012 of the 1,197 values above 3 keV flagged when run before the cut. Without the flagged rows the network alone is +0.040 [-0.045, +0.106] over the causal GP and -0.015 [-0.110, +0.052] over the twin; the two-stage estimator over the network +0.174 [+0.145, +0.201].

Reading. One definition and every eligible row leave every number of the paper within 0.01 and every verdict unchanged except B.68 X2; the paper takes its numbers from this readout. The mixture's good component is narrow (about 7.5 % in T_i), so every row that differs from its neighbours is flagged, whether a failed fit or a fast change; it reads T_i only and cannot tell the two apart. It is therefore not adopted as the outlier rule: the 3 keV rule stays, and D1-6 is reported as a sensitivity. On the unflagged rows the first stage's two gaps contain zero: its gain lives in the rows that differ from their neighbours, while the two-stage estimator keeps both gaps there.

### B.71: when the CES updates stop -- no divergence, but the error accumulates; the network is ahead of the causal GP only up to 50 ms; the return takes 0.1 to 1 s (2026-11-20)

Registration `PREREGISTRATION_B71.md` with addendum 1 (C1-C16, written before any readout: float64 forwards because the stepped and the batched LSTM differ by up to 3.7e-4 eV in float32 against the registered 1e-4 eV; a bin is outside the training range when its lower edge exceeds the 99.9th percentile of any fold; filter inputs from the CSV as in the filter's own loader). CPU, frozen D1 networks and twins of the 15 folds of r2 to r4; cuts every 1 s in each block (5,298 kept), 1,099,107 F/R units and 1,280,739 G units; run by an AI agent under the author's supervision; rows 42 min. Checks pass on every fold (`docs/paper/b71_checks.md`): rebuilt inputs equal build_blocks, U equals the B.70 re-scoring within 6.6e-4 eV on every row, a cut after the block end leaves F, R, G equal to U, stepped equals batched within 8.6e-13 eV. The session lead recomputed the MSE table of the network, hold and the causal GP from the row files; it agrees.

| statement | value | verdict | expectation |
|---|---|---|---|
| S1 network F over twin F, MSE reduction %, (100, 300] and (300, 1000] ms | +5.5 [-0.3, +12.7]; +12.3 [+2.0, +20.6] | does not hold | holds |
| S2 network F over hold F, every bin up to 1,000 ms | +50.8, +37.2, +23.8, +17.1 above zero; (300, 1000] +5.4 [-10.1, +18.6] | does not hold | holds |
| S3 network R divergent in no bin | MSE over hold F 0.49 to 1.84 [1.43, 2.36]; no estimate outside 0-3 keV | holds | holds (weak) |
| S4 network F over network R, (300, 1000] | +23.2 [+7.2, +37.4] | holds | holds |
| S5 returned by (30, 100] ms after gaps of 0.1, 0.3, 1 s | MSE(G)/MSE(U) 1.05 [1.01, 1.12], 1.36 [1.19, 1.61], 1.74 [1.32, 2.18] | does not hold | holds |

Reported: MSE (10^3 eV^2) by time since the last value, bins (0,10], (10,50], (50,100], (100,300], (300,1000], (1000,3000] ms: network U 17.89, 25.35, 28.18, 30.90, 32.39, 27.52; network F 17.89, 33.78, 55.66, 97.56, 122.87, 148.78; network R 17.89, 29.95, 42.99, 78.46, 161.11, 230.02; twin F 20.66, 39.73, 58.43, 103.35, 140.84, 152.31; hold F 36.34, 53.75, 73.05, 117.65, 129.93, 124.68; causal GP F 22.23, 39.07, 52.58, 91.30, 97.92, 93.99; KF0 F 23.05, 39.19, 56.29, 97.23, 104.20, 100.05; KFX F 20.83, 34.60, 51.00, 90.74, 116.36, 433.90. Network F over causal GP F: +19.5 [+3.5, +36.8], +13.5 [+5.1, +21.5], -5.9 [-17.1, +2.5], -6.9 [-13.0, -1.8], -25.5 [-42.9, -10.2], -58.3 [-108.7, -28.8]. Mean signed error (eV) in the last three bins: F -60.7, -123.6, -175.1; R +36.3, +126.2, +199.9. Return: after 0.1 s by (100, 300] ms (1.02 [1.00, 1.05]); after 0.3 s and 1 s by (300, 1000] ms. Staleness of the T_i input on the training rows: median 10 ms, 99th percentile 130-170 ms, 99.9th 450-540 ms, maximum 660-970 ms; (1000, 3000] is outside the training range in all 15 folds. KFX F has 0.0057 of its estimates outside 0-3 keV in the last bin.

Reading. Nothing diverges: fed its own estimate for 3 s the network stays in the physical range and below twice the MSE of hold. The error accumulates with a sign: low when told the true age, high when fed its own estimate. Beyond 50 ms without a CES value the network is not separated from the causal GP, and from 100 ms on the causal GP has the lower MSE: the estimator bridges gaps of the scale it was trained on (beam interruptions), and is not a replacement of CES over long outages; the paper says so. After the values return the network is back at the update level within 0.1 to 1 s, longer after longer gaps. Limits: no long outage in training; T_i only; one initialisation per fold; the two-stage estimator is not included. The measurement that would change this: an estimator trained with the CES history masked over random lengths (GPU).

### B.70 phase 2: the other cited readouts on D1 -- verdicts unchanged except B.66 R2 and B.65 I1, I3 (2026-11-20)

Registration `PREREGISTRATION_B70.md`, addendum 2 (C1-C10, written before any phase-2 readout: each batch's own readout code is run with its inputs redirected to the D1 rows; every pooled set becomes r2 to r4; checks that compared recorded old numbers compare D1 references; rows after an absent frame by the B.54 definition everywhere; the replay statements are read as pooled intervals). CPU, 3.3 h, run by an AI agent under the author's supervision; filters refitted per fold on the training discharges with held repeats removed (parameters in `data/.b70/kf_params_r{r}_f{k}.json`, used by B.71). Output `docs/paper/b70_d1_phase2.{md,json}`; checks in `docs/paper/b70_checks.md` (Phase 2) pass. The session lead recomputed the three delay-replay values from the row files (221,442 fixed rows): +0.111, +0.114, +0.087, equal.

| statement | old (treatment) | D1 | verdict |
|---|---|---|---|
| B.66 R2 increment over the twin in discharges with frequent bursts | +0.025 [-0.009, +0.052] (r2-r9) | +0.033 [+0.008, +0.061] | did not hold -> holds |
| B.65 I1 inclusive-trained network over causal GP, MSE | +0.109 [+0.070, +0.146] (scored on inclusive rows) | -0.092 [-0.168, -0.044] (scored on cut rows) | held -> does not hold |
| B.65 I3 the same, Huber | +0.037 [+0.003, +0.070] | -0.151 [-0.200, -0.106] | held -> does not hold |

Unchanged verdicts, D1 values: delay L = 1, 2 over the causal GP +0.111 [+0.090, +0.131], +0.114 [+0.094, +0.134]; L = 2 over the twin +0.087 [+0.066, +0.108]; one value per 50 ms over the causal GP +0.112 [+0.096, +0.129], over the twin +0.089 [+0.069, +0.109]; KFX over KF0 +0.049 [+0.040, +0.059], network over KFX +0.042 [+0.022, +0.060], KFX over the twin +0.011 [-0.006, +0.029]; all fast channels one frame old, over the twin -0.027 [-0.047, -0.010]; only BES one frame old +0.002 [-0.018, +0.023], only ECEI +0.031 [+0.010, +0.049], only Mirnov +0.052 [+0.029, +0.074]; rows passing the value rule +0.098 [+0.066, +0.126], flagged rows +0.015 [-0.010, +0.038]; thirds of T_i level over the twin +0.015 [-0.003, +0.035], +0.040 [+0.008, +0.072], +0.097 [+0.041, +0.140]; the 64 discharges with the largest reduction hold 0.7356 of it, and without them the network is +0.035 [+0.007, +0.057] over the causal GP and +0.026 [-0.006, +0.051] over the twin; the inclusive-trained network against the cut-trained one on the cut rows -0.205 [-0.280, -0.148].

Reading. The readouts the main text uses keep their verdicts on D1. B.66 R2 moves with the number of re-partitions and rows. B.65 changes because the population it is scored on changes: a network trained with the values above 3 keV kept is worse than the causal GP on the rows at or below 3 keV, so keeping those values in training damages the estimate elsewhere, which is the ground for applying the cut in training as well. Not re-read (training needed): the four splits, the time split, the cap-30 networks, B.53; they stay in the supplement with their treatment named.

### B.72: the D1 result under other validation conventions -- verdicts unchanged under four other inference methods; the fold-corrected interval is up to 1.63 times as wide (2026-11-20)

Registration `PREREGISTRATION_B72.md` with addendum 1. CPU re-read of the stored D1 estimates (968 s), run by an AI agent under the author's supervision; `arch` 9.0.0 for the model confidence set. Output `docs/paper/b72_methods.{md,json}`; its checks pass (the two-level bootstrap of B.70 reproduced draw for draw). The session lead recomputed the corrected t interval of the network over its twin from the fifteen fold skills and the R2 of hold and of the two-stage estimator from the MSEs; they agree.

| statement | value | verdict | expectation |
|---|---|---|---|
| V1 D1-1 to D1-4 keep their verdict under the discharge bootstrap, the cluster-robust paired t, the corrected resampled t over 15 folds and Wilcoxon | all keep it | holds | holds; uncertain for D1-3 under two of them |
| V2 the 95 % model confidence set of the causal estimators | the two-stage estimator alone | holds | holds |
| V3 Holm over the seven D1 statements | largest adjusted p 0.0246 | holds | holds |
| V4 median per-discharge MSE reduction of the two-stage estimator | +0.150 [+0.130, +0.170] over the causal GP, +0.072 [+0.058, +0.088] over its twin | holds | holds; weak over the twin |
| V5 no alternative interval more than 1.25 times as wide | corrected t: 1.46 (network over twin), 1.63 (network over causal GP), 1.20 and 1.07 for the two-stage statements | does not hold | uncertain for the corrected t |

Reported: R2 hold 0.6284, causal GP 0.7448, twin 0.7560, network 0.7688, two-stage twin 0.7674, two-stage estimator 0.7899, offline GP 0.7757, KFX 0.7585. Corrected t intervals: network over twin +0.053 [+0.020, +0.086], network over causal GP +0.094 [+0.059, +0.129], two-stage over causal GP +0.177 [+0.153, +0.201], over its twin +0.098 [+0.077, +0.118]. Share of discharges with the lower MSE: two-stage against its twin 0.719 [0.683, 0.754], network against twin 0.658 [0.620, 0.696].

Reading. Inside the random partition and the same-frame target, the inference method does not change a verdict. By the registered rule the network statements take the corrected t interval (PAPER_DESIGN.md 7). The batch does not vary the target or the validation design; four critiques of the same day show those to be the larger questions (next entry), and B.73 addresses them.

### Four critiques in the role of researchers, with why-chains (2026-11-20)

At the author's request four reviewers (a PPCF referee, a pedestal and control physicist, a statistician, a CXRS diagnostician) read the records, the code and the data without the session lead's conclusions or the earlier gradings, and wrote `docs/paper/review_loop/critique_20261120_{referee,pedestal,stats,cxrs}.md`, each with read-only checks. Their numbers are unregistered and after the fact. The session lead reproduced one with own code: scored against the next frame, the MSE reduction of the two-stage estimator over its twin keeps 0.24 [0.12, 0.37] of its same-frame size, the network's 0.27 [-0.08, 0.46], while the gain of the history-only second stage keeps 0.92 [0.79, 1.04] (205,337 rows per re-partition with regular neighbours).

Roots named by the reviewers: (1) the scored quantity is the reported value of the frame, not the level of the temperature; with the correction about halved the increment against the following level is about +0.06; (2) discharges are treated as exchangeable: the increment sits in shot clusters before shot 32000 and on the chronological split the network's increment over its twin is +0.005 [-0.019, +0.028] (the eight outer runs of B.69, read by the reviewer before that batch was finished; its registered statements were not computed), while boosted trees keep +0.02 to +0.04; (3) a causal GP with boosted trees on 18 scalars has the MSE of the two-stage estimator; (4) what the fast channels co-vary with is not attributed: the reported width follows the beam-emission light of its own exposure (log slope 1.28 [1.15, 1.44]) and the rotation from the same fit does not (0.018 [-0.016, +0.050]); where the BES sample falls the gain lasts (+0.114 [+0.074, +0.152], 6 % of frames), where it rises it does not (-0.013 [-0.049, +0.019], 29 %); (5) values are written for frames exposed without beam emission (13 of 15 in the raw streams), and the newest value the offline analysis could deliver is 0.65 s old at the median; (6) strata defined by the scored value (the reading of B.70 D1-6) support no statement. Accepted by the reviewers: the main table reproduces; no leakage in either stage; adjacent shots in training are worth 1 to 2 % of the squared error; the gain of the history-only estimators lasts into the following frames. Registered repetitions: B.73 (targets and validation designs, estimators without a network; addendum 1 with input-defined strata) and B.74 (bursts inside the exposure, raw streams).

### B.74: inside the exposure of a frame whose reported width departs -- a burst of beam-emission light; the following level and the rotation do not move (2026-11-20)

Registration `PREREGISTRATION_B74.md` with addendum 1 (written before any readout). CPU, the raw 500 kHz BES streams of the twelve discharges that have them (31921, the discovery discharge of B.31, reported apart; eleven in the statements), B.31's burst detector unchanged; no estimator; run by an AI agent under the author's supervision. Output `docs/paper/b74_exposure.{md,json}`; both checks pass (burst counts equal B.31's; the BES sample of a row equals the raw sample at the stamp). The session lead recomputed the medians of J2 and J3 and the burst counts with own code: 212 class-B rows with a ratio, median 1.105; 4,210 class-Q rows, 1.006; following-level ratio 0.994 and 1.004. Intervals resample the eleven discharges and are coarse.

Classes of a row for the window from 2 ms before to 8 ms after the stamp: B = a burst onset inside; Q = none inside and none in the 30 ms before. Ratio = value / median of the ten preceding rows.

| statement | value | verdict | expectation |
|---|---|---|---|
| J1 share of rows without a usable T_i, B minus Q | +0.101 [+0.017, +0.192] (0.144 against 0.044) | holds | holds |
| J2 median T_i ratio, B minus Q | +0.099 [+0.021, +0.187] (1.105 [1.030, 1.188] against 1.006 [1.001, 1.014]) | holds | uncertain |
| J3 median following-level ratio, B minus Q, not above zero | -0.014 [-0.096, +0.041] (0.990 [0.909, 1.042] against 1.004 [0.998, 1.007]) | holds | holds if J2 holds |
| J4 median fresh V_rot ratio, B minus Q, inside +-0.03 | +0.006 [-0.025, +0.025] (1.008 [0.963, 1.026] against 1.001 [0.989, 1.014]) | holds | holds |
| J5 the 5 ms window with the largest rank correlation starts between -2 and +5 ms | starts at -4 ms (0.451 [0.394, 0.504]; 0.361 [0.312, 0.411] at -10 ms, 0.287 [0.185, 0.372] at +10 ms) | does not hold | holds |
| J6 share of class B among upward one-frame departures over its share among all rows | 9.48 [4.65, 18.68] (0.419 [0.224, 0.654] against 0.044 [0.025, 0.067]) | holds | uncertain |

Reported: rows B 291, Q 4706. In burst frames the T_i ratio is above 1.35 in 0.259 [0.126, 0.372] of rows (Q: 0.042) and below 0.74 in 0.179 [0.080, 0.289] (Q: 0.045); the frame right after a burst reads 0.930 [0.802, 1.028]. Downward one-frame departures: share ratio 1.96 [0.63, 4.25]. The Mirnov RMS ratio (0.960) and the ECEI step across the burst onset (+0.002) equal those of class Q.

Reading. In these discharges a one-frame rise of the reported width goes with a burst of beam-emission light inside the exposure of that frame (13 of 31 upward departures); the level of the following frames and the rotation from the same fit do not move, and the value of a burst frame is scattered both ways or absent. This says in which frames the width departs, not whether the ions are hotter in that frame: no spectrum, fit amplitude or fit error exists here. J5 fails by location only: the light that goes with the value lies between 4 ms before the stamp and the stamp, so the BES sample "of the present frame" is taken after most of the frame's light, and the text does not say that the estimate precedes the measurement. Limits: eleven discharges of one campaign; bursts defined on the beam emission only; fresh rotation values in eight discharges.

### B.73: what the fast channels add, by target and by validation design, without a network -- an increment for the following level under random and cluster-blocked folds, not established forward in time; no network needed (2026-11-20)

Registration `PREREGISTRATION_B73.md`, addendum 1 (session lead, before any readout: strata defined on inputs, the rotation witness, rows without beam emission, Q11-Q13) and addendum 2 (the agent's implementation choices; its text first overwrote addendum 1 on disk and was moved by the session lead, addendum 1 restored from git). CPU, about 2 h, run by an AI agent under the author's supervision; boosted regressions with default settings, filters refitted per target; no network trained or run. Output `docs/paper/b73_targets.{md,json}`; checks `docs/paper/b73_checks.md` pass (the leakage check failed twice on bit-identity, not on causality: running sums crossing file boundaries, then non-deterministic rounding of a standard deviation; both fixed and every tree refitted before any readout). Session lead: every increment of the design table recomputed from the stored per-unit estimates with own aggregation (equal to four decimals); the L5 target recomputed from the CSV files on 531 rows (equal); T0[L5] of one unit refitted (skill over the causal GP +0.168 against +0.174, the fit rows differ by the agent's complete-input rule).

Targets: F = the reported value of the frame; L5 = the median of the measured values among the next five rows (at least three). Designs: V1 random discharge folds (r2-r4); V2 whole shot clusters held out (86 clusters, three assignments); V3 rolling origin (fifths by shot order, each of the later four fitted on earlier fifths only); V4 chronological (fit up to shot 31991, score from 32312, 95 discharges). T0 = causal GP plus boosted regression on ten history scalars; TX = with eight fast scalars; TE = with the four ECEI scalars; K0, KX the filters; each fitted to the target it is scored on. Intervals: shot clusters resampled.

| design | F: TX over T0 (KX over K0) | L5: TX over T0 (KX over K0) |
|---|---|---|
| V1 | +0.087 [+0.059, +0.122] (+0.050 [+0.032, +0.070]) | +0.075 [+0.039, +0.106] (+0.055 [+0.035, +0.080]) |
| V2 | +0.072 [+0.048, +0.102] (+0.048 [+0.031, +0.068]) | +0.057 [+0.034, +0.079] (+0.054 [+0.035, +0.078]) |
| V3 | +0.045 [+0.023, +0.072] (+0.041 [+0.023, +0.060]) | +0.031 [-0.006, +0.060] (+0.042 [+0.021, +0.067]) |
| V4 | +0.019 [+0.001, +0.036] (+0.027 [+0.006, +0.050]) | +0.084 [+0.048, +0.123] (-0.007 [-0.038, +0.010]) |

| statement | value | verdict | expectation |
|---|---|---|---|
| Q1 as built, two-stage: MSE reduction against L5 below half of that against F | ratio +0.116 [-0.267, +0.403] | holds | holds |
| Q2 V1, L5 | +0.075 [+0.039, +0.106] | holds | holds |
| Q3 V2, L5 | +0.057 [+0.034, +0.079] | holds | holds |
| Q4 V3, L5 | +0.031 [-0.006, +0.060] | does not hold | uncertain |
| Q5 V4, L5 | +0.084 [+0.048, +0.123] | holds | uncertain |
| Q6 V1, L5, ECEI only over T0 | +0.032 [+0.022, +0.043] | holds | uncertain |
| Q7 V1, L5, TX over the gain-fitted two-stage estimator | +0.065 [+0.031, +0.095] | holds (above zero) | holds |
| Q8 V4, L5, T0 over the causal GP | +0.254 [+0.214, +0.307] | holds | holds |
| Q9 increment against F exceeds that against L5 (V1; V4) | +0.025 [-0.012, +0.064]; -0.065 [-0.115, -0.017] | neither holds | holds; uncertain |
| Q10 V4, AUC of the usability classifier with the fast scalars minus without | +0.023 [+0.012, +0.036] | holds | holds |
| Q11 rows with the BES sample above 1.03 of its recent level: above zero against F and not against L5 | F +0.099 [+0.068, +0.133]; L5 +0.065 [+0.027, +0.098] | does not hold | holds |
| Q12 rows with the BES sample below 0.9: L5 above zero | +0.183 [+0.124, +0.254] | holds | holds |
| Q13 log-log slope on the BES ratio: T_i above 0.5, fresh V_rot within +-0.1 | +1.285 [+1.147, +1.422]; +0.024 [-0.009, +0.058] | holds | holds |

Reported: as built against L5, two-stage over its twin +0.013 [-0.025, +0.045], network over twin +0.016 [-0.036, +0.054]; with the gain fitted (lambda 0.864 for F, 0.529 for L5; network 0.695 and 0.536) +0.062 [+0.046, +0.077]. RMSE against L5 (eV), V1: hold 194.7, causal GP 145.6, T0 132.9, TX 127.8, two-stage as built 135.6, gain-fitted 132.2; V4: hold 248.7, causal GP 166.6, T0 143.9, TX 137.7, K0 139.1, KX 139.7. T0 over the causal GP against L5: +0.166 (V1), +0.150 (V2), +0.134 (V3), +0.254 (V4). TX over the two-stage estimator as built against F +0.001 [-0.013, +0.020]. BES only over T0, V1, L5 +0.065 [+0.035, +0.093]; ECEI only, V4, L5 +0.058 [+0.030, +0.082]. Filter gains fitted to F: b_c 0.501, b_g 0.454; to L5: 0.525, 0.182. Usability classifier: AUC 0.9285 to 0.9622 under V1 (+0.034 [+0.026, +0.043]), 0.9242 to 0.9477 under V4. In the class above 1.03 the two-stage estimator as built has -0.064 [-0.133, -0.006] against L5. Rows of discharges without any absent frame (0.048 of rows): TX over T0 against F +0.016 [-0.021, +0.055]. Under V4 the five discharges with the largest reduction hold 0.45 of the L5 reduction of TX over T0.

Reading. (1) Estimators trained on the reported value of the frame carry no fast-channel gain into the level of the following frames; with the size of the correction fitted to that target the gain is +0.06. (2) Fitted to the level, the fast channels add +0.075 under random folds and +0.057 with whole shot clusters held out, and the increment against the frame is not established as larger. (3) Forward in time it is not established: under rolling origin the trees' interval contains zero while the filter pair's does not, and on the last block the trees and the filters disagree (+0.084 against -0.007; the best history-only RMSE there is the filter's). (4) What the history-only learned estimator adds over the causal GP holds under every design (+0.13 to +0.25 against the level). (5) No recurrent network is needed: the trees equal the two-stage estimator against the frame and are ahead of its gain-fitted form against the level. (6) ECEI alone, which uses neither the beam nor the spectrometer, gives part of the level increment. By the rules registered beforehand the paper names two targets, prints the whole design table, takes the estimator without a network, and states the increment forward in time as not established. Limits: no untouched data; the level target is the same automatic analysis; V4 has 19 clusters; a network trained on the level was not run (GPU).

### B.75: the estimate when the CES history is as old as it really is -- with a 0.65 s old history the fast channels reduce the MSE by 19 to 34 % under all four validation designs (2026-11-20)

Registration `PREREGISTRATION_B75.md` with addendum 1 (implementation choices, written before any readout). CPU, the network-free estimators of B.73 refitted per availability rule of the CES history; run by an AI agent under the author's supervision. Output `docs/paper/b75_availability.{md,json}`, checks `docs/paper/b75_checks.md` (five checks pass: the causal GP under D10 equals the cached one bit for bit; T0 and TX8 under D10 reproduce B.73's stored estimates with deviation 0.0 eV; 400 rows unchanged bit for bit when every value later than their visibility limit is removed or raised; the ages under the schedule rule reproduce the reviewer's C12; the units are B.73's). 1,566 fits.

Rules: D10 (every earlier frame visible, the condition of all earlier batches), D50 to D1000 (values at least d old), S (values before the most recent beam-off frame; zero analysis time assumed). Target L5 (the following level). T0 = causal GP on the visible values plus boosted trees on ten history scalars; TX = T0 plus eight fast scalars and six anchor scalars (fast level at the newest visible value, its change since, log ratio of raw levels); O = the frame's own reading. Fixed-delay rules fitted and scored on the rows complete under all six (160,343 rows, 562 discharges); S on 147,837 rows. Intervals: shot clusters resampled.

Increment TX over T0, target L5:

| design | D10 | D650 | S |
|---|---|---|---|
| V1 random | +0.103 [+0.070, +0.141] | +0.336 [+0.285, +0.380] | +0.327 [+0.262, +0.388] |
| V2 cluster-blocked | +0.058 [+0.019, +0.088] | +0.282 [+0.215, +0.343] | +0.293 [+0.216, +0.364] |
| V3 rolling origin | +0.028 [-0.011, +0.067] | +0.190 [+0.033, +0.292] | +0.231 [+0.146, +0.323] |
| V4 fit to 31991 | +0.089 [+0.032, +0.136] | +0.237 [+0.047, +0.415] | +0.028 [-0.166, +0.172] |
| V4 fit to 32310 | +0.079 [+0.058, +0.113] | +0.216 [+0.075, +0.360] | -0.254 [-0.541, +0.039] |

| statement | value | verdict | expectation |
|---|---|---|---|
| R1 V1: MSE(T0 under D650) / MSE(T0 under D10) above 1.5 | 2.958 [2.491, 3.484] | holds | holds (2 to 6) |
| R2 V1, D650: increment above zero | +0.336 [+0.285, +0.380] | holds | holds (+0.05 to +0.25); point above the range |
| R3 V1: increment under D650 exceeds that under D10 | +0.233 [+0.180, +0.281] | holds | uncertain, leaning to holds |
| R4 V2, D650 | +0.282 [+0.215, +0.343] | holds | holds |
| R5 V3, D650 | +0.190 [+0.033, +0.292] | holds | uncertain |
| R6 V4 (fit to 31991), D650 | +0.237 [+0.047, +0.415] | holds | uncertain |
| R7 V1, S | +0.327 [+0.262, +0.388] | holds | holds |
| R8 V4 (fit to 31991), S | +0.028 [-0.166, +0.172] | does not hold | uncertain |
| R9 V1, D650: TE over T0 above zero | +0.229 [+0.162, +0.291] | holds | uncertain (+0.02 to +0.10); point above the range |
| R10 V1 and V4, D650: T0 over G above zero under each | V1 +0.336 [+0.209, +0.420]; V4 +0.012 [-0.279, +0.164] | does not hold | holds |
| R11 V1 and V4, D10: MSE of TX below that of O | V1 +0.538 [+0.484, +0.585]; V4 +0.682 [+0.635, +0.741] | holds | holds (+0.3 to +0.6) |
| R12 V1, S: MSE of TX below that of O | -0.003 [-0.214, +0.163] | does not hold | does not hold |
| R13 D10, fifths 2 and 3: increment of V3 minus that of the size-matched control below zero | -0.036 [-0.069, +0.001] | does not hold | uncertain |

RMSE (eV), V1, target L5, by rule (hold of the newest visible value / causal GP / T0 / TX; O 183.3 on the common set, 178.2 on the S set): D10 193.5 / 144.1 / 131.5 / 124.5; D100 243.3 / 190.1 / 165.8 / 144.7; D300 293.8 / 240.7 / 200.8 / 162.5; D650 325.9 / 277.6 / 226.2 / 184.3; D1000 345.9 / 303.2 / 242.1 / 193.1; S 274.7 / 226.3 / 217.6 / 178.5.

Reported: BES half alone under V1, D650 +0.246 [+0.200, +0.292]; under V4 (fit to 31991), D650, ECEI half +0.177 [+0.084, +0.304], BES half -0.014 [-0.257, +0.203]. Without the anchor scalars (TX8): V1, D650 +0.168 [+0.128, +0.203]; V4, D650 -0.050 [-0.544, +0.314]. Recovered share of the staleness loss: V1 D650 0.508 [0.442, 0.569], S 0.509 [0.421, 0.591]; V3 D650 0.277 [0.051, 0.415]; V4 D650 0.487 [0.101, 0.817]. The D10 fit applied to D650 inputs without refit: RMSE T0 270.3, TX 259.7 (refitted 226.2, 184.3; refitted TX over applied +0.496 [+0.392, +0.573]). Rolling origin by fifth, D650: +0.266, -0.212 [-0.527, +0.157], +0.336, +0.254. TX against the frame's own reading under S: V2 -0.110 [-0.340, +0.072], V3 -0.183 [-0.476, +0.073], V4 +0.457 [+0.150, +0.601]. Computation per row: median 1.95 ms, 99th percentile 4.59 ms (one thread, shared machine).

Session lead's checks (`docs/paper/b75_lead_checks.md`, code written independently): the table's increments and R9, R11, R12 recomputed from the stored estimates agree; the D650 inputs of all D1 rows (visible values, age, history scalars, causal GP, anchor row) recomputed bit for bit, the fast inputs up to rounding (largest difference 5e-7 standard units), and that rounding alone moves the V4 (fit to 31991), D650 increment from +0.237 to +0.217. Unregistered controls without intervals: fast inputs permuted over rows and refitted +0.013; fast scalars taken at the anchor row instead of the present row -0.128 (present ones on the same rows +0.205); the time since the last beam interruption alone adds +0.023 to T0, and with it in both estimators the V1 (r2), D650 increment is +0.335 (without +0.336); on rows more than 100 ms after an interruption +0.320.

Reading. With the previous frame visible the fast channels add little and nothing established forward in time (B.73). With a history 0.65 s old they reduce the MSE of the level estimate by 19 to 34 % under every design, half of what staleness costs under the random design; the gain comes from the change of the fast level since the newest visible value and holds for ECEI alone. Under the beam-modulation schedule it holds under the random, cluster-blocked and rolling-origin designs and is not established on the last block (50 discharges). An estimator fitted with a fresh history does not carry over to a stale one; this is the condition B.71 measured. By the rule registered beforehand (R4 and R5 hold) the word nowcasting may stay in title and abstract; the decision is the author's. Limits: exploratory on used data, one campaign, the history values are the offline product, zero analysis time under S, one estimator per rule.
### Prior work on missing T_i and a novelty critique (2026-11-20, unregistered)

The author asked whether work that fills in missing charge-exchange values really does not exist, and judged that at the present level the work has nothing that prior work lacks. Two records: `docs/paper/prior_work_missing_ti.md` (the session lead's search; RTCAKENN read in full text) and `docs/paper/review_loop/critique_20261120_novelty.md` (a referee-role agent, with its search log and three unregistered checks N1 to N3).

- Estimating T_i without the charge-exchange measurement exists (RTCAKENN on DIII-D by input dropout, no time history, no accuracy given for the case without CER, edge target extrapolated from T_e; an EAST preprint). Not found: a causal estimate in time of one chord against hold or a GP with intervals, anything for KSTAR CES, and the error as a function of the age of the newest value.
- The critique's verdicts on the findings that existed before B.75: the history-only learned estimator over the causal GP follows from known results and rests on a weak reference (a four-coefficient linear blend gives +0.086 [+0.072, +0.101], T0 +0.168 [+0.148, +0.187]; under V4 the five-parameter filter has RMSE 139.1 against 143.9 eV); the burst finding is the known ELM disturbance of edge CXRS; the protocol exists component by component; the decomposition of the cross-diagnostic gain by target is the one item not found in the fusion literature. For PPCF: nothing; after a second demonstration on MAST, a methods paper.
- The author's direction of the same day: a paper proposes a possibility and shows that it works; every candidate is to be tried (A: B.77, B: B.75 and B.76, D: B.78; C needs a GPU for the network form).

### B.77: the frame's own reading corrected and flagged with the fast samples of the same frame -- the fast samples add +0.048 under the random design and nothing established under the other three (candidate A, 2026-11-20)

Registration `PREREGISTRATION_B77.md` with addendum 1 (written before any fit). CPU; run by an AI agent under the author's supervision. Output `docs/paper/b77_correct.{md,json}`, checks `docs/paper/b77_checks.md`, the session lead's checks `docs/paper/b77_lead_checks.md` (statement values recomputed from the stored estimates; C0 refitted with own code bit for bit in two units). Rows: 209,432 (606 discharges, 85 clusters), rule D10, target L5. O = the reported value of frame t; C0 = causal GP plus boosted trees on ten history scalars and four scalars of the frame's value; CX = C0 plus fourteen fast scalars.

RMSE (eV) O / MED3 / T0 / TX / C0 / CX: V1 183.4 / 145.1 / 129.9 / 124.2 / 120.0 / 117.1; V2 183.4 / 145.1 / 131.4 / 127.6 / 121.1 / 120.2; V3 203.3 / 158.6 / 146.1 / 143.9 / 134.5 / 135.1; V4 (fit to 31991) 234.7 / 155.7 / 133.9 / 128.2 / 120.7 / 120.1; V4 (fit to 32310) 234.7 / 155.7 / 126.6 / 123.6 / 117.1 / 114.5.

| statement | value | verdict | expectation |
|---|---|---|---|
| A1 V1: C0 below O | +0.572 [+0.518, +0.621] | holds | holds (+0.5 to +0.7) |
| A2 V1: C0 below T0 | +0.147 [+0.132, +0.164] | holds | holds (+0.05 to +0.30) |
| A3 V1: CX over C0 above zero | +0.048 [+0.023, +0.072] | holds | holds (+0.03 to +0.15) |
| A4 V2: CX over C0 | +0.013 [-0.012, +0.037] | does not hold | holds |
| A5 V3: CX over C0 | -0.009 [-0.049, +0.023] | does not hold | uncertain |
| A6 V4 (fit to 31991): CX over C0 | +0.010 [-0.009, +0.032] | does not hold | uncertain |
| A7 V1: CX over C0 exceeds TX over T0 | -0.038 [-0.054, -0.018] | does not hold | uncertain, leaning to holds |
| A8 V1 and V4: AUC of FHX minus FH above zero under each | V1 +0.005 [+0.003, +0.008]; V4 -0.000 [-0.007, +0.007] | does not hold | holds |
| A9 V1, 10 % screened: MSE of O kept by FHX over kept by FH below 1 | 0.989 [0.975, 1.002] | does not hold | uncertain |
| A10 V1: CE over C0 above zero | +0.014 [+0.003, +0.025] | holds | uncertain |
| A11 V1, placebo | -0.004 [-0.008, +0.000] | holds | holds |

Reported: V4 (fit to 32310) CX over C0 +0.043 [+0.033, +0.062]; by BES class, below 0.9 of the recent level +0.100 [+0.047, +0.164], 0.97 to 1.03 +0.024 [-0.004, +0.047]; areas under the curve PH / PHX / FH / FHX: V1 0.8707 / 0.8864 / 0.9171 / 0.9223, V4 0.7685 / 0.7693 / 0.8763 / 0.8759; PHX minus PH: V1 +0.016 [+0.012, +0.021], V4 +0.001 [-0.009, +0.015]; screening under V1, MSE of O 33,642 eV^2 unscreened and with 10 % dropped FHX 14,513, FH 14,680, PHX 23,753, PH 24,816; fast scalars of the row before: +0.035 [+0.014, +0.055].

Reading. A value corrected from the frame's reading and the history is far closer to the following level than the reading as it is, which is expected of any smoother. What the fast samples add to that correction holds under the random design only; under the cluster-blocked, rolling-origin and chronological (fit to 31991) designs the interval contains zero, and their part in the flags is small or not established. By the rule registered beforehand (A3 and A4 together) candidate A is not proposed. Once the frame's value is read, most of what the fast samples announced about that frame is no longer needed (A7).

### B.78: a CES value every k-th frame -- with a value every 100 ms the fast channels reduce the MSE of the level estimate by 19 % (random), 16 % (cluster-blocked), 8 % (rolling origin); not established on the last block (candidate D, 2026-11-20)

Registration `PREREGISTRATION_B78.md` with addendum 1 (written before any readout). CPU; run by an AI agent under the author's supervision. Output `docs/paper/b78_sparse.{md,json}`, checks `docs/paper/b78_checks.md` (frame lattice; the K1 inputs equal B.75's D10 inputs bit for bit on 88,749 rows; 200 rows unchanged when values off the kept grid are removed or raised), the session lead's checks `docs/paper/b78_lead_checks.md` (statement values recomputed; frame index, scored rows and K10 history inputs recomputed with own code bit for bit). Scored rows: frames on no kept grid, complete under all six rules, 60,523 rows (507 discharges, 72 clusters). Estimators and inputs as B.75; target L5; intervals with shot clusters resampled.

RMSE (eV), V1, T0 / TX by rule: K1 127.0 / 120.9; K2 130.2 / 123.8; K5 145.6 / 135.4; K10 160.7 / 144.6; K20 179.7 / 159.9; K50 212.2 / 180.1; the frame's own reading 177.1.

| statement | value | verdict | expectation |
|---|---|---|---|
| K-1 V1, K10: TX over T0 above zero | +0.191 [+0.133, +0.247] | holds | holds (+0.10 to +0.30) |
| K-2 V2, K10 | +0.163 [+0.095, +0.231] | holds | holds |
| K-3 V3, K10 | +0.075 [+0.012, +0.123] | holds | uncertain, leaning to holds |
| K-4 V4 (fit to 31991), K10 | +0.023 [-0.077, +0.120] | does not hold | uncertain |
| K-5 V1: MSE of TX under K10 below that of T0 under K5 | +0.015 [-0.046, +0.078] | does not hold | uncertain |
| K-6 V1: MSE(TX, K10) / MSE(TX, K1) below 2 | 1.430 [1.332, 1.530] | holds | holds (1.3 to 2.0) |
| K-7 V1, K10: TE over T0 above zero | +0.107 [+0.052, +0.161] | holds | holds |
| K-8 V1, K10, placebo | -0.003 [-0.015, +0.009] | holds | holds |

Reported: increments by rule, V1 +0.093, +0.096, +0.136, +0.191, +0.208, +0.279 (K1 to K50); V4 (fit to 32310), K10 +0.105 [+0.018, +0.201]; equivalent rate under V1, the spacing at which T0 has the MSE of TX: K5 2.69 [2.05, 3.25] frames, K10 4.67 [3.59, 5.78], K20 9.64 [7.53, 11.86], K50 20.20 [15.41, 24.71]; recovered share K5 0.564 [0.378, 0.848], K10 0.508 [0.376, 0.647]; under V4 (fit to 31991), K10, ECEI half +0.075 [+0.037, +0.128], BES half -0.134 [-0.298, +0.032]; by position between two kept values (V1, K10) +0.122 [+0.089, +0.159] at 10 to 30 ms and +0.204 [+0.146, +0.263] at 70 to 90 ms; fast scalars taken at the anchor row +0.078 [+0.038, +0.116] over T0.

Reading. As with a delayed history (B.75), the sparser the CES values the more the fast channels add. With a value every 100 ms the increment holds under the random, cluster-blocked and rolling-origin designs and is not established on the chronological split (3,587 scored rows). With the fast channels a value every 100 ms gives the error of a value about every 47 ms without them. By the rule registered beforehand (K-1 and K-2 hold) candidate D may be proposed with these sizes. Limit: the thinning is done after the fact; the withheld frames were taken with the beam on.

### B.76: MAST, a stale charge-exchange history with Thomson scattering of the present at the chord radius -- with a history 100 ms old the Thomson scalars reduce the MSE of the level estimate by 28 to 44 % under all four designs (candidate B on a second device, 2026-11-20)

Registration `PREREGISTRATION_B76.md` with addendum 1 (sections 1 to 9 before any run). CPU; run by an AI agent under the author's supervision. Output `docs/paper/b76_mast_availability.{md,json}`, checks `docs/paper/b76_checks.md` (H under D5 equals the last visible value of the earlier MAST row tables on 161,461 matched rows; 200 rows unchanged bit for bit under removed and raised later values; sessions whole and fits before the first test shot; Thomson windows), the session lead's checks `docs/paper/b76_lead_checks.md` (24 shots recomputed from the shot files with own code, exact; own fits of the chronological design, exact; unregistered controls). Rows: pedestal-top chords (1.5 to 5 cm inside the Thomson density edge), no frame hidden, complete under all six rules: 81,360 rows, 1,785 shots, 224 sessions (session = experiment date). Target L5 = median of the good values of the next five frames. T0 = causal GP plus boosted trees on history scalars and normalised radius; TX = T0 plus nine Thomson scalars (T_e, n_e at frame t and at the anchor frame, differences, log ratios, distance to the density edge). Intervals: sessions resampled.

Increment TX over T0, target L5 (D5 / D25 / D50 / D100 / D150): M1 random +0.107 / +0.224 / +0.258 / +0.305 / +0.283; M2 session-blocked +0.082 / +0.217 / +0.241 / +0.288 / +0.275; M3 rolling origin +0.035 / +0.192 / +0.138 / +0.277 / +0.164; M4 chronological +0.226 / +0.334 / +0.471 / +0.443 / +0.472.

| statement | value | verdict | expectation |
|---|---|---|---|
| S1 M1: MSE(T0 under D100) / MSE(T0 under D5) above 1.5 | 1.567 [1.427, 1.745] | does not hold | holds (2 to 5) |
| S2 M1, D100: increment above zero | +0.305 [+0.247, +0.371] | holds | holds (+0.05 to +0.30) |
| S3 M1: increment under D100 exceeds that under D5 | +0.198 [+0.144, +0.265] | holds | holds |
| S4 M2, D100 | +0.288 [+0.219, +0.366] | holds | holds |
| S5 M3, D100 | +0.277 [+0.195, +0.358] | holds | uncertain, leaning to holds |
| S6 M4, D100 | +0.443 [+0.248, +0.610] | holds | uncertain |
| S7 M1, D100: RTa below H | -0.487 [-1.211, -0.007] | does not hold | uncertain |
| S8 M1, D100: TD over T0 above zero | +0.147 [+0.099, +0.199] | holds | uncertain |
| S9 M1, D100, placebo | +0.003 [-0.004, +0.011] | holds | holds |
| S10 M1, D5: TX below the frame's own reading | +0.346 [+0.252, +0.438] | holds | uncertain |

RMSE (eV), H / G / T0 / TX / O: M1 D5 219.1 / 187.3 / 172.0 / 162.6 / 201.1; M1 D100 308.8 / 265.3 / 215.3 / 179.5; M4 D5 123.6 / 108.0 / 92.1 / 81.0 / 90.0; M4 D100 244.0 / 167.1 / 117.9 / 88.0. Recovered share under D100: M1 0.844 [0.710, 0.998], M2 0.772, M3 0.578. TX under D100 against T0 under D5: -0.089 [-0.188, -0.001]. Thomson of the anchor frame only: +0.058 [+0.028, +0.089]; the present Thomson over that +0.262 [+0.210, +0.320]. Closed form RT = H times the T_e ratio: RMSE 677.8 (D5) to 1879.9 eV (D150) under M1; alpha of RTa 0.180 (D5) to 0.519 (D100). Target F, D100: M1 +0.189, M2 +0.173, M3 +0.131, M4 +0.255. Lead's unregistered controls on M4, D100: Thomson scalars permuted -0.008; T_e scalars only +0.433 of +0.443; n_e scalars only +0.170; edge distance only -0.013.

Reading. On a second device, with an electron diagnostic of another light source and instrument, the direction of B.75 is found again and holds forward in time: the present electron temperature at the chord radius carries the level of the ion temperature across a stale charge-exchange history. The plain ratio form does not work (two Thomson values divided are too noisy); the regression is needed. Nothing from MAST supports a KSTAR number; MAST carries the statement that the direction is not specific to one device and one pair of diagnostics. Limits: exploratory on used data; the delays are imposed by us; the pedestal-top band comes from the same Thomson profile that supplies the inputs.

### The NBI files (delivered 2026-11-20) and the registration of B.79

`data/nbi/s{shot}_NBI.csv` (884 files; all 641 shot files in use have one; same rows and time stamps in all 641). File facts in `docs/paper/nbi_files.md` from `ces_prediction/analyze_nbi_files.py` (no estimator, no scoring): NB1A never runs; NB1B is on in 0.987 of the rows (91.0 kV), NB1C 0.721 (59.4 kV), NB2A 0.882, NB2B 0.729, NB2C 0.306. The first row after an absent frame has NB1B at 0.614 and NB1C at 0.609 of their level and the NBI-2 sources at 1.000: an absent frame is a notch of the two NBI-1 sources, and that row's power is a sample of the returning beam. CES values are written with either NBI-1 source on (1B only 0.917 of 16,387 rows, 1C only 0.965 of 1,177 rows). 19 shots (149 rows, 145 with a T_i value) have no source above 0.1 MW.

Registered the same day: B.79 (`PREREGISTRATION_B79.md`), the beam waveforms as inputs of the estimators of B.75 (19 beam scalars: NBI-1, NBI-2 and total power at the present and at the anchor row with their differences, running means of the total, which sources are on, the voltage of NB1B). The question: what the fast diagnostics add beyond what the actuators already say, and whether the beam inputs change the last block under the schedule rule.

### B.79: the beam waveforms as inputs -- with the beam waveforms given, the fast diagnostics still reduce the MSE of the level estimate by 25 to 30 % under all four designs when the CES history is 0.65 s old (2026-11-20)

Registration `PREREGISTRATION_B79.md` with addendum 1. CPU; run by an AI agent under the author's supervision. Output `docs/paper/b79_beam_inputs.{md,json}`, checks `docs/paper/b79_checks.md` (every grid row joined to its beam row, largest stamp difference 9.5e-7 s; T0 and TX reproduce B.75 bit for bit; no beam scalar of a row uses a later row), the session lead's checks `docs/paper/b79_lead_checks.md` (statement values recomputed; the 19 beam scalars rebuilt from the NBI files with own code, exact; own fits of T0 and TN on the chronological design, exact). Rows, target L5, designs and rules as B.75. TN = history plus 19 beam scalars; TX = history plus 14 fast scalars; TXN = both. Intervals: shot clusters resampled.

| statement | value | verdict | expectation |
|---|---|---|---|
| N1 V1, D650: TN over T0 above zero | +0.148 [+0.086, +0.199] | holds | holds (+0.03 to +0.15) |
| N2 V1, D650: TXN over TN above zero | +0.258 [+0.205, +0.304] | holds | holds (+0.20 to +0.35) |
| N3 V2, D650: TXN over TN | +0.298 [+0.206, +0.378] | holds | holds |
| N4 V3, D650: TXN over TN | +0.263 [+0.162, +0.363] | holds | holds |
| N5 V4 (fit to 31991), D650: TXN over TN | +0.245 [+0.061, +0.357] | holds | uncertain, leaning to holds |
| N6 V1, S: TXN over TN | +0.253 [+0.184, +0.319] | holds | holds |
| N7 V4 (fit to 31991), S: TXN over TN | +0.102 [-0.156, +0.242] | does not hold | uncertain |
| N8 V4 (fit to 31991), S: TN over T0 | -0.100 [-0.282, +0.119] | does not hold | uncertain |
| N9 V1, D650: TXN over TX above zero | +0.047 [+0.023, +0.070] | holds | uncertain (0.00 to +0.05) |
| N10 V1, D10: TXN over TN | +0.097 [+0.063, +0.144] | holds | holds (+0.05 to +0.10) |
| N11 V1, D650, beam scalars permuted | -0.003 [-0.008, +0.001] | holds | holds |

Reported: TN over T0 under D650 outside the random design: V2 -0.044 [-0.207, +0.095], V3 -0.126 [-0.370, +0.047], V4 -0.066 [-0.497, +0.326]; TXN over TX there: -0.020 [-0.080, +0.021], -0.025 [-0.098, +0.030], -0.054 [-0.132, +0.034]. RMSE (eV), V1, T0 / TN / TX / TXN: D650 226.2 / 208.8 / 184.3 / 179.9; S 217.6 / 202.6 / 178.5 / 175.1. Under S, TXN over TN: V2 +0.238 [+0.157, +0.318], V3 +0.175 [+0.100, +0.252]. Ratio (TXN over TN) / (TX over T0): V1 D650 0.766 [0.657, 0.878], S 0.772 [0.613, 0.902]; V2 D650 1.057 [0.745, 1.485]. Halves over TN (V1, D650): ECEI +0.170 [+0.110, +0.228], BES +0.181 [+0.138, +0.227]. By time since the last notch (V1, D650): within 100 ms TXN over TN +0.305 [+0.230, +0.375] and TN over T0 +0.262 [+0.119, +0.385]; later rows +0.254 [+0.196, +0.309] and +0.103 [+0.034, +0.162]. V1 by block under S, TXN over TN: +0.269 [+0.192, +0.344], +0.213 [+0.050, +0.329], +0.086 [-0.136, +0.231]. Fast scalars permuted: +0.001 [-0.006, +0.009].

Sensitivity, judged on nothing: refitted with the 13 files whose NBI-2 power columns are invalid (`docs/paper/nbi_files.md` section 5) left out of every fit and score, N1 +0.149, N2 +0.248, N3 +0.299, N4 +0.246, N5 +0.249, N6 +0.250, N7 -0.070 [-0.437, +0.076], N8 +0.091 [-0.084, +0.236], N9 +0.040, N10 +0.093; every verdict would be the same. Order of events: the agent reported the files before any fit and named the registration's literal reading as its default; the lead's instruction to leave them out was sent before the fits and reached the agent after the fits and the readout; the registered statements are judged on the readout with the columns as delivered.

Reading. The increment of the fast diagnostics under a stale history is not what the beam waveforms already give: with the waveforms given it is 25 to 30 % under every design. The beam waveforms alone add under the random design only. The last block under the schedule rule is not established with beam inputs either. By the rules registered beforehand the paper gives both increments of the fast diagnostics and names the forward-in-time designs; N9 holds under the random design, so by the rule the estimator would include the beam scalars, with the note that under the other three designs their addition contains zero.

### The last block under the schedule rule: an unregistered diagnostic, and the registration of B.80 (2026-11-20)

`docs/paper/b75_last_block.md` (session lead; stored estimates of B.75 under V1 and rule S, input-only quantities, no interval). The age of the newest visible value is the same in the three blocks of shots (median 0.66, 0.60, 0.66 s). What differs from 32312 on is the ECEI: the change of its level since the newest visible value does not go with the change of the ion-temperature level (Spearman -0.013 against +0.269 and +0.329; BES +0.166 against +0.287 and +0.301); at a beam notch the ECEI level stays (1.001 of the level before, against 0.902 and 0.967) while T_i (0.757, 0.819, 0.837) and BES (0.669, 0.656, 0.643) fall in all blocks; its four channels are correlated at 0.654 against 0.911 and 0.841. Level of the history and state of NBI-2 do not remove the difference. Three discharges carry most of the loss (skill +0.133 without them, +0.066 with them). The cause is not decided: no toroidal field and no ECEI setting is in the files. B.80 (`PREREGISTRATION_B80.md`) asks whether the coherence of the ECEI channels orders the increment discharge by discharge inside every block, and reads an estimator that uses the fast inputs only where the channels are coherent.

### B.80: the coherence of the ECEI channels does not account for the limit under the schedule rule (2026-11-20)

Registration `PREREGISTRATION_B80.md` with addendum 1 (written before the check and any readout). CPU, no fit: stored estimates of B.75 and B.79 read by classes of an input-only measure per discharge, C_E = the mean pairwise correlation of the four raw ECEI channels (low below 0.7, middle, high from 0.9), and a gated estimator TG (TX where C_E is 0.7 or above, T0 otherwise). Run by an AI agent under the author's supervision. Output `docs/paper/b80_ecei_gate.{md,json}`; the session lead's checks `docs/paper/b80_lead_checks.md` (C_E, the class counts, the class skills and TG recomputed with own code). Target L5; intervals with shot clusters resampled.

C_E over the 590 discharges that have it: low 170, middle 135, high 285; share low 0.221 up to 31991, 0.348 in 32002 to 32310, 0.524 from 32312.

| statement | value | verdict | expectation |
|---|---|---|---|
| G1 V1, S: TX over T0, high minus low, above zero | +0.151 [-0.017, +0.277] | does not hold | holds |
| G2 V1, S: TE over T0 in the low class contains zero or lies below | +0.165 [+0.043, +0.302] | does not hold | holds |
| G3 V1, S: TE over T0 in the high class above zero | +0.240 [+0.152, +0.317] | holds | holds |
| G4 V1, D650: high minus low above zero | +0.253 [+0.154, +0.354] | holds | holds |
| G5 V1, S, shots up to 32310: high minus low above zero | +0.141 [-0.046, +0.270] | does not hold | uncertain, leaning to holds |
| G6 V3, S: TX over T0 in the high class above zero | +0.287 [+0.194, +0.396] | holds | holds |
| G7 V1, S, from 32312: TG over T0 above zero | +0.010 [-0.198, +0.112] | does not hold | uncertain |
| G8 V4 (fit to 31991), S: TG over T0 above zero | -0.025 [-0.163, +0.052] | does not hold | uncertain |
| G9 V1, S: TG not worse than TX | -0.067 [-0.128, -0.027] | does not hold | holds |

Reported: TX over T0 by class under V1, S +0.218 / +0.292 / +0.370 and D650 +0.143 / +0.319 / +0.396; inside the last block low +0.084, high +0.154; Spearman of C_E with the per-discharge skill +0.183 [+0.071, +0.283] (444 discharges).

Reading. The coherence goes weakly with the increment, but under the schedule rule the fast diagnostics reduce the MSE in the low class too, the ECEI half included, and switching them off where the coherence is low costs accuracy. The block comparison of `b75_last_block.md` stays a description. By the rules registered beforehand the paper reports the last block under the schedule as a limit without an explanation and proposes no gated estimator. What would decide it: toroidal field and ECEI settings per shot, which are not in the files. Expectation of G1, G2 and G9 not met.

### Rows in which the ECEI channels do not move (unregistered diagnostic, 2026-11-20)

`docs/paper/b75_stuck_ecei.md`. Found on the example discharge of the manuscript (31076: the four ECEI channels are constant until about 2 s). Over all files the ECEI is constant for at least ten rows in 0.035 of the grid rows, in 60 of 641 discharges (6 of them for more than half of their rows); the BES channels never are. The estimators were fitted and scored with these rows in. Stored estimates of B.75 (V1, L5): where the ECEI is constant at the row or at the anchor row the increment is +0.160 against +0.334 (schedule rule) and +0.059 against +0.348 (history 0.65 s old). It does not account for the last block (ECEI constant in 0.017 of its grid rows; +0.039 on the rows where it moves). No interval.

### B.81: the two controls and the two halves under the stale-history rules, every design (2026-11-20)

Registration `PREREGISTRATION_B81.md` with addendum 1 (written before any run). CPU: 220 boosted regressions of the kind of B.75 on B.75's rows, inputs and units, target L5, rules D650 and S; the four checks passed before the readout (`docs/paper/b81_checks.md`). Run by an AI agent under the author's supervision. Output `docs/paper/b81_controls.{md,json}`; the session lead's checks `docs/paper/b81_lead_checks.md` (all seventeen values pooled again from the stored estimates). Intervals with shot clusters resampled.

| statement | value | verdict | expectation |
|---|---|---|---|
| C1 V1, D650: permuted fast inputs, TXp over T0, contains zero or lies below | -0.004 [-0.008, +0.001] | holds | holds |
| C2 V1, S: the same | -0.000 [-0.010, +0.009] | holds | holds |
| C3 V1, D650: TX over TXo (fast inputs of the anchor row) above zero | +0.273 [+0.229, +0.317] | holds | holds |
| C4 V1, S: the same | +0.276 [+0.215, +0.333] | holds | holds |
| C5 V2, D650: the same | +0.298 [+0.232, +0.363] | holds | holds |
| C6 V3, D650: the same | +0.426 [+0.307, +0.562] | holds | uncertain, leaning to holds |
| C7 V4 (fit to 31991), D650: the same | +0.357 [+0.235, +0.523] | holds | uncertain |
| C8 V2, S: the same | +0.296 [+0.205, +0.391] | holds | holds |
| C9 V3, S: the same | +0.274 [+0.192, +0.373] | holds | uncertain, leaning to holds |
| E1 V2, D650: TE over T0 above zero | +0.163 [+0.090, +0.231] | holds | holds |
| E2 V3, D650: TE over T0 above zero | +0.058 [-0.067, +0.166] | does not hold | uncertain, leaning to holds |
| E3 V2, D650: TB over T0 above zero | +0.225 [+0.163, +0.285] | holds | holds |
| E4 V3, D650: TB over T0 above zero | +0.122 [+0.028, +0.234] | holds | uncertain |
| E5 V2, S: TE over T0 above zero | +0.181 [+0.098, +0.257] | holds | holds |
| E6 V3, S: TE over T0 above zero | +0.160 [+0.066, +0.257] | holds | uncertain, leaning to holds |
| E7 V2, S: TB over T0 above zero | +0.221 [+0.157, +0.297] | holds | holds |
| E8 V3, S: TB over T0 above zero | +0.171 [+0.119, +0.229] | holds | uncertain |

Reported: TXo over T0 under D650 is +0.087 [+0.033, +0.134] (V1), -0.023 [-0.103, +0.047] (V2), -0.411 [-0.940, -0.118] (V3), -0.187 [-0.470, +0.048] (V4, fit to 31991); under S +0.070 [+0.006, +0.136] (V1), -0.005 (V2), -0.059 (V3). The permuted control excludes zero in one cell that is not a statement (S, V4 fit to 32310: +0.029 [+0.002, +0.064]).

Reading. With the fast inputs permuted the increment is zero under both head rules. The present samples are needed under every design; fast samples taken when the newest visible CES value was taken add a little under the random design only and do harm in time order. Each half alone fails one design at D650 (ECEI under rolling origin, BES under the chronological design, B.75); only the two together exclude zero under all four. The manuscript's sentence on the ECEI half names the designs in which it holds.

### The manuscript rewritten on the new line (2026-11-20)

`docs/paper/ppcf/main_ppcf.tex` and `supp_ppcf.tex` were rewritten from scratch on sections 1 to 10 of `PAPER_DESIGN.md`: proposal (while the CES value is late or sparse, the fast diagnostics of the present at the same radius carry the level of the pedestal-top ion temperature), demonstration, limits. Title: "Causal nowcasting of the charge-exchange ion temperature on the pedestal-top chord of KSTAR with co-located fast diagnostics". Sections: introduction with the two lines of earlier work; data and the reported value; method (target L5, availability rules, estimators, two controls, four designs, cluster intervals, registration); results 4.1 to 4.6 (cost of a stale history, which diagnostic and beyond the beam waveforms, other divisions and time order, MAST, sparse CES, where it does not hold); discussion; conclusion. Eight figures, nine tables in the main text.

How it is built. No number is typed: `docs/paper/ppcf/make_tables_v2.py` reads the result files of B.73 to B.81 and writes every table and number macro to `gen_v2.tex` with the provenance of each printed token in `gen_v2_tokens.json`; `fig_v2.py` draws the figures (`figv2_*`, each with a json of the plotted numbers); `check_numbers_v2.py` checks every number typed in the tex files against those and the result md files. The example discharge of the figures is chosen by a rule (among the test discharges of one re-partition with at least 500 scored rows under the schedule rule and three notches, the one with the median increment: shot 31076). The data section of the supplement is cut by `make_supp_fragment.py` from the supplement of the earlier line, which is kept frozen in `docs/paper/ppcf/earlier_line/`.

Two things were added while writing: the unregistered diagnostic on rows with a constant ECEI and the registered batch B.81 (entries above). One basis sentence of the discussion is new and is a statement of expectation, not a result: by the electron collision time of Wesson's Tokamaks multiplied by half the ion-to-electron mass ratio, electrons and deuterons exchange energy within ten to a few tens of milliseconds at a density of a few 10^19 m^-3 and an electron temperature of several hundred eV, which is short against the age of the CES value.

Not carried from the earlier supplement: the rotation, the measurement regime, the design of the recurrent network and the replay with stopped updates; their numbers belong to the earlier populations and target.

### Independent grading, round 16, and B.82 (2026-11-20)

**Grading.** A separate agent in the role of a PPCF referee read the two frozen PDFs of the rewritten manuscript (commit ab344d7) and nothing else: PPCF accept 15 %, Fusion Engineering and Design 32 %, Review of Scientific Instruments 27 %, sent to referees 60 %; major revision. The report, its ranked concerns and the eleven places it found stronger than their table are in `docs/paper/review_loop/grade16_20261120.md`; the sentences were corrected (commit 7737a7b).

**B.82.** Registration `PREREGISTRATION_B82.md` with addendum 1 (23 statements; the commit message of the registration says thirty, which is wrong). CPU: stored estimates of B.75, B.79 and B.81 for parts A and B, 520 boosted regressions for parts C and D; the five checks passed before the readout (`docs/paper/b82_checks.md`). Run by an AI agent under the author's supervision. Output `docs/paper/b82_localize.{md,json}`; the session lead's checks `docs/paper/b82_lead_checks.md`. Target L5; intervals with shot clusters resampled.

| statement | value | verdict | expectation |
|---|---|---|---|
| A1 V1, D650, rows more than 300 ms after a notch: TX over T0 above zero | +0.264 [+0.215, +0.314] | holds | holds |
| A2 V1, S, the same rows | +0.334 [+0.264, +0.404] | holds | holds |
| A3 V3, D650, the same rows | +0.077 [-0.109, +0.200] | does not hold | uncertain, leaning to holds |
| A4 V1, D650, rows with no notch before | +0.417 [+0.314, +0.504] | holds | holds |
| A5 V1, S: increment up to 100 ms after a notch minus that above 300 ms, above zero | -0.110 [-0.214, -0.020] | does not hold | uncertain, leaning to holds |
| A6 V1, D650, lowest third of the change since the anchor row | +0.191 [+0.125, +0.255] | holds | uncertain |
| A7 V1, D650: highest third minus lowest third above zero | +0.221 [+0.148, +0.298] | holds | holds |
| A8 V1, S, rows more than 300 ms after a notch: TXN over TN above zero | +0.256 [+0.184, +0.323] | holds | holds |
| B1 V1, D650: MAE(TX) / MAE(T0) below one | 0.826 [0.795, 0.856] | holds | holds |
| B2 V1, D650: ratio of the median absolute errors below one | 0.849 [0.802, 0.892] | holds | uncertain |
| B3 V3, D650: MAE ratio below one | 0.951 [0.876, 1.044] | does not hold | uncertain, leaning to holds |
| B4 V1, S: MAE ratio below one | 0.828 [0.791, 0.860] | holds | holds |
| B5 V1, D650: share within 10 % of the level, TX minus T0, above zero | +0.049 [+0.036, +0.065] | holds | uncertain, leaning to holds |
| B6 V1, D650: share of discharges with a positive skill of their own above one half | 0.831 [0.785, 0.877] | holds | holds |
| B7 V4 (fit to 31991), D650: MAE ratio below one | 0.867 [0.719, 0.998] | holds | uncertain |
| B8 V1, D650: ratio of the 90th percentiles below one | 0.815 [0.779, 0.850] | holds | holds |
| C1 V1, D650: TM (Mirnov scalars in place of the fast ones) over T0 contains zero or lies below | +0.084 [+0.046, +0.119] | does not hold | uncertain |
| C2 V1, D650: TX over TM above zero | +0.275 [+0.232, +0.316] | holds | holds |
| C3 V3, D650: TX over TM above zero | +0.126 [-0.018, +0.213] | does not hold | uncertain, leaning to holds |
| C4 V1, D650: TXs (fast inputs of another discharge at the same time) over T0 contains zero or lies below | -0.083 [-0.129, -0.046] | holds | holds |
| C5 V1, S: the same | +0.019 [-0.012, +0.054] | holds | holds |
| C6 V1, D650: TXM over TX contains zero or lies below | +0.022 [+0.004, +0.039] | does not hold | uncertain, leaning to holds |
| C7 V1, S: TX over TM above zero | +0.273 [+0.211, +0.329] | holds | holds |

Reported (V1, D650): absolute error of T0 / TX / the frame's own reading: MAE 142.3 / 117.6 / 91.9 eV, median 84.9 / 72.0 / 43.4 eV, 90th percentile 336.1 / 274.0 / 217.8 eV; shares within 10 % of the level 0.390 / 0.439 / 0.593, within 20 % 0.624 / 0.677 / 0.785. Increment by time since the last notch (up to 100 ms / 100 to 300 ms / above 300 ms / no notch before): V1, D650 +0.452 / +0.398 / +0.264 / +0.417; V1, S +0.224 / +0.342 / +0.334; V3, D650 +0.293 / +0.257 / +0.077 / +0.372. The three BES radial columns alone: +0.238, +0.246, +0.220. Over ten seeds of the regression the chronological increment (fit to 31991) lies between +0.216 and +0.239 at D650 and between -0.074 and +0.041 under S.

Reading. Under the random design the increment is not confined to the rows after a notch, is present in the median error and in 0.831 of the discharges, and survives the beam scalars on the rows far from a notch. Under rolling origin two of these readings are not established (A3, B3). The estimate is less accurate than the reading of the frame itself in every robust measure (the equality in RMSE came from the large excursions of the reading). The Mirnov signals, which are not at the radius, carry an increment a quarter the size of that of the fast diagnostics: by the rule registered beforehand the manuscript says so and no sentence claims that the increment is specific to the radius. Fast inputs of another discharge at the same time give none.

### Independent grading, round 17 (2026-11-20)

A fresh grader with the instructions of round 16 read the two PDFs of the manuscript with B.82 written in (commit 1ba9a8b): PPCF accept 13 %, Fusion Engineering and Design 30 %, Review of Scientific Instruments 22 %, sent to referees 55 %; reject and resubmit. Round 16 before B.82: 15 %, 32 %, 27 %, 60 %. The report, its ranked concerns and the places it found inconsistent are in `docs/paper/review_loop/grade17_20261120.md`; the sentences and captions were corrected. Its three highest-ranked changes are a validation of the target with the schedule rule in time order as the primary analysis, a shorter paper on what a present-time signal is worth as a function of the age of the CES value without "co-located" in the title, and new data. None was started; they wait for the author's decision.

### The author's framing restored, B.83 and B.84 (2026-11-20 night to 2026-11-21)

**Framing.** The author (2026-11-20 night): the framing set at the start is the better one. `PAPER_DESIGN.md` sections 1, 4 and 9 were rewritten for it (commit e2019b2): nowcasting at the pedestal top, the best model against interpolation and the like, at 10 ms in real time, with a demonstration of use where it applies. The line of the afternoon (bridging a late or sparse CES value) is dropped; its results move into the section on use.

**B.83** (`PREREGISTRATION_B83.md`, addendum 1; CPU; stored estimates of B.73 and the interpolation references of B.70's code path; checks passed; `docs/paper/b83_interp.{md,json}`; lead's checks `docs/paper/b83_lead_checks.md`). Target: the value of the frame, previous frame visible. Intervals with shot clusters resampled.

| statement | value | verdict | expectation |
|---|---|---|---|
| I1 V1: TX over PCHIP above zero | +0.278 [+0.235, +0.315] | holds | holds |
| I2 V1: TX over the offline GP above zero | +0.059 [+0.026, +0.096] | holds | holds |
| I3 V2: TX over PCHIP | +0.261 [+0.217, +0.297] | holds | holds |
| I4 V2: TX over the offline GP | +0.037 [+0.006, +0.070] | holds | uncertain, leaning to holds |
| I5 V3: TX over PCHIP | +0.224 [+0.165, +0.268] | holds | holds |
| I6 V3: TX over the offline GP | -0.007 [-0.046, +0.028] | does not hold | uncertain |
| I7 V4 (fit to 31991): TX over PCHIP | +0.153 [+0.065, +0.228] | holds | holds |
| I8 V4 (fit to 31991): TX over the offline GP | -0.035 [-0.082, +0.014] | does not hold | uncertain |
| I9 V1: T0 over PCHIP above zero | +0.209 [+0.162, +0.243] | holds | holds |
| I10 V1: T0 over the offline GP contains zero or lies above | -0.031 [-0.056, -0.013] | does not hold | holds |
| I11 V1: median absolute error, TX / offline GP, below one | 1.059 [1.014, 1.105] | does not hold | does not hold |
| I12 V1: median absolute error, TX / PCHIP, below one | 1.043 [0.974, 1.104] | does not hold | does not hold |
| I13 V1: MAE, TX / offline GP, below one | 0.977 [0.955, 1.001] | does not hold | uncertain |
| I14 V1: 90th percentile, TX / offline GP, below one | 0.947 [0.925, 0.970] | holds | holds |

Reported, V1 (hold, PCHIP, causal GP, offline GP, T0, TX): RMSE 231.8, 204.9, 191.9, 179.4, 182.2, 174.1 eV; median absolute error 45.3, 38.1, 44.0, 37.5, 41.7, 39.7 eV; share within 10 % of the value 0.545, 0.592, 0.571, 0.618, 0.591, 0.609.

Reading. The nowcast, which does not wait for the next value, has a lower MSE than PCHIP under all four designs and than the offline GP under the random and the cluster-blocked design; in time order it is level with the offline GP. The advantage is in the mean squared error and the upper tail; the median error of the interpolation that waits is slightly lower. The history-only estimate does not reach the offline GP; the fast diagnostics are what carries the nowcast past it.

**B.84** (`PREREGISTRATION_B84.md`, addendum 1; CPU, 60 fits; checks passed; `docs/paper/b84_onefit.{md,json}`; lead's checks `docs/paper/b84_lead_checks.md`). The author's remark: the second stage is bound to rules. Target L5; V1 = re-partition r2.

| statement | value | verdict | expectation |
|---|---|---|---|
| U1 V1, D650: one fit across ages not worse than the per-rule TX by more than 5 % | +0.000 [-0.021, +0.022] | holds | uncertain, leaning to holds |
| U2 V1, D10: the same | -0.062 [-0.087, -0.039] | does not hold | uncertain, leaning to holds |
| U3 V1, S: the same | +0.047 [+0.008, +0.085] | holds | uncertain |
| U4 V1, D650: one fit over the fit made with the previous frame visible and applied | +0.502 [+0.403, +0.568] | holds | holds |
| U5 V1, D650: TXall over T0all | +0.359 [+0.304, +0.403] | holds | holds |
| U6 V1, K10 (not in the mixture): TXall over the per-rule T0 | -0.036 [-0.138, +0.067] | does not hold | uncertain, leaning to holds |
| U7 V3, D650: one fit not worse than the per-rule TX by more than 5 % | +0.080 [+0.050, +0.114] | holds | uncertain |
| U8 V1, D650: raw windows not worse than the hand-made scalars by more than 5 % | -0.327 [-0.432, -0.230] | does not hold | uncertain |
| U9 V3, D650: without absolute levels over the per-rule TX | +0.089 [+0.033, +0.154] | holds | uncertain |
| U10 V4 (fit to 31991), S: without absolute levels over T0 | -0.004 [-0.156, +0.095] | does not hold | uncertain, leaning to does not hold |
| U11 V1, D650: without absolute levels not worse than the per-rule TX by more than 5 % | -0.032 [-0.059, -0.001] | does not hold | uncertain |

Reading. One fit across the ages of the history serves the conditions it was fitted on (equal at 0.65 s, lower under the schedule and in time order, 6 % higher with the previous frame visible) and does not carry to a scenario it was not fitted on (a value every tenth frame: 163.5 against 144.0 eV). A tree on raw windows is far worse than on the hand-made scalars. Without the absolute levels the estimate is better in time order and slightly worse in random folds; the last block under the schedule is not recovered. By the registered rule the paper's estimator is not changed. The author's remark is borne out: the second stage has to be refitted for the condition of use; a model with state trained across scenarios is the open step and needs a GPU.

## 18th independent grading; handover documents (2026-11-21)

**Handover.** On the author's word ("인수인계를 위해서 readme 같은거랑 관련해서 필요했던 것들 정리해줘 나중에는 codex에서도 이거 실험 진행할수 있게"; "GPU는 그러면 나중에 인수인계 문서에만 적고 추후에 돌리자"): `HANDOVER.md`, `AGENTS.md`, `docs/paper/review_loop/GRADER_PROMPT.md` (commit d3fcb2b). No GPU run was started; the recurrent network trained across availability conditions (to be registered as B.85) is specified in `HANDOVER.md` section 9.1. B.86 (MAST from the core to the edge, registered in bc0b95e) was handed to an implementing agent.

**Grading.** `docs/paper/review_loop/grade18_20261121.md`: the manuscript on the author's framing (commit ab0bf1a, main text 17 pages, supplement 28), the fixed prompt. Major revision; PPCF accept 15 %, FED 35 %, RSI 25 %, sent to referees 60 % (rounds 16 and 17: 15 %, 32 %, 27 %, 60 % and 13 %, 30 %, 22 %, 55 %).

**Corrections in the manuscript** (no number of a table changed): the count 627 of the abstract explained in section 4.1 (222,005 of 222,672 rows, 627 of 635 discharges have a reference that waits); "level with" replaced by "no difference is established"; the reading paragraph of the discussion rewritten by design; "the lowest error found" scoped to the previous frame visible; the delay of about a second attributed; the recurrent network alone separated from its two-stage form; the chronological lower end of the increment on the value of the frame named; notches, Mirnov and the sparse rule scoped by design; the rolling-origin fifth below its control named in the main text; MAST Thomson no longer called a fast input; the offline GP specified; the supplement's title and its definition of the level scalar corrected; Bishop 1993, Svensson 1999 and Abbate 2021 cited. Main text 18 pages, supplement 28; `check_numbers_v2.py` passes.

**Verdict.** The estimate for PPCF stays inside the range of rounds 11 to 17. Two analyses that the grader asks for need only the files in hand and belong to the first question of the paper: the same regression with the next values visible (accuracy against the permitted lag), and the main table re-scored without rows after a notch and at low BES level. Neither is registered yet.

## Cleanup of the repository and the memory; B.86 (2026-11-21)

**Cleanup.** On the author's word ("헷갈릴만한 옛연구들은 repo 및 메모리에서 최대한 제거"; "연구 배선도 확인해서 고아 노드가 필요 없다면 제거하고 … readme에 배선 잘된 방향대로 정리해서 작성"): the wiring of the repository was computed from real imports and file reads; what the current line (D1, B.70 onward, the manuscript chain, the presentation builders, the tests of kept code) does not reach was removed in two passes (commits 7a23d95 and 44b74d4; 473 files, 47 experiment directories). The records were cut to the current line and `README.md` was rewritten as the wiring. Everything removed is in the history up to e86adaf.

**B.86, MAST from the core to the edge** (`PREREGISTRATION_B86.md`, addendum 1; `docs/paper/b86_mast_radius.md`, `b86_checks.md`, `b86_lead_checks.md`). The estimator of B.76 refitted in five bands by distance inside the edge of the Thomson density profile (1.5 to 5, 5 to 10, 10 to 20, 20 to 35, 35 to 60 cm; 145,048 to 1,074,935 rows), target the level of the following frames, previous frame visible (D5) and history 100 ms old (D100), designs M1 and M3, sessions resampled.

| statement | result | verdict | expectation |
|---|---|---|---|
| R1, five bands: M1, D100, TX over T0 above zero | +0.296 [+0.246, +0.354] in E to +0.704 [+0.671, +0.735] in B3 | holds in all five | holds |
| R2, five bands: M1, D5 | +0.104 [+0.074, +0.135] in E to +0.198 [+0.182, +0.213] in B4 | holds in all five | holds in E, uncertain inside |
| R3, five bands: M3, D100 | +0.209 [+0.095, +0.305] in E to +0.658 [+0.585, +0.716] in B3 | holds in all five | holds in E, uncertain inside |
| R4, five bands: M1, D5, T0 over the causal GP | +0.180 [+0.119, +0.244] in E to +0.312 in B4 | holds in all five | holds |
| R5: the cost of staleness is larger in E than in B5 | -2.272 [-2.622, -1.927] (E 1.678, B5 3.951) | does not hold | holds |
| R6: the Thomson increment at D100 is larger in E than in B5 | -0.304 [-0.357, -0.245] | does not hold | uncertain |
| R7: the share of TX within 10 % of the level is larger in B5 than in E | +0.133 [+0.116, +0.149] (B5 0.673, E 0.541) | holds | holds |

Reported: against the references that wait, on the value of the frame, the nowcast has the higher MSE on MAST (TX over PCHIP -0.034 [-0.120, +0.047] in E, -0.190 to -0.104 inside with intervals below zero). The four checks passed before the readout; the lead's recomputation agrees (400,657 rows of 266 shots rebuilt from the value arrays, statement values equal, interval ends within 0.006).

**Verdict.** On MAST the same estimator applies from the core to the edge, and Thomson scattering at the chord's radius adds to a stale charge-exchange history at every radius. Against the expectation, the cost of a stale history and the Thomson increment are larger inside than at the edge. The share of estimates within 10 % of the level is higher inside and reaches 0.680 at most. These are statements about MAST; no statement is made about the KSTAR core.

**B.86 in the manuscript.** A paragraph in the section on a second device (the estimator from the core to the edge on MAST; the scope paragraph of the discussion points to it) and two tables in the MAST section of the supplement (per band: radius, level, rows, RMSE, share within 10 %, cost of staleness, the Thomson increment under two rules and two designs, and the estimator against the two references that wait; the three statements across bands). The table sits in the supplement because the main text is at 18 pages. The count of registered statements in the supplement now covers B.73 to B.86: 170 registered, 123 hold, 47 do not; of 99 definite expectations 87 were met. One remaining sentence that stated equivalence with the offline GP in time order now says that no difference is established. Main text 18 pages, supplement 29; check_numbers_v2 passes.

## B.87 — matched regression at fixed timestamp horizons (2026-11-22)

Registered and pushed before execution (PREREGISTRATION_B87.md, addendum 1). CPU; all B.73 validation units and D1 F rows. History-only H and history-plus-present-fast X share the regression family, with future CES slots revealed through the registered horizon; the target row is always hidden. All fits, pre-score checks and fit-only selector mutation checks passed. Full results: docs/paper/b87_latency.md and .json; curves .png/.pdf. Independent lead audit: docs/paper/b87_lead_checks.md, direct timestamp search and direct error aggregation agree.

A (X0 over H1 above zero) holds only in V1; B (X0 over H5 above zero) holds in no design; C (X5 over X0 above zero) holds in every design; D (X5 over H5 above zero) holds except V4a. Waiting retains measurable value with matched regressions. Current fast diagnostics are not shown to replace future CES in time order. Intervals condition on fixed fits; exploratory used data, no multiplicity adjustment; timestamp horizon is not physical reporting latency. No manuscript numbers inserted. Next: separately register target robustness, then event utility. Detailed research decision: docs/paper/research_direction_20261122.md.

## B.91/B.92 - Fable-guided runtime rescue and reduced allocation (2026-11-23)

Author requested separate analysis of training acceleration and candidate reduction through Claude Fable. Two final claude-fable-5-2 reviews and the accepted/corrected methodology are documented in docs/paper/fable_efficiency_20261123.md and efficiency_decision_20261123.md. B.85 addendum4 registered a checkpoint-preserving stop before it happened; four normal-exit historical fits remain valid, the owned interrupted partial fit remains incomplete, and the old exhaustive queue is superseded. No TEST score selected the revision.

B.91 preregistration/addendum preceded all real-input probes. Seven CPU/CUDA paths each exited normally in three fresh children. Output/loss/gradient/AdamW/stream/reset and original seven-rule validation selector checks passed, including independent arithmetic and all artifact/exit/timing reconstruction. Full timing points and sources: docs/paper/b91_runtime_lead_checks.json, data/.b91/runtime_decision.json and probes. The measured dense-cuDNN advantage applies to dropout-zero real-prefix batch timing only.

B.92 original production-dropout C smoke completed calculation but aborted at interpreter teardown. Its nonzero exit remains in data/.b92/smoke/ and cannot pass completion; no pilot fit started. Addendum2 explicitly registered CPU dense MKLDNN eight-thread qualification before any new fit, preserving the original decision and failed artifacts. The new namespace is data/.b92/cpu_r2; production_override_r2.json binds the original matrix, failed exit and three clean CPU observations. New readiness and parent independent model/loss/selector/bootstrap checks are required, then fresh dropout-one-tenth smoke normal exits before fitting. This is a new bounded protocol, not pooled historical results.

The reduced allocation is twelve C/A/TCN pilot fits followed only if eligible by one selected pair: all fifteen units at one seed, and the four fixed units at two additional seeds, at most fifty-eight fresh fits. Whole-design one-seed results and the four-unit three-seed stability subset remain separate. No scientific B.92 results or manuscript numbers have been produced at this implementation stage. Deferred methods are untested, not inferior; no automatic adoption or physics claim. Registrations and source-bound statuses are authoritative.


## B.93-B.96 - runtime qualification, reboot continuation and four-worker choice (2026-11-23)

B.93 qualified native dense CUDA on actual full training epochs with production dropout and complete seven-condition validation; normal exits and independent input/weight/source checks passed. B.94 uses the reduced C/A/TCN protocol, separate from the CPU line. A Windows metadata-persistence failure was preserved and corrected under addendum1. After the author's pause and a subsequent OS reboot, addendum2 preserved partial attempts and restarted only the two interrupted trajectories; complete fits and prepared caches were reused, and duplicate CPU confirmation stayed stopped.

B.95 tested global concurrency2/3/4/6 with normal exits for all23 workload children. Its conservative repeated10percent improvement criterion retained2; this was not proof of an optimum. An extra four-worker tie cohort was cancelled before launch under a deterministic ineligibility bound. Source evidence and timing limitations are in docs/paper/b95_concurrency.md and its JSON companion. No predictive scores were exported by these runtime probes.

The author then explicitly selected the balanced four-worker setting. B.96 registered that preference before production, preserving the old decisions. Only the old dispatcher and supervisor were quiesced; both in-flight V3 C/A trainers completed normally and the original dispatcher published their exit attestations. After verification and retirement of controllers only, the new durable task started four global GPU slots with separate explicit global/local provenance. At the observation eight pilot fits were complete and four distinct remaining pilot processes were computing on the GPU. See docs/paper/b96_four.md, b96_four.json and b94_status.md. Numeric training/data/model code, per-fit budgets, validation selection and original suite deadline remain unchanged. No B.94 TEST conclusion, automatic model adoption or physical discovery is established by this transition.

## Lean applicability review and separate runtime interruption (2026-11-23)

At the author's request, six official Claude API reviews (Fable and Opus, three each) examined formal invariants, staleness theory, physical/control value, adversarial synthesis, TorchLean refinement and disputed mathematics. The adjudicated review is docs/paper/lean_feasibility_20261123.md; model/stop/usage/hash evidence is claude_lean_reviews_20261123.md. A separate exact SymPy checker validates the stated algebra identities without observations or model fitting. It corrected hold-versus-optimal-predictor confusion and qualified monotonic gain, information nesting and assigned-policy identification claims. No Lean proof was compiled, new mathematical originality established, empirical experiment run or active numeric method changed. The narrow candidate is a visibility/noninterference contract; existing age experiments are not duplicated.

During this review, the B.94/B.96 supervisor was found failed with PermissionError and all listed trainers gone. The queue's last record says confirmation23/46 complete; its four interrupted entries have no complete/normal-exit attestations. Artifacts and a separate failure inspection snapshot were preserved without automatic retry. The exact failed path/lock holder remains unknown; do not infer numerical failure from the abbreviated error. Current operating status and recovery prerequisites supersede earlier running observations in docs/paper/b94_status.md and HANDOVER.md.

## B.97 — compiled Lean selector and finite real-trace bridge (2026-11-23)

After the author requested implementation, registration preceded the source-bound actual TRAIN/VAL comparison. Six discrete selector/noninterference theorems compiled under pinned Lean4.36.0, using only standard propext/Quot.sound axiom dependencies. The80 fixed real queries agreed among compiled Lean, original Python and independent direct reconstruction. The first independent provenance gate failed on native/POSIX path separators; addendum1 preserved the original producer/source/failure and authorized a separate key-normalization adapter only. The independent loader, original Python comparison and native replay then passed. Coverage includes44 selected and36 absent cases; training D300/D650/D1000/S have only absent examples. No adaptive sampling followed. Sources: docs/paper/b97_lean.json, b97_lean.md and b97_lean_checks.md.

Claude source cross-review prompted stricter source/axiom gates and a separate input reconstruction. One initial paid incomplete response was lost due save ordering; its usage is unknown and disclosed, followed by one preserved completed Fable review. No raw trace was transmitted. This is a discrete specification proof plus a finite implementation bridge, not full Python/CUDA refinement, performance evidence or physical discovery. No GPU restart or model training occurred. Existing89 tests passed; records have no unsourced numbers, retaining the previously disclosed log-only entry.

## Simple physical formulations: research only (2026-11-23)

At the author's request, five official Claude API calls (two Fable, three Opus) examined diagnostic forward models, local thermal dynamics and pedestal displacement, followed by adversarial selection and a targeted mathematical correction. All five ended normally on their first attempts. The synthesis and usage/hash audit are docs/paper/physics_formulations_20261123.md/json. Independent exact SymPy checks validated ten stated algebra identities without reading or generating observations. No model fit, TEST analysis, raw-event readout or GPU restart occurred.

The bounded proposal is a five-coefficient forced first-order report-domain response, compared prospectively against its history/static controls and existing estimators. A stable fitted coefficient would not identify transport or collision physics. Displacement/thermodynamic separation and unresolved CES linewidth budgets are more direct physical questions but require additional geometry/calibration/spectra. The synthesis corrects noisy-OU shrinkage, exposure convolution, L5 median versus mean, source-specific beam normalization, and unsupported PCA/displacement interpretations. Existing paper framing and two-target/four-design reporting remain intact; future empirical work requires a separate committed registration.

## B.99 — explicit GPU continuation after metadata failure (2026-11-23)

The author requested GPU continuation while the separately registered B.98 scalar implementation proceeded. B.99 and B.94 addendum4 preceded recovery. Real Windows metadata sharing-lock checks passed without terminating a harmless timer child. A new monitor adapts only phase read/heartbeat PermissionError, records degraded telemetry and complete tracebacks, and preserves original hard deadlines/other failure behavior. The historical failing path/holder remains unproven.

Original and independent verifiers confirmed all frozen sources and completed normal-exit fits. Four incomplete directories were archived with full hashes; only those four start fresh under the original seed, not exact checkpoint/RNG continuation. Confirmation23/46 and pilot12/12 remain preserved. New one-shot hidden task B93_GPU_B94_recovery99 runs original production96. At15:41KST four trainer PIDs were present in the NVIDIA compute list; usage76percent was observed, followed by73percent/2891MiB in the recorded15:42 snapshot. Four jobs active,19 queued. Original deadline unchanged. Sources: docs/paper/b99_recovery.md/json. No predictive or physical conclusion from operational recovery.

## B.98 — numerical physical-response prototype and internal validation (2026-11-23)

Registered before fitting, implemented on CPU with explicit D1 artifact provenance and TRAIN-only normalization. M is a five-parameter forced first-order report-domain response; H its history-relaxation control and L a static anchored linear change. The twelve fits, data load, initial recurrence/isolation checks and saving completed in92.995seconds; later independent raw reconstruction/readout is additional time. All bounded tau solvers completed normally; actual source/profile/rank/conditioning evidence is retained. Source-only Fable review had one preserved max-token attempt followed by a completed bounded retry; conditional schema concerns were resolved against actual per-file shot metadata, and raw joining/support/current-CES guards were strengthened before fitting.

All four fixed representative units and seven rules passed independent raw-grid/source/feature/cluster reconstruction and direct recurrence. All registered F metrics and paired shot-cluster intervals are reported in docs/paper/b98_physics.md/json; audit details in b98_lead_checks.md. Hold differences partly reflect history relaxation, and ECEI/BES+NBI forcing adds small or unstable differences. The comparison does not isolate fast from NBI. Temporal S contains negative directions, so no automatic adoption, refit or portfolio expansion followed. Internal VAL has overlapping TRAIN clusters and small temporal cluster counts; intervals are pointwise fixed-fit descriptions, not outer generalization or identified physical parameters. Outer TEST/L5 and actual10ms deployment latency are untested in this pilot. The manuscript estimator and framing remain unchanged.

## Claude-default reasoning and gated post-evaluation planning (2026-11-23)

The author requested Claude API integration for substantive reasoning and agentic research planning after evaluation. Persisted the preference in AGENTS.md/CLAUDE.md. Committed84e0807 before registering a hidden one-shot worker. At18:03KST its process/task was observed running and waiting for the original evaluation, still in prediction. No final B.94 metrics were sent. Actual Fable evidence-read and structured-submit API tools passed a metadata-only two-call setup test; responses/usage remain local, and the substantive worker also persists exact requests.

The worker requires original normal completion, post audit and bound hashes before exposing anonymous aggregate evidence. Four bounded tool stages produce evidence review, adversarial critique, ranked follow-up plan and final revision, with no training/shell/secret access and at most16 substantive paid rounds. The deterministic original result ledger stays distinct from Claude-attributed TEST-informed exploratory proposals. Current state, failure handling and intended outputs are documented in docs/paper/posteval_claude_20261123_status.md. No experiment, manuscript claim or acceptance estimate was produced by this setup; prior evaluation remains untouched.
# B.104 matched training-budget sensitivity (2026-11-24)

Completed01:11KST: all six fits exited normally,24 predictions published,
four endpoint cells/five quantities audited independently with20,000 cluster
draws, then Fable/Opus post reviews completed. Final checkpoint binding and
all prediction hashes passed `data/.b104/lead_completion.json`.
All three FAST SHORT/LONG weight pairs are exactly equal; HISTORY1701 alone
selects a changed LONG checkpoint. Fast-channel skill was not recovered by
this extension. Fixed-initialization delta intervals are negative excluding
zero in D50; separate initialization-mixture intervals include zero in every
endpoint. Full point estimates/intervals/flags: `docs/paper/b104_budget.json/md`;
API prose plus independent final clarification: `docs/paper/b104_claude.md`.
This is one exploratory temporal unit, not an all-design TCN conclusion.
The following launch observations are historical. No new fit is running.

Author requested continuation after the audited B94 and corrected Claude plan. Registered8dd55a6 and all new sources before any fit; original data/model/numerical loop/source closures remain unchanged. Fable TRAIN/VAL and Opus adversarial design/scaffold reviews were completed; Opus generated the statistical module. One earlier large Fable code request exhausted its thinking budget with no accepted file; every attempt/usage preserved.

Four real-data prefix smoke children exited0. Observer off/on per-epoch validation and all best/final tensors were bitwise equal for both models, with checkpoint reload checks passed. Production started00:29:59KST: three HISTORY seeds and FAST1701 concurrently, two FAST seeds pending. At00:36 all active runs logged4epochs, GPU72-74% and3138MiB, no error. Six same-trajectory SHORT/LONG comparisons, not twelve independent budget fits. New3h study clock and original B94 clock are distinct. Registered scope is one previously selected temporal unit, exploratory after TEST; no across-design or physical-truth claim.

Independent monitor accepted local notifications before GPU dispatch and reports15s health/phase/error and5min progress. New prediction/readout/audit and bounded Fable/Opus interpretation follow all-six normal-exit gates automatically. No scientific outcome is yet reported. See docs/paper/b104_status.md and data/.b104 live status.

# Operational continuation after author pause/reboot (2026-11-23)

At23:31 all evaluation and research-analysis work is complete. Original Claude four stages finished23:03:47,10 calls, with delivered completion notice. Its sign/availability definitions were incomplete; a separate source-bound Opus correction finished23:29 in3 calls, total13 within16. Original draft preserved; corrected exploratory plan and exact interval-sign classifications in posteval_lead_review_20261123.md/json. Original gate/hash rechecked after response and lead_checks passed. No new training/aggregate computation. PK4.75 records conditional fixed-budget TCN interpretation, distinct from old LSTM/manuscript estimator and physical-truth claims.

At23:01 the original full final-audit/normal-completion/publication gate passed. The independent audit had verified46 confirmation fits and136 cells at22:45; an auxiliary readiness filename then blocked B.102's publish allowlist. B.103 published only audited methods JSON/md after exact artifact and audit bindings, no statistical regeneration. Normal exit0 and equality of published JSON/readout were confirmed. Actual Claude evidence-review requests/responses started23:01. Earlier stale publication-queue status caused a waiter stop with zero substantive requests, and restart occurred only after full completion. The local notifier delivered both the earlier failure and new Claude-stage notices. Audited metrics reside in docs/paper/b94_methods.json/md; interpretation and follow-up remain under bounded Claude review.

At22:43 B.102 postchecks passed without statistical regeneration. Original final audit is running under a live new supervisor/queue; original Claude waiter freshly waiting. Independent local notifier task was observed Running and its first cvmux notification actually delivered with returncode0.15s polling, immediate phase/failure notices and5min updates address the author's explicit reporting request. Only diagnostic-free external evaluation interruption permits one persisted restart; no paid Claude replay. Original audit has not yet been claimed passed. Tests89 passed and records remained zero unsourced.

At22:34 observed B.101 had stopped21:34 after136 completed cells, on a Windows/POSIX manifest-key lookup in the final markdown check. Existing computations and unaffected-content/control assertions completed before the exception; no corrected-report final audit passed yet. Claude stopped without substantive requests. Author explicitly requested automatic recovery or timely status reports. Registered B.102 performs postchecks/original audit only, with local15s liveness polling, phase/failure alerts and5min updates; one bounded diagnostic-free evaluation interruption restart, no scientific fitting or Claude paid replay. No new scientific conclusion.

At21:19, after bounded Fable implementation review and B.101/addendum1 gates, the targeted repair task and original Claude waiter were observed live.368 predictions and failed reports were preserved. Only overwritten neural marginal metrics are recalculated; unaffected-cell controls, exact preservation checks and original independent post audit remain required. Tests89 passed and records had zero unsourced numbers. This is recovery progress, not audited performance or a new scientific fit.

Follow-up21:04: final audit failed after readout; the preceding completion refers only to prediction, not accepted metrics. Neural TX and supplementary tree TX collided in the marginal-metrics dictionary for128/136 cells. Original paired skills were calculated before that overwrite but remain unverified pending audit. Claude stopped21:05 without partial-result review. B.101/addendum6 preserves the failed output and all368 prediction hashes; repairs only overwritten marginal metrics with original code/RNG while separating TREE_ keys, verifies all unaffected report content unchanged and requires original post audit. No training/inference restart or deadline extension.

At20:18 preparation ended normally, preserving344 predictions with hashes and archiving six interrupted outputs. Exactly three groups/24 outputs are pending recomputation. Live process identities/heartbeat and Running task states established evaluation-only continuation and restarted Claude waiting. Original readiness/final all-job validator, readout and post audit remain mandatory. Official Fable implementation review completed with2751 input/5984 output tokens; an initial HTTP400 attempt is separately preserved. Import-path, archive-intent and lock/validator assertions were added before the registration/execution commit ca1fba3. Tests89 passed; records have zero unsourced numbers. This operational update adds no scientific performance conclusion.

At18:24 the author pause suspended the evaluation and Claude watcher and disabled their tasks. Boot time20:06:53 and absent old process identities show that suspended memory was lost. The author subsequently requested continuation. Pilot12 and confirmation46 completions and350 prediction files were preserved. B.100/addendum5 registers an evaluation-only recovery with independent fit checks, logged complete prediction groups bound by hashes, interrupted-group preservation and original predictor/readout/post audit. Original deadline and scientific protocol remain unchanged. No performance conclusion is drawn from progress counts. Claude review requests, responses and any HTTP failures are preserved under data/.b100; no training restarts are authorized here.


# B.105: merit-first anchor TCN screening (2026-11-24)

Registered/source committed and pushed as1aee77b before any fit. Official Fable design and focused implementation reviews completed; the initial implementation review hit its output limit and remains preserved. Defects and host resolutions are recorded in data/.b105/review; no credentials, raw observations or identity sent. All89 tests and records passed.

Suite launched03:16KST. Real-data input/source/normalization/model checks passed, all64 internal-TRAIN-only specialized and rule-balanced mixture CPU trees exited0, real-prefix CUDA smoke exited0. Full longest16 TRAIN-segment forward/backward memory checks admitted four workers. Four production35-channel TCN fits on the previously fixed V1_r2_k0,V2_s1_k0,V3_q3,V4a units,seed1701, dispatched03:18:54KST. At03:19:21 GPU74%,2133MiB,no error. This is progress, no merit result or TEST outcome.

The registered pipeline waits for all clean fits and separate fit arithmetic audit, then common-row VAL resource gate against the fair specialized GP residual tree, conditional candidateTEST only if every unit passes, paired readout, independent raw-source/bootstrap/gate audit and one bounded Fable post review. Status docs/paper/b105_status.md and ignored data/.b105; watch credentials are Windows-user-DPAPI encrypted and never printed/committed. Existing22TCN/B84 mixtures remain separate; legacy LSTM+correction comparison is explicitly unavailable under verified manifests. No automatic search or broader fit allocation.

## B.105 completed: registered incumbent-relative merit readout

Completed2026-11-24 04:30KST, supervisor exit0 and delivered completion notification. Four GPU fits/64 CPU references exited normally; common-VAL gate passed in every fixed unit, so conditional TEST completed. Independent audit512 pairs/20,000 draws reproduced points, cluster/discharge intervals and gate. Root separately rebound published JSON/md to audited originals at08:24KST. No refits/new scoring were performed for this status check.

Registered statements: {"S1": {"holds": true, "quantity": "all-unit VAL resource gate, not inferential noninferiority"}, "S2": {"holds": false, "quantity": "all64 incumbent-relative TEST interval lower endpoints >0", "status": "evaluated"}, "S3": {"holds": false, "quantity": "all64 incumbent-relative TEST interval lower endpoints >-0.05; no measured operational benefit", "status": "evaluated"}}

All64 incumbent-relative TEST skill points are negative;28 cluster intervals exclude zero negatively. D10/F is negative excluding zero in every fixed unit. Conditional one-unit/one-init exploratory result: replacement merit was not established over the GP-residual incumbent; no architecture-wide inferiority or new physical conclusion. Legacy LSTM+correction comparison remains unavailable under this manifest contract. Full estimates/intervals in docs/paper/b105_merit.json/md, result in PROJECT_KNOWLEDGE.md section4.77.

Official Fable post review completed(end_turn). Original prose is preserved in b105_claude.md with root correction: API overview32cells is not the complete64 incumbent comparisons. Operational merit was not measured; gate-redesign advice is not executed and does not change original criteria. Additional scientific fits remain unallocated; current GPU0.

# B.109 completion and B.110 residual diagnostic (2026-11-24)

B109's observer completed retrieval and independent checkpoint/optimizer/history
audit: nine T4 paths stopped at the inherited patience rule, eleven completed
paths retained, twenty selected checkpoints available. See b109_fit_audit.json/md.
No final LSTM+post-correction MSE was produced by that training batch.

Author requested problem decomposition and continuation. B110 registration and
executable sources were committed/pushed as d370bd9 before CPU export or cloud
inference. CPU original/portable prefix equality, TRAIN-statistics binding,
manifest disjointness, checkpoint hashes and exact VAL row coverage passed.
The first connection had expired; official MCP reconnected to a fresh T4.
Initial diagnostic run response timed out after execution, recovered through
read-only get_cells output; no scientific launch/fit was duplicated. Delivered
private anonymous VAL bundle, verified archive SHA, inferred all four outer
LSTMs on T4, and ran the frozen cloud-only bootstrap readout. Remote exit0;
retrieved result archive hash verified. No new fits, TEST scoring, local GPU
work or Claude calls. Existing89 tests passed and record source check passed.

Independent audit110 recomputed common rows, bias/centered-MSE identity, paired
points and all cluster/discharge intervals for140 model/group cells. Public
docs/paper/b110_residuals.json/md preserve all models/groups,20000 resamples,
pointwise95% intervals and zero exclusion. Entire VAL raw LSTM/TCN35 contrasts
have positive skill excluding zero in all four designs; raw LSTM versus fair
specialized GP+fast has negative skill excluding zero in all four designs.
TCN35's loss increase versus that reference also occurs in low-change strata.
No architecture-wide, fast-specific, causal physics, final post-correction or
scenario merit conclusion. VAL checkpoints are selected; this is exploratory.

The next required work is an executable separate Colab evaluation registration
linking the twenty selected models to honest OOF corrections and all scenarios,
before allocating new neural candidates. docs/paper/b110_next_steps.md records
this order; local GPU remains paused. Current B110 artifacts are completed,
not a live waiting queue.


## B.111 complete: LSTM OOF post-correction and scenarios (2026-11-25)

Registered before execution; frozen scientific sources unchanged. Standalone Colab T4 delivery under addendum5 succeeded. Existing20 LSTMs inferred held/outer files; eight CPU HGB post fits used TRAIN-file OOF only, with no VAL/TEST fitting. All32 F cells, physical MSE/RMSE and paired cluster/discharge intervals independently reconstructed. Result source: docs/paper/b111_comparison.json/md; details and timing: docs/paper/b111_status.md. Independent audit all_pass; no local fit/GPU or Claude calls. S1/S2 not established; S3 held. All four validation designs and both post policies reported without favorable selection. Exploratory reused-TEST fixed-fit evidence; a matched comparison on unused observations could reverse the unfavorable findings.


## B.112 complete: matched scalar direct/residual learning (2026-11-25)

Pre-registered TEST-informed exploratory follow-up to B111; addenda preserve two failed exports and exact factored/native delivery on the existing B111 T4. All24MLP/eightHGB fits and32 scenario cells completed normally. Receipt-bound result independently audited: original input/split roles, TRAIN-only normalization, portable MLP and tree predictions, paired cluster/discharge arithmetic. Sources docs/paper/b112_comparison.json/md, timing/attempts b112_status.md. R1/R2/R3 not established. Every fresh-history residual/direct skill interval includes zero; matched HGB contrast has mixed direction across designs. No new estimator adoption or physical identification. A matched comparison on unused observations could reverse unfavorable conclusions. No local fits/GPU/pytest/Claude calls.


## B.113 local GPU CatBoost (2026-11-26)

Registration/source d11898f pushed before TRAIN-only smoke. RTX5060: smoke10trees/512TRAIN rows normal; independent tree replay exact. All24full GPU fits normal, all32TEST cells completed, independent audit all_pass and portable prediction max absolute difference0. No retries. Fixed1000trees,depth6,lr.03; no VAL selection. R1/R2/R3 all false.

로컬 GPU에서 동일한 기존 스칼라 입력·학습 행·가용 조건 혼합을 사용해 CatBoost 직접 회귀와 GP 잔차 회귀를 적합했다. 모든 초기화와 검증 설계를 보고했고, 입력·분할·TRAIN 가중치·모델 해시와 독립 JSON 트리 예측 재현, 전체 오차·paired 군집 및 방전 구간 계산이 통과했다. 상세 점추정과 구간은 원천 JSON과 표를 따른다.

최신 CES 조건에서 잔차형과 직접형 모두 기존 GP+fast 대비 MSE 감소율의 점추정이 모든 설계에서 음수였다. 잔차형의 무작위 파일·시간순·마지막 블록 설계에서는 군집 구간도 영을 제외하는 음수였고, 군집 분할에서는 영을 포함했다. 동일 지원 HGB 대비 일부 조건의 양의 구간은 있으나 모든 설계의 일관된 증가라는 등록 문장은 성립하지 않았다. 현행 estimator 교체 근거로 쓰지 않는다.

이는 기존 TEST를 재사용한 고정 예산·설정의 탐색 비교다. 더 큰 탐색의 성능 상한, 알고리즘 계열의 불가능성, 독립 확증 또는 실시간 지연을 입증하지 않는다. 사용하지 않은 관측에서 예산·입력·표적을 맞춘 비교가 결론을 뒤집을 수 있다. GPU 학습을 완료했고 추가 적합은 대기열에 없다. Claude 설계 검토는 인증 오류로 완료되지 않았다.

Source: docs/paper/b113_comparison.json/md; live/exit receipts data/.b113_workflow; all raw inputs/models/estimates ignored data/.b113. Tests89passed; bounded Claude request HTTP401, no completed advice. No further fits queued.


## B.114 overnight local GPU search

B114 COMPLETE / independently audited. All144full fits and selected-family32scenario cells completed; per-outer-unit VAL selection and independent numerical replay verified. Registered statements: {"R1": false, "R2": false, "R3": false}. Results: docs/paper/b114_comparison.json/md. No extra fits queued; existing estimator unchanged.

동일한 기존 스칼라 입력에서 CatBoost 설정 탐색과 잔차 신경망·구간별 선형 인코딩 신경망을 GPU로 적합했다. 각 외부 검증 설계의 내부 VAL만으로 계열별 설정과 직접·잔차형을 선택했으며 설계 간 VAL을 합치지 않았다. 전체 학습의 정상 종료 뒤 선택 모델의 TEST를 평가했고, 입력·행·학습 가중치·신경망 정규화·인코딩 분위수·학습 이력과 선택 재계산, 독립 트리·신경망 순전파 및 paired 구간 검산이 통과했다.

등록 판정은 원천 JSON의 statements를 따른다: {"R1": false, "R2": false, "R3": false}. 상세 점추정·구간·영제외와 선택 설정은 원천 표를 함께 읽는다. 기준 모델별 결과를 섞어 해석하지 않는다. 기존 TEST 재사용과 설정 선택에 조건부인 탐색 비교이며 탐색·재적합 불확실성을 구간에 포함하지 않았다. 현행 estimator를 자동 교체하지 않는다. 사용하지 않은 관측에서 예산·입력·표적을 맞춘 비교가 결론을 뒤집을 수 있다. 추가 적합은 없다.


### B114 manual editorial closeout (2026-11-26 morning)

B114 COMPLETE / independent audit passed at02:25KST2026-11-26. All144GPU fits and both selected-family32cell evaluations normal. Automated closeout failed only at record-check subprocess; manual py recordcheck and89tests pass, original failed receipt preserved. No scientific retry or further GPU work. R1/R2/R3 false; D10 GP+fast increment not established; some stale-history CatBoost cells positive. Full results docs/paper/b114_comparison.json/md.

최신 CES(D10/F)에서 선택된 CatBoost와 신경망의 GP+fast 대비 MSE 감소율 점추정은 모든 설계에서 음수였다. 두 계열 모두 무작위 파일·군집 설계의 군집 구간은 영을 포함했고, 시간순·마지막 블록 설계는 영을 제외하는 음수였다. CatBoost는 일부 묵은 이력 조건에서 양의 군집 구간을 보였으므로 이를 전체 실패로 일반화하지 않는다. 조건과 기준을 명시한 전체 표를 함께 보고하며 현행 nowcast estimator를 교체할 일관된 근거는 확립되지 않았다.

Original closeout exit1 and traceback retained under data/.b114/workflow; source/models/selection/predictions/independent audit unchanged. Manual recovery performs no fit, no new selection, no extra readout.


## Requested scenario comparison summary


B114 scenario summary: research/render_b114_scenarios.py reads the completed audited b114_comparison.json and frozen per-unit overall VAL choices -> docs/paper/b114_scenario_summary.md/png. All32GP+fast contrasts are copied from stored points/intervals; no new fit, prediction, bootstrap or TEST-based choice. Includes exact source SHA and absoluteMSE/RMSE table.

Selection is the original own-VAL minimum across families per outer unit, not the best TEST cell and not a claim of an all-history global model ranking. Scientific sources/arrays/models and original audit unchanged.


## B115 diagnostic readout and GPU resource gate


B115 resource wait: diagnostics completed with all32source checks; initial idle gate found6622MiB GPU memory occupied and no scientific fit started. PREREGISTRATION_B115_ADDENDUM1.md -> b115_budget/resume115.py waits until ORIGINALGPUdeadline; no fit retry, no other-process termination, no deadline reset. Figures docs/paper/b115_evidence.png and b115_trace.png; diagnostics b115_uncertainty.json/md. Live data/.b115/workflow/status.json and resource_probe.json.

The S/V1 original skill point stays positive after deleting any single cluster; this descriptive sensitivity is not a confidence interval or independent confirmation. Original cluster/discharge intervals and all32diagnostic cells preserved. No new model fitted at this preflight.


## B115 registered diagnostics and extended training

B115 COMPLETE / independently audited. Twelve extended-policyGPUfits and32scenario evaluations normal. Registered statements: {"R1": false, "R2": false}. Original groups/confidencelevel preserved; actual CI widths reported without forced narrowing. No further fits queued.

기존에 선택된 신경망 구조·학습 형태·초기화를 고정하고, 조기 종료를 제거한 학습 연장과 단계별 학습률 감소를 시험했다. 원래 학습 구간의 재현, 학습 전용 정규화·가중치·인코딩과 새로운 최적 체크포인트, 독립 순전파·paired 구간 검산을 통과했다. 상세 점추정·구간·영제외 여부와 실제 구간 너비비는 원천 표를 따른다. 평가 군집을 늘리거나 바꾸지 않았으며, 재학습이 독립 평가 자료를 추가한 것으로 해석하지 않는다. 기존 TEST 재사용과 체크포인트 선택에 조건부인 탐색 결과다. 사용하지 않은 관측에서 예산·입력·표적을 맞춘 비교가 결론을 뒤집을 수 있다.


## B116 temporal architecture comparison

B116 COMPLETE / independently audited. Temporal architecture comparison and input-conditioned failure analysis published. No additional fits queued.

동일한 실제 시계열 입력으로 순환 구조와 관측 도착 시 갱신 구조를 비교했다. 구조 선택에는 검증 구간만 사용했으며, 비교 기준은 모든 구간의 개별 우세가 아니라 검증 설계와 가용성 조건을 동일 가중한 평균 오차다. 현재 관측이 있는 목표만 평가하고 원래의 군집과 방전 식별자를 유지했다. 관측 나이와 빠른 진단 변화량 등 입력에서 정한 구간의 실패 특성도 보고했다. 점추정, 구간 및 영 제외 여부는 독립 검증을 마친 비교 기록에서 확인한다. 재사용한 평가 자료에 대한 탐색 결과이며 학습을 다시 수행할 때의 불확실성을 포함하지 않는다.


## B117 single LSTM training diagnostic

B117 COMPLETE / independently audited. Single fixed LSTM TRAIN/VAL diagnostic; CONVERGENCE CRITERION MET. No TEST evaluation, new GP comparison or further fit queued.

동일한 단일 LSTM을 처음부터 학습하여 기존 시간 제한 학습과 전체 학습 곡선, 검증 오차, 학습률 및 갱신 횟수를 비교했다. 등록한 수렴 기준 충족 여부와 안전 한도 종료를 구분했다. 학습 손실은 고정된 학습 표준편차로 물리 단위로 변환했다. 학습 구간은 규칙 혼합과 갱신 중 모수에 의존하고 검증은 고정 지지의 규칙별 평균이므로 두 손실의 차이는 기술적 진단이다. 검증 자료를 반복 사용한 단일 학습이며 독립 표본 일반화, 신뢰구간 또는 TEST 성능을 주장하지 않는다. 수치와 수렴 판정은 독립 감사된 `docs/paper/b117_training.md`와 JSON 및 학습 곡선에서 확인한다.


## B118 fixed LSTM evaluation

B118 COMPLETE / independently audited. Fixed B117 LSTM checkpoint evaluated without additional fitting; exploratory reused TEST comparison. No further fits queued.

충분 학습 진단에서 이미 선택한 단일 LSTM 체크포인트를 고정한 뒤 평가 자료에 전방 계산만 수행했다. 같은 지지 행에서 기존 짧은 학습 모델 및 GP와 빠른 진단을 결합한 기준과 비교했다. 조건별 결과와 동일 가중 평균의 점추정, 구간 및 영 제외 여부는 독립 감사한 비교 기록을 따른다. 구간은 고정된 학습과 선택에 조건부이며 재학습 변동을 포함하지 않는다. 평가 자료를 재사용한 탐색 결과이고 단일 검증 설계와 초기화에 한정된다. 그림의 실패 구간 특성은 입력으로 고정한 구분에 따른 기술이며 새로운 구조나 선택에 사용하지 않았다. 다른 검증 설계와 독립 관측에 대한 충분 학습 비교가 해석을 바꿀 수 있다.


## B119 fixed LSTM evaluation

B119 COMPLETE / independently audited. One registered anchored residual LSTM evaluated without additional fitting; exploratory reused TEST comparison. No further fits queued.

동일한 순환 구조와 입력을 유지하고 현재 보이는 과거 CES 값에 학습한 보정을 더하는 단일 LSTM을 비교했다. 보정 출력의 마지막 층은 영으로 초기화하여 처음에는 보이는 CES 값 또는 학습 평균을 출력한다. 독립적인 학습·검증 감사와 등록한 종료 조건 충족 뒤에만 고정 체크포인트를 평가했다. GP를 입력하거나 대체 예측으로 사용하지 않았고 새로운 후보 탐색은 수행하지 않았다. 점추정, 구간과 영 제외 여부는 독립 감사한 비교 기록을 따른다. 구간은 고정한 학습과 선택에 조건부이며 재사용한 평가 자료의 탐색 결과다. 다른 검증 설계와 사용하지 않은 관측에 대한 충분 학습 비교가 해석을 바꿀 수 있다.


## B123 causal NBI memory neural experiment started

2026-11-29. Prospective registration/source 26e5cd0 committed and pushed before actual data construction and updates. Four actual-TRAIN-prefix CUDA diagnostic instances passed finite backward, full/step/prefix/reset/save-load and independent NumPy GRU checks; fresh production raw_soft fit observed beyond25 validated epochs. The fixed16-fit four-design TRAIN/VAL queue runs hidden with full checkpoint recovery state, independent audit/publication and local completion/failure notification. No interim performance conclusion or TEST construction/scoring. Source: docs/paper/pinn_literature_design_20261129.md and ces_prediction/experiments/PREREGISTRATION_B123.md; private qualification/progress/one-start receipts data/.b123/. This is a causal physical-memory-input NN, not a thermal PDE PINN.


## B123 causal NBI memory neural ablations

B123 COMPLETE / independently audited:16 registered full-prefix GPU fits, all selected VAL outputs independently replayed with NumPy, real-time NBI convolution checks and paired intervals published in docs/paper/b123_causal_physics.json/md. No TEST constructed/scored. This is a causal NBI-memory neural model, not a thermal-field PDE PINN. Older PREPARED/RUNNING entries are historical.

Source: docs/paper/b123_causal_physics.json. All four designs, matched positive GRUs, raw/filtered power crossed with soft/age-gated corrections. Descriptive aggregate points and within-design conditional intervals must be read together; no physical coefficient identification.

filtered_hard: {"MSE_change_percent_vs_TRAIN_only_GP_fast": 24.293906550242838, "MSE_change_percent_vs_raw_soft": 14.53883094534647, "all_fits_converged": true, "descriptive_one_percent_help_gate": false, "mean_unit_rule_VAL_MSE_eV2": 60772.43227306419}

filtered_soft: {"MSE_change_percent_vs_TRAIN_only_GP_fast": 8.317697726734941, "MSE_change_percent_vs_raw_soft": -0.1835020504680318, "all_fits_converged": true, "descriptive_one_percent_help_gate": false, "mean_unit_rule_VAL_MSE_eV2": 52961.00293067325}

raw_hard: {"MSE_change_percent_vs_TRAIN_only_GP_fast": 20.41374202453181, "MSE_change_percent_vs_raw_soft": 10.963197022609506, "all_fits_converged": true, "descriptive_one_percent_help_gate": false, "mean_unit_rule_VAL_MSE_eV2": 58875.259335211435}

raw_soft: {"MSE_change_percent_vs_TRAIN_only_GP_fast": 8.516828331826698, "MSE_change_percent_vs_raw_soft": 0.0, "all_fits_converged": true, "descriptive_one_percent_help_gate": false, "mean_unit_rule_VAL_MSE_eV2": 53058.36612044911}

## B124 stable observer GPU launch and stored training diagnosis

2026-11-30. Registered source0528cb7 and unchanged-science operational recoverycbd75f3 preserve the original launch deadlines; initial source/clock failures occurred before any scientific updates and remain archived. Stored B123 history and shared/specialized GP readout were independently recomputed and published3e2f331 in docs/paper/b124_diagnostics.json/md with visually checked b124_training_diagnosis.png. This diagnosis supports plateau/late generalization deterioration rather than simple short training, without claiming a global optimizer or unique cause. All three actual64row TRAIN CUDA qualification instances passed NumPy/stream/prefix/save-load and block-versus-scalar gradient checks. First direct production GPU fit observed past42 validated epochs; the fixed12-fit four-design sequence continues to full independent audit/publication/notification with no TEST construction/scoring. New model: positive stable response plus declared exposure-readout hypothesis, not a calibrated local heat PDE.


## B124 stable observer and exposure readout

B124 COMPLETE / independently audited:12 registered full-prefix GPU fits, all selected VAL outputs independently replayed with NumPy, raw-time NBI convolution checks and shared/specialized GP paired intervals published in docs/paper/b124_observer.json/md. Stable positive scalar state and forward exposure-readout hypotheses; no calibrated thermal PDE claim. Stored-fit diagnosis in b124_diagnostics.json/md and b124_training_diagnosis.png. No TEST constructed/scored. Older PREPARED/RUNNING entries are historical.

Source: docs/paper/b124_observer.json. All four designs, matched direct positive NN, stable instantaneous state and forward-exposure-average state outputs. Descriptive aggregate points and within-design conditional intervals must be read together; no physical coefficient identification.

direct: {"MSE_change_percent_vs_TRAIN_only_GP_fast": 8.317696013467014, "MSE_change_percent_vs_direct": 0.0, "all_fits_converged": true, "descriptive_one_percent_help_gate": false, "mean_unit_rule_VAL_MSE_eV2": 52961.0020929857}

stable_exposure: {"MSE_change_percent_vs_TRAIN_only_GP_fast": 6.87718586738566, "MSE_change_percent_vs_direct": -1.3298936361259561, "all_fits_converged": true, "descriptive_one_percent_help_gate": true, "mean_unit_rule_VAL_MSE_eV2": 52256.677096522544}

stable_instant: {"MSE_change_percent_vs_TRAIN_only_GP_fast": 10.8520821080897, "MSE_change_percent_vs_direct": 2.339771051174866, "all_fits_converged": true, "descriptive_one_percent_help_gate": false, "mean_unit_rule_VAL_MSE_eV2": 54200.16828836949}

## B125 previously untried candidate preparation

B125 PREPARED (2026-11-30): author requested previously untried candidates and GPU execution. `docs/paper/b125_plan.md` inventories completed vs pending earlier directions; `PREREGISTRATION_B125.md` -> `b125_untried/` common125/data125/models125/train125/queue125/audit125. Five untried loss/head/latent-observer directions plus matched MSE GRU, four designs/one seed,24 full-prefix fits. Frozen B124 causal inputs/support and specialized/shared causal GP+fast references, pure MSE VAL selection, sufficient-learning stop, independent full VAL NumPy/filter/statistical audit -> b125_untried.json/md. Hidden single-start sequential queue, live b125_status.md and ignored data/.b125/. No TEST construction/scoring; B124 complete and untouched.

## B125 qualified GPU launch

B125 RUNNING (2026-11-30): registration/source78438c4 committed and pushed before actual-data work. All six actual64-row CUDA qualifications passed independent NumPy mean/loss formulas, Gaussian logvariance/variance gradients, full/stream/prefix/reset/padding/save-load and finite backward. Hidden sequential queue dispatched first V1_r2_k0/direct production fit; registered24fits across four designs continue under frozen sources. Live data/.b125/workflow/status.json and progress.json, public b125_status.md. No interim predictive result, no TEST; audit/publication/local completion notification queued.

## B127 observer runtime preparation

B127 PREPARED (2026-11-30): author requested a remedy for the continuous-observer runtime bottleneck. PREREGISTRATION_B127.md -> b127_observer_runtime/hybrid127.py (opt-in bulk CPU state recursion, unchanged equations/autograd) -> probe127.py (CPU-only actual TRAIN checkpoint/timing/NumPy and gradient qualification) -> b127_cpu_probe.json/md. No GPU benchmark or speedup claim in this phase; no optimizer updates, VAL/TEST scores, source modification, migration or interruption of active B125. Matched exclusive-GPU qualification is required before future adoption.

## B127 CPU-only runtime qualification

B127 CPU PHASE COMPLETE (2026-11-30): actual TRAIN batch CPU forward/backward timing, independent NumPy means and original-vs-candidate parameter gradients passed. Report docs/paper/b127_cpu_probe.json/md. Opt-in bulk CPU-recursion candidate implemented; CUDA transfer timing/equivalence is still unmeasured and no speedup is established. Active B125 continues unchanged; no production adoption, optimizer updates, VAL/TEST score or GPU interruption. Concurrent B126 kernel registration restored byte-for-byte before the B127 probe; no history rewrite.

## B125 author stop

B125 STOPPED BY AUTHOR (2026-11-30): hidden supervisor and its owned active trainer terminated on explicit stop instruction; no B125 process remains and no automatic continuation is scheduled. Five completed fits preserved; current V1 continuous observer has a validated checkpoint at epoch113. All checkpoint hashes and prior process/status evidence retained in data/.b125/workflow/author_stop.json. Active scientific sources unchanged, no final result/TEST claim.

## B125 resume1 preparation

B125 RESUME1 PREPARED (2026-11-30): author requested continuation after explicit stop. PREREGISTRATION_B125_ADDENDUM1.md -> b125_resume/common_resume125.py,resume_train125.py,queue_resume125.py,audit_resume125.py. Five completed fits preserved; partial V1 continuous observer resumes validated113 at114 with exact optimizer/scheduler/allRNG/history/counters, prior active work charged against original7200second fit cap. Only author pause excluded from original wall deadlines; no fresh fit or B127 hybrid adoption. Frozen original sources untouched. Separate resume1 archive/provenance and canonical status; original full VAL audit plus independent continuation/preservation checks before publication.

## B125 exact-state GPU continuation observed

B125 RESUME1 RUNNING (2026-11-30): registration aeb5248 and prelaunch Windows/clock correction fda59b5 pushed before optimization. Independent read-only review,101tests, frozen five-fit/checkpoint preflight and selected-best VAL replay passed. Live GPU restoration verified exact model/optimizer/scheduler/allRNG state and next epoch114; prior6198.03seconds charged against original7200second fit cap. Five completed fits remain unchanged. Hidden resume queue continues original allocation/audit/publication; no B127 hybrid adoption, no new fit or TEST. Canonical data/.b125/workflow/status.json and progress.json; resume1 logs/provenance/archive preserved.

## B125 resume1 author stop

B125 RESUME1 STOPPED BY AUTHOR: explicit stop; owned supervisor and active trainer exited, no B125 process remains, no automatic restart. Preserved16completed fits and V3_q3/observer_discrete validated epoch16 checkpoint. Stop/process/artifact hashes: data/.b125/workflow/resume1/author_stop_resume1.json; original stop and continuation receipts retained. No final audit or GP-relative conclusion.

## B125 resume2 preparation

B125 RESUME2 PREPARED (2026-12-01): author resumed after second stop. PREREGISTRATION_B125_ADDENDUM2.md -> new b125_resume2/common_resume125.py,resume_train125.py,queue_resume125.py,audit_resume125.py. Preserve16completed fits; restore V3 discrete observer validated16 at17 with full optimizer/scheduler/allRNG/history and prior time charged from original log creation through stop receipt. Original scientific sources and resume1 remain unchanged; no hybrid adoption. Both continuation proofs and original full VAL independent audit required before publication. Live resume2 workflow mirrors canonical status; no TEST or additional scientific fits.

## B127 CUDA qualification preparation

B127 CUDA QUALIFICATION PREPARED (2026-12-01): author conditionally authorized acceleration. PREREGISTRATION_B127_ADDENDUM1.md -> b127_observer_runtime/gpu_probe127.py -> exclusive actual TRAIN matched original-CUDA/hybrid output, gradient, AdamW-step, stream/prefix/padding/save-load/NumPy and synchronized timing across three fixed cases -> b127_cuda_probe.json/md. No production updates; B125 remains stopped until qualification and conditional operational registration. Numerical equivalence has finite tolerances, not bitwise or long-training identity.

## B127 corrected CUDA qualification preparation

B127 CUDA2 PREPARED (2026-12-01): independent review stopped cuda1 before eligibility due possible shared optimizer step-state aliasing and incomplete state/deadline checks. ADDENDUM2 -> new gpu_probe2_127.py deep-copies each diagnostic optimizer state, compares full/stream/two-prefix final states, and enforces owned one-hour boundary. Original source and interruption receipt preserved; no production fit/update or result adopted. Same fixed three actual TRAIN cases, numerical tolerances and >=1.20 all-case speed gate. Artifacts data/.b127/cuda2; final b127_cuda_probe.json/md only after corrected clean exit.

## B125 qualified hybrid operational adoption

B125 QUALIFIED HYBRID PREPARED (2026-12-01): author requested applying numerically equivalent acceleration. B127 corrected three-case CUDA/hybrid checks passed with identical observed outputs, finite-tolerance gradients/AdamW/state checks and positive measured speed ratios. Original all-case20percent gate remains FALSE (continuous about1.17); B125 ADDENDUM3 explicitly records post-timing author-authorized adoption, not that gate success. New b125_hybrid_resume common/resume_train/fresh_hybrid/queue/audit adapters preserve16fits, restore V3discrete16at17, use hybrid only for remaining4observer fits, original GPU for remaining4GRU fits. Both continuation proofs and frozen independent full VAL audit required; no TEST. Prior pause2/runtime/recovery count against inherited overall boundary, no wall-budget extension. Pending resume2 original-backend adapter never launched.

## B125 qualified hybrid GPU continuation observed

B125 QUALIFIED HYBRID RUNNING (2026-12-01): ADDENDUM3/source7d42bd8 and prelaunch raw/canonical-report correction7d5c5bc pushed before production updates. Actual three-case CUDA/CPU-recursion qualification clean exit0, original all-case20percent speed gate remains false; user-authorized post-timing adoption explicitly registered. Live restored model/optimizer/scheduler/allRNG equality passed for V3 discrete checkpoint16, next17;16completed fits preserved, hidden remaining8-fit queue running. Observed synchronized batch speedups1.65/1.17/1.99 are not whole-fit promises or bitwise-long-trajectory guarantees. Original/full independent NumPy and two continuation audits plus backend provenance required before publication. Live canonical workflow/status.json and progress.json, detailed workflow/hybrid_resume1. No TEST.


## B129 audited causal GP anatomy

### 4.88 인과 GP 평균과 고속 보정의 저장 결과 해부 (B.129; `docs/paper/b129_gp_anatomy.md`)

같은 허용 CES 이웃과 저장 VAL 행에서 GP 평균의 되돌림·기울기 성분, 고정 가중치의 평균 변형, 고속 보정 및 저장 LSTM 예측을 분리했다. 새 모델 fit이나 TEST 예측·채점은 없다. 아래 수치와 판정은 결과 JSON에서 생성했다. 네 설계를 동등하게 보고하며, 표본 문턱 미달은 NOT READ로 남긴다. Part K는 기존 단일 selection-VAL 모집단이라 네 검증 설계는 NOT RUN이고, LSTM 서술은 저장 예측이 있는 무작위 설계만 가능해 다른 설계는 NOT RUN이다.

| 진술 | 설계 | 점추정 | 95% 구간 | 영 제외 | 상태 |
|---|---|---:|---|---|---|
| C1 | V1_r2_k0 | +16.9793 | [+6.0597, +26.5729] | yes | HOLDS |
| C1 | V2_s1_k0 | +5.4627 | [-6.6223, +15.6070] | no | NULL |
| C1 | V3_q3 | - | - | - | NOT READ |
| C1 | V4a | - | - | - | NOT READ |
| C2 | V1_r2_k0 | -6.1179 | [-13.5137, +3.5464] | no | NULL |
| C2 | V2_s1_k0 | -4.3350 | [-9.5531, +1.1845] | no | NULL |
| C2 | V3_q3 | - | - | - | NOT READ |
| C2 | V4a | - | - | - | NOT READ |
| C3 | V1_r2_k0 | +62.8712 | [+38.5202, +96.7843] | yes | HOLDS |
| C3 | V2_s1_k0 | +74.3737 | [+42.0151, +119.4205] | yes | HOLDS |
| C3 | V3_q3 | - | - | - | NOT READ |
| C3 | V4a | - | - | - | NOT READ |
| C4 | V1_r2_k0 | -0.2592 | [-0.3099, -0.2132] | yes | GRID_BEYOND_TX |
| C4 | V2_s1_k0 | -0.2752 | [-0.3329, -0.2155] | yes | GRID_BEYOND_TX |
| C4 | V3_q3 | -0.3418 | [-0.4016, -0.2187] | yes | GRID_BEYOND_TX |
| C4 | V4a | -0.2789 | [-0.3435, -0.2030] | yes | GRID_BEYOND_TX |
| C5 | V1_r2_k0 | -0.4761 | [-0.6129, -0.3199] | yes | DOES NOT HOLD |
| C5 | V2_s1_k0 | -0.5685 | [-0.7398, -0.3965] | yes | DOES NOT HOLD |
| C5 | V3_q3 | -0.4864 | [-0.5680, -0.2656] | yes | DOES NOT HOLD |
| C5 | V4a | -0.5813 | [-0.6534, -0.4846] | yes | DOES NOT HOLD |
| C6 | V1_r2_k0 | -0.0030 | [-0.0073, +0.0018] | no | NULL |
| C6 | V2_s1_k0 | -0.0026 | [-0.0055, +0.0017] | no | NULL |
| C6 | V3_q3 | -0.0041 | [-0.0094, +0.0090] | no | NULL |
| C6 | V4a | -0.0049 | [-0.0083, +0.0029] | no | NULL |
| C5_D300 | V1_r2_k0 | -0.4442 | [-0.6836, -0.2479] | yes | DOES NOT HOLD |
| C5_D300 | V2_s1_k0 | -0.2767 | [-0.5089, -0.1404] | yes | DOES NOT HOLD |
| C5_D300 | V3_q3 | -0.3793 | [-0.6356, -0.0827] | yes | DOES NOT HOLD |
| C5_D300 | V4a | -0.6018 | [-0.6804, -0.5419] | yes | DOES NOT HOLD |
| C6_D300 | V1_r2_k0 | -0.0021 | [-0.0264, +0.0169] | no | NULL |
| C6_D300 | V2_s1_k0 | +0.0184 | [+0.0028, +0.0378] | yes | HOLDS |
| C6_D300 | V3_q3 | +0.0192 | [+0.0020, +0.0457] | yes | HOLDS |
| C6_D300 | V4a | +0.0040 | [-0.0035, +0.0212] | no | NULL |

C1은 국소 평균 쪽 당김 방향의 오차, C2는 그 행에서 TX 보정의 부호, C3은 기울기 연장 방향의 오차다. C4는 정답을 이용한 행별 격자 사후 선택과 TX의 차이이며, 온라인에서 달성한 성능이 아니다. C5와 C6은 각각 마지막 관측값을 사전 평균으로 놓는 변형과 GLS 평균 변형의 원 GP 대비 skill이다. 평균 변형은 원래 길이척도·잡음·가중치를 고정한 서술이며 새 평균 아래 likelihood를 다시 최적화한 모델이 아니다. TX 대비 결과와 커널별 dt 판독, LSTM 층별 표는 원 보고서에서 함께 읽는다.

독립 검산은 공개한 범위의 가중치 산술·성분 항등식·점추정·일부 구간 및 저장 LSTM 행 대응을 확인했다. 이웃 선택·행별 모수 선택은 동결 캐시와 원래 저장 GP의 재현 gate에 의존하고 모든 구간을 독립 재계산한 것은 아니다. 재사용 VAL에 조건부인 탐색 결과이며, 학습 부족·과적합·물리적 진단 원인 하나로 전체 오차를 설명하지 않는다. 다른 캠페인에서 사전 고정한 인과 선택이나 새 평균 아래 재최적화한 모델의 독립 대조가 이 해석을 바꿀 수 있다.

## B125 author stop before direction revision

Operational receipt only; full independent model audit NOT RUN. Complete fits: 23/24. Validated partial epoch: 1. All saved checkpoints and source receipts retained, no automatic restart. See docs/paper/b125_status.md.


## B130 fixed activity clock, completed and independently replayed

### 4.89 활동도 시간 metric과 사전 평균의 고정 GP 대조 (B.130; `docs/paper/b130_activity_clock.md`)

실제 스냅샷의 TRAIN 전용 정규화·활동도 척도와 고정 강도로 시간 좌표만 바꿨다. 원 GP의 행별 모수·허용 이웃을 유지하며 원 시간, 같은 TRAIN 총 증가량의 상수 시간, 활동도 시간을 국소 평균 및 마지막 CES 사전 평균과 교차했다. 모든 설계와 가용 조건을 동등하게 읽고 저장 GP+fast를 같은 행에서 대조했다. K10은 NOT RUN이고 TEST 예측·채점, NN 학습, 새 잔차 트리 fit은 없다. 아래 값은 결과 JSON에서 생성한 MSE 변화율이며, 음수는 감소·양수는 증가다.

| 범위 | 대조 | MSE 변화 % | 95% 구간 | 영 제외 |
|---|---|---:|---|---|
| all | Ga_vs_G0 | +1.0996 | [+0.4729, +1.7935] | yes |
| all | Ga_vs_Gc | -0.1192 | [-0.2611, -0.0224] | yes |
| all | Ha_vs_H0 | -0.2340 | [-0.2974, -0.1521] | yes |
| all | Ha_vs_Hc | -0.0113 | [-0.0176, -0.0027] | yes |
| all | Ga_vs_TX | +48.4853 | [+29.4060, +90.1763] | yes |
| all | Ha_vs_TX | +101.8126 | [+83.4465, +138.7171] | yes |
| V1_r2_k0 | Ga_vs_G0 | +1.7182 | [+0.9689, +2.4095] | yes |
| V1_r2_k0 | Ga_vs_Gc | -0.0663 | [-0.2758, +0.2246] | no |
| V1_r2_k0 | Ha_vs_H0 | -0.1604 | [-0.2508, -0.0907] | yes |
| V1_r2_k0 | Ha_vs_Hc | -0.0094 | [-0.0297, +0.0158] | no |
| V1_r2_k0 | Ga_vs_TX | +72.1227 | [+41.6144, +107.1635] | yes |
| V1_r2_k0 | Ha_vs_TX | +144.2150 | [+106.6894, +182.6655] | yes |
| V2_s1_k0 | Ga_vs_G0 | +1.7544 | [+0.4108, +2.7617] | yes |
| V2_s1_k0 | Ga_vs_Gc | -0.1549 | [-0.3064, -0.0025] | yes |
| V2_s1_k0 | Ha_vs_H0 | -0.1212 | [-0.2581, -0.0073] | yes |
| V2_s1_k0 | Ha_vs_Hc | -0.0117 | [-0.0211, +0.0004] | no |
| V2_s1_k0 | Ga_vs_TX | +84.3261 | [+40.1979, +135.7523] | yes |
| V2_s1_k0 | Ha_vs_TX | +127.1327 | [+91.6493, +163.7247] | yes |
| V3_q3 | Ga_vs_G0 | +0.8052 | [+0.1092, +2.3563] | yes |
| V3_q3 | Ga_vs_Gc | -0.1258 | [-0.3631, -0.0340] | yes |
| V3_q3 | Ha_vs_H0 | -0.3421 | [-0.4459, -0.1695] | yes |
| V3_q3 | Ha_vs_Hc | -0.0172 | [-0.0205, -0.0132] | yes |
| V3_q3 | Ga_vs_TX | +33.5653 | [+4.0416, +147.8057] | yes |
| V3_q3 | Ha_vs_TX | +76.9966 | [+51.2878, +176.7063] | yes |
| V4a | Ga_vs_G0 | +0.2382 | [+0.0051, +0.4332] | yes |
| V4a | Ga_vs_Gc | -0.1224 | [-0.3164, -0.0633] | yes |
| V4a | Ha_vs_H0 | -0.3021 | [-0.3836, -0.2114] | yes |
| V4a | Ha_vs_Hc | -0.0081 | [-0.0148, +0.0003] | no |
| V4a | Ga_vs_TX | +23.3730 | [+15.8672, +31.2348] | yes |
| V4a | Ha_vs_TX | +79.9277 | [+63.6536, +97.8631] | yes |
| all_D10 | Ga_vs_G0 | +2.2668 | [+0.0680, +5.9415] | yes |
| all_D10 | Ga_vs_Gc | -0.2139 | [-1.4684, +0.5293] | no |
| all_D10 | Ha_vs_H0 | -2.2252 | [-2.5064, -1.8329] | yes |
| all_D10 | Ha_vs_Hc | -0.0597 | [-0.1101, +0.0229] | no |
| all_D10 | Ga_vs_TX | +23.8755 | [+16.6194, +38.3727] | yes |
| all_D10 | Ha_vs_TX | +81.9138 | [+71.5333, +99.3671] | yes |

G0/Gc/Ga는 원래 국소 평균 아래 원 시간·상수 시간·활동도 시간이고, H0/Hc/Ha는 마지막 CES 사전 평균 아래 같은 시간 대조다. TX는 저장한 인과 GP와 고속 진단 잔차 부스팅이다. 전체 및 설계별 값은 조건별 MSE를 동일 가중한 뒤 비를 구한다. 같은 군집을 여러 설계가 공유하므로 공동 군집 가중치를 사용하며 빈 cell 재추출 수를 원 JSON에 보고했다. 구간은 고정한 선택·자료에 조건부이고 재학습·선택 불확실도 및 다중 비교 보정을 포함하지 않는다.

두 활동도 후보 모두 등록한 전체 진행 조건을 충족하지 못해 기존 TX를 교체하지 않는다. 상수 시간 대비 감소만으로 원 GP나 TX 대비 감소라고 읽지 않는다. 고정 모수·고정 활동도 강도의 단독 GP 실험이며, 새 좌표에서 모수를 다시 선택하거나 보정 트리를 다시 학습한 모델의 결과가 아니다. 같은 활동도 요약을 제공한 트리 대조도 NOT RUN이다. 따라서 전체 비정상 GP 계열·물리 법칙의 한계나 방법론적 독창성을 판정하지 않는다. 사용하지 않은 자료에서 사전 고정한 활동도와 모수·잔차 통제를 갖춘 대조가 이 한정을 바꿀 수 있다.

첫 독립 검산은 채널 수 변수를 이웃 배열로 덮어쓴 구현 오류로 중단됐다. 원래 결과·예측·구간과 실패 로그를 보존하고 추가 등록한 변수명 교정 어댑터로 전체 행을 다시 검산했다. 독립 경로는 정규화·clock·전체 VAL 예측·MSE 점추정을 확인했지만 bootstrap 구간·진행 gate 및 원 이웃·모수 선택 자체를 독립 재계산하지 않았다. producer JSON의 PENDING 표시는 원본 보존을 위해 유지하며 별도 검산 기록의 원본 hash 결합으로 전체 통과를 확인한다.


## B131 registered GPU qualification and launch

B131 RUNNING / actual qualified GPU GP stage: registration820bf07 pushed before qualification. Real TRAIN512queries: exact selected grid indices, CPU/GPU mean max difference2.16005e-12eV, variance max difference1.81899e-10eV2; batch median speed ratio1.68891. Timing is qualification-batch only, not full-workflow speed. Frozen causal GP mean replay and raw variance are running on the authorized GPU; the GPU child exits before96CPU HGB OOF fits. No final MSE claim; independent tree/gate/all-interval audit follows. No TEST, no B125/B128 resume, no automatic retry/follow-up. Live data/.b131/progress.json and data/.b131_operator/status.json; scientific sources and registrations frozen. Claude review request returned HTTP401, no advice received.


## B131 TRAIN-cluster OOF residual gates, independently checked

### 4.90 TRAIN 교차 예측 기반 GP+fast 잔차 게이트 (B.131; `docs/paper/b131_residual_gate.md`)

조건별 및 공유 규칙 GP+fast를 각각 동결하고 원 모델 재현, 상수 축소, 관측 나이, 원 GP 잠재분산, 나이와 이력 분산, 나이와 GP 분산 게이트를 비교했다. 게이트는 내부 TRAIN 군집 교차 예측으로만 구했고 VAL에서 고르지 않았다. 기존 부스팅 모수와 입력 정의는 유지했다. 다음 표는 결과 JSON에서 생성한 MSE 변화율이며 음수는 감소·양수는 증가다. 모든 설계·조건 및 다른 대조는 원 보고서에 싣고 K10·L5·TEST는 NOT RUN이다.

| Regime | Scope | Contrast | MSE 변화 % | 95% 구간 | 영 제외 |
|---|---|---|---:|---|---|
| specialized | all | constant_vs_raw | -0.7401 | [-2.0463, +1.9549] | no |
| specialized | all | age_vs_raw | -0.6706 | [-1.9309, +1.9955] | no |
| specialized | all | age_vs_constant | +0.0700 | [-0.0319, +0.1589] | no |
| specialized | all | variance_vs_raw | -0.4443 | [-1.5064, +1.7181] | no |
| specialized | all | age_variance_vs_raw | -0.4872 | [-1.5465, +1.7703] | no |
| specialized | all | variance_vs_age | +0.2278 | [-0.3962, +0.4873] | no |
| specialized | all | age_variance_vs_age | +0.1846 | [-0.3459, +0.4315] | no |
| specialized | all | age_variance_vs_age_dispersion | -0.0300 | [-0.0759, +0.0068] | no |
| specialized | all | age_variance_vs_constant | +0.2548 | [-0.3335, +0.5382] | no |
| specialized | all | raw_vs_GP | -31.9127 | [-46.6419, -22.3272] | yes |
| specialized | all_D10 | age_variance_vs_raw | +0.1835 | [-0.1370, +0.8822] | no |
| specialized | V1_r2_k0 | age_variance_vs_raw | +0.5967 | [-0.2677, +1.4845] | no |
| specialized | V1_r2_k0 | age_variance_vs_age | +0.1717 | [-0.1463, +0.4667] | no |
| specialized | V1_r2_k0 | age_variance_vs_age_dispersion | +0.0052 | [-0.0302, +0.0414] | no |
| specialized | V2_s1_k0 | age_variance_vs_raw | +2.5402 | [+0.8653, +4.2961] | yes |
| specialized | V2_s1_k0 | age_variance_vs_age | -0.0548 | [-0.3167, +0.2007] | no |
| specialized | V2_s1_k0 | age_variance_vs_age_dispersion | -0.1145 | [-0.2432, +0.0244] | no |
| specialized | V3_q3 | age_variance_vs_raw | -2.1070 | [-3.7549, +3.0532] | no |
| specialized | V3_q3 | age_variance_vs_age | +0.5373 | [-0.6674, +0.9877] | no |
| specialized | V3_q3 | age_variance_vs_age_dispersion | +0.0076 | [-0.0680, +0.0394] | no |
| specialized | V4a | age_variance_vs_raw | -1.8166 | [-3.5846, +0.5829] | no |
| specialized | V4a | age_variance_vs_age | +0.0900 | [-0.4032, +0.4937] | no |
| specialized | V4a | age_variance_vs_age_dispersion | -0.0230 | [-0.0645, +0.0098] | no |
| mixture | all | constant_vs_raw | -1.0766 | [-2.3702, +1.3918] | no |
| mixture | all | age_vs_raw | -0.9620 | [-2.2264, +1.4368] | no |
| mixture | all | age_vs_constant | +0.1158 | [+0.0123, +0.3140] | yes |
| mixture | all | variance_vs_raw | -1.0951 | [-2.3739, +1.4023] | no |
| mixture | all | age_variance_vs_raw | -1.1026 | [-2.3472, +1.3595] | no |
| mixture | all | variance_vs_age | -0.1344 | [-0.3223, +0.0455] | no |
| mixture | all | age_variance_vs_age | -0.1420 | [-0.2348, +0.0031] | no |
| mixture | all | age_variance_vs_age_dispersion | -0.0685 | [-0.1047, -0.0233] | yes |
| mixture | all | age_variance_vs_constant | -0.0263 | [-0.1729, +0.2836] | no |
| mixture | all | raw_vs_GP | -30.5715 | [-46.8648, -20.6669] | yes |
| mixture | all_D10 | age_variance_vs_raw | -0.3856 | [-1.1561, +0.8404] | no |
| mixture | V1_r2_k0 | age_variance_vs_raw | +0.2997 | [-0.4179, +0.8948] | no |
| mixture | V1_r2_k0 | age_variance_vs_age | +0.0568 | [-0.2710, +0.3306] | no |
| mixture | V1_r2_k0 | age_variance_vs_age_dispersion | -0.0095 | [-0.0353, +0.0137] | no |
| mixture | V2_s1_k0 | age_variance_vs_raw | +2.3749 | [+0.8463, +3.9607] | yes |
| mixture | V2_s1_k0 | age_variance_vs_age | -0.0342 | [-0.3372, +0.3045] | no |
| mixture | V2_s1_k0 | age_variance_vs_age_dispersion | -0.0920 | [-0.2333, +0.0361] | no |
| mixture | V3_q3 | age_variance_vs_raw | -2.6054 | [-3.9263, +1.4104] | no |
| mixture | V3_q3 | age_variance_vs_age | -0.2572 | [-0.4583, +0.4978] | no |
| mixture | V3_q3 | age_variance_vs_age_dispersion | -0.0028 | [-0.0498, +0.0437] | no |
| mixture | V4a | age_variance_vs_raw | -3.0159 | [-5.7088, +0.8418] | no |
| mixture | V4a | age_variance_vs_age | -0.2459 | [-0.3776, -0.1365] | yes |
| mixture | V4a | age_variance_vs_age_dispersion | -0.1375 | [-0.2061, -0.0428] | yes |

등록한 전체 진행 조건:

- specialized: {"D10_one_percent_noninferiority": true, "MSE_vs_raw": false, "continue_candidate": false, "variance_increment_over_age": false, "variance_increment_over_dispersion": false}
- mixture: {"D10_one_percent_noninferiority": true, "MSE_vs_raw": false, "continue_candidate": false, "variance_increment_over_age": false, "variance_increment_over_dispersion": true}

원 GP 분산은 보정된 관측 잡음이나 참 온도 불확실도가 아니라 게이트 입력이다. 나이와 이력 분산의 대조를 함께 읽어 변동 폭·계수 수 증가와 구분하며, 상수만 효과가 있으면 불확실성 결합의 효과라고 부르지 않는다. 두 regime은 별도 기준선이며 서로의 학습 예산이 같은 모델이라고 해석하지 않는다. 구간은 고정한 학습·선택에 조건부이고 재학습·게이트 추정·선택 불확실도와 다중 비교 보정을 포함하지 않는다.

독립 검산은 저장 게이트 식·구간·판정을 다시 계산하고 전체 VAL의 실제 HGB 노드를 별도 순회했다. OOF 트리와 원 GP 분산은 등록된 실제 표본에서 대조했고, producer의 원 GP 평균 재현은 필요한 전체 행을 확인했다. 기존 fast-feature 정의는 재사용해 독립 재구현하지 않았다. 교차 학습 모델과 전체 TRAIN 모델의 보정 분포가 다를 수 있고 반복 사용한 VAL의 탐색적 결과다. 사전 고정한 보정 절차를 사용하지 않은 관측에 적용한 대조가 이 결과를 뒤집을 수 있다.


## B132 registered scenario-risk training started

B132 RUNNING: registration/source0d538e7 pushed before actual calculations. Original pooled100frozen VAL replay and K10 TRAIN allowed-history qualification passed for the first design; observed completed fits 11/28. Same CPU HGB engine, original seven-condition score unchanged, added held-condition K10 and matched-row8scenario scores; raw/weighted/normalized targets and100/700tree capacity controls all fixed. No final performance statement; all fits, fixed readout and independent profile/tree/K10/interval audit follow automatically. Sources/registration frozen; no TEST/L5, no B125/B128 resume. Live data/.b132/progress.json and data/.b132_operator/status.json, plan docs/paper/b132_plan.md. Preserve other sessions changes; no automatic scientific retry.


## B132 scenario-risk residual training, independently checked

### 4.91 시나리오 위험 척도를 반영한 GP 잔차 재학습 (B.132; `docs/paper/b132_scenario_scale.md`)

기존 GP와 입력·자료 처리를 유지하고 TRAIN에서만 관측 나이별 GP 잔차 위험을 구했다. 원 학습, 손실 가중, 표적/출력 정규화를 고정한 두 트리 예산에서 비교했다. 원래 공유 모델 재학습은 원 저장 VAL을 재현해야 했다. 모든 설계를 동등하게 보고하며, 다음 수치는 결과 JSON에서 생성한 MSE 변화율이다. 음수는 감소·양수는 증가다.

| Scope | Contrast | MSE 변화 % | 95% 구간 | 영 제외 |
|---|---|---:|---|---|
| all7 | normalized100_vs_mixture100 | -0.5361 | [-1.4402, -0.0635] | yes |
| all7 | normalized700_vs_mixture700 | -1.0297 | [-2.3353, -0.4239] | yes |
| all7 | normalized100_vs_specialized100 | +1.4231 | [-2.0152, +3.2356] | no |
| all7 | normalized700_vs_specialized100 | +0.9549 | [-3.0343, +3.1798] | no |
| all8 | normalized100_vs_mixture100 | -0.5227 | [-1.3348, -0.0735] | yes |
| all8 | normalized700_vs_mixture700 | -1.0232 | [-2.2483, -0.4657] | yes |
| all8 | normalized100_vs_specialized100 | +2.4243 | [-1.0508, +5.1649] | no |
| all8 | normalized700_vs_specialized100 | +2.2139 | [-1.9858, +5.0028] | no |
| matched8 | normalized100_vs_mixture100 | -0.6425 | [-1.7419, -0.0781] | yes |
| matched8 | normalized700_vs_mixture700 | -0.9141 | [-2.0482, -0.2495] | yes |
| matched8 | normalized100_vs_specialized100 | +0.4150 | [-2.4636, +3.5294] | no |
| matched8 | normalized700_vs_specialized100 | +0.4759 | [-3.3615, +3.6894] | no |
| K10 | normalized100_vs_mixture100 | -0.4182 | [-1.6404, +0.7097] | no |
| K10 | normalized700_vs_mixture700 | -0.9737 | [-2.7406, +0.1809] | no |
| K10 | normalized100_vs_specialized100 | +10.8904 | [+0.3639, +30.2527] | yes |
| K10 | normalized700_vs_specialized100 | +12.8608 | [+0.4942, +34.6988] | yes |
| D10 | normalized100_vs_mixture100 | -2.8816 | [-3.6281, -1.4807] | yes |
| D10 | normalized700_vs_mixture700 | -4.9913 | [-6.0354, -3.1883] | yes |
| D10 | normalized100_vs_specialized100 | +2.1084 | [-1.8136, +4.8458] | no |
| D10 | normalized700_vs_specialized100 | +0.9747 | [-1.9355, +2.8294] | no |
| V1_r2_k0_7 | normalized100_vs_mixture100 | -0.0416 | [-1.0967, +0.7807] | no |
| V1_r2_k0_7 | normalized700_vs_mixture700 | -0.4106 | [-2.1832, +0.8730] | no |
| V1_r2_k0_7 | normalized100_vs_specialized100 | +1.4411 | [-1.1361, +4.0807] | no |
| V1_r2_k0_7 | normalized700_vs_specialized100 | -1.8748 | [-5.5001, +1.1916] | no |
| V2_s1_k0_7 | normalized100_vs_mixture100 | -0.1228 | [-0.7649, +0.6175] | no |
| V2_s1_k0_7 | normalized700_vs_mixture700 | +0.0739 | [-1.1480, +1.5699] | no |
| V2_s1_k0_7 | normalized100_vs_specialized100 | +2.9493 | [+0.2885, +5.5062] | yes |
| V2_s1_k0_7 | normalized700_vs_specialized100 | -1.7176 | [-4.5040, +1.8703] | no |
| V3_q3_7 | normalized100_vs_mixture100 | -2.5916 | [-4.5071, -0.5250] | yes |
| V3_q3_7 | normalized700_vs_mixture700 | -3.9510 | [-7.6513, -2.6177] | yes |
| V3_q3_7 | normalized100_vs_specialized100 | -0.0117 | [-5.0205, +1.8325] | no |
| V3_q3_7 | normalized700_vs_specialized100 | +3.7115 | [-2.3299, +5.5216] | no |
| V4a_7 | normalized100_vs_mixture100 | +0.4659 | [-1.4204, +1.3338] | no |
| V4a_7 | normalized700_vs_mixture700 | +0.2572 | [-1.6947, +0.9980] | no |
| V4a_7 | normalized100_vs_specialized100 | +1.5165 | [-3.1280, +5.2420] | no |
| V4a_7 | normalized700_vs_specialized100 | +2.2172 | [-4.8474, +7.2310] | no |
| V1_r2_k0|K10 | normalized100_vs_mixture100 | +0.5907 | [-1.4586, +2.3255] | no |
| V1_r2_k0|K10 | normalized700_vs_mixture700 | -0.8202 | [-3.2777, +1.2035] | no |
| V1_r2_k0|K10 | normalized100_vs_specialized100 | +15.6870 | [-3.0270, +47.4272] | no |
| V1_r2_k0|K10 | normalized700_vs_specialized100 | +18.5456 | [-3.7786, +56.9838] | no |
| V2_s1_k0|K10 | normalized100_vs_mixture100 | +0.7118 | [-1.1290, +2.0317] | no |
| V2_s1_k0|K10 | normalized700_vs_mixture700 | +1.6336 | [-1.5007, +4.9518] | no |
| V2_s1_k0|K10 | normalized100_vs_specialized100 | +26.0436 | [-2.1373, +68.4621] | no |
| V2_s1_k0|K10 | normalized700_vs_specialized100 | +30.0429 | [-2.3371, +79.0226] | no |
| V3_q3|K10 | normalized100_vs_mixture100 | +0.1738 | [-1.6723, +2.2075] | no |
| V3_q3|K10 | normalized700_vs_mixture700 | -1.5257 | [-5.8434, -0.3529] | yes |
| V3_q3|K10 | normalized100_vs_specialized100 | +5.3757 | [-2.0463, +29.4741] | no |
| V3_q3|K10 | normalized700_vs_specialized100 | +9.0081 | [+2.2605, +31.5480] | yes |
| V4a|K10 | normalized100_vs_mixture100 | -2.2728 | [-3.2471, -0.9861] | yes |
| V4a|K10 | normalized700_vs_mixture700 | -2.7633 | [-4.2500, -1.6735] | yes |
| V4a|K10 | normalized100_vs_specialized100 | +2.3012 | [-0.8954, +16.8430] | no |
| V4a|K10 | normalized700_vs_specialized100 | +1.3503 | [-5.6108, +19.3092] | no |

등록한 진행 조건:

- normalized100: {"D10_one_percent_noninferiority": false, "K10_transfer_improvement": false, "continue_candidate": false, "improves_original_specialists": false, "improves_same_budget_shared": true}
- normalized700: {"D10_one_percent_noninferiority": false, "K10_transfer_improvement": false, "continue_candidate": false, "improves_original_specialists": false, "improves_same_budget_shared": true}

all7은 이전 일곱 조건 점수를 유지한다. all8은 고정 B78 지원 행의 K10을 추가한 다른 조건 평균이므로 이전 점수의 개선으로 직접 읽지 않는다. matched8은 각 설계 안에서 여덟 조건의 공통 행을 사용한다. K10은 공유 후보와 척도 학습에서 제외했으며, K10으로 별도 학습한 specialist 참고 모델과 구분한다. 조건별·같은 예산의 공유 모델·손실 가중만의 대조와 모든 원 지원 행/공통 행 결과는 원 보고서에 함께 싣는다.

많은 트리의 공유 모델은 기존 전문가들의 명목상 총 트리 수 대조이며 계산량·함수 공간까지 같다는 뜻이 아니다. 척도는 관측 잡음이나 수송 법칙의 측정값이 아닌 경험적 학습/출력 전처리다. 구간은 동결 학습과 반복 사용한 VAL에 조건부이며 재학습·척도 추정·선택 불확실도와 다중 비교 보정을 포함하지 않는다. TEST와 L5는 NOT RUN이다.

독립 경로는 TRAIN 척도, 원 지원 행과 공통 행, 모든 VAL 트리/출력/점수·구간·판정을 확인했다. K10 과거 관측과 원 GP는 등록한 실제 표본에서 따로 재구성했다. 기존 fast-feature 정의와 HGB 훈련 최적화 자체를 독립 재구현한 것은 아니다. 미사용 관측에서 같은 척도와 정보·예산을 고정한 비교가 이 결과를 뒤집을 수 있다. 원고 추정기와 본문 수치를 자동 변경하지 않는다.


## 4.92 B133: frozen recursive operation

Exploratory reused VAL; frozen full-prefix recursive operation; F/L5 report-derived targets; no TEST or model updates.

Four validation designs reported; no model fit or new TEST. Sources: docs/paper/b133_recursive.json/md and b133_checks.md.
The following fixed contrast is LSTM feedback versus GPfast feedback, F, free3000/all; negative is smaller MSE.

| Design | MSE change % | 95% interval | Excludes zero |
|---|---:|---|---|
| V1_r2_k0 | -50.9192 | [-68.5117, -26.2657] | True |
| V2_s1_k0 | -61.3922 | [-78.7593, -31.7185] | True |
| V3_q3 | -77.1305 | [-87.6239, -50.3493] | True |
| V4a | -69.2075 | [-72.0860, -60.8367] | True |

All scenarios, targets, policies, hybrids, exceptions and intervals remain in the report. No automatic model replacement, physical-truth, full-family, equality or formal stability claim. Fixed-fit intervals omit selection and refit uncertainty. Negative results can be challenged by a separately registered TRAIN-only rollout-trained candidate on the same causal support.



## 4.93 B134: matched ordinary-history and recursive-exposure learning

Exploratory reused VAL: actual native LSTM/TCN fine-tuning and GP residual-tree refits; matched observed/own-feedback training; TRAIN-only full-trajectory blend selection. No new TEST.

Source: docs/paper/b134_overnight.json/md; audit b134_checks.json. The table fixes free3000/F/all, GPfast recursive-trained versus observed-trained, both evaluated with own feedback.

| Design | MSE change % | 95% interval | Excludes zero |
|---|---:|---|---|
| V1_r2_k0 | -99.8929 | [-99.9431, -99.7050] | True |
| V2_s1_k0 | +226.3073 | [+2.7151, +1827.4762] | True |
| V3_q3 | -93.8574 | [-97.0113, -62.3227] | True |
| V4a | +65.6366 | [-89.4764, +14038.6759] | False |

All families, direct-observation references, TRAIN-selected mixture, scenarios, targets and pointwise intervals are retained in the complete report. No automatic replacement or deployment claim. Subsequent registered longer/further-initialization training on independently obtained data could overturn the fixed-budget findings.

