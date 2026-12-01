# B130: fixed activity-clock GP pilot

Registered before any normalization fit, prediction or readout. This is an exploratory follow-up after repeatedly read TRAIN/VAL and earlier TEST-informed research planning. No untouched confirmation is claimed. Author authorized changing direction, stopping the neural queue and continuing. CPU only; B125 stays stopped, B128 stays unrun. No new neural or tree fit. No TEST prediction or scoring. Existing raw all-shot grid is read for allowed within-shot histories; this does not mean its TEST targets are scored.

## Question and scope

Does a fixed, causal, optical-activity-dependent time metric reduce reported-F error beyond an equally stretched constant clock, with the original query-specific GP parameters held fixed? Does the answer depend on retaining the original local-mean prior or placing the unused weight on the last allowed CES value? These are statistical input/mean hypotheses, not identification of transport decorrelation, ELM activity, true Ti or noise variance. Input warping already exists, e.g. Snoek et al., ICML 2014, https://proceedings.mlr.press/v32/snoek14.html . No algorithm originality or PPCF acceptance claim follows from this pilot.

## Inputs and boundary

Require B129 full Part A and independent verify PASS before starting. Use its frozen allowed neighbour sets (maximum sixteen, same original segment and file, strictly before query) and selected lengthscale/noise from `data/.b129/weights_{rule}.npz`. Check those files against their B129 receipts. Use four designs V1_r2_k0, V2_s1_k0, V3_q3, V4a equally and seven VAL rules D10,D50,D100,D300,D650,D1000,S equally, on exactly the stored B105 F-VAL TX rows. K10: NOT RUN, no matching stored F-VAL comparator. No design is primary. Do not substitute missing data.

Use actual 10-ms-grid BES/ECEI snapshots in `data/.b73/grid.npz`, not presumed 1-ms samples or full-rate bursts. Fit normalization from grid rows in each unit's internal TRAIN file list in `data/.b94/confirm/{unit}__1701__TX/manifest.json`. This file supplies metadata only; no TEST predictions/labels are opened from the old model artifacts. VAL data do not set normalization, activity scale, strength or model choice. Keep the target F as the reported CES frame; no L5 or physical-temperature substitution.

## Fixed activity definition

For the NB BES and NE ECEI channels fixed by the existing data contract, use TRAIN per-channel mean and population standard deviation. Replace standard deviations no larger than 1e-12 by one. Compute the mean standardized channel value separately for BES and ECEI at each grid row. For consecutive rows in the same original file and segment, define raw activity as the average of the two absolute level differences, multiplied by 0.010 seconds / actual time step. At every reset it is zero. Let s be the median strictly positive (>1e-12) raw increment over TRAIN within-segment intervals; if absent fail as unidentifiable. Define phi = min(raw/s,5). This is a snapshot level-change proxy, potentially affected by noise, aliasing, beam light and sensor gain. It is not an exposure-resolved burst indicator.

Set gamma exactly one; no gamma search. Let c be the time-weighted mean phi over TRAIN within-segment intervals, sum(dt*phi)/sum(dt), matching total TRAIN clock stretching. At a segment start both clocks equal its first original time. For each completed interval, update tau_activity[j] = tau_activity[j-1] + dt*(1+phi[j]) and tau_constant[j] = tau_constant[j-1] + dt*(1+c). The completed-interval right endpoint uses only fast data available through the current query. Stored past clock coordinates are never revised. Reset at every original file or segment boundary. No centered filtering, future interpolation, shot-wise normalization or future fast samples enter. Gamma zero uses original timestamps directly, avoiding cumulative rounding from a numerical zero-strength clock.

## Fixed arms and controls

All GP weights use the original per-query lengthscale and noise; do not reselect them in warped time. Kernel is the existing unit-amplitude Matérn-3/2 plus noise and 1e-8 jitter. Values remain in reported eV; original local centering and neighbours are unchanged. Compute one weight vector for each of original, constant and activity clocks. With prior p, prediction is p + w^T(y_past-p). G arms use the mean of the same neighbour values; H arms use the last allowed CES value. Non-GP fallback/constant cases retain the original GP output for all arms and their counts remain visible in B129 provenance.

| Arm | Clock | Prior mean |
|---|---|---|
| G0 | original | original local mean |
| Gc | constant | original local mean |
| Ga | activity | original local mean |
| H0 | original | last allowed CES |
| Hc | constant | last allowed CES |
| Ha | activity | last allowed CES |
| TX | stored causal GP + fast residual trees | unchanged B105 TRAIN-only fit |

G0 must reproduce the B129 original GP weight prediction within absolute 1e-6 eV. No row-dependent switching between these arms. Neighbour age/availability is always defined in original physical time, never in warped time. Merely freezing the old parameters tests a controlled metric intervention, not the best achievable refitted warped GP. The parameter count alone does not establish identifiability: constant activity is exactly confounded with lengthscale scaling. Gc/Hc address constant stretching at this fixed strength; remaining near-confounding is a limitation.

## Qualification and independent replay

Before interpreting scores require finite positive time increments within segments, finite real fast data and targets, disjoint TRAIN/VAL files and exact stored row support. Compare actual TRAIN-prefix clocks with a full pass at frozen normalization. Gate gamma-zero equality on every scored row. Preserve normalization, clocks and prediction arrays, with hashes and source receipts. Independent `verify130.py` reconstructs TRAIN moments/median and clocks by a separate vectorized prefix sum; solves covariance systems with numpy.linalg.solve instead of producer Cholesky; checks all VAL rows, target/cluster alignment, stored TX and MSE points. Prediction tolerance absolute 1e-4 eV plus relative 1e-7; clocks absolute/relative 1e-10; points absolute/relative 1e-8. Fail stops subsequent publication, with no automatic retry. Bootstrap intervals, continuation gates, and B129 neighbour/hyperparameter selection are not independently recomputed by verify130; disclose this scope.

## Readout and judgment fixed before run

Contrast list: Ga-G0, Ga-Gc, Ha-H0, Ha-Hc, Ga-TX, Ha-TX. Report MSE change percent = 100*(MSE_arm/MSE_reference-1), 95% percentile interval and zero exclusion. Negative is lower MSE. Report every cell's descriptive absolute MSE and each design's seven-rule equal-weight average, plus all-design all-rule equal-cell and all-design D10 averages. No preferred design or favourable cell selection.

For each scope, jointly resample the union of original shot clusters (`rows.npz clus`) with replacement. A single cluster draw supplies identical weights to all cells/designs in that scope, preserving overlap. Recompute each cell's weighted MSE with its own sampled row denominator, average the cell MSEs and then form the ratio. Redraw if any cell is empty and report rejected draws. Use 20,000 accepted draws, default_rng([130,crc32(scope+'|'+arm+'|'+reference)]). Intervals condition on these fitted/selected models; they omit refit/selection uncertainty and have no multiplicity correction. Reused VAL and global resampling across the four validation schemes remain exploratory, not four independent replications.

For Ga and Ha separately, a candidate proceeds only if (a) its global all-cell contrast to its constant-clock counterpart has upper interval endpoint <0, (b) its global contrast to TX has upper endpoint <0, and (c) its all-design D10 contrast to its corresponding original-clock mean arm has upper endpoint <=+1%. Do not require every individual cell to have negative change. Both fixed candidates and all contrasts are reported regardless. If neither satisfies all three, do not expand a gamma/architecture search in this batch. No auto-launch follows any gate.

## Expected sentences for either outcome

Expectation is uncertain: stretching the clock may reduce stale-anchor reliance but accelerate the original GP's return to a local mean. The prior-mean factorial addresses this sign ambiguity.

If a gate holds: 'In this fixed, exploratory VAL experiment, [arm] gives a reported-F MSE change of [generated point and 95% interval], with [generated zero-exclusion status]. The result motivates an information-matched activity-summary tree comparison; it does not establish a new physical time scale or algorithm originality.'

If not: 'The fixed activity-clock intervention did not satisfy its registered continuation conditions. This conclusion concerns this snapshot activity, fixed strength and inherited parameters. A preregistered, independently evaluated, calibrated activity measure or genuinely refitted parameter comparison could overturn it.'

The candidate adds a history summary of fast inputs. An otherwise matched tree given that same summary is NOT RUN here; therefore any apparent gain cannot yet be attributed uniquely to kernel geometry. A positive gate requires that control in a separately registered follow-up before a method contribution is asserted. Do not borrow existing model timing; no latency or calibrated uncertainty claim.

## Files and execution

`b130_activity_clock/{model130,run130,verify130}.py`; plan `docs/paper/b130_plan.md`; result `docs/paper/b130_activity_clock.json`, generated readout `.md`, independent scope/checks `docs/paper/b130_checks.md`; ignored `data/.b130/` normalization, clocks, predictions, source/input hashes and progress. Wire all new code through the root README and batch README before execution.

Clear CES_* and pin CES_B130_SCOPE=F_VAL_FIXED_ACTIVITY_CLOCK, CES_DROP_STUCK_TARGETS=1, CES_TI_SPIKE_CUT_EV=3000, CES_PER_SHOT_NORM=0, CUDA_VISIBLE_DEVICES=-1; fixed two CPU threads. `py .../run130.py` then, only on exit zero, `py .../verify130.py`. No GPU, neural optimizer, residual-tree refit, GP hyperparameter search or TEST readout is queued. Original B125/B128/B129 scientific sources and registrations remain untouched.
