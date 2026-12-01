# B132: scenario-risk scaling in causal GP residual training

Registered before any B132 fit, normalization, qualification, prediction or readout. The author requested continued improvement, specifically including scenario performance, stopped during design, then authorized resumption. B125/B128 are not resumed. GPU permission persists, but these comparisons retain the same CPU HGB engine; no gratuitous GPU backend substitution. The author's pedestal-top nowcasting purpose and existing manuscript estimator remain fixed. Reused VAL and earlier TEST-informed planning make this exploratory, not untouched confirmation. No acceptance or originality assertion.

## 1. Hypothesis and controlled change

Previous bounded post-fit gates did not meet their registered continuation conditions. This batch tests a different intervention: retrain the residual mean under TRAIN-only observation-age risk scaling. Equal rule counts/weights need not equalize their contributions to squared-error optimization when residual magnitudes differ. That is a motivation, not an established cause of prior errors. Distinguish sample weighting, target/output normalization and model capacity. Preserve the original GP and causal information boundary throughout.

All outputs estimate current reported F, not independent true or main-ion temperature. D10-D1000/S are availability rules, not forecast horizons. Actual fast input is10ms snapshots. No raw high-rate activity, physical heat source, calibrated noise, new GP covariance or Bayesian-expert fusion is assumed.

## 2. Data, manifests and scenario support

Use the four fixed B94/B105 internal TRAIN/VAL manifests V1_r2_k0,V2_s1_k0,V3_q3,V4a, bound to B105 provenance. All four designs are equally reported, none primary. D1 cached rows/grid/masks and original CES history rules stay fixed: stuck values removed,3000eV Ti cut,no per-shot normalization, at most16past GP neighbours, original local grid likelihood fit and current/past fast scalars. No future CES/current target enters inference. No TEST prediction file is opened and no TEST prediction/score is produced; all-shot raw artifacts and file-role metadata are existing infrastructure, not scoring TEST. L5 NOT RUN.

The original seven rules D10,D50,D100,D300,D650,D1000,S keep exactly the B105 F-VAL row supports. Add K10 evaluation using the frozen B78 K10 input and common_F support. This is the old B78 fixed common cadence scoring protocol, not a newly enlarged favourable K10 population. Shared candidates never train on K10. There is a separately identified K10-trained specialist comparator, using only the unit's TRAIN files under K10; it is not a held-scenario-transfer model.

Keep three different score scopes separate:
- all7: same seven original-support conditions as B131, equal-cell MSE across four designs and seven rules.
- all8: add fixed-support K10 with equal condition weights; this changed condition set is not itself an improvement of the older seven-condition score.
- matched8: per unit intersect VAL row sets of all eight conditions, then apply every arm on the same rows in every condition. Report both original-support and matched-support counts; never choose between them after seeing results.

Also report all-design K10 and D10, each design's7/8/matched8 summaries, and every individual design-rule cell. Matched scopes with <30rows or <2original shot clusters in any cell are NOT READ, not replaced by an easier subset. Required original-support fitting/VAL cells must have >=30rows and >=2VAL clusters; otherwise fail loudly. No design called primary.

## 3. Fixed input/model references and capacity controls

Reuse B105's24TX features, constructed with each unit's full internal TRAIN normalization. Seven original specialized100-tree F models remain frozen. Refit the original pooled100-tree model with the same cloned parameters, seed, rule order, rows and equal-rule sample weights, and require every original seven-rule VAL estimate to reproduce saved B105 within atol1e-6eV/rtol1e-10 before longer fits. This is also the raw shared100arm. No parameter selection on VAL.

At each unit fit exactly seven HGBs: pooled raw100 reproduction, K10-specific100, pooled raw700, weighted100, normalized100, weighted700, normalized700;28fits total. Clone original HGB parameters except fixed max_iter100or700 and early_stopping=False. No warm restart or early stopping; require exact n_iter.700shared trees are a capacity control against100shared trees and equal the seven specialists' total nominal tree count. They do NOT match specialist compute, sample presentations or function class; record fit time and rows. All fixed variants reported; no best-budget selection on VAL. Both budgets are exploratory comparisons with no multiplicity correction.

## 4. TRAIN-only risk profile and three training variants

For each original seven-rule TRAIN query, r=F-GP, age is physical time since the last permitted CES. GP never uses that query's F. The profile uses these causal-GP errors, not in-sample residual-tree errors or the previous OOF gate's residual distribution.

Each rule has total profile mass1/7, omega=1/(7*n_rule). Use right-closed age-bin upper edges15,55,105,305,655,1005ms and the final open bin. Let E=sum omega*r^2>1e-20. For bin b, mass_b=sum_b omega and S_b=sum_b omega*r^2, define

    risk_b = (S_b + 0.01*E)/(mass_b + 0.01)
    a_b = sqrt(clip(risk_b/E, 0.01, 100))

An empty bin therefore has scale1. Store counts, masses, squared-error sums and every scale. This is an empirical loss/output preconditioner, not physical measurement noise. Profile uses TRAIN only, never K10, VAL, TEST or a future-derived target. No smoothing/scale constants are tuned after readout.

For pooled training let W=Ntotal/(7*n_rule), y=r, a=a(age):
- raw: target y, sample_weight W; prediction GP+f(X).
- weighted: target y, sample_weight W/a^2, rescaled to sum Ntotal; prediction GP+f(X).
- normalized: target y/a, sample_weight W; prediction GP+a(age)*f(X).

Inference a depends only on the fixed TRAIN table and the current permissible observation age. No scenario ID, current CES label, shot-wise normalization or VAL-selected switching. Sample weighting uses the unchanged HGB implementation; target/output scaling also changes the represented mean class, so do not attribute their difference solely to an abstract objective or new information. Raw/weighted/normalized are compared at both budgets. K10-trained specialist uses raw residual targets and the original100-tree specialist parameters; its TRAIN rows do not enter shared models or the profile.

Arm order: specialized100,mixture100,mixture700,weighted100,normalized100,weighted700,normalized700,GP. For K10 only specialized100 denotes the explicitly K10-trained reference. For the original seven conditions it is the frozen original specialist.

## 5. Qualification and independent audit

Before fitting each unit, reconstruct K10's nominal retained frames with the frozen frame-index definition and replay the original causal GP on up to128actual TRAIN queries. Require same file/segment, strict past, frame multiple10, original selected-neighbour kernel, and GP mean agreement atol1e-6eV/rtol1e-10. Later audit independently reconstructs frame phase from raw original segment starts on up to256evenly spaced TRAIN+VAL K10queries per unit. No new availability schedule is substituted.

After each model fit verify separate numeric HGB node traversal on up to128actual VAL input rows against model.predict (atol1e-8/rtol1e-10). Final audit independently checks TRAIN profile sums/scales, original native masks, per-unit matched intersections, every VAL prediction by numeric tree traversal, MSE points, every bootstrap interval and continuation decision. Existing frozen fast-feature definitions are reused, not independently reimplemented; the HGB training optimizer is not independently refitted. Check all input/model/output/source hashes. Original raw100/specialist VAL replays bind the feature path to frozen baselines.

Prediction audit atol1e-6eV/rtol1e-10; scale1e-10/1e-9; profile mass1e-12/1e-10 and squared-error sums1e-5/1e-10; MSE .001eV2/1e-9; interval points/endpoints1e-8/1e-9; rejected draw counts exact. Any failure stops later stages and publication; preserve logs/partial files, no automatic retry. Corrections require a new committed addendum/fix before a corrective run, never an edited registration.

## 6. Readout, pairs and progression

Percent MSE change=100*(MSE_a/MSE_b-1); negative is lower MSE. Report point,95%interval,zero exclusion for all registered pairs/scopes:
- normalized100/mixture100, normalized700/mixture700.
- weighted100/mixture100, weighted700/mixture700.
- normalized100/weighted100, normalized700/weighted700.
- normalized100/specialized100, normalized700/specialized100.
- mixture700/mixture100, specialized100/mixture100, normalized700/normalized100.

For each scope resample the union of original shot clusters with shared weights across repeated cells/designs. Recompute cell-specific sampled row denominators, then equal-cell mean MSE and its ratio.20,000accepted draws, redraw when any cell is empty and record rejections. Seed default_rng([132,crc32(scope+'|'+a+'|'+b)]). Scope names all7,all8,K10,D10,matched8; unit+'_7',unit+'_8',unit+'_matched8'; and unit+'|'+rule. All designs equal. No all-cell positivity requirement, refit/scale/selection uncertainty or multiplicity correction. This is exploratory reused VAL.

For each normalized budget separately, proceed only if all hold:
1. all7 upper interval endpoint<0 against its same-budget raw shared model.
2. all7 upper endpoint<0 against the original specialized100reference.
3. D10 upper endpoint<=+1% against specialized100.
4. K10 upper endpoint<0 against its same-budget shared model (both exclude K10 training).

These are fixed candidate-follow-up conditions, not algorithm adoption or confirmatory discovery. Weighted-only/capacity effects must remain visible; if a simpler control explains the result, do not claim output normalization's independent value. Failure applies to this fixed scale, objectives, features and budgets, not all GP refinements or scenario-aware learning. No automatic new fit or manuscript estimator change follows.

## 7. Expected wording and reproducibility

Expectation uncertain: risk scaling may improve short-gap attention and held-condition transfer, but worsen absolute MSE or lose useful long-gap fitting. More trees may explain any difference or overfit. Report both directions under identical rules.

If progression holds: 'The fixed TRAIN-risk-normalized residual model gives [generated point,95%interval,zero exclusion] on the original seven-condition score and [generated K10 contrast]. This exploratory result motivates testing the same model on unused observations; it does not establish physical noise, algorithm originality or real-time control value.'

If not: 'The fixed residual-training intervention did not meet its continuation conditions. [Generated point,interval,zero-exclusion status] describes its change. A preregistered scale/optimization comparison on unused data, or a matched information/budget control, could overturn this limited finding.'

Registered code b132_scenario_scale/{common132,run132,audit132}.py; plan docs/paper/b132_plan.md; ignored data/.b132 artifacts; generated docs/paper/b132_scenario_scale.json/md and b132_checks.md. New files wired through README before execution. All numbers in records generated from JSON; manuscript unchanged.

Clear CES_* and pin CES_B132_SCOPE=TRAIN_SCALE_F_SCENARIO_VAL,CES_DROP_STUCK_TARGETS=1,CES_TI_SPIKE_CUT_EV=3000,CES_PER_SHOT_NORM=0,CES_B132_DEVICE=cpu_matched_HGB. Two CPU threads, existing engine; no neural/GPU fit or B125/B128 resumption. Hidden supervisor, single start,12hour overall safety bound means INCOMPLETE on interruption, never convergence. Run run132.py once then audit132.py only on clean exit.

Official Claude review was unavailable at the last recorded B131 request (HTTP401); no credential update is evidenced, so no blind repeated authentication attempt and no claim of new Claude review/approval. Preserve that historical provenance. Prior-art and likelihood claims are not inferred from a model name or a favourable VAL cell.
