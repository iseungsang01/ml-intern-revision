# B125: previously untried causal model/loss comparisons

2026-11-30, prospectively registered after the author's instruction to inventory untried earlier candidates and start GPU training. This is exploratory research on reused TRAIN/VAL. No untouched-campaign or physical discovery claim. No TEST construction, scoring, promotion or automatic extra experiment.

## Inventory and scope

The earlier method_selection_20261122.md and PREREGISTRATION_B90.md proposed robust Huber, fixed Student-t, Gaussian mean/variance, discrete and continuous learned latent observers. b90_status.md records readiness but no B90 GPU execution; the old B85/B88/B90 suite was superseded. DECISION.md explicitly withdrew treating these pending methods as evaluated failures. Completed B116 evaluated decay GRU, ordinary LSTM and innovation GRU; B105/B114/B120 evaluated TCN. B122-B124 evaluated distinct positivity/equation-residual/scalar-state hypotheses, not the diagonal probabilistic latent observers below. Do not restart the stale B90 dependency queue.

B125 adapts those five untried directions to the current F-only causal contract; it does NOT reproduce B90's original 22-input, dual-target, 330-fit plan or its exact LSTM backbone. Broader untried attention/SSM/pretraining/distillation directions remain listed in b125_plan.md, not silently marked executed or included in this batch. Claude's existing source reviews inform the historical list; no new successful Claude API review is claimed. Previously authorized independent Astra implementation/review is used, with independent numerical verification.

## Fixed data, inputs and references

Reuse frozen B124 data124.build, which uses B123 real sequences, four units V1_r2_k0/V2_s1_k0/V3_q3/V4a, seven TRAIN/VAL availability rules and exact common F support. Inputs39: original35 plus contemporaneous NBI and exact left-held causal NBI filters20/50/100ms. Full real segment prefixes, no truncation, no synthetic observations. Input normalization and target scale are TRAIN-only. The current CES target and future fast/CES observations remain excluded. Eligibility uses retrospectively complete nonnegative-NBI segments as already disclosed; this is a population restriction, not an online eligibility algorithm. ENV pins inherited explicitly, old CES batch variables stripped. Real data missing => fail.

Reference frozen internal-TRAIN causal GP+fast (rule-specialized and shared) on identical VAL rows; never substitute offline GP, PCHIP or a favorable reference. Same TRAIN/VAL input masks, epoch rule assignment, segment batches and initialization seed1701 for all arms. All four designs reported equally; no primary design and no selecting a favorable availability rule.

## Six fixed arms, four units, 24 production fits

* direct: GRU39->64, LayerNorm64/Linear64/GELU/Linear2; positive keV prediction softplus(invsoftplus(visible positive CES anchor, else TRAIN mean)+g0). Final head zero initialization. TRAIN-normalized residual squared loss. Second head unused by this loss.
* huber: identical GRU/initial tensors and mean head, Huber delta1 in TRAIN-normalized residual units, .5e^2 inside delta and abs(e)-.5 outside.
* student: identical GRU/initial tensors, fixed df4/scale1 Student-t objective 2.5log1p(e^2/4). No fitted uncertainty.
* gaussian: identical GRU, second head outputs logvariance clamped[-8,8] in TRAIN-normalized residual units; loss .5(logvariance+e^2 exp(-logvariance)). Joint NLL, NOT faithful regression or calibrated-noise identification. Second head active only here; nominal parameter equality is not equal active capacity.
* observer_discrete: latent mean0/variance1, dimension64; input-conditioned tanh drive and pseudo-observation, softplus observation variance+1e-4, q=softplus(raw initially-4)+1e-4. a=tanh(raw), initially.9. prior=a*m+(1-abs(a))*drive, priorvar=a^2*v+q. K=priorvar/(priorvar+r), posterior=prior+K*(pseudoobs-prior), posteriorvar=clamp((1-K)*priorvar,1e-8,1e4). Same positive anchor readout structure.
* observer_continuous: same latent observer except positive rate=softplus(raw), initially10 per second; a=exp(-rate*expm1(input15)), prior=a*m+(1-a)*drive, priorvar=a^2*v+q*(1-a^2). Update at current row with learned pseudo-observation. Zero elapsed time yields zero process addition. These are latent algorithms, not identified physical Kalman states or repeated assimilation of independent CES reports.

Observer feature projections are vectorized but mean/variance recursion is chronological with full autograd, no detaching or truncation. Continuous q scales an elapsed-time stationary variance contribution while discrete q is per-row process noise: their contrast also changes noise parameterization, not only time handling. Parameter counts recorded; GRU/observer comparisons are application comparisons, not parameter-matched mechanism identification. Neither stronger physics nor improved error is assumed. Loss scale differs across objectives; fixed optimizer comparison does not isolate tail robustness from optimization scale.

## Learning, selection and stopping

Same B124 full-prefix AdamW lr.001/weight_decay.0001, clip1, deterministic CUDA/cuDNN, TF32off; batch/assignment unchanged. Pure MSE VAL over seven rules, equally weighted, for every scheduler/checkpoint/stop, including NLL and robust arms. Best is earliest strict minimum. ReduceLROnPlateau factor.5/patience5/min1e-5. Minimum100 validated epochs, at least10 consecutive epochs actually using lr<=1e-5 and20 since last >=.1percent relative VAL improvement. Stop at first eligible epoch. Safety1000epochs/7200active seconds per fit; safety exit explicitly NOT_CONVERGED, never evidence sufficient learning. Atomic complete model/optimizer/scheduler/allRNG/history recovery each epoch. No automatic restart or new seed. Diagnostic weights discarded; production initialized fresh.

One hidden sequential GPU queue, resource-aware three checks below1024MiB and10percent and no other experiment owner, at most2h wait; never stop another GPU process. Overall GPU60h/CPU72h from launch; qualification1800s, fit-child9000s with7200active inner limit. These are caps, not expected durations. First all-six qualification on actual64row TRAIN prefix; no production fit unless all pass. All child/helper windows hidden.

## Verification before claims

Registration, all execution sources and plan committed/pushed before actual-data qualification/optimization. Guard exact source bytes against committed hashes and B124 audit's frozen source map, including parents. Reconstruct data metadata/reference artifact hashes each fit/audit. Real-prefix qualifications: independent float64 NumPy forward and Gaussian logvariance, full/stream/prefix/reset/padding/save-load, finite forward/backward, Gaussian variance gradients and independent NumPy loss formulas for all arms; one discarded diagnostic update per arm. Strict actual-row mathematical perturbation of head parameters is qualification, not synthetic observations.

Final CPU audit independently replays every selected VAL prediction using NumPy and raw Ti float64, confirms reference/row/mask alignment, raw-time NBI convolution, exact first-stop/learning-rate history/checkpoint and recovery metadata. All fit artifacts source-bound. Parameter counts and actual epochs/updates reported. Failed check stops, preserves artifacts, no hidden retry. Only audited numbers published.

## Estimands, judgement, expectation and paper sentences

For each design report equal-rule VAL MSE, RMSE from that MSE, and relative MSE change100*(candidate/reference-1), negative lower. Paired20000 shot-cluster bootstrap95percent interval, seed20261130+unitindex, for each candidate vs direct and both GP references; state whether zero excluded. Fixed-fit conditional intervals omit refit, selection and multiplicity uncertainty; descriptive exploratory comparisons only. No selection of which candidate to publish. Equal-design average MSE points have no cross-design confidence interval. Descriptive help gate: all four candidate fits converged and average MSE at least1percent below direct. This gate alone is not statistical superiority or a GP improvement claim; GP comparisons retain all per-design intervals.

Expectation: robust losses can reduce tail influence yet increase squared error; Gaussian NLL can degrade the mean; observers can regularize or discard useful history. M1: whether each candidate clears the descriptive help gate (uncertain). M2: GP-relative changes and per-design zero-exclusion, no expectation of uniform reduction. M3: whether each fit meets sufficient-learning rule. Report all outcomes, not just favorable cells.

If favorable: 'On reused validation rows, [candidate] changed causal GP+fast MSE by [point, conditional95percent interval, zero-exclusion] in each of four designs; the adaptation remains exploratory.' Otherwise: 'The registered loss/observer comparisons did not establish a general reduction under the evaluated causal contract; an untouched campaign with recorded arrival times and repeated refits would test whether this limitation transfers.' No manuscript replacement, no novelty/first/win wording or latency claim without timing study.

## Wiring and outputs

b125_plan.md inventory -> common125/data125/models125/train125 -> queue125 hidden qualification/24fits -> audit125 independent NumPy/raw filters/statistics -> docs/paper/b125_untried.json/md, b125_status.md. Ignored artifacts data/.b125. README/HANDOVER/experimentsREADME and THESIS_RESULTS updated, pytest and record checks before explicit-file commit/push. Local completion/failure notification configured. No external messages, paid API retry, TEST scoring, or automatic next batch.
