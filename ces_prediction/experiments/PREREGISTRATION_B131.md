# B131: TRAIN-cluster-OOF residual gates on causal GP+fast

Author request: continue making and running controlled experiments; GPU explicitly allowed. This registration precedes every data transformation, qualification, scientific fit or readout in B131. Existing TEST-informed planning and reused VAL make the experiment exploratory. The author's pedestal-top causal-nowcasting purpose and current manuscript estimator remain unchanged. B125 stays stopped; B128 remains unrun. No acceptance estimate or new-method originality claim.

## 1. Question and fixed information

Does shrinking the existing fast-enabled residual correction, conditional on causal history state, reduce reported-F MSE? Separate global calibration, observation age, local CES dispersion and the additional raw GP-variance feature. Do not assume independent Gaussian experts, physical temperature truth or calibrated Bayesian posterior variance.

Use the four fixed internal TRAIN/VAL manifests of V1_r2_k0,V2_s1_k0,V3_q3,V4a from B94, bound to B105 provenance. All four designs are equally reported, none primary. Seven availability rules D10,D50,D100,D300,D650,D1000,S; these are history availability, not forecast horizons. F only. L5 and K10 NOT RUN. No TEST prediction files opened and no TEST predictions/scores produced. Raw B73 all-shot grid is needed for permitted within-shot histories and existing feature construction; reading it is not scoring its TEST targets.

D1 treatment: stuck values removed, CES_TI spike cut3000eV, no per-shot normalization; original B73 rows/grid and B75 input/mask artifacts checked against their B105 provenance. Actual fast data are10ms snapshots. Preserve the original allowed CES set, local maximum16-neighbour Matérn3/2 mean, per-query20-point likelihood grid, availability tolerance3ms plus strict past, original segment/file resets, and original target/support. No new physical signals, smoothing of targets or synthetic observations.

## 2. Frozen base regressors and OOF training

Two regimes are separate comparisons, not interchangeable models: (a) seven condition-specific B105 TX residual HGBs and (b) the B105 shared seven-rule mixture residual HGB. Load their frozen F checkpoints and require every full-model VAL prediction to reproduce its saved B105 VAL estimate within absolute1e-6eV plus relative1e-10. Same24input scalars and original normalization on internal TRAIN. GP+fast is causal; GP alone is an additional reference.

For each design make three fixed folds of internal TRAIN by original `rows.npz clus` shot clusters. Sort unique TRAIN cluster IDs, permute with default_rng([131,design_index]), assign permutation positions modulo3; all files of a cluster stay together. Every TRAIN file appears in exactly one held fold. Fail if fewer than six TRAIN clusters or any required training cell has <=30rows or an empty held cell. No fallback to VAL calibration.

Each fold recomputes fast-feature/anchor normalization on its remaining TRAIN files only, reusing frozen feature definitions. Fit cloned original HGB parameters,100iterations, no early stopping, seed20261116; same CPU implementation and two threads. Fit seven specialized residual models and one pooled model per fold. Pooled row weights are Ntotal/(7*n_rule), exactly the original equal-rule objective; no rule-ID feature. Thus96new CPU HGB fits total. Do not shorten fit budgets or change model families for GPU use. No full-data base refit is needed; deployment/scoring uses the original frozen full-TRAIN models.

The local GP may use actual permitted earlier CES of an OOF held shot, as it does operationally. It must not see the current/future CES, and that held cluster must not train the residual model or its normalization. Random internal OOF partitions are offline calibration within historical TRAIN; they are not an inter-shot online-adaptation experiment. Fewer fold-training files may change residual distributions relative to full TX; disclose this limitation.

## 3. Raw GP variance and numerical acceleration

For every eligible TRAIN/VAL query compute the original selected GP parameters and raw latent variance v=local_population_sd^2*max(0,1-kstar^T A^-1 kstar), with unit signal kernel and A=K+(noise+1e-8)I. Also retain local neighbour dispersion d=sd^2. Single-neighbour or constant cases have zero raw variance/dispersion as applicable and retain the original mean. They are not assumed noise-free F measurements.

A new batched float64 implementation may accelerate the20candidate solves. All required-row means must match stored causal GP within absolute1e-6eV; otherwise stop. On up to512actual internal TRAIN queries with16nonconstant neighbours, first match the CPU batch mean to the stored GP, then compare CPU and optional GPU parameter indices exactly, means with atol1e-6eV/rtol1e-10, variances with atol1e-6eV2/rtol1e-8. Require at least32such queries. No diagnostic optimizer steps. After warmup time three end-to-end batches per backend including transfers, choose GPU only if available, resource query succeeds, no other compute PID is present, numerical checks pass and median speed ratio CPU/GPU>=1.05. Otherwise use CPU; numerical mismatch is a failure, not permission to silently change tolerance. Record all timings, hardware/runtime and selection. Never stop another GPU user.

Kernel construction and local mean/std use the same double-precision definitions. GPU work runs in a separate process which exits before OOF fitting, releasing its CUDA context. CUDA_VISIBLE_DEVICES=0 is set before importing/initializing torch in that child, after old modules' CUDA-hiding import side effects. No other scientific estimator or training objective changes with backend.

## 4. Fixed gate families and equations

For frozen-base residual r and G=causal GP, prediction=G+w*r, with0<=w<=1. Learn each regime's gates separately using TRAIN OOF predictions only; no family is selected on VAL. In OOF gate fitting each availability rule has total weight1/7, omega_i=1/(7*n_rule).

Let D=sum omega*r^2 and N=sum omega*r*(F-G). Constant lambda=clip(N/D,0,1), falling back to1 if D<=1e-20. For each conditional bin b use

    w_b = clip((sum_b omega*r*(F-G) + kappa*lambda)
               /(sum_b omega*r^2 + kappa), 0, 1)
    kappa = 0.01 * D

An effectively zero bin denominator falls back to lambda. This is regularized empirical squared-error shrinkage, not precision-weighted independent-expert fusion. Bin boundaries, regularization and strength are not tuned on VAL.

Arms, always all reported:
- raw: w=1, exact frozen TX baseline.
- constant: global fitted lambda.
- age: six bins with right-closed upper edges15,55,305,655,1005ms and an open last bin.
- variance: four bins of log1p(v/1e6), with TRAIN-OOF equal-rule-weighted quartile edges.
- age_dispersion:6x4bins, age crossed with weighted-quartile log1p(d/1e6).
- age_variance:6x4bins, age crossed with the variance bins.
- GP: w=0, stored causal GP reference.

Weighted quartiles use stable sorting, normalized cumulative omega and linear interpolation at.25,.5,.75. Values equal an edge go to the lower bin (`searchsorted(...,side=left)`). Duplicate edges and empty bins are retained; report counts. Age-dispersion is a nominal24coefficient control for the24coefficient age-variance arm; actual occupied bins can differ. This separates volatility from GP-variance information without claiming exact matched effective complexity. No uncertainty interval or physical-noise calibration is asserted for v.

## 5. Readout and prespecified judgments

Contrast list: constant/raw, age/raw, age/constant, variance/raw, age_variance/raw, variance/age, age_variance/age, age_variance/age_dispersion, age_variance/constant, raw/GP. Percent change=100*(MSE_a/MSE_b-1); negative means lower MSE. Report point,95%interval,zero exclusion. Every design/rule cell is reported, as are each design's equal-seven-rule MSE, all28equal-cell MSE, and all-design D10. No positivity requirement on every cell and no primary design.

For each regime/scope resample the union of original shot clusters, using identical cluster weights across cells/designs, recomputing each cell's own sampled denominator before equal-cell MSE averaging.20,000accepted draws; reject/redraw any draw emptying any cell, and record rejections. default_rng([131,crc32(regime+'|'+scope+'|'+a+'|'+b)]). Scopes are all, all_D10, each design name and each design+'|'+rule. Fixed-fit conditional intervals omit baseline/gate-fitting/selection uncertainty, are exploratory after VAL reuse, and have no multiplicity correction.

Registered interpretation gates for each regime:
- Constant calibration: global constant/raw upper interval<0.
- Age information: global age/constant upper interval<0.
- Proceed with the age-variance candidate only if global upper endpoints are<0against raw, age and age_dispersion, and all-design D10 upper endpoint against raw<=+1%.

No regime/cell is hidden if negative. The same combined model is used across that regime's rules; no VAL-picked fallback. A constant-only effect is calibration, not evidence for uncertainty gating. An age-only effect is not a variance contribution. Failure is limited to this bounded, fixed-bin, ridge-regularized gate and these OOF/base models, not all GP extensions. No automatic next fit follows any gate.

## 6. Independent checks and fail policy

Before more OOF fits, test independent numeric HGB node traversal on128actual held rows of the first specialized fit per unit against model.predict. Final audit checks all gates from all saved OOF equations, bins and counts; cluster fold disjointness and coverage; original input/output/model hashes; independent numeric tree traversal of all VAL rows and up to128evenly spaced actual OOF rows per fold/rule/regime. Original frozen feature builder is reused, not independently reimplemented. Independent scalar GP arithmetic/parameter choice and raw variance are checked on up to512evenly spaced real rows per rule, including allowed-neighbour reconstruction; producer original-mean replay covers all required rows. Variance tolerance1e-5absolute plus1e-8relative; mean1e-6plus1e-10relative. Independent tree output1e-8plus1e-10relative; composed predictions1e-6plus1e-10relative; gate values1e-10plus1e-9relative; MSE points.001eV2plus1e-10relative.

Independently recompute every reported bootstrap point and interval with separately accumulated cluster sums, same registered seeds/draw policy, tolerance1e-8absolute/1e-9relative and exact rejected-draw counts. Recheck combined continuation decisions. Preserve every failure and partial artifact. A stage failure stops all downstream stages with no automatic retry. A correction requires a separately committed addendum/operational fix before rerun; never edit this registration or silently change result selection.

## 7. Expectation and permitted paper sentences

Expectation uncertain: conditioning may reduce harmful correction, but original TX may already learn most age dependence, raw variance may mostly reflect local volatility, or OOF/full-model mismatch may worsen shrinkage.

If the combined gate holds: 'For [regime], the prespecified TRAIN-OOF gate gives an exploratory reported-F MSE change of [generated point,95%interval,zero exclusion] against the frozen TX and matched controls. This supports testing the conditional residual weighting on unused data; it does not establish calibrated uncertainty or new physical dynamics.'

If not: 'The prespecified bounded residual gate did not satisfy its continuation conditions. [Generated contrast point,interval,zero exclusion] describes the observed change. A preregistered comparison on unused observations, with calibration predictions representative of full-model residuals, could overturn this limited finding.'

Same rules for either sign; no wins/beats/outperforms/first/novel wording. No acceptance probability or manuscript storyline change.

## 8. Execution and artifacts

Files: b131_residual_gate/{common131,gp131,variance131,run131,audit131}.py, docs/paper/b131_plan.md. Register all code in README wiring. Clear CES_* and pin CES_B131_SCOPE=TRAIN_OOF_F_VAL_GATES,CES_DROP_STUCK_TARGETS=1,CES_TI_SPIKE_CUT_EV=3000,CES_PER_SHOT_NORM=0,CES_B131_DEVICE=qualified_auto. Two CPU threads. `py .../run131.py`, then only if exit zero `py .../audit131.py`, from repository root. Hidden supervisor, no extra console windows, no other process stopped. Overall12hour safety limit; interruption means incomplete, not convergence or model failure. Source/input hashes and single-start receipts bound the run.

Ignored data/.b131 contains GPU qualification, GP caches,96fold models, OOF/calibration/VAL arrays, gates and audit. Generated docs/paper/b131_residual_gate.json/md and b131_checks.md are published only after independent PASS. Numbers flow from JSON; original sources/registrations and producer data stay preserved.

One redacted official Claude Opus design-review request was attempted before registration; it returned HTTP401 and no advice. Receipts data/.b131_operator/review_attempt.json and review_result.json. No repeated call or claimed external approval. HGB parameter semantics checked against installed source/runtime and official docs: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html .
