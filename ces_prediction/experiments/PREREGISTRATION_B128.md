# B128: TRAIN/VAL diagnostic and a GP-anchored residual LSTM

Registered 2026-11-30, before any B128 diagnostic inference, initialization qualification, optimization or readout. The author asked on 2026-11-30 for a training design that takes the TRAIN/VAL behaviour of the earlier LSTM fits into account, for the training code, and for the training to be run afterwards ("그것까지 고려해서 학습 설계 초안 짜고 학습 코드 짜고 이후에 학습 돌리면 될듯"). This approves the registration commit, the CPU diagnostic of part (a), and the GPU training of part (b) under the rules below. Everything in this batch uses TRAIN and VAL only. No TEST row is constructed, predicted or scored. No external API is called by any B128 script.

## 1. Motivation and hypotheses

The B117 direct LSTM and the B119 visible-CES anchored LSTM (unit V1_r2_k0, seed 1701) show TRAIN and VAL curves that flatten together. These curves do not compare like with like. The recorded TRAIN value is an online mean over the batches of one epoch, taken while the weights change, over one randomly assigned rule per segment and every F row of the segment. The VAL value is a fixed, equal-weight seven-rule mean on the B112 common support with frozen weights. The GP+fast (TX) trees were never scored on their own TRAIN rows. A post-training, fixed-weight TRAIN score on the same common support is therefore missing for every method.

Untested hypotheses that motivate part (b). None is treated as established.

- H1, small sample. The TRAIN set holds few independent discharges; a 64-unit LSTM may either fit TRAIN much better than VAL (overfitting) or fit both equally poorly (underfitting). Part (a) measures which applies, and the branch rule of section 3 is the only consequence.
- H2, irregular time gaps. CES values arrive at irregular intervals. The causal GP interpolates across these gaps by construction, while the LSTM must learn it from the age inputs.
- H3, per-sample length scale and noise. The causal GP fits its hyperparameters per row from at most 16 visible past CES values of the same block, so each prediction carries its own length scale and noise level.
- H4, residual learning. The boosted trees learn only the residual y - GP. A network that starts from the GP and learns only a residual may need less capacity than one that learns the absolute level.

The causal GP used here is the existing per-row posterior mean, m(t) = mu + k(t, T)^T (K(T, T) + s^2 I)^(-1) (y_T - mu), where T are the at most 16 most recent CES times visible under the rule before row t in the same block, y_T their reported values, and the kernel hyperparameters, mean mu and noise s^2 are fitted on those visible values only (no pooled or VAL-tuned hyperparameter). It is the array `G` of `b75_availability/common75.py` returned by `stage_fits.Ctx.matrices(rule, ...)`, the same array that the TX trees use as their base.

Overlap check. B112 was a scalar MLP on the TX inputs with a GP skip, not a recurrent model. B119 anchored the LSTM output on the visible CES value, not on the GP. B125 (robust Huber/Student-t losses, a Gaussian mean/variance head, discrete and continuous latent observers on a GRU) uses no GP anchor. B127 is a CPU runtime probe without fitting. A recurrent residual on the causal GP over full segments has not been fitted in this line.

## 2. Part (a): exploratory post-hoc TRAIN/VAL diagnostic

Label: EXPLORATORY, POST-HOC. The B117 and B119 results have already been read. TRAIN scores of the trees and of the LSTMs are IN-SAMPLE: these models were fitted on those rows. The diagnostic fits nothing.

Execution. CPU only (`CUDA_VISIBLE_DEVICES=-1`, two threads for torch, OMP, MKL and OpenBLAS), eval mode, `torch.no_grad`, no optimizer, no gradient. Script `b128_gp_residual/diagnose128.py`.

Methods and rows. Every method is scored on identical rows: the B112 common support of each split (`data116.common_row_support(unit, rule, split)`, split train and val) for each of the seven rules D10, D50, D100, D300, D650, D1000, S. Anonymous row identity is `codes[r]` for R row r (`data/colab_b111/private_map.json` via `data116._row_mapping`).

1. B117 direct LSTM, best weights `data/.b117_focused/fits/U0_lstm_s1701/best.npz` (SHA-256 recorded as `B117_best_sha256` in `docs/paper/b119_comparison.json`), loaded into `models116.LSTM` with the `model.` key prefix removed.
2. B119 anchor LSTM, best weights `data/.b119/fits/U0_anchor_lstm_s1701/best.npz` (SHA-256 `fixed_checkpoint.anchor_best_sha256` in `docs/paper/b119_comparison.json`, equal to the entry in `docs/paper/b119_audit.json`), loaded into `models119.AnchorLSTM` the same way.
3. GP+fast (TX), specialized internal-TRAIN trees `data/.b105/trees/{unit}/{rule}__F.joblib`, each hash-checked against `complete.json['files']`, with est = gp + tree.predict(XS['TX']) built exactly as `b105_merit/trees105.py` builds it (`stage_fits.Ctx()`, `ctx.unit_arrays({'fit': manifest['train']})`, `ctx.matrices(rule, f8, mb, me)`, rows `istrain & mask` or `isval & mask` with mask `ctx.S['S_F' if rule == 'S' else 'common_F']`).
4. Causal GP alone, the `gp` array of the same `ctx.matrices` call.

LSTM predictions come from `train116.predict_rows(model, prepared[split][rule], support, stats, 'cpu')` on the full prepared segments of `data116.load_prepared(unit)`.

Reproduction gates. Any failure stops the diagnostic, writes no `diagnostic.json`, and no part (b) fit runs.

- B117 and B119 VAL, predictions: if the stored VAL prediction files are readable (B117 `data/.b117_focused/val/V1_r2_k0_{rule}.npz`, B119 `data/.b119/val/V1_r2_k0_{rule}.npz`), their row indices must equal the support rows and every CPU prediction must agree with the stored prediction within atol 0.05 eV and rtol 1e-4 (`numpy.allclose`, the tolerance of the earlier independent CPU audits). Gated. Where `docs/paper/b119_audit.json` lists a hash for a stored B119 file, the hash must match.
- B117 and B119 VAL, MSE: per-rule physical MSE and the seven-rule mean must agree with the stored records within rtol 1e-4 (`numpy.isclose`, atol 0): B117 `docs/paper/b117_training.json` `focused.best_val_by_rule` and `focused.best_val_mse_eV2`; B119 `docs/paper/b119_comparison.json` `learning.anchor_B119.best_val_by_rule` and `learning.anchor_B119.best_val_mse_eV2`. Gated. The gate tolerates float32 CPU/CUDA differences; the stored values were produced on CUDA and the replay runs on the CPU.
- The actual maximum absolute and relative differences of predictions and MSE are recorded in the diagnostic.
- TX VAL: row indices must equal the stored `{rule}__F__val.npz` (same R-row order) and estimates must agree within 1e-9 eV maximum absolute difference.
- Truth: every method's support row must exist, and the R-row target `tg_F` must equal the B112 support truth within 1e-6 eV.

Quantities. Per method, unit, split and rule: physical MSE and n. Per method, unit and split: the equal-weight seven-rule mean MSE (the VAL selection score of B117 and B119). Per method and unit: G = seven-rule-mean TRAIN MSE / seven-rule-mean VAL MSE. Descriptive only, no interval. The maximum absolute difference between the `ctx.matrices` gp and the B112 support `gp` column is recorded, not gated.

Four validation designs in part (a), none primary:

| design | GP+fast (TX) | causal GP | B117 direct LSTM | B119 anchor LSTM |
|---|---|---|---|---|
| V1_r2_k0 | RUN | RUN | RUN | RUN |
| V2_s1_k0 | RUN | RUN | NOT RUN (no checkpoint) | NOT RUN (no checkpoint) |
| V3_q3 | RUN | RUN | NOT RUN (no checkpoint) | NOT RUN (no checkpoint) |
| V4a | RUN | RUN | NOT RUN (no checkpoint) | NOT RUN (no checkpoint) |

Outputs: `data/.b128/diagnostic/{method}_{unit}_{split}_{rule}.npz` (idx, prediction), `data/.b128/diagnostic.json`, and the generated `docs/paper/b128_diagnostic.json` and `docs/paper/b128_diagnostic.md` (same content as the data copy; the markdown carries the exploratory, post-hoc and in-sample caveats and the four-design table). An existing complete diagnostic is never overwritten.

## 3. Mechanical branch rule

The only choice that depends on part (a). `train128.py` reads `data/.b128/diagnostic.json`, checks that its SHA-256 equals that of `docs/paper/b128_diagnostic.json`, and computes G_direct = seven-rule-mean TRAIN MSE / seven-rule-mean VAL MSE of the B117 direct LSTM (eval mode) on unit V1_r2_k0.

- If G_direct <= 0.80: branch `regularized`. Dropout with p = 0.2 on the LSTM hidden output before the readout, active only in train mode, and AdamW weight decay 1e-3.
- Otherwise: branch `base`. No dropout and AdamW weight decay 1e-4, identical to B117 and B119.

The branch applies to all four production fits. If the diagnostic failed or is absent, no fit runs. Any further open choice that appears before the readout is written into `PREREGISTRATION_B128_ADDENDUM1.md`, committed and pushed before `audit128.py` computes any statement. The queue starts the audit right after the fourth fit, so such an addendum is committed while the fits run; the stages compare only the `.py` hashes of their source records (section 9), so this commit does not stop the chain. The addendum is drafted outside `ces_prediction/experiments/` and under a name that does not match `PREREGISTRATION_B128*.md`, then copied in and committed in one step (section 9). This registration is never edited after its commit.

## 4. Part (b): GP-anchored residual LSTM

Model (`b128_gp_residual/models128.py`). The seeded B116 LSTM core: `models116.LSTM` with 35 inputs, one LSTM layer of width 64, readout LayerNorm64 / Linear64 / GELU / Linear1, built after `torch.manual_seed(1701)` so that every non-head array equals `data/.b117_focused/smoke/weights.npz`. The last readout Linear weight and bias are set to zero. Normalized output = a_t + delta(h_t), where a_t = (GP_causal_eV(row, rule) - ti_mu) / ti_sd is the per-row, rule-specific causal GP of section 1 (the same array that TX uses, mapped from grid row gi to R row by the `data116._row_mapping` lookup) and ti_mu, ti_sd are the frozen TRAIN normalization of the prepared unit. The initialized model therefore outputs the causal GP exactly.

The anchor enters ONLY the output, never the recurrent input. The GP array exists only on D1 rows (rows with a CES report), so feeding the anchor or its presence as an input would leak whether the target row is valid. Rows without a finite anchor receive a_t = 0 in the forward pass, are excluded from loss and scoring, and are counted per split and rule.

Data. Real D1 data, F-only target, the prepared 35-input full segments, normalization, manifests and role separation of B116/B117 (`data116.load_prepared`), the causal availability construction unchanged. K10 is not used. Missing data or hash drift fails loudly. No synthetic or mock data.

Training (`b128_gp_residual/train128.py`). Four production fits, units V1_r2_k0, V2_s1_k0, V3_q3 and V4a, seed 1701, one fit each. Per epoch, one rule per segment and the batch order come from `train116.epoch_segments(prepared, unit, 1701, epoch)` and `data116.batches(..., batch_size=16, shuffle_seed=1701 * 1000 + epoch)`. TRAIN loss rows: segment F mask and finite anchor. Loss: normalized MSE. AdamW lr 0.001 with the weight decay of the branch, gradient-norm clip 1.0, ReduceLROnPlateau patience 3, factor 0.5, min_lr 1e-5. Native CUDA through `train116.configure` (deterministic algorithms, cuDNN disabled, no TF32, no AMP, two CPU threads). No automatic retry and no extra seed.

Selection. The earliest strict minimum of the equal-weight seven-rule physical VAL MSE on the B112 common VAL support; strict-best weights saved on every improvement.

Stopping (B117/B119 rule). Stop at the first complete epoch with at least 50 validated epochs AND at least 10 consecutive epochs actually using lr <= 1e-5 AND at least 20 epochs since the last significant improvement (score < significant_best * 0.999): status CONVERGED, also when the fit deadline passes during that same epoch's validation. Safety caps: 200 epochs or 6 h per fit; reaching a cap without the rule gives status SAFETY_CAPPED_NOT_CONVERGED. The deadline is checked before TRAIN and VAL batches; partial or unvalidated updates are never selected and their counts are preserved. After every complete epoch an atomic self-contained `latest.pt` (model, optimizer, scheduler, all RNG states, history, counters, best weights) and `history.json`, `recovery.json` are written.

Qualification (`train128.py --qualify`, zero optimizer updates), on the first two real V1_r2_k0 D10 TRAIN segments with at least one F label and a finite anchor in their first 64 rows, on the GPU:

- the initialized output equals the normalized anchor exactly on every finite-anchor row;
- full-sequence and per-step outputs agree within 2e-5;
- prefix causality (the first k outputs equal those of the first k rows alone) and future causality (altering rows after k leaves the first k outputs unchanged);
- a finite backward pass with every parameter gradient finite;
- zero optimizer updates (weights after backward equal the initialized weights);
- every non-head array equals `data/.b117_focused/smoke/weights.npz`, the two head arrays are zero.

A failed qualification stops the chain; no fit runs.

## 5. Progress reporting

`diagnose128.py` and `train128.py` write `data/.b128/progress.json` atomically, append `data/.b128/events.jsonl`, and print one ASCII line at least every 30 s and at the end of every item or epoch. The line carries the phase, unit, fit index k/4, epoch, batch b/nb, rows done/total in this epoch, elapsed seconds of the fit and overall, mean seconds per completed epoch (or item), the ETA to the minimum-epoch boundary (50) and to the safety cap (the smaller of 200 epochs and 6 h), the last VAL MSE, the best VAL MSE and its epoch, the learning rate and the stop counters. The diagnostic line carries items done/total, rows scored, elapsed and ETA. `queue128.py` writes `docs/paper/b128_status.md` (refreshed every poll) and `data/.b128/workflow/status.json`.

## 6. Queue, GPU rules and caps

`queue128.py --diagnose` runs `diagnose128.py` as a CPU child in the foreground with the pinned environment plus `CUDA_VISIBLE_DEVICES=-1`, mirroring progress. The default mode requires a complete diagnostic and then runs a hidden sequential GPU chain: qualification, the four fits, then `audit128.py` on the CPU.

Idle gate as in `b125_untried/queue125.py`: three consecutive polls with GPU memory < 1024 MiB and utilization < 10 % and no other process whose command line holds a `ces_prediction` `experiments` `.py` script; poll every 30 s. The queue never stops or kills any other process (B125, llama-server, or anything else). Before the idle gate the queue takes an exclusive single-instance lock `data/.b128/workflow/queue.lock`; a second launch while a `queue128.py` process holds the lock exits at once, so two B128 queues never wait on each other. A lock whose process no longer runs `queue128.py` is stale and is replaced.

Yield rule. B125 (resume registered in `PREREGISTRATION_B125_ADDENDUM1.md`) may hold or wait for the GPU. If `data/.b125/workflow/status.json` or `data/.b125/workflow/resume1/status.json` reports state `waiting_for_gpu` (in a status file refreshed within the last 300 s, so that a stale file of a stopped B125 queue does not block B128 forever) while B128 is waiting, B128 exits with state `yielded_to_B125`, without retry, so the two gates never deadlock; the author relaunches B128 later.

Caps: GPU wait 72 h from launch; GPU wall 30 h from the moment the idle gate passes (qualification and four fits); per fit 6 h or 200 epochs (the fit budget is also cut at the GPU wall end); CPU audit 4 h after the GPU chain. Reaching a cap stops the chain with its state recorded; no clock reset and no automatic retry.

## 7. Statements, judgement rule and expectations

Audit (`b128_gp_residual/audit128.py`, CPU, independent): a NumPy functional LSTM replay of every selected VAL prediction from `best.npz` plus the anchor, without importing the producer model, within atol 0.05 eV and rtol 1e-4; history, scheduler and stopping arithmetic; then the statements.

All statements use the equal-weight seven-rule physical VAL MSE on the B112 common VAL support, all methods on identical rows. Relative change = 100 * (MSE_candidate / MSE_reference - 1) percent. Interval: paired 20,000-draw shot-cluster bootstrap, seed 20261201 + unit index (V1_r2_k0 = 0, V2_s1_k0 = 1, V3_q3 = 2, V4a = 3), the same cluster multiplicities shared across the seven rules, 2.5 and 97.5 percentiles. A draw in which any of the seven rules receives no row is rejected and redrawn until 20,000 draws are accepted, as in the B116 and B118 audits; the number of rejected draws is reported per statement, and the audit stops without a statement if more than 2,000,000 draws are generated. Each statement reports the point estimate, the 95 % interval and whether the interval excludes zero. A lower error is established when the upper endpoint is below zero, a higher error when the lower endpoint is above zero; otherwise no difference is established.

- R1, per design: GP-residual LSTM against GP+fast (TX specialized, the stored `{rule}__F__val.npz`).
- R2, per design: GP-residual LSTM against the causal GP alone.
- R3, V1_r2_k0 only: GP-residual LSTM against the B117 direct LSTM and against the B119 anchor LSTM (diagnostic VAL predictions of part (a)). V2_s1_k0, V3_q3, V4a: NOT RUN (no comparator checkpoints).
- M, per fit: CONVERGED or SAFETY_CAPPED_NOT_CONVERGED. Statements of a non-converged fit are reported with that label and are not read as a property of the architecture.

All four designs are reported, none is primary. The four-design arithmetic average of the relative change is descriptive, without interval. The intervals condition on the fitted weights and selected checkpoints and omit retraining and selection uncertainty. VAL was used for checkpoint selection, so these comparisons are exploratory.

Expectations: R1 uncertain, no direction assumed. R2 expected lower than the causal GP. R3 expected lower than B117 and B119 on V1_r2_k0.

Paper sentences, placed under question 1 of `PAPER_DESIGN.md` section 1 (the lowest-error causal estimator against interpolation); the neural row stays a comparison row and the framing does not change. The sentence is chosen by the number of designs in which R1 establishes a lower error (upper endpoint below zero); every case quotes the per-design point, 95 % interval and zero exclusion in the table next to it. Every design name in a sentence carries its M label: a SAFETY_CAPPED_NOT_CONVERGED design is written `<design> (not converged)`, for example "V2_s1_k0 (not converged)"; in the no-design sentence the non-converged designs follow "four designs" as "(not converged: <designs>)":

- All four designs: "On reused validation rows, a recurrent residual on the causal GP changed GP+fast MSE by [per design with M label: point, 95% interval, zero exclusion] in each of four designs; the comparison remains exploratory."
- One to three designs: "On reused validation rows, a recurrent residual on the causal GP established a lower error than GP+fast in [designs with M label] and did not in [designs with M label] ([per design with M label: point, 95% interval, zero exclusion]); the comparison remains exploratory."
- No design: "A recurrent residual on the causal GP did not establish a lower error than GP+fast in any of the four designs [(not converged: designs), if any] under the evaluated causal contract; matched refits on an untouched campaign with repeated seeds would test whether this holds."

R2, R3 and M are table rows with their expectations above; they carry no registered paper sentence.

The measurement that would overturn a negative result: matched refits of the GP-residual LSTM and GP+fast on an untouched campaign with repeated seeds, scored on identical rows.

## 8. Pinned environment

Every child process gets the inherited environment with every `CES_*` variable removed and exactly these added:

```
CES_DATA_DIR=<repo>/data
CES_DROP_STUCK_TARGETS=1
CES_TI_SPIKE_CUT_EV=3000
CES_PER_SHOT_NORM=0
CES_SEQ_NORM_EXPANDING=0
CES_SEQ_ZERO_MC=1
CES_SEQ_ZERO_VT_HISTORY=1
CES_SEQ_ZERO_VT=1
CES_SEQ_BATCH=16
CES_SEQ_DEVICE=cuda
CES_SEQ_TRAIN_CTX=0
CES_SEQ_EVAL_CTX=0
CES_SEQ_LOSS=mse
CES_SEQ_SELECT=mse
CES_LR=.001
CES_SEQ_FIXED_EPOCHS=0
CES_B116_TARGET=F
CES_B116_RULE=MIXTURE7
CUBLAS_WORKSPACE_CONFIG=:4096:8
CES_B128_TARGET=F
CES_B128_SCOPE=GP_ANCHORED_RESIDUAL_LSTM_TRAIN_VAL
CES_B128_SEED=1701
CES_B128_OUTPUT=<repo>/data/.b128
```

The diagnostic child additionally gets `CUDA_VISIBLE_DEVICES=-1`, recorded in its output. Every script asserts these values before work.

## 9. Sources, outputs and wiring

New files only, under `ces_prediction/experiments/b128_gp_residual/`. Frozen modules are imported, never edited (`b116_temporal/{common116,data116,models116,train116}.py`, `b119_anchor_lstm/{common119,models119}.py`, `b105_merit/trees105.py`, `b75_availability/{stage_fits,common75}.py`). The source guard compares every B128 script, this registration and its addenda, and `docs/paper/b128_plan.md` with their committed blobs, and the imported frozen files likewise. Between stages (diagnostic, qualification, each fit, audit, publication) only the `.py` entries of the recorded source dictionaries must agree, so committing an addendum or an updated plan while the chain runs does not stop it; every guarded file must still equal its committed blob at each check, so no guarded file may carry uncommitted edits while B128 runs. A guarded file that exists in the working tree but not in HEAD also fails the check; this includes a new file matching `PREREGISTRATION_B128*.md`. An addendum is therefore drafted outside `ces_prediction/experiments/` under another name, then copied to `ces_prediction/experiments/PREREGISTRATION_B128_ADDENDUM1.md` and committed in one step, because a stage check that falls between the copy and the commit would fail. The guard compares the working-file bytes with the raw committed blob, and this checkout converts line endings on `git add` (`core.autocrlf=true`), so the draft, and any plan edit committed while B128 runs, must be UTF-8 without a byte-order mark and with LF line endings only; the copy step refuses a draft that contains a CR byte or starts with a byte-order mark.

Wiring: `common128.py` (paths, pins, guard, progress) -> `data128.py` (causal GP anchors, TX predictions, row alignment) -> `diagnose128.py` (part a) -> `models128.py` -> `train128.py` (qualification, four fits, VAL export) -> `queue128.py` (diagnostic child, idle gate, GPU chain, status) -> `audit128.py` (independent replay, statements) -> `docs/paper/b128_diagnostic.json/md`, `docs/paper/b128_gp_residual.json/md`, `docs/paper/b128_status.md`. Ignored state under `data/.b128/`. The author plan is `docs/paper/b128_plan.md`. The root `README.md` wiring table, `HANDOVER.md` and `ces_prediction/experiments/README.md` list these readers. Nothing under `data/` is committed.
