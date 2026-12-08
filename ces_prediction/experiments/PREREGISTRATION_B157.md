# B157: claim-specific contribution and operating-condition readout

The author asks for distinct claims, the sub-experiments needed for each, where/how much error changes, and which information has the largest value. This is CPU-only analysis of fixed B155/B156 predictions and actual archived inputs. No fitting, model selection, new mixture, label cleaning or evaluation cohort change. Register/commit/push before accessing condition-specific predictions. Global B155 accuracy and contrasts have already been read, so this additional analysis is explicitly exploratory, not a fresh confirmation. Preserve all original reports and preregistrations.

## Claims and controls

1. Absolute CES-free report accuracy: all concurrent neural-family means and the fixed mixture, RMSE/MAE/bias and paired contrasts against the development-mean constant reference. No operational accuracy tolerance is invented after seeing error. Lowest point error is descriptive, not evidence of a universally selected estimator.
2. Past sensor information: original history TCN versus B156 current-sensor TCN, same architecture, initialization, fitting budget, timing/availability metadata and rows. B156 remains the source of its prespecified whole-cohort contrast.
3. Diagnostic complementarity: full TCN versus its BES-only and ECEI-only controls. These are conditional modality contributions; they are not additive main effects or a complete factorial decomposition.
4. Representation: full TCN versus LSTM and Mixer with the same available history. The snapshot MLP contrast changes both structure and temporal availability and is not substituted for claim 2.
5. Combination: fixed TCN/Mixer mean versus both constituents. A comparison only against the weaker constituent cannot establish an advantage over both. No new combination or evaluation-selected gate.

For component value, use one denominator and identical rows: P_A=100*(MSE(ablated_A)/MSE(full_TCN)-1) for removing past sensors, BES, or ECEI. Positive values mean loss from removal. Also report absolute MSE and RMSE differences. Compute paired differences between these penalties using the same bootstrap draws; claim a resolved ordering only if that difference excludes zero. Do not add penalties or compare different reference denominators as a decomposition of physical information. The comparisons concern these fitted estimators, not identified physical causation.

## Conditions fixed before their errors are inspected

Report the whole cohort and every cell of each separate axis, without searching their cross-product:

- Time from initial retained sensor: [0,.1), [.1,.5), [.5,1), [1,3), [3,infinity) seconds, matching prior bins.
- Detector change: RMS rate of change of the thirteen development-normalized sensors from the preceding actual row. Only same-shot pairs with finite values for every sensor, positive elapsed time and elapsed time no greater than .03 seconds qualify. Define low/middle/high by development eligible-query tertiles, not evaluation values or errors. Unavailable activity is a separate cell. This is detector variation, not a diagnosed ELM or transport state.
- Current sensor support: RMS standardized sensor level; use the development eligible-query 95th percentile as an in-support/outside-support threshold. Rows with any unavailable current sensor form a separate cell. This is a covariate-support diagnostic, not proof of causal drift.
- Evaluation chronology: chronological run groups divided into three consecutive near-equal blocks by identifiers alone. Do not use prediction errors to define blocks.

Within each cell, every model uses identical rows. Always report row and group counts, MSE/RMSE/MAE/bias and point contrasts. Use 20000 paired run-group percentile draws with a fixed per-cell deterministic seed, the same draws for every comparison in that cell. Require at least five represented groups and one hundred rows for interval interpretation; otherwise retain point readout and explicitly mark interval support insufficient. These minimum counts are not a coverage guarantee. Intervals remain conditional on fitted models; condition contrasts are exploratory and not multiplicity-adjusted.

Use row-weighted and group-equal errors, leave-one-group-out sign/ranges on the whole cohort, and seed-level source records. Independently verify grouped SSE by bincount versus add.at, direct row metrics versus grouped arithmetic, and whole-cohort B155/B156 metric identity. Source report/check hashes, support/prediction hashes and frozen data/normalization are mandatory. No synthetic measurements, label imputation, new TEST use for fitting or per-shot normalization. The four historical V1-V4 designs are not rerun or pooled; retain their original evidence separately.

## Execution and outputs

New b157_claims/readout157.py waits for both verified reports, validates dependencies, uses the exact B155 Archive and TRAIN statistics, then runs CPU thread one without a GPU model. Abort on predecessor failure or mismatch. The dataset and every CES treatment pin are inherited verbatim from the frozen B155 config. No local scientific execution. A negative/unresolved finding can be revised by prospectively fixed input/training changes or another campaign, not by selecting favourable cells here.

Ignored server artifacts contain the source manifest, status, thresholds, report and checks. Verified aggregate imports are docs/paper/evidence/b157_claims.json and b157_checks.json. Paper claim statements and tables must be generated from these or original verified reports. Wire from experiment README and paper SOURCES/NEXT. Official Claude review remains unavailable under the existing 401/no_retry record, not an approval. Commit/push before execution.
