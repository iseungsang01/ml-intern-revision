# B175 — native BES p99 comparison

Use all eight frozen B174 arms, non-negative outputs, the same B172 calibration shots and B171/B174 TEST rows. The reference is TRAIN_mean for level and zero change for 10 ms change. V1–V4 are NOT RUN. Reused TEST shots support exploratory point estimates only.

Report each arm's empirical p99 (ascending rank ceil(0.99 n)) of absolute level error overall and by TEST shot, mean of the largest ceil(0.01 n) level errors, and p99 absolute 10 ms change error on the same within-shot pairs as B171. Compare paired differences versus the reference. Fit non-negative symmetric and minimum width asymmetric intervals on VAL using B174 with a 99% target; report TEST coverage, mean width and coverage by shot. As a separate matched-coverage diagnostic, fit both interval shapes on TEST using rank ceil(0.99 n) and report their widths at observed 99%. TEST offsets are for diagnosis only. No network retraining or TEST-based operating-point selection. Plot the frozen VAL-calibrated intervals for the preselected PEAK arm and TRAIN_mean on all three TEST shots.

Run `py ces_prediction/experiments/b175_native_bes_p99.py`, then `--verify`. Audited result and plot inputs are under ignored `data/current/b175_native_bes_p99/`. Claude review remains unavailable under existing 401/no_retry provenance.
