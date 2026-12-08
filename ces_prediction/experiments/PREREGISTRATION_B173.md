# B173 — fixed-width sweep and calibration-shot tail attribution

Freeze the B172 predictions, inputs and shot roles. Use all B172 arms with the same paired rows, no refitting or TEST-based operating-point selection. V1–V4 are NOT RUN. The three reused TEST shots support exploratory point estimates only.

With signed residual CES minus prediction, sweep VAL rank ceil((n+1)p) for p = 0.95, 0.94, 0.93, 0.92. At each rank compare the symmetric interval, the central signed order-statistic interval, and the shortest signed order-statistic interval containing that many calibration residuals (ties select earliest sorted lower bound). Report bounds as offsets to the frozen prediction, full width and TEST empirical coverage overall and by shot. Treat the three lower target ranks as sensitivity checks. The shortest method minimizes empirical VAL width at each rank; nominal performance on a new shot requires independent verification.

For SNAP and TIME_ONLY, attribute the pooled 95% symmetric VAL tails to shots: median signed residual, within-shot 90th and 95th absolute residual percentiles, lower and upper miss counts, and counts outside a fixed 800 eV radius. Also report the smallest symmetric TEST radius containing at least 95% of rows, explicitly marked post hoc diagnostic and excluded from operating-point choices.

Use verified B171/B172 archives. Run `py ces_prediction/experiments/b173_native_bes_width.py` and `--verify`; write ignored outputs under `data/current/b173_native_bes_width/`. Existing Claude 401/no_retry provenance applies.
