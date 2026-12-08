# B177 — fixed relative error tolerance

Apply the author-specified band [0.5, 2] times the frozen non-negative prediction to all B174 arms, including TRAIN_mean, on all paired B172 VAL and B174 TEST rows. There is no fitted band or selection. Report empirical coverage, relative undershoots and overshoots classified by whether CES is below or above the band, and mean band width. Report all rows, by shot, and truth below 500 eV versus at least 500 eV as descriptive strata. Read the reused TEST as exploratory point estimates only. Legacy V1–V4 are NOT RUN.

Run `py ces_prediction/experiments/b177_native_bes_tolerance.py` and `--verify`. Results are ignored under `data/current/b177_native_bes_tolerance/`. Existing Claude 401/no_retry provenance applies.
