# B179 — illustrative dynamic BES window

Read the verified B171 TEST archive without refitting. Use existing snapshot, peak-timing-only and TRAIN mean point predictions. Enumerate 50 consecutive scored frames of a single shot, with every adjacent step within 0.5 ms of 10 ms. A window qualifies if peak timing has lower level RMSE than both references and lower 10 ms change MAE than both references (zero change for the TRAIN mean). Pick the qualifying window with the largest observed CES 90th minus 10th percentile, using shot and time order on exact ties. If joint qualification is empty, use the level-RMSE-only candidates and state that the change criterion was unmet. If both pools are empty, report no example.

Report the candidate counts and the selected window's three point and change errors. Plot all of the window's scored observations with all three estimates. This is outcome-selected illustration on reused evaluation shots, not a performance estimate or model selection. Earlier V1–V4 are NOT RUN. No GPU required.

Run `py ces_prediction/experiments/b179_dynamic_bes_case.py`, then `--verify`; store artifacts under ignored `data/current/b179_dynamic_bes_case/`. Existing official Claude 401/no_retry provenance applies.
