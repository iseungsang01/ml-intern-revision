# B196. One high-rate TCN comparison for the thesis

Use the existing B170 chronological split (seven TRAIN, two VAL, three TEST discharges), with the identical labelled TRAIN and TEST support used by B183 and B188. VAL remains separate and does not select settings in this run. This is exploratory because the three TEST discharges were previously examined. V1–V4 are all NOT RUN. Use the fixed B170/B188 CES pins verbatim, including D1 target handling, no per-shot normalization, and zero current-discharge CES input. Verify B182/B183 feature receipts and the B188 NBI input receipt. Use B188's causal NBI join with the existing timestamp tolerance and age limit, and its TRAIN-only normalization. Keep the original target, guarded waveform time windows, input lengths, and TRAIN-only feature and target scaling. No missing-file fallback.

Use one 113-slot input layout and the archived width-32 TCN (31 frames, four residual blocks, kernel 3, dilations 1/2/4/8, dropout 0.1). Train all arms from scratch with the same initialization and row order within each of seeds 17001–17003. Use the archived B182 AdamW schedule, batch size 128, gradient clipping 1, and fixed epoch 24. Zero all unused diagnostic values and their availability flags. Retain elapsed-time and valid-frame indicators in every arm. The output remains on the CES reporting grid and uses neither earlier nor later CES from the discharge.

| Arm | Inputs and loss |
|---|---|
| BES_10MS | Nine BES values on the reporting grid. Point MSE. |
| BES_PEAK_TIME | BES_10MS and per-channel peak ages. Point MSE. |
| BES_PEAK_TIME_AMPLITUDE | BES_PEAK_TIME and per-channel peak amplitudes. Point MSE. |
| BES_1MS | BES_PEAK_TIME and ten 1 ms BES waveform averages. Point MSE. |
| NBI | Six recorded NBI powers and their availability flags. Point MSE. |
| BES_1MS_NBI | BES_1MS and NBI. Point MSE. |
| BES_1MS_ECEI | BES_1MS plus archived ECEI bin means and availability. Point MSE. |
| BES_1MS_MIRNOV | BES_1MS plus archived Mirnov bin standard deviations and availability. Point MSE. |
| BES_1MS_ECEI_MIRNOV | BES_1MS plus both supplemental diagnostics. Point MSE. |
| BES_1MS_CHANGE | Identical inputs to BES_1MS, with B182's weighted 10 ms change MAE added to point MSE. The weight is 3 at or above the archived TRAIN absolute-change 90th percentile and 1 otherwise. |

The reference 1 ms checkpoint ensemble is always the fixed BES_1MS arm for input comparisons. BES_1MS_CHANGE isolates the addition of the secondary training loss and does not replace the reference. Compare waveform arms to BES_10MS and compare BES_1MS with BES_PEAK_TIME to isolate the addition of the bin averages. Compare the supplemental diagnostics and loss arm to BES_1MS, and BES_1MS_NBI also to NBI. No selection on TEST.

Average the three seed predictions in eV. Report pooled and per-discharge normalized RMSE, MdAPE, and relative MSE change for each registered pair, with the exact 10 ms change MAE and its normalization by mean CES. Report the same checkpoint estimates on the full common diagnostic support and on the frozen B192 common-frame subset, so the thesis need not use different BES checkpoints across its tables. The B192 subset is a reporting restriction only. No current-discharge CES estimator is fitted or scored in this batch. Discharge-level confidence intervals and zero exclusion are NOT READ with three reused TEST discharges. Treat effects as descriptive until tested on later independent shots.

Run `py ces_prediction/experiments/b196_matched_thesis.py --preflight` before training, then `py ces_prediction/experiments/b196_matched_thesis.py --out data/maintenance/b196_matched_thesis/run1`. Run on the available local CUDA device. Preserve input receipts, raw and cache hashes, per-seed weights and predictions, paired summaries, and a recomputation receipt, with a fresh run directory on failure. Current Claude API review is unavailable under the recorded 401/no_retry outcome.
