# B195. Thesis readout using median percentage error

Compute the median of 100 times absolute temperature error divided by positive observed CES, using each original paired test cohort and no altered filtering, fits or model selection. Keep 10 ms change MAE and previously reported grouped MSE intervals as separate secondary quantities. Use audited B155 and verified B171, B180, B183 and B188 predictions, require exact high-rate support equality and reproduce original arm RMSE before deriving each median. Reuse the verified B192 common-frame medians and report both the arithmetic mean and median of its three per-shot medians. Preserve the previously published thesis interpolation medians for all validation designs. B188 is descriptive and cannot identify NBI information uniquely attributable to 1 ms BES.

Run `py docs/paper/thesis_percentage_results.py` for local JSON under `data/maintenance/b195_thesis_percentage/`.
