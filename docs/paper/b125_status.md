# B125 stopped by author

{
  "state": "stopped_by_author",
  "stopped": 1796095642.1628935,
  "automatic_resume": false,
  "complete_fit_count": 23,
  "planned_fit_count": 24,
  "partial_checkpoint_validated_epoch": 1,
  "final_full_audit": "NOT RUN: final fit incomplete; no all-model aggregate or GP-relative scientific verdict",
  "receipt": "data/.b125/workflow/hybrid_resume1/author_stop_direction_20261201.json"
}

All completed fits and the validated partial checkpoint are preserved. No automatic restart.
The following is a saved-history inventory, not an independently audited model comparison. No TEST.

| Design | Model | Complete file | Converged | Validated epochs | Best epoch | Low-LR streak |
|---|---|---|---|---:|---:|---:|
| V1_r2_k0 | direct | True | True | 100 | 59 | 17 |
| V1_r2_k0 | gaussian | True | True | 132 | 117 | 10 |
| V1_r2_k0 | huber | True | True | 131 | 111 | 34 |
| V1_r2_k0 | observer_continuous | True | True | 128 | 112 | 10 |
| V1_r2_k0 | observer_discrete | True | True | 100 | 58 | 12 |
| V1_r2_k0 | student | True | True | 123 | 111 | 26 |
| V2_s1_k0 | direct | True | True | 129 | 113 | 10 |
| V2_s1_k0 | gaussian | True | True | 124 | 84 | 10 |
| V2_s1_k0 | huber | True | True | 117 | 83 | 10 |
| V2_s1_k0 | observer_continuous | True | True | 118 | 84 | 10 |
| V2_s1_k0 | observer_discrete | True | True | 112 | 84 | 10 |
| V2_s1_k0 | student | True | True | 106 | 84 | 10 |
| V3_q3 | direct | True | True | 100 | 14 | 50 |
| V3_q3 | gaussian | True | True | 100 | 59 | 11 |
| V3_q3 | huber | True | True | 100 | 28 | 42 |
| V3_q3 | observer_continuous | True | True | 100 | 36 | 28 |
| V3_q3 | observer_discrete | True | True | 100 | 14 | 50 |
| V3_q3 | student | True | True | 100 | 34 | 30 |
| V4a | direct | True | True | 100 | 8 | 50 |
| V4a | gaussian | True | True | 100 | 49 | 15 |
| V4a | huber | True | True | 100 | 17 | 41 |
| V4a | observer_continuous | False | None | 1 | 1 | 0 |
| V4a | observer_discrete | True | True | 100 | 46 | 18 |
| V4a | student | True | True | 100 | 10 | 48 |

Final fit is author-interrupted; this is not evidence of failure to converge. All four designs are listed; final full audit NOT RUN.
