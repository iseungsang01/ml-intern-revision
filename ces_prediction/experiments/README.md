# Current experiment index

Start at `docs/paper/README.md`, `RESULTS.md`, `NEXT.md`. Open this index only for implementation provenance.

| Task | Implementation | Result stem |
|---|---|---|
| Native-rate BES maxima, peak timing and trend | [B170 registration](PREREGISTRATION_B170.md), `b170_native_bes/run170.py` | local `data/current/b170_native_bes/` |
| Native BES summary and change-loss ablation | [B171 registration](PREREGISTRATION_B171.md), `b171_bes_attribution/run171.py` | local `data/current/b171_bes_attribution/` |
| Zero-CES TCN/LSTM/boosting | `b135_zero_ces/`, `b136_enhance/` | b136_enhance |
| RTCAKENN-style adaptation | `b147_rtstyle/` | b147_rtstyle |
| EpICL | `b144_epicl/`, `elice_epicl_import/` | b144_epicl |
| Stored scenario figures | `b146_figures/` | local `data/current/figures/` |
| Targeted corrections | `b148_targeted/` | b148_targeted |
| Long TCN/LSTM routes | `b149_neural/` | b149_neural |
| TSMixer-style estimator | `b150_mixer/` | b150_mixer |
| ZERO/past-ALL_CES fusion | `b151_fusion/` | b151_fusion |
| Conditional TCN uncertainty | `b152_uncertainty/` | b152_uncertainty |
| B152 short local V1 dispatch | `b152_dispatch/dispatch152.py`, `PREREGISTRATION_B152_A1_LOCAL.md` | same B152 audit |
| Distributed execution | `compute_dispatch/dispatch.py`, `PREREGISTRATION_B151_B153_A2_DISTRIBUTED.md` | same B151-B153 audits |
| Ensemble numeric precision | `b152_precision/readout.py`, `PREREGISTRATION_B152_A3_PRECISION.md` | same B152 audit |
| Sensor/feedback/delay controls | `b153_sensor_feedback/` | b153_sensor_feedback |
| Frozen V1-V4 TCN ensemble | `b154_cross_design/` | b154_cross_design |
| Fresh common chronological evaluation | `b155_validation/`, `PREREGISTRATION_B155.md` | b155_validation |
| Matched TCN past-sensor removal | `b156_current_tcn/` | b156_current_tcn |
| B155 neural readout recovery | `b155_neural_readout/`; registered addenda A1-A3 | same B155 neural report |
| Claim/component/condition readout | `b157_claims/` | b157_claims |
| Fixed TCN/LSTM mean and causal GP examples | `b158_reference/` | b158_reference |
| Matched NBI/Mirnov information | `b159_information/` | b159_information |
| B159 local share | `b159_dispatch/`; addendum A1 | same B159 audit |
| TRAIN support and stepwise error | `b160_support/` | b160_support |
| Calibrated prediction intervals | `b161_intervals/` | b161_intervals |

Registrations: `PREREGISTRATION_B*.md`. Full source/test wiring: `docs/paper/SOURCES.md`.

Reports/audits: `docs/paper/evidence/`. Current work: `docs/paper/NEXT.md`. Registration alone does not mean execution.

Frozen sources and registrations retain paths/hashes. Do not resume historical batches automatically. Earlier wiring: `archive/research_history/2026-12-07/ces_prediction/experiments/README.md`.
