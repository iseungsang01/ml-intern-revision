# Current experiment index

Start at `docs/paper/README.md`, `RESULTS.md`, `NEXT.md`. Open this index only for implementation provenance.

| Task | Implementation | Result stem |
|---|---|---|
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
| Matched TCN past-sensor removal | `b156_current_tcn/{models156,run156,verify156}.py`, `PREREGISTRATION_B156.md`, `tests/test_b156_design.py` | b156_current_tcn |
| B155 sealed neural readout recovery | `b155_neural_readout/{finish,complete,support_complete}.py`, `PREREGISTRATION_B155_A{1_NEURAL_READOUT,2_SCOPE,3_SUPPORT}.md`, `tests/test_b155_neural_readout.py` | same B155 neural report; tree estimators excluded |
| Claim/component/condition readout | `b157_claims/readout157.py`, `PREREGISTRATION_B157.md`, `tests/test_b157_claims.py` | b157_claims |

Each batch follows `PREREGISTRATION_B{number}.md`. B148-B153 directories contain `common{number}.py`, `run{number}.py`, `verify{number}.py`; B152 also has `data152.py`, `preflight152.py`. Full wiring: `docs/paper/SOURCES.md`.

Reports/audits: `docs/paper/evidence/{stem}.json`, `b{number}_checks.json`; generated explanations: `docs/paper/b{number}_*.md`. B148 verified complete. Live status: server `data/.b{number}/status.json`. B149 -> B150 -> B151 -> B152 -> B153 requires predecessor verification; failures stop pending work. Registration alone is not deployment; see `docs/paper/NEXT.md`.

Frozen sources and registrations retain paths/hashes. Do not resume historical batches automatically. Earlier wiring: `archive/research_history/2026-12-07/ces_prediction/experiments/README.md`.
