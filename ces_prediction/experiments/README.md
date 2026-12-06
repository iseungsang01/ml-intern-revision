# Current experiment index

Start at `paper/README.md`, `RESULTS.md`, `NEXT.md`. Open this index only for implementation provenance.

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

Each batch follows `PREREGISTRATION_B{number}.md` in this directory. Each B148-B151 implementation directory contains `common{number}.py`, `run{number}.py`, `verify{number}.py`. Full wiring: `paper/SOURCES.md`.

Current reports/audits: `paper/evidence/{stem}.json`, `b{number}_checks.json`; generated explanations: `paper/b{number}_*.md`. B148 is verified complete. For B149-B151 use live server `data/.b{number}/status.json`. B149 -> B150 -> B151 proceeds only after predecessor verification; failures stop pending work.

Frozen sources and registrations retain paths/hashes. Do not resume historical batches automatically. Earlier wiring: `archive/research_history/2026-12-07/ces_prediction/experiments/README.md`.
