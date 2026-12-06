# AGENTS.md

Answer the author in Korean. Work from the repository root in Windows PowerShell with `py`; console `print()` output must be ASCII.

## Default context: current paper only

Read `README.md`, `paper/README.md`, `paper/RESULTS.md`, `paper/NEXT.md`. Read `CLAUDE.md` as the short agent pointer. Do not preload historical notes, old batch lists, huge result JSON, old manuscripts or archive trees. For a specific implementation/method question, read `paper/METHODS.md` and follow only the relevant row of `paper/SOURCES.md`.

The author selected **Ti estimation with zero current-shot CES from the start**, with minimum necessary comparisons/validation. Ti is main; rotation is supplementary only with same-condition evaluated evidence, otherwise future work. Current replay is segment-based, not established full-shot continuity. Existing original-code RTCAKENN performance is not reproduced by the scalar adaptation. Do not rebuild the author's question in response to reviews.

Current handover/contracts are under `paper/admin/`. Current report JSON/audits are under `paper/evidence/`, literature under `paper/references/`, data facts under `paper/data/`. Physical old-to-new paths and the pre-migration commit are in `archive/layout_manifest.json`. Full former notes are under `archive/research_history/`, other old documents under `archive/legacy_docs/`. Search defaults use `.rgignore`; expand only when needed. Historical RUNNING/QUEUED text never authorizes resuming work.

Local data layout is in `paper/DATA.md` and ignored `data/layout_manifest.json`: raw CSVs are in `data/raw/ces/`, current figures in `data/current/figures/`. Use `tools/data_layout.py` to resolve old data paths or explicitly wrap an authorized legacy command. Data organization does not mean Elice artifacts have been downloaded; inspect local availability. Never commit data or private migration inventories.

## Non-negotiable rules

- Register each scientific batch before execution: commit/push `PREREGISTRATION_B*.md`, then run. Never edit a committed registration; resolve prospective changes in a committed addendum. Preserve failures and provenance. New work goes in new files.
- Real data only; missing data must fail loudly. Explicitly pin all CES data-treatment variables. TRAIN-only normalization, causal inputs and identical paired scoring rows. No fabricated observations or silent fallback.
- Preserve source/model hashes. Do not edit `ces_prediction/model_iter009.py`, `model_iter002.py`, `archive/legacy_docs/paper/ppcf/earlier_line/`, or existing training code during an active GPU run. Current report-bound code/registrations retain original paths; inactive files moved intact are mapped in archive/layout_manifest.json. Reproduce an old full pipeline from its recorded commit rather than silently rewriting frozen paths. Read the archived CLAUDE core contract before modifying the old model API/data shapes.
- Every manuscript number comes from result JSON via generators. `paper/build_results.py` generates the current compact results; old LaTeX still uses `gen_v2.tex`. Do not type result numbers into manuscript/records. Run `py ces_prediction/check_records.py` after record changes.
- Report all four validation designs equally. Results: point estimate,95%interval,zero exclusion. No wins/beats/outperforms/first/novel claims. Negative findings name the measurement that could overturn them. No same-task superiority from different devices, input regimes or error definitions.
- GPU/new fitting needs author authorization. Run authorized compute on Elice, not the local PC. Never stop other GPU processes. Currently audited queues are complete; no automatic next scientific batch.
- Commit and push only verified task files on the checked-out branch. No force push, pushed-history rewrite, skipped hooks, PR opening/merging without request, data/secrets commits or unrelated user edits.
- Read or reversible work proceeds within authorization. Mail/messages/publishing require explicit user authorization. Do not disclose personal details in external requests.
- Consult official Claude API by default for substantive design/interpretation/review, using bounded redacted requests (Fable routine,Opus adversarial); never send credentials/identity/raw observations/private reasoning. Authorized anonymized aggregate results may be sent. Preserve attempts/usage; API advice is not verified fact. Existing401/no_retry failure under `data/archive/runs/b138/review/` is unavailable review, not approval; do not blindly retry. New fits still require registration and TEST-informed plans remain exploratory.
- Literature: check local `data/literature/INDEX*.md` and PDFs before claiming full text absent. NN-CES source-of-record: `paper/references/nnces_source.md` and `.json`, PDF `data/literature/Lee2026NeuralNetworkbased.pdf`. Preserve historical API input provenance.
- Manuscript acceptance estimates only from an independent grader supplied the two PDFs and `archive/legacy_docs/paper/review_loop/GRADER_PROMPT.md`, never the working agent. Do not spawn subagents unless user/applicable instructions explicitly request delegation.
- Earlier research removed before this cleanup stays removed (last pre-cleanup commit `e86adaf`). This archive contains only already-present current-repository history; do not restore excluded research.
- Every new file is wired from README/current source index. Preserve user drafts and never include their uncommitted content in a task commit. The author authorized this folder reorganization; its private render/helper moves are under archive/local_work/ and recorded under ignored data/maintenance/migrations/physical_cleanup/. Further unrelated moves still need task scope.

## Checks

```powershell
py paper/build_results.py
py tools/check_paper_workspace.py
py ces_prediction/check_records.py
py -m pytest -q
```

Run tests after code changes; after training/data behavior changes also qualify on real data before production. This paper-view reorganization does not authorize model retraining or manuscript-wide claims. For detailed legacy data layout or an old experiment, open only the needed archived section.
