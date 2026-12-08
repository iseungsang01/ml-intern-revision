# B159 A1: bounded local execution of the final NBI seed

The author authorizes moving a few pending Elice tasks to the unused local GPU for approximately two hours. This prospective execution addendum supersedes B159's Elice-only/no-local clause for the three tasks below. Commit and push before real-input qualification or fitting. No model, endpoint, input, cleaning, query, scoring or optimizer rule changes. Existing B159/B155 sources remain frozen and Elice jobs remain running.

## Fixed assignment and execution limit

Assign NBI_s15503, NBI_BES_s15503 and NBI_BE_s15503, in that order, to the local RTX 5060 Laptop GPU. These are the original final-seed tasks, not extra fits or replacements selected by error. The primary NBI contrasts therefore have matched hardware within each seed. Other arms/seeds remain on Elice. Heterogeneous hardware can produce different numerical training trajectories; no bitwise training-equivalence claim is made.

Use the existing Python/PyTorch CUDA installation without package changes. Retain batch 128, endpoint 32, full development queries/order, source masks, initialization, AdamW, dropout, cosine trajectory, epoch RNG reset and original floating-point precision policy. One local worker, CPU thread one, local allocator cap 50% (approximately 4 GiB); other GPU processes are never stopped. The cap changes execution memory, not batch size or optimization.

Allow 108 minutes from local worker startup for qualification and fitting, leaving transfer time within an approximately two-hour window. Check the budget at the beginning of an epoch before its optimizer updates. Preserve the frozen epoch-end resume checkpoint. A partial fit is returned as partial and completed later on Elice with the original remaining epochs; it is never reported as a completed model. No reduced epochs, subsampling, lower batch, early stopping by loss or unregistered fallback.

## Inputs and qualification

Materialize the exact original B155 sources, B159 sources and their recorded manifests in an isolated local source tree. Stage actual local CES files and the cleaned grid through hard links/copies; compare every raw CES/NBI hash against B159 started.json and verify the grid hash. No synthetic data or fabricated observations. Require the same split and development queries.

Independently recompute TRAIN statistics. Metadata must match exactly; numerical normalization arrays/scalars must agree within absolute/relative 1e-12. Then use the recorded Elice TRAIN constants verbatim for every local fit, so device assignment does not alter normalization. A discrepancy outside tolerance fails loudly.

Before fitting, qualify all three arms on actual development windows: equal initialization, exact nonfuture same-shot prefix/padding, independent explicit sensor masks, finite gradients, strict-FP32 CPU/GPU prediction agreement within normalized atol/rtol 1e-4. Discard qualification weights. The frozen fit function is reused in a private function namespace with the registered cache/model adapters and a time-budget status callback; its source and update loop are not edited.

## Publication into the existing queue

After each completed local task, independently replay its weights on actual development windows using a plain frozen TCN with a separately specified input mask. Require the original 0.1 eV/1e-5 tolerance and match rows, epochs, update counts and learning-rate history to the original same-seed B155 record. Save software/device/source identities, normalization, checkpoint hashes and replay checks. Partial checkpoint replay uses its saved state but does not claim final accuracy.

Transfer hash-bound bundles to a separate Elice staging folder. The importer verifies source manifests, file hashes, canonical TRAIN constants, fitting budget and allowed task identities. Install a complete directory atomically with Linux renameat2(RENAME_NOREPLACE). Never overwrite an existing Elice task directory: if Elice has already started or completed that task, preserve Elice's version and retain the local copy as unused. The unchanged server loop skips imported complete.json tasks or resumes imported partial checkpoints. This makes no changes to running source code or another GPU process.

Seal all original 21 final tasks before the original common Elice prediction/verification procedure. Every seed is retained irrespective of error. Save a separate distributed-execution receipt binding the addendum, software/device identities and imported checkpoint hashes; do not silently present the final batch as all-Elice execution. Original final CPU replay, paired scoring, group uncertainty and all four historical-design status entries are unchanged. Official Claude review remains unavailable under the existing 401/no_retry record, not approval.

New execution code: b159_dispatch/worker159.py, wired from the experiment README and current source index. Local data, transfer receipts, private SSH settings and checkpoints remain ignored.
