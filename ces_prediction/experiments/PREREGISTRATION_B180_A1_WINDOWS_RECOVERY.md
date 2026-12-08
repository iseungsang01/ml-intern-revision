# B180 addendum — status-file recovery

Attempt one stopped on Windows when an atomic status-file replacement was denied during ENVELOPE_CHANGE seed 17001. Preserve that run and its logs. Resume by reusing only the fully written epoch-24 checkpoints from attempts with the same verified input receipt; record their hashes. Restart unfinished seeds from their original initialization and rerun their full fixed schedule. Retry transient permission errors only on progress-file replacement. All inputs, seeds, optimization, outcomes and scoring remain as registered.
