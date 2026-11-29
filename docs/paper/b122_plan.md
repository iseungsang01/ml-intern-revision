# Neural PINN constraint pilot

Author requested actual neural PINN trials, individual/combined constraints, and data-based feasibility of geometry/fields. B121 audited TRAIN diagnostics precede this pilot. Registered protocol: ces_prediction/experiments/PREREGISTRATION_B122.md.

Six matched variants on each of four original units, one fixed seed: unconstrained NN, positive NN, relaxation-equation PINN, empirical derivative-bound NN, NBI-forced equation PINN, combined positive/equation/rate/heating PINN. The differential equation residual is computed by autograd and contributes to neural training; this is not B98's low-order equation-only fit. Context is causal at decision time; actual current/mid-row coordinates are used, no invented observations.

Geometry inventory establishes relative channel topology, not calibrated metric geometry or Te/ne. This pilot does not fake a full spatial transport PDE from missing fields. Physical assumptions and coordinate/calibration gauge ambiguity remain explicit. The conditional coordinate derivative holds the already observed decision prefix fixed.

Same restricted anchored/valid-NBI support for all variants and seven rules. Internal-TRAIN GP+fast reference on identical VAL rows; no outer TEST. Minimum100epochs and low-LR plateau;500epoch/one-hour per-fit safety limits,26h GPU allocation and28h total CPU boundary. No automatic scientific retry or new fit beyond the24 registered trajectories. Every child hidden; no other GPU process stopped.

Live data/.b122/workflow/status.json and progress.json; human docs/paper/b122_status.md. Independent CPU analytic forward/derivative/statistical audit before publication. Final result docs/paper/b122_pinn.json/md and b122_constraints.png. Go gates are exploratory VAL evidence, not a TEST improvement or physical discovery.
