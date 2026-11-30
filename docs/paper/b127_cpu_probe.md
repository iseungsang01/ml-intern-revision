# B127 observer runtime CPU probe

CPU-only actual TRAIN timing and equations; no GPU/hybrid speedup claim

Actual TRAIN batch shape: [4, 297, 39]; checkpoint epoch: 49.

| Runtime | CPU forward+backward median seconds | Max independent NumPy difference keV |
|---|---:|---:|
| Model | 0.233755 | 2.64729725e-07 |
| HybridModel | 0.239320 | 2.64729725e-07 |

Matched CUDA-vs-hybrid forward/parameter-gradient/stream/recovery equivalence and synchronized timing after exclusive GPU access; no automatic B125 replacement.

No optimization, no model accuracy readout, no GPU use, no modification to B125.
