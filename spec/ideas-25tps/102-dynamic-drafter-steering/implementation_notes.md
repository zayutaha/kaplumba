# implementation notes
- Literature: arXiv 2511.09844 (dynamic drafter steering); ROME arXiv 2202.05262; Steer2Edit arXiv 2602.09870.
- 2026-11-24 agy (cxjob OK), report in agy-report.md. MEASURED: faithful forward with target output.weight
  reproduces q (|Δα1| = 0.0006). Oracle per-step residual corrections: α1 0.950 (support ceiling 0.960) vs 0.713
  today (ledger +40.7%). 11 closed-form variants (full ridge, low-rank SVD r=8..128, fused PCA, ROME rank-1,
  neuron-conditioned scaling): held-out Δα within ±0.0005 of shuffled controls. NO-GO: the ideal correction exists
  per step but is not linearly predictable from draft-time features across requests; only a learned nonlinear map
  (= training an adapter, excluded by the user) could chase it — consistent with ft3 (LoRA) +0.8%.
