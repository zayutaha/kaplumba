# 18 ane-drafter — move the guesser to the Neural Engine, which sits idle
## Goal
The drafter is small and runs on the GPU in series with everything else. The M4 Pro's Neural Engine does nothing
during decode. Run drafting there, in parallel with the GPU's verify tail, so the drafter's slice of each step (see
idea 12 breakdown) drops off the critical path. Target: −(drafter ms) per step, likely 5–10 ms → ~+6%.
## Restrictions
Exact: candidates must match the GPU drafter's (or the exact acceptance rule must use the ANE q). No memory increase
beyond the drafter weights already resident (CoreML copy replaces the GPU copy, report bytes). No Python in product.
## Requirements
R1 ANE latency + agreement measurement. R2 Gate. R3 Concurrent drafting. R4 ABAB.
## Acceptance
≥+5% tg/s with exactness preserved; committed default off.
