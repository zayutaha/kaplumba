# 12 drafter-critical-path — shave the serial tail after every verify
## Goal
After verify finishes, the step still does: accept/sample, draft the next block (DFlash, 16 candidates × positions),
pick candidates, detokenize. All serial, all on the critical path, never measured as a block. If that tail is
10–15 ms of a 123 ms step, halving it is ~+6%.
## Restrictions
Exact; no memory increase; no drafter weight changes.
## Requirements
R1 Measured breakdown of the serial tail. R2 At least two reductions, each flag-gated and ABAB'd. R3 tau unchanged ±0.03.
## Acceptance
Tail −5 ms median or more at unchanged tau; committed.
