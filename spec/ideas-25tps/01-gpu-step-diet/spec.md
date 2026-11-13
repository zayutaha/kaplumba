# 01 gpu-step-diet — shrink the 57 ms of GPU+CPU per step
## Goal
Step = 57 ms GPU/CPU + 66 ms SSD. 57 ms for a 4-token block on a 273 GB/s GPU is not bandwidth: it is kernel-launch
gaps, CPU dispatch and the lookahead router chain (~25 ms on the critical path, spec/splash-overlap-audit/report.md).
Cut 57 → ≤40 ms. Each ms off the step is ~0.15 tg/s; 17 ms ≈ +2.5 tg/s, stacks with every other idea.
## Restrictions
Exact output (bit-identical greedy); no memory increase; no KV quant; measure ABAB; worktree from agent/stack.
## Requirements
R1 Per-step breakdown table: kernel ms, idle gaps ms, CPU ms, lookahead chain ms. R2 Fusions behind env flags, default off until A/B'd. R3 ABAB x3 medians, exactness check per fusion. R4 Keep each fusion only if ≥1 ms median gain.
## Acceptance
Step GPU+CPU ≤45 ms median on the standard prompt, identical output, committed per fusion.
