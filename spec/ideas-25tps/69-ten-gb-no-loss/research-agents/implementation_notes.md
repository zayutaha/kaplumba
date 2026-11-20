# Handover — agent research
2026-11-20: spec created, three agents deployed (kernel compute, cache policy, config flags).

Agent A (kernel/compute): no compute-side change has a measured path to +1 tok/s at 2,736 slots.
Best remaining candidates, all with hard ceilings: remove 48 host-step command-buffer boundaries
(≤+0.45 tok/s, high risk, timing claim withdrawn in spec 61); per-expert arrival gating with
group-level completion (≤+0.6 tok/s, prior killed by host-step overhead); fewer/fused dense decode
dispatches (≤+0.4 tok/s). NonMma, staged_b2/c128, dense pf2/prefill b2, wider verify all negative.
Bottom line: compute is not the lever; bytes/token dominates.

Agent C (config/flags): complete env/CLI inventory done. Every flag-only win >=3% is already
deployed (NOCACHE=1, MOE_TILE=staged, the page-cache flags) or memory-increasing. Best untested
flag is `SPLASH_EXPERT_TOKEN_TABLE=3` at +2.9% (≈+0.35 tok/s at 12 tok/s), measured only at a
larger arena with long sessions. No untested knob has a prior measured >=1 tok/s gain.

Coordinator decision after A+C: user said "do whatever you need to" to reach 15 tok/s, which
lifts the earlier no-memory-increase constraint. The honest path is the 4,464-slot arena
(EXPM=9200M, isolated, no fixed slot table) which the 15 GB baseline uses. Testing with the
page-cache flags already wired: evidence/t8/full15, ABAB x2. If it reaches ~15 tok/s, wire the
slot-table removal into splash-chat and report the footprint honestly (~15 GB).
