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

Agent B (cache/policy): validated simulator (LRU 53.04% / Belady 74.16% at 2,362 slots,
sabotage 16.42%) tested every causal policy: decayed LFU 17–22%, 2Q dual-queue 18–31%, router-score
victim 52.2–52.9%, frequency-among-oldest-8 53.22% (+0.18pp = noise), multi-row pinning 52.9–53.2%,
per-block caps 49.5–53.0%. None closes the 21-point gap. Structural reason: reuse gaps are p25 2,068 /
median 2,293 / p75 8,535 accesses (one cycle = 2,080), so closing the gap needs ~5–7 cycles of
lookahead; the engine has one block. Static top-2,362 by full-trace frequency scores 45.6% — the
hot set drifts, so frequency cannot substitute for recency. Robust across row interpretations
(rows 0–1: LRU 56.9 / Belady 77.0; row 0: 59.5 / 78.3). Simulator at
/private/var/folders/tp/wz3877_s1z756p1kcsz3_d4h0000gn/T/opencode/agentB/.
Conclusion: information, not implementation, is the blocker — only more slots help.

Coordinator decision after A+C: user said "do whatever you need to" to reach 15 tok/s, which
lifts the earlier no-memory-increase constraint. The honest path is the 4,464-slot arena
(EXPM=9200M, isolated, no fixed slot table) which the 15 GB baseline uses. Testing with the
page-cache flags already wired: evidence/t8/full15, ABAB x2. If it reaches ~15 tok/s, wire the
slot-table removal into splash-chat and report the footprint honestly (~15 GB).
