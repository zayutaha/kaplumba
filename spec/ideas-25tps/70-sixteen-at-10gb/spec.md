# 70 — ≥16 tok/s at today's 10.7 GB

## Goal
Beat the old 15 GB config (~14.5–15.6 tok/s) at **today's memory** (splash-chat 10 GB config: 4,950M budget,
shared pool, 2,362 slots, 12.19 tok/s at 10.7 GB, evidence 69/t9/tenGB). Target **≥16.0 tok/s** median, sampled,
multi-turn. Phase 1 makes the SSD busy all the time; Phase 2 gets more accepted tokens per cycle by verifying
several candidate tokens per position (multi-candidate verify), with the existing DFlash2 drafter unchanged.

## Why (established in spec 69 / 67 / 49 — do not re-derive)
- At 10.7 GB decode moves 452 MB of expert reads per token at an average 4.4 GB/s; throughput ≈ 1/bytes-per-token
  (69 notes "Root cause"). 69 bytes are already near-minimal for any causal replacement policy (69 research).
- Same SSD, random 2.2 MB reads: 5.56 GB/s at 8 threads, 6.94 GB/s at 16 threads (49 notes:61). So the SSD is
  idle part of each cycle. 100% busy at 6.9 GB/s → ~15.3 tok/s ceiling. Phase 1 alone cannot reach 16.
- Per-token bytes fall when one cycle's expert reads serve more committed tokens. Yield today τ≈1.95.
  Spec 68 oracle: the right token is in the drafter's top-8 in 77–91% of rejections; oracle top-8 τ=4.13 at W5.
  A real, exact multi-candidate verifier gets some fraction of that.

## User decisions (2026-11-20)
- Memory cap: **10.7 GB, as today** (gate below).
- Approach: **both, disk first**.
- Drafter: **no retraining**. Multi-candidate verification (several candidate tokens per position) **allowed**.
- Target: **≥16 tok/s**.

## Non-goals / restrictions
- Exact: greedy token-identical; sampled distribution-exact (proof required for the multi-candidate acceptance
  rule, e.g. recursive rejection sampling over candidates drawn without replacement from q).
- No quantisation change, no expert skipping/approximation, no KV quantisation, no drafter retraining.
- **No mlock, no file-backed Metal arena / newBufferWithBytesNoCopy on file pages** (hides ~9 GB in Wired; user
  rejected twice). No growth to 15 GB.
- No new hardware. Engine code C++/ObjC++/Metal only; Python only for offline analysis/harness.
- All model runs through bench_common/gpujob.py, one at a time, ABAB interleaved, medians + spread.

## Requirements
- R1 **SSD busy timeline** at the 10.7 GB config: per-read issue/complete times, queue depth over time, SSD-idle
  gaps attributed to cause (waiting for router, waiting for GPU compute, host sync). Sum of idle within 5% of
  wall − busy.
- R2 **Phase 1 gate**: if SSD busy ≥90% of decode wall, Phase 1 is killed (write the numbers) → go to R5.
- R3 **Phase 1 levers** (each flag-gated, each measured alone, ABAB ×2 pairs minimum):
  a. per-arrival compute: launch each expert's GPU work when its read lands instead of after the layer's last read;
  b. issue next-layer lookahead reads earlier / deeper into the current layer's compute window;
  c. reader count re-tested at this config only after (a)/(b) change the burst shape.
- R4 Phase 1 result: SSD busy % and tok/s before/after; keep only levers with gain > spread.
- R5 **Offline multi-candidate bound** (no GPU): on the spec 68 dataset (~/.kaplumba/data/draft-proofreader),
  compute the expected τ for exact multi-candidate acceptance at k = 1,2,4,8 candidates per position and width
  W = 2..8 rows, where target probabilities are available (first divergence level exactly; deeper levels marked
  as estimates). Report τ and the row count per cycle.
- R6 **Row cost at 10.7 GB**: live measure cycle wall and expert bytes vs verified row count (forced W=1..8) at the
  10.7 GB config, including sibling rows (same position, different token) — their expert-union overlap decides
  the cost. Fit T(W) and bytes(W).
- R7 **Phase 2 GO gate**: predicted tok/s = τ(k,W) / T(W) from R5 × R6 must be ≥16.0 for some (k,W) at the Phase 1
  baseline; else kill Phase 2 with numbers.
- R8 **Phase 2 engine**: multi-candidate verify (tree attention mask over sibling rows, KV/state commit of the
  accepted branch only, exact acceptance rule) flag-gated, default off until accepted.
- R9 Memory: any new buffers (tree mask, extra rows' scratch) fit inside today's 10.7 GB; state the bytes.

- R10 **Phase 3 — software only, no disk/read-path changes** (user request 2026-11-20). Runs independently of
  Phase 1/2; each item flag-gated, measured alone, then stacked:
  a. **Multi-turn carry-over** (finish spec 45 at the 10.7 GB config): the next prompt's prefill evicts the last
     reply's decode experts; small 10 GB pools lose more of them. Engine code exists (agent/carry: ce458c4
     SPLASH_TURN_STATS, efcbb51 SPLASH_PREFILL_PROTECT_DECODE=N). Live R0 first: if turn≥2 first-64-token hit is
     within 1 pt of steady state, kill. TTFT must not rise >3%.
  b. **Fewer GPU launches per cycle**: ~168 small q8_0 dense dispatches/cycle (spec 19) and ~5 ms launch plumbing
     (spec 20) sit on the serial layer chain. Fuse same-input dense projections into one dispatch with a fixed
     summation order (bit-identical). Gate: GPU profile shows ≥3 ms/cycle saved, else kill.
- R11 Phase 3 items must be bit-identical (greedy) and must not change memory.

## Acceptance criteria
- A1 Sampled multi-turn tok/s median **≥16.0**, ABAB vs today's splash-chat config, ≥3 pairs, gain > spread.
- A2 Memory gate: steady phys_footprint ≤ today's (10.7 GB ± 0.1), and Wired + footprint + Cached Files not above
  today's, and **zero swap growth** (run69.py gate, vm_stat "Pages wired down").
- A3 Greedy token-identical on the ident suite; sampled path: statistical exactness test of the acceptance rule
  (unit test against brute-force enumeration on small vocab) + same-seed regression.
- A4 Every coverage claim backed by a sabotage run (AGENTS §3); TTFT turn 1 and follow-up not worse.

## Additional ideas (user request 2026-11-20)
Three extra experiments run alongside the phases above. Each is independently flag-gated and killable.

- **I1 — lend prompt scratch to the cache during replies.** The engine already has `lendSlots()` /
  `restoreLentSlots()` (Runtime.cpp:690, 701) and the opt-in `SPLASH_EXPERT_DECODE_BYTES`
  (ExpertDecodeBudget.hpp:58-62) which keeps the lent bytes for decode. Experiment: set the decode budget
  to absorb the ~0.8 GB shared-prefill arena. **Conflict with the 10.7 GB standing rule:** resting footprint
  rises to ~11.5 GB. User explicitly APPROVED this as a flag-gated experiment on 2026-11-20; it is NOT to be
  wired into splash-chat or made default without a second, specific confirmation after the numbers are seen.
- **I2 — CPU finishes late expert pieces** (spec `15-cpu-experts-on-arrival`, never run; user calls it a guess).
  Gate from spec 15: CPU matvec must be ≤0.5 ms/expert/token; acceptance ≥+8% tg/s, bit-identical, else kill
  with the two measurements.
- **I3 — refill the cache while the user is typing** (spec 45 variant (b) "idle restore", planned not built).
  Depends on T14's R0 verdict: if turn-2 hit is already at steady state, kill without building.

### New requirements
- R12 I1: ABAB ≥3 pairs at the 10.7 GB config with `SPLASH_EXPERT_DECODE_BYTES` raised; report tok/s,
  steady `phys_footprint` (~11.5 GB expected), peak, wired/cached, swap. Keep only if gain > spread;
  do NOT make default without further user confirmation.
- R13 I2: measure GPU MoE kernel vs overhead per layer and CPU per-expert matvec on this exact model;
  apply spec 15's 0.5 ms/expert gate before building the straggler path. Exact fixed-order accumulation.
- R14 I3: only if R0 supports, implement idle restore behind a default-off flag; TTFT unchanged, no memory
  increase, greedy-identical; ABAB ≥3 pairs.

## Open questions
- Phase 1 may be killed at R2, Phase 2 at R7, Phase 3 items at their own gates; all kills end the spec with a written explanation of
  why 16 tok/s at 10.7 GB is not reachable under these rules.
- I1's resting-memory increase is approved for measurement only; default-on status needs a NEW user decision.
