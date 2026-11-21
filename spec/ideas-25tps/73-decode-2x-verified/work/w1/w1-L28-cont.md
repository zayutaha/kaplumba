# L28 / contrarian — CPU P-cores (AMX/NEON/SME) as a second compute engine for arriving experts

## Frame attack (before any idea)

**The lens asks the wrong question.** It assumes compute is a scarce resource that a second engine can add.
In the calibrated frame it is not: `wall_cycle = G + B(1−f)/R`, G = 32.73 ms/cycle fixed GPU+host,
read term = 140.26 ms/cycle at BASE (B = 971 MB/cycle, f = 0.301, R = 4.84 GB/s); overlap o ≈ 0 today
(FACTS.md:131-134). The SSD term is **4.3× the entire fixed GPU+host term**. Moving expert matvec from
Metal to CPU leaves B, f and R untouched — it only touches G. So L28 cannot change bytes/token, hit %,
rate, or τ. It is, at best, an `h` (overlap) lever.

**Killer FACTS numbers:**

- **h = 1 (hide ALL fixed GPU+host work) → 14.65 tok/s**, not 24.4 (frame.py, FACTS.md:139; recomputed:
  wall = max(32.73, 140.26) = 140.26 ms → 2055/140.26 = **14.65**, DERIVED). L28 can never hide more than
  h = 1, and realistically only the GPU slice of G, so 14.65 is a hard ceiling on this lens alone.
- Even the *combined* stack `h=1 + R=6.69 + cut 12.4% wasted bytes` = **23.12 tok/s** (FACTS.md:142;
  recomputed wall 88.89 ms → 23.12, DERIVED) — **still short of 24.4**, and that combination assumes three
  levers, of which L28 supplies only one. With today's R and bytes, L28 alone tops out near 13 tok/s.
- **Make expert compute literally free → 13.15 tok/s.** Remove the *entire* MoE GPU bucket (16.68 ms/cycle,
  MEASURED at the 15 GB ledger, FACTS.md:43; no 10.7 GB bucket exists, FACTS.md:48): G′ = 16.05,
  wall = 156.3 ms → **13.15 tok/s** (DERIVED). Removing only the missing-expert half (hit 52%, FACTS.md:14)
  → 12.5 tok/s. That is the whole prize: +2–8%, from deleting 100% of MoE compute. No CPU design can beat
  "free", so this is an absolute bound, not a pessimistic one.

**Exactness is a proof burden, not a property of "fixed-order".** The lens title claims "exact fixed-order",
but a fixed reduction *order* is necessary, not sufficient: bitwise identity also requires identical FMA
behavior, fp32 accumulation precision, dequant math and bf16 rounding across two different ISAs (Metal
matmul2d vs AMX/NEON). The repo already has the negative precedent: whole-layer CPU dense projections were
BUILT and REJECTED as "non-deterministic ... a race or a hazard, not rounding" (P16, SIXTY_LOG.md:401-408).
A six-format quant dequant path (IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS, Q2_0/IQ4_NL — FACTS.md:68-69) is a harder
bit-identity target than the dense kernel that already failed. Any bit drift changes logits: greedy flips
argmax when top-2 are close; sampled output is no longer distribution-exact (WORKER-RULES.md:4).

**The missed angle:** h ≈ 0 is not caused by a missing compute engine — it is caused by *there being no
independent work during a read-bound cycle*. The shipped stack already fills the read window with GPU
`ResidentSplitOverlap` + 1-layer lookahead (integrator report L28 §Blocker, citing splash-chat:26,39;
ExpertStore.hpp:150, ExpertStore.cpp:4093-4117, ExpertLookahead.hpp:3-8), and the only other independent
work (future verify rows) is on the dead list (per-arrival compute KILL: whole MoE bucket 16.7 ms and
~3.5 ms per extra host step, F8c-b.md:12, F8c-a.md:98, 70/LOG.md:15-17; 67 01-codex-answer.md:21).
Adding a CPU pool does not manufacture independent work; it competes for the same unified-memory bus that
feeds the 5.77 GB/s SSD path (FACTS.md:16) and for P-cores already running the readers at
`QOS_CLASS_USER_INTERACTIVE` (D18/P17 KILLs, SIXTY_LOG.md:157-162, 394-413). So the CPU path can be
**net negative**: one extra host step is +3.5 ms/cycle → 11.64 tok/s (DERIVED, from 11.88 model BASE).
If anyone wants overlap, the lever is read scheduling / lookahead (L20/L21), not a second compute engine.

---

### IDEA 1 — Kill L28-as-posed: "arriving-expert CPU matvec" is a compute-location change with a 13 tok/s ceiling

- lens / stance: L28 / contrarian. This record *is* the kill: it accepts the mechanism and still fails 24.4
  and the exactness gate.
- mechanism: (as posed) dequantize each missed expert on a P-core pool when its `pread` lands and write a
  fixed-order combine buffer; GPU `moe_expert_load` repack still fills the arena. Contrarian finding: even
  if this works perfectly it only removes ≤16.68 ms/cycle of GPU work and adds host steps.
- exact because: **not established.** Fixed combine order alone cannot guarantee token-identical greedy or
  distribution-identical sampling across Metal vs AMX/NEON with six quant formats; P16's built-and-rejected
  CPU dense path (SIXTY_LOG.md:401-408) is the warning. Must reproduce Metal's fp32 accumulation tree and
  bf16 store bit-for-bit before the idea is even exact-eligible.
- memory delta: +~4 MB combine buffers, carved from the 0.35–0.40 GB non-Metal residual (FACTS.md:60);
  total stays ≤10.7 GB — but memory is not what limits this idea.
- gain arithmetic: Remove all 16.68 ms MoE (G′=16.05): wall = 156.3 ms → **13.15 tok/s**; misses only:
  12.5 tok/s (DERIVED from FACTS.md:43,48,131-133,14). Against measured 12.19 that is +2–8%, and one extra
  host step (+3.5 ms, source above) erases most of it (11.64 tok/s, DERIVED). 24.4 tok/s needs wall
  = 84.22 ms (DERIVED from FACTS.md:32,15); L28 cannot get below the 140 ms read term on its own. **KILL as
  a 2× lever.**
- dead-list check: closest = idea 15 `cpu-experts-on-arrival` (15-cpu-experts-on-arrival/spec.md:6,11-14;
  PARTIAL, gate ≤0.5 ms/expert/token and ≥+8% tg/s never measured — F8a-a.md:21) and 67 "release cold
  experts to GPU as reads finish" KILL (F8c-b.md:12, 01-codex-answer.md:21). Changed condition since the
  kill: here the CPU is idle during ~140 ms of reads (capacity is free; SIXTY_LOG.md:394-398), but that
  changes *feasibility*, not the *bound* — the 16.68 ms bucket and ~3.5 ms/step overhead still cap the gain.
  No changed condition invalidates the 24.4 kill.
- cheapest offline test: replay one cycle's misses from `69…/t3/oracle/routes.jsonl` through a C/NEON
  microbench of the six dequant matvecs; record ms/expert/token and a bit-compare vs a saved GPU dump.
  Kill if >0.5 ms/expert/token (spec-15 gate), if any output bit differs, or if projected ms/cycle saved
  < 3.5 ms (one host step).
- confidence: **high** that L28 alone cannot reach 24.4 (absolute free-compute bound); **low** that any
  bit-exact six-format reimplementation survives the offline gate.

### IDEA 2 — Missed angle, also killed: use idle P-cores on *non-expert* fixed work (lm_head/drafter) to manufacture h

- lens / stance: L28 / contrarian. The only reframing that targets the `h` lever L28 is supposed to own —
  and it still misses.
- mechanism: while SSD reads feed experts to the GPU, run the fixed dense GGUF work (lm_head Q6_K 0.53 GB,
  drafter, dense 15.22 ms bucket — FACTS.md:43,55) on P-core AMX instead of trying to beat the GPU at the
  16.68 ms expert matvec; the point is to hide a slice of G, not to compute arriving experts.
- exact because: same unmet burden — GGUF Q8_0/Q6_K dequant and reduction order must match Metal bit-for-bit;
  P16 (SIXTY_LOG.md:401-408) shows a CPU dense path has already failed determinism once.
- memory delta: ~0 (reuses resident dense weights); stays ≤10.7 GB.
- gain arithmetic: remove the whole 15.22 ms dense bucket: G′ = 17.51, wall = 157.8 ms → **13.0 tok/s**
  (DERIVED). Even with h = 1 the frame caps at 14.65 tok/s (FACTS.md:139); the 24.4 target needs 84.22 ms,
  which requires the byte/R cuts L28 does not provide (FACTS.md:144-147). **KILL.**
- dead-list check: closest = P16 "CPU takes whole layers of dense projections" KILL (SIXTY_LOG.md:401-408)
  and 70 "persistent repack / CPU scheduling" KILL/PARTIAL needing a "no overhead margin" waiver
  (F8c-b.md:73, EXTREME_LOG.md:70). No changed condition: non-determinism and the 13 tok/s bound are unchanged.
- cheapest offline test: none worth running — the bound (13.0 tok/s) and the P16 determinism precedent kill
  it before a microbench. If insisted on: bit-compare a single lm_head Q6_K row's CPU output against a saved
  GPU dump; kill on any bit difference (guaranteed by the P16 pattern).
- confidence: **high** kill.

## Bottom line for the coordinator

L28 is not a path to 24.4 and should be ranked with the byte-cutting levers, not the 2× levers. Absolute
bounds: free expert compute → 13.15 tok/s; perfect overlap of all fixed work → 14.65; the best *three-lever*
combination that includes overlap → 23.12. The exactness gate (bit-identity across ISAs for six quant formats)
is unmet and has a built-and-rejected precedent (P16). The plausible real contribution is +2–8%, largely
erasable by a single ~3.5 ms host step, with a real chance of being net-negative due to bus/P-core contention
with the SSD readers. Keep it flag-gated and default-off; spend kill-test effort on the byte/capacity lenses
instead.
