# w1-L45-inte — L45 "compute-for-bytes", stance integrator

Read: FACTS.md (all), LENSES.md, spec.md, WORKER-RULES.md, dead lists (F8b-a/b/c, README, 70 SIXTY_SHORTLIST, 72 tasks).
Source read only: `gguf_repack.metal`, `QuantFormat.h`, `ExpertStore.cpp` (wt-59-t4i). No model run, no build, no edits outside this file.

**Integrator summary (the point of this lens):** compute-for-bytes is *not* a standalone 2x lever — its only exact
forms are (a) lossless recoding of expert bytes, which generic zstd measured at just −3.9% (F8b-c:25), and
(b) bit-compaction of the arena slot (~6.25% spare, see Idea 3). Alone these are +0.1…+1 tok/s.
What makes them matter is multiplication: in the frame's best stacked arm
`h=1 + 6.69 GB/s − 12.4% unused prefetch = 23.1 tok/s` (FACTS:142), only ~5.3% *more* byte cut is needed
to reach 24.4 (DERIVED below). So L45 is the **last-mile multiplier, not the engine**.
What blocks it today: `o≈0` (fixed G never overlaps SSD reads, FACTS:133) and repack is a batched
pure format transform (gguf_repack.metal:195-207, ExpertStore.cpp:3475-3495), so neither the byte cut
nor the hiding of the added compute exists in the shipped stack.

---

### IDEA 1 — Decode losslessly-coded expert bytes inside the mandatory repack kernel
- lens / stance: L45 × L04 (lossless on-SSD recoding) × L23 (fewer bytes per miss); integrator pairing with C overlap (Idea 2).
- mechanism: Expert reads are staged as native 110-byte IQ3_S blocks then transformed/tile-scattered into arena
  planes by `moe_expert_load`/`gguf_repack_group` (`gguf_repack.metal:195-207,224-239`). That GPU transform is
  *unavoidable* (skipping it was killed: F8b-c:28). Extend `gguf_repack_group` so `staging` holds a
  losslessly recoded stream: entropy-code the IQ3_S grid-index low bytes, the ninth (`qh`) bits, sign bits and
  scale nibbles field-wise, decode to the **identical 110-byte block**, then run the existing repack unchanged.
  Recode the model file offline once (read-only source → new file on SSD); no format/quantisation value changes.
- exact because: the decoder reproduces each staged byte bit-for-bit, so the repack input and hence every plane
  byte are identical to today; matvec reads identical weights → greedy tokens and the sampling distribution are unchanged.
  Proven by a round-trip bit-identity unit test over saved blocks, not by argument alone.
- memory delta: 0 GB footprint, 0 GB Cached Files (fewer bytes read, so cache can only shrink). Needs a one-off
  SSD-side recoded file (disk, not RAM). **Rule flag:** spec.md:18 forbids "change to quantisation or compression
  format" — a lossless byte recoding preserves all weights, but the coordinator must confirm it is not read as a forbidden format change.
- gain arithmetic: BASE 472.6 MB/token, τ 2.055, G 32.73 ms/cycle, R 4.84 GB/s, f 0.301 (FACTS:14,15,131).
  Alone with a GUESSed 20% byte cut: frame wall = 32.73 + 971×0.8×0.699/4.84 = 144.9 ms/cycle →
  2.055/0.1449 = **14.2 tok/s** (DERIVED; the 20% is a GUESS and must be measured). With the measured zstd
  3.9% cut it is **12.3 tok/s** (DERIVED) — noise. Stacked on the 23.1 arm of FACTS:142: that arm's wall =
  2.055/23.1 = 88.96 ms; target 2.055/24.4 = 84.22 ms; need −4.74 ms; SSD time in that arm ≈
  971×0.876×0.699/6.69 = 88.8 ms ✓; required extra cut c = 4.74/88.8 = **5.3%** (DERIVED).
  So ≥5.3% byte cut closes the last 1.3 tok/s *if* the other levers land first.
- dead-list check: zstd −3.9% / 7.83 bits/byte and xz 3.5% killed (F8b-c:25, FACTS:119); byte dedup 0%
  (F8c-a:18). Changed condition: field-wise coding of IQ3_S fields (non-uniform grid indices/signs), not
  generic byte-level zstd, **and** decode folded into repack that already costs 2.59 ms/cycle (FACTS:43).
  Direct-arena-reads kill (F8b-c:28) is not contradicted — we keep repack and add decode to it.
- cheapest offline test: read a 100 MB sample of expert blocks from the on-disk model (no load); compute Shannon
  entropy of each IQ3_S field vs the 110-byte raw layout; require a round-trip bit-identical Python decoder;
  estimate extra ALU/byte vs the repack kernel. Kill if field-wise gain <5.3% or decode ALU > ~2× repack's current cost.
- confidence: low-med — zstd's 3.9% says these bytes are nearly incompressible; the idea only survives if
  field-wise coding beats 5.3% and the format-change rule is cleared.

### IDEA 2 — Move that decode work into the SSD-wait window (make L45's compute free)
- lens / stance: L45 × L18 (per-arrival compute) × C-overlap (L17/L20); the integrator multiplier for Idea 1.
- mechanism: repack is currently one dispatch after a staged round, with read-ahead started while it runs
  (`ExpertStore.cpp:3475-3495`); demand wait does not overlap GPU fixed work (`o≈0`, FACTS:133). Split the
  repack+decode dispatch into per-arrival micro-dispatches keyed on read completion (the shipped
  `SPLASH_EXPERT_SLOT_TRACE` `read_start/finish` events, ExpertStore.cpp:100, supply the hook), preserving the
  invariant that a slot is repacked before any consumer reads it (ExpertStore.cpp:1373,1445). Added decode ALU
  then executes in the gap where the GPU is idle, raising hidden fraction h instead of G.
- exact because: pure scheduling; the per-slot repack result is unchanged and the "repacked before use" barrier is
  kept. No arithmetic reordering, so greedy tokens and distribution are untouched.
- memory delta: 0 GB (one extra tiny indirect-dispatch buffer, <1 MB).
- gain arithmetic: the frame already prices the pairing: h=1 → 14.7, h=1 + 6.69 → 20.3, h=1 + 6.69 − 12.4%
  → 23.1 tok/s (FACTS:138-142). Idea 2 supplies the h term; Idea 1's ≥5.3% cut supplies the last step to 24.4
  (DERIVED, same arithmetic as above). Without Idea 1, h alone cannot pass 20.3 and even with the prefetch fix it
  stops at 23.1 (FACTS:142) — this is why the two multiply rather than add.
- dead-list check: "retire per-block demand-read barrier" killed (F8b-c:21: disk busy 92%, idle 5.5 ms/cycle)
  and "one command buffer" killed (F8b-c:23: 1.5 ms/cycle). Changed condition: neither added compute to the idle
  time; we *place* the decode there, and our test is a measured idle-window trace at 10.7 GB (NOT measured —
  FACTS:148 says SSD busy % at 10.7 GB is unknown).
- cheapest offline test: replay any saved `SPLASH_EXPERT_SLOT_TRACE` capture to measure idle-window length and
  whether decode work fits; if no capture exists on disk, this needs a live trace (NOT offline — flag to coordinator).
  Kill if the usable gap is < the added decode time or < 4.7 ms/cycle.
- confidence: med as a *pairing*, low as a standalone — it is only valuable with Idea 1's byte cut and with the
  unmeasured h/R levers landing first.

### IDEA 3 — Bound/kill: reclaim unused IQ3_S plane bits to grow the arena
- lens / stance: L45 × L03/L06 (lossless in-RAM compaction) × L01 (replacement value grows with capacity).
- mechanism: IQ3_S plane0 is 16 B per 32-wide group, plane1 is 0 (`QuantFormat.h:157`), and each 32-bit word uses
  only bits 0-29 (grid low bytes, signs, two ninth bits, 4-bit scale — `gguf_repack.metal:203-205`,
  `QuantFormat.h:32-34`): 2 bits/word = 6.25% spare. Repack those planes 6.25% tighter, unpack in the matvec
  (compute-for-bytes: extra ALU, fewer arena bytes), and reinvest the saving as more of the fixed 4.969 GB arena
  (2362 slots → ~2520).
- exact because: bijective bit repack/unpack; identical weights and identical matvec arithmetic.
- memory delta: 0 GB total; +~6.7% slots inside the same 4.969 GB (FACTS:53).
- gain arithmetic: 6.25% smaller slots → ~2520 slots. Cache curve: LRU@2362 = 53.0%, Belady@2362 = 74.2% ≈
  LRU@4464 (FACTS:91). At +158 slots the hit gain is a small fraction of the 21.1 pt full gap (GUESS ≈ +2 pt),
  i.e. misses/token 409×0.47 → ~409×0.45, MB/token 472.6 → ~453 (DERIVED under the assumption bytes ∝ misses;
  prefetch bytes may not scale). Frame: 32.73 + 453×0.699/4.84 = 98.2 ms/cycle → 2.055/0.0982 = **~20.9 tok/s**
  (DERIVED, optimistic). This is a *bound*, not a 2x path; the matvec unpack cost is unmeasured and could erase it.
- dead-list check: "lossless BF16 exponent packing → +190 slots" killed (F8b-c:30; D01 kill: ≤0.06 GB ≪ 0.45 GB)
  and L03-style compaction is FACTS:119-adjacent. Changed condition: we target the 2.006 MiB arena slot's own
  unused high bits, not host BF16, and reinvest in slots rather than footprint — but the measured 6.25% is the
  same order as the old kill, so this is reported as bounded/weak, not revived as a plan.
- cheapest offline test: simulate the repack on a sample of experts, count unused high bits per word (expect 2/32);
  feed the resulting slot count into the routes.jsonl cache sim (FACTS:101) and the frame; kill if hit < +2 pt.
- confidence: low — the spare-bit fraction is measured, and the derived ceiling (~21 tok/s at best, likely much less)
  is below target; included to close the L45 bound, not as a recommendation.

---

**Bottom line for the coordinator:** no L45-only path reaches 24.4. The one worthwhile use of compute-for-bytes is
Idea 1 as the final ≥5.3% byte cut stacked on the already-required h/R/prefetch levers (Idea 2 supplies the
placement), with the on-disk format-rule question settled first. Idea 3 is a measured bound and should be logged as
weak, not funded.
