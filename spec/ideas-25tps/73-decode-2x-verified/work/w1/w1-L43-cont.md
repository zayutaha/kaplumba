# L43 / contrarian — "Memory reshuffle 2: KV/GDN state, lane state, PLE, lm_head"

## Contrarian attack on the frame

**What must be true for L43 to reach 24.4.** L43 can only help decode by freeing bytes that are added to the
4.969 GB expert arena (FACTS:53), lifting hit rate and cutting the 472.6 MB/token (FACTS:14). Reaching 24.4 tok/s
needs ≤185 MB/token — a ÷2.56 cut (FACTS:33). But even a PERFECT oracle at today's 2362 slots gives only ≈19.7
tok/s (FACTS:37-38), and Belady@2362 ≈ LRU@4464 (FACTS:91): you must nearly double the arena (+~2.37 GB) just to
match the oracle, which itself is short of target. So L43 would have to free **≥2.4 GB** to matter. Its entire
budget is ~0.1–0.7 GB.

**The FACTS number that makes it impossible.** Memory ledger FACTS:50-62: KV resident 0.109 GB (int8,
context-sized), lane/GDN state 0.276 GB + staging 0.119 GB, lm_head Q6_K 0.53 GB, PLE 0.07 GB resident —
"fixed (no format change)" or feature-loss, and "Nothing else large is movable (D04/D05/D06 kills)" (FACTS:62).
The measured workload is short (384/384/225/384 out, FACTS:12) with context far under 16384, so there is almost
no context-scaled KV to reclaim. D04's own ceiling is ~1.8% / 150 MB (70 SIXTY_SHORTLIST:79-81), at its kill bar
(72 tasks:53).

**Why even a successful reshuffle is irrelevant.** FACTS §Frame (128-149): the dominant levers are h (hide fixed
time under SSD reads), R (SSD rate), f (page-cache fraction) and wasted bytes. Cache capacity — the only thing
L43 feeds — is not one of them. The frame's most aggressive combination (h=1 + 6.69 GB/s −12.4% wasted bytes)
reaches only 23.1 tok/s (FACTS:142). L43 adds zero to h, R, f or waste, so it cannot close the remaining gap.

**The angle everyone missed (and why it is also blocked).** The only L43 move that touches the dominant lever h
is funding a **second read/staging lane** (double buffering) so the next cycle's reads overlap this cycle's GPU
work. Today there is exactly 1 staging lane (FACTS:54; RuntimeArenas.hpp:42-49) and overlap o≈0 (FACTS:133). A
second lane costs ~+0.22 GB (DERIVED from FACTS:54, staging 0.220 GB/lane); under the 10.7 GB cap that must be
stolen from KV/GDN/lane state — L43's only real contribution. But D05 killed lanes ("zero reclaim", 2 lanes
−0.205 tok/s inside spread, 72 tasks:26-29), D06 right-size was inert (72 tasks:34-37), D30 prefetch was flat
(72 tasks:30-33), and state-staging −0.119 GB = feature loss (FACTS:62). The one L43 angle that could matter is
structurally dead.

**Verdict: zero L43 memory reshuffles can contribute materially to 24.4; best case is noise-level tok/s.**

## IDEA records

### IDEA A — Double-buffer a second staging lane by reclaiming idle lane/GDN state
- lens / stance: L43 / contrarian (the only L43 move that touches the real lever h, not arena capacity)
- mechanism: The engine admits 1 decode lane (RuntimeArenas.hpp:42-49) while the state layout is sized for
  `maximumBatchWidth`=4 (Model.hpp:589; MemoryPlan.hpp:372). Hypothesis: with 1 lane, 3 lanes of GDN/lane state
  are allocated but unused. Reclaim those bytes (~0.2 GB if 0.276 GB ÷ 4 × 3 — GUESS, unverified) and spend them
  on a second staging lane so the next cycle's expert reads overlap the current cycle's GPU work (changes o≈0
  from FACTS:133 rather than just growing the arena).
- exact because: pure double buffering — same rows, same reads, fixed combine order; freed state bytes are
  provably untouched lanes (must be proven at runtime before reclaim). No quantisation or format change.
- memory delta: −~0.2 GB state (GUESS) + ~0.22 GB second lane (DERIVED from FACTS:54) → net ~0, within 10.7 GB.
- gain arithmetic: frame numbers (FACTS:136-143): hiding ALL fixed time (h=1) alone gives 14.7 tok/s — only
  +2.5 over BASE 12.19. Half-h ⇒ ~+1 tok/s (GUESS); even full h + 6.69 + waste cut = 23.1 < 24.4 (FACTS:142).
  Ceiling of this lever is structurally < 24.4.
- dead-list check: D05 lanes KILLED (72 tasks:26-29), D06 right-size inert (72 tasks:34-37), D30 prefetch flat
  (72 tasks:30-33). Changed condition: D05 tested decode-lane WIDTH (τ), not a double-buffered staging lane for
  overlap — but its "zero reclaim" finding undercuts the funding premise, so the idle-state census must clear
  150 MB first (D04 kill bar, 72 tasks:53).
- cheapest offline test: static-read MemoryPlan.hpp:230,372-373 and stateLayout sizing to see if lane state is
  allocated per decodeLaneCount() or per maximumBatchWidth=4; count rows/state lanes actually used on a 3-turn
  route trace (same census as D04). KILL if idle state <150 MB or state already sized to 1 lane. No model load.
- confidence: low — three adjacent kills plus a ~150 MB ceiling make this noise-level at best.

### IDEA B — (trap, recommend KILL without live test) make lm_head / PLE non-resident to fund the arena
- lens / stance: L43 / contrarian — documents the tempting-but-fatal reshuffle so kill agents need not re-test.
- mechanism: drop lm_head Q6_K (0.53 GB, FACTS:55) or the 24 MiB PLE row cache (FACTS:71) from resident memory
  to grow the arena.
- exact because: bytes would be identical if re-read, so it is "exact"—but the byte cost is catastrophic.
- memory delta: −0.53 GB resident (funding), +~0.53 GB SSD reads every token.
- gain arithmetic: lm_head produces logits every token; non-resident adds ~530 MB/token (DERIVED: 0.53 GB/token)
  to 472.6 → ~1000 MB/token, >2× today, so speed collapses. PLE's 24 MiB cache is already minimal and D30
  prefetch was killed (72 tasks:30-33; SIXTY_SHORTLIST:59-62). Zero upside.
- dead-list check: D30 PLE gather off path KILLED (72 tasks:30-33).
- cheapest offline test: arithmetic above is decisive; no offline run needed.
- confidence: high that this is a trap with zero gain (not a candidate).

## Overall L43 recommendation
Do not fund any L43 stage. The lens cannot produce more than noise-level tok/s because (a) the movable budget is
≤0.7 GB vs the ~2.4 GB minimum that could matter, (b) even a perfect oracle falls short of 24.4, and (c) its only
real lever (overlap via a second lane) is already killed three ways. Point the plan at h/R/f/waste lenses (L17–L24,
L40) instead.
