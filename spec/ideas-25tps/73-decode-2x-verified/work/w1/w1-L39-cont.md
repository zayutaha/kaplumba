# L39 — contrarian attack on "thresholds tuned for 15 GB"

Lens L39 = PREFETCH_LIMIT / AHEAD_READERS / read-ahead depth / slot margins. Stance = contrarian.

## Frame attack (the three required questions)

**1. What must be true for L39 to contribute to 24.4?**
In the calibrated frame `wall_cycle = G + B(1−f)/R` (FACTS.md:131, G=32.73 ms fixed, R=4.84 GB/s), a
threshold knob can touch only `B` (bytes/cycle, via prefetch bytes) and `f` (page-cache-served share). It
cannot touch G, R, τ, or h (overlap) — those belong to L17/L19/L25/L32. 24.4 needs ≤174–185 MB/token
(FACTS.md:33; model/calibration.txt:59 → 173.6), a ÷2.56 cut in B. The entire pool of threshold-controlled
bytes is the unused prefetch: 80.78 GB = **12.4% of all reads** (FACTS.md:13). Removing *all* of it at f
fixed gives **13.21 tok/s** (model/calibration.txt:55; FACTS.md:140) — +1.0, not +12.2. So L39 can never
be the path to 2x. At best it is a small multiplier on other levers.

**2. Which FACTS number makes it impossible?**
- FACTS.md:13 + :140 — 12.4% of bytes is the whole addressable pool, worth +1.0 tok/s ceiling.
- D30 is the decisive live null: hit +5 pp, reads −10%, **MB/token flat (450→452)**, tok/s 9.095 vs 9.055
  (paired −0.11, spread 0.80) — `w0-F8d-b.md:36`, FACTS.md:25. A knob that moves hit does not move tok/s
  unless it moves bytes.
- Capacity cliff is at ~2064 distinct pairs/cycle vs 2362 slots (FACTS.md:92) — ~300 slots of headroom,
  so eviction/margin thresholds sit above the cliff and cannot buy much hit.
- D19: SSD ceiling 6.69 < 6.875 gate, and even 6.94 → only 15.3 tok/s (`w0-F8d-b.md:25`, FACTS.md:86/138).

**3. The angle everyone missed — prefetch *is* the page-cache L2.**
The frame's lever (b) cuts bytes while holding f=0.301 fixed. That is unphysical here. With READ_CACHE=1
(`splash-chat:35`), read-ahead pages are deliberately left in the OS file cache so the matching demand read
is a memory copy (`ExpertStore.cpp:388-391`; FACTS.md:87-88) — that is what buys +1.72 tok/s (D21,
`w0-F8d-b.md:27`). The 12.4% "unused" prefetch is plausibly the *feedstock of f*. Cut PREFETCH_LIMIT and f
falls with it. So the standalone sign of a prefetch retune is unknown and quite possibly ≤0; this explains
why every prefetch knob test was flat (ideas 09/11/36/38/39, `FACTS.md:114`, `README.md:13,15`). L39's only
*positive* value is conditional: once L17/L19/L32 saturate the SSD, the same 12.4% becomes worth
20.3 → 23.1 = **+2.8 tok/s** (DERIVED, FACTS.md:139/141) — still 1.3 short of target, and contingent on
work outside this lens.

Two corrections to the lens statement itself:
- "Slot margins" are **prefill-only**: `SPLASH_PREFILL_SLOT_MARGIN` sets prefill rows/command in
  `RuntimeArenas.hpp:104-120`; shipped value is already 8 (`splash-chat:43`, down from default 32). Decode
  gain = 0. Do not spend a kill-test on it.
- The read-ahead constants were tuned on *M5* hardware (`ExpertStore.cpp:288-300`: 1 MiB pieces, 8 readers,
  measured on M5 Max/Pro) and AHEAD_READERS=6 was validated at **9200M / ~4464 slots**, not 2362
  (`spec/expert-stream-all/plan.md:88`, `implementation_notes.md:67`; shipped `splash-chat:31`). So "wrong
  for 10.7 GB" is true in the weak sense — but the dead list already killed reader-count ideas (D18,
  `w0-F8d-b.md:24`) and the byte budget caps the payoff at +1.

## IDEA — Prefetch-limit retune as a POST-saturation companion, not a standalone

- **lens / stance:** L39 / contrarian (attack: retune only where the frame says bytes are binding).
- **mechanism:** Lower `SPLASH_EXPERT_PREFETCH_LIMIT` (10 in `splash-chat:30`; source default 6, max 16,
  `ExpertStore.cpp:2146`) toward the count of next-block experts actually consumed by the demand read,
  measured on `routes.jsonl` (592 cycles × 48 layers, 8 rows, `FACTS.md:101`). Deploy **only** in a build
  where SSD is saturated (h>0, R≈6.69) and READ_CACHE stays on; do not ship it alone. Because read-ahead
  pages feed the page-cache L2 (`ExpertStore.cpp:388-391`), the acceptance gate must be on Δ(bytes) **and**
  Δf jointly, not on hit rate.
- **exact because:** Prefetch changes only *when* an expert's bytes arrive; expert selection, routing,
  verify-row union, top_k/top_p sampling and the acceptance rule are untouched. Greedy tokens are
  token-identical and the sampled distribution is unchanged.
- **memory delta:** 0 MB arena (fixed 4950M/2362 slots); fewer in-flight prefetch pieces in staging;
  Cached Files expected to *drop*, which the user permits (only growth is forbidden).
- **gain arithmetic:** Standalone, f fixed: −12.4% bytes → 13.21 tok/s, +1.02 over 12.19 (MEASURED
  baseline/DERIVED lever, `model/calibration.txt:55`). With f coupling, standalone likely ≤0 (GUESS — no
  offline f-vs-prefetch curve on disk). Post-overlap: h=1 + R=6.69 = 20.3 → with the same cut 23.1
  = **+2.8 tok/s** (DERIVED, FACTS.md:139/141). Even then total 23.1 < 24.4, so this is a companion, not
  a solution.
- **dead-list check:** Re-proposes 09 (margin-aware overprefetch — dead: extra prefetch cost +20% bytes,
  no tg/s, `README.md:13`), 36/38/39 and D30 (`FACTS.md:114`, `w0-F8d-b.md:36`). Changed condition:
  all kills were in the slack-SSD regime (o≈0, SSD not saturated; D30's custom binary also lacked
  READ_CACHE, FACTS.md:26/135). Proposal is gated on the SSD being the binding constraint, a condition
  none of those tests had. If that gate is not reached, this idea is dead by construction.
- **cheapest offline test:** Python over `69…/t3/oracle/routes.jsonl`: for each cycle × layer count
  prefetched experts actually consumed by the next demand union at 2362 slots, build a byte-vs-depth
  curve, and run an LRU page-cache model over that read stream to estimate Δf per depth. No model load.
  Sabotage: permute cycle order (destroy locality); a real prefetch/f signal must collapse.
- **confidence:** low — the f coupling makes even the sign of the standalone gain unknown, and the only
  positive case depends entirely on other lenses succeeding first.

## Bottom line
Zero ideas from L39 reach 24.4. The lens's whole addressable pool is 12.4% of bytes = +1 tok/s at best,
with a plausible f-driven loss that cancels it. Its one useful role is a small (+2.8 in the best case),
strictly conditional companion to the overlap levers L17/L19/L32 — and only after they make the SSD the
bottleneck. Slot margins are prefill-only and contribute 0 to decode.
