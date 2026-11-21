# w1-L01-cont — L01 (replacement @2362), stance contrarian

Frame attack first, with the numbers that decide it:

- **The 21-pt gap is real, but it is a bound, not a target.** FACTS.md:36-38: oracle (Belady) replacement
  @2362 = 74.2% hit → 105.5 reads/token → ~254 MB/token → **19.7 tok/s**, still far under 24.4. I re-ran
  the frame model (`model/frame.py`): BASE 11.88, x=253.8 → **19.02 tok/s** (DERIVED). Even perfect
  replacement cannot deliver 2x, so L01 cannot be a path to 24.4 on its own.
- **Every causal policy tested is ≤ LRU.** `69-ten-gb-no-loss/implementation_notes.md:151-169`: decayed
  frequency 56.2/56.2/55.2/49.7/42.7/34.5/29.9%; LRFU 44.5/31.0/19.5%; hybrid next-use H=0..24 all
  *exactly* 56.2% (= LRU); H=48 (one full cycle) 56.8%; only H=∞ 74.7%. The 21-pt headroom "requires true
  future knowledge and cannot be captured by any causal policy available here" (same lines). The shipped
  1-layer lookahead is H=1 → zero eviction benefit.
- **The realisable part is unmeasurable.** H=48 gives +0.6 pt hit; via frame (hit 0.520→0.526, x
  472.1→466.2) that is **11.89 → 12.01 tok/s, +0.12** (DERIVED), inside the ±0.2–1.0 measured spread
  (FACTS.md:12). Causal L01 gain = 0.
- **Negative result of my own check (reported because it refutes my first hypothesis).** I replayed
  `routes.jsonl` offline (82 MB, Python, no model) with the exact `analyze_routes.py:19-35` logic:
  LRU@2362 = 653,211/1,231,515 = **53.04%**, Belady@2362 = 913,276/1,231,515 = **74.16%**
  (MEASURED, matches 69 notes:130 exactly). Every record has `rows=8`, `verify_rows=[2]`, `selected`
  len 88 = 8×(10 routed + sentinel 512) — verified on all 28,416 records — but the loader counts *all 8*
  logged rows. Restricting to the 2 active rows gives 16.2 distinct (block,expert) pairs/layer → ~778
  pairs/cycle (vs 43.3 → ~2080), LRU **56.89%**, Belady **76.97%**, gap still **20.1 pt**. So the
  "capacity cliff at ~2064 pairs, only 300 slots above it" (69 notes:143-145) **is** an artifact of the
  8-row stream — the cache is ~3× oversized for the active stream — but the *policy* gap survives. L01
  is a future-knowledge gap, not a capacity cliff. Do not use the cliff story to justify more arena.
- **Hit % is the wrong objective.** FACTS.md:24-26: D30 raised console hit +5 pt with MB/token 450→452
  and tok/s flat; the calibrated model is in bytes, not hits. The shipped page-cache L2 serves f=0.301
  of reads (FACTS.md:10,24,131). An arena-hit gain whose misses were page-cache-served is worth ~0.
  Any L01 claim must be re-scored in physical MB/token before it is believed.

### IDEA physical-bytes scoring gate for L01 (kill + reframe)
- lens / stance: L01 / contrarian — this is a *gate*, not a new policy. Replace hit % with physical
  (non-page-cache) MB/token as the score in every L01 simulator; record the causal ceiling as 0 tok/s.
- mechanism: use `69-ten-gb-no-loss/bench/analyze_routes.py` stream construction, add a page-cache LRU
  keyed on the same (block,expert) with a byte budget from the measured Cached Files 3.7–3.9 GB
  (FACTS.md:17), and count a "miss" as a physical read only when the key is absent from *both* arena and
  page cache. Re-score LRU, LRFU, frequency, hybrid H=1/24/48 and H=∞; report Δphysical MB/token.
- exact because: no engine state, no policy ships — scoring change only; no token or distribution change.
- memory delta: 0 MB (offline analysis only).
- gain arithmetic: causal replacement → 0 tok/s (69 notes:163-169); H=48 → +0.12 tok/s DERIVED
  (frame.py), inside spread; H=∞ oracle → 19.0–19.7 tok/s (DERIVED; frame.py + FACTS.md:37-38), below
  24.4. Conclusion: L01 is a small stackable at best and a dead end as a 2x lever.
- dead-list check: not a re-proposal — confirms kills 07 and 17 (README.md:11,21; 17/tasks.md:5) and
  FACTS.md:115 at THIS geometry; adds the page-cache term those sims lacked. 69 notes:163-169 already
  killed R4/R5 here. No changed condition claimed.
- cheapest offline test: DONE for the stream question — commands/output above (script: inline Python
  replay of analyze_routes.py over routes.jsonl, LRU + lazy-heap Belady, 8-row and 2-row variants).
  Remaining: add the page-cache LRU term and re-score; kill any policy whose Δphysical MB/token < 5%.
- confidence: high — the causal-zero result is measured in an already-committed sim at the exact geometry.

### IDEA page-cache-resident-first eviction (the angle everyone missed)
- lens / stance: L01 / contrarian — attack the premise that "replacement" means choosing by recency.
  The objective is f (share of reads served by the existing page cache), one of the three levers FACTS.md
  :144-147 says can reach 24.4. Choose the arena victim by OS page residency: prefer to evict experts
  already resident in the page cache, so their re-reads stay cheap; keep non-resident experts in the
  arena. No future knowledge, no output change.
- mechanism: maintain a mincore()-derived resident bitmap for expert files (24,576 possible keys,
  ~3 KB for one bit each) and bias the shared-pool LRFU/LRU victim selection toward resident keys.
  Distinct from D07: that idea changes the page-cache copy on eviction via F_RDADVISE (exclusivity);
  this one only changes *which* arena slot is chosen. Uses the shipped READ_CACHE=1 fd, no new cache.
- exact because: eviction order changes only where bytes are fetched from, never values; greedy tokens
  and the sampling distribution are unchanged.
- memory delta: 0 MB net (bitmap <1 MB; no Cached Files growth — reuse existing 3.7–3.9 GB).
- gain arithmetic: frame.py re-run: f 0.301→0.45 alone = 11.88→14.36 tok/s (**+2.5** DERIVED); with
  h=1 and R=6.69 the same f gives 25.74 tok/s — but h and R are *other* lenses' levers, not this one.
  So this is worth ~+2 tok/s at most standalone, not 2x. GUESS: whether f can actually move to 0.45 is
  unproven; the two caches overlap partially and evicting resident experts lowers arena hit.
- dead-list check: closest D07 (70/SIXTY.md:46-49; 73 F8d-a:11 — still PARTIAL/open, T10 census never
  run, 72/tasks.md:41). Kill numbers were "page cache 7.25% hits, 7–7.5% slower than F_NOCACHE, kill if
  overlap <300 MB". **Changed condition with numbers:** the shipped binary is READ_CACHE=1 +
  SELECTIVE_CACHE unbounded (FACTS.md:10), measured +1.72 tok/s with Cached Files 1.82→3.72 GB
  (69 notes:105-113); README.md:30's "engine already uses F_NOCACHE" is stale. The 7.25%-hit number was
  from the F_NOCACHE-era config and does not price the shipped L2. Mechanism also differs from D07.
- cheapest offline test: extend the scoring gate above with a page-cache LRU over expert file bytes
  (budget 3.7–3.9 GB MEASURED, FACTS.md:17) and compare physical MB/token for recency-first vs
  residency-first victims. KILL if physical MB/token does not drop ≥10%, or if a mincore overlap census
  (D07's T10) finds <300 MB overlap. No model load needed.
- confidence: low-med — the f lever is real and the D07 premise is stale, but raising f by evicting
  cheap-to-refetch experts may simply trade arena hits for page-cache hits with no net byte saving.
