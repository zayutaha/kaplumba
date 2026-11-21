# L33 — frame paths to 24.4 — stance: integrator (w1-L33-inte)

Read mode; no file but this report touched. All numbers below are DERIVED from the calibrated constants in
`FACTS.md:128-149` via `model/frame.py` (`wall = (1-h)·G + x·τ·(1-f)/R`, `tps = 1000·τ/wall`,
G=32.73 ms, R=4.84→6.69 GB/s, f=0.301, τ=2.055, x=472.6 MB/tok). I re-ran the arithmetic; it reproduces
FACTS' frame table exactly (h=1→14.65 vs 14.7, R6.69→15.31 vs 15.3, h1+R→20.25 vs 20.3, −12.4%→13.21
vs 13.2, h1+R−12.4%→23.12 vs 23.1, x-needed 173.5/392.2/498.5 vs 174/392/499 — FACTS:138-145).
The contrarian report (w1-L33-cont.md) already enumerated the single-variable ceilings; I do not repeat
them. My question is only: **which pairs multiply, and what in today's stack stops them from being paired.**

## What today's shipped stack does that BLOCKS combination

1. **Demand-first, fixed combine order serialises the two denominator terms.** Reads are issued, waited on,
   then computed and combined in one order per layer (`FACTS.md:83-85`: demand first, read-ahead never delays
   demand; staging→arena via GPU repack). o≈0 is MEASURED (`FACTS.md:26,133-134`). So h cannot be raised by
   tuning; it needs a second queue and GPU-side events, which do not exist. Until h moves, every byte cut is
   charged at the bad exchange rate below.
2. **READ_CACHE both helps and caps f.** All expert reads go through a cacheable F_RDAHEAD fd; the OS page cache
   is a de-facto L2 serving f=0.301 with Cached Files ≈3.7–3.9 GB (`FACTS.md:17,87-88`). Raising f by growing
   Cached Files is explicitly forbidden (`spec.md:32`), but raising f by getting more hits out of the *same*
   cached pages (read ordering, reuse) is a different, unblocked mechanism — the stack does not currently do it.
3. **The page-cache double copy taxes R.** Effective R=4.84 while the physical ceiling is 6.69 GB/s
   (`FACTS.md:86,131-132`; 72 T05 D19, `72-sixteen-live-tests/tasks.md:23-25`). 8 reader threads + 16 KiB
   `pread` + QOS user-interactive (`FACTS.md:83-86`) leave ~1.85 GB/s on the table.
4. **PREFETCH_LIMIT 10 / EARLY_AHEAD waste 12.4% of all reads.** 80.78 GB of 650.76 GB read is unused
   prefetch (`FACTS.md:13`). The stack already pays for these bytes, so cutting them is a free byte source —
   but it is only worth doing where the exchange rate is high.
5. **Adaptive verify couples τ to the expert union.** More rows → more commits (τ) but also a larger union of
   experts read; sibling union grows 2.09× (`SIXTY_SHORTLIST.md:128`, D15 kill). So τ cannot be priced as an
   independent lever in the stack forecast.

## The multiplication table (the integrator result)

Price of one byte cut, DERIVED by differentiating the calibrated frame at the two regimes:

| regime | tok/s | +1 ms off G (GPU/host) | −10 MB/tok (any byte cut) |
|---|---|---|---|
| today: h=0, R=4.84, f=0.301, x=472.6 | 11.88 | +0.073 | +0.207 |
| stacked: h=1, R=6.69, f=0.301, x=414 | 23.12 | **0** (G fully hidden) | **+0.572 (2.76×)** |

So byte cuts and the overlap×rate pair **multiply**: the same 10 MB/token cut is worth 2.76× more once fixed
work is hidden and the SSD runs at ceiling. Conversely GPU-kernel speedups and overlap are **substitutes** —
10 ms off G is worth +0.73 tok/s today and exactly 0 when h=1. The 24.4 byte budget moves from x≤174 MB/tok
(h=0) to x≤392 (h=1, R6.69) to x≤499 (h=1, R6.69, f=0.45) — `FACTS.md:144-145`. **Every reachability claim
is conditional on which cell of this table it is priced in.** That is the integration error to avoid.

---

### IDEA 1 — Gated overlap stack: make h movable, then charge R=6.69 to it
- lens / stance: L33 frame / integrator; pair of frame-h × frame-R × C-lens per-arrival compute (L18),
  cross-layer pipelining (L20) and GPU-side event waits (L22).
- mechanism: restructure per-layer submission so dense/router/drafter and already-arrived expert matvecs run
  on a second Metal command queue while the SSD read queue keeps fetching, and replace host sync points with
  GPU-side events under a fixed combine order (same reads, same arithmetic, same sum order). Pair with
  SSD_READERS 8→16 (R 4.84→6.69, the measured rand2m ceiling at `FACTS.md:86`). This is the *gateway*: it
  does not itself reach 24.4, it changes the exchange rate for ideas 2 and 3.
- exact because: only the schedule of independent work changes; each expert's bytes, each matvec and the
  fixed combine order are unchanged, so greedy tokens and the sampling distribution are bit-identical.
- memory delta: +<10 MB of event/command-buffer objects; no weight or arena change → total stays ≤10.7 GB.
- gain arithmetic: DERIVED — h=1 → 14.65 tok/s, h+R6.69 → 20.25 (FACTS:138,140). Alone it is short; its
  payoff is that it lifts a −10 MB/tok byte cut from +0.207 to +0.572 tok/s (2.76×) and relaxes the 24.4
  byte budget from 174 to 392 MB/tok (FACTS:144).
- dead-list check: closest = `README.md:20` "missing-33ms DONE — no hidden bucket, launch plumbing ≈5%",
  `FACTS.md:120` "dispatch fusion 0.041 ms/cycle (70 T16)", `README.md:38` "Long-context/attention overlap
  (26 h3): ≤1.2% DEAD", 72 T05 D19 ceiling 6.69<6.875 (`tasks.md:23-25`). Changed condition: all of those
  recovered an idle bucket or fused dispatch; none restructured the read→compute dependency chain or paired
  h with R. h is UNTESTED, not killed (contrarian report IDEA 2).
- cheapest offline test: parse a saved `SPLASH_EXPERT_SLOT_TRACE` (read_start/finish, ExpertStore.cpp:100,
  `FACTS.md:148-149`) and overlay kernel intervals to bound the max hideable G and current SSD busy % — no
  model load.
- confidence: **med** — the rate lever is measured; h=1 is uncalibrated (`FACTS.md:136`) and no existing code
  path is known to move it.

### IDEA 2 — Remove measured-unused prefetch AND buy f from locality, stacked on IDEA 1
- lens / stance: L33 frame / integrator; pair of frame-byte-cut × frame-f × E-lens read path (L31).
- mechanism: cut only the *measured-unused* prefetch: 80.78 GB = 12.4% of reads (`FACTS.md:13`), by
  tightening PREFETCH_LIMIT/EARLY_AHEAD or requiring demand confirmation. Separately, reorder the surviving
  reads so the existing bounded page-cache pages are reused more often — raise f from 0.301 toward 0.338
  **without growing Cached Files** (spec.md:32 forbids growth, not reuse). Prefetch is non-functional and
  read order is not a result, so outputs cannot change.
- exact because: dropping bytes nobody consumes and reordering reads change neither the expert weights read
  nor the matvec/combine math; only which cache page answers a read.
- memory delta: **negative** — 80.78 GB fewer read bytes, Cached Files unchanged or smaller; frees headroom.
- gain arithmetic: DERIVED — h1+R6.69−12.4% → 23.12 tok/s (FACTS:142); at x=414 the f needed for 24.4 is
  f≥0.338 (`1 − 1000·6.69/(24.4·414) = 0.338`, vs 0.301 today), giving 24.41 tok/s. The f path is
  GUESS magnitude — engine control over OS page-cache hit rate is unproven.
- dead-list check: prefetch/prediction kills 05/09/11/14/36/38/39/46 and D30 (`FACTS.md:114`,
  `README.md:8,13,15,19`; `tasks.md:30-33`), D23 (`FACTS.md:26`). Changed condition: those killed *adding*
  predicted prefetch (D30 bought +5 pt hit and got flat tok/s because its binary lacked READ_CACHE, f=0 —
  `FACTS.md:135`); this *removes* bytes that are measured-unused and prices them in the h1+R regime at 2.76×
  the baseline rate. The f-from-locality lever (same Cached Files, more hits) is distinct from the
  forbidden grow-Cached-Files lever the contrarian rejected.
- cheapest offline test: from `69…/t3/oracle/routes.jsonl` (`FACTS.md:101`) plus cycle logs, count prefetched
  experts actually consumed next cycle (exact unused fraction) and simulate a fixed-size page cache under
  current vs reorder-read order to bound Δf. Pure offline.
- confidence: **med-high** on the 12.4% byte cut (measured), **low** on Δf=+0.037 pt.

### IDEA 3 — The replacement gap is re-priced by the stack: only ~2.2 hit-points needed, not 21
- lens / stance: L33 frame / integrator; pair of frame-byte-price × A-lens replacement (L01).
- mechanism: fund a real (non-oracle) replacement improvement only *behind* IDEAs 1+2. At h0 the LRFU→Belady
  gap (21.1 pt, `FACTS.md:91`) was worth ~208 MB/tok but paid only +0.207 tok/s per 10 MB — chasing the
  whole gap was correctly killed. After h1+R−12.4%, only 21.8 MB/tok of extra cut remains to reach 24.4;
  at 9.84 MB/tok per hit point (409 routed/tok × 1 pt × 2.405 MB/read, `FACTS.md:14,70`) that is **2.2 hit
  points**, ~10% of the Belady gap — priced at 0.572 tok/s per 10 MB, i.e. 2.76× more.
- exact because: replacement changes only *which* experts are resident; the router, reads, matvec and combine
  are unchanged, so tokens and distribution are identical.
- memory delta: 0 MB (same 2362-slot arena, same ≤10.7 GB).
- gain arithmetic: DERIVED — x_needed(24.4, h=1, R6.69, f=0.301)=392.2; x after IDEA 2=414.0; gap 21.8
  MB/tok = 2.21 hit-points; h1+R+cut+2.21pt → 24.4 tok/s. Standalone at h0 the same 2.21 pt would be
  +0.46 tok/s — hence "re-priced", not "un-killed on the merits".
- dead-list check: `FACTS.md:115` "replacement: LRFU/frequency/hot-pin/layer-aware, Hawkeye +0.5 pt,
  horizon-limited Belady = LRU" and `README.md:11,17,21`. Changed condition: those were aimed at closing the
  whole ~21 pt gap at h0 where the exchange rate was 0.207/10 MB; here only 2.2 pt is required (still 4.4×
  the best measured real policy gain of +0.5 pt) and it is charged at 2.76× the rate. This is a conditional
  re-pricing, not a claim the old kill was wrong.
- cheapest offline test: on routes.jsonl, simulate one real policy variant and measure hit Δ; convert via
  9.84 MB/tok per pt and feed x = 414 − 9.84·Δ hit into `frame.tps(h=1,R=6.69)`. If Δ<2.2 pt, kill.
- confidence: **low-med** — the arithmetic is solid, but 2.2 pt is 4.4× the best real policy gain ever
  measured here.

## Pair that does NOT multiply (planning warning)
GPU/host kernel speedups (01 gpu-step-diet, `README.md:5`; 19 dense-kernel-bandwidth kill, `README.md:22`)
and overlap are substitutes: 10 ms off G is +0.73 tok/s at h=0 and exactly 0 at h=1 (DERIVED from the frame).
R6 must not double-count both; once IDEA 1 lands, fund bytes (IDEAs 2/3), not G.

## Integrator verdict for R6/R7
Every equation-level path that clears 24.4 requires the same pair: **h→1 and R→6.69 first, then a byte cut**.
With h=0 the byte budget (174 MB/tok) is below the Belady oracle floor (254, FACTS:37) — impossible. The
best stack the frame sanctions today is 23.12 (IDEA 1+2's byte cut), 5% short; the remaining ~22 MB/tok
(IDEA 3) or +0.037 f is the last mile, and neither has a proven offline mechanism yet. No new hardware, no
Cached Files growth, no output change, no memory growth is used anywhere above.
