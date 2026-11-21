# R2d — Oracle ceiling (impossibility test)

## Verdict

**The oracle ceiling is FAR ABOVE 24.4 tok/s.** With every lever at its oracle limit at once
(Belady over the 9.52 GB unified cache + SSD 4.8 GB/s + idle 0) the P0 ledger gives
**75.3 tok/s** at today's τ = 2.4295 — **×6.17** the shipped 12.19, and **×3.09** the 24.4
target. Correcting for the hard GPU floor (G = 32.73 ms/cycle, FACTS.md:131) gives
**74.2 tok/s** (cycle = max(32.3 ms busy, 32.73 ms GPU)), essentially unchanged.
Even the *most conservative* oracle — Belady at the calibrated effective capacity 2.5 GB,
full SSD rate, idle 0 — gives **25.9 tok/s (> 24.4)**.

**This is NOT a written proof that no exact path exists.** The gap is real but it is carried by
oracle components that the shipped engine cannot realise (see §Gap carriers).

## Method / sources (all MEASURED on disk or DERIVED; no model, no build, no engine run)

- `work/r2/r2-d/oracle.py` (copies the unmodified calibrated `work/c1/c1-a/csim.py` into the job dir
  and imports it) streams `evidence/p0/trace.slots.jsonl` (629 MB, 3,302,026 lines, 632,403 reads,
  366 decode cycles). Script + full machine output `work/r2/r2-d/oracle_result.json`.
- **Sanity:** LRU at C=2.5 GB reproduces the csim baseline exactly (739.5 phys MB/cycle =
  csim `result.json:275`, target 742.1 from `split.txt`/FACTS.md:160). The new Belady code uses
  identical region keys, byte accounting ("fast iff all region keys resident") and cycle assignment,
  so only the replacement policy differs.
- Oracle cache capacity = arena **4.74 GB (assignment)** + Cached Files **4.78 GB**
  (MEASURED: mean of `evidence/p0/BASE_1/result.json sysm[].file_backed_bytes`, n=76,
  recomputed = **4.782 GB**, range 4.36–5.12; c1-a.md:74-79). = **9.52 GB**. A run at the
  measured arena bytes (4.969 GB, `c1 result.json:6-96`) gives 9.75 GB and a *higher* ceiling.
- Optimal replacement: Belady/MIN over region keys `(block,expert,projection,piece)`, byte-capacity
  9.52 GB, evict the region whose next use is farthest in the future. "Perfect exclusivity" is
  automatic (one region is either resident or not). Arena-hit experts (166,080, `c1 result.json:283`)
  generate no reads and are excluded from the read stream — this gives the read-regions the full
  9.52 GB and is the **generous** direction for an upper bound. Including them could only raise
  physical bytes (lower the ceiling), so the conclusion is unaffected.
- Ledger: `tok/s = τ·1000/(phys_MB/rate + idle_ms)`; baseline params rate 4.25 GB/s, idle 25.3 ms,
  τ = 2.4295 (calibrated so 739.5 MB → 12.19 tok/s — c1-a.md:117-133). Oracle substitutes rate 4.8
  (FACTS.md:175-177, measured random-read ceiling) and idle 0.

## Belady over the unified cache — physical bytes (DERIVED)

| cache capacity (unified, Belady) | phys MB/cycle | fast share | vs baseline 739.5 |
|---|---|---|---|
| C=2.5 GB (calibrated effective) | 451.1 | 0.563 | −39.0% |
| C=4.74 GB (arena only) | 303.1 | 0.706 | −59.0% |
| C=4.97 GB (arena measured bytes) | 292.3 | 0.717 | −60.5% |
| C=7.24 GB (arena + effective page cache) | 213.1 | 0.793 | −71.2% |
| **C=9.52 GB (ORACLE unified)** | **155.0** | 0.850 | **−79.0%** |
| C=9.75 GB (unified, measured arena) | 149.9 | 0.855 | −79.7% |
| C=12 GB | 112.5 | 0.891 | −84.8% |
| C=24 GB | 39.1 | 0.962 | −94.7% |
| C=∞ (compulsory-miss floor) | 32.2 | 0.969 | −95.6% |

At the oracle the SSD would deliver only 155 MB/cycle (≈32 ms busy at 4.8 GB/s) instead of 742 MB
(≈175 ms busy). The cache delivers 85% of read bytes without an SSD transfer.

## τ_max justification (from acceptance data in FACTS + shipped cycle log)

- τ = committed tokens/cycle = 1 (forced target token) + accepted draft tokens.
- **τ_now = 2.4295** (csim-calibrated P0). Independently confirmed MEASURED: mean `retained`
  = **2.4475** over n=1743 cycles in `spec/splash-exactness-recheck/evidence/auto/cycles.jsonl`
  (adaptive sampled mode) — computed by `oracle.py`.
- Acceptance p = 0.805 (FACTS.md:15); geometric model Σₖ₌₀ᴿ pᵏ gives 2.453 at R=2 (matches τ_now),
  confirming the model.
- **τ_max upper bounds (all justified):**
  - **8.0 — MEASURED hard ceiling.** Max `retained` in the adaptive cycle log = 8 (105/1743 cycles
    hit 8); structural ceiling = 7 proposal positions + 1 forced token (FACTS.md:74).
  - **4.22 — all positions, constant p** (R=7, FACTS.md:74): Σₖ₌₀⁷ 0.805ᵏ.
  - **3.40 — sampled-mode cap** (R=kSampledMaxRows=4, FACTS.md:75): Σₖ₌₀⁴ 0.805ᵏ. Constant p
    over-estimates later positions (acceptance decays), so this is generous.
  - **3.00 — empirical saturation check:** spec 30 all-rows 7.97 rows/cycle → τ 2.38 vs prod
    2.28 rows → τ 1.93 (FACTS.md:28); ratio 1.233 × 2.4295 = 3.00.
- The verdict is robust to the choice: the ceiling is >24.4 even at τ_now = 2.4295.

## Oracle ledger — cumulative levers (τ = 2.4295 unless noted)

| step | phys MB/cycle | rate | idle | busy ms | cycle ms | tok/s | × base |
|---|---|---|---|---|---|---|---|
| Baseline (shipped) | 739.5 | 4.25 | 25.3 | 174.0 | 199.3 | 12.19 | ×1.00 |
| + Belady unified 9.52 GB | 155.0 | 4.25 | 25.3 | 36.5 | 61.8 | 39.34 | ×3.23 |
| + SSD 4.8 GB/s | 155.0 | 4.8 | 25.3 | 32.3 | 57.6 | 42.19 | ×3.46 |
| **+ idle = 0 (full oracle)** | **155.0** | 4.8 | 0 | 32.3 | 32.3 | **75.26** | **×6.17** |
| GPU-floor corrected (max(busy, G=32.73 ms)) | 155.0 | 4.8 | 0 | 32.3 | 32.73 | 74.23 | ×6.09 |
| Compulsory floor + 4.8 + idle 0 | 32.2 | 4.8 | 0 | 6.7 | 6.7 | 362.6 | ×29.7 |

With τ_max options at the full oracle: τ=2.99 → **92.8**, τ=3.40 → **105.2**,
τ=4.22 → **130.9**, τ=8.0 (measured max) → **247.8 tok/s**.

## Gap carriers — what round 3 should chase (and what is NOT realisable)

The ×6.17 ceiling decomposes multiplicatively at fixed τ:

| component | physical effect | tok/s effect | realisable? |
|---|---|---|---|
| **Cache: LRU→Belady at fixed C=2.5** | 739.5 → 451.1 (÷1.64) | ×(part of ×3.23) | **No** — OS page cache replacement is not Belady; arena LRU-victim agreement with shipped LRFU is only 3.6% (c1-a.md:54-56, `c1 result.json:289`). Replacement family is on the dead list (FACTS.md:115). |
| **Cache: capacity 2.5→9.52 GB** | 451.1 → 155.0 (÷2.91) | ×(part of ×3.23) | **No** — effective expert capacity of Cached Files is only 2.5 GB = 52% of 4.78 (c1-a.md:74-79); spec forbids growing Cached Files as a hidden cache (spec.md:31-32). Perfect exclusivity is unattainable. |
| **SSD rate 4.25→4.8** | busy 174→~163 ms | ×1.07 | **Partly** — R is capped ≤+12% (FACTS.md:183-185, §SSD-corrected); expert-major layout worth +6–7% (FACTS.md:182). |
| **idle 25.3→0** | cycle 57.6→32.3 ms | **×1.78** | **Partly** — 10.7 ms/cycle is the seam (FACTS.md:161-162); reads-only seam prefetch is the exact R2b lever. Overlap is o≈0 today (FACTS.md:133), so the full ×1.78 needs machinery that does not yet exist. |
| τ 2.43→3.4–8 | — | ×1.4–3.3 | **Weakly** — more verify rows cost more than τ gains (dead list FACTS.md:119; spec 30 all-rows τ saturates at 2.38/FACTS.md:28). |

**Reading for round 3:** the oracle's huge headroom is *almost entirely* the cache component
(×3.23, i.e. ÷4.77 physical bytes). It is an idealisation of the one family already killed on this
trace — replacement and cache-capacity growth. The two components with any realisable content are
small: SSD rate (≤×1.12) and the 25.3 ms idle (≤×1.78, of which only the 10.7 ms seam is cheap and
exact). The most conservative cache oracle that keeps today's effective capacity — Belady@2.5 GB +
4.8 + idle0 — still clears 24.4 (25.9 tok/s), but only by assuming perfect overlap (idle=0)
that the engine does not have; with idle kept at 25.3 ms that same row is **20.4 tok/s (< 24.4)**.
So the honest interpretation is: the oracle says a path *might* exist, but only through the
idle/rate levers, and the existing kills say their realisable product (≈1.12 × 1.13 from the seam
≈ ×1.26 → ~15.4 tok/s) falls far short. The oracle does **not** overturn the round-1 no-go.

## Mandatory sabotage rows

| sabotage (same code, broken assumption) | phys MB/cycle | expected | observed | ledger tok/s |
|---|---|---|---|---|
| **anti-Belady eviction** (evict region with *nearest* next use, C=2.5) | **1031.5** | all bytes physical, worse than baseline | all 1031.5 MB physical (= total read bytes); 9.07 tok/s at P0 ledger | 9.07 |
| shuffle expert ids within block each read, C=9.52 | 409.0 | locality destroyed → physical rises | 155 → 409 MB (×2.6); 28.5 tok/s at 4.8/idle0 | 28.5 (oracle params) |
| effective capacity C=2.5 instead of 9.52 | 451.1 | capacity assumption carries the ceiling | 75.3 → 25.9 tok/s | 25.9 (oracle params) |

The anti-Belady sabotage is the mandatory one: replacing the optimal victim with the worst victim
at the *same* capacity drives physical bytes to the full 1031.5 MB/cycle, below baseline — proving
the oracle's optimality claim is doing real work and the script is not a constant. The shuffle
sabotage confirms the gain comes from expert identity locality, not from a counting artefact.

## Final required table (lever / phys MB or ms / Δ / DERIVED tok/s + sabotage)

| lever | phys MB/cycle (or ms/cycle) | Δ vs baseline | DERIVED tok/s (P0 ledger unless noted) |
|---|---|---|---|
| Baseline | 739.5 MB (174.0 busy + 25.3 idle) | — | 12.19 |
| Belady unified 9.52 GB (rate 4.25, idle 25.3) | 155.0 MB (36.5 busy + 25.3 idle) | −79.0% | 39.34 |
| + SSD 4.8 GB/s (rate 4.8, idle 25.3) | 155.0 MB (32.3 busy + 25.3 idle) | −79.0% | 42.19 |
| + idle 0 (rate 4.8, idle 0) | 155.0 MB (32.3 busy + 0 idle) | −79.0% | 75.26 (oracle) |
| + τ_max 3.40 / 4.22 / 8.0 | same bytes | — | 105.2 / 130.9 / 247.8 (oracle) |
| Compulsory floor (C=∞, 4.8, idle 0) | 32.2 MB (6.7 busy) | −95.6% | 362.6 (oracle) |
| Conservative cache oracle: Belady@2.5 (4.8, idle 0) | 451.1 MB (94.0 busy) | −39.0% | 25.9 (oracle) / 18.5 (P0 ledger) |
| **SABOTAGE anti-Belady eviction (C=2.5)** | **1031.5 MB (242.7 busy)** | **+39.5%** | **9.07** |

## Constraints / dead-list / exactness

- Dead list checked (WORKER-RULES §7): `README.md` (empty here), `67-decode-2x`, `70…/SIXTY_SHORTLIST.md`,
  `72-sixteen-live-tests/tasks.md`, FACTS.md §Dead (111-122). This is a measurement/impossibility
  deliverable, not a new idea; it confirms the existing kills (replacement ≤1%, cache-capacity
  growth forbidden, R capped +12%) and quantifies why the oracle headroom is not reachable.
- Exactness: no engine change, reads/simulation only; outputs untouched. Memory: 9.52 GB oracle cache
  is the *existing* arena (4.74 GB) + *existing* Cached Files (4.78 GB), no growth; but perfect
  exclusivity and Belady replacement are unattainable assumptions, flagged above.
- No hardware idea, no model load, no build, no engine/benchmark run. Python analysis only, <4 min/run,
  peak RAM <1.5 GB. Job dir `work/r2/r2-d/` holds `csim.py` (copy), `oracle.py`, `oracle_result.json`.
