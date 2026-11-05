# Idea registry

Every idea carries: ID, mechanism, predicted effect, cost/risk, first test.
Status is one of `proposed`, `adopted`, `rejected (numbers)`, `deferred`,
`invalid`, `done`. Predictions are written before the test and are never
edited — supersede with a dated line.

Anchors (from `theories.md`): live 70.0% hits at 4,385 slots; clairvoyant 85.4%;
demand 30.2 GB per 128 outputs; effective rate 2.16 GB/s; compute 108.3 ms/token;
incremental predictor precision today ≤ 40%; 42 tok/s needs 77% miss-byte
removal and 23.8 ms/token.

Families: **M** measurement, **R** replacement, **S** admission/scheduling,
**P** prediction, **C** capacity, **I** I/O, **X** structural, **W** wildcards.

---

## M — Measurement and ground truth

These decide whether any other number means anything. Do first.

| ID | Idea | Mechanism | Predicted effect | Cost / risk | First test | Status |
|---|---|---|---|---|---|---|
| M1 | Oracle-warm control | Serve all 24,576 block-expert pairs from memory (or exact next-block pinning) and measure decode wall / host-step / exposed gap | Establishes exposed read ms/token; bounds every cache idea | Needs ~24,576 × 2.15 MB = 52.8 GB if fully resident — impossible in 17.5 GiB, so use per-block oracle pinning instead | One 128-token run vs baseline, counters on | proposed |
| M2 | Replay fidelity gate | Explain live 70.0% vs replay ~89%; charge real slot bytes, leases, scan policy, prefill events | Turns replay into a trustworthy ranker, or bans it | No model load; needs trace + replay audit | Recompute replay hit rate at 4,385 slots and reconcile | proposed |
| M3 | Exposed-gap validation | Correlate `exposedGapNanoseconds` with wall and GPU span per block | Confirms whether the counter measures what it claims | Low; counter already exists | Sabotage: force a miss, see the counter move | proposed |
| M4 | Physical I/O validity | Fix/settle `physicalReadBytesValid` path | Enables real SSD attribution | OS counters may be unavailable; then state so | Compare against `/usr/bin/time -l` and fs stats | proposed |
| M5 | Miss taxonomy | Classify each miss as cold, evicted-early, late-predicted, blocked-in-flight, plan-masked | Directs effort to the dominant cause | Low | Replay the trace with the taxonomy | proposed |
| M6 | Hit-counter sabotage suite | Induce misses and prove `computeReadyHits` falls | Prevents false hit claims | Low | Deliberate eviction between route and dispatch | proposed |
| M7 | Equal-byte arena accounting | Charge padding, per-plane alignment, reservation overhead | Prevents phantom capacity | Low | Compare `arenaBytes` against planned bytes | proposed |
| M8 | Trace completeness gate | Require footer, monotonic sequence, `truncated:false`, full 48 blocks | Stops replay on partial traces | Low | Validator over existing batches | proposed |

## R — Replacement policy

Cheap to test offline if M2 passes; one live A/B each.

| ID | Idea | Mechanism | Predicted effect | Cost / risk | First test | Status |
|---|---|---|---|---|---|---|
| R1 | LRU vs ARC at equal bytes | Runtime default is LRU; ARC is implemented | ±2–5 pt hit rate; prior evidence is ambiguous | Low | Offline replay + one interleaved live pair | proposed |
| R2 | Scan-protected decode LRU | ARC protects against prefill scans; LRU does not. Port the scan-miss marking to LRU | +2–8 pt post-prefill hits | Low; must not pin churn | Replay with prefill events, then live | proposed |
| R3 | SLRU / 2Q | Probationary vs protected segments so one-off experts cannot evict hot ones | +3–6 pt; protects against scan pollution | Medium; two-list bookkeeping | Replay sweep of segment fraction | proposed |
| R4 | Frequency-aware hybrid | Hit count per (block, expert) with aging | +2–5 pt on repetitive prose | Medium; counters in host path | Replay | proposed |
| R5 | Bytes-per-hit eviction | Evict by bytes/hit; layouts differ 1.51–2.66 MB | Recovers up to ~10% capacity-equivalent | Low | Replay with real per-layout bytes | proposed |
| R6 | Block-aware eviction | Prefer evicting the block whose next visit is farthest | Up to +5 pt at 48-block cycles | Medium; needs visit-distance estimate | Replay | proposed |
| R7 | Token-generational aging | Age by emitted-token index, not access count | Stabilises hot set across a long answer | Low | Replay | proposed |
| R8 | Predicted-set pinning | Admit nominated experts at protected priority | Fewer evictions between nomination and use | Low–medium; can pin useless bytes | Live counter: `deadlineMisses` | proposed |
| R9 | Per-policy Belady bound | Clairvoyant eviction at 4,385 slots per layout | Tells how much policy headroom exists at all | Offline only | Replay | proposed |
| R10 | Prefill anti-thrash | Mark scan misses so a 2k-token prompt cannot flush the decode hot set | Protects first decode window | Low | Replay + live TTFT/decode boundary | proposed |

## S — Admission and scheduling

| ID | Idea | Mechanism | Predicted effect | Cost / risk | First test | Status |
|---|---|---|---|---|---|---|
| S1 | Prefetch depth 2–4 blocks | Read block b+2…b+4 while computing b | Removes exposed wait if the worker is the limiter | +bytes (H1); may thrash slots | Live A/B, `exposedGap` and bytes | proposed |
| S2 | Deadline ordering | Earliest-demand-first queue instead of FIFO | Cuts late predictions | Low | Replay + `correctButLatePredictions` | proposed |
| S3 | Read coalescing | Merge adjacent extents into ≥256 KiB reads | Higher effective GB/s | Low risk; layout-dependent | Live A/B on the same bytes | proposed |
| S4 | Demand preemption | Demand reads jump the prefetch queue | Cuts exposed wait under contention | Low | Sabotage: saturate prefetch, measure demand latency | proposed |
| S5 | Prefill warming | During prefill, admit the union of prompt routes for the first decode blocks | Removes decode-0 cold cascade | Uses bytes early; may evict | Live: first 8 tokens timing | proposed |
| S6 | Byte reservation | Reserve bytes for the next block's predicted set before admitting unrelated reads | Fewer evictions before use | Medium; can waste reservation | Replay | proposed |
| S7 | In-flight dedup | Never issue a read already in flight | Removes duplicate reads | Low | Count duplicates in trace | proposed |
| S8 | Precision gate | Disable nomination when calibrated incremental precision < 0.5 | Saves all wasted prefetch bytes (H1) | Implemented-adjacent (cold-score path) | Offline from score capture, then live | proposed |
| S9 | Per-layout byte budgets | Split the admission budget by measured demand per layout | Avoids one hot layout starving others | Low | Replay | proposed |
| S10 | Adaptive off | Disable prefetch when hit rate already exceeds a threshold | Avoids pointless bytes | Low | Live | proposed |
| S11 | Whole-token pinning | Pin the union of all 48 blocks for the current token | Eliminates intra-token evictions | Needs 48 × 8 × 2.15 MB ≈ 825 MB pinned | Live | proposed |
| S12 | Double-buffered staging | Stage b+1 while b computes, one lane | Hides staging latency | Already partly present (1 lane) | Live | proposed |
| S13 | Chunked streaming into compute | Start the MLP on arrived experts instead of waiting for all | Hides tail latency | High complexity; exactness risk | Kernel work — defer | deferred |

## P — Prediction

Bar to clear (H5): **incremental strict-miss byte precision ≥ 50%** to break
even, ≥ 77% to matter for 42. Raw recall is not a metric.

| ID | Idea | Mechanism | Predicted effect | Cost / risk | First test | Status |
|---|---|---|---|---|---|---|
| P1 | Cold-score v1 | Frozen SCM1, 8-row max, softmax ≥ 0.05 | 24.3% strict recall / 64.6% precision on its dataset; ~11% fewer miss bytes | Done | Adopted behind env var | done |
| P2 | Multi-cycle history | Features from k previous tokens' routes | Higher recall, unknown precision | Medium; needs training | Offline replay, incremental precision | deferred (after M2) |
| P3 | Cross-layer Markov | P(layer l+1 expert | layer l experts) | Cheap, no training | Low | Offline replay | proposed |
| P4 | Corpus frequency prior | Static per-(block, expert) frequency | Good cold-start prior, no per-token cost | Low | Offline | proposed |
| P5 | Prompt-conditioned prior | Hash prompt → route distribution | Helps first tokens after long prompts | Medium; table size | Offline | proposed |
| P6 | Regime classifier | Code/prose/math selects among priors | Modest gain | Medium | Offline | deferred |
| P7 | Draft-token features | Draft tokens are known before target; use as features | Correlation unknown; spec warns routes are not inferable from IDs | Low | Offline correlation study | proposed |
| P8 | Hidden-state router proxy | Small head on pre-MoE activation | Strongest signal available | GPU cost per block; exactness risk | Offline probe only | deferred |
| P9 | Calibrated ensemble | Union of P3/P4/P5 ranked by calibrated probability | Better precision at fixed bytes | Medium | Offline | proposed |
| P10 | Net-bytes objective | Train to maximize matched−wasted, not recall | Directly targets H1 | Medium (retrain) | Offline | proposed |
| P11 | Conformal thresholds | Per-block/regime threshold instead of one global 0.05 | Keeps precision ≥ target | Low | Offline from score capture | proposed |
| P12 | Online session adaptation | Update hot-set counts within a session | Adapts to the user's topic | Low; no weight change | Live counter | proposed |
| P13 | Oracle refresh | Recompute Belady at each capacity change | Keeps the programme honest | Offline | On any arena change | proposed |
| P14 | Layout-diversified nomination | Spread nominations across layouts by bytes | Avoids over-reading one hot block | Low | Offline | proposed |

## C — Capacity and layout

The only family that can reduce bytes (H1).

| ID | Idea | Mechanism | Predicted effect | Cost / risk | First test | Status |
|---|---|---|---|---|---|---|
| C1 | Variable-size cross-layout arena | One byte pool across layouts | Up to 1.50 GB reclaimed ≈ +700 slots (+16% capacity) | High: kernels, leases, alignment | Prototype allocator, replay first | proposed |
| C2 | Demand-weighted slots | Re-provision per-layout slot counts | 1–2% on short traces; immaterial at live | Low | Replay | rejected (1–2%) |
| C3 | Payload dedup | Detect identical expert bytes across blocks/layers | Unknown until measured; could be large | Medium | Hash the checkpoint and report duplicate rate | proposed |
| C4 | Reclaim non-cache allocations | One staging lane, PLE ≤16 MiB, lazy state staging | 0.66 GB measured (+6% at the time); 1.26 GB priced total | Low–medium | Already partly done | done (staging) / proposed (PLE) |
| C5 | 13.19 GB arena | Grow the arena if measured headroom exists | +~1,750 slots (+40% capacity) | Memory: 3.76 GB growth vs 2.87 GB headroom — not approved | Memory spec required | deferred |
| C6 | Mixed precision per expert | Hot experts at higher bpw, cold at 3 bpw | Fewer bytes per slot | Quality loss — forbidden in product | Offline analysis only | rejected (quality) |
| C7 | L1/L2 tiers without copy | Separate policies over one arena | Prior replay: −1–2% (worse) | Low | Re-test at live geometry | rejected (short-trace) |
| C8 | Drop duplicate singletons | Remove resident single-block layouts that duplicate streamed ones | Frees slots | Medium; needs proof of equivalence | Audit layouts | proposed |

## I — I/O and storage

| ID | Idea | Mechanism | Predicted effect | Cost / risk | First test | Status |
|---|---|---|---|---|---|---|
| I1 | Larger aligned reads | ≥256 KiB aligned extents | Higher effective GB/s | Low | Live A/B, same bytes | proposed |
| I2 | Contiguous repacked layout | Sequential extents per expert | Fewer seeks, better coalescing | Repack exists (250 GB spec) | Live A/B | proposed |
| I3 | `F_RDADVISE` / `MADV_WILLNEED` | Ask the kernel to prefetch nominated extents | Hides latency in page cache | Unified-memory pressure | Live, watch footprint/swap | proposed |
| I4 | Worker/queue-depth sweep | Tune concurrent read workers | Up to 2x effective rate if under-queued | Low | Live sweep at equal bytes | proposed |
| I5 | Page-cache residency | Measure file-backed pages vs footprint | Explains part of the 70-vs-89 gap | Low | Sampler + footprint | proposed |
| I6 | Double-read audit | Detect a byte read twice (source-ready then demand) | Removes duplicate traffic | Low | Counter in trace | proposed |
| I7 | Physical counter validity | Make `physicalReadBytesValid` true or prove unavailable | Honest I/O attribution | Low | Compare against OS | proposed |

## X — Structural and algorithmic

Biggest levers, all outside pure cache work.

| ID | Idea | Mechanism | Predicted effect | Cost / risk | First test | Status |
|---|---|---|---|---|---|---|
| X1 | Wider verify width | More verified tokens per target pass | Directly divides reads per emitted token; 42 needs 4.55x less time | Kernel/state work; exactness gate | Existing verify-width matrix | proposed |
| X2 | Better draft acceptance | Higher accepted tokens per cycle | Fewer target passes | Draft work | Acceptance trace | proposed |
| X3 | Cached-only draft | Draft MoE uses only resident experts | Cuts draft read traffic | Quality/draft-divergence risk; diagnostic exists (R2b) | Sampled diagnostic | deferred |
| X4 | Top-k reduction | Fewer experts per block | Big byte cut | Quality loss — forbidden | Offline only | rejected (quality) |
| X5 | Expert fusion/merging | Merge similar experts | Big byte cut | Quality loss — forbidden | Offline only | rejected (quality) |
| X6 | Route-stable 2-token pass | Process two tokens when routes overlap | Up to 2x fewer reads for those tokens | Exactness/complexity | Offline route overlap study | proposed |
| X7 | Share draft/target reads | Skip a read if draft already loaded that expert | Removes duplicates | Low | Trace counter | proposed |
| X8 | Draft-route prefetch | Use draft routes as a predictor for target | Unknown correlation | Medium | Offline correlation | proposed |

## W — Wildcards and invalid ideas

| ID | Idea | Mechanism | Predicted effect | Cost / risk | First test | Status |
|---|---|---|---|---|---|---|
| W1 | Persistent warm cache | Keep the arena warm across requests | Removes cold start for repeat topics | Only helps multi-turn/same-topic | Live multi-turn | proposed |
| W2 | Compressed in-DRAM cache | Store 4-bit, expand on load | Up to 1.5x capacity | GPU decode cost; quality must be exact | Kernel prototype | deferred |
| W3 | Hot-expert 4-bit copy | Re-expand only for compute | Same as W2 | Exactness risk | Offline | deferred |
| W4 | OS page pinning | `mlock` weight pages | Fewer page-cache evictions | Unified-memory pressure; risky | Not without a memory spec | deferred |
| W5 | Precompute per-expert outputs | Cache expert output | Invalid: depends on activations | — | — | invalid |
| W6 | Tokenizer n-gram route prior | Predict routes from text, no model | Cold-start only | Low | Offline | proposed |

---

## Ranking by expected value per unit risk

1. **M1 oracle control** — decides whether any cache work can pay, one model load.
2. **M2 replay fidelity** — without it every ranking below is guesswork.
3. **C4** — measured 0.66 GB already banked; PLE remainder is cheap.
4. **R2 scan protection** — cheapest plausible multi-point hit gain.
5. **S8 precision gate** — removes the byte tax that H1 says we are paying.
6. **C1 variable arena** — the only large capacity win inside the same RAM.
7. **X1 verify width** — the only lever that reaches 4.55x, but it is kernel work.
8. **P10 + H5 bar** — retrain only against incremental precision, never recall.
9. **I1/I2/I4** — raise effective GB/s; cheap A/Bs.
10. **S1/S3** — depth and coalescing, only after M1 says wait is exposed.

## Explicitly not worth pursuing now

- **P2/P3/P9** before the H5 bar is cleared: more recall at ≤40% precision adds
  bytes (H1), not hits.
- **C2/C7**: measured 1–2%, below the noise envelope.
- **X4/X5/C6**: quality loss, forbidden by `AGENTS.md` §8.
- **W5**: physically invalid.
- Any claim that prediction reduces bytes: refuted by H1.
