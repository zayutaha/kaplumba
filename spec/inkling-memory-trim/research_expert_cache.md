# T12 research: the expert cache (read-only analysis, no model run)

Source read: `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/runtime` (call it `R/`). Paths below are relative to it.
Tags: **(M)** measured and cited, **(D)** derived by me from measured numbers (arithmetic shown), **(H)** hypothesis to be falsified by T13.
Nothing here was run on the model; the one thing I executed was a header-only parse of the GGUF (no weights loaded) to get per-layer expert sizes.

## 0. Plain-language summary

```text
today:   [GPU layer][GPU layer][GPU layer]...   99.3% of expert lookups are already in memory
                              ^ a miss = GPU waits ~0.7+ ms for a 3 MB read from the SSD
smaller cache (7 GiB / 6 GiB): a few more misses per token, each one is a stall -> -20% / -33% speed (M)
```

- The cache is **already** a good policy (ARC: recency + frequency, scan-resistant, one shared pool per weight format) and **already** reads ahead one layer. The cheap "better eviction" idea is mostly spent; older measurements on a different model (specs 17/37/38/07) found frequency/LRFU/hot-pinning gave 0 to +1 point and hot-pinning by prefill frequency hurt.
- What is **not** used today: the OS file cache (every expert read bypasses it, `F_NOCACHE`), and the read-ahead is wrong at the two loop-back points of this looped model (details in section 5).
- Honest expectation: policy changes alone will not give "several GB". The only item with a measured speed benefit at small caches in this project's history is the OS file cache as a second tier (+1.7 tok/s, +19%, at a 4.2 GB arena on another model/build, spec 69 T3). It moves bytes from the process footprint into evictable "Cached Files"; it is not free RAM, and must be reported that way.
- T13 (trace + offline replay) decides everything; section 7 is the design, section 8 the logging patch.

## 1. Geometry (facts)

- Model: `inkling2_loop`, 24 weight layers x 128 experts, top-8, no shared expert (GGUF header; `R/model/Inkling2Loop.hpp:3-45`). Expert bytes total 9.523 GB (header parse). 3,072 experts, avg 3.1 MB (M).
- **Looped:** a token runs layers 0-5, then layers 6-17 three times, then 18-23: 48 layer applications (`Inkling2Loop.hpp:7-10`). Application -> weight layer is `schedule_.weightLayer(application)` (`R/model/Inkling2LoopTarget.cpp:141-142`); the store's `block` argument is the **weight layer** (`R/model/QwenTargetLoader.cpp:101`, `QwenTarget.hpp:707-711`). So the store sees 24 blocks and a decode step issues up to 46 loads (blocks 2 and 3 never load, see below); blocks 6-17 are loaded 3 times per step.
- Experts have **mixed quantization per layer** (`ffn_down` type, `ffn_gate_up` type; ggml type ids 42/20 and 19/16/22/18/21/17). Layers with the same format pair share a slot pool ("size"); different formats cannot share slots. From the GGUF header (bytes per expert, no alignment padding):

| size (down,gate_up types) | weight layers | blocks | bytes/expert | role in the store |
|---|---|---:|---:|---|
| (42,19) | 0,1 | 2 | 1.78 MB | streams |
| (20,19) | 2 | 1 | 2.53 MB | **always resident** (size of one block) |
| (42,16) | 3 | 1 | 2.12 MB | **always resident** |
| (20,16) | 4,5,7,18,19 | 5 | 2.86 MB | streams |
| (20,22) | 6,16,23 | 3 | 3.19 MB | streams |
| (20,18) | 8,11,13,17,20,22 | 6 | 3.53 MB | streams |
| (20,21) | 9,10,15,21 | 4 | 3.77 MB | streams |
| (20,17) | 12,14 | 2 | 3.03 MB | streams |

  Layers 2 and 3 (256 experts, 0.595 GB) are pinned by design (`R/model/ExpertStore.hpp:36-39`, `wholeExpertChunkLayout` `ExpertChunkLayout.hpp:134`); they never produce a load, so they will be invisible in any load-level trace.
- Today (M, `spec/inkling-performance-100tps/evidence/runtime-status-baseline.json`): cap 8,589,784,592 B, arena 8,096,890,880 B (2,567 slots), staging 492,830,720 B, resident 2,567/3,072 (83.6%). (D) 2,567 = 256 pinned + 2,311 streamed slots = 82.1% of the 2,816 streamed experts; per-size slots at that share reproduce the arena bytes within 2% (sum ~7.92 GB vs 8.10 GB; difference is region/16 KiB padding).

## 2. Eviction and admission policy today (exact)

1. **One pool per format size, shared by all that size's blocks** (`ExpertStore.cpp:207-237`, `Size`). Key = `block<<32 | expert` (`ExpertStore.cpp:533`). Every streamed size gets the *same share* of its experts (`ExpertStore.cpp:1164-1190`, `slotsAt`; minimum 128 slots = a block's experts). There is no per-layer or per-size tuning.
2. **Admission = admit everything routed.** `route()` (`ExpertStore.cpp:506-544`): for each distinct routed expert of the load, a resident one is `touch`ed (`:523`), a missing one is queued, sorted by expert id, and each takes a slot via `claim` (`:533`), evicting that slot's owner (`evict`, `:489`). No bypass, no "do not cache this expert" path. The load never evicts an expert the same load routes (`SlotRecycler::pinned`/`lastLoad_`).
3. **Replacement = ARC** (Megiddo-Modha) in `R/model/SlotRecycler.{hpp,cpp}`: T1 (used once lately) and T2 (used again), LRU inside each, ghost lists B1/B2 as many as slots, adaptive T1 target (`claim` `SlotRecycler.cpp:192`, `replace` `:167`, `touch` `:183`). The second touch promotes T1->T2 *whatever the time gap* (`touch` moves the slot to `Frequent` unconditionally unless `chunk`).
4. **Scan resistance:** a long prefill chunk (`rows*8 >= 3*128`, i.e. >= 48 rows, `ExpertStore.cpp:46-49`, `longChunk`) is a "scan": its misses enter T1 at the LRU end, leave no ghost, its hits move nothing (`SlotRecycler.hpp:25-31`, `claim`/`touch` with `chunk`). Prompts therefore do not flush what decode routes (design intent; not measured here).
5. **No frequency counters beyond ARC's two lists, no pinning, no per-layer budget, no cost (bytes) awareness.**
6. **Capacity changes:** `releaseAboveFloor`/`releaseToFloor`/`growTowardCap` give back/take elastic ~1 GiB chunks under host pressure (`ExpertStore.hpp:20-26`, `ExpertChunkLayout.hpp:34`); with `--expert-memory 8G` floor = cap so none of this ever shrinks it (offload-sweep notes T5). Idle release (`--idle-release 90`) drops everything (`WeightMemory::release`), restore reloads one block's worth.
7. **Prefetch (read-ahead), exact:** after a load's last round, a *decode-sized* load (<= 32 rows, `kCycleRows`) adds a router pass (`MoE::addRoutes`) that applies **block+1's router to this block's input** (`ExpertStore.cpp:1342-1356`), orders the predicted experts by summed routing weight (`predictedExperts`, `:701`), drops resident ones (`load` `:1103-1105`), and `startAhead` (`:741`) reads them into free staging places, 512 KiB pieces on **4** readers (`kAheadPieceBytes`, `kAheadReaders`, `:40-41`) after the GPU has gone on. The next load halts it (`readers->halt`, `:1092`) and takes whole experts that finished. A long prefill chunk instead reads **every non-resident expert of block+1** into the whole staging (`readBlockAhead`, `:1117`, scheduled `:1404-1409`). Demand reads use all 32 readers with 4 MiB pieces (`kSsdReaders=32` `SsdReaders.hpp:51`; `kLoadStepBytes` `WeightImages.hpp:23`).

## 3. What a miss costs on this box

Read path: `stage()` (`:610`) -> `addGroup` builds page-aligned runs straight from the GGUF (`:575-591`) -> `SsdReaders` `pread` into the **staging** buffer (a run of consecutive experts is one read) -> GPU repack kernel `moe_expert_load` into the slot -> the layer's expert kernels run. The load is a host step in the command: GPU idle until the reads for experts not read ahead complete (`ExpertStore.hpp:46-66`).

**Page cache role: none today.** `WeightSource` opens every weight file with `F_NOCACHE` (`R/model/WeightSource.cpp:47`) and `addGroup` aligns reads to 16 KiB so they bypass the buffer cache (`ExpertStore.cpp:575-577`; the comment records "through the cache, reads take about twice the CPU per GB"). Every miss is a physical SSD read. This build has **no** `SPLASH_EXPERT_READ_CACHE`-style flag (no `getenv` in `R/` outside `main.mm`); the +1.7 tok/s flag of spec 69 existed only in a dev worktree build.

Latency/bandwidth, with provenance:
- SSD ceiling ~4.5 GB/s (peak 4.48-4.78 GB/s, spec 85 as cited by `spec/ideas-25tps/104-ssd-busy/implementation_notes.md`; steady decode on the older model drew 2.9-3.9 GB/s, i.e. 71-76% of peak) (M, other model, same box).
- One 512 KiB piece ~280 us (source comment, `ExpertStore.cpp:36-40`). Hence one 3.15 MB expert is ~0.7 ms at the SSD ceiling and about 0.5-0.6 ms across 4 read-ahead readers (D). On the older model spec 69 measured ~0.43 ms of wall per extra 2 MB read; scaled to 3.15 MB that is ~0.68 ms (D).
- A decode load's budget before it must have its experts is the GPU time of the previous layer, ~0.3-0.4 ms (D: ~17 ms per step / ~46 loads; step time itself is uncertain because decode is speculative with several tokens a step). So one-layer-ahead read-ahead is **shorter than one expert read**: it can only partly hide a miss.

Measured counters at 8 GiB (M, lifetime totals from `runtime-status-baseline.json`), with derived per-step values (D; decode steps = loads/46 = 27.5k):

| | decode | prefill |
|---|---:|---:|
| loads | 1,264,770 | 12,323 (~268 chunks) |
| routed (distinct experts/load) | 22.71 M (17.95/load) | 1.02 M (82.9/load of 128) |
| misses ("read") | 161,927 = 0.71% (5.9 per step) | 142,517 = 14.0% (11.6/load) |
| of misses covered by read-ahead ("prefetched") | 44,878 = 27.7% | 101,655 = 71.3% |
| experts read ahead whole ("read_ahead") | 223,663 (8.1/step) | 143,016 |
| bytes read | 1.182 TB = 43 MB/step | 606.7 GB = 4.26 MB per miss |
| miss bytes if each miss = 1 expert (3.15 MB) | 18.5 MB/step | |

Reading: in decode, **43 MB/step is read to serve 18.5 MB of misses**: 57% of decode SSD bytes are speculative reads that were not needed (whole-expert precision 44,878/223,663 = 20%, plus partial pieces that were cut off when the next load halted them) (D). Only 28% of misses arrive pre-read; ~72% (4.2 misses/step) are demand reads with the GPU waiting (D).

Cap sensitivity (M, `spec/inkling-expert-offload-sweep/evidence/cap-screen-2026-11-28.md`; `spec/inkling-performance/tasks.md` T3-A):

| cap | slots | decode (prose/code/8K follow-up) | footprint at ready |
|---|---:|---|---:|
| 8 GiB | 2,567 | 58.9 / 54.8 / 57.8 tok/s | 13.2 GB |
| 7 GiB | 2,236 | 45.2 / 47.9 / 49.2 | 11.86 GB |
| 6 GiB | 1,900 | 39.2 / 36.4 / 44.6 | 10.75 GB |
| 4 GiB | n/a | 22.8-23.7 (other session) | ~8.2 GB |

(D) Interpretation: the decode miss rate is only 0.71% at 8 GiB yet 1 GiB less costs ~20% speed. That is only consistent with a *steep, stall-dominated* cost: each extra miss is a ~0.7 ms demand stall in a step of tens of ms. So **speed depends on stall time, not on hit rate**: a miss that is read before the layer needs it costs nothing but SSD bandwidth. Prefetch timeliness is therefore as valuable as capacity. Prefill speed at 7/6 GiB was **not measured** (only decode); prefill loses more per miss (14% miss rate already; scans) and must be part of the gate.

## 4. Telemetry that exists

`/status` -> `streamed_experts` (`R/engine/Status.cpp:184-226`, `ExpertStoreStats.hpp`): cap/floor/live bytes, chunks, shrinks/regrows, arena/staging, slots, experts, resident; per use (prefill, decode): loads, routed, read (misses), prefetched, read_ahead, hit_rate, read_bytes, and histograms of the host-step round trip (pickup/work/resume, p50/p95/p99/max/total/samples, power-of-two buckets). `/metrics` has `splash_disk_weights_read_bytes_total`.

Missing, in order of how much T13 needs it: **no per-layer, per-size or per-expert counters; no access order; no eviction events; no read-ahead precision by layer; no per-load read time; no step boundary.** Counters are lifetime totals only, so hit rate for a given request is a delta of two `/status` snapshots. The `hit_rate` field counts *distinct experts per load*, so loop passes 2 and 3 of a step each count separately.

## 5. Ranked proposals

Common gate for every item: output byte-identical (all are I/O or bookkeeping only, no numerics), decode/prefill speed not lower than 8 GiB stock (ABAB, medians), memory read from `footprint` **and** `top PhysMem` unused + `vm.swapusage` (spec 69's lesson: a "footprint win" that moves bytes to wired or cached memory is not a win).

**P1. OS file cache as second tier (stop using `F_NOCACHE` for expert-store reads).**
- Change: give `ExpertStore` sources a second descriptor opened without `F_NOCACHE` (keep `F_RDAHEAD` off to avoid useless readahead), used by `readPiece` for demand and read-ahead; model-load reads stay uncached. Reads then land in the unified buffer cache first and the staging copy comes from there (2x CPU/GB, `ExpertStore.cpp:577`).
- Evidence: spec 69 T3 (INVALIDATED then redone): same footprint, token-identical, +1.72 tok/s (9.14 -> 10.86, +19%) at a 4.2 GB arena, file cache 1.8-2.3 -> 3.7-3.9 GB (M, other model/build; two flags were absent from the first binary tested, so use only the redone A/B). The older spec-69 first claim (page cache no gain) is void.
- Estimate (H): lets the cap fall to ~6-6.5 GiB at equal speed = **~1.6-2.2 GB lower footprint**, but (D) arena + cache of cold experts is ~ the whole 9.5 GB file either way, so **total physical RAM is not reduced**; the saving is that the part that moves is *evictable* (macOS drops cache first under pressure, the arena is pinned by Metal). Report it as "footprint down, cached files up".
- Risks: (a) the engine's host admission watches memory pressure; a large cache must not trigger arena shrinking (spec `inkling-expert-offload-sweep` T7b saw admission cut the arena from 8.6 GB to 3.5 GB when host memory was tight; unknown whether cached files count toward its pressure input: check `R/engine/MemoryGovernor.cpp:84-121`, `:384-410`); (b) a cached read still costs a 3 MB memcpy (~0.1-0.2 ms with parallel readers, D) vs ~0.7 ms; (c) cache pages of experts that are *also* in the arena are double copies; (d) the cache may be thrashed by a long prefill's scan (spec 69 saw only +0.2-0.5 GB cache growth in its first, flag-less run, which is meaningless; the redone run grew 2 GB).
- Offline predictability: the replay can estimate L2 hit rate of the L1 miss stream for any L2 size (section 7, step 6). A 30-line standalone `pread` microbenchmark on the expert file (cached vs `F_NOCACHE`, 3 MB reads, 4 and 32 threads) gives the two latencies with no model loaded.

**P2. Loop-aware read-ahead (fix the wrong next block at the loop-back).**
- Fact (code): `predicted = ... block + 1 < blocks.size() && streams(block + 1)` (`ExpertStore.cpp:1342`), `planAhead(index + 1, ...)` (`:1103-1108`), `readBlockAhead(block + 1)` (`:1404`). `block` is the weight layer. In pass 1 and 2, application 17 is followed by weight layer 6, not 18. The router of block 18 is applied to layer 17's hidden state and block 18's experts are read ahead (decode: up to ~150 staging places; prefill: every non-resident expert of block 18), then retired unused, while block 6, which runs next, gets **no** read-ahead. 2 of the 46 loads per step (4%) and 2 of 48 per prefill chunk.
- Fix: the next *application's* weight layer (`weightLayer(app+1)`), which the store would learn from one extra argument to `addLoad` (the caller `QwenTarget.hpp:707` knows `index`). At the loop-back the predictor input is not this layer's output (the pass restarts from the pre-loop state, `Inkling2Loop.hpp:7-10`), so a better source for the first block of passes 2 and 3 is the **same block's routes from the previous pass of this token** (history, no hidden state needed).
- Estimate (D/H): removes ~4% of loads' lost read-ahead plus the wasted bytes; prefill: block 6 at the loop-back has ~20 non-resident experts (~60 MB ~ 13 ms at 4.5 GB/s) twice per chunk of ~850 ms => ~3% of prefill (H). Memory effect only indirect: ~0.1-0.3 GB of cap equivalent.
- Risk: low (I/O order only). Verify with the trace that block 6 follows 17.

**P3. Deeper read-ahead (2-3 applications) plus issue-order by need, with demand priority.**
- Why: section 3 shows the 1-layer window is shorter than one expert read; only 28% of decode misses are pre-read. Extra lead time converts demand stalls into background reads, which is the only way a smaller cache stays fast without more bandwidth.
- Feasibility limit (M, other model, spec 38): depth-2/3 predictions from the router chain had precision/recall 0.58-0.64 vs 0.63/0.70 at depth 1, and the live ABAB showed higher precision or recall did **not** change tg/s ("prediction accuracy is not the binding constraint; the late-but-correct class is, bounded by when the router chain's data exists"). So the proposal is not "predict better" but "predict *earlier*"; replay can only measure history-based predictors (loop-pass-previous, previous-step), not hidden-state ones (those need the model).
- Cost: staging has ~150 places (492 MB / 3.15 MB); deeper lookahead needs more places or fewer experts per block; a SSD queue with demand priority (spec 10's `SsdReaders::ScheduledPriorityOrder` is in an older build; here the ahead batch is halted at the next route instead).
- Estimate (H): 0.2-0.6 GB cap-equivalent if timely coverage rises from 28% to ~60%; risk medium (SSD bandwidth: decode already averages ~2.6 GB/s incl. waste = 43 MB/step / ~17 ms (D), ceiling ~4.5).

**P4. Waste reduction in read-ahead (confidence cut-off, cap on experts per round).**
- 57% of decode bytes are unused speculation (section 3). Cutting low-weight tail experts leaves SSD bandwidth for demand reads, which matters more as the cap shrinks (misses rise, bandwidth shared). Spec 38 found waste reduction gave no tg/s gain *at the old cap* (not bandwidth-bound there); here at 6-7 GiB it may.
- Estimate (H): enabler, not a saver by itself; 0-0.3 GB. Risk low. Measure per predicted-rank hit rate from the logged A records.

**P5. Per-size (or per-layer) slot budgets, bytes-aware.**
- Today: same share for all 6 streamed pools regardless of reuse behaviour or bytes (`ExpertStore.cpp:1164`). Pools differ 2x in bytes/expert (1.78 vs 3.77 MB) and in reuse (blocks 0-1 are decided by the token identity; loop layers reuse 3x). A hit-per-byte allocation from per-pool reuse-distance curves can be computed exactly offline (Fenwick/reuse-distance, one pass gives every size; method of spec 28).
- Evidence: spec 28 held-out +1.07 pt hit (-4.2% misses) on the old model (M). Per-size budgets are cheap to apply as static `slotsAt` shares (design change in `ExpertStore.cpp:1164-1190`); dynamic rebalancing across sizes needs moving elastic chunks between pools (`ops::ExpertChunks`, address table cap 48 per size `MoE.h:174`) and is much riskier.
- Estimate (H): ~4% fewer miss bytes => ~0.1-0.3 GB. Risk low for static, high for dynamic. Must not shrink any pool below 128 slots (constructor refuses).

**P6. Step-aware frequency in ARC (promotion only across decode steps).**
- Observation (code): a loop-layer expert routed in pass 1 and again in pass 2 of the *same* token takes the second `touch` and jumps to T2 (`SlotRecycler.cpp:183-190`), so for 12 of 22 streamed layers T2 means "used twice in one token", not "popular over time"; only layers 0-5 and 18-23 get a real cross-token frequency signal. Fix: `touch(slot, load, chunk, step)` promotes only when the previous touch was in an earlier decode step (step id = count of block-0 loads; block 0 is the first application of every step/chunk and is not looped).
- Evidence: none yet; older specs showed frequency policies not helping (specs 17/37/38/69 T4) but they predate this looped geometry where the T2 signal is distorted.
- Estimate (H): -2..+3 pt of decode hit rate at fixed cap, i.e. 0-0.3 GB. Risk low (bookkeeping; exactness unaffected). Cheap to test offline first.

**P7. Things I considered and rank last / reject**
- Hot-pin by global frequency: prior measurement says prefill-hot is not decode-hot and pinning hurts (spec 17: -7.5 pt). Replay can re-test with decode-only frequency; do not build before.
- Per-layer separate pools (isolation): shared pool beat per-block pools at the operating point (spec 69: 53.0% vs 48.2%). Not worth it.
- Smaller chunk granularity: elastic chunks are ~1 GiB and each chunk costs ~0.065% of a decode cycle in GPU residency (`ExpertChunkLayout.hpp:21-23`); finer chunks only matter for elastic give-back (idle/pressure), not for steady-state hit rate. The T5 floor experiment already showed the startup floor cannot go below 3.47 GB and first-request cost jumped (1.50 s TTFT, 14.2 tok/s) (M, offload-sweep notes). Reject for speed-neutral memory.
- File-backed arena / `mlock` / mapped images: invalidated (spec 69 R7: Metal wires file-backed buffers; offload-sweep T7b: host pressure shrank the arena, response never got visible content). Do not retry.
- Token-keyed expert table for early layers: negative on the old model (11.91 vs 12.19 tok/s, spec 69 T9; spec 11). Possibly different on blocks 0-1 here, but low priority.
- Lowering the pinned size-of-one-block pools (layers 2-3, 0.595 GB): the code requires every expert resident (`ExpertStore.hpp:36-39`); streaming them needs pool minimum below 128 and a prefill-correctness argument. High risk, ~0.3 GB at most. Skip.

**Net estimate (H, to be replaced by T13 numbers):** non-L2 items together ~0.4-1.0 GB of cap-equivalent at equal speed; P1 adds ~1.6-2.2 GB of *footprint* (not of total RAM). "Several GB with zero loss" is not supported by anything measured; the defensible target is: cap 8 -> ~6.5 GiB (-1.5 GB) with P1+P2+P3+P5 if replay and microbenchmarks agree, clearly labelled as footprint vs cached memory.

## 6. Why the measured curve can be validated offline

If the simulator reproduces the live hit rate exactly at 8 GiB and predicts the 7 and 6 GiB misses, a linear stall model (step time = a + c x demand misses, c ~ 0.7 ms) can be fitted to the three measured speeds and then used to rank policies in speed terms, not just hit rate. Spec 69 did this on the old model: simulated LRU at 4,464 slots = 74.2% vs live ~75% (M).

## 7. Offline replay design (for T13)

**Trace to log (decode and prefill, one record per load, from `ExpertStore::Impl::load` round 0):** type, weight layer `block`, use (decode/prefill), `chunk` flag (rows >= 48), `rows`, `serial`, timestamp (us), and the list of distinct routed experts in tile order with a hit bit (resident before the load) and a prefetched bit. Plus: **E**viction records (`victim block, expert` per claim), **A**head plans (target block, ordered predicted experts, bytes read before halt), **R**ead records (per `stage()` round: ns, bytes, pieces), **X** markers for `release()`, `restore()`, `releaseAboveFloor`, `growTowardCap` (cache state resets/changes). Step boundaries are derivable offline: block 0 load starts a decode step or prefill chunk. Size: ~1.5 KB/step => 20k steps in 32 MiB.

**Workloads (so policies are not tuned to one text):** prose chat (~1k generated tokens), code, a long-context follow-up (8K cached prefix), a cold 8K prefill, a short Studio PDF/image session; temperature 0 or fixed seed. Split by workload, tune on half, report on the other half (spec 37/38 practice). Also capture the same workload at `--expert-memory 6G` once, as an independent check that the simulator predicts a configuration it was not fitted on.

**Simulator (exact port of the live structures; written in Rust or kept as scratch-only analysis, because `AGENTS.md` §8 forbids Python in the project except documented exceptions; specs 17/28/37 used Python bench scripts, so get a waiver or write it in Rust):**
1. Port `SlotRecycler` (ARC) line for line, with the same call order as `route()`: touch all resident routed experts first, then claim misses sorted by expert id, pinned = routed this load.
2. **Validation gate:** replaying the logged access sequence at the live slot counts must reproduce the logged hit bits >= 99.9% and the live `/status` hit rates (decode 99.29%, prefill 86.0% on the baseline workload) within 0.3 pt. If not, the port or the resets are wrong; do not proceed.
3. **Sabotage check (AGENTS.md §3):** invert the victim choice (evict MRU) in a copy; hit rate must collapse; record the number. Also confirm a sabotaged hit-bit comparison fails the gate.
4. Policies, each as a drop-in recycler: ARC (control), LRU, ARC with step-aware promotion (P6), decayed frequency, ARC with decode-only frequency pinning, per-size budgets (P5, optimal by greedy marginal hit-per-byte from reuse-distance curves), Belady/oracle (upper bound), bytes-aware GreedyDual-Size (only affects cross-pool allocation).
5. Sweep: total slots 1,200-3,072 (and by bytes: 4-9.5 GB with `bytes/expert` per size from the table in section 1; add 0.49 GB staging and 0.595 GB pinned to convert to the `--expert-memory` number). Report per size, per layer, per pass (1/2/3 for loop layers), decode vs prefill: hit rate, misses/step (mean, p95), miss MB/step.
6. **Two-tier (P1):** feed the L1 miss stream and the logged read-ahead lists (as read) into an LRU of capacity S2 over `(block, expert)` at page granularity; output L2 hit rate on demand misses for S2 = 0.5-6 GB, non-inclusive (a page stays in L2 after the arena copy is evicted). Cost model uses microbenchmarked latencies (SSD vs cached).
7. **Prefetch coverage (P2/P3/P4):** for each load, compute recall of the *non-resident needed* set against (a) the logged live predictions (depth 1), (b) history predictors that need no hidden state: same block previous pass, same block previous step, expert co-activation with the previous layer's routes, at lead times 1, 2, 3, 12 applications; use logged timestamps and read ns to say which would have been *timely* (read finished before the route), not only correct. Report the wrong-target rate of the existing predictor at applications 17->6 (expect ~2 of 46 loads).
8. Output for the coordinator: hit rate and misses/step vs cap for each policy; implied stall ms/step with the fitted `c`; the cap at which each policy matches 8 GiB stock stall (the "GB saved" number); the memory total for P1 (arena + L2).

## 8. Instrumentation patch (design only; diagnostic build, off by default)

Build rules: separate worktree `/tmp/imt-expert-wt`, own build dir (`make BUILD=<dir> PRODUCTION_AIRS= ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' all`, as in `implementation_notes.md`), copy the installed metallibs, only `splash` differs; never replace the running binary without backup and matched A/B. Spec 104's trace distorted speed by +90 ms/cycle (9.28 vs 13.23 tok/s); the trace therefore does **no I/O on the hot path** and must be A/B'd trace-on vs trace-off before any timing is trusted (hit/miss results do not depend on timing).

Files: `runtime/model/ExpertStore.cpp` only, plus a new header `runtime/model/ExpertTrace.hpp` (a flat ring, ~60 lines).

```cpp
// ExpertTrace.hpp: enabled by SPLASH_EXPERT_TRACE=<path> read once in the ExpertStore constructor.
struct ExpertTrace {
  std::vector<uint8_t> buf;   // reserved once, e.g. 32 MiB; stops recording when full (no realloc)
  size_t used = 0; FILE *out = nullptr; uint64_t t0 = 0;
  // record: u8 type ('L' load, 'E' evict, 'A' ahead plan, 'R' read round, 'X' event),
  //         u8 block, u8 flags (bit0 decode, bit1 chunk, bit2 round>0), u8 n,
  //         u32 serial, u32 t_us, u16 rows, u16 aux, then n bytes (L: expert | hit<<7 | prefetched<<6;
  //         E: victim block, expert; A: predicted experts in order; R: u32 ns, u32 bytes).
  void put(...);
  void flush();               // fwrite + clear; called from release(), the destructor, never from a load
};
```

Hook points in `ExpertStore.cpp` (all under the store `mutex`, so no new locking; each is `if (trace_) ...`):
1. `route()` after the routed loop (`:520-531`): collect `expert | (slot != kNoSlot) << 7` per distinct routed expert into a fixed `uint8_t[128]`, emit **L** with `block`, `chunk`, `rows` (route has `rows`), `serial`, use (add the `LoadUse` argument; `load()` at `:1053` already has `loadUse`).
2. `evict(size, slot)` (`:489`): when `owner != kNoSlot` emit **E** (`owner`, `expert`).
3. `stage()` (`:656`, where `use.prefetched += whole`): set bit6 for that expert by patching a small `prefetchedMask[128]` that the **L** record of round 0 reads when emitted at the end of `load()`; simplest: emit **L** at the end of the last round instead of in `route()`, keeping the hit bits captured in route().
4. `planAhead` call sites (`:1095-1108`, `readBlockAhead`): emit **A** with the target block and ordered expert list.
5. `stage()` around `readers->run` (`:683-690`): `steady_clock` before/after, emit **R** (ns, bytes, pieces). Two clock reads per round, negligible.
6. `release()` (`:1415`), `restore()` (`:1444`), `releaseAboveFloor`/`releaseToFloor`/`growTowardCap` (`:1486-1520`): emit **X** and (release/destructor only) `flush()`. The idle release (`--idle-release 90`) therefore dumps the file once the coordinator stops sending requests for 90 s; also dump in `~ExpertStore`.

Optional second part (cheap, makes per-layer hit rate visible in `/status` without a trace): add `uint64_t blockRouted[24], blockRead[24]` to `ExpertStoreStats::Use` and two fields in `writeStreamedExperts` (`Status.cpp:211-224`).

Coordinator checklist for the run: warm start, record `/status` before and after each workload, run once trace-off and once trace-on at the same seed for the speed A/B, then the `--expert-memory 6G` capture for the independent check; keep one model process at a time.

## 9. Open questions (written down, not guessed)

- Does the host-admission input in `MemoryGovernor` count file cache as used memory? It decides whether P1 can silently shrink the arena (`MemoryGovernor.cpp:84-121`, `:384-410`).
- Real SSD and cached-read latency for 3.15 MB on this box with the current reader pool (microbenchmark, no model).
- Prefill speed at 7/6 GiB (never measured); prefill's miss tolerance may be lower than decode's.
- Whether decode steps are single-token or lane batches (verify rows): affects the stall-per-step model and the miss count per token; the trace's `rows` field answers it.
- Whether the loop-back mis-target in section 5 P2 occurs exactly as read from the code (verify from the first trace: the block sequence per step must show `17 -> 6 -> ... -> 17 -> 6`).
- Spec 69's policy conclusions are for a 48 x 512 top-10 model with no loop; every transfer to this 24 x 128 top-8 looped model is a hypothesis.

## 10. Source index

`R/model/ExpertStore.{hpp,cpp}` (policy `:489-544`, read path `:552-700`, read-ahead `:701-810`, load `:1053-1115`, constructor sizing `:1150-1290`, `addLoad` `:1319-1411`), `R/model/SlotRecycler.{hpp,cpp}` (ARC), `R/model/ExpertChunkLayout.hpp`, `R/model/ExpertStoreStats.hpp`, `R/model/SsdReaders.{hpp,cpp}`, `R/model/WeightSource.cpp:47` (F_NOCACHE), `R/engine/StreamedMemoryPlan.{hpp,cpp}`, `R/engine/Status.cpp:184-226`, `R/model/Inkling2Loop.hpp`, `R/model/Inkling2LoopTarget.cpp:141`, `R/model/QwenTarget.hpp:690-725`. Specs: `spec/inkling-expert-offload-sweep/{implementation_notes,evidence/cap-screen-2026-11-28.md}`, `spec/inkling-performance/tasks.md` T3-A, `spec/inkling-performance-100tps/evidence/{baseline-summary.md,runtime-status-baseline.json}`, `spec/ideas-25tps/{69-ten-gb-no-loss,17-cache-policy-simulator,28-per-layer-slots,37-cache-hit-rate,38-precise-prefetch-95,104-ssd-busy,07-layer-aware-eviction}/implementation_notes.md`, `spec/splash-token-prefetch-table/spec.md`. GGUF parse: scratch `.../scratchpad/an/gguf_hdr.py` (header only).
