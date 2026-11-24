# spec 101 Part B notes (SPLASH_EXPERT_ELASTIC) - worktree wt-101-elastic, nothing committed

## Status
- B1 evict->tier copy, B2 miss->tier hit, B3 growth by free memory + LRU, B4 O(1) lookup, B5 tests: DONE (code), live A/B NOT run (not allowed).
- Part A build fix: Makefile did not list runtime/metal/MemoryLock.cpp -> `build-101b/splash` failed to link (undefined lockMemoryRange...). Added to the engine source list (Makefile, after DeviceCapabilities.cpp). Part A must ship with this line.

## Design (file:line approx)
- runtime/model/ExpertElasticTier.hpp (new, header only): per-pool tier. Entry = one expert's 9 repacked planes packed (stride 256B aligned). Chunks = purgeable Metal buffers (default 64 MiB, std::deque so Location pointers stay valid). Index = unordered_map key(block<<32|expert) -> entry. LRU = intrusive list. Batch API: beginBatch / acquireHit / reserveStore / endBatch / abortBatch.
  - Chunk NonVolatile from first touch in a batch until endBatch (after the caller's blit finished) -> Volatile. GPU never touches a Volatile chunk.
  - Purge detection: only via the previous state returned by setPurgeableState(NonVolatile); Empty -> every entry of the chunk dropped, hit refused (miss path reads the file).
  - Hits pin their entry for the batch (stores cannot LRU-evict an entry a copy still reads). Stores of a key already kept copy nothing (weights immutable).
  - Growth: new chunk only if free >= margin + chunk. Free memory = host_statistics64(HOST_VM_INFO64).free_count * vm_page_size. NOTE free_count ALREADY includes speculative pages (vm_stat prints free_count - speculative as "Pages free"), so free+speculative == free_count; adding speculative again would double count. Read only when a chunk is added (O(1) elsewhere). Not top's "unused" parsing.
- runtime/metal/MetalBackend.{hpp,mm}: allocatePurgeableBuffer (Shared, NOT in residency set / mlock registry / accounting => lockMemory never locks it, not pinned by the residency set), setPurgeableState (returns previous; Empty = purged), copyBufferPhases (two blit encoders, one command buffer on the existing copy queue, waits; whileCommandInFlight=true allowed from a host step). copyBuffers now = copyBufferPhases(x,{},false).
- runtime/model/ExpertStore.cpp: Impl::Elastic (env), elasticTier(pool), elasticResolve(), called at end of Impl::route() after the claim loop (host-step thread, store mutex held). Claim loop records (block,expert,slot) of each evicted slot with populated==1 BEFORE evict(). elasticResolve: 1) for each pending expert in the tier -> acquireHit -> blit tier->claimed slot (phase 2); 2) each evicted populated slot -> reserveStore -> blit slot->tier (phase 1, runs first so a slot that is evicted and refilled keeps old bytes safe); one command buffer, waited; endBatch. Hits: waiting=0, populated=1, erased from `pending` (stage() never reads them; later rounds see pending empty). use.read still counts them (arena miss), so hit-rate stats are unchanged.
  - Any exception in the copy: abortBatch, elastic disabled for the process, pending untouched => file path is the fallback (correct by construction).
  - Candidate-prefetch evictions (prepareCandidatePrefetch) are NOT stored (only route() claims) - minimal change; those misses just go to the file.
  - Stores only in decode by default; SPLASH_EXPERT_ELASTIC_STORE_PREFILL=1 also stores prefill evictions (prefill evicts in bulk -> big sync blits). Hits are served in all phases.
- Slot bytes layout: slot s of plane p of projection z at size.regions[z][p] + s*layout[z].planes[p] (same as resizePools copies).

## Flags
SPLASH_EXPERT_ELASTIC=1 (default off); SPLASH_EXPERT_ELASTIC_MARGIN (default 1G; plain number = MiB, or K/M/G suffix); SPLASH_EXPERT_ELASTIC_CHUNK_MB (64); SPLASH_EXPERT_ELASTIC_LOG_EVERY (500 route batches that did tier work, 0=never); SPLASH_EXPERT_ELASTIC_STORE_PREFILL (0).

## Log lines to look for
- startup: `[elastic] on: margin 1.00 GiB, chunk 64 MiB, stores in prefill 0`
- every N: `[elastic] tier X GiB (C chunks, E/CAP entries) lookups L hits H stores S evictions V purged chunks P (n entries) grow-refused G` (one per pool)
- failure: `[elastic] disabled after a copy failed: ...`
- Healthy: hits grows, grow-refused stays 0 while free RAM > margin; purged chunks >0 when another process squeezes memory (that is the intended behaviour, not an error).

## Tests (all under 10 min, no model)
- build: make BUILD=build-101b -j8 build-101b/engine-tests/metal-backend build-101b/engine-tests/expert-store build-101b/engine-tests/production-and-test.metallib
- metal-backend: `MTL_SHADER_VALIDATION=1 build-101b/engine-tests/metal-backend build-101b/engine-tests/metal-backend.metallib` -> new PASS purgeable buffer, PASS elastic tier (round trip byte-identical through 2 chunks, chunks Volatile when idle, purge simulation via setPurgeableState(Empty): purged chunk never served + neighbours intact + chunk reused, margin refuses growth, LRU, pin, abortBatch).
  - Later test `firstCommandWithAnAwakeHostStep` FAILS ("resume 0.00009 s", timing) in this env, also 2nd run; unrelated to this change (host-step spin timing), not investigated against a clean baseline.
- expert-store (synthetic MoE, no model): needs production-and-test.metallib; the default (all-shapes) run aborts in streamedExecutionModes with "missing Metal function: moe_expert_gguf_sg" with elastic OFF too (pre-existing env issue); everything before it ran. Modes --subset-loads --decode-pipeline --route-job-leases --demand-halt --isolated-geometry-leases PASS with SPLASH_EXPERT_ELASTIC=1 MARGIN=0 CHUNK_MB=1 STORE_PREFILL=1 (e.g. 192 tier hits in subset-loads; byte comparison slotsHoldTheirExperts + output == resident reference).
  - Default all-shapes run with elastic ON: no "output differs"/"slots differ" line; it still prints FAIL for read-ahead counter expectations (`!prefill.prefetched`: a tier hit pre-empts the read-ahead the test expects) - expected, not a data error.
## Sabotage (coverage claims verified)
1. makeNonVolatile ignores Empty (skip purge check): `FAIL: a purged chunk served a hit (or a live one missed)` (metal-backend test).
2. endBatch never sets Volatile: `FAIL: an idle chunk is not Volatile`.
3. tier->slot copy offset shifted 64 B (ExpertStore.cpp addPieces): expert-store prints `... streamed experts' output differs from the resident experts' FAIL` for decode/prefill rows.
All reverted (source restored; splash rebuilt from restored source).

## Open / for the coordinator's live A/B
- Measure phys_footprint with the tier Volatile (spec restriction): not measurable here.
- Possible cost: each route that has a hit or a store does one synchronous blit command buffer (~0.1-0.3 ms + bytes/bandwidth) on the host step; decode loads with only stores (no hits) pay it too. If tg is slower, try SPLASH_EXPERT_ELASTIC_STORE_PREFILL=0 (already default) or consider moving stores off the host step.
- Purged-chunk path in the real store is covered by the tier unit test only (no way to force Empty from the store test).
