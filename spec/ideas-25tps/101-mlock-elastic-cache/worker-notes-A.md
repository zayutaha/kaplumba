# spec 101 Part A (SPLASH_MLOCK) — implementer notes (worktree wt-101-lock, branch agent/101-lock, nothing committed)

## Status
- A1 done, A2 done, A3 done, A4 done. No model loaded, no server/splash run (per instructions). Live acceptance is the coordinator's.
- Build: `make BUILD=build-101 -j8` (clean, -Werror). Tests: `make BUILD=build-101 test-memory-lock` (CPU, 8/8, ~1 s);
  Metal backend test: `make BUILD=build-101 build-101/engine-tests/metal-backend build-101/engine-tests/metal-backend.metallib`
  then `MTL_SHADER_VALIDATION=1 build-101/engine-tests/metal-backend build-101/engine-tests/metal-backend.metallib`.
  NOTE: that binary fails at `firstCommandWithAnAwakeHostStep` ("GPU did not spin through an awake host step ... resume 0.00018 s")
  on the BASELINE too (verified by stashing my changes, rebuilding, running): pre-existing, unrelated, and it aborts the chain before
  later tests. My two tests (`memoryLock`, `memoryLockLimited`) are therefore verified by temporarily running them first in main()
  (reverted): both PASS. In the real chain `memoryLock` runs after `wrappedMemory` (before the failing test? NO: the failing test
  `firstCommandWithAnAwakeHostStep` runs after it, so `memoryLock` runs and passes; `memoryLockLimited` sits near the end and is
  not reached while the baseline failure exists).

## Design
- `SPLASH_MLOCK`: unset/0 = off (default), 1 = on (lock what fits, never fails the load), `require` = refuse to start (MetalBackendError
  from Bootstrap's warmup lambda) unless every region locked.
- Files: runtime/metal/MemoryLock.{hpp,cpp} (pure POSIX helpers, no Metal; added to ENGINE_CPP_SOURCES in Makefile),
  runtime/metal/MetalBackend.{hpp,mm} (registry + `lockMemory(mode)` + `lockedBytes()`), runtime/engine/Bootstrap.mm (call).
- Registry: every `allocateBuffer`/`wrapSharedMemory` allocation registers a weak_ptr in `AllocationAccounting::registry`
  (MetalBackend.mm `registerAllocation`). All long-lived model memory goes through these two entry points
  (there is no mmap'd weights path: weights are Shared MTLBuffers filled by pread — WeightImages.cpp:21; expert arena ExpertStore.cpp:4211/4798/4944/5085;
  KV extents PageStorage.cpp:93 (Addressed); lane/GDN state QwenState.cpp:133; decode/prefill scratch Qwen4Steps.cpp:200/201/260;
  runtime arenas RuntimeArenas.hpp:330/563; drafter DFlashDraft.cpp:98/127; staging/tables ExpertStore.cpp:1391/4223/4225..; vision Vision.cpp:148;
  ANE IOSurface wrap Program.mm:429 via wrapSharedMemory; ANE FFN AneFfn.cpp:402).
- Pass: Bootstrap.mm, in the requireWarmupAndAnnounce lambda, after warmups + `reclaimIdleState`/`releaseEmptyExtents`, before the final memory check
  (`backend().lockMemory(memoryLockModeFromEnvironment())`). Largest region first, within budget = min(RLIMIT_MEMLOCK (soft raised to hard
  when possible), vm.user_wire_limit) − already locked (`memoryLockBudget`). Regions are mlock'ed in 256 MiB chunks so a limit hit midway keeps the
  chunks before it (partial lock). First failure's errno + buffer label logged. Sub-page tails are not locked and not counted as failures.
- After the pass `lockEnabled=true`: buffers allocated later (KV extents grown on demand, lane state, scratch, restoreMemory) lock on arrival
  (`lockLateAllocation`, up to 8 stderr lines "[mlock] late buffer ..." on shortfall). `releaseMemory`/destruction munlock first (`MetalAllocation::detach`).
  A second `lockMemory()` call tops up partially locked buffers.
- Locks are per-process wired pages: a mlocked page that is also in a Metal residency set is fine (verified: wired + GPU-bound test passes with MTL_SHADER_VALIDATION=1).
- Log (A3), stderr, once at the pass, e.g.
  `[mlock] locked 0.03 GiB of 0.03 GiB (2 regions), failures 0 (errno 0), untouched-at-lock 0.00 GiB, budget 18677 MiB`
  `[mlock] 0.00 GiB in Private-storage buffers cannot be mlocked (kept resident by the residency set)`
  (`regions` counts regions attempted in that pass; "failures N first=<label>" appears when something did not fit).
- Diagnostic `untouched-at-lock` = bytes not resident (mincore) when locked. mlock FAULTS THEM IN: any never-touched part of a Shared buffer
  (e.g. an expert arena not yet filled, KV extents) becomes committed and adds to phys_footprint. If `untouched-at-lock` is large, footprint
  grows by that amount — this is the main risk for the "footprint unchanged" restriction; coordinator should compare footprint ON/OFF.

## Storage modes (A1 question) — which buffers are Private?
Everything big is Shared (newBufferWithLength, MTLResourceStorageModeShared): weights, expert arena + staging, KV pages, lane/GDN state, scratch, drafter, tables.
Private (grep BufferStorage::Private): qwen-gate-scratch + linear-input/sums/partials/rotated scratch (RuntimeArenas.hpp:590-605; small, MB-scale),
image embeddings (Runtime.cpp:1215, transient), residency kick target (4 B). Private buffers have no CPU mapping (`contents()==nullptr`), so mlock cannot apply.
Can macOS page them out? They are anonymous IOGPU/AGX memory in unified memory: wired by the GPU driver while a command uses them (resident), and
otherwise only pageable/compressible, which is why the engine's Residency set (runtime/metal/Residency.hpp: requestResidency + 500 ms heartbeat,
keep-alive default 600 s, `kResidencyKeepAliveSeconds`) exists — its header comment says idle memory "could be compressed under pressure". The only pin
available for Private is therefore that residency set (already used for every buffer) with infinite keep-alive; no setPurgeableState needed/used (buffers are NonVolatile by default).
Not measured here (no GPU-memory probe without a model). Consequence: the Private part (~tens of MB) is outside mlock; negligible against 10.4 GB.
Important related fact: the residency set keep-alive lapses after 600 s idle ("memory goes back to macOS when the engine releases it"); mlock'ed Shared
buffers stay wired regardless. Idle release (`MemoryControl` / `releaseMemory`) still frees buffers (and munlocks) on purpose.

## Expected locked GiB on the real model (ESTIMATE from code, not measured — coordinator: read the [mlock] line)
Total resident ≈ 10.4 GB steady (spec). By category, all Shared => lockable: expert arena (resident expert slots, the bulk), dense/attention/embedding
weights images, KV extents (grows with context; late-locked), lane+GDN state, decode/prefill scratch, drafter weights+window, staging/tables.
Expected `locked ≈ total Shared ≈ 10.3-10.4 GiB`, Private ≈ 0.0x GiB unlocked => coverage ~99%+ of the 10.4 GB. Budget is 18.2 GiB (vm.user_wire_limit 19.585 GB)
so no shortfall expected; KV growth late-locks until the budget runs out. If the host runs near the wire limit, partial lock is logged, never fatal.
Use SPLASH_LOG_ALLOCS=<MB> to see per-buffer sizes/modes ("[alloc] ... shared|private").

## Tests (A4)
1. dev/tests/engine/memory_lock_test.cpp (target `test-memory-lock`, also in `test-engine-cpu`): 8 tests, reads wired state back from the VM map
   (mach_vm_region_recurse user_wired_count), not from mlock's return: lock/unlock one region; touched memory not counted untouched; unaligned range;
   budget cap + largest-first + report line; everything fits; LOW RLIMIT (setrlimit soft=hard=300 MiB in a forked child): kernel refuses at EAGAIN after 256 MiB,
   budgeted pass locks exactly 300 MiB partial, no crash; soft limit raised to hard; env mode parsing.
2. dev/tests/engine/metal_backend_test.mm `memoryLock` (Shared + view + wrapped page wired, Private has no contents, Off locks nothing, late buffer locked, release unlocks,
   restore relocks) and `memoryLockLimited` (RLIMIT lowered to 16 MiB: Require throws, On reports partial with errno, no crash, late buffer past budget fine).
## Sabotage results (each reverted, re-run green)
- MemoryLock.cpp mlock skipped -> memory_lock_test 3/8: "FAIL lock and unlock one region: mlock returned but the region is not wired", "unaligned range: inner page not wired",
  "budget caps...: wired state does not match the report", "everything fits: not wired", low-rlimit "kernel limit: locked 600 MiB"; metal test: "a Shared or wrapped buffer is not wired after lockMemory".
- Budget cap removed (`total = end - alignedBegin`) -> "FAIL budget caps, largest first: mid got 8388608" and low-rlimit child "partial lock 260 MiB". (First attempt: the sed did not match, so "8/8 passed" was a no-op sabotage; redone with the edit confirmed by grep.)
- lockLateAllocation disabled -> "FAIL: a late buffer was not locked".
- Require never throws -> "FAIL: unexpected exception: Require accepted a partial lock".
- detach does not munlock -> "FAIL: released memory stayed counted as locked".
- Real finding from the tests: a second lockMemory() skipped partially locked buffers (reported 0 regions); fixed to top up the remainder.

## Risks
- Footprint: mlock commits untouched pages (see above). Compare phys_footprint ON vs OFF live.
- Wiring ~10 GB takes time at Ready (page-in of non-resident pages; sequential, chunked) — measure load/ready delta.
- wired memory cannot be reclaimed by macOS under pressure from other apps: they get less (intended), but a system with <~5 GB headroom can stall other processes.
- Anything allocated through a path other than allocateBuffer/wrapSharedMemory (none found) would not be locked; host heap (std::vector scratch, pread buffers, mmap'd files) is NOT locked — weights are not mmap'd, so nothing big is missed, but host-side tables (predictor, token tables) are small and unlocked.
- Process-wide wire limit is shared with other wired memory; failures are logged, not fatal (except SPLASH_MLOCK=require).
