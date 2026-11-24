# spec 97 page-cache admission - worker notes (no model run, no commit)

## Done (T1-T4)
- T1 counters: runtime/model/ExpertCacheAdmission.hpp (class ExpertCacheAdmission, admitPageCacheCopy). Lazy decay f*decay^(ticks), +1 per routed expert; one mutex.
  Fed in ExpertStore::Impl::route (ExpertStore.cpp, after `pendingBlock = index;`): routed experts of the route, deduped, observed BEFORE any read of that route is planned. Shared expert (id >= shape.experts) excluded.
- T2 twin fd: WeightSource.cpp Impl::uncached() (once_flag, opens 2nd fd F_NOCACHE lazily on first uncached read, NOT at load; no fd opened when flag off). New overloads readFile/readFileGather(..., bool cached), uncachedDescriptor(), cachedReads()/uncachedReads() (counted by the descriptor actually used).
- Flags: SPLASH_EXPERT_CACHE_ADMIT=<K> (double; unset/empty/0 = off, identical code path: `admission` null -> old 2-arg readFile), SPLASH_EXPERT_CACHE_ADMIT_DECAY=<r> (default 0.98, (0,1]). Invalid -> invalid_argument.
- T4: prints "[admit] page-cache admission on: K= decay=" at load and "[admit] reads cached= nocache= cached_share=" in lookaheadReport (every 4800 steps + final).

## Read paths (ExpertStore.cpp)
Covered: all expert SSD reads go through Impl::readPiece (the 3 branches: packed-merged gather, packed fileAt, GGUF run.file), reached from demand loads (2233, 2317 old numbering), read-ahead/prefetch readers (3257), prefill/major loads (3412). Decision = Impl::pieceCached(group,piece): cached iff ANY expert whose bytes the piece spans has f>=K (merged piece: expert k; else byte range -> expert range via native bytes + run.inPage).
Covered: warmCandidate F_RDADVISE (skipped when f<K).
Not covered: readRepackRows (no-file repack branch, not an SSD file read), ExpertStore.cpp:1196 storedRepackRows(projection,0,1) probe (metadata only), non-expert weights (dense/attention loaded via WeightImages use the 2-arg cached path), KV spill reads. Pieces spanning several experts (count>1 groups) are cached if any member is hot (conservative; some cold-expert bytes keep a copy). Unaligned F_NOCACHE reads silently go through buffer cache (kernel behavior); store already page-widens runs but piece boundaries inside a run use kPageBytes-aligned splits only when splitReadPieces aligns (pre-existing).

## Tests
- make BUILD=build-97 test-expert-cache-admission  (dev/tests/engine/expert_cache_admission_test.cpp; added to native.mk CPU tests + weight-source list). PASS.
- make BUILD=build-97 -j8 : clean -Werror. weight-source test PASS.
## Sabotage (observed failures)
- admitPageCacheCopy `>=` -> `<`: "2 uses < K=3 was admitted"
- always-nocache descriptor / always-cached descriptor in WeightSource::readFile(..,cached): "reads were not counted on their descriptor"
- counter on wrong side: "reads were not counted on their descriptor"
- Lesson: first version counted by the `cached` argument, so always-nocache sabotage PASSED (identical bytes); fixed to count by actual fd.
NOT tested: pieceCached byte->expert mapping and the store integration (needs expert_store_test.mm with model/Metal; not run). Live A/B left to coordinator.
