# spec 94 learned expert cache - worker notes (C++ engine, worktree wt-94-learned, branch agent/94-learned)

Flag: `SPLASH_EXPERT_CACHE_POLICY=learned` (default off; existing default stays lru).
Optional: `SPLASH_EXPERT_LEARNED_WEIGHTS=path` (learn.py JSON), `SPLASH_EXPERT_LEARNED_LOG=N` (stderr line per N block-0 cycles: mean eviction-decision us; also turns on decision timing).
No model was loaded. Nothing staged or committed.

## Task status
- T1 feature state (R1): DONE  runtime/model/ExpertLearnedScore.hpp (LearnedExpertScore::update/features)
- T2 score + policy (R2,R3,R5): DONE  ExpertLearnedScore.hpp score(); SlotRecycler.{hpp,cpp} Learned policy; ExpertCachePolicy.hpp parse "learned"; ExpertStore.cpp wiring
- T3 tests + sabotage (R4): DONE  dev/tests/engine/slot_recycler_test.cpp (6 new tests + Learned added to 5 policy-generic tests); expert_store_test.mm reruns under learned via SPLASH_TEST_EXPERT_POLICY=learned
- T4 build + regressions (R6): see results below

## Design
- Scorer state: per (block, expert) 64 B (last, upd, nowCycle, total, cnt[3], wdec[2], rows, wsum, row0) = 48*512*64 B = 1.5 MB host (spec said ~1.2 MB).
- Cycle = one ExpertStore::Impl::route() of a block (decode step or prefill chunk) == learn.py per-layer stream index t.
- Decays are lazy (value * rate^(T - upd), power table up to 256, std::pow beyond) == learn.py's per-cycle multiply.
- Eviction decision: SlotRecycler keeps a float score per slot (learnedScore_). The store refreshes scores of the block's resident experts once per route (learnedUpdate) and scores each new claim right after claim() (learnedSetScore, both the demand claim and the prefetch/candidate claim). claim() = one flat scan over slots, lowest score wins, ties -> lowest lastLoad_ (older). Eligibility = same as LRFU/LRU (not free, lastLoad_ != load, leaseCount_ == 0).
  A freshly claimed slot is -inf until the store scores it; with no scores at all the policy is exactly LRU.
- Scores of other blocks' slots are as of those blocks' own latest route (not re-evaluated at the current block's cycle). That equals learn.py, which scores each layer's cache at that layer's own cycle.

## Feature mapping to learn.py features() (ExpertLearnedScore.hpp; order = linear_weights.json)
| # | name | learn.py col | C++ (features()) |
| 0 | age | `age=min(t-last,1000)`, never = 1000 | x[0] |
| 1 | log1p_age | np.log1p(age) | x[1] |
| 2 | lifetime_freq | total/(t+1) | x[2], total/(T+1) |
| 3-5 | dec0.5/0.8/0.95 | cnt[i]*=a each cycle, +1 if sel | cnt[0..2], lazy decay, +1 in update() `used` loop |
| 6 | layer | layer id (trace block) | block index |
| 7 | used_now | age==0 | x[7] |
| 8-10 | rows_now, wsum_now, row0_now | now[0..2] over live rows | Pick accumulation in update(); valid only if nowCycle==T |
| 11-12 | wdec0.5/0.85 | wdec*=d; wdec+=now[1] | wdec[0..1] lazy decay + weight add |
| 13-14 | prefill, prefill_share | pf (prefill usage) | 0 (omitted; coef 0, mean 0, scale 1 in JSON) |
Builtin weights == linear_weights.json exactly (max |diff| 0, one-off check with LearnedWeights::parse on the spec file).
Divergences from learn.py (all documented in code):
- live-row filter uses per-lane `row % SPLASH_TARGET_VERIFY_ROWS < verify_rows[lane]`; learn.py uses `range(min(sum(verify_rows), rows))` (identical for one lane, which is the single-user case).
- the "used" set is the route's tile experts (live routes only); learn.py's `sel` also includes picks of non-live rows.
- picks only for decode loads with exactly 1 part and readable selected+routingWeights buffers; otherwise the this-cycle/weight features are 0 (prefill features 0 as spec allows).
- Verified differentially: 400-cycle random stream through learn.features() (python, exec'd from learn.py) vs C++ features(): max abs diff 4.8e-6 over 16 experts x 13 features (float32 state). Script in scratchpad diff/ (gen.py, drv.cpp), not committed.

## Where (file:line, approximate; run `grep -n learned`)
- runtime/model/ExpertLearnedScore.hpp : LearnedWeights (builtin/parse/fromEnvironment), LearnedExpertScore
- runtime/model/ExpertCachePolicy.hpp : enum Learned, parse/name
- runtime/model/SlotRecycler.{hpp,cpp} : setScore/score/timeDecisions, lowestLearned(), lruOrder(), claim() branch, resize/reset of learnedScore_
- runtime/model/ExpertStore.cpp : PartTiles::weights; Impl::learned, learnedUpdate/learnedSetScore/learnedLog/armLearned; route() hooks; learnedParts around the route() call; creation after the sizes are built (policy == Learned)
- dev/native.mk : header added to slot-recycler test prerequisites (it had no dep on the new header)

## Commands
- build: `make BUILD=build-94 -j8` (clean, -Werror)
- recycler/scorer unit tests: `make BUILD=build-94 build-94/engine-tests/slot-recycler && build-94/engine-tests/slot-recycler dev/tests/fixtures/kv-selection-traces`
- store tests (Metal synthetic, no model): `make BUILD=build-94 build-94/engine-tests/expert-store && build-94/engine-tests/expert-store` ; under learned: `SPLASH_TEST_EXPERT_POLICY=learned build-94/engine-tests/expert-store`

## Results
- Build: `make BUILD=build-94 -j8` clean under -Werror (MEASURED).
- slot-recycler test: PASS (incl. 6 new learned tests; Arc/Lru/Lrfu/Learned run through leasesProtectSlots, leasesSkipVictims, availableSlotsCountEvictableCapacity, shrinkingWithLeasesIsAtomic, claimsAllocateNothing).
- Eviction decision cost: MEASURED 1.6-1.7 us mean per recycling claim at 2362 slots (flat scan); test bound < 20 us. Per-route refresh of a block's ~50 resident scores: DERIVED ~3 us (~60 ns each), not measured in the live store. Total per block route with a few misses: DERIVED < 10 us.
- expert-store (Metal synthetic, no model), lru vs learned (SPLASH_TEST_EXPERT_POLICY): --route-job-leases, --demand-halt, --isolated-geometry-leases, --subset-loads, --decode-pipeline: PASS under both (exit 0). Default mode and --stream-execution-modes: FAIL identically under lru AND learned with "missing Metal function: moe_expert_gguf_sg" (build-94 metallib/test mismatch, pre-existing, unrelated to policy); the learned policy was constructed in those runs ("linear score over N blocks" logged), but their pass/fail is not informative. Logs: out94/store-*.log.
- Differential vs learn.py features(): max abs diff 4.8e-6 (13 features x 16 experts, 400 cycles).
- Not verified (needs model/GPU): routingWeights buffer is host-readable and final when route() runs (assumed same as `selected`, which route already reads); live hit-rate / tg effect; greedy identity (eviction cannot change values; flag-off path is untouched apart from an unused PartTiles field and null-checks).

## Sabotage runs (each reverted; recycler test then PASS again)
- S1 drop lease+current-load protection: FAIL "cannot evict a leased slot" (evict() backstop)
- S1c drop current-load protection only: FAIL "Learned evicted a leased or current-load slot, or not the lowest-scored eligible one (key 3)"
- S1d drop LRU tie-break: FAIL "a tie did not evict the least recently used"
- S2 evict highest score: FAIL "did not evict the lowest-scored slot (key 1)"
- S3 decay 0.95 -> 0.9: FAIL "expert 0 feature 5: got 1.710000, want 1.852500"
- S4 row0 never set: FAIL "expert 2 feature 10: got 0.000000, want 1.000000"
- S5 age cap 1000 -> 100: FAIL "a never-routed expert has wrong features"
- S7 intercept sign flipped: FAIL "score of expert 2: got -3.958333, want -6.958333"
- S8 setScore no-op: FAIL "did not evict the lowest-scored slot (key 1)"
Not sabotage-covered: the ExpertStore wiring (learnedUpdate refresh, learnedSetScore after claims, picks extraction); only compile-checked plus the synthetic store tests run through it.

## Open risks
- Prefetched-but-never-routed slots score -inf (age 1000), so they are evicted first, like LRFU's unvoted keys; could hurt prefetch hit rate. Check live.
- Cross-block comparison: scores are as of each block's own last route, shared arena compares across blocks (learn.py trained per-layer caches).
- Multi-part decode loads carry no picks (features 8-12 partially 0).
- Mistake during work: ran `git checkout runtime/model/SlotRecycler.hpp` and had to redo my header edits; redone and verified (out94/SlotRecycler.hpp.good copy matches). No staging/commits.
