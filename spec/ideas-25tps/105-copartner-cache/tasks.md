# Spec 105 Tasks — Co-Partner Cache Affinity

- [x] T01 Offline extractor: Write `bench/build_copartners.py`, generate `copartners.bin` (384 KiB) from `sc1.routes.jsonl` and `sc2.routes.jsonl`, verify file size and format.
- [x] T02 Offline scorer & sabotage validation: Run `score2t.py` on Top-8 co-partner policy (verify +3.19 to +3.5 pt gain) and sabotage test (verify -14.9 pt collapse).
- [x] T03 Engine data structure: Create `runtime/model/ExpertCopartners.hpp` (flat 384 KiB table, zero-allocation lookup, safe bounds check, default-off fallback). (commit `745a15a`)
- [x] T04 Recycler integration: Update `SlotRecycler.{hpp,cpp}` and `ExpertStore.cpp` to pass current routed block/experts and apply affinity boost in `lowestScore`. (commit `745a15a`)
- [x] T05 Unit test & sabotage proof: Create `dev/tests/engine/copartner_cache_test.cpp`, run tests, sabotage table values to prove failure, revert and record. (commit `745a15a`)
- [x] T06 Build verification: Clean compile with `-Werror`, verify existing CPU test suite (`test-engine-cpu`). (commit `745a15a`)
- [x] T07 Identity & Benchmark: Run greedy identity test (4/4 bit-identical) and live `gpujob.py` benchmark. (commit `745a15a` + bench results in `evidence/run105_results.json`)
  - Identity: 4/4 bit-for-bit identical across short, chat4, mid, paste5k.
  - Sabotage: deliberate corruption caught by assertion.
  - Benchmark: BASE 12.91 tok/s vs COPARTNER 12.68 tok/s (-1.82%). NEGATIVE RESULT under unified global cache; keep disabled by default (`SPLASH_EXPERT_COPARTNER=0`).
