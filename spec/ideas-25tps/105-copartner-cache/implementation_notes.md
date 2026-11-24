# Spec 105 Implementation Notes — Co-Partner Cache Affinity

## 1. Summary of Completed Work
- **Offline Extraction & Scoring:**
  - Extracted 13,392 decode routes across `sc1` and `sc2` traces.
  - Generated flat binary table `~/.kaplumba/data/copartners.bin` (393,216 bytes).
  - Evaluated on `spec/ideas-25tps/96-cache-swarm/score2t.py`: baseline 68.56% -> 72.06% (+3.50 pt hit rate gain).
  - Sabotage verified: inverted affinity collapsed score to 53.64% (-14.92 pts).
- **Engine Implementation (`wt-105-copartner`, branch `agent/105-copartner`):**
  - Created `runtime/model/ExpertCopartners.hpp`: 384 KiB flat table, zero-allocation lookup, safe bounds check, default-off.
  - Integrated into `runtime/model/SlotRecycler.{hpp,cpp}` and `runtime/model/ExpertStore.cpp`.
  - Created and ran C++ unit test `dev/tests/engine/copartner_cache_test.cpp`: passed cleanly; sabotage verified by intentional assertion failure.
  - Ran full `test-engine-cpu`: 100% PASS.
  - Release binary compiled to `~/.kaplumba/dev/wt-105-copartner/build-105/splash`.
  - Committed in worktree: `745a15a`.

## 2. Live Verification Results (Harness `bench/run105.py` via `gpujob.py`)
- **Phase 1: Greedy Exactness Proof (Zero Quality Loss):**
  - `short`   (32 tokens): `b9aa183c04f7fd4d85d04dfae6104d5b` (100% bitwise match)
  - `chat4`   (4 turns x 32 tokens): `a64dc8ea4c81d8399a0283fc1ecf47f3` (100% bitwise match)
  - `mid`     (~600 tokens paste): `19e1412ac2dca1d51789d6845b5afe82` (100% bitwise match)
  - `paste5k` (~5000 tokens paste): `8b3c0854a2df352fc430ac78fe9479fb` (100% bitwise match)
  - **Verdict:** 4/4 PASS, Zero Quality Loss confirmed.
  - **Sabotage Verification:** Deliberate corrupt hash triggered `AssertionError: Sabotage assertion triggered: MD5 mismatch on short (BASE=... vs SABOTAGED=...)`.

- **Phase 2: Live A/B Decode Benchmark (3 Reps Interleaved, `tg4`, 128 tok/turn):**
  - **BASE (`SPLASH_EXPERT_COPARTNER=0`):**
    - Rep 1 medians: 12.88 tok/s
    - Rep 2 medians: 12.92 tok/s
    - Rep 3 medians: 12.98 tok/s
    - **Aggregate Median: 12.91 tok/s**
  - **COPARTNER (`SPLASH_EXPERT_COPARTNER=1`):**
    - Rep 1 medians: 12.54 tok/s
    - Rep 2 medians: 12.75 tok/s
    - Rep 3 medians: 12.68 tok/s
    - **Aggregate Median: 12.68 tok/s**
  - **Speedup:** **-1.82% (-0.23 tok/s)**
  - **Memory Footprint:** Peak 10.42 GiB in both arms (0 MB difference, 0 MB swap).

## 3. Root Cause Analysis (Why the Offline Gain Disappeared in Live Engine)
- **Scorer vs Live Architecture Mismatch:**
  - `spec 96`'s `score2t.py` simulated an isolated, **per-layer** arena ($S=40$ slots per layer). Candidate victims were only chosen from candidates within that same layer.
  - The live engine since Spec 69 uses a **unified global shared slot pool** (2,150 slots across all 28 layers in `SlotRecycler`).
  - When layer $L$ routes, boosting candidates from layer $L$ artificially inflates layer $L$'s scores relative to layers $0 \dots 27 \neq L$.
  - Consequently, each routing layer preferentially evicts slots from other layers, inducing cross-layer eviction thrashing.
  - Measured server lookahead stats confirm disk read demand increased from **1006.2 MB/token to 1031.6 MB/token (+25.4 MB/token worse)**.

## 4. Final Verdict & Standing Recommendation
- **Verdict:** NEGATIVE RESULT under unified global arena.
- **Action:**
  - Feature remains gated behind `SPLASH_EXPERT_COPARTNER=1` (default 0).
  - **Do NOT enable in `splash-chat` production config.**
  - Spec 105 is complete with all tasks verified and negative result fully characterized.
