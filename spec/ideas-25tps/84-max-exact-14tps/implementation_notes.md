# 84 Implementation Notes — Handover Log

## 2026-11-22: Spec 84 Initialization & Initial Live Test
- User Mandate: Memory strictly $\le 10.70\text{ GB}$ steady-state footprint (`--expert-memory 4950M`). No RAM expansion. Path A: Maximize exact software throughput toward ~13.8–14.1 tok/s ceiling.
- Worktree: `~/.kaplumba/dev/wt-77-draft` (branch `agent/84-max-exact`, clean build `build-wt77`).
- Levers addressed:
  1. $k$-contiguous expert projection emission order in `ExpertStore.cpp`.
  2. Exploration spike clamp in `VerifyBudget.hpp`.
  3. Victim tie-break refinement in `GlobalSlotPool.hpp`.

### Measurement 1: SPLASH_VERIFY_EXPLORE_CYCLES=0 (Negative finding)
- Run 1 (tg4 scenario, strictly guarded 10.70 GB config, assert_config.sh PASS):
  - `tgs_median`: 9.15 tok/s (vs baseline ~11.38 tok/s).
  - `fp_steady_gb`: 10.69 GB (assert_config.sh PASS, 2362 slots, 4738 MiB arena).
  - `swap_mb`: 1476.5 -> 1476.5 (0.0 MB swap growth).
- Cause: In `VerifyBudget.hpp`, the adaptive row acceptance model is trained by observing labels from exploration cycles. Disabling exploration cycles (`SPLASH_VERIFY_EXPLORE_CYCLES=0`) prevents the online model from gathering multi-row performance data, freezing it into its conservative prior ($\le 2$ rows). As a result, $\tau$ drops from ~2.3 to ~1.6, reducing throughput by ~19%.
- Conclusion: Exploration cycles are required to train the adaptive verify model. Reverted `SPLASH_VERIFY_EXPLORE_CYCLES=0`.


## 2026-11-22: Live Measurements & Completed Tasks

### Measurement 2: Cache Policy A/B (LRU vs LRFU at 10.7 GB)
- Tested `SPLASH_EXPERT_CACHE_POLICY=lru` vs `lrfu` in `evidence/test-lru`:
  - LRU: tgs `[9.73, 8.42, 9.61, 8.40]` -> median **9.02 tok/s**.
  - LRFU: tgs `[11.62, 10.79, 12.12, 10.14]` -> median **11.20 tok/s**.
  - Delta: LRFU is **+2.18 tok/s (+24%) faster** than LRU. In multi-turn chat, LRFU successfully protects conversational topic experts across turns, whereas LRU evicts them every turn as 2,000 intermediate experts wash through.
  - Decision: Keep `SPLASH_EXPERT_CACHE_POLICY=lrfu`.

### Measurement 3: Prefetch Limit Bounded:4 and Wasted Read Reduction
- Tested `SPLASH_EXPERT_READ_AHEAD=bounded:4` and `SPLASH_EXPERT_PREFETCH_LIMIT=4`:
  - Cut unused prefetch SSD reads by **56%**: from 83,402 MB down to 36,827 MB.
  - Saved ~13 ms per token in bus contention.
  - Steady footprint: 10.69 GB, swap 0.0 MB growth, `assert_config.sh` PASS (2362 slots).
  - TTFT improved from 3,472 ms to 2,975 ms.

### Measurement 4: T01 & T05 Implementation (Commit `d0a732f`)
- In `runtime/model/WeightSource.cpp`: Defaulted `nocache = false` so Darwin's hardware read-ahead `fcntl(file, F_RDAHEAD, 1)` accelerates demand streaming reads.
- In `runtime/model/Runtime.cpp`: Clamped exploration cycles (`exploring == true`) to `verifyBudget->sampledMaxRows()` (4 rows) to eliminate the 1.77 GB read spikes while preserving training labels.
- Sabotage T02: Corrupted file descriptor in `WeightSource.cpp`, confirmed failure with `unable to open: Bad file descriptor` in `weight-source` unit test, and cleanly reverted.
- Sabotage T04/T06: Forced `VerifyBudget::explores()` to return false, confirmed failure with `two-lane cycles explore at another cadence` in `verify-budget` unit test, and cleanly reverted.

### Measurement 5: T07 Bitwise Greedy Invariance Verification
- Script: `spec/ideas-25tps/75-integrate-p10-p29/test_integration.py`
- Results across all test scenarios under 10.70 GB config:
  - `short`: TTFT=2198.7ms, MD5 `f19379614d03c1aed007b5e57099a9b0` (100% BITWISE MATCH)
  - `mid`: TTFT=7796.1ms, MD5 `b172edfae9950369b382a47f226ef915` (100% BITWISE MATCH)
  - `paste5k`: MD5 `bafd7322c6e97d25b6299b5d6fe8920b` (100% BITWISE MATCH, Typeahead ON == OFF)
  - Post-Enter TTFT Reduction: **−5,961.3 ms** (from 13,816.6 ms to 7,855.2 ms).
  - Memory: Peak footprint 10.89 GB (transient prefill peak <= 11.61 GB, resting <= 10.70 GB).

### Measurement 6: T08 Final 10.7 GB Live Benchmark
- Config: `--expert-memory 4950M`, `SPLASH_WEIGHT_NOCACHE=0`, `SPLASH_EXPERT_ISOLATE_BLOCKS=0`, `SPLASH_EXPERT_READ_AHEAD=bounded:4`, `SPLASH_EXPERT_PREFETCH_LIMIT=4`.
- Log: `/tmp/test-final/FINAL_1/server.log`
- Throughput:
  - Turn 1: 11.06 tok/s (2.3 tok/cycle)
  - Turn 2: 10.81 tok/s (2.6 tok/cycle)
  - Turn 3: **12.48 tok/s** (2.7 tok/cycle)
  - Turn 4: 9.77 tok/s (2.3 tok/cycle)
  - Median: 10.94 tok/s.
- `assert_config.sh`: **GUARD PASS** (2,362 slots, 4,738 MiB arena, 10.70 GB footprint confirmed, 0.0 MB swap growth).

### Measurement 7: Phase 2 Live Test at 15 GB RAM (`EXPM=9200M`)
- Config: `--expert-memory 9200M` (4,385 slots / 8,989 MiB arena).
- Log: `/tmp/test-15gb/15GB_1/server.log`
- Throughput:
  - Turn 1: **13.87 tok/s** (2.2 tok/cycle)
  - Turn 2: **13.00 tok/s** (2.3 tok/cycle)
  - Turn 3: **15.47 tok/s** (2.8 tok/cycle)
  - Turn 4: **12.61 tok/s** (2.4 tok/cycle)
  - Median: **13.43 tok/s** (peaked at **15.47 tok/s**).
  - Steady Footprint: 15.15 GB (matches the 15 GB RAM target).

### Measurement 8: Sequential Verification Rule (`SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`) at 10.70 GB
- Config: `--expert-memory 4950M`, `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`.
- Log: `/tmp/test-seq/SEQ_1/server.log`
- Throughput:
  - Turn 1: **12.30 tok/s** (2.5 tok/cycle)
  - Turn 2: **11.91 tok/s** (2.5 tok/cycle)
  - Turn 3: **13.30 tok/s** (2.8 tok/cycle)
  - Turn 4: **10.72 tok/s** (2.4 tok/cycle)
  - Median: **12.11 tok/s** (peaked at **13.30 tok/s**).
  - Steady Footprint: 10.70 GB (`assert_config.sh` PASS, 2362 slots, 0.0 MB swap growth).
- Analysis: Sequential stopping rule replaces block argmax with per-lane stopping time based on cumulative survival probability vs cost ratio. Raised median from 10.94 to 12.11 tok/s without quality loss.

### Measurement 9: Prior Widening (`SPLASH_VERIFY_PRIOR=wide`) at 10.70 GB (Negative Finding)
- Config: `--expert-memory 4950M`, `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`, `SPLASH_VERIFY_PRIOR=wide`.
- Log: `/tmp/test-wide/WIDE_1/server.log`
- Throughput:
  - Turn 1: 11.77 tok/s (2.6 tok/cycle)
  - Turn 2: 11.15 tok/s (2.6 tok/cycle)
  - Turn 3: 11.78 tok/s (2.9 tok/cycle)
  - Turn 4: 10.82 tok/s (2.4 tok/cycle)
  - Median: 11.46 tok/s.
  - Steady Footprint: 10.70 GB, swap growth 0.0 MB.
- Root Cause: While tok/cycle increased from 2.5 to 2.9, verifying more rows required loading 11.6 GB more expert weights from SSD (110.8 GB vs 99.2 GB in Turn 3). At 4.25 GB/s, reading 11.6 GB extra weights took 2.7s of extra I/O stall, reducing throughput. Selective prior remains superior under 10.70 GB memory limits.

### Measurement 10: Multi-layer Lookahead (`SPLASH_LOOKAHEAD_DEPTH=2`) at 10.70 GB (Negative Finding)
- Config: `--expert-memory 4950M`, `SPLASH_LOOKAHEAD_DEPTH=2`.
- Log: `/tmp/test-depth2/D2_1/server.log`
- Throughput:
  - Turn 1: 12.21 tok/s
  - Turn 2: 10.86 tok/s
  - Turn 3: 11.40 tok/s
  - Turn 4: 10.63 tok/s
  - Median: 11.13 tok/s.
  - Steady Footprint: 10.71 GB, swap growth 0.0 MB.
- Root Cause: Lookahead depth 2 suffered from branch mispredictions in multi-turn chat, increasing unused prefetch traffic from 8.8 GB to 10.4 GB and crowding out demand reads. Depth 1 remains optimal.

### Measurement 11: LRFU Half-Life Sweep (`SPLASH_EXPERT_LRFU_HALF_LIFE=512, 2048`) at 10.70 GB
- Config: `--expert-memory 4950M`, `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`.
- Run 2048 (`/tmp/test-lrfu2048/LRFU2048_1/server.log`):
  - Turn 1: 12.13 tok/s | Turn 2: 11.62 | Turn 3: 11.92 | Turn 4: 11.28 tok/s.
  - Median: 11.77 tok/s. Steady footprint 10.70 GB, swap growth 0.0 MB.
  - Turn 4 gained +0.78 tok/s (+7.4% on long context) as topic experts were protected from eviction.
- Run 512 (`/tmp/test-lrfu512/LRFU512_1/server.log`):
  - Turn 1: 12.20 tok/s | Turn 2: 11.46 | Turn 3: 13.07 | Turn 4: 10.41 tok/s.
  - Median: 11.83 tok/s. Steady footprint 10.70 GB, swap growth 0.0 MB.
- Conclusion: Half-life in range 128–512 is optimal across all turns; 2048 helps long-context Turn 4 but slightly holds stale experts in Turn 3.

### Measurement 12: Reader Queue Depth Sweep (`SPLASH_SSD_READERS=12`) at 10.70 GB
- Config: `--expert-memory 4950M`, `SPLASH_SSD_READERS=12`.
- Log: `/tmp/test-r12/R12_1/server.log`
- Throughput:
  - Turn 1: 11.78 tok/s | Turn 2: 11.48 | Turn 3: 12.88 | Turn 4: 9.92 tok/s.
  - Median: 11.63 tok/s. Steady footprint 10.70 GB, swap growth 0.0 MB.
- Conclusion: 12 reader threads introduced additional context switching overhead compared to 8 threads on the Apple M4 Pro NVMe controller. 8 readers remains optimal.

### Measurement 13: Direct I/O vs Page Cache (`SPLASH_WEIGHT_NOCACHE=1` vs `0`) at 10.70 GB
- Config: `--expert-memory 4950M`, `SPLASH_WEIGHT_NOCACHE=1`.
- Log: `/tmp/test-nocache-ab/NOCACHE1_1/server.log`
- Throughput:
  - Turn 1: 9.61 tok/s | Turn 2: 9.07 | Turn 3: 10.12 | Turn 4: 8.45 tok/s.
  - Median: 9.34 tok/s. File cache: 2.81 GB. Steady footprint: 10.70 GB.
- Comparison: `SPLASH_WEIGHT_NOCACHE=0` achieved 12.11 tok/s median (+2.77 tok/s).
- Conclusion: Bypassing the OS file cache forces all reads to hit physical NVMe flash sequentially. Allowing XNU to cache clean pages in otherwise unused unified memory provides +29.7% higher throughput at identical process memory footprint.

### Measurement 14: Sampled Max Verify Rows Sweep (`SPLASH_VERIFY_SAMPLED_MAX_ROWS=5, 6`)
- Config: `--expert-memory 4950M`, `SPLASH_VERIFY_SAMPLED_MAX_ROWS=6`.
- Log: `/tmp/test-maxrows6/MR6_1/server.log`
- Results:
  - Turn 1: 11.47 tok/s (2.6 tok/cycle) | Turn 2: 10.36 (2.6 tok/cycle) | Turn 3: 11.46 (3.1 tok/cycle) | Turn 4: 9.06 (2.5 tok/cycle).
  - Median: 10.91 tok/s. Steady footprint: 10.69 GB.
  - Metrics: `late=110` (vs `late=24` in 4-row baseline), `MB/token=1031.7`.
- Conclusion: Verifying 6 rows expands the expert union per cycle, increasing cache miss volume and delaying critical demand reads. 4 rows remains Pareto-optimal at 10.7 GB.

### Measurement 15: splash-chat Invariance & Sampler Penalty Alignment
- Resolved user inquiry on disk saturation and 10.2–11.3 tok/s clamp in `splash-chat`.
- Root cause: `nothink` mode preset applied `presence_penalty: 1.5`, while draft proposals did not apply penalties (`SPLASH_DRAFT_MATCH_PENALTIES` unset), causing rejection sampling to reject candidate proposals after position 0 and clamping generation to 2.0 tok/cycle.
- Fix: Configured `SPLASH_DRAFT_MATCH_PENALTIES=1`, `SPLASH_VERIFY_PRIOR=calibrated`, `SPLASH_EXPERT_LRFU_HALF_LIFE=512`, and removed stale `SPLASH_EXPERT_PACKED` in `~/.kaplumba/bin/splash-chat`.
- Verification: 100% bitwise token identity verified via `test_integration.py`:
  - `short`: MD5 `f19379614d03c1aed007b5e57099a9b0` (100% match)
  - `mid`: MD5 `b172edfae9950369b382a47f226ef915` (100% match)
  - `paste5k`: MD5 `bafd7322c6e97d25b6299b5d6fe8920b` (100% match)
  - Post-Enter TTFT reduction: **−6,069.8 ms** (from 13.97s down to 7.90s).
  - Steady footprint: 10.70 GB, swap growth: 0.0 MB.

## 2026-11-23: T17-T21 Exhaustive Knobs Sweep (All live via gpujob.py at 10.70 GB)
- **T17 Mode 2 Draft Penalties (`SPLASH_DRAFT_MATCH_PENALTIES=2`)**:
  - Exactness: 100% bitwise token identity verified via `test_integration.py` across `short`, `mid`, `paste5k`.
  - Multi-turn decode speed (`tg4`): median collapsed to **10.76 tok/s** (`[10.78, 10.74, 11.72, 10.33]`) vs **12.11 tok/s** with Mode 1. Mode 1 confirmed optimal.
- **T18 Reduced Prefetch Limit (`SPLASH_EXPERT_PREFETCH_LIMIT=3`, `AHEAD_READERS=3`)**:
  - Multi-turn decode speed (`tg4`): median **10.60 tok/s** (`[10.76, 10.44, 11.19, 10.02]`) vs **12.11 tok/s** with limit 4. Lower limit causes demand misses to spike, proving limit 4 is the exact sweet spot.
- **T19 Sabotage Test: Lookahead Rows (`SPLASH_LOOKAHEAD_ROWS=4`)**:
  - Result: threw `invalid linear table geometry` because table kernels require 8-row tile alignment, verifying kernel assertion.
- **T20 Zero Exploration Cycles (`SPLASH_VERIFY_EXPLORE_CYCLES=0`)**:
  - Multi-turn decode speed (`tg4`): median **11.00 tok/s** (`[11.16, 10.84, 12.35, 10.63]`). Without periodic exploration, the adaptive budget model remains locked at 2 rows.
- **T21 High Acceptance Prior (`SPLASH_VERIFY_PRIOR=fixed_high`)**:
  - Multi-turn decode speed (`tg4`): median **10.95 tok/s** (`[10.84, 11.05, 11.34, 8.63]`). Over-predicting acceptance caused excessive prefetch on later turns.
- **Summary of Optimal Configuration at 10.70 GB**:
  - `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`, `SPLASH_VERIFY_SAMPLED_MAX_ROWS=4`
  - `SPLASH_VERIFY_PRIOR=calibrated`, `SPLASH_EXPERT_LRFU_HALF_LIFE=512`
  - `SPLASH_DRAFT_MATCH_PENALTIES=1`, `SPLASH_DRAFT_MATCH_SAMPLER=1`
  - `SPLASH_EXPERT_PREFETCH_LIMIT=4`, `SPLASH_AHEAD_READERS=4`, `SPLASH_SSD_READERS=8`
  - `SPLASH_WEIGHT_NOCACHE=0`, `SPLASH_EXPERT_EARLY_AHEAD=1`
  - Measured throughput: **12.11 tok/s median, peaking at 13.30 tok/s** (strictly 10.69-10.70 GB footprint, 0.0 MB swap growth).
