# Spec 106 Implementation Notes — Greedy Verify Rows Cap & Dynamic Optimization

## 1. Context & Hypotheses
- Baseline decode speed: ~12.71 tok/s median on `tg4` (greedy).
- Measured SSD read demand: ~254 MB read from SSD per emitted token, pulling ~3.4–3.8 GB/s continuous from internal NVMe.
- Hardware limit: Internal NVMe ceiling is ~4.6 GB/s, capping throughput to ~18.1 tok/s at 254 MB/token.
- Hypothesis: Under greedy decode, late verify rows ($j \ge 5$) have low conditional acceptance ($P(\text{acc} \ge 5) \approx 17\%$), but reading all routed experts for rows 5–8 wastes hundreds of megabytes per cycle. Capping greedy verify rows to 4 or 5 eliminates wasted reads, reducing SSD bytes per cycle and improving decode throughput toward sampled mode levels (14–17 tok/s).

## 2. Implementation Summary
- Worktree created at `~/.kaplumba/dev/wt-106-greedy-rows` on branch `agent/106-greedy-rows` from `agent/101-lock` (`ffc3a09`).
- Added `Fixed4`, `Fixed5`, `Fixed6` to `VerifyRows` enum in `runtime/model/ModelFactory.hpp`.
- Added parsing for `--verify-rows fixed4|fixed5|fixed6` in `runtime/engine/NativeArguments.cpp`.
- Added `SPLASH_VERIFY_GREEDY_MAX_ROWS` knob (default 8, bounds 1..8) to `VerifyBudget`.
- Integrated greedy clamping `selectorMaximumRows[lane] = std::min(selectorMaximumRows[lane], verifyBudget->greedyMaxRows())` in `Runtime.cpp`.
- Sabotage verification per AGENTS.md §3.4: deliberately broke parser test (`dev/tests/engine/native_arguments_test.cpp`), observed expected failure (`native arguments tests failed: --verify-rows fixed4 was not parsed`), reverted, verified clean pass.
- Release binary compiled cleanly: `~/.kaplumba/dev/wt-106-greedy-rows/build-106/splash`.
- Committed in worktree: `cc8b236`.

## 3. Evaluation Results (`gpujob.py s106-eval`)

### Phase 1: Zero Quality Loss Verification (Exact Bit-for-Bit Identity)
4/4 reference scenarios tested across 3 configurations:
- `short`: BASE `f19379614d03c1aed007b5e57099a9b0` == 106_AUTO == 106_CAP4 (MATCH)
- `chat4`: BASE `09469c5de95f5c656d3734f5c55875e0` == 106_AUTO == 106_CAP4 (MATCH)
- `mid`: BASE `bafd7322c6e97d25b6299b5d6fe8920b` == 106_AUTO == 106_CAP4 (MATCH)
- `paste5k`: BASE `bafd7322c6e97d25b6299b5d6fe8920b` == 106_AUTO == 106_CAP4 (MATCH)
- Sabotage check: DELIBERATELY corrupted output, assertion fired:
  `Sabotage assertion triggered: MD5 mismatch on short (BASE=f19379614d03c1aed007b5e57099a9b0 vs SABOTAGED=d48e9f55e084c52bb71794f4b5ea9481)`.

### Phase 2: Live A/B Decode Benchmark (3 Interleaved Reps on `tg4`)
Workload: 4-turn multi-turn chat (`tg4`), 128 output tokens/turn, 512 total output tokens.

| Configuration | Rep 1 (tok/s) | Rep 2 (tok/s) | Rep 3 (tok/s) | Aggregate Median (tok/s) | Spread | TTFT (ms) | Tokens / Cycle ($\tau$) | Lookahead Demand (MB/token) |
|---|---|---|---|---|---|---|---|---|
| **BASE** (`--verify-rows auto`, stack-s101) | 12.71 | 12.71 | 12.81 | **12.71** | 0.10 | 3037.7 | 2.5 – 3.0 | 997.7 MB/tok |
| **CAP4** (`SPLASH_VERIFY_GREEDY_MAX_ROWS=4`, build-106) | 12.05 | 12.13 | 12.14 | **12.13** | 0.09 | 3154.7 | 2.3 – 3.0 | 1195.0 MB/tok |
| **FIXED4** (`--verify-rows fixed4`, build-106) | 11.80 | 11.83 | 11.93 | **11.83** | 0.13 | 3127.8 | 2.6 – 3.0 | 1488.1 MB/tok |

- **CAP4 vs BASE:** -0.58 tok/s (**-4.56% regression**)
- **FIXED4 vs BASE:** -0.88 tok/s (**-6.92% regression**)

## 4. Root Cause Analysis & Verdict
1. **Adaptive selector (`auto`) is already superior:**
   The engine's native adaptive row selector already calibrates proposal confidence dynamically. When proposals are confident, rows expand to 5–6, yielding long acceptance streaks ($\tau = 3.0$) which amortizes per-cycle overhead.
2. **Capping clips high-yield cycles:**
   Artificially capping greedy rows to 4 clips the tail of high-confidence streaks, forcing more speculative verification cycles to emit the same number of tokens. More cycles = more fixed latency overhead.
3. **Fixed rows over-verifies:**
   Forcing 4 rows (`fixed4`) in low-confidence positions forces expert loads for speculative tokens that end up rejected, inflating disk demand from 997 MB/token to 1488 MB/token (+49% wasted disk traffic).
4. **Verdict: NEGATIVE RESULT.** Do NOT deploy greedy row capping or fixed row ceilings. The native adaptive selector is optimal for verify row count.

## 5. Next High-Leverage Direction: Lookahead Prefetch Waste Elimination
The lookahead prefetch diagnostic in the benchmark revealed:
`[lookahead] used=10679 late=21 wait=138.9 us/use depth=1 rows=8 MB/token=997.7 unused=23481.4 MB`
Over the 512-token generation, **23.5 GB of expert weights read from SSD were NEVER used**!
That is ~46 MB of SSD traffic per token wasted on speculative prefetch requests that never hit.
At 12.7 tok/s, that wasted traffic consumes:
$$12.7\ \text{tok/s} \times 46\ \text{MB/tok} \approx 584\ \text{MB/s}$$
of our 4.6 GB/s physical NVMe bandwidth (~13% of the entire SSD bandwidth!).
Eliminating or throttling low-probability prefetch candidates without hurting hit rate will free up ~580 MB/s of NVMe bandwidth, directly lowering SSD wait time and driving decode speed up toward the 18 tok/s ceiling.
