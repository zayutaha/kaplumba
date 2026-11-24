# Spec 106 — Greedy Verify Rows Cap & Dynamic Optimization

## 1. Goal
In speculative decoding on Qwen3.8-Flash-Next IQ3_S, late verify rows ($j \ge 5$) exhibit low conditional acceptance ($P(\text{acc} \ge 5) \approx 17\%$, $P(\text{acc} \ge 6) \approx 12\%$), yet verifying rows up to 8 incurs severe SSD bandwidth penalties (up to 2,016 MB/cycle in greedy $K=8$ mode, pulling $\sim 43$ distinct experts/block). Under sampled decode, `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` caps verified rows at `kSampledMaxRows = 4`, yielding 14.1–17.7 tok/s. Under greedy decode, `selectorMaximumRows` is unconstrained up to 8 rows, and the engine CLI currently only supports `fixed1`, `fixed2`, `fixed3`.

The goal of Spec 106 is to:
1. Extend `VerifyRows` in the engine to support `fixed4`, `fixed5`, `fixed6` in argument parsing and runtime dispatch.
2. Provide a runtime knob `SPLASH_VERIFY_GREEDY_MAX_ROWS` (default 8, configurable 1–8) to cap `selectorMaximumRows` in greedy mode, preventing SSD read spikes while preserving full speculative correctness.
3. Rigorously evaluate greedy throughput, committed tokens per cycle ($\tau$), and SSD bytes read per cycle across `auto`, `fixed4`, `fixed5`, and capped adaptive modes.

## 2. Restrictions & Non-Goals
- **Zero Quality Loss:** All outputs under greedy evaluation must be exact. Bitwise-identical MD5 checks across 4 reference scenarios (`short`, `chat4`, `mid`, `paste5k`).
- **Zero Memory Increase:** Memory footprint must stay strictly $\le 10.70$ GiB footprint / 4,540 MiB expert arena (0 MB swap growth, `assert_config.sh` PASS).
- **Single Hardware Only:** Apple M4 Pro (20 GPU cores, 273 GB/s, internal NVMe SSD @ ~4.6 GB/s physical ceiling). No new or external hardware ever (AGENTS.md §8).
- **Engine Purity:** Zero Python in engine code (pure C++ / Metal); Python permitted for offline analysis and evaluation harness only.
- **Worktree Isolation:** Changes must be built in an isolated worktree (`~/.kaplumba/dev/wt-106-greedy-rows`) with a dedicated `build-106/` directory.
- **GPU Discipline:** Model processes must execute exclusively via `gpujob.py` under kernel `flock` serialization (AGENTS.md §10).
- **Sabotage Discipline:** Every test harness must have its detection verified via deliberate code/output sabotage (AGENTS.md §3.4).

## 3. Requirements
- **R1 (Enum & Argument Parsing):**
  - Add `Fixed4`, `Fixed5`, `Fixed6` to `enum class VerifyRows` in `runtime/model/ModelFactory.hpp`.
  - Update `parseVerifyRows` in `runtime/engine/NativeArguments.cpp` to recognize `"fixed4"`, `"fixed5"`, `"fixed6"`.
  - Update `dev/tests/engine/native_arguments_test.cpp` to verify parsing and error handling.
- **R2 (Runtime Dispatch):**
  - Update `Runtime.cpp` to handle `Fixed4`, `Fixed5`, `Fixed6` in the `fixedRows` switch statement.
  - Add support for `SPLASH_VERIFY_GREEDY_MAX_ROWS=N` in `VerifyBudget` / `Runtime.cpp` to clamp `selectorMaximumRows[lane]` under greedy mode.
- **R3 (Unit Testing & Sabotage):**
  - Add unit test in `dev/tests/engine/` verifying that `fixed4` sets `selectorMaximumRows` to 4, and `fixed5` sets it to 5.
  - Sabotage test: deliberately invert or perturb the row cap in the test, verify that the unit test fails with a diagnosable message, and revert.
- **R4 (Exactness Proof):**
  - Run 4-scenario greedy identity suite (`short`, `chat4`, `mid`, `paste5k`) comparing BASE vs `fixed4` / `fixed5`.
  - Sabotage verification: deliberate hash corruption caught by assertion.
- **R5 (Live A/B Decode Benchmark):**
  - Interleaved A/B benchmark (3 reps each) on `tg4` (4 turns $\times$ 128 tokens) measuring `tok/s`, `tau` (tok/cycle), TTFT, and peak RSS.

## 4. Acceptance Criteria
- Unit tests pass 100% cleanly in `test-engine-cpu`.
- Sabotage proof documented with exact failure messages.
- 4/4 exactness verified bit-for-bit or characterized.
- Measured A/B benchmark with medians and spread reported in `evidence/` and documented in `implementation_notes.md`.
