# Spec 108: Reader Worker Polling & Low-Latency Wake

## 1. Goal
Cut decode cycle time by eliminating thread wakeup latency and OS context-switch jitter in the SSD reader thread pool (`SsdReaders`). In Spec 104, detailed instrumentation revealed that the SSD is idle for 80.6% of each decode cycle, and queue/thread dispatch latency alone accounts for **13.37 ms/cycle** of wasted idle time. During decode, expert reads are issued periodically (~every 7 ms) across 28 layers. When idle reader threads block on `std::condition_variable` (`wake_.wait(lock)`), waking them requires an OS kernel context switch (50–200 µs per thread). By introducing a bounded, lock-free spin-wait of up to `SPLASH_READER_SPIN_US` (default 500 µs, configurable 0..2000 µs) in `SsdReaders::readerLoop()` before falling back to sleep, reader threads will pick up new read batches in < 10 µs, recovering up to ~10–13 ms per cycle (~+5% to +8% tok/s lift) with zero memory increase and bitwise-exact outputs.

---

## 2. Non-Goals & Standing Restrictions
- **Zero Quality Loss**: Greedy outputs across all scenarios must remain 100% bitwise-identical to baseline. Rejection-sampled outputs distribution-exact.
- **Zero Memory Footprint Increase**: Maximum footprint must not exceed 10.70 GiB (`phys_footprint`). 0 extra bytes of RAM or VRAM allocated; 0 MB swap growth.
- **Single Apple M4 Pro Box Only**: 20 GPU cores, 273 GB/s unified memory, internal NVMe SSD ceiling ~4.6 GB/s. Absolutely no external hardware or offload (AGENTS.md §8).
- **Pure C++ in Runtime**: No Python in engine code.
- **Zero Idle CPU Drain**: The spin wait must be strictly bounded in duration. If no work arrives within `SPLASH_READER_SPIN_US`, threads fall back to normal `std::condition_variable` wait, ensuring zero CPU burn when the server is idle between user turns.
- **Default Backward Compatibility**: If `SPLASH_READER_SPIN_US=0` or unset, the engine behaves identically to baseline.

---

## 3. Requirements

1. **R1: Lock-Free Work Sequence Counter in `SsdReaders`**
   - Add `std::atomic<uint64_t> workSerial_{0}` to `SsdReaders`.
   - Increment `workSerial_` with `std::memory_order_release` whenever new work is scheduled, when a batch is submitted, or when an in-flight task ends.

2. **R2: Configurable Bounded Spin-Wait in `readerLoop`**
   - Parse `SPLASH_READER_SPIN_US` environment variable (default `0u` if unset, valid range `0..5000u`).
   - In `readerLoop()`, before calling `wake_.wait(lock)`, if `spinUs > 0`:
     - Unlock `mutex_`.
     - Spin for up to `spinUs` microseconds checking `workSerial_.load(std::memory_order_acquire) != currentSerial || stopping_`.
     - Use CPU pause intrinsic (`__builtin_arm_isb(15)` on ARM / `_mm_pause()` on x86) in the spin loop to avoid pipeline starvation and excessive power draw.
     - Re-acquire `lock` and re-evaluate `ready()`.
     - Fall back to `wake_.wait(lock)` only if the spin timeout elapsed without work.

3. **R3: Unit Testing & Sabotage Verification (§3.4)**
   - Add test case in `dev/tests/engine/ssd_readers_test.cpp` verifying that worker threads wake immediately when work is submitted during spin-wait.
   - Sabotage the test assertion (e.g. invert check or inject false condition), verify runner diagnostic failure, revert, and confirm clean pass.

4. **R4: Worktree Isolation & Build (§6, §10)**
   - Worktree: `~/.kaplumba/dev/wt-108-reader-spin` branched from `agent/101-lock` (`ffc3a09`).
   - Separate build directory: `build-108/`.
   - Build release binary `build-108/splash`.

5. **R5: Exactness & Live A/B Benchmark Harness**
   - Create `bench/run108.py`.
   - Phase 1: 4-scenario exact greedy identity check (`short`, `chat4`, `mid`, `paste5k`) + AGENTS.md §3.4 sabotage verification.
   - Phase 2: Interleaved A/B benchmark (3 reps each) on `tg4` comparing:
     - `BASE`: `SPLASH_READER_SPIN_US=0` (baseline stack-s101)
     - `SPIN500`: `SPLASH_READER_SPIN_US=500` (build-108)
     - `SPIN1000`: `SPLASH_READER_SPIN_US=1000` (build-108)

---

## 4. Acceptance Criteria
1. Exact Greedy Identity: 4/4 MD5 matches on `short`, `chat4`, `mid`, `paste5k`.
2. Sabotage Proof: Harness deliberately triggers and catches corrupted output.
3. Memory Footprint: Steady state footprint $\le 10.70$ GiB, 0 MB swap growth.
4. Performance: Report median `tok/s`, spread, and TTFT across all arms.
