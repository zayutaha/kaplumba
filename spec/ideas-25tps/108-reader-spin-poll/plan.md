# Spec 108 Technical Plan — Reader Worker Polling & Low-Latency Wake

## 1. Architecture & Background
The engine uses an asynchronous thread pool `SsdReaders` (typically 8 worker threads under `SPLASH_SSD_READERS=8`) to read expert weight slices from internal NVMe storage into staging buffers.

### Current Wakeup Data Flow:
```text
Host Thread:
  Router completes -> stage() decides missing slices
  startScheduled(Priority::Demand) -> acquires mutex_ -> pushes to queue -> unlocks mutex_
  wake_.notify_all() -> OS syscall pthread_cond_broadcast()
                                  |
                                  v (50 - 200 µs kernel context switch latency)
Reader Thread (readerLoop):
  blocked in pthread_cond_wait() -> OS marks thread runnable -> scheduler schedules on CPU
  acquires mutex_ -> pop task -> issues pread()
```
Across 28 layers, this 50–200 µs delay occurs on every layer transition. Spec 104 measured that queue/thread dispatch latency contributes **13.37 ms/cycle** of total idle time.

### Optimized Spin-Poll Data Flow:
```text
Host Thread:
  Router completes -> stage() decides missing slices
  startScheduled(Priority::Demand) -> acquires mutex_ -> pushes to queue
  workSerial_.fetch_add(1, release) -> unlocks mutex_
  wake_.notify_all()
                                  |
                                  v (< 2 µs lock-free memory bus check!)
Reader Thread (readerLoop):
  spinning in user space checking workSerial_ (mutex_ UNLOCKED!)
  sees workSerial_ increment -> breaks out of spin
  acquires mutex_ immediately -> pop task -> issues pread() in < 10 µs!
```

If no work arrives within `SPLASH_READER_SPIN_US` (e.g. 500 µs), the reader thread re-acquires `mutex_` and calls `wake_.wait(lock)` to sleep, preventing any idle CPU waste.

---

## 2. File Touchpoints

1. `runtime/model/SsdReaders.hpp`:
   - Add `std::atomic<uint64_t> workSerial_{0};`
   - Add inline helper `void notifyWorkSerial() noexcept { workSerial_.fetch_add(1, std::memory_order_release); }`

2. `runtime/model/SsdReaders.cpp`:
   - In `startScheduled`: call `notifyWorkSerial();`
   - In `runNow`: call `notifyWorkSerial();`
   - In `cancelScheduled`: call `notifyWorkSerial();`
   - In `executeScheduled`: call `notifyWorkSerial();` after task completes
   - In `readerLoop`:
     - Parse `SPLASH_READER_SPIN_US` (default 0).
     - If `spinUs > 0` and `!ready()`:
       - Read `currentSerial = workSerial_.load(std::memory_order_relaxed);`
       - Unlock `mutex_`.
       - Spin while `workSerial_.load(std::memory_order_acquire) == currentSerial && !stopping_`:
         - Check elapsed time against `spinUs`.
         - Execute `__builtin_arm_isb(15)` / `_mm_pause()`.
       - Re-lock `mutex_`.

3. `dev/tests/engine/ssd_readers_test.cpp`:
   - Add test case verifying rapid notification response under spin wait.
   - Sabotage check.

4. `spec/ideas-25tps/108-reader-spin-poll/bench/run108.py`:
   - Exact identity check + live A/B decode benchmark.

---

## 3. Risks & Fallbacks
- **Lock Contention**: The reader thread spins with `mutex_` **unlocked**, so it cannot block or delay the host thread or other readers trying to acquire `mutex_`.
- **CPU Overheating / Throttling**: The spin duration is strictly capped at `spinUs` (500 µs). Over 28 layers $\times 8$ threads, total spin time is $< 112$ ms per 10-second turn (< 1% CPU utilization).
- **Safety Fallback**: If `SPLASH_READER_SPIN_US=0`, the spin block is bypassed entirely, matching baseline bit-for-bit and instruction-for-instruction.
