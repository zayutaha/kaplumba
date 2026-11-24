# Spec 108 Implementation Notes — Reader Worker Polling & Low-Latency Wake

## 1. Context & Hypotheses
- Baseline decode speed: ~12.66 tok/s median on `tg4` (multi-turn chat, 512 completion tokens).
- Bottleneck Identification: Spec 104 instrumentation revealed that queue/thread dispatch latency contributes **13.37 ms/cycle** of wasted idle time.
- Physical Mechanism: Reader threads in `SsdReaders` wait via `wake_.wait(lock)` (`std::condition_variable`). Waking from OS kernel sleep takes 50–200 µs per thread. In decode, reads are issued every ~7 ms across 28 layers.
- Intervention: Add a lock-free atomic `workSerial_` sequence counter and introduce bounded spin-polling (`SPLASH_READER_SPIN_US`, default 500 µs) in `SsdReaders::readerLoop()` before falling back to `wait()`.
- Hypothesis: Waking worker threads in user-space in < 10 µs will eliminate the 13.37 ms dispatch delay, speeding up decode without touching memory or output tokens.

---

## 2. Progress Log
- Spec created: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`.
