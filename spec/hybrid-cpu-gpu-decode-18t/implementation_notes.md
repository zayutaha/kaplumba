# Implementation notes: hybrid CPU+GPU decode to 18 tok/s

## 2026-10-19 — Specification only

- User confirmed every clarification default: hybrid CPU+GPU output-row
  partitioning is authorized as a research axis; pure Rust plus raw Metal;
  absolute bit exactness; unchanged 3.0/6.0-bpw checkpoint; no lookup table,
  pattern/prefetch work, format change, or second checkpoint; M4 Pro-specific
  optimization with GPU-only fallback.
- Primary acceptance: exactly 512 starting KV positions, 256 generated tokens,
  temperature 1.0, top-k 64, top-p 0.95, seed 42, median >=18.00 tok/s over at
  least five interleaved A/B pairs. Long acceptance: exactly 16,384 starting KV
  positions and median >=15.50 tok/s. Greedy is byte-identical and may regress
  by no more than 1% in median throughput.
- CPU budget: at most nine performance workers, leaving one performance core
  and all efficiency cores unclaimed. Higher generation-time package power is
  acceptable only if the 1,024-token soak does not thermally collapse.
- Pre-integration gates: CPU share completes with >=20% deadline margin;
  60-boundary synchronization costs <3.0 ms median/<5.0 ms p95; concurrent
  projection gain >=12% and >=3x A/A noise; conservative mission ledger saves
  >=6.5 ms and predicts <=54.0 ms/token.
- Current relevant implementation facts: weights use shared Metal arena buffers
  (`crates/engine/src/weights.rs:89-245`) or mmap-backed `StorageModeShared |
  HazardTrackingModeUntracked` views (`weights.rs:1827-1861`); production SK2
  raw dispatch is in `crates/kernels/src/linear.rs:2582-2635`; active 3-bpw
  state/decode helpers are in `crates/kernels/src/linear_repacked.metal:58-129`.
- A read-only Copilot critique agreed the idea is physically plausible only in
  a narrow window. Its strongest falsifiers were shared-bandwidth contention,
  CPU completion becoming the critical path, and 60 handoffs consuming the
  entire 6-7 ms target saving. Those concerns became R5-R8 and T4-T7.
- No implementation, test code, model load, GPU run, or performance claim was
  made while drafting this specification. Existing unrelated untracked files
  were left untouched.
