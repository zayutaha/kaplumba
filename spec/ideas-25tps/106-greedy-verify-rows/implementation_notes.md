# Spec 106 Implementation Notes — Greedy Verify Rows Cap & Dynamic Optimization

## 1. Context & Hypotheses
- Baseline decode speed: ~12.91 tok/s median on `tg4` (greedy).
- Measured SSD read demand: ~254 MB read from SSD per emitted token, pulling ~3.4 GB/s continuous from internal NVMe.
- Hardware limit: Internal NVMe ceiling is ~4.6 GB/s, capping throughput to ~18.1 tok/s at 254 MB/token.
- Hypothesis: Under greedy decode, late verify rows ($j \ge 5$) have low conditional acceptance ($P(\text{acc} \ge 5) \approx 17\%$), but reading all routed experts for rows 5–8 wastes hundreds of megabytes per cycle. Capping greedy verify rows to 4 or 5 eliminates wasted reads, reducing SSD bytes per cycle and improving decode throughput toward sampled mode levels (14–17 tok/s).

## 2. Progress Log
- Spec created: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`.
