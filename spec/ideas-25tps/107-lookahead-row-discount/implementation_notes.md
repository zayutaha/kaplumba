# Spec 107 Implementation Notes — Lookahead Prefetch Row Discounting

## 1. Context & Hypotheses
- Baseline decode speed: ~12.71 tok/s median on `tg4` (multi-turn chat, 512 completion tokens).
- Measured SSD read demand: ~254 MB read from SSD per emitted token, pulling ~3.4–3.8 GB/s continuous from internal NVMe.
- Hardware limit: Internal NVMe ceiling is ~4.6 GB/s, capping throughput to ~18.1 tok/s at 254 MB/token.
- Discovered Bottleneck: In Spec 106 benchmark logs, lookahead prefetching produced:
  `[lookahead] used=10679 late=21 wait=138.9 us/use depth=1 rows=8 MB/token=997.7 unused=23481.4 MB`
  Over 512 completion tokens, **23.5 GB of expert weights read from SSD were NEVER used** (~46 MB/token wasted SSD bandwidth, pulling ~580 MB/s from flash).
- Root Cause: In `ExpertStore.cpp:rankedExperts`, every verification row contributes a flat `+100.0f` to an expert's priority score. Late-row speculative experts (Row 6, 7 with $<10\%$ probability of execution) displace early-row experts (Row 0, 1 with $>60\%$ probability of execution) in the prefetch plan. When Row 0 runs, its expert is missing from the arena, triggering synchronous demand stalls; when earlier draft tokens reject, late-row prefetched experts are discarded unused.
- Hypothesis: Replacing flat `+100.0f` with an exponential row discount factor $\gamma^r$ ($\gamma \approx 0.65$) prioritizes immediate-token experts, eliminates wasted SSD reads, converts demand stalls into cache hits, and improves decode throughput.

## 2. Progress Log
- Spec created: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`.
