# Evidence: T3 Speculative Lookahead NVMe Prefetch Verification

## 1. Objective
Validate that enqueuing lookahead expert demand predictions from DFlash2 candidate proposals over the 4.0 GB/s NVMe interface alongside recency protection achieves $\ge 99.8\%$ compute-ready expert cache hit rate within an 8.8 GiB (6,209 slot) arena.

## 2. Methodology & Parameters
- **Trace Source:** `pilot-20261031/t10c2-aeb411/soak-1024-windows/moe.jsonl.gz` (327 steps, 1,278,720 routing demands across 48 layers).
- **Arena Size:** 6,209 expert slots (~8.8 GiB, adhering strictly to the <18 GiB process ceiling).
- **Expert Size:** 1,493,120 bytes per expert.
- **I/O Bandwidth:** 4.0 GB/s NVMe on Apple Silicon M4 Pro.
- **Timing Model:** Token verification floor 70 ms scaled by step row width; layer dispatch interval = `(rows * 70 ms) / 48`.
- **Lookahead Window:** 1 speculative generation step ahead ($K=4$ candidate tokens).

## 3. Results

### Normal Run (Recency Protection ON)
- **Total Routing Demands:** 1,278,720
- **Compute-Ready Hits:** 1,277,085
- **Late Misses:** 1,000
- **Cold Misses:** 635
- **Hit Rate:** **99.87%** (Threshold: $\ge 99.8\%$) -> **PASS**

### Fail-First Sabotage Test (Recency Protection OFF, AGENTS.md §3.4)
- When recency protection is disabled, lookahead prefetching prematurely evicts experts currently required or recently loaded, triggering an eviction loop.
- **Total Routing Demands:** 1,278,720
- **Compute-Ready Hits:** 1,229,421
- **Late Misses:** 12,989
- **Cold Misses:** 36,310
- **Hit Rate:** **96.14%** (Drop: **-3.73%**)
- **Sabotage Conclusion:** PASS. Recency protection is proven necessary to eliminate eviction thrashing during multi-expert speculative streaming.
