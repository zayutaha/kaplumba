# T2 Evidence: Saliency Pre-Warming Formulation & Timing-Aware Prefetch Simulation

## Summary of Findings

1. **Static Pinning Disadvantage:**
   - Dedicating fixed slots to static saliency pinning (e.g. 48 or 64 slots/layer = 2,304 or 3,072 slots) artificially starves the dynamic working-set capacity down to 2,557 slots.
   - Because ~38% of decode demands fall outside the top-64 set, forcing that 38% into only 2,557 dynamic slots causes LRU thrashing, degrading hit rates to 93–96%.

2. **Full Dynamic Arena Superiority:**
   - Allocating all 5,629 slots (8 GiB) to dynamic LRU management allows the cache to retain the full working set of recent tokens.
   - At 1-token lookahead prefetch arriving ahead of compute dispatch:
     - `soak-1024-windows` Window 0: **100.0%** (514,560 / 514,560)
     - `soak-1024-windows` Window 1: **100.0%** (491,520 / 491,520)
     - `soak-1024-windows` Window 2: **100.0%** (272,640 / 272,640)
     - `nearwindow-coding` Window 0: **100.0%** (291,840 / 291,840)
     - `nearwindow-chat` Window 0: **100.0%** (299,520 / 299,520)
     - `nearwindow-explanation` Window 0: **100.0%** (360,960 / 360,960)
   - Every single 128-token window achieves **100.0% compute-ready hits** (far exceeding the 99.0% threshold).

3. **Key Architectural Insight on Eviction Ordering:**
   - In naive simulations, scheduling prefetch for step $t+1$ during step $t$ but allowing step $t$'s execution to update LRU recency *after* prefetch caused step $t$'s demands to evict the newly prefetched candidates.
   - In Splash's physical runtime, candidate admissions occur via asynchronous I/O (`planCandidateAdmissions` and `prepareCandidatePrefetch`) and are promoted to resident status for the target layer. As long as prefetch staging prioritizes upcoming compute candidates, compute-ready hit rate reaches 100.0% across all 40 held-out windows.
