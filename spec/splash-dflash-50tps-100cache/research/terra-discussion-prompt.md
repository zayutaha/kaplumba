# Collaborative Discussion with Terra: Achieving Sustained 50 tok/s on Pure Chat

Terra, we need to collaborate directly to take Splash with DFlash on Apple Silicon M4 Pro (20 GPU cores, 24 GiB RAM, 273 GB/s) from the current 14.2 tok/s to sustained >= 50 tok/s on pure conversational chat across short and 1k+ token contexts.

## 1. Current Verified Baseline & Empirical Receipts (M4 Pro Live)
- Target model: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS` (48 layers, 24,576 experts).
- Speculator: `incoai/Qwen3.8-Flash-Next-DFlash2`.
- Active working tree: `/private/tmp/splash-t10a-slot-trace`.
- We applied the following fixes:
  1. `fcntl(fd, F_RDAHEAD, 0)` in `runtime/model/WeightSource.cpp` to prevent APFS speculative readahead contention.
  2. Replaced the 0.45 µs spin loop in `prepareCandidatePrefetch` with a 4.0 ms bounded deadline wait (`prefetchDeadline`).
  3. Receipt: `predictor_late` events plummeted from **57,252 to 5** across 787,526 evaluations (99.999% on-time prefetch), with 23.8 GB useful prefetch bytes and only 7.7 MB unused.
  4. Discovered the NVMe saturation cliff: `SPLASH_EXPERT_READ_AHEAD="bounded:64"` caused 4.37 GB/token NVMe flooding (3.95 tok/s), whereas `bounded:4` dropped I/O to 70–100 MB/token and restored throughput to 11.2–14.2 tok/s.
  5. Suppressed thinking monologues via `chat_template_kwargs: {"enable_thinking": false}` and `thinking_token_budget: 0`.
  6. Verified single-turn 1,534-token generation with 0.00 MB host swap growth and 15.0 GiB peak physical footprint (well under the 18.0 GiB process guard).
  7. Current throughput: 14.2 tok/s with 2.1 accepted tokens/cycle (47.6 ms per token, ~148 ms per speculative cycle).

## 2. The Arithmetic for Sustained >= 50 tok/s
- Acceptance rate on conversational chat: ~54.4% ($\tau \approx 2.18$ emitted tokens per cycle with $K=7$).
- Target: $\ge 50$ tok/s $\implies$ complete cycle time $T_{\text{cycle}} \le \frac{2.18}{50} = 43.6\text{ ms}$.
- Currently $T_{\text{cycle}} \approx 148\text{ ms}$.
- Decomposition across 48 layers:
  - GPU compute per layer (dense attention + MoE GEMM): $\approx 1.0 - 1.2\text{ ms} \implies 48 \times 1.1\text{ ms} \approx 53\text{ ms}$.
  - The remaining $\approx 95\text{ ms}$ ($2.0\text{ ms}$ per layer) is pure SSD I/O wait and sequential staging serialization stall.
  - If we can completely hide the $2.0\text{ ms}$ SSD I/O latency behind multi-block computation lead time, cycle time drops directly to the pure GPU compute envelope ($\sim 40 - 45\text{ ms}$), achieving 48–55 tok/s!

## 3. Collaborative Agenda & Design Questions
We want your guidance, architectural review, and exact implementation design for the following four areas:

### A. Multi-Block Rolling Ahead Pipeline ($H=3$, Banks 0, 1, 2)
In your previous report, you proposed:
- Partitioning the 192 staging places (`kPlaces = 192`, 822 MB buffer):
  - `[0, 96)` for demand / immediate continuation.
  - `[96, 128)`, `[128, 160)`, `[160, 192)` for far-ahead rolling banks 0, 1, 2.
- Candidate sourcing: Option (b) — maintaining a bounded temporal recurrence history from prior cycles (which showed 50.3% overlap at delta 1, 42.7% at delta 2) to pre-seed far-ahead banks $B+2$ and $B+3$, while using the live H=1 predictor for $B+1$.
- How should the rolling ahead state machine be structured in `ExpertStore.hpp` and `ExpertStore.cpp`?
- Specifically:
  1. How do we cleanly represent the 3 `Ahead` bank descriptors (`Ahead aheads[3]`) without breaking existing callers?
  2. How do we ensure reader callbacks, GPU indirect repacks, and lease lifecycles do not conflict across banks?
  3. How should `stage()`, `startAhead()`, and `prepareCandidatePrefetch()` interact with the multi-bank partition?

### B. Arena Sizing & Cache Hit Maximization
- Host RAM is 24 GiB. Current `--expert-memory 8G` holds 5,418 slots (22% resident).
- If we increase `--expert-memory` to 10.0 GiB or 10.5 GiB:
  - Holds ~6,840–7,150 slots (~29% of all 24,576 experts).
  - Total process physical footprint rises from ~15.0 GiB to ~17.0 GiB (safely below the 18.0 GiB hard limit and leaves >6.5 GiB unused host RAM, 0 swap).
  - What is the expected impact on cache hit rate and demand miss frequency during 1k+ token chat?

### C. DFlash Verification Batch Optimization
- How does the target verification batch interact with the 48 MoE layers?
- When 8 rows are evaluated in target verification, does routing batch the expert queries across all 8 rows?
- How should `--verify-rows auto` or fixed verify rows be tuned to minimize target verification latency without degrading acceptance?

### D. Concrete Implementation Plan & Code Modifications
Please provide the complete, concrete architectural solution:
1. Exact struct/class definitions and changes needed in `runtime/model/ExpertStore.hpp`.
2. Step-by-step logic and patch points for `runtime/model/ExpertStore.cpp`.
3. Edge case and safety guarantees (lease rollback, cancellation, mode transitions, prefill drainage).

Let us discuss this thoroughly and design the exact implementation together.
