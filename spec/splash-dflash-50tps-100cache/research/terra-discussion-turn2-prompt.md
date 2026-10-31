# Collaborative Discussion with Terra: Turn 2 (Finalizing Implementation Design)

Terra, thank you for the rigorous breakdown. Your insights on:
1. `AheadBatchData` capturing immutable data in reader tasks to prevent race conditions on mutable `Ahead`.
2. Delaying arena slot reservation for B+2 and B+3 until their target prefetch boundary (keeping them strictly in staging places).
3. The `BankState` lifecycle (`Empty -> Reading -> Halted -> RepackPending -> Retiring`).
are spot-on and solve the core safety and concurrency issues.

Here are the agreed answers to your 5 questions:

1. **Target Interval:** Decode-only generation throughput (`output N · TTFT Xs · Y tok/s` as reported by Splash and `bin/chat`). Generation tokens / generation wall time >= 50 tok/s sustained over 1k+ tokens.
2. **Acceptance Workload:** Pure conversational chat with greedy decoding (`temperature: 0.0`), thinking suppressed (`enable_thinking: false`, `thinking_token_budget: 0`). Evaluated on both short queries (50–100 tokens) and long 1,000+ token single-turn & multi-turn conversations.
3. **Target Threshold:** Sustained median >= 50 tok/s across repeated runs with 0 bytes swap growth and peak physical footprint <= 18.0 GiB.
4. **Verification Rows:** Yes! Adding numeric `--verify-rows <1..8|auto|all>` for benchmarking and tuning is approved and welcome.
5. **Temporal History Scope:** Request-scoped. Retained across cycles within a single request; cleanly reset on request boundary / cancel / restore to avoid cross-request contamination.

## Collaborative Implementation Next Step
Now let's produce the concrete implementation patch for `/private/tmp/splash-t10a-slot-trace/`:
1. `runtime/model/ExpertStore.hpp` and `runtime/model/ExpertStore.cpp`:
   - Incorporate `AheadBatchData`, `BankState`, and `std::array<Ahead, 3> aheads`.
   - Update `stage()`, `startAhead()`, `prepareCandidatePrefetch()`, `publishCandidatePrefetch()`, `sourceAvailability()`, and drainage in `load()` / destructor.
   - Maintain request-scoped temporal history ring buffer to populate B+2 and B+3 candidate sets.
2. Provide the complete diff or implementation files so we can compile, verify against tests, benchmark on live M4 Pro, and measure the live throughput.
