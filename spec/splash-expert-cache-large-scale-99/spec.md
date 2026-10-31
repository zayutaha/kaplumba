# Splash Expert Cache Large-Scale 99% Acceptance Specification

## Goal

Demonstrate and guarantee at least **99.0% compute-ready expert-cache hits in every 128-token decode window** across a massive evaluation corpus spanning 50 to 500 prompts, varied generation lengths (128, 512, 1K, 2K, and up to 4K tokens), multi-turn accumulating conversations, context depths scaling up to 64K tokens, and high-entropy unexpected English domains, while maintaining bit-exact output parity and 0 bytes OS swap growth on the Apple Silicon M4 Pro host.

## Non-goals and restrictions

- **No target routing divergence:** The predictor, cache replacement policy, and prefetcher must never modify, drop, or alter the target model router's top-$K$ expert selections.
- **No output token modification:** Greedy token generation under fixed seeds must match baseline execution bit-for-bit with zero divergence.
- **Hardware memory boundary:** The active process must operate strictly within physical RAM (24 GiB unified memory); OS swap growth must remain exactly 0 bytes throughout all long multi-hour runs.
- **Single model process:** Exactly one model instance loaded at any time on the machine (enforced by the engine/splash lock; exit code 75 is busy).
- **No cheating metrics:** Only compute-ready hits (resident in GPU-accessible slots at the moment of kernel dispatch) count as hits; speculative read-aheads, nominations, or candidate fetches that complete late count as misses.
- **Language restriction:** All evaluation prompts remain in English; unexpected data must test high-entropy, structural, and out-of-distribution variations within English rather than foreign-language corpora.

## Requirements

1. **R1 (Progressive Scale Corpus):** Construct an extensible test harness supporting progressive rollout starting from Phase 1 (50 prompts), expanding to Phase 2 (100 prompts), and scaling up to Phase 3 (500 prompts).
2. **R2 (Diverse & Unexpected Domains):** Curate test workloads spanning:
   - Standard conversational chat and instructions
   - Algorithmic and software engineering coding tasks
   - Technical explanations and mathematical proofs
   - Unexpected / high-entropy English data: structured JSON/YAML/AST dumps, compiler error logs, dense system metrics, esoteric specifications, and multi-turn adversarial topic shifts.
3. **R3 (Variable Generation Depths):** Evaluate decoding depths across 128 tokens (1 window), 512 tokens (4 windows), 1,024 tokens (8 windows), 2,048 tokens (16 windows), and 4,096 tokens (32 windows).
4. **R4 (Multi-Turn Accumulating Contexts):** Support multi-turn chat sessions where conversation history accumulates sequentially across consecutive turns, probing context depths from short (<2K) through medium (4K–8K), extended (16K–32K), and up to 64K tokens using int8 KV formatting.
5. **R5 (Model & Predictor Integration):** Utilize the trained neural predictor checkpoint (`candidates-iq2xs-rank8-rw10-serving`) in combination with recency-protected prefetch and dynamic LRU replacement in the 6,209-slot arena.
6. **R6 (Persistent Durable Harness):** Implement a batch execution and recovery framework that checkpoints after every request, writes structured audit receipts (`receipts.jsonl`), records per-window hit metrics, and permits seamless resumption without re-running completed requests.
7. **R7 (Absolute Acceptance Gate):** Assert that **every single 128-token decode window** in the entire evaluated test battery achieves $\ge 99.0\%$ compute-ready hits (`compute_ready_hits / routed >= 0.990`). A single window below 99.0% constitutes an acceptance failure.

## Acceptance criteria

- All 50 prompts in Phase 1 (and subsequently expanded phases) pass with `compute_ready_hits / routed >= 0.990` in every individual 128-token window across all generation lengths (128 to 4,096 tokens) and context depths (up to 64K).
- Output token IDs match baseline execution exactly under fixed seeds.
- Zero OS swap growth observed throughout the runs (`sysctl -n vm.swapusage` shows 0 delta).
- All prompt manifests, execution scripts, receipts, and verification summaries are committed and fully reproducible.

## Open questions

- (None; all parameters, scaling phases, and acceptance gates are resolved).
