# Splash DFlash 50 tok/s with 100% Expert Cache Hit Rate

## Goal

Achieve at least **50 generated tokens per second** sustained decode throughput with **100% compute-ready expert cache hits** in normal chat generation on the Apple Silicon M4 Pro (20 GPU cores, 273 GB/s, 24 GiB unified RAM). Use `Qwen3.8-Flash-Next-DFlash2` speculative draft proposals to look ahead into future token routes across all 48 layers of `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, prefetch all upcoming missing experts from NVMe into the 8 GiB resident arena with recency protection, and execute verify-gated target decoding with zero quality loss and zero swap paging under the 18 GiB process memory ceiling.

## Non-goals / Restrictions

- **No Quality Loss:** Draft tokens must be strictly verify-gated against the target model's output distribution. Under greedy decoding (T=0.0), output token IDs must be bit-exact identical to the target model alone. Under sampled chat (T=0.7, top-p=0.8), proposals must satisfy distribution-exact speculative acceptance ($p/q$ rejection sampling). No approximate expert skipping or weight dropping.
- **Strict Memory Budget:** Total process footprint must remain strictly within the 18 GiB live memory ceiling, leaving $\ge 6$ GiB free for macOS system reserves on this 24 GiB unified memory Mac. Strictly **0 bytes swap growth**.
- **No KV Cache Quantization:** Target KV cache uses int8 as approved for Splash, with no additional lossy quantization.
- **Single-User Chat Scope:** Target is single-user chat inference only (batch size = 1 sequence, width = speculative horizon $K$).
- **No Python on the Hot Path:** Native C++ and Metal kernels inside Splash runtime handle proposal generation, NVMe I/O scheduling, expert matrix multiplication, and token verification.

## Requirements

1. **R1 — DFlash2 Drafter Integration:** Integrate `Qwen3.8-Flash-Next-DFlash2` (`model.safetensors`, 523 MB weights) as the speculative proposal generator for `Qwen3.8-Flash-Next:IQ2_XS`, producing $K \ge 3$ candidate token proposals per round.
2. **R2 — Lookahead Expert Demand Extraction:** For every drafted candidate sequence $(t_1, t_2, \dots, t_K)$, evaluate the router ahead of time across all 48 layers to identify the exact set of demanded experts before target dispatch.
3. **R3 — Asynchronous NVMe Lookahead Prefetch:** Enqueue and read all missing candidate experts from NVMe into the 8 GiB expert cache arena in parallel with draft evaluation and earlier target layers, ensuring 100% compute-ready hits when target layers execute.
4. **R4 — Recency Protection & Eviction Safety:** Apply candidate recency protection so that incoming prefetch streams never evict resident experts required by the current round or immediate successor steps.
5. **R5 — Exact Verification Engine:** Implement verify-gated target scoring matching greedy argmax or speculative distribution-exact acceptance. When a proposal is accepted, advance state with zero recomputation; when rejected, truncate and emit the target corrective token.
6. **R6 — Sustained 50 tok/s Performance Floor:** Deliver $\ge 50.0$ tokens/second sustained decode speed across full 128-token generation windows in normal chat, corresponding to an average wall time $\le 20.0$ ms per emitted token.
7. **R7 — 100% Cache Acceptance:** Achieve 100.0% compute-ready expert cache hits across verified decode steps in steady state (zero blocking NVMe reads on the target critical path).
8. **R8 — Interactive CLI & WebUI Integration:** Wire the pipeline directly into `./bin/chat`, `bin/expert-cache live`, and the browser WebUI, reporting live token generation speed and hit rate telemetry.

## Acceptance Criteria

- **AC1 (Cache Hit Rate):** $\ge 99.8\%$ (targeting 100.0%) compute-ready expert cache hits across all verified decode steps in short (50-token) and long (1,000+ token) chat generation runs.
- **AC2 (Decode Speed):** Sustained decode-only generation throughput $\ge 50.0$ tokens/second (tokens emitted / decode wall time) measured over full 1,000+ token conversations on the M4 Pro.
- **AC3 (Output Exactness):** Zero divergent tokens relative to pure target greedy generation under identical seed and prompt (`enable_thinking: false`, `thinking_token_budget: 0`).
- **AC4 (Memory Guard):** Peak OS `phys_footprint` $\le 17.5$ GiB under `/usr/bin/footprint` (within 18.0 GiB ceiling) and `sysctl vm.swapusage` confirms 0.0 MB swap growth.
- **AC5 (Interactive Chat Usability):** Interactive chat via `./bin/chat` streams at $\ge 50$ tok/s sustained over 1k+ tokens with live telemetry.

## Open Questions

None. User explicitly confirmed:
1. Target metric: decode-only generation throughput (tokens emitted / generation duration, excluding TTFT/prompt processing).
2. Acceptance workload: greedy conversational chat (`temperature: 0.0`, `enable_thinking: false`, `thinking_token_budget: 0`) across short and 1k+ token contexts.
3. Verification rows: numeric `--verify-rows <1..8|auto|all>` CLI switch approved for tuning.
4. Memory & staging: 3-bank rolling ahead staging partition with 10 GiB expert memory.
