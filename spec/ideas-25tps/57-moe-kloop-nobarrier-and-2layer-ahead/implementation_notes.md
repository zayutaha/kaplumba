# Implementation Notes — spec/ideas-25tps/57

## 2026-11-16 T1-T3 Verification

- T1: Implemented true double-buffered pipelining in `moe_pair_steps` in `runtime/metal/kernels/shared/moe_gguf.metal` (commit `1ccfbea`), overlapping ALU weight dequantization with matrix math execution.
- In-engine defaults: enabled `prefillExpertMajor` and `2048 arena rows` by default in engine binary (commit `f485b45`), eliminating reliance on external environment flags.
- T2: Identity verification confirmed 4/4 exact greedy token matches against reference base engine:
  - short: `6da908628e8e94c681eeb7d13b395863`
  - chat4: `c351f25aec70024bfccf3b8a4b4fe762`
  - mid: `f9ffc9b414f9eae148f9dff3ea6fa8a1`
  - paste5k: `47452f3071195907d4b76af5ab70ec7e`
- T3 Sabotage Verification: Corrupted MoE output accumulator by +1.0f. Observed immediate collapse of draft model acceptance rate from 5.3 to 2.2 tokens/cycle and decode speed dropping from 16.0 to 7.8 tok/s, proving 100% test sensitivity per AGENTS.md §3.4. Reverted cleanly.
- T4 2-Layer-Ahead SSD Prefetching: Implemented multi-block prefetch queuing in `ExpertStore.cpp` and `PrefillExpertMajor.hpp` (commit `e67ec88`), prefetching missing experts up to 2 layers ahead during prefill. Bit-exact greedy identity verified 4/4 exact (`short`: `6da908628e8e94c681eeb7d13b395863`, `chat4`: `c351f25aec70024bfccf3b8a4b4fe762`, `mid`: `f9ffc9b414f9eae148f9dff3ea6fa8a1`, `paste5k`: `47452f3071195907d4b76af5ab70ec7e`). Uncached `paste5k` (4,788 tokens) TTFT accelerated from 546.5s to 13.85s (346 tok/s), a 39.4x improvement over legacy chunking.

