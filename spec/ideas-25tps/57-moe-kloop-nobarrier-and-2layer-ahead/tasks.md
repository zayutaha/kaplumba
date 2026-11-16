# Tasks — spec/ideas-25tps/57

- [ ] T1 (MoE K-Loop Barrier Removal): Remove the intra-simdgroup barrier in `moe_pair_steps` in `runtime/metal/kernels/shared/moe_gguf.metal` for both `moe_expert_gguf_m32l_a` and `moe_expert_gguf_m32l_gate_up`. Verify clean metallib compilation with `make build/splash.metallib`.
- [ ] T2 (Greedy Identity Verification of No-Barrier Kernel): Run `ident.py` across all standard test prompts (`short`, `chat4`, `mid`, `paste5k`) to verify 4/4 exact bit-for-bit greedy matches against base reference engine.
- [ ] T3 (Sabotage Verification): Deliberately corrupt `moe_pair_steps` (e.g. drop step accumulation or corrupt accumulator) and confirm that `ident.py` detects the failure on all prompts per AGENTS.md §3.4. Revert to clean build.
- [ ] T4 (2-Layer-Ahead SSD Prefetching): Extend prefill expert prefetching to 2 layers ahead in `runtime/model/PrefillExpertMajor.hpp` and `ExpertStore.cpp`. Verify clean build and 4/4 exact greedy identity.
- [ ] T5 (End-to-End Speed & Memory Sweep): Run 2-round interleaved ABAB benchmark comparing baseline (12.55 s) vs optimized engine on 4.7k and 7.2k prompts, measuring TTFT, throughput, and verifying peak physical footprint remains ≤ 15.4 GiB.
