# plan

Current kernel: threadgroup (x, job, z), 256 threads; thread t → (row n, group g) with consecutive threads on
consecutive rows of a QUANT_TILE_ROWS tile for one g (coalesced stores, strided reads: each thread reads ~14 B of a
different row ⇒ poor read coalescing). Per-thread work in gguf_repack_group: per-format extraction + quant_slot
permutation + bit packing.

Candidate designs (worker measures, picks the fastest that is bitwise identical):
A. Threadgroup staging: the threadgroup cooperatively copies the native bytes of its (QUANT_TILE_ROWS rows x k groups)
   tile into threadgroup memory with coalesced 16-byte loads, barrier, then each thread runs the same per-group repack
   reading threadgroup memory (template/overload gguf_repack_group on the source address space), stores unchanged.
B. More work per thread (e.g. a whole 256-element block = 8 groups per thread) to amortize address math and reuse the
   block header/scale loads, keeping stores coalesced across threads.
C. Format fast path for IQ3_S (the model's dominant expert format): vectorized loads (uint4) of qs/signs, precomputed
   sign permutation (quant_slot) via bit tricks instead of the 32-iteration loop.
Combining A+C is likely best. Grid sizing: keep MoE::expertLoadGroups or add expertLoadGroupsFast; the host writes the
indirect grid in ExpertStore (search `impl.grid`, `loadGroups`), so any change to the x-dimension must be mirrored
where the indirect grid is filled.

Touchpoints: runtime/metal/kernels/shared/gguf_repack.metal, runtime/metal/abi/MoE.h, runtime/ops/MoE.{hpp,cpp}
(dispatch + switch), runtime/model/ExpertStore.cpp only if the indirect grid x changes, new test
dev/tests/engine/moe_expert_load_fast_test.mm + its Makefile/native.mk target, microbenchmark (a test binary mode or
dev/benchmarks).

Risks: the indirect grid is written by the host per step — a mismatch silently skips rows (R2's sentinel catches it).
Requirement map: R1 → T1/T3; R2 → T2; R3 → T4; R4 → T5; R5 → T6.
