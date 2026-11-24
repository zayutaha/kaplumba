# spec 91 — faster moe_expert_load (decode critical path)

## Goal
Cut the GPU time of `moe_expert_load` (runtime/metal/kernels/shared/gguf_repack.metal:224), which repacks streamed
expert rows from staging into arena slots after each decode block's reads land and before its routed experts run.
Op trace (spec 87 notes, out/s91op): 17% of decode GPU time, ~520 µs per block for ~13 MB ⇒ ~25 GB/s on a 273 GB/s
part. Target metric: tg/s (decode), via a shorter per-block GPU tail.

## Non-goals / restrictions
- Output bytes in the arena must be **bitwise identical** to the current kernel for every format the kernel handles
  (exactness; no quality loss). No change to the arena/plane layout (other kernels read it).
- No memory increase beyond a few KB of threadgroup memory. No new host-side buffers sized by context.
- No Python in engine code. No model runs by the worker (GPU microbenchmarks / unit tests that do not load the model
  are fine). No new hardware.
- Keep the old kernel available behind a switch until the new one is proven: `SPLASH_EXPERT_LOAD_KERNEL=old|fast`
  (default stays `old` in this spec; the coordinator flips it after end-to-end A/B).

## Requirements
R1. A new kernel (`moe_expert_load_fast` or a variant of the same) with the same buffers/params/grid contract, or a
    documented new grid computed by `MoE::expertLoadGroups`-style host code; selected by SPLASH_EXPERT_LOAD_KERNEL.
R2. Bitwise-equality test: random staging bytes (valid enough for each format's field extraction), several job counts
    (1, 2, 7, 16), random slot maps, every format in gguf_repack_group (at least IQ3_S, IQ3_XXS, Q4_K, Q5_K, Q6_K, Q8_0,
    IQ4_XS and BF16 if present), real Qwen MoE shapes (gate/up rows 768 x cols 2048; down rows 2048 x cols 768) and a
    small shape. Compare full arena buffers old vs fast. Arena pre-filled with a sentinel so unwritten bytes are caught.
R3. Sabotage proof (AGENTS.md §3): break the fast kernel deliberately (e.g. swap two output bytes for one format),
    show the test FAILS with a diagnosable message, revert; record the failure text in implementation_notes.md.
R4. Microbenchmark (no model): median GPU time old vs fast for 6 IQ3_S experts of the real shape (plus 1 and 12),
    ≥20 reps, reported in implementation_notes.md. Goal ≥2.5x faster for IQ3_S.
R5. `make` builds cleanly with -Werror; existing engine tests touching MoE/gguf (moe_slot_map_test, gguf_moe_test,
    gguf_dequant_test) still pass.

## Acceptance
R2 passes for all formats; R3 recorded; R4 shows the speedup; R5 green. Coordinator then runs end-to-end identity
(greedy 4/4) and tg4 A/B.

## Open questions
None (layout, exactness and switch default are fixed above).
