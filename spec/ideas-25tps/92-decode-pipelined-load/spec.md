# spec 92 — pipelined decode expert load (zero-waste overlap)

## Goal
Today a decode block's load is one round (ExpertStore::Impl::roundPlaces, ExpertStore.cpp:1020): the host step waits
until EVERY missing routed expert's read has landed, then the GPU repacks (moe_expert_load, ~0.5 ms/block) and runs
the non-resident experts. Measured anatomy (spec 87 notes): per block ~2.05 ms waiting on own reads, then a ~1.3 ms
GPU-only tail. Goal: overlap the repack + expert compute of experts whose bytes have ALREADY landed with the reads of
the rest, so the tail after the last read covers only the last few experts. Only demand experts are involved: no
extra reads, no guessing. Metric: tg/s decode.

## Non-goals / restrictions
- **Bitwise-identical output** (greedy token-identical, same logits bits). If the routed-expert accumulation order
  would change when experts are split across rounds, the design must keep the final combine order identical (e.g.
  each expert writes its own output row, one combine at the end in the same order as today) — verify by reading
  the MoE kernels (runtime/ops/MoE.cpp, runtime/metal/kernels/**/moe*.metal) and state the argument in notes.
- No extra disk bytes, no speculative reads added, no memory increase (reuse existing staging places / buffers).
- Default off behind SPLASH_DECODE_PIPELINE=1; default path byte-for-byte unchanged.
- No Python in engine code; worker does not load the model (coordinator runs identity + A/B).

## Requirements
R1. With SPLASH_DECODE_PIPELINE=1, a decode block whose missing experts exceed a threshold (e.g. ≥2) issues all its
    demand reads at once, then runs ≥2 rounds: round k waits only for its own experts (prefer the ones that land
    first, or already-landed/prefetched ones first), and its repack + routed compute is enqueued on the GPU while
    later rounds' reads continue.
R2. Exactness argument written in notes with file:line of the accumulation path; any order change ⇒ redesign.
R3. Existing engine tests pass (make test targets touching ExpertStore/MoE); new unit test if the store has a test
    harness for multi-round loads (dev/tests/engine/*expert*), including the "last round staged" logic_error path
    (ExpertStore.cpp ~3574) and abandon/failure paths.
R4. Default (unset) path: no behavior change (diff review + tests).
R5. Clean -Werror build.

## Acceptance
Coordinator: greedy identity 4/4 vs current chat config (sabotage-checked harness s91id), tg4 A/B interleaved.

## Open questions
Exactness of split accumulation — to be answered by R2 before coding the GPU side.
