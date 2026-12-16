# Goal
Reduce total process footprint of the Inkling engine by at least 1 GiB at a 32k context, measured as phys_footprint, with no quality loss and no speed loss. Target 32k only for now.

# Restrictions
- No KV quantization. No weight quantization (changes answers).
- No new hardware. No cloud offload.
- No quality loss: greedy generated token IDs identical to baseline on every matched run; logits unchanged.
- No speed loss: TTFT, decode tok/s and prefill pp/s not worse beyond measured run-to-run spread (interleaved A/B, medians).
- Keep the prefix cache when idle (user answer: no shrink). Follow-up messages must not get slower.
- Switching to an older branch may be slower (user answer: no), so branch restores must not be on the hot path of a normal reply.
- SSD writes during chats are allowed (user answer: yes).
- Two-chat server may be turned off for this experiment (user answer: yes). Single-user is the product target anyway.
- Only one model process at a time (AGENTS.md §10). Use the engine lock; do not gate on gpuq.

# Requirements
1. R1: Matched baseline footprint at 32k, median of interleaved runs, measured with `/usr/bin/time -l` (phys_footprint), not ru_maxrss.
2. R2: Breakdown of baseline footprint into weights (file-backed vs anonymous), KV pool, arenas/scratch, Metal heaps.
3. R3: Measure the footprint effect of running one lane instead of two at 32k.
4. R4: Measure allocator slack (allocated bytes vs bytes in use) for the KV pool at 32k.
5. R5: Evaluate disk-backed older local-window pages (the existing Codex patch, spec/inkling-active-kv-lossless) against R1/R6.
6. R6: Any change kept must show ≥1 GiB lower footprint than baseline at 32k, with identical greedy tokens and no speed regression.

# Acceptance
- Interleaved A/B (A B A B ...) medians with spread: footprint, TTFT, decode tok/s, prefill pp/s.
- Greedy token IDs identical on at least 3 prompts at 32k, including a branch back to an older checkpoint.
- Every claimed saving must have been measured on the engine, not from a standalone test or from a projection.
- Negative results recorded in implementation_notes.md.

# Open questions
- Can 1 GiB at 32k be reached within the restrictions at all? Known ceilings: disk-backed local pages about 290-320 MiB at 32k; idle prefix cache is the largest KV number and is excluded by the restriction above. R2-R4 decide this.
