# Implementation notes

## D0 — Specification only, 2026-10-20

- User confirmed scratch + KV optimization, bit-for-bit equivalence, specification files only. No engine code, checkpoint, test, or model execution is part of D0.
- Approximately 1 GiB is a research target. The source-derived illustrative sum is 966.1953125 MiB of allocations, not measured footprint. Packed weights remain unchanged.
- `crates/engine/src/model.rs:3795`: main, B, and C accumulators all use `max(max_tokens * inter, vocab)` f32 elements. `:1750`, `:1814`, `:2775` consume B/C in decode branches. `:3894` accounting omits B/C. A 1 MiB replacement bound is unproven; inspect every consumer's split count first.
- `model.rs:6086`: `ensure_scratch` retains grown buffers when subsequent calls request fewer rows. Shrinking after prefill could save retained allocation but penalize the next user turn; not automatically acceptable.
- `gpu_cache.rs:524`: sliding capacity needed is `min(position, window) + tokens`. `model.rs:5527` checks growth before the chunk, drains queued work, then grows caches. This ordering protects host migration from in-flight writes.
- `gpu_cache.rs:541`: full-cache growth factor is 5/4, already optimized from doubling. Avoid re-proposing that existing change. Source comments contain historical numbers; actual allocation/queue traces must establish the new baseline.
- `model.rs:6219`: reset drains the queue and returns full/sliding caches to initial capacities. Existing reset work is not a new saving; validate integration and investigate scratch separately.
- `admission.rs:338`: current code simulates actual per-layer growth order. Older implementation notes calling the transition estimate purely conservative are stale; read current code before claiming a new fix.
- `spec/4bpw-coherence-memory-pressure/tasks.md`: required-hot residency, coherence, full-model lifecycle, and physical acceptance retain open work. This spec does not declare them complete or relax their requirements.
- The working tree has unrelated modified engine tests/examples and server files plus untracked scratch/evidence/UI files. D0 stages only this new folder. Future implementation must freeze the relevant diff or establish an isolated baseline; a commit hash alone may not describe the running binary.
- Prior conversation's 17 GiB weights-plus-cache figure was an idealized subtotal, not total resident memory and not a promise this spec can achieve physical acceptance.

## Validation protocol for future implementers

- Run `scripts/gpuq status` before every model load; launch through `scripts/gpuq try -- <command>`. Exit 75 is scheduling, not failure. Use a distinct `CARGO_TARGET_DIR` in a worktree.
- Capture `/usr/bin/time -l`, `top -l 1 -n 0`, `sysctl -n vm.swapusage`, `memory_pressure`, queue/allocation census, and relevant engine metrics. Do not infer physical footprint from `peak_resident_pages_bytes`.
- Preserve exact commands, source/diff identity, checkpoint identity, flags, token counts, seeds, and raw samples in task evidence. Use token-ID fixtures for exact boundaries and leave room for generation below the context limit.
- No tests were run and no coverage claims are made by this specification. Each future coverage claim requires sabotage, an observed diagnostic failure, restoration, and a recorded rerun.
- Before any attention/append kernel edit, inspect present reference implementations and append path:line citations and design implications here. No kernel was written during D0.
