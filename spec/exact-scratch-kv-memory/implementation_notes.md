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
- D0 ran no tests. T1's focused census test and fail-first result are recorded above. Every future coverage claim requires sabotage, an observed diagnostic failure, restoration, and a recorded rerun.
- Before any attention/append kernel edit, inspect present reference implementations and append path:line citations and design implications here. No kernel was written during D0.

## T1 — Complete scratch census and static baseline, 2026-10-20

- `ForwardScratch::all_buffers()` is now the single source for its 34 owned Metal buffers; `resident_bytes()` sums that array and includes `raw_b`/`raw_c`. At the existing 1024-row Gemma shape the complete allocation is 547,937,040 B, 176,160,768 B above the former census. The value matches the independent shape arithmetic in `real_forward_buffer.rs`.
- Added a small-shape Metal allocation test. It asserts each f32 accumulator's length and the full census total (165,572 B); omitting one entry must fail. Fail-first omission of `raw_b` produced Rust's concrete `expected [&Buffer; 34], found [&Buffer; 33]`; restored source and rerun passed.
- Corrected stale `real_forward_buffer` comments and `probe_thrash_faults` label that said accounting omitted `raw_b`/`raw_c`.
- Validation: `scripts/gpuq try -- cargo test -p kaplumba-engine --lib forward_scratch_accounting_tests -- --nocapture` passed, 1/1. Initial compile failed because a test-only `.sum()` result needed `sum::<u64>()`; fixed and rerun passed. Existing unrelated compiler warnings remain.
- Static baseline source: pre-change `model.rs` was at HEAD `d60880fa`; current relevant source changes are limited to this task. Installed acceptance checkpoint described in repository notes is `Gxma-4-bit-split` (nominal 4 bpw, rate-8 head; column-major production copy is a separate checkpoint). No checkpoint digest or runtime route census was collected in T1.
- `scripts/gpuq status` before work reported no holder, 0.1 GiB top-unused, and 3,249 MiB system swap. No model was loaded and no A/A timing baseline was run. Collect the runtime baseline in T11 after the host is in a safe, stable state. No physical footprint reduction is claimed by this accounting correction.
- T1 code/evidence commit: `7524c71c`; task hash is recorded in the following checklist commit.

## T2 — Bound auxiliary decode accumulators, 2026-10-20

- `ForwardScratch::new` now keeps the head/prefill accumulator `raw` at its original `max(rows * inter, vocab)` size and allocates `raw_b`/`raw_c` from checked `max(q_max, inter) * max_split_k`, where production `max_split_k=2`. This leaves normal fallback capacity (`N`) and covers split-K2 (`2N`); no fused split-K4 route consumes these auxiliary buffers. Checked byte multiplication reports configuration overflow.
- Source audit: `linear.rs` fused2/fused3 dispatchers select split-K2 and finalize each output; `linear_repacked.metal:1781,2628` write split partials at `sk * N + output`. Fused MLP split-K2 writes `sk * N_a/N_b` at `:3256-3257`; nonsplit MLP writes one output vector (`:3066-3067`). These establish the maximum 2N geometry. Existing QKV and MLP fixture tests exercise split-K2 with 2N scratch and check raw output parity/sabotage detection.
- For Gemma 4 (`q_max=16384`, `inter=21504`, 1024-row chunk), each auxiliary buffer drops from 88,080,384 B to 172,032 B. The two-buffer allocation saving is 175,816,704 B (167.6 MiB). `real_forward_buffer.rs` full scratch allocation arithmetic is now 372,120,336 B; its diagnostic budget is tightened to 449,000 B/row so one additional 84 MiB accumulator is detected.
- Tests passed: `cargo test -p kaplumba-engine --lib forward_scratch_accounting_tests -- --nocapture` (3/3); `cargo test -p kaplumba-engine --test real_forward_buffer the_scratch_budget_accepts_the_truth_and_rejects_a_new_buffer -- --exact` (1/1); QKV fused2 and fused3 SK2 bit-exact interleaving tests (1/1 each); MLP `onecol_sk2_sg2_virtual8_matches_and_detects_bad_word` (1/1). All were launched through `scripts/gpuq try --`.
- Fail-first: changing the production split bound from 2 to 1 failed `auxiliary_buffers_do_not_grow_with_prefill_rows` with `left: 20, right: 40`; restored bound and all focused accounting tests passed. A first budget attempt at 450,000 B/row did not catch the test's additional 84 MiB because that still fit; corrected to 449,000 B/row. A test fixture initially expected 40 B for `raw` although its vocabulary floor correctly gave 32 B; corrected to the shape formula and reran.
- No model-level A/B or full-checkpoint comparison was run: `gpuq status` recorded 0.1 GiB top-unused and 3,249 MiB swap. The allocation reduction is not a physical-footprint or speed claim. T11 retains full-model acceptance.
- T2 code/evidence commit: `a6338bc1`; checklist hash is recorded in the following documentation commit.

## T3 — Scratch lifetime and shape audit, 2026-10-20

- `last_hidden` is allocated by `ForwardScratch::new` as `max_tokens × hidden` BF16 but has one-row semantics: `model.rs:5899` calls `encode_copy_last_row(..., tokens, hidden)`, whose kernel (`elements.metal:489-502`) writes exactly `width` elements; `encode_lm_head` then normalizes one row (`model.rs:6026`) and GEMVs the single row. At 1024 rows this retains 10,999,296 unnecessary bytes (10.49 MiB), independent of KV and without changing any calculation. Selected for T4.
- Other large buffers have overlapping live ranges: `hidden_a/b` ping-pong across layers; Q/K/V must coexist through attention; gate/up feed the gated activation; raw accumulators serve staged linear operations and head. `embedding_rows` is the sparse file-backed embedding staging source. Do not alias these based on source order alone because all dispatches are queued asynchronously and some host staging paths drain/wait explicitly.
- `attn_pass_state` grows to a prefill-chunk-sized online-softmax pass table and is needed while its attention dispatch executes. It remains allocated during decode/idle, but releasing it after every prefill would require queue/lifetime transitions and recreate it on the next prompt, directly affecting TTFT. Defer pending total performance/memory A/B; T4 is limited to the proven one-row output.
- T3 was a source/lifetime audit only; no code or test changes. No model run. T4 must test one/two/1024-row scratch geometry and sabotage an attempted multi-row `last_hidden` assumption before committing.
- T3 documentation commit: `aa8a6968`; checklist hash is recorded in the following ledger commit.

## T4 — Right-size final head row, 2026-10-20

- `ForwardScratch::last_hidden` now allocates exactly `hidden` BF16 elements. Existing `encode_copy_last_row` writes this one row; final normalization and vocabulary GEMV consume one row. The 1024-row allocation drops by 10,999,296 B (10.49 MiB), with no arithmetic or dispatch change.
- Tests: `scripts/gpuq try -- cargo test -p kaplumba-engine --lib forward_scratch_accounting_tests -- --nocapture` passed 4/4. The suite creates 1-, 2-, and 1024-row scratch layouts and runs the actual Metal `encode_copy_last_row` with two three-element rows, asserting output `[4, 5, 6]`. `scripts/gpuq try -- cargo test -p kaplumba-engine --test real_forward_buffer the_scratch_budget_accepts_the_truth_and_rejects_a_new_buffer -- --exact` passed 1/1. Existing compiler warnings remain.
- Fail-first sabotage restored `max_tokens * hidden` for `last_hidden`; `auxiliary_buffers_do_not_grow_with_prefill_rows` failed with `left: 12, right: 6` on the 1024-row case. Restored one-row allocation and reran both focused commands successfully. A preceding `--exact` invocation used an incomplete test name and ran zero tests; it is excluded from coverage evidence.
- The updated Gemma 4 scratch arithmetic is 361,121,040 B at a 1024-row chunk. Combined T2+T4 allocation saving versus the previously complete census is 186,816,000 B (178.1 MiB; 0.187 GB). This is allocated-buffer arithmetic; full checkpoint physical footprint, speed, and bitwise end-to-end acceptance remain for T11.
- No model weights were loaded. `gpuq status` at task start reported 0.1 GiB top-unused and 3,249 MiB swap; hardware tests were limited to small scratch and kernel fixtures.
- T4 code/evidence commit: pending; record hash in the next ledger update.
