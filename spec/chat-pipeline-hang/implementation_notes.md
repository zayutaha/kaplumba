# Handover log

## Specification baseline — 2026-10-15

- Baseline HEAD: `260c58947c4fc0a2614cb7b533ef1618d271a15a`. User requested a specification to fix the pipeline after reporting two apparent sixth-request stalls. No implementation or experiments performed while drafting this folder.
- Script A: `hi`, `HOw are you`, `cool`, `nothing`, `ok`, `What???`. Five turns completed; sixth displayed `I` with no completion statistics in the pasted transcript.
- Script B: `ok`, `how ru?`, `good`, `no`, `ok`, `hehe`. Five turns completed, with context counts 21/55/90/125/144. The final supplied line merges `You` with the user's request; do not invent a complete sixth reply. User identifies the pipeline as the affected route. No controlled pipeline-off transcript has been captured here.
- Command: `./target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked`. Default sampling from prior audit: temperature 1, top-k 64, top-p 0.95; no recorded seed. Successful turns were approximately 14.4–14.6 tok/s. These are incident observations, not benchmark acceptance data.
- `crates/engine/src/chat.rs:446` selects the first token from prefill output; `:478` streams it before allocating/encoding the subsequent decode work. `:499` starts lookahead preparation; `:537` waits on the preceding encoder. Earlier attribution to the wait alone was too narrow: allocation/encoding occurs before that wait.
- `crates/engine/src/chat.rs:544` handles EOS by discarding pending sparse input and retracting an unexecuted cache advance. The prepared encoder is dropped without committing. This is necessary for numerical correctness, but its command-object lifetime needs stress testing.
- `crates/kernels/src/encoder.rs:40` documents autoreleased factory objects and separate owned retains. `:348` creates the retained command buffer/encoder pair. `:604` stores rolled deferred buffers; `:700` abandons them; `:929` Drop only ends encoding. No explicit autorelease pool was found in the inspected CLI/chat/encoder paths. This is static evidence of a lifetime risk, not a measured leak.
- `crates/kernels/src/encoder.rs:846` documents a previously observed hang allocating new command buffers after unsubmitted buffers accumulated. `spec/decode-19tok/implementation_notes.md:172` records that prior instrument failure. It is related evidence, not proof of the current incident's cause.
- `crates/kernels/src/encoder.rs:752` waits without checking statuses; `:759` commit-and-wait does check statuses. Error propagation is an independent audit item and cannot by itself cure a blocking allocation/wait.
- Existing `crates/engine/tests/multi_turn_chat.rs` has 3-turn parity and 4/5-turn model gates. Its transcript parser compares rendered lines/counts, not complete raw IDs or intermediates; do not claim it establishes all acceptance requirements. The tests are model-dependent and ignored by default.
- Preserve unrelated prefill worktree changes and `spec/decode-five-paths/`. The former decode boost series was rolled back in `27b435d`; the current pipeline predates that series.
- The user explicitly asked to manage machine memory themselves. Drafting made no memory check, model load, process termination, or product-code edit.

## T1/T2 — Baseline failure reproduced

- Added `eos_lookahead_abandon_reproduces_queue_exhaustion` in `crates/kernels/src/encoder.rs`. The parent test launches itself as an isolated worker with an 8-second deadline; the worker uses a real Metal queue and encodes 21 deferred sentinel writes per simulated EOS lookahead, abandons without commit, and verifies a subsequent queue barrier did not execute those writes.
- Fail-first run against pre-fix `encoder.rs`: `scripts/gpuq try -- cargo test -p kaplumba-kernels --lib encoder::tests::eos_lookahead_abandon_reproduces_queue_exhaustion -- --exact --nocapture` passed as a baseline-witness test. Child timed out at `cycle=2 phase=encoder-create`, after 42 buffers were abandoned. This directly pins the block to the next queue buffer allocation and matches the sixth-request symptom more strongly than the earlier wait-only hypothesis.
- The model-free probe attributes this exact reproducible failure to dropped deferred command-buffer objects retaining queue/autorelease ownership. The user's live chat remains not directly instrumented; no token IDs or process stack were captured.
- The probe was not yet run with the fix. T3 will change the same test to require all 256 cycles to complete and retain the sentinel guarantee.

## Commands for the future implementer

Use these as starting points after implementing the isolated harness; no command below has been executed as part of this specification.

```sh
cargo test -p kaplumba-kernels --lib
cargo test -p kaplumba-engine --test multi_turn_chat
cargo build --release -p kaplumba-cli
scripts/gpuq try -- env KAPLUMBA_TOKEN_TIMING=1 ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-repacked" --chat --seed 42 --max-new-tokens 128
scripts/gpuq try -- env KAPLUMBA_NO_PIPELINE=1 ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-repacked" --chat --seed 42 --max-new-tokens 128
```

The `--seed` flag exists in `crates/cli/src/args.rs:126`. Turn timing logs currently print after encode/wait completes; add before-operation markers for stall attribution rather than assuming silence identifies a wait. `crates/cli/src/paste.rs:143` enables paste joining only for terminal stdin: a pipe preserves one physical line per turn. Use piped scripts or a tested direct ChatSession harness, with a parent deadline; a pseudo-terminal paste may merge prompts into one turn and invalidate the reproduction. Recheck this behavior against the implementation revision.
