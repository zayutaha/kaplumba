# Implementation Notes

## Current checkout after decode rollback

- User-requested rollback committed as `27b435d` (`revert decode boosts; keep prefill work`). The affected engine and kernel source paths now match the parent of `64390d0`, before `d644fb9`, `cab7435`, and `fc45f9e` introduced decode optimizations.
- This removes the 65,536-token active-vocabulary cutoff, its stride plumbing, indexed quad-shuffle word sharing, and deferred command-buffer batching. Decode once again projects/considers the full loaded vocabulary. `spec/decode-five-paths/` was left untouched as requested.
- The user's repeated `hi` transcript was produced before the corrected/reverted release binary was run. No post-rollback full-model chat comparison has been performed; repetition is not yet verified fixed end to end.
- Post-rollback validation: `cargo test -p kaplumba-engine --lib` passed 148 tests (2 ignored); `cargo test -p kaplumba-engine --test fused_bit_exact` passed 4; `cargo test -p kaplumba-engine --test argmax_engine_parity` passed 3; `cargo build --release -p kaplumba-cli` succeeded. No model was loaded for these checks.
- The separate prefill worktree edits were not staged or changed by the rollback.

## T1 — Active-path audit

- Status: source audit complete; full-vocabulary code change and deterministic tests are implemented. Model-level A/B remains unrun because the GPU status reported only 0.8 GiB top-unused memory, below the repository's ~14 GiB model-load threshold.
- User-provided baseline reproduction: `./target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked`, interactive prompt `hi`, output began `Hi there to you too hello hello to you too hello hello to you hello hello hello hello`, then repeated `today` many times until Ctrl-C. No token IDs were captured. The invocation supplied no sampling flags; source defaults are temperature 1.0, top-k 64, top-p 0.95, with no seed supplied. The interactive generation was manually interrupted, so no fixed token count was recorded. Process environment (including vocabulary override variables) was not captured.
- Confirmed in this checkout: commit `fc45f9e` added active-vocabulary candidate gating. `crates/engine/src/model.rs:789-798` defaults to 65,536 candidates out of a 262,144-token vocabulary unless `KAPLUMBA_FULL_VOCAB` is set; `KAPLUMBA_ACTIVE_VOCAB` can also explicitly set a smaller width.
- Confirmed call flow in `crates/engine/src/model.rs:5717-5827`: when a next token is staged (`out.is_some()`), `active_vocab` bounds LM-head projection and is then passed to softcap, sample candidate construction/draw, and argmax. The non-staged path uses full `vocab`. Thus the first generated token can be selected from a smaller domain than prompt/prefill logits.
- Tokenizer inspection in the preceding audit found ordinary tokens above the cutoff, including `▁hallway` (65537), `▁shader` (65542), `assist` (70940), and `anything` (112318). This establishes that the omitted range contains normal text tokens, not only unused IDs.
- Existing `crates/engine/tests/active_vocab_bit_exact.rs` reportedly validates a prefix against full projection but does not prove generation parity or detect a high-ID winner being excluded. The spec requires a test on the production candidate-selection path and a sabotage check before making coverage claims.
- This source path is a confirmed candidate-domain correctness defect, and the user supplied a baseline repetition transcript from the affected release binary. The exact causal link still needs a rebuilt-default vs full-vocabulary-control run; `KAPLUMBA_FULL_VOCAB=1` is the comparison control.
- Other decode changes must be isolated; do not attribute all behavior after `fc45f9e` to vocabulary gating without controlled comparisons.
- Quality acceptance is intentionally strict: raw FP32/FP16 logits must match bit-for-bit, and greedy plus fixed-seed sampled token IDs must match the full-vocabulary reference. Distributional similarity is not an acceptable substitute in this scope.

Commit: `59d9a43` (`spec/decode-repetition-regression: T1 audit vocab gating`).

## T2 — Restore the full-vocabulary default

- Changed `active_decode_vocab` in `crates/engine/src/model.rs` to use the full loaded vocabulary unless `KAPLUMBA_ACTIVE_VOCAB` explicitly supplies a valid diagnostic width. `KAPLUMBA_FULL_VOCAB` remains a force-full compatibility switch.
- Removed the unsafe source comment claiming the first 65,536 IDs contain all common English/control tokens; documented that reducing the domain can alter output quality.
- Added pure tests for the full-vocabulary default, explicit aligned reduction, malformed/out-of-range reduction, and vocabularies smaller than the override.
- Validation: `cargo test -p kaplumba-engine --lib active_decode_vocab_tests` passed 3/3. Build emitted existing warnings in kernels and engine modules; no new warning was attributed to this change.
- No model run or chat output comparison has been performed by this agent. The default width now follows the same code path as the existing `KAPLUMBA_FULL_VOCAB=1` mode; direct chat confirmation is pending.
- Commit: `8f92ebc` (`spec/decode-repetition-regression: T2 restore full vocab`).

## T3 — Candidate coverage regression check

- Added `default_candidate_domain_can_select_winner_above_legacy_cutoff` in `crates/engine/src/model.rs`. It exercises the production width-selection helper with a synthetic row whose maximum is token 65,536 and whose next-best value is token 65,535.
- Fail-first sabotage: changed the fallback width back to `65_536.min(vocab)`. The test failed as intended: `default decode candidate width 65536 excludes token 65536`. Restored the full-vocabulary fallback.
- Corrected validation: `cargo test -p kaplumba-engine --lib active_decode_vocab_tests` passed 4/4.
- Existing Metal candidate-selection check: `cargo test -p kaplumba-engine --test argmax_engine_parity` passed 3/3, including winners at 65,536, 131,072, and 262,143.
- Strengthened `crates/engine/tests/active_vocab_bit_exact.rs` to compare raw FP32 projection bit patterns as well as final FP16 values. `cargo test -p kaplumba-engine --test active_vocab_bit_exact` passed 1/1 with both comparisons.
- Full engine unit suite: `cargo test -p kaplumba-engine --lib` passed 152, 2 ignored (`KAPLUMBA_TEST_MODEL` required).
- The user's shown `target/release/kaplumba` run preceded this agent's `cargo build --release -p kaplumba-cli` success, so the shown transcript came from the pre-change release binary. `scripts/gpuq status` afterward showed no active owner and 0.8 GiB top-unused memory. Per AGENTS.md §10, no full-model run was started below the ~14 GiB load threshold. The corrected chat output, full chat token identity, and quality impact remain unverified.
- Commit: `8a23187` (`spec/decode-repetition-regression: T3 guard vocab coverage`).

## T4 — Incident validation status

- Baseline transcript has been captured from the user and the default sampling parameters are known from `crates/cli/src/args.rs` and `crates/engine/src/sampler.rs`.
- The corrected release binary built successfully with `cargo build --release -p kaplumba-cli`.
- A rebuilt-default chat run and `KAPLUMBA_FULL_VOCAB=1` comparison were not run: current `gpuq status` reported 0.8 GiB top-unused memory and no active model owner. The engine needs about 14 GiB available for a reliable model load under AGENTS.md §10.
- No conclusion that the user's repetition is fixed or that full chat quality has been experimentally verified should be made until that controlled run is completed.

## T5 — Other decode-speed changes

- `d644fb9`'s indexed quad-shuffle word sharing remains in `linear_gemv_ishizuki_k3_fused2_2col`; it is not reverted. `cargo test -p kaplumba-engine --test fused_bit_exact` passed 5/5, including the two-column fused kernel against independent encodes.
- `cab7435`'s deferred command-buffer batching remains in `crates/kernels/src/encoder.rs`; it changes command-buffer rolling and dispatch grouping, not the projection or accumulation arithmetic. `cargo test -p kaplumba-kernels --lib deferred_decode_sized_step_fits_below_the_buffer_limit` passed 1/1.
- `3760f4a` and `43fd451` contain no product-code changes, only measurements/spec notes.
- Therefore this fix does not revert the other decode-speed work. It restores the vocabulary width from 65,536 to the full model vocabulary by default; `KAPLUMBA_ACTIVE_VOCAB` remains a deliberately approximate opt-in diagnostic override.
- These kernel/encoder tests do not replace the pending end-to-end chat comparison in T4.
- Commit: `81ae6d8` (`spec/decode-repetition-regression: T5 record retained speedups`).
