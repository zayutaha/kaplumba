# Implementation Notes

## T1 — Active-path audit

- Status: source audit complete. No product code edits, builds, tests, model runs, or GPU benchmarks performed yet.
- Reported prompt: `hi`. The repeated text, sampling settings, seed, generation limit, token IDs, and whether the full-vocabulary override was active were not provided.
- Confirmed in this checkout: commit `fc45f9e` added active-vocabulary candidate gating. `crates/engine/src/model.rs:789-798` defaults to 65,536 candidates out of a 262,144-token vocabulary unless `KAPLUMBA_FULL_VOCAB` is set; `KAPLUMBA_ACTIVE_VOCAB` can also explicitly set a smaller width.
- Confirmed call flow in `crates/engine/src/model.rs:5717-5827`: when a next token is staged (`out.is_some()`), `active_vocab` bounds LM-head projection and is then passed to softcap, sample candidate construction/draw, and argmax. The non-staged path uses full `vocab`. Thus the first generated token can be selected from a smaller domain than prompt/prefill logits.
- Tokenizer inspection in the preceding audit found ordinary tokens above the cutoff, including `▁hallway` (65537), `▁shader` (65542), `assist` (70940), and `anything` (112318). This establishes that the omitted range contains normal text tokens, not only unused IDs.
- Existing `crates/engine/tests/active_vocab_bit_exact.rs` reportedly validates a prefix against full projection but does not prove generation parity or detect a high-ID winner being excluded. The spec requires a test on the production candidate-selection path and a sabotage check before making coverage claims.
- This is a static diagnosis, not proof that the user's specific repetition was caused by the cutoff. `KAPLUMBA_FULL_VOCAB=1` is a useful diagnostic comparison but is not a permanent fix unless ordinary decode also defaults to the full vocabulary.
- Other decode changes must be isolated; do not attribute all behavior after `fc45f9e` to vocabulary gating without controlled comparisons.
- Quality acceptance is intentionally strict: raw FP32/FP16 logits must match bit-for-bit, and greedy plus fixed-seed sampled token IDs must match the full-vocabulary reference. Distributional similarity is not an acceptable substitute in this scope.

Commit: `59d9a43` (`spec/decode-repetition-regression: T1 audit vocab gating`).

## T2 — Restore the full-vocabulary default

- Changed `active_decode_vocab` in `crates/engine/src/model.rs` to use the full loaded vocabulary unless `KAPLUMBA_ACTIVE_VOCAB` explicitly supplies a valid diagnostic width. `KAPLUMBA_FULL_VOCAB` remains a force-full compatibility switch.
- Removed the unsafe source comment claiming the first 65,536 IDs contain all common English/control tokens; documented that reducing the domain can alter output quality.
- Added pure tests for the full-vocabulary default, explicit aligned reduction, malformed/out-of-range reduction, and vocabularies smaller than the override.
- Validation: `cargo test -p kaplumba-engine --lib active_decode_vocab_tests` passed 3/3. Build emitted existing warnings in kernels and engine modules; no new warning was attributed to this change.
- No model run or chat output comparison has been performed. The exact repetition incident remains unconfirmed pending reproduction details.
- Commit: pending.

## Validation record

No commands were run to build, test, load the model, or benchmark. All incident reproduction, output-parity, sabotage, and performance checks remain pending in `tasks.md`.
