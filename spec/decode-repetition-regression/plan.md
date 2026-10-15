# Technical Plan: Decode Repetition Regression

## Architecture and data flow

The suspected path starts in `active_decode_vocab` in `crates/engine/src/model.rs`. Its selected vocabulary width flows into the decode projection and then bounds post-projection softcap, sampling, and greedy argmax. If the default width is 65,536 while the tokenizer/model vocabulary is 262,144, valid higher-ID candidates cannot win during autoregressive decode. Prefill's logits path is not the focus of this investigation.

The validation flow is:

1. Capture the user's incident inputs and record the exact revision/model/configuration.
2. Inspect the candidate-width decision and every downstream consumer; confirm that the default actually constrains normal decode.
3. Build a full-vocabulary reference control. Use both the parent revision and the current revision's full-vocabulary override when feasible, since the parent also differs in other optimizations.
4. Add a small candidate-coverage test that exercises the production selection path with a winning candidate above the cutoff. Prove the test detects a deliberately reintroduced cutoff.
5. Restore full model/tokenizer-vocabulary semantics by default if the audit confirms truncation. Keep any approximate mode explicit and outside normal chat.
6. Compare every raw FP32/FP16 logit bit-for-bit and compare greedy and same-seed sampled token IDs. Any arithmetic or random-number-path divergence fails this quality-preserving scope; do not relax the check to distributional equivalence.
7. Reproduce the repetition prompts before benchmarking.
8. Measure performance only on the corrected path and separately assess other changes in the decode optimization series.

## File and module touchpoints

- `crates/engine/src/model.rs` — `active_decode_vocab`, decode projection width, and downstream softcap/sampling/argmax bounds. Current audit reports a 65,536 default with `KAPLUMBA_FULL_VOCAB` override; implementation must recheck the current checkout.
- `crates/engine/tests/active_vocab_bit_exact.rs` — existing test reportedly checks a prefix against full projection, but does not establish generation identity or that omitted candidates are considered. Extend or replace with a production-path candidate-coverage test.
- `crates/engine/tests/` — add incident reproduction and token-identity regression coverage in the existing testing style; choose a test file after inspecting harness and model availability.
- Decode benchmark / CLI harness — use the repository's supported fixed-prompt and fixed-token-count path. Record command and settings in implementation notes; do not add permanent test dependence on a locally installed model unless that is already the repo convention.
- `spec/decode-repetition-regression/` — this specification and implementation handover only; no product code belongs here.

## Interfaces and formats

No public interface, model format, tokenizer format, or buffer layout should change. The intended semantic interface is that ordinary chat decode spans the model's full vocabulary by default. A diagnostic narrow-vocabulary override, if retained, must be explicit and must not silently affect normal chat.

## Sequencing and dependencies

1. Resolve/re-record incident details and inspect current source plus revision history.
2. Map the vocabulary width from selection through projection and token selection.
3. Implement a small test harness that can force a known above-cutoff winner through the production decode selection path; validate its sensitivity by sabotage.
4. Correct the default semantics if confirmed.
5. Run narrow tests and full-vocabulary raw-value/token comparisons; reproduce the user's prompt if details are available.
6. Test remaining decode changes individually to isolate any additional mismatch.
7. Only after all correctness gates, perform controlled performance measurements on the corrected path.

No performance benchmark should run before step 5 passes. Model-loading runs must follow `scripts/gpuq` and the repository's GPU access rules.

## Risks and fallbacks

- **The incident may have another cause.** A narrow default vocabulary is a direct correctness defect if confirmed, but it may not explain the particular `"hi"` trace. Keep the incident unresolved until reproducing it or obtaining token IDs/settings.
- **Existing tests may not reach production selection.** Prove the new candidate-coverage test fails under a deliberately narrowed candidate set before citing it as coverage.
- **Parent revision changes multiple optimizations.** Use the current revision with `KAPLUMBA_FULL_VOCAB=1` as the closest control, and compare the parent separately to isolate remaining changes.
- **Sampled token identity can depend on RNG consumption.** Preserve the existing random-number path. If it changes, the implementation fails this scope's quality gate and must be redesigned or proposed separately for explicit review.
- **Full vocabulary may reduce the speedup.** Correctness takes precedence. Report measured corrected-path performance without retaining a truncation-based speed gain as normal behavior.
- **No model available in CI.** Keep deterministic candidate-selection and raw-value tests model-independent where possible; make full chat reproduction a separately reported integration check.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1: Trace vocabulary width end to end | T1 |
| R2: Full vocabulary by default | T2 |
| R3: Reproduce and record incident | T1, T4 |
| R4: Compare parent/current-full/current-default | T1, T4 |
| R5: Above-cutoff candidate regression test and sabotage | T3 |
| R6: Raw values and greedy/sampled parity | T3, T4, T5 |
| R7: Repetition and high-ID prompt cases | T3, T4 |
| R8: Corrected-path performance measurement | T6 |
| R9: Isolate remaining decode changes | T5 |
