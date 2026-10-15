# Decode Repetition Regression: Restore Full-Vocabulary Semantics

## Goal

Determine whether the active-vocabulary decode optimization introduced in `fc45f9e` causes the reported repetitive chat output, and remove any confirmed quality regression while retaining decode speedups only when they preserve the engine's full-vocabulary behavior. The leading code-supported suspect is that ordinary decode defaults to projecting and sampling from only the first 65,536 tokens of a 262,144-token vocabulary. The user's `"hi"` report has not yet been reproduced, so this specification treats that as a hypothesis rather than a confirmed cause.

## Non-goals / restrictions

- Do not reduce the model vocabulary for normal chat to improve throughput.
- Do not change model weights, tokenizer assets, quantization, KV-cache format, or sampling distribution to mask repetition.
- Do not claim that repetitive output is fixed based only on a plausible code path, one prompt, or a short sample.
- Do not remove unrelated decode optimizations unless isolated evidence shows they change outputs or cause the regression.
- Do not alter prefill behavior as part of this work.
- Preserve every raw FP32/FP16 decode logit bit-for-bit and preserve greedy and fixed-seed sampled token IDs relative to the full-vocabulary reference for identical inputs and settings. A changed random-number path is a failure for this scope, not grounds to weaken the criterion to distributional similarity.
- Treat `KAPLUMBA_FULL_VOCAB=1` as a diagnostic control, not as an acceptable user workaround or a substitute for a correct default.

## Requirements

1. Establish the exact current decode vocabulary semantics, including how `active_decode_vocab`, projection dimensions, softcap, sampling, and argmax use the selected vocabulary size.
2. Make the complete vocabulary declared by the loaded model/tokenizer the normal chat decode domain (262,144 tokens for the investigated checkpoint). Do not hard-code the checkpoint's size as a universal value. Any reduced-vocabulary mode must be explicitly opt-in, clearly identified as approximate, and excluded from normal chat and quality-preserving acceptance results.
3. Reproduce the reported `"hi"` case with the user's actual generation settings when available. Record prompt, sampling parameters, seed, token budget, generated token IDs, and decoded text. Until these details are available, use a documented deterministic diagnostic configuration and mark exact incident reproduction as unresolved.
4. Compare three behaviors where available: the full-vocabulary parent revision before `fc45f9e`, the current revision with `KAPLUMBA_FULL_VOCAB=1`, and the current default. Keep binary, model, prompt, seed, sampling parameters, and generation budget fixed. This separates vocabulary truncation from the other changes present between revisions.
5. Add a focused regression check proving that decode considers candidate IDs above 65,535. Construct or find a case where a candidate above that boundary wins under full-vocabulary logits; assert that the normal decode path selects the same token as the full-vocabulary reference. Also cover an ordinary case where the winning token is below the boundary.
6. Compare every raw decode logit/projection value against the full-vocabulary reference at each tested step, requiring bitwise equality in FP32/FP16. Require identical greedy and same-seed sampled token IDs for identical inputs and settings. If a proposed optimization changes RNG consumption or raw values, it fails this quality-preserving scope; do not substitute distributional equivalence or rendered-text similarity.
7. Include deterministic repetition-oriented prompts, including `"hi"`, and prompts whose expected continuation can use token IDs above 65,535. Record token IDs as well as text so tokenizer rendering cannot hide the source of a mismatch.
8. Re-run performance measurements only after correctness is established. Report decode tok/s and latency for the same fixed workload, and compare the full-vocabulary corrected path with the pre-optimization reference. Do not trade vocabulary coverage or output quality for the speed target.
9. Audit the other decode changes retained alongside `fc45f9e` independently. Attribute output mismatches to a specific change before reverting or altering it; do not infer safety from the vocabulary finding alone.

## Acceptance criteria

- The normal chat path uses the complete configured model vocabulary at projection, softcap, sampling, and argmax stages.
- A regression test fails if normal decode is limited to 65,536 candidates, with a diagnosable assertion identifying the omitted winning token; it passes after the correction.
- Full-vocabulary reference comparisons pass with bitwise equality for raw FP32/FP16 logits at every tested step, identical greedy token IDs, and identical fixed-seed sampled token IDs. Any RNG-path or arithmetic-rounding change is a failure unless separately approved in a new scope.
- The `"hi"` incident is reproduced and corrected, or the report is explicitly left unconfirmed with the missing reproduction details recorded. A test pass alone must not be described as proof that the user's incident is resolved if it was not reproduced.
- The other decode optimizations are individually checked for output parity and either retained with evidence or listed as unresolved.
- Performance is reported with repeated controlled measurements. Any throughput benefit is measured on the corrected full-vocabulary path; no reduced-vocabulary result counts toward acceptance.
- Required tests include a deliberately sabotaged cutoff variant that causes the new candidate-coverage regression test to fail with a useful diagnostic, followed by restoration of the correct implementation.

## Open questions

- What exact text repeated after the `"hi"` prompt, and how many generated tokens were observed?
- What were the sampling settings, seed, token limit, and command used for the report?
- Was the observed run using the default vocabulary mode, or was `KAPLUMBA_FULL_VOCAB` set?
- Is there a captured token-ID trace or only rendered text?

These questions do not block writing the diagnostic spec. The implementation must record them as unresolved if the user cannot provide the incident details before validation.
