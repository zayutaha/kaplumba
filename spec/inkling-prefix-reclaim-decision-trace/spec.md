# Bounded reclaim-decision trace for Inkling prefix cache

## Goal

Add an opt-in, compile-time-only diagnostic event that records the candidate states and decision used by Splash's composite-state reclaim preference. Use it to replay the saved four-turn Studio sequence and determine whether the T5 memory-neutral prefix preference is reached during the observed cache miss. The change is diagnostic only and must not affect the default engine or inference behavior.

## Non-goals / restrictions

- Do not change cache selection policy, prompt/template behavior, model, weights, KV values, sampling, quotas, or Studio UI.
- Do not add persistent cache bytes, slots, pins, or memory overhead to default builds.
- Do not allocate or format trace data on the default hot path; compile instrumentation out when disabled.
- Do not let a capped trace throw, interrupt generation, or exceed its fixed record/byte limits.
- Only the coordinator may stop/restart the current model service or run the saved live sequence; never run two model processes.
- No hardware/software installation, external storage, cloud, or model download.
- Keep diagnostic output limited to candidate id, chain length, lease status, leased descendant id if present, unrelated-candidate status, and chosen preference/fallback result. Do not log prompt tokens, user text, or tool contents.

## Requirements

1. Add a diagnostic-build-only reclaim-decision event at the point the production `preferredState` logic evaluates/chooses candidates.
2. Record enough bounded fields to reconstruct, for each decision, the candidate set/order, chain length, in-use status, relevant leased descendant, unrelated-eligible-state result, selected victim, and whether the T5 preference or fallback selected it.
3. Keep default builds free of recorder members, calls, allocations, and symbols. Preserve existing trace caps and non-throwing overflow behavior.
4. Add a real cache fixture that exercises both a T5-preference selection and its fallback. The test must assert the decision fields and fail with a clear diagnostic if the event or candidate result is sabotaged.
5. Deliberately sabotage the relevant event or choice assertion, observe the focused test fail, restore it, and rerun focused and cache regression tests.
6. Build the diagnostic engine against the exact served source/build identity; reuse parent Metal libraries only after verifying every Metal input is byte-identical and recording library hashes.
7. Coordinator stops the original service only after the diagnostic build is ready, runs one saved four-turn Studio replay, checks trace completeness and event limits, and restores the original engine/configuration immediately afterward.
8. Report whether the preference fired on the lost-state sequence. Do not implement another policy or claim a speedup in this task.

## Acceptance criteria

- Focused cache test fails under sabotage with a diagnostic naming the missing or incorrect decision, then passes after restoration; relevant cache regressions pass.
- Default build contains no lifecycle-recorder symbols or calls; diagnostic output stays inside configured count/byte caps and remains complete.
- One-model live replay completes all four turns; Studio streams and follows up; trace is complete and contains the needed decision fields.
- The original engine build, BF16 KV, 8 GiB expert cache, 17 GiB limit, one-request setting, and Studio gateway are restored and verified.
- Results clearly distinguish whether T5's preference was reached from what an uninstrumented cache counter alone could show.

## Open questions

None. If a bounded record cannot express the decision without exposing user content or affecting the default path, stop and report the constraint.
