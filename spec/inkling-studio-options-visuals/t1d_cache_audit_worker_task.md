# T1d: Read-only Splash cache audit

Read `WORKER-RULES.md` and `spec/inkling-studio-options-visuals/{spec.md,plan.md,tasks.md,implementation_notes.md}` first.

## Goal

Explain why Studio reports `cache=0` after Search/Tools policy changes even though the rendered token stream has 2,448 common leading tokens and the schema/cache salt are stable. Compare this with an unchanged-settings follow-up that reused 2,432 of 2,572 tokens. Recommend the narrow next change, if the source supports one.

## Evidence already collected

- After T1c, toggling options by itself sends no request and there is no post-answer history-only warmup.
- Unchanged settings on a follow-up: 2,432 cached of 2,572 prompt tokens.
- Search/Tools changed: zero reported cached tokens on 2,494/2,567 prompt tokens, despite 2,448 identical leading token IDs.
- Do not conflate Thinking changes with this Search/Tools result. Template effort can alter early tokens.

## Scope and safety

- Read-only audit only. Do not edit code, specs, notes, or service configuration.
- Do not request ports 9321 or 18821, load a model, run GPU jobs, or benchmark.
- Inspect the installed Splash source bundle and relevant Studio/server request construction in the repo as needed.
- Identify cache lookup key inputs and any requirements for chat/session identity, request ordering, or per-request fields. Distinguish confirmed code facts from hypotheses.
- Explain how `matched_prompt_tokens`, `prefix_tokens`, `state_source`, and `lost_state` map to user-visible `cache=0`, if source permits.
- Recommend the smallest safe implementation/measurement next step. Do not propose weakening cross-chat isolation or changing model semantics.

## Output

Write `spec/inkling-studio-options-visuals/t1d_cache_audit.md` only. Include exact source paths and line numbers, request-field comparison, plausible root cause ranked by evidence, and a safe next-step plan. No commits.
