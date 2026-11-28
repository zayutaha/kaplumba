# T1f Luna task — Thinking cache identity audit

Read `spec/inkling-studio-options-visuals/spec.md`, `plan.md`, `tasks.md`, and `implementation_notes.md` first. Complete T1f only.

## Assignment

Perform a read-only source audit explaining why a Studio follow-up after changing Thinking reports zero cached prompt tokens and `lost_state=true` despite an exact common token prefix around 2,912 tokens, while Search/Tools suffix toggles reuse 2,944 tokens.

Inspect the live Studio source at:

- `/Users/zayaantaha/.kaplumba/bin/stack-s93/root/server/studio.html`
- `/Users/zayaantaha/.kaplumba/splash-runtime/server/`
- `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/`

Also consult the committed evidence under `spec/inkling-studio-options-visuals/evidence/t1e-20261129/` and any relevant engine cache audit already in the repository.

## Constraints

- Do not load a model, call any local service, restart/stop services, build, or benchmark.
- Do not edit source code or modify live installation files.
- Do not change the selected Thinking behavior or recommend sharing conversation-specific KV state across chats.
- Do not force cache hits by removing tools, changing sampling/Thinking semantics, or weakening request isolation.
- Keep exact token/KV values and the existing single-model-process rule.
- The user asked for Luna workers; use the `codex` worker through `cxjob.py` with the Luna model. Do not commit or stage changes.

## Deliverable

Write `spec/inkling-studio-options-visuals/t1f_cache_identity_audit.md` in your worktree. Cite exact file paths and line numbers. Explain:

1. Which normalized request fields, template tokens, and settings participate in cache/state identity.
2. Why LCP is 2,912 but cache reports zero (or clearly state what source evidence cannot establish).
3. Whether safe prefix reuse across Thinking changes is possible without semantic changes, and the narrowest implementation route.
4. The exact tests needed, including a fail-then-pass regression test that proves the path under test.
5. Risks, unresolved uncertainties, and whether the coordinator should amend the spec before an implementation task.

No implementation. A good answer may conclude that a stable cache hit cannot be achieved safely; do not invent certainty.
