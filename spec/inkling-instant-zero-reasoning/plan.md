# Plan

## Architecture and data flow

Studio Instant will send an explicit zero thinking-token budget for Inkling. Splash's request parser and frontend must preserve that explicit value even though `enable_thinking` is false. The engine tracks the model's opening marker sequence; speculative verification must retain no more selected tokens than remain in that sequence until it knows whether thinking opened. On the next cycle, the existing thinking cutoff forces the close marker, after which target generation continues normally. Tools follow the same post-close generation path.

## Touchpoints

- `~/.kaplumba/work/kv-opt-lossless/server/frontend.py`: currently drops a budget unless `thinking` is true. Preserve an explicitly supplied zero value while leaving absent and positive-budget behavior unchanged.
- Studio's active `studio.html` under `~/.kaplumba/bin/stack-s93/root/server/`: send zero only when the active Studio mode is Instant and the selected served model is an Inkling variant. Preserve the Tools setting.
- Splash `runtime/model/Model.hpp` and `runtime/model/Runtime.cpp`: expose how many opening tokens remain in `ThinkingState`; cap per-cycle retained selections while that opening is unresolved so a speculative batch cannot pass into unbudgeted thought tokens.
- Splash engine runtime tests (likely `dev/tests/engine/model_runtime_oracle_test.mm`) and frontend tests: add fail-first coverage for opener/zero-budget, positive budget, prompt-open reasoning, and tool continuation.
- Existing running Studio/Splash installation: deploy the candidate only after isolated build and tests; keep the old runtime available for rollback.

## Sequence and task mapping

1. **T1** — Add and run a failing native regression for self-opened zero-budget thinking. Satisfies R3, R5, and the fail-first acceptance requirement.
2. **T2** — Fix engine retention during the opening marker; run regression and existing thinking-budget tests. Satisfies R3, R5.
3. **T3** — Preserve explicit-zero API semantics with focused request tests. Satisfies R2, R5, R6.
4. **T4** — Set zero only for Inkling Instant in Studio; validate no implicit behavior change for other modes/families. Satisfies R1, R4, R6.
5. **T5** — Build, exercise a live zero-budget answer, tool call, and positive-budget response, then restart Studio on the passing build. Satisfies R4, R7 and the live acceptance criteria.

## Risks and fallbacks

- A retention cap may constrain the first speculative cycle. Keep it limited to the unresolved opening-marker tokens; do not globally disable speculation or change verify rows.
- Some Inkling templates may use different opening tokens. Use the actual `ThinkingBudget.opening` provided by the template instead of hard-coded token IDs, and test each available Inkling variant's request rendering without loading multiple models.
- A variant without a usable closing sequence cannot safely satisfy zero reasoning. Preserve the prior build and report the exact unsupported case rather than weakening token verification.
- The checked-out Splash repository has unrelated user edits on `main`. Use a separate worktree from the verified active source commit and its dedicated build directory; do not alter or discard those edits.
- The installed Studio/runtime contains user-managed files. Back up only the files being replaced and retain a direct rollback path.

R6 → T6. Use existing native grammar masks via Splash server/frontend.py with an answer/tool-only format for explicit Inkling zero. Keep the cutoff as backup. Check grammar compatibility and time to visible content.
T7 → R7. Preserve template base for prefix reuse, derive native cap from latest stamped user turn in requestBody. Test both directions.
T8 → R8. Stamp a per-turn instruction in studioUserMessage, using the existing date note. Test long text, mode isolation and cached switches.
