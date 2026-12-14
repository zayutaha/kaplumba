# Implementation notes

## 2026-12-14 — Investigation and scope

- User confirmed: all Inkling variants; Instant has zero hidden reasoning; tools stay enabled; force the closing marker and continue with the model's best answer; restart Studio after passing validation.
- Live failure reproduced earlier in this session by sending `thinking_token_budget: 0` directly to the installed Splash API: engine reported `thinking went past its budget`, returned 503, and restarted. The temporary API/UI edits used for that probe were reverted; Studio was brought back ready.
- Active serving stack: Studio gateway on port 18821, Splash on port 9321. Native server process is the only model process; do not start another model while testing.
- Engine source is `~/.kaplumba/work/kv-opt-lossless`; current `main` contains unrelated user edits in `dev/tests/engine/prefill_scratch_test.cpp` and `runtime/model/RuntimeArenas.hpp`. Do not edit or reset them. The likely active source branch is `multi-tab-kv` at `b89d8a3dea4f220225ee462532d493e60d3c73ed`, protocol 18; verify source/build identity before using it.
- Root cause in that source: `Runtime::samplingPolicy` only builds a thinking cutoff after `ThinkingState::open()` becomes true. `commitSelected()` later throws if a batch contains extra tokens after the zero budget. For templates whose generated output itself opens the reasoning block, `maximumRetained` currently has no opening-sequence bound.
- Candidate approach: cap retained output to the number of template-provided opening tokens still unresolved. Once the opener commits, the existing `ThinkingCutoff` forces the close token(s) on the next cycle. This avoids hardcoded Inkling token IDs and preserves target verification. Confirm by a fail-first test before implementing.
- Server frontend currently constructs `thinking_token_budget` only when `thinking` is true, so a Studio request with thinking disabled drops zero. Preserve explicit zero only; leave missing and positive budget behavior untouched.
- The repository's Kaplumba Git index and worktree contain extensive user changes, including staged deletions. Never use the default index for a commit; make a separate temporary index based on HEAD and commit only this spec's files. Do not commit unrelated work.
