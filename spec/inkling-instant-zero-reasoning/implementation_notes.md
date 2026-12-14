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

## T1 — Fail-first regression

- Created isolated Splash worktree `/tmp/inkling-zero-reasoning-worktree` from `multi-tab-kv` (`b89d8a3`) and dedicated build directory `/tmp/inkling-zero-reasoning-worktree-build`.
- Added `requireZeroBudgetClosesSelfOpenedThinking` to `dev/tests/engine/model_runtime_oracle_test.mm`. It removes Inkling's two opening tokens from the prompt, supplies them as `ThinkingBudget.opening`, applies a zero budget and asserts the close precedes any answer token. Added `--thinking-only` to run this and existing budget scenarios without the full oracle battery.
- The first fixture run exposed a test-only page-table mistake (`invalid KV page id`) because page 124 exceeded this oracle's pool. Corrected fixture to use pages 120–123, rebuilt, and reran.
- Fail-first command:
  `make --no-print-directory -f Makefile BUILD=/tmp/inkling-zero-reasoning-worktree-build TEST_MODEL_RUNTIME_ORACLE=/tmp/inkling-zero-reasoning-worktree-build/engine-tests/model-runtime-oracle /tmp/inkling-zero-reasoning-worktree-build/engine-tests/model-runtime-oracle`
  followed by
  `/tmp/inkling-zero-reasoning-worktree-build/engine-tests/model-runtime-oracle /tmp/inkling-zero-reasoning-worktree-build/splash.metallib '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/a7946e9bfaf8e55c626c72b10a9a04e779177b87dca8b3031bfc3f3377aea74a' --thinking-only --ane-ffn-share 0`.
- The test loaded the real Inkling 2 Mini model as the only model process and failed at the intended path with `model_runtime_oracle_test: FAIL: thinking went past its budget`. This proves the added regression reaches the bug. The live Studio-managed Splash process was stopped before this run to avoid a second model instance.
- T1 regression commit: `9c574554372b7c16e5f038f43e4b55b2b10ad227` in the Splash source worktree.

## T2 — Native engine fix and verification

- `ThinkingState::openingTokensLeft()` reports only the unmatched suffix of a model-opened thinking marker: it is active at request start or after a matched reopen prefix, and becomes zero after a mismatch or after thinking opens.
- `Runtime::decodeAsync` now limits both speculative depth and maximum retained output to that suffix. This keeps an in-flight speculative batch from committing reasoning beyond the opening marker; once the marker completes, the existing `ThinkingCutoff` selects the exact close token(s). The model-selected opener and normal target distribution remain intact.
- Expanded the oracle to exercise Inkling Mini with the prompt ending before the assistant marker. Zero budget produced the exact opening markers, immediate `</think>`, then answer tokens. A positive budget of 3 produced exactly three thinking tokens before the same close and continued answer. Existing prompt-open budgets (0/1/5/12, greedy and sampled) also passed.
- Added `testThinkingOpeningRetentionLimit` for initial, partial, completed, declined, and reopened markers. Focused test command: `/tmp/inkling-zero-reasoning-worktree-build/engine-tests/engine --filter testThinkingOpeningRetentionLimit` → `1 passed, 0 failed`.
- Full control-plane engine command: `/tmp/inkling-zero-reasoning-worktree-build/engine-tests/engine` → `499 passed, 0 failed`.
- Focused real-model command (model stopped as the only instance): `/tmp/inkling-zero-reasoning-worktree-build/engine-tests/model-runtime-oracle /tmp/inkling-zero-reasoning-worktree-build/splash.metallib '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/a7946e9bfaf8e55c626c72b10a9a04e779177b87dca8b3031bfc3f3377aea74a' --thinking-only --ane-ffn-share 0` → zero self-open, positive self-open, existing budget suite all passed.
- T2 Splash commit: `d0e12995b6912ee5fbf4970ef7cf211b72604981`.
