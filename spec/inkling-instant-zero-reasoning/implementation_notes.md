# Implementation notes

## 2026-12-14 — Investigation and scope

- User confirmed: all Inkling variants; Instant has zero hidden reasoning; tools stay enabled; force the closing marker and continue with the model's best answer; restart Studio after passing validation.
- Live failure reproduced earlier in this session by sending `thinking_token_budget: 0` directly to the installed Splash API: engine reported `thinking went past its budget`, returned 503, and restarted. The temporary API/UI edits used for that probe were reverted; Studio was brought back ready.
- Active serving stack: Studio gateway is on port 8081, Splash on port 9321. Native server process is the only model process; do not start another model while testing.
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

## T3 — Explicit zero budget in the API

- `server/frontend.py` now includes a budget when thinking is enabled as before, or when the caller explicitly supplied `thinking_token_budget: 0`. A missing budget, the server's default zero, and explicit positive budgets with `reasoning_effort=none` remain uncapped, so only the explicit Studio signal changes behavior.
- Added HTTP request coverage with both `reasoning_effort: none` and `chat_template_kwargs.enable_thinking: false`: explicit zero is sent, positive budget and absent budget are not. The zero-budget request also offers a tool. Added a backend mapping check that Inkling gets its template-defined two-token opening sequence while the tool policy remains enabled.
- Fail-first API test reported the request frame budget as `None` (expected zero); after the frontend change, the regression passed.
- Verification: `ruff check --select E,F,I --ignore E501 server/frontend.py dev/tests/server/test_thinking_token_budget.py dev/tests/server/test_native_backend.py` passed. `PYTHONPATH=. /tmp/inkling-zero-reasoning-pyenv/bin/python -m unittest dev.tests.server.test_thinking_token_budget dev.tests.server.test_default_reasoning dev.tests.server.test_native_backend.NativeBackendContractTests.test_disabled_inkling_budget_keeps_its_opening_and_tool_policy` → `35 tests, OK`.
- A broader run of all `test_native_backend` tests showed one unrelated existing contract drift: `DrivenRuntime` is missing `purge_cache` (`test_fakes_offer_the_interfaces_they_stand_in_for`). The focused new backend test passed; no unrelated fixture changes were made.
- T3 Splash commit: `704f82e878a0fa5117ec2c969ac7fe18159a2cfa`.


## T4 — Studio Instant request and browser scope bug

- The installed Studio asset is `/Users/zayaantaha/.kaplumba/bin/stack-s93/root/server/studio.html`; no maintained root Studio HTML source exists in this Kaplumba checkout, so the live installed asset was patched and backed up to `studio.html.bak-instant-zero-reasoning-20261214`. SHA256 after final patch: `41f7a1692b790be41b9ec90f2390bf25b11f955ea4725ab0a97bc15e8092cb77`; original backup SHA256: `61dd528d36f9d3afe4a999536d0b21ae8effef2df40e1c2d2bb25e864f4f4cfb`. Unified patch is in `evidence/studio-runtime.patch`.
- The initial added condition referenced `eff` outside its block scope. A real Chrome page evaluation reproduced `ReferenceError: eff is not defined` (the user's screenshot showed the same toast). Fixed by declaring `eff` in the requestBody scope and assigning it inside the thinking-capability block.
- Live Chrome request-body checks against the served Studio page passed: Inkling Instant `{reasoning_effort: none, enable_thinking: false, thinking_token_budget: 0}` with all Studio tools; Quick retains `studio_bounded_reasoning: true` and budget 32; Thinking retains effort `high` and has no token budget; mocked non-Inkling Instant has no Inkling-specific budget.
- `node` parsed the installed page's inline JavaScript successfully. The active Studio page for the managed app is `http://127.0.0.1:18821/`; Chrome checks pass on that origin after reloading the page.
- Note: T4 is an installed runtime asset change, not a source HTML change in this repository. To reproduce it after rebuilding the packaged Studio assets, apply `evidence/studio-runtime.patch` to the corresponding `studio.html`.

## T5 — Live candidate and restart

- Candidate binary: `/tmp/inkling-zero-reasoning-worktree-build/splash`; build identity `src-967e0d65968c600faeb015f23928d7169f0d23154d0628bae55cb146989217b0`. Candidate Splash is running under the Studio model manager on port 9321 for Inkling Mini; Studio gateway is on port 18821 and is ready. The existing Inkling backend remains the sole model process.
- Direct API smoke with `enable_thinking:false` and explicit zero returned a normal answer with zero reasoning tokens. A second smoke included tools and produced an actual `find_urls` tool call with zero reasoning. Browser now builds that same request with explicit zero and the tools list.
- T1/T2/T3 engine/API checks passed as detailed above: real-model fail-first then pass, 499 CPU engine tests, and 35 API/reasoning tests.


## Managed Splash Chat deployment correction

- The screenshot's origin is `:18821`, managed by `~/.kaplumba/bin/studio-model-manager`. The manually started `:8081` gateway was not the page the user was using; the manager can restart its own older engine after a manual backend launch.
- Fail-first against the manager's original installed engine with explicit zero returned `reasoning_tokens: 21` and `reasoning_content` for `Reply exactly READY`. This directly reproduced the screenshot and showed that the earlier candidate-only deployment had not reached Splash Chat.
- Stopped the manager gracefully, then installed the tested candidate binary and matching `splash.metallib` / `host-step.metallib` into `~/.kaplumba/studio-runtime/engine/`; installed the T3 explicit-zero forwarding change into `~/.kaplumba/studio-runtime/server/frontend.py`. Backups are adjacent with `.bak-instant-zero-20261214` suffixes. Candidate binary and metallib hashes match `/tmp/inkling-zero-reasoning-worktree-build/`.
- Restarted via `~/.kaplumba/bin/splash-studio --no-open`; the supervisor reports Ready at port 9321 and serves the gateway at 18821. The same direct API test now returns `READY` with `reasoning_tokens: 0` and no `reasoning_content`.
- End-to-end Chrome test on the managed `:18821` page with a moderately difficult explanation: both prefill and generation requests carried `enable_thinking:false`, `reasoning_effort:none`, `thinking_token_budget:0`, and `stream:true`; the generation streamed 120 content deltas, Studio painted 49 incremental updates, TTFT was 1.1 s, and reasoning delta count was zero. Reload the user's existing tab once so it receives the patched Studio HTML.

T6 Splash 17ef9c7. Prior grammar admitted 200008 (assertion True != False). In Splash worktree run /tmp/inkling-zero-reasoning-pyenv/bin/python -m unittest dev.tests.server.test_instant_frames dev.tests.server.test_thinking_token_budget dev.tests.server.test_default_reasoning (35 OK). Installed frontend.py under ~/.kaplumba/studio-runtime/server and restarted splash-studio --no-open. Chrome /tmp/inkling_integration_parts_trace.py on 18821, derive integration by parts, first content 791 ms after generation request, tool follow-up 1507 ms, zero reasoning chars, 234 visible updates. Direct 96-token probe reported zero reasoning tokens. Original run included KV switch and cold prefill so timing is not controlled. No raw token trace proving repeated opens.
T7. /tmp/switch-effort.py built two-turn histories via managed Chrome page on 18821 and compared draft and continuation budgets. Before node switch.cjs Minimal level 0.1 still sent zero, assertion failed. After, node ../studio-search-first/check.cjs passed. Gateway replay with max_tokens 128 returned 126 reasoning tokens for Minimal and 0 for Instant. This measures permission, not full answer latency.
T7 2c39ac369. T8 node note-test.cjs against original HTML failed Instant false !== true. node instant-note.cjs and note-test.cjs against curl of 18821 passed with 42k character fixture. /tmp/effort-cache-check.py replay reused 4384/4480 then 4448/4582. Prompt steering does not guarantee no preambles.
