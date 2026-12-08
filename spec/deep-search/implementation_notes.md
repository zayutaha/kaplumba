# Implementation notes: `deep-search`

Running log, newest first. Worker: append facts, numbers, commands, dead ends.

## 2026-12-08 — coordinator, pre-implementation

- Work copies in `work/server/` were taken from `~/.kaplumba/bin/stack-s93/root/server/` right after `spec/multi-tab-kv` deployed (same content as `~/.kaplumba/studio-runtime/server/`). The live page includes the multi-tab KV lease client and the mid-chat thinking-effort fix (`_studioEffort`, `effortLines`); keep both working.
- Codex web search: `codex exec -c 'web_search="live"' …` works (verified).
- Live engine: build `src-68c3ba9f…`, backend :9321, gateway :18821, `--max-concurrent-requests 2`.

## 2026-12-08 — worker progress

- T1 complete: wrote `research.md` from current web research. Emphasizes plan/sub-question decomposition, interleaved search and reading, compact evidence ledger, source grounding, explicit stopping, and not extrapolating large/specially trained model scores to Inkling.
- Partial T2: `studio.html` now declares `quick|wide|deep`, search guidance distinguishes these modes, existing helper renamed `deepFindUrls` → `wideFindUrls`, current wide state renamed `busy.wide`, UI cards say “Wide search/ Wide searching”, and legacy saved card values `searchMode: "deep"` display as wide. `web-research/SKILL.md` refers to wide mode. The old wide fanout/cap was not fully audited against all paths; no runtime tests yet.
- Partial T4: `studio_gateway.py` accepts `--test-mode`; GET `/studio/kv/lease` and POST `/studio/kv/*` return 404; `/v1/cache/purge` returns 403. `python3 -m py_compile spec/deep-search/work/server/studio_gateway.py` passed. This is only a syntax check; no HTTP integration test or sabotage check was run.
- Important incomplete work: no actual deep plan/approval flow, separate 40/60/10-minute budgets, deep skill injection, auto-choice/toggle behavior, question battery, harness, model runs, results, or R10 sabotage-checked tests. T3 and T5–T8 remain open. No model was loaded directly and no deployed trees or live :18821 routes were touched.
- Do not interpret partial UI setting declaration as a working toggle: the pill is currently hidden and has no behavior. Do not use the current mode code for deployment.

## 2026-12-08 — worker run closeout

- Re-read `WORKER-RULES.md`, all four core spec files, and the prior `worker_report.md` before work.
- Confirmed `/health` and `/v1/models` on the permitted live backend :9321; model metadata reports Inkling 2 Mini. Chrome and the documented `playwright-core` installation are present.
- No new behavioral implementation or test was completed. The current diff remains partial: `searchDecision()` identifies model-selected deep, but `generate()` sets `busy.wide` and then calls the legacy fan-out; there is no plan approval state, separate deep budget, or functioning toggle. `--test-mode` guards are present in the gateway but lack an HTTP test.
- No sabotage check, browser smoke test, transcript, purge, release, deployed-tree edit, direct model load, stage, or commit was performed.
- `worker_report.md` records this incomplete state. Tasks remain open accordingly.
# T2 and T4 worker pass (2026-12-08)

## T2 — current deep mode renamed to wide

- `studio.html` now labels the old fan-out UI and helper output “Wide search” / “Wide searching”; prompt wording and identifiers use wide. `searchDecision` accepts both direct `{mode}` inputs and legacy tool-call arrays and routes `mode: "wide"` plus `mode: "deep"` to the same `wide` decision. `postTool` preserves the requested mode before normalizing it to `"wide"` for the existing fan-out helper. The schema keeps `"deep"` only as a documented backward-compatible alias.
- Saved tool parts with `searchMode: "deep"` already render through the same wide labels. `renderThread` now maps legacy `_studioDeepSearch` user/assistant markers to `searchMode: "wide"` on their `find_urls` parts. `web-research/SKILL.md` had no “deep” hits and was already using wide terminology.
- `node spec/deep-search/tests/test_rename.mjs` passes. It extracts the second non-empty inline script, runs `node --check`, checks the schema and user-facing labels, and evaluates `searchDecision` with stubs for both mode values.
- Sabotage: changed the visible pill text to `Deep search`; test failed with `AssertionError [ERR_ASSERTION]: user-visible search labels must not say Deep search or Deep searching`. Restored the file and reran successfully.

### Remaining case-insensitive `deep` hits in `work/server/studio.html`

`grep -n -i deep` after the rename reports these eight lines:

- 1353 and 1373: `p.searchMode === "deep"` checks. Kept to render old saved tool parts as wide.
- 1508 and 1509: `_studioDeepSearch` checks. Kept to identify old user/assistant messages; their `find_urls` parts are rendered as wide.
- 1773: schema enum and description. Kept so old/model-emitted `"deep"` calls remain accepted as a wide alias.
- 2343: `searchDecision` accepts `"deep"` alongside `"wide"`. This is the compatibility behavior required by R2.
- 2423: `postTool` translates a requested `"deep"` alias to `"wide"` before dispatch. This preserves the old call’s wide fan-out.
- 3231: `_studioDeepSearch` is removed when the user edits/rebuilds an old message. Kept as the legacy metadata key; rendering maps it to wide first.

There are no case-insensitive “deep” hits in `work/server/skills/web-research/SKILL.md`.

## T4 — test-mode HTTP guards

- Added `tests/test_test_mode.py`. It overlays the work copy on the installed server package in a temporary directory, starts `python -m server.studio_gateway --test-mode` on an ephemeral free port, and points it at an in-process recording fake backend.
- `python3 spec/deep-search/tests/test_test_mode.py` passes: cache purge returns 403 and is not forwarded; KV lease GET and keep POST return 404.
- Sabotage: disabled the cache-purge test-mode guard temporarily. The regression test failed with `AssertionError: 200 != 403`; fake backend received the request. Restored the guard and reran successfully.

## Commands

```sh
node spec/deep-search/tests/test_rename.mjs
python3 spec/deep-search/tests/test_test_mode.py
```

## T3 part A worker pass (2026-12-08)

- Added initial independent deep state and 40/60/deadline budget predicate, 80-round cap, `deep2` searchMode label; the legacy `deep` render tag remains wide, while `deep2` identifies new deep calls.
- Added `deepSearch` setting/pill and start-state; tool group checks include deep. Added placeholder `work/server/skills/deep-research/SKILL.md` and toggle-path GET via existing `skillsApi`.
- Added `tests/test_deep_mode.mjs` with syntax, budget boundary, mode and wiring assertions. `node spec/deep-search/tests/test_deep_mode.mjs` passed.
- First `test_rename.mjs` run failed because its old assertion prohibited the newly required Deep search pill (AssertionError at test_rename.mjs:13). Updated that assertion and the old deep-alias expectation; rerun pending.
- Mode choice sets `searchMode="deep2"` for rendering; existing `searchMode="deep"` remains mapped to wide for saved history compatibility.
- This is a partial pass: model-selected deep skill injection and remaining-budget text in tool results still need completion; current toggle injection reads the skill before the user message. Sabotage checks for each new assertion group remain outstanding.

## T3 part A completion (2026-12-08)

- `studio.html`: cache `/studio/skills/deep-research` in `deepSkillLoad` for the page lifetime. Toggle-started sends use `loadDeepSkill()` (same fetch as before, now cached). If a model-selected `find_urls(mode:"deep")` starts deep mode, `generate()` awaits that cached fetch and appends the skill as an assistant turn note before the next round. The note remains in the conversation context for later rounds.
- Deep `find_urls` and `read_page` result strings now append `Deep search budget left: N searches, M page reads, K min.` after normal output and early failure/denial/cap results. Remaining counts clamp to zero; minutes floor; deadline is measured at result completion.
- Extended `tests/test_deep_mode.mjs` for skill fetch/injection/cache and toggle path, budget text formatting/wiring, 40/60/deadline exits, and toggle initialization. Sabotage checks (each restored before final rerun):
  - Skill injection removed (`if (false && content)`): failed with `AssertionError [ERR_ASSERTION]: The input did not match the regular expression /if \(decision\.deep\)[\s\S]*?yield loadDeepSkill\(\)[\s\S]*?if \(content\) ai\.parts\.push.../`.
  - Budget result append removed: failed with `AssertionError [ERR_ASSERTION]: The input did not match the regular expression /busy\?\.deep && ... deepBudgetLine\(busy\.deepState\)/`.
  - Search limit changed from 40 to 41: failed with `AssertionError [ERR_ASSERTION]: The input did not match the regular expression /find_urls\s*>=\s*40/`.
  - Toggle initialization forced off: failed with `AssertionError [ERR_ASSERTION]: The input did not match the regular expression /deep: !!S\.deepSearch/`.
- Final checks passed: `node spec/deep-search/tests/test_deep_mode.mjs`; `node spec/deep-search/tests/test_rename.mjs`; `python3 spec/deep-search/tests/test_test_mode.py` (2 tests).
- No model was loaded, no deployed tree or live service was touched, and no changes were staged or committed.

## T3 part B completion (2026-12-08)

- Added a tool-free plan request for toggle-started deep searches; the initial request body receives `tools: []`. In the unlikely case a model emits a tool call anyway, `toolOff()` refuses it with `Plan first; research starts after the user approves.` The plan is stored as assistant `_studioPlan`, and the originating user message receives `_studioDeepPlan: "pending"` plus `_studioDeepPlanText`.
- Model-selected `find_urls(mode:"deep")` calls are intercepted before execution, marked pending, and trigger a second plan-only model round with the deep skill and no tools. Emitted internal tool-token text is replaced with a readable structured plan.
- Approval matches the requested case-insensitive prefix list. Feedback creates a plan revision with the previous plan and feedback in its note. The Start research button sends the literal `Start research`. Approval includes the plan, skill, and final-answer format note in the research turn. Deep search remains enabled even when the ordinary Search setting is off; the part A run exposed this interaction.
- Pending plans clear, including their button metadata, when opening another chat or starting a new chat. Approval consumes the pending marker and removes the old plan button, so later replies are ordinary turns. Toggling Deep search off does not clear a pending plan.
- Added `tests/test_deep_plan.mjs`; the existing T3 test was adjusted for plan-first entry. All current checks pass: `node spec/deep-search/tests/test_deep_plan.mjs`, `node spec/deep-search/tests/test_deep_mode.mjs`, `node spec/deep-search/tests/test_rename.mjs`, `python3 spec/deep-search/tests/test_test_mode.py` (2 tests).
- Sabotage checks for the plan test were run and restored. Each returned exit 1 with an `AssertionError` identifying the missing contract: tools omission (`/const tools = options\.plan \? \[\] : toolSchemas\(\)/`), approval matcher (`AssertionError [ERR_ASSERTION]: okayish` from the pure `deepPlanAction` stub), feedback revision (`/revising ? "Revise the previous research plan/`), button send (`/input.value = "Start research"; autosize\(\); return send\(\)/`), new-chat expiry (`/function newChat...clearPendingDeepPlan/`), approval consumption (`/function consumeDeepPlan...delete reply._studioPlan/`), plan storage/rendering (`/ai\._studioPlan = planText/`), and answer format (`/Answer format: direct answer first.../`).
- Headless smoke used a work-copy gateway on :18841 with `--test-mode` against :9321, one browser conversation at a time. `deep-1.json` contains the plan, Start research approval, one search, one page read, and the final answer. `wide-1.json` contains a multi-source comparison, two searches (one wide), three page reads, and the final answer. Gateway and browser were stopped. An initial smoke attempt exposed the ordinary Search setting being off; the deep path was fixed and the wide smoke rerun with Search enabled. No model was loaded by the worker; the existing backend was accessed only through the test gateway.
